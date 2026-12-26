"""停、继续、换、取消 · 乙（再验一次"停了能不能接"）的运行入口。设计、种子、判据见 docs/gen2/stop_go.md 第 9～16 节，写死的数在 evaluation/stopgo_b_design.py。

    python scripts/gen2_stopgo_b.py synth           # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → synth/
    python scripts/gen2_stopgo_b.py run a           # 基本指令 A，1,100 回合；上面没过就拒绝
    python scripts/gen2_stopgo_b.py alive basic     # 只拿 A 首次成立的步，算哪些到点还在做 → basic.json；不打印做成多少
    python scripts/gen2_stopgo_b.py run cd          # C、D，只跑存盘的那些
    python scripts/gen2_stopgo_b.py run flow        # 整串"不停"300 回合
    python scripts/gen2_stopgo_b.py alive chain     # 只拿最后一件报完成、或者交还的步 → chain.json
    python scripts/gen2_stopgo_b.py run flow_c      # 整串"停后继续"
    python scripts/gen2_stopgo_b.py run drop        # 取消 30 回合
    python scripts/gen2_stopgo_b.py verify          # 先核第 13 节，有一条不过就停、不看成败；都过了才算分，另写的脚本重算一遍对得上，才出表 → main/

输出在 runs/gen2_stopgo_b/（--out 换目录），不覆盖已有的；跑批的办法见 evaluation/batch.py：五批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。golden 用 scripts/refactor/run_golden.sh。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool, get_context
from pathlib import Path

import numpy as np

from cerebel.config import REGIONS_PATH, ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import stopgo_b_design as bd
from cerebel.evaluation import stopgo_b_stats as bs
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import SOURCES, TEXT

BASE = Path(bd.OUT)
AGAIN = Path(__file__).with_name("gen2_stopgo_b_recount.py")
AFTER = {"a": (), "cd": ("a",), "flow": ("a", "cd"), "flow_c": ("a", "cd", "flow"), "drop": ("a", "cd", "flow", "flow_c")}      # 哪几批要先跑完
ON = {"cd": "basic", "flow_c": "chain", "drop": "chain"}            # 用哪一份存盘的分母
FROM = {"basic": "a", "chain": "flow"}
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


# ======================================================================
# 清单、分母
# ======================================================================
def on_of(kind):
    p = BASE / f"{kind}.json"
    if not p.exists():
        raise SystemExit("到点还在做哪些，还没有算")
    x = load_json(p)
    if x["commit"] != load_json(BASE / FROM[kind] / "plan.json")["commit"]:
        raise SystemExit("分母不是从这一批算的")
    return x["alive"]


def tasks_of(name):
    return bd.tasks(name, on_of(ON[name]) if name in ON else None)


def ended_of(kind, file):
    """只读一个数：谓词首次成立的任务步；整串是最后一件报完成、或者交还的步。没有就是 None。"""
    with np.load(BASE / FROM[kind] / file) as z:
        m = json.loads(str(z["meta"]))
    return m["first"] if kind == "basic" else next((e["step"] for e in m["events"] if e["kind"] == "handback" or e["kind"] == "done" and e["instruction"] == pd.STOVE), None)


def alive(kind, n_jobs=14):
    batch.need_clean()
    name = FROM[kind]
    plan = load_json(BASE / name / "plan.json")
    if plan["tasks"] != json.loads(json.dumps(tasks_of(name))) or batch.missing(BASE / name, plan["tasks"]):
        raise SystemExit(f"{name} 还没有跑全，或者清单不对")
    with Pool(n_jobs) as pool:
        ends = pool.map(partial(ended_of, kind), [t["file"] for t in plan["tasks"]], chunksize=16)
    t = bd.stops(kind)
    on = [k for x, e in zip(plan["tasks"], ends) if bd.alive(e, t[k := bd.key(x.get("instr", x.get("target")), x["episode"])])]
    batch.write_new({BASE / f"{kind}.json": dump({"commit": plan["commit"], "u_seed": bd.U_SEED if kind == "basic" else bd.U_CHAIN, "t": t, "alive": on})})
    print("到点还在做的编号已存盘，以后一个都不再筛")
    return True


# ======================================================================
# 运行
# ======================================================================
def run(name, n_jobs):
    needs()
    for x in AFTER[name]:
        p = BASE / x / "plan.json"
        if not p.exists() or batch.missing(BASE / x, load_json(p)["tasks"]):
            raise SystemExit(f"{x} 还没有跑完")
        if load_json(p)["commit"] != batch.head():
            raise SystemExit(f"五批要在同一个提交上跑：现在的提交和 {x} 的不同")
    return batch.launch(__file__, BASE / name, name, {"design_sha256": bd.DESIGN_SHA256, "tasks": tasks_of(name)}, n_jobs, ("--out", str(BASE)))


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.pause import PauseLog
    from cerebel.evaluation.stopgo_b import run_chain
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    if len(specs) != len(bd.CAPS) or [s["task_id"] for s in specs] != list(bd.SCENE) or any(specs[k]["text"] != TEXT[k] for k in SOURCES) or (specs[8]["text"], specs[8]["goal"]) != (pd.STOVE, pd.STOVE_GOAL):
        raise SystemExit("指令与编号、场景对不上")
    scene, at, demos = None, None, None
    for t in todo:
        t0, k = time.time(), t.get("instr")
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at, demos = LiberoGoalScene(specs[t["scene"] if k is None else k]["task_id"], substeps=True), t["scene"], None
        if k == bd.DEMO and demos is None:
            demos = sg.demo_starts(scene, kit.cfg)
        starts = demos if k == bd.DEMO else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
        if len(starts) != bd.STARTS:
            raise SystemExit(f"{t['file']} 有 {len(starts)} 个起点，应为 {bd.STARTS}")
        init, desc, fixtures = starts[t["start"]]
        if k is None:
            log = sg.SwapLog(scene, pd.STOVE_GOAL)
            r = run_chain(scene, kit, t, init, log)
        else:
            log = PauseLog(scene)
            r = sg.run_basic(scene, kit, t, specs[k]["text"], [s["goal"] for s in specs], init, fixtures, log)
        meta = dict(info, batch=name, **t, **{a: b for a, b in r.items() if a not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=desc, fixtures="random" if fixtures is None else "demo", pid=os.getpid(), seconds=round(time.time() - t0, 2))
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(t["file"], flush=True)                                # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def digests(seeds, device):
    """{种子: 刚设成这个种子的随机流的摘要}。要和中间层用同一种设备：显卡和 CPU 的随机流内部状态不一样。"""
    import torch

    from cerebel.evaluation.redirect import digest
    return {s: digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


def fresh_of(device=None):
    seeds = [bd.SEED + 100 * k + e for k in range(len(bd.CAPS)) for e in range(bd.EPISODES)] + [bd.CHAIN_SEED + e + n * bs.SEED_STEP for e in range(bd.EPISODES) for n in range(3)]
    if device is not None:
        return digests(seeds, device)
    with get_context("spawn").Pool(1) as one:                       # 另起进程用显卡：这个进程后面还要 fork
        return one.apply(digests, (seeds, "cuda"))


def load(name, plan, t):
    """读一个记录并核来源 → (记录或 None, 问题)。"""
    p = BASE / name / t["file"]
    if not p.exists():
        return None, [f"{name}/{t['file']} 没有"]
    rec = hs.load(p)
    want = {**json.loads(json.dumps(t)), "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name, "fixtures": "demo" if t.get("instr") == bd.DEMO else "random"}
    return rec, [f"{name}/{t['file']}：{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]


def group_of(plans, names, ident):
    """同一个编号的几支 → ({支: 记录}, 问题)。"""
    R, bad = {}, []
    for name in names:
        for t in plans[name]["index"].get(ident, ()):
            R[t["arm"]], x = load(name, plans[name], t)
            bad += x
    return R, bad


def check_basic(plans, U, on, fresh, ident):
    k, e = ident
    R, bad = group_of(plans, ("a", "cd"), ident)
    if bad:
        return {"bad": bad, "wrong": [], "count": {}, "steps": {}, "row": None}
    n, wrong = bs.basic_check(R, U, bd.key(k, e) in on, fresh)
    return {"bad": [], "wrong": [f"#{k} {e} 号 {x}" for x in wrong], "count": n, "steps": {w: len(r["action_cmd"]) for w, r in R.items()}, "row": None if wrong else bs.basic_rows(R)}


def check_chain(plans, U, on, fresh, region, ident):
    k, e = ident
    R, bad = group_of(plans, ("flow", "flow_c", "drop"), ident)
    if bad:
        return {"bad": bad, "wrong": [], "count": {}, "steps": {}, "row": None}
    X, n, wrong = {}, Counter(), []
    for w, r in R.items():
        X[w], c, x = bs.chain_check(r, region, fresh)
        n.update(c)
        wrong += [f"{w} {y}" for y in x]
    if not wrong:
        c, wrong = bs.chain_group(R, U, bd.key(k, e) in on, "X" in R, X, SOURCES.index(k))
        n.update(c)
    row = None if wrong else bs.chain_row(R, X)
    return {"bad": [], "wrong": [f"{bd.NAMES[k]} {e} 号 {x}" for x in wrong], "count": n, "steps": {w: len(r["action_cmd"]) for w, r in R.items()}, "row": row}


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def again(rep, extra=()):
    """另写的脚本从原始记录重算 → 和报表不同的项。"""
    p = subprocess.run([sys.executable, str(AGAIN), str(BASE), *extra], capture_output=True, text=True)
    if p.returncode:
        return [f"另写的脚本出错：{p.stderr[-500:]}"], 0
    a, b = json.loads(json.dumps(bs.numbers(rep))), json.loads(p.stdout)
    close = lambda x, y: abs(x - y) < 1e-12 if isinstance(x, float) or isinstance(y, float) else x == y
    return [f"{k} 只有一边有" for k in sorted(set(a) ^ set(b))] + [f"{k}：报表 {a[k]}，另算 {b[k]}" for k in a if k in b and not (a[k] is b[k] if a[k] is None or b[k] is None else close(a[k], b[k]))], len(a)


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


def verify(n_jobs=14, device=None, region=None, extra=()):
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    plans, bad = {}, []
    for name in bd.BATCHES:
        plan = plans[name] = load_json(BASE / name / "plan.json")
        if plan["tasks"] != json.loads(json.dumps(tasks_of(name))):
            bad.append(f"{name}/plan.json 的清单与设计、存盘的分母不同")
        index = plan["index"] = {}
        for t in plan["tasks"]:
            index.setdefault((t.get("instr", t.get("target")), t["episode"]), []).append(t)
        there, want = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}, {t["file"] for t in plan["tasks"]}
        bad += [f"{name}：多出来或者少了 {sorted(there ^ want)[:3]}"] if there != want else []
    if len({p["commit"] for p in plans.values()}) != 1:
        bad.append("五批不在同一个提交上")
    fresh, region = fresh_of(device), region or load_json(REGIONS_PATH)["instructions"][pd.STOVE]
    U = {k: np.random.default_rng(s).random((n, 100)) for k, s, n in (("basic", bd.U_SEED, len(bd.CAPS)), ("chain", bd.U_CHAIN, len(SOURCES)))}
    stored = {k: load_json(BASE / f"{k}.json") for k in ("basic", "chain")}
    ids = {"basic": [(k, e) for k in range(len(bd.CAPS)) for e in range(bd.EPISODES)], "chain": [(k, e) for k in SOURCES for e in range(bd.EPISODES)]}
    with Pool(n_jobs) as pool:
        got = {"basic": pool.map(partial(check_basic, plans, U["basic"], set(stored["basic"]["alive"]), fresh), ids["basic"], chunksize=8), "chain": pool.map(partial(check_chain, plans, U["chain"], set(stored["chain"]["alive"]), fresh, region), ids["chain"], chunksize=4)}
    bad += [x for g in got.values() for r in g for x in r["bad"]]
    wrong, n = {k: [x for r in g for x in r["wrong"]] for k, g in got.items()}, Counter()
    for k, g in got.items():
        for r in g:
            n.update({f"{k} {a}": b for a, b in r["count"].items()})
    steps = {k: Counter() for k in got}
    for k, g in got.items():
        for r in g:
            steps[k].update(r["steps"])
    has = lambda *w: not any(any(y in x for y in w) for v in wrong.values() for x in v)
    known = ("前缀", "随机流", "停点", "分母", "停住", "抬手", "该抬", "5 厘米", "外面停住", "取消")
    dropped = sum(len(p) for p in plans["drop"]["index"].values())
    items = [("6. 回合齐全，和存盘的分母一个不多、一个不少；同一个提交，没有未提交的改动；模型、种子、起点", not bad, f"{sum(len(p['tasks']) for p in plans.values()):,} 个记录，提交 {plans['a']['commit'][:7]}，问题 {len(bad)}"),
             ("1. 同编号各支，到第 t 步逐位相同；C 和 D 重算那一块用的是同一次随机流", has("前缀", "随机流") if not bad else False, f"前缀 {n['basic prefix'] + n['chain prefix']:,} 步；随机流比了 {n['basic noise']:,} 次（基本指令）和 {n['chain noise']:,} 次（整串，同一件活里第几次采样相同的）"),
             ("2. 停点由重新生成的随机表另算；分母由 A 的逐步记录另算，和跑了哪些对得上", has("停点", "分母") if not bad else False, f"基本指令 {len(ids['basic']):,} 个、整串 {len(ids['chain'])} 个编号"),
             ("3. 停的那段：命令另算，不采样，爪子命令 0、内部目标不变；拿起后停着等的那段爪子是合", has("停住", "外面停住", "sampled", "hold", "采样") if not bad else False, f"基本指令 {n['basic hold']:,} 步，整串由外面停住的 {n['chain quiet']:,} 步，整串另算的命令共 {n['chain commands']:,} 步"),
             ("4. 该抬手的：从实发的命令查，目标高度没变过；没验过 5 厘米之前，移位器一步都没有走", has("抬手", "该抬", "5 厘米") if not bad else False, f"抬手 {n['chain lifts']} 次、{n['chain lift_steps']:,} 步，由命令倒推目标 {n['chain aims']:,} 步"),
             ("5. 取消的回合：100 步里只有停住的命令；报的做完、没做和逐步记录一致；该锁的都锁了", not any(" 号 X " in x for x in wrong["chain"]) if not bad else False, f"{dropped} 回合"),
             ("别的：每个记录自己前后对得上，整串照剧情另推一遍，每一步、每条命令、每件事都一样", all(any(y in x for y in known) for v in wrong.values() for x in v) if not bad else False, f"{sum(sum(s.values()) for s in steps.values()):,} 步，问题 {sum(map(len, wrong.values()))}")]
    if bad or any(wrong.values()):
        return refuse(items, bad + wrong["basic"] + wrong["chain"])
    rows = {k: [r["row"] for r in g] for k, g in got.items()}
    rep = bs.report(rows["basic"], rows["chain"])
    differ, count = again(rep, extra)
    items.append(("6. 另写的脚本从原始记录重算报表里的每一个数", not differ, f"{count} 个数，不同 {len(differ)}"))
    if differ:
        return refuse(items, [f"有 {len(differ)} 个数对不上（不列出来：核对没过，不看成败）", *[x.split("：")[0] for x in differ]])
    A, C = steps["basic"], steps["chain"]
    use = [cost(name, s) for name, s in (("a", A["A"]), ("cd", A["C"] + A["D"]), ("flow", C["A"]), ("flow_c", C["C"]), ("drop", C["X"]))]
    text = ["# 停、继续、换、取消 · 乙：再验一次", "", "## 核对（第 13 节）", "", *item_table(items), *bs.lines(rep, rows["chain"]), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    batch.write_new({BASE / "main/report.json": dump({"passed": rep["tests"]["passed"], "commit": plans["a"]["commit"], "report_commit": batch.head(), "items": plain(items), **rep, "rows": rows}), BASE / "main/report.md": "\n".join(text) + "\n"})
    print("\n".join(text[: text.index("## 整串里两支结局不同的，逐个列") if "## 整串里两支结局不同的，逐个列" in text else 60]), f"……全部的表见 {BASE / 'main/report.md'}", sep="\n")
    return True


# ======================================================================
# 合成检查、假批次
# ======================================================================
def fake_one(root, name, commit, t):
    from cerebel.evaluation import stopgo_b_synth as syn
    rec = syn.fake_record(name, t)
    info = {"git_commit": commit, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "batch": name, "fixtures": "demo" if t.get("instr") == bd.DEMO else "random", "scene_name": "假的", "start_desc": f"起点 {t['start']}"}
    save(Path(root) / name / t["file"], rec, **info)


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_batch(pool, name):
    T, commit = tasks_of(name), batch.head()
    pool.starmap(fake_one, [(str(BASE), name, commit, t) for t in T], chunksize=4)
    (BASE / name / "plan.json").write_text(json.dumps({"tasks": T, "commit": commit, "ckpt_sha256": "x", "ema": "y"}))
    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(T)}))


def threads():
    import torch
    torch.set_num_threads(1)


def fake(root, scale=None, n_jobs=14, spoil=True):
    """假批次从头走完：A → 分母 → C、D → 整串 → 分母 → 停后继续 → 取消 → 核对、报表、重算；再故意弄错一处，核对都要停下、不写报表。scale：缩小的规模 {EPISODES, STARTS, DROPS, DRAWS}。→ [(名称, 过不过, 说明)]"""
    global BASE
    import contextlib
    import io

    from cerebel.evaluation import stopgo_b_synth as syn
    keep, const = BASE, {k: getattr(bd, k) for k in ("EPISODES", "STARTS", "DROPS", "DRAWS")}
    extra = [y for k, v in (scale or {}).items() for y in (f"--{k.lower()}", str(v))]
    ok = lambda: verify(n_jobs, "cpu", syn.REGION, extra)
    BASE, out, said = Path(root), [], io.StringIO()
    for k, v in (scale or {}).items():
        setattr(bd, k, v)
    try:
        (BASE / "synth").mkdir(parents=True, exist_ok=True)
        (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
        with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
            fake_batch(pool, "a")
            alive("basic", n_jobs)
            fake_batch(pool, "cd")
            fake_batch(pool, "flow")
            alive("chain", n_jobs)
            quiet = said.getvalue()
            fake_batch(pool, "flow_c")
            fake_batch(pool, "drop")
        caught = spoils(ok) if spoil else {}
        with contextlib.redirect_stdout(said):
            went = ok()
        text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-2000:]
        rep = load_json(BASE / "main/report.json") if went else None
        n = sum(1 for _ in BASE.rglob("*.npz"))
        out.append((f"假批次从头走完报表（{n:,} 个假记录）", went and all(x in text for x in ("## 判据", "## 预测", "## 每条指令", "## 整串，三个去向", "## 整串，按停的阶段", "## 取消的", "## 按设计第 14 节怎么读", "## 开销")) and len(rep["predictions"]) == 10 and "做成" not in quiet, "核对、评分、另写的脚本重算都走通；算分母的时候不露成败" if went else text))
        if spoil:
            out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(caught.values()), f"{len(caught)} 种，没停下的 {[k for k, v in caught.items() if not v]}：" + "、".join(caught)))
    finally:
        BASE = keep
        for k, v in const.items():
            setattr(bd, k, v)
    return out


def spoils(ok):
    """→ {弄错了什么: 停下了没有}。每种改完试一遍，再改回来。"""
    import contextlib
    import io
    got, first = {}, lambda name, **kw: next(t for t in load_json(BASE / name / "plan.json")["tasks"] if all(t[k] == v for k, v in kw.items()))
    raw = lambda name, t: BASE / name / t["file"]

    @contextlib.contextmanager
    def files(*paths):
        old = {p: p.read_bytes() for p in paths}
        try:
            yield
        finally:
            for p, b in old.items():
                p.write_bytes(b)

    def attempt(what, paths, change):
        with files(*paths):
            change()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    went = ok()
            except SystemExit:
                went = False
        got[what] = not went and not (BASE / "main").exists()
        shutil.rmtree(BASE / "main", ignore_errors=True)            # 没停下的会写出报表：在临时目录里，删掉再试下一种

    def record(name, t, f):
        def change():
            rec = hs.load(raw(name, t))
            f(rec)
            save(raw(name, t), rec)
        return [raw(name, t)], change
    c, d, a = first("cd", arm="C"), first("cd", arm="D"), first("a")
    fc = max(load_json(BASE / "flow_c/plan.json")["tasks"], key=lambda t: len(hs.load(raw("flow_c", t))["action_cmd"]))
    fx, fa = first("drop"), first("flow", target=fc["target"], episode=fc["episode"])
    attempt("C 的停住命令", *record("cd", c, lambda r: r["action_cmd"].__setitem__((c["t"] + 7, 1), r["action_cmd"][c["t"] + 7, 1] + 1e-6)))
    attempt("整串的停住命令", *record("drop", fx, lambda r: r["action_cmd"].__setitem__((fx["t"] + 7, 1), 1e-3)))
    attempt("D 重算那次的随机流", *record("cd", d, lambda r: next(s for s in r["meta"]["samples"] if s["task"] == d["t"] + 1).update(noise="x")))
    attempt("整串继续以后重算那次的随机流", *record("flow_c", fc, lambda r: next(s for s in r["meta"]["samples"] if s["step"] > fc["t"] + bd.HOLD).update(noise="x")))
    attempt("A 的谓词", *record("a", a, lambda r: r["own"].__setitem__(2, 1 - r["own"][2])))
    attempt("整串最后一步的谓词", *record("flow", fa, lambda r: r["pred_stove"].__setitem__(-1, not r["pred_stove"][-1])))
    attempt("没有提交干净", *record("cd", d, lambda r: r["meta"].update(git_dirty=True)))
    attempt("少一个回合", [raw("cd", c)], raw("cd", c).unlink)
    attempt("整串少一个回合", [raw("flow_c", fc)], raw("flow_c", fc).unlink)

    def rewrite(path, f):
        def change():
            x = load_json(path)
            f(x)
            path.write_text(json.dumps(x))
        return change
    basic, chain, plans = BASE / "basic.json", BASE / "chain.json", {n: BASE / n / "plan.json" for n in bd.BATCHES}
    k = bd.key(c["instr"], c["episode"])
    both = lambda: (rewrite(basic, lambda x: x["alive"].remove(k))(), rewrite(plans["cd"], lambda x: x.update(tasks=[t for t in x["tasks"] if bd.key(t["instr"], t["episode"]) != k]))(), raw("cd", c).unlink(), raw("cd", d).unlink())
    attempt("分母少一个（清单、文件都跟着改）", [basic, plans["cd"], raw("cd", c), raw("cd", d)], both)
    attempt("分母改了，清单没改", [basic], rewrite(basic, lambda x: x["alive"].remove(k)))
    gone = next(x for x in bd.stops("basic") if x not in load_json(basic)["alive"])
    attempt("分母多一个", [basic], rewrite(basic, lambda x: x["alive"].append(gone)))
    kc = bd.key(fc["target"], fc["episode"])
    attempt("整串的分母少一个", [chain], rewrite(chain, lambda x: x["alive"].remove(kc)))
    attempt("五批不在同一个提交上", [plans["cd"]], rewrite(plans["cd"], lambda x: x.update(commit="1" * 40)))

    def later(name, t):
        """停点错一步，记录、清单都照错的来：只有由写死的表另算才查得出。"""
        from cerebel.evaluation import stopgo_b_synth as syn
        wrong = dict(t, t=t["t"] + 1)

        def change():
            old = hs.load(raw(name, t))["meta"]
            save(raw(name, t), syn.fake_record(name, wrong), **{x: old[x] for x in ("git_commit", "git_dirty", "ckpt_sha256", "ema", "ema_after", "batch", "fixtures", "scene_name", "start_desc")})
            rewrite(plans[name], lambda x: next(y for y in x["tasks"] if y["file"] == t["file"]).update(t=t["t"] + 1))()
        return [raw(name, t), plans[name]], change
    attempt("基本指令的停点错一步", *later("cd", c))
    attempt("整串的停点错一步", *later("flow_c", fc))
    keep = bs.contrast
    bs.contrast = lambda *a: (lambda r: dict(r, lost=r["lost"] + 1))(keep(*a))
    try:
        attempt("报表算错一个数，另写的脚本对不上", [], lambda: None)
    finally:
        bs.contrast = keep
    return got


SMALL = {"EPISODES": 8, "STARTS": 2, "DROPS": 2, "DRAWS": 500}      # 故意弄错的那些用小批次：每种都要从头核一遍。每个起点 4 个回合：再少，会有重抽里一个还在做的都没有


def synth():
    from cerebel.evaluation import stopgo_b_synth as syn
    batch.need_clean()
    with tempfile.TemporaryDirectory() as d:
        items = syn.items(d)
        small = fake(Path(d) / "small", SMALL)
        items += [(f"小批次：{a}", b, c) for a, b, c in small] + fake(Path(d) / "full", spoil=False)
    ok, lines = all(x for _, x, _ in items), ["# 乙：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" for name, ok, _ in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {c: sub.add_parser(c) for c in ("synth", "run", "alive", "verify", "worker")}
    for p in P.values():
        p.add_argument("--out", default=bd.OUT)
    P["alive"].add_argument("kind", choices=tuple(FROM))
    P["run"].add_argument("--jobs", type=int, default=14)
    for c in ("run", "worker"):
        P[c].add_argument("batch", choices=bd.BATCHES)
    P["worker"].add_argument("i", type=int)
    P["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (synth() if a.cmd == "synth" else run(a.batch, a.jobs) if a.cmd == "run" else alive(a.kind) if a.cmd == "alive" else verify()) else 1)


if __name__ == "__main__":
    main()
