"""对准（J）的运行入口。设计、判据、登记见 docs/gen2/align.md，写死的数在 evaluation/align_design.py。

    python scripts/gen2_align.py synth          # 合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → synth/
    python scripts/gen2_align.py run old        # 12 个回归：做法选"现在"，照那时的手续重跑「把手感还回去」的 A，和旧记录逐列比 → old/report.json
    （golden 用 scripts/refactor/run_golden.sh runs/refactor_golden/gen2_align；verify 会核）
    python scripts/gen2_align.py run here       # 原位三支，4,000 回合；上面两样没过就拒绝
    python scripts/gen2_align.py run moved      # 挪了的四支，2,200 回合
    python scripts/gen2_align.py verify         # 先核设计第 6 节，有一条不过就停、不看成败；都过了才算分，另写的脚本重算一遍对得上，才出表 → main/

输出在 runs/gen2_align/（--out 换目录），不覆盖已有的；跑批的办法见 evaluation/batch.py：几批都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
十个方向都挪不成的编号也存一个文件，只有说明，没有逐步记录。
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

from cerebel.config import ROOT, Config
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, THING, arm
from cerebel.evaluation.batch import load_json

BASE = Path(ad.OUT)
GOLDEN = ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_align")
AGAIN = Path(__file__).with_name("gen2_align_recount.py")
AFTER = {"old": (), "here": ("old",), "moved": ("old", "here")}     # 哪几批要先跑完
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
# 运行
# ======================================================================
def run(name, n_jobs):
    needs()
    for x in AFTER[name]:
        p = BASE / x / "plan.json"
        if not p.exists() or batch.missing(BASE / x, load_json(p)["tasks"]):
            raise SystemExit(f"{x} 还没有跑完")
        if load_json(p)["commit"] != batch.head():
            raise SystemExit(f"几批要在同一个提交上跑：现在的提交和 {x} 的不同")
    if name != "old":
        if not (load_json(BASE / "old/report.json")["passed"] if (BASE / "old/report.json").exists() else False):
            raise SystemExit("12 个回归还没有过")
        if not golden_same()[0]:
            raise SystemExit("golden 还没有录，或者和参考不同")
    ok = batch.launch(__file__, BASE / name, name, {"design_sha256": ad.DESIGN_SHA256, "tasks": ad.tasks(name)}, n_jobs, ("--out", str(BASE)))
    return ok and (name != "old" or old_same())


def old_same():
    """12 个回归和旧记录逐列比 → 全相同没有；写 old/report.json。"""
    plan, bad, steps, chunks = load_json(BASE / "old/plan.json"), [], 0, 0
    for t in plan["tasks"]:
        rec = hs.load(BASE / "old" / t["file"])
        d = st.same_as_old(rec, hs.load(Path(ad.OLD) / "a" / t["file"]))
        bad += [f"{t['file']}：{d[:5]}"] if d else []
        steps, chunks = steps + len(rec["action_cmd"]), chunks + len(rec["meta"]["feeds"])
    p = BASE / "old/report.json"
    if not p.exists():
        batch.write_new({p: dump({"passed": not bad and len(plan["tasks"]) == 12, "commit": plan["commit"], "n": len(plan["tasks"]), "steps": steps, "chunks": chunks, "bad": bad})})
    print(f"12 个回归：{len(plan['tasks'])} 个、{steps:,} 步、{chunks} 次采样，和旧记录不同的 {len(bad)} 个 {bad[:3] or ''}")
    return not bad


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import align as al
    from cerebel.evaluation.pause import PauseLog
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    scene, at = None, None
    for t in todo:
        t0, k = time.time(), t["instr"]
        if specs[k]["task_id"] != t["scene"]:
            raise SystemExit("指令与编号、场景对不上")
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at = LiberoGoalScene(specs[k]["task_id"], substeps=True), t["scene"]
        if len(scene.init_states) != ad.STARTS:
            raise SystemExit(f"{t['file']} 有 {len(scene.init_states)} 个起点，应为 {ad.STARTS}")
        sc = scene if name == "old" else al.place(scene, t, specs[k]["goal"])      # 回归照那时的手续，不走摆场景那一套
        log = PauseLog(sc)
        who = lambda: dict(info, batch=name, **t, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", fixtures="random", pid=os.getpid(), seconds=round(time.time() - t0, 2))
        try:
            r, full = al.run(sc, kit, t, specs[k]["text"], [s["goal"] for s in specs], scene.init_states[t["start"]], None, log)
        except al.NoPlace as x:
            batch.save_once(out / t["file"], {"meta": np.array(json.dumps(dict(who(), placed=x.told, nowhere=True), ensure_ascii=False))}, i)
        else:
            meta = dict(who(), **{a: b for a, b in r.items() if a not in t}, **({} if name == "old" else {"placed": sc.told}))
            batch.save_once(out / t["file"], {**log.arrays(meta), **full}, i)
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
    seeds = sorted({t["seed"] for t in ad.tasks("here")})
    if device is not None:
        return digests(seeds, device)
    with get_context("spawn").Pool(1) as one:                       # 另起进程用显卡：这个进程后面还要 fork
        return one.apply(digests, (seeds, "cuda"))


def words():
    """另拼五样要的：每条指令的向量、名字的向量。只读模型文件里存的，不建模型、不用显卡。"""
    import torch

    from cerebel.envs.libero import instruction_specs
    from cerebel.evaluation import handoff_design as hd
    ck = torch.load(hd.CKPT, map_location="cpu", weights_only=False)
    vec = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    return [np.asarray(vec[s["text"]]) for s in instruction_specs()], {k: np.asarray(v) for k, v in ck["name_embeddings"].items()}


def feeds_of(rec, say):
    """这个记录每次采样喂的，和另拼的逐位比 → 问题。"""
    import torch

    from cerebel.evaluation.align_replay import feeds_check
    torch.set_num_threads(1)
    return feeds_check(rec, torch.from_numpy(say[0][rec["meta"]["instr"]]), say[1] and {k: torch.from_numpy(v) for k, v in say[1].items()}, Config())


def places():
    from cerebel.evaluation.align_replay import old_places, places_check
    return places_check(old_places(Config()))


def load(name, plan, t):
    """读一个记录并核来源 → (记录或 None, 问题)。"""
    p = BASE / name / t["file"]
    if not p.exists():
        return None, [f"{name}/{t['file']} 没有"]
    rec = hs.load(p)
    want = {**json.loads(json.dumps(t)), "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name, "fixtures": "random", "start_desc": f"init_states[{t['start']}]"}
    return rec, [f"{name}/{t['file']}：{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]


def check_group(plans, table, fresh, say, ident):
    """同一个编号的几支 → 一份小结。say：另拼五样要的（words）。"""
    k, e = ident
    R, lost, bad = {}, {}, []
    for name in ("here", "moved"):
        for t in plans[name]["index"].get(ident, ()):
            rec, x = load(name, plans[name], t)
            bad += x
            if rec is not None:
                w = arm(t["layout"], t["way"])
                (lost if rec["meta"].get("nowhere") else R)[w] = rec["meta"]["placed"] if rec["meta"].get("nowhere") else rec
    out = {"bad": bad, "wrong": [], "fed": [], "let": [], "swap": [], "count": Counter(), "steps": Counter(), "row": None}
    if bad:
        return out
    n, wrong, let = st.group_check(R, lost, table, fresh, k, e)
    out["let"] = let
    out["wrong"] = [f"#{k} {e} 号 {x}" for x in wrong]
    if wrong:
        return out
    out["fed"] = [f"#{k} {e} 号 {w} {x}" for w, r in R.items() for x in feeds_of(r, say)]
    n.update(采样=sum(len(r["meta"]["feeds"]) for r in R.values()), 换过=sum(len(r["meta"]["feeds"]) for w, r in R.items() if w.endswith(ALIGN)), 挪手=sum(len(r["meta"]["moves"]) for r in R.values()), 放过的=len(let), 挪不成的=len(lost))
    F = {w: st.facts(r) for w, r in R.items()}                      # 两局对调，共同步不变
    for w in (NOW, ALIGN):
        a, b = arm(GOAL, w), arm(HERE, w)
        if a in R:
            x, y = st.common(R[a], R[b], F[a], F[b]), st.common(R[b], R[a], F[b], F[a])
            n["对调"] += 1
            if x[0] != y[0] or x[2] != y[2] or {x[1], y[1]} not in ({None}, {"同时"}, {"挪了的", "原位的"}):
                out["swap"].append(f"#{k} {e} 号 {w} 对调以后共同步变了：{x}，{y}")
    out.update(count=n, steps=Counter({("here" if w.startswith(HERE) else "moved"): 0 for w in R}), row=None if out["fed"] or out["swap"] else st.row_of(R, lost, k, e))
    for w, r in R.items():
        out["steps"]["here" if w.startswith(HERE) else "moved"] += len(r["action_cmd"])
    return out


def golden_same():
    """golden 10 组和 ref 逐步比 → (相同没有, 说明)。"""
    if not Path(GOLDEN[1]).exists():
        return False, "golden 还没有录"
    p = subprocess.run(["bash", str(Path(ROOT) / "scripts/refactor/check_golden.sh"), *GOLDEN], capture_output=True, text=True, env=dict(os.environ, PYTHON=sys.executable))
    same = sum(x.startswith("相同") for x in p.stdout.splitlines())
    steps = sum(int(x.split("个回合、")[1].split(" 步")[0]) for x in p.stdout.splitlines() if "个回合、" in x)
    return p.returncode == 0 and same == 10, f"{same} 组、{steps:,} 步相同"


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def again(rep, extra=()):
    """另写的脚本从原始记录重算 → (和报表不同的项, 几个数)。"""
    p = subprocess.run([sys.executable, str(AGAIN), str(BASE), *extra], capture_output=True, text=True)
    if p.returncode:
        return [f"另写的脚本出错：{p.stderr[-500:]}"], 0
    a, b = json.loads(json.dumps(st.numbers(rep), default=lambda v: v.item())), json.loads(p.stdout)
    close = lambda x, y: x is not None and y is not None and abs(x - y) < 1e-9 if isinstance(x, float) or isinstance(y, float) else x == y
    return [f"{k} 只有一边有" for k in sorted(set(a) ^ set(b))] + [f"{k}：报表 {a[k]}，另算 {b[k]}" for k in a if k in b and not close(a[k], b[k])], len(a)


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


def verify(n_jobs=14, device=None, say=None, golden=golden_same, extra=()):
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs()
    plans, bad = {}, []
    for name in ad.BATCHES:
        plan = plans[name] = load_json(BASE / name / "plan.json")
        if plan["tasks"] != json.loads(json.dumps(ad.tasks(name))):
            bad.append(f"{name}/plan.json 的清单与设计不同")
        index = plan["index"] = {}
        for t in plan["tasks"]:
            index.setdefault((t["instr"], t["episode"]), []).append(t)
        there, want = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}, {t["file"] for t in plan["tasks"]}
        bad += [f"{name}：多出来或者少了 {sorted(there ^ want)[:3]}"] if there != want else []
    old = load_json(BASE / "old/report.json")
    if len({p["commit"] for p in plans.values()} | {old["commit"]}) != 1:
        bad.append("几批不在同一个提交上")
    table = 2 * np.pi * np.random.default_rng(ad.ANGLE_SEED).random((11, 400, 2, 10))      # 方向表另外重新生成，不读存的那份
    fresh, say, ids = fresh_of(device), say or words(), [(k, e) for k in ad.INSTR for e in range(ad.MANY)]
    with Pool(n_jobs) as pool:
        got = pool.map(partial(check_group, plans, table, fresh, say), ids, chunksize=4)
    bad += [x for r in got for x in r["bad"]]
    wrong, fed, swap, let = ([x for r in got for x in r[w]] for w in ("wrong", "fed", "swap", "let"))
    n, steps = Counter(), Counter()
    for r in got:
        n.update(r["count"])
        steps.update(r["steps"])
    has = lambda *w: not bad and not any(any(y in x for y in w) for x in wrong)
    gold, about = golden()
    far, most = places()
    start, hand = ("起点", "挪的不是", "没有照次序", "挪的向量", "落稳以后", "挪不成的", "原位却挪了", "该有的几支"), ("挪手", "停前", "队列", "停住的命令", "停的步", "挪了", "爪子", "策略被叫", "重新算的任务步", "随机流", "采样的步")
    items = [("8. 齐全；同一个提交，没有未提交的改动；模型、种子、起点", not bad, f"{sum(len(p['tasks']) for p in plans.values()):,} 个记录（挪不成的只有说明 {n['挪不成的']}），提交 {plans['here']['commit'][:7]}，问题 {len(bad)}"),
             ("1. 开关关着：12 个旧的 A 重跑，和旧记录逐列相同；golden 10 组不变", old["passed"] and gold, f"{old['n']} 个、{old['steps']:,} 步、{old['chunks']} 次采样，不同 {len(old['bad'])}；golden {about}"),
             ("2. 起点：原位三支逐位相同；同布局两种做法逐位相同，挪的是同一个向量；挪了的和原位的只差那一样", has(*start), f"{n['起点 原位']:,} + {n['起点 同布局']:,} + {n['起点 挪没挪']:,} 次比；照登记 j 放过 {len(let)} 次，都是 #9 的 {sorted({e % ad.STARTS for _, e, *_ in let})} 号起点" if let else f"{n['起点 原位']:,} + {n['起点 同布局']:,} + {n['起点 挪没挪']:,} 次比"),
             ("3. 每一次真正喂给模型的五样，和从记录另拼的逐位相同；真的历史没有变", not bad and not fed and has("真的历史", "喂的"), f"{n['采样']:,} 次采样，其中对准的 {n['换过']:,} 次，不同 {len(fed)}"),
             ("4. 每次挪手的账、停几步、命令另算都对得上；爪子的命令全是 0，策略没被叫，队列是空的；原位三支在同样的任务步重新算，同一次随机流", has(*hand), f"挪手 {n['挪手']:,} 次，随机流 {n['随机流']:,} 次"),
             ("6. 拿起来、第二次挪在第几步，照设计从记录另推；两局对调，共同步不变", has("照设计推") and not swap, f"对调 {n['对调']:,} 对，不同 {len(swap)}"),
             ("7. 老地方从那 48 条示教另算，和写死的差不到 0.01 毫米", not far, f"差最多 {most:.4f} 毫米"),
             ("别的：每个记录自己前后对得上", not bad and not wrong, f"{sum(steps.values()):,} 步，问题 {len(wrong)}")]
    if bad or wrong or fed or swap or far or not all(ok for _, ok, _ in items):
        return refuse(items, bad + wrong + fed + swap + far)
    rows = [r["row"] for r in got]
    rep = st.report(rows)
    differ, count = again(rep, extra)
    items.append(("6、8. 另写的脚本从原始记录重算第 5 节的每一个数，共同步的四件事另数一遍、对调再算一遍", not differ, f"{count} 个数，不同 {len(differ)}"))
    if differ:
        return refuse(items, [f"有 {len(differ)} 个数对不上（不列出来：核对没过，不看成败）", *[x.split("：")[0] for x in differ]])
    use = [cost("old", old["steps"]), cost("here", steps["here"]), cost("moved", steps["moved"])]
    text = ["# 对准（J）", "", "## 核对（设计第 6 节；第 5、9 条是合成检查，见 synth/）", "", *item_table(items), *st.lines(rep, let), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], use)]
    batch.write_new({BASE / "main/report.json": dump({"passed": rep["passed"], "commit": plans["here"]["commit"], "report_commit": batch.head(), "items": plain(items), **rep, "let": let, "rows": rows}), BASE / "main/report.md": "\n".join(text) + "\n"})
    print("\n".join(text), f"全部的表见 {BASE / 'main/report.md'}", sep="\n")
    return True


# ======================================================================
# 合成检查、假批次
# ======================================================================
SMALL = {"MANY": 40, "FEW": 20, "STARTS": 10, "DRAWS": 400, "PAIRS": 10, "SPREAD": 5}      # 故意弄错时用缩小的规模


def threads():
    import torch
    torch.set_num_threads(1)


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_one(root, name, commit, t):
    from cerebel.evaluation import align as al
    from cerebel.evaluation import align_synth as syn
    info = {"git_commit": commit, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "batch": name, "fixtures": "random", "scene_name": "假的", "start_desc": f"init_states[{t['start']}]"}
    try:
        save(Path(root) / name / t["file"], syn.play(t, raw=name == "old"), **info)
    except al.NoPlace as x:
        save(Path(root) / name / t["file"], {"meta": dict(t, placed=x.told, nowhere=True)}, **info)
    if name == "old":
        save(Path(ad.OLD) / "a" / t["file"], syn.play_old(t), **dict(info, git_commit="旧的", batch="a"))


def fake_batch(pool, name):
    T, commit = ad.tasks(name), batch.head()
    pool.starmap(fake_one, [(str(BASE), name, commit, t) for t in T], chunksize=4)
    (BASE / name / "plan.json").write_text(json.dumps({"tasks": T, "commit": commit, "ckpt_sha256": "x", "ema": "y"}))
    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(T)}))


def fake(root, scale=None, n_jobs=14, spoil=True):
    """假批次从头走完：回归 → 原位 → 挪了的 → 核对、报表、重算；再故意弄错一处，核对都要停下、不写报表。scale：缩小的规模。→ [(名称, 过不过, 说明)]"""
    global BASE
    import contextlib
    import io

    from cerebel.evaluation import align_synth as syn
    keep, const = BASE, {k: getattr(ad, k) for k in (*SMALL, "OLD")}
    more = [y for k, v in (scale or {}).items() for y in (f"--{k.lower()}", str(v))]
    say = [syn.VEC[t] for t in syn.ps.TEXTS], None
    ok = lambda **kw: verify(n_jobs, "cpu", say, lambda: (True, "假的"), more, **kw)
    BASE, out, said = Path(root), [], io.StringIO()
    for k, v in {**(scale or {}), "OLD": str(Path(root) / "旧的")}.items():
        setattr(ad, k, v)
    try:
        (BASE / "synth").mkdir(parents=True, exist_ok=True)
        (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
        with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
            fake_batch(pool, "old")
            old_same()
            fake_batch(pool, "here")
            fake_batch(pool, "moved")
        quiet = said.getvalue()
        caught = spoils(ok) if spoil else {}
        with contextlib.redirect_stdout(said):
            went = ok()
        text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-3000:]
        rep = load_json(BASE / "main/report.json") if went else None
        n = sum(1 for _ in BASE.rglob("*.npz"))
        heads = ("## 第 1 问", "旁证", "## 三条判据", "## 事先说好怎么读", "## 预测", "## 三件事", "## 每条指令每种做法", "## 停的代价", "## 照 E1", "## 没做成的分四样", "## 每次挪手", "## 碰到别的东西", "## 挪不成的编号", "## 开销")
        out.append((f"假批次从头走完报表（{n:,} 个假记录）", went and all(x in text for x in heads) and len(rep["predictions"]) == 13 and "做成" not in quiet, f"核对、评分、另写的脚本重算 {rep['items'][-1][2]} 都走通；跑批、回归的时候不露成败" if went else text))
        if spoil:
            out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(caught.values()), f"{len(caught)} 种，没停下的 {[k for k, v in caught.items() if not v]}：" + "、".join(caught)))
    finally:
        BASE = keep
        for k, v in const.items():
            setattr(ad, k, v)
    return out


def spoils(ok):
    """→ {弄错了什么: 停下了没有}。每种改完试一遍，再改回来。"""
    import contextlib
    import io
    from unittest import mock

    from cerebel.evaluation import align_synth as syn
    got, T = {}, {(b, arm(t["layout"], t["way"]), t["instr"], t["episode"]): BASE / b / t["file"] for b in ("here", "moved") for t in load_json(BASE / b / "plan.json")["tasks"]}
    raw = lambda w, k, e: T["here" if w.startswith(HERE) else "moved", w, k, e]

    def attempt(what, paths=(), change=lambda: None, patch=contextlib.nullcontext):
        was = {p: p.read_bytes() for p in paths}
        change()
        try:
            with contextlib.redirect_stdout(io.StringIO()), patch():
                went = ok()
        except SystemExit:
            went = False
        got[what] = not went and not (BASE / "main").exists()
        shutil.rmtree(BASE / "main", ignore_errors=True)            # 没停下的会写出报表：在临时目录里，删掉再试下一种
        for p, b in was.items():
            p.write_bytes(b)

    def record(p, f):
        def change():
            rec = hs.load(p)
            f(rec)
            save(p, rec)
        return [p], change

    def rewrite(p, f):
        def change():
            x = load_json(p)
            f(x)
            p.write_text(json.dumps(x))
        return [p], change
    tiny = lambda v: np.nextafter(v, np.inf)
    nudge = lambda key, *at: lambda r: r[key].__setitem__(at, tiny(r[key][at]))
    a, b, s, g = raw(arm(HERE, ALIGN), 9, 3), raw(arm(GOAL, ALIGN), 9, 3), raw(arm(HERE, "stop"), 7, 3), raw(arm(GOAL, NOW), 9, 3)
    second = lambda r: r["meta"]["moves"][1]
    attempt("对准以后，停着时的命令", *record(a, lambda r: r["action_cmd"].__setitem__((5, 0), r["action_cmd"][5, 0] + 1e-6)))
    attempt("挪手的时候爪子发了命令", *record(b, lambda r: r["action_cmd"].__setitem__((second(r)["step"] + 3, 6), -1.0)))
    attempt("记下的实际挪了多少", *record(b, lambda r: second(r)["got"].__setitem__(0, second(r)["got"][0] + 1e-6)))
    attempt("记下的停了几步", *record(b, lambda r: second(r).update(held=second(r)["held"] + 1)))
    attempt("停的那一刻队列不是空的", *record(s, lambda r: r["meta"]["moves"][1].update(queue=3)))
    attempt("第二次早停了一步", *record(b, lambda r: second(r).update(step=second(r)["step"] - 1)))
    attempt("喂的手", *record(a, lambda r: r["meta"]["feeds"][2].update(proprio="x")))
    attempt("喂的东西", *record(a, lambda r: r["fed_things"].__setitem__((1, 0, 0, 0), tiny(r["fed_things"][1, 0, 0, 0]))))
    attempt("真的历史", *record(b, lambda r: r["meta"]["samples"][-1].update(hist="x")))
    attempt("随机流", *record(s, lambda r: r["meta"]["samples"][3].update(noise="x")))
    attempt("原位几支的起点", *record(s, nudge("state_obj_pos", 0, 2, 0)))
    attempt("挪了的，别的东西也动了", *record(g, nudge("state_obj_pos", 0, 1, 0)))
    attempt("挪了的，手的起点也动了", *record(g, nudge("state_eef_pos", 0, 1)))
    lean = [raw(arm(GOAL, w), 9, 6) for w in (NOW, ALIGN)]          # 碗靠着盘子的那个起点：超过 2 毫米就不放过

    def slip():
        for p in lean:
            record(p, lambda r: (r["state_obj_pos"][0, 0].__setitem__(1, r["state_obj_pos"][0, 0, 1] + 0.0021), r["meta"]["samples"][0].update(hist=st.rs.history_digest(r, 1))))[1]()
    attempt("靠着盘子的碗差得超过 2 毫米", lean, slip)
    here9 = raw(arm(HERE, NOW), 9, 6)
    attempt("没有靠着，却不一样", *record(here9, lambda r: r["meta"]["placed"].update(beside={k: [] for k in r["meta"]["placed"]["beside"]})))
    attempt("两种做法挪的方向不同", *record(b, lambda r: r["meta"]["placed"]["offset"].__setitem__(0, r["meta"]["placed"]["offset"][0] + 1e-9)))
    attempt("没有取第一个过的", *record(g, lambda r: r["meta"]["placed"]["tries"][-1].update(why="碰着")))
    attempt("谓词", *record(g, lambda r: r["own"].__setitem__(2, 1 - r["own"][2])))
    attempt("没有提交干净", *record(a, lambda r: r["meta"].update(git_dirty=True)))
    attempt("少一个回合", [s], s.unlink)
    lost = raw(arm(THING, NOW), 1, syn.NOWHERE[0])
    attempt("挪不成的，两种做法说的不一样", *record(lost, lambda r: r["meta"]["placed"]["tries"][0].update(why="别的")))
    attempt("12 个回归没有过", *rewrite(BASE / "old/report.json", lambda x: x.update(passed=False)))
    attempt("不在同一个提交上", *rewrite(BASE / "old/report.json", lambda x: x.update(commit="别的")))
    attempt("清单少一个", *rewrite(BASE / "moved/plan.json", lambda x: x["tasks"].pop()))
    # 数法弄错的：核对记录看不出来，靠另写的脚本
    for what in ("挪不成的编号算进了分母", "老地方用了测试的起点", "接触只从提起来以后查", "奶酪碰碗找错了列", "量不出来的记成了 0", "拿各自事件的状态当共同步"):
        attempt(what, patch=dict(syn.FAULTS)[what])
    attempt("碰没碰到漏了手臂", patch=lambda: mock.patch.object(st, "ROBOT", ("gripper0",)))
    attempt("对照")
    got["对照：没有弄错的，照样走完"] = not got.pop("对照")
    return got


def synth():
    from cerebel.evaluation import align_synth as syn
    batch.need_clean()
    items = syn.items()
    with tempfile.TemporaryDirectory() as d:
        items += fake(Path(d) / "small", SMALL)
    with tempfile.TemporaryDirectory() as d:
        items += [(f"{a}，正式的规模", b, c) for a, b, c in fake(Path(d) / "whole", spoil=False)]
    ok, lines = all(x for _, x, _ in items), ["# J：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    parsers = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in parsers.values():
        p.add_argument("--out", default=ad.OUT)
    parsers["run"].add_argument("--jobs", type=int, default=14)
    for c in ("run", "worker"):
        parsers[c].add_argument("batch", choices=ad.BATCHES)
    parsers["worker"].add_argument("i", type=int)
    parsers["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (run(a.batch, a.jobs) if a.cmd == "run" else {"synth": synth, "verify": verify}[a.cmd]()) else 1)


if __name__ == "__main__":
    main()
