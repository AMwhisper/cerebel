"""新入口 · 甲（放完一律退开，手里有碗不乱接话）的运行入口。设计、种子、判据见 docs/gen2/new_entry.md 第 2～7 节，写死的数在 evaluation/entry_design.py。

    python scripts/gen2_entry.py synth          # 第 6 节第 1、6 条：合成检查；假批次从头走完报表，再故意弄错，核对都要停下 → synth/
    python scripts/gen2_entry.py run same       # 第 6 节第 3 条：新配置、放完接开炉子，30 回合
    python scripts/gen2_entry.py verify same    # 和 G 乙"不停"的旧记录逐位比，只许差写死的那几样 → same/report.*
    python scripts/gen2_entry.py run top        # 柜顶 220 个编号 × 两支；上面没过就拒绝
    python scripts/gen2_entry.py run side       # 炉子、盘子各 44 个编号，只跑新的那支
    python scripts/gen2_entry.py verify main    # 先核第 6 节第 4、5 条，有一条不过就停、不看成败；都过了才看证据够不够、判据、预测，另写的脚本重算一遍对得上，才出表 → main/
第 6 节第 2 条（不用新配置时逐位不变）：scripts/gen2_stopgo.py、gen2_adopt.py 加 --out runs/gen2_entry/regress，和 scripts/refactor/run_golden.sh。

输出在 runs/gen2_entry/（--out 换目录），不覆盖已有的；跑批的办法见 evaluation/batch.py：都在同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
"""
import argparse
import contextlib
import io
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
from cerebel.evaluation import entry_design as ed
from cerebel.evaluation import entry_stats as es
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import SOURCES, TEXT

BASE = Path(ed.OUT)
AGAIN = Path(__file__).with_name("gen2_entry_recount.py")
OTHER = dict(ed.OTHERS)
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs(name):
    for path, what in (("synth/report.json", "合成检查"), *([("same/report.json", "接开炉子的 30 个")] if name in ("top", "side", "main") else [])):
        p = BASE / path
        if not p.exists() or not load_json(p)["passed"]:
            raise SystemExit(f"{what}还没有过，不能往下跑")
        if not batch.same_code(load_json(p)["commit"]):
            raise SystemExit(f"{what}之后改过代码：先重做")


def run(name, n_jobs):
    needs(name)
    for x in ed.BATCHES:
        p = BASE / x / "plan.json"
        if p.exists() and load_json(p)["commit"] != batch.head():
            raise SystemExit(f"几批要在同一个提交上跑：现在的提交和 {x} 的不同")
    return batch.launch(__file__, BASE / name, name, {"design_sha256": ed.DESIGN_SHA256, "tasks": ed.tasks(name)}, n_jobs, ("--out", str(BASE)))


def worker(name, i, n):
    needs(name)
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import entry
    from cerebel.evaluation import stopgo as sg
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = [t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any(specs[k]["text"] != v for k, v in {**{k: TEXT[k] for k in SOURCES}, 8: pd.STOVE, **OTHER}.items()) or specs[8]["goal"] != pd.STOVE_GOAL:
        raise SystemExit("指令与编号对不上")
    scene = LiberoGoalScene(specs[pd.SCENE]["task_id"], substeps=True)
    starts = list(scene.init_states)
    if len(starts) != ed.STARTS:
        raise SystemExit(f"有 {len(starts)} 个起点，应为 {ed.STARTS}")
    for t in todo:
        t0, log = time.time(), sg.SwapLog(scene, pd.STOVE_GOAL)
        r = (entry.run_same if name == "same" else entry.run_next)(scene, kit, t, starts[t["start"]], log)
        meta = dict(info, batch=name, **t, **{a: b for a, b in r.items() if a not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", fixtures="random", pid=os.getpid(), seconds=round(time.time() - t0, 2))
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(t["file"], flush=True)                                # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def digests(seeds, device):
    """{种子: 刚设成这个种子的随机流的摘要}，用和中间层同一种设备。"""
    import torch

    from cerebel.evaluation.redirect import digest
    return {s: digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


def fresh_of(device=None):
    seeds = [t["seed"] + n * es.SEED_STEP for b in ("top", "side") for t in ed.tasks(b) for n in range(3)]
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
    want = {**json.loads(json.dumps(t)), "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name, "fixtures": "random"}
    return rec, [f"{name}/{t['file']}：{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]


def plan_of(name):
    """→ (plan.json, 问题)：清单和设计一样，文件一个不多、一个不少。"""
    plan = load_json(BASE / name / "plan.json")
    bad = [] if plan["tasks"] == json.loads(json.dumps(ed.tasks(name))) else [f"{name}/plan.json 的清单与设计不同"]
    there, want = {str(p.relative_to(BASE / name)) for p in (BASE / name).rglob("*.npz")}, {t["file"] for t in plan["tasks"]}
    return plan, bad + ([f"{name}：多出来或者少了 {sorted(there ^ want)[:3]}"] if there != want else [])


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def cost(name, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return [name, f"{sum(x['ran'] for x in q):,}", f"{steps:,}", q[-1]["jobs"], f"{sum(x['wall'] for x in q):.0f}", f"{size / 2 ** 20:.0f}"]


def same_one(plan, old_root, t):
    rec, bad = load("same", plan, t)
    if bad:
        return {"file": t["file"], "bad": bad, "steps": 0}
    n, d = es.same_check(rec, hs.load(Path(old_root) / t["old"]))
    return {"file": t["file"], "bad": [f"{t['file']}：{x}" for x in d], "steps": n}


def verify_same(n_jobs=14, old_root="."):
    batch.need_clean()
    needs("same")
    plan, bad = plan_of("same")
    with Pool(n_jobs) as pool:
        got = pool.map(partial(same_one, plan, old_root), plan["tasks"])
    bad += [x for g in got for x in g["bad"]]
    items = [("第 6 节第 3 条：新配置，放完接开炉子，和 G 乙“不停”的 30 个旧记录逐位相同；只许差写死的那几样（抬手那 20 步 stage 由 2 变 1；起始区域检查晚 20 步和它的数；多报一次退开了）", not bad, f"{len(got)} 回合、{sum(g['steps'] for g in got):,} 步，不同 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    text = ["# 新配置，放完接开炉子：和现在采用的配置逐位相同", "", *item_table(items)]
    batch.write_new({BASE / "same/report.json": dump({"passed": True, "commit": plan["commit"], "report_commit": batch.head(), "items": plain(items), "rows": got}), BASE / "same/report.md": "\n".join(text) + "\n"})
    print("\n".join(text))
    return True


def check_one(plans, regions, fresh, ident):
    """同一个去向、同一个编号的一支或两支。"""
    name, k, e = ident
    R, X, bad, wrong, n = {}, {}, [], [], Counter()
    for t in plans[name]["index"][k, e]:
        R[t["arm"]], x = load(name, plans[name], t)
        bad += x
    if bad:
        return {"bad": bad, "wrong": [], "count": {}, "steps": {}, "rows": []}
    for w, r in R.items():
        X[w], c, x = es.check(r, regions, fresh)
        n.update(c)
        wrong += [f"{w} {y}" for y in x]
    if not wrong and len(R) == 2:
        c, x = es.pair_check(R["old"], R["new"], X)
        n["两支相同的步"] += c
        wrong += x
    return {"bad": [], "wrong": [f"{ed.NAMES[k]} {e} 号 {x}" for x in wrong], "count": n, "steps": {w: len(r["action_cmd"]) for w, r in R.items()}, "rows": [] if wrong else [es.row_of(R[w], X[w]) for w in R]}


def again(rep, extra=()):
    """另写的脚本从原始记录重算 → (和报表不同的项, 比了几个数)。"""
    p = subprocess.run([sys.executable, str(AGAIN), str(BASE), *extra], capture_output=True, text=True)
    if p.returncode:
        return [f"另写的脚本出错：{p.stderr[-500:]}"], 0
    a, b = json.loads(json.dumps(es.numbers(rep))), json.loads(p.stdout)
    close = lambda x, y: x is y if x is None or y is None else abs(x - y) < 1e-12 if isinstance(x, float) or isinstance(y, float) else x == y
    return [f"{k} 只有一边有" for k in sorted(set(a) ^ set(b))] + [k for k in a if k in b and not close(a[k], b[k])], len(a)


def verify_main(n_jobs=14, device=None, regions=None, extra=()):
    batch.need_clean()                                              # 报表代码也要是提交过的
    needs("main")
    plans, bad = {}, []
    for name in ("top", "side"):
        plans[name], x = plan_of(name)
        bad += x
        index = plans[name]["index"] = {}
        for t in plans[name]["tasks"]:
            index.setdefault((t["target"], t["episode"]), []).append(t)
    if len({p["commit"] for p in plans.values()} | {load_json(BASE / "same/report.json")["commit"]}) != 1:
        bad.append("几批不在同一个提交上")
    fresh, regions = fresh_of(device), regions or load_json(REGIONS_PATH)["instructions"]
    todo = [(name, *i) for name in plans for i in plans[name]["index"]]
    with Pool(n_jobs) as pool:
        got = pool.map(partial(check_one, plans, regions, fresh), todo, chunksize=4)
    bad += [x for g in got for x in g["bad"]]
    wrong, n, steps = [x for g in got for x in g["wrong"]], Counter(), {name: 0 for name in plans}
    for (name, *_), g in zip(todo, got):
        n.update(g["count"])
        steps[name] += sum(g["steps"].values())
    has = lambda *w: not bad and not any(y in x for x in wrong for y in w)
    items = [("5. 回合齐全，一个不多、一个不少；同一个提交，没有未提交的改动；模型、种子、起点", not bad, f"{sum(len(p['tasks']) for p in plans.values()):,} 个记录，提交 {plans['top']['commit'][:7]}，问题 {len(bad)}"),
             ("4. 柜顶 220 对：到停满那一步逐位相同；没走到的，到共同的终点逐位相同，结束的方式只差“说放哪儿时不稳：现在的交还、新的拒绝”", has("两支", "没走到停满", "随机流却不同"), f"{len(plans['top']['index'])} 对，{n['两支相同的步']:,} 步"),
             ("4. 新的那支，抬手的命令从停满那一刻的实测位姿加 6 厘米正着算，逐步限幅，连朝向一起比；没验过 5 厘米之前，移位器一步没走", has("命令和另算的差", "没验过", "抬手"), f"抬了 {n['抬过手']} 次、{n['抬手']:,} 步；移位 {n['移位']:,} 步"),
             ("4. 停住的命令另算；拿稳了说的话、停满时说的下一句，一句没被拒", has("命令和另算的差", "这一层报的", "报的事"), f"停住 {n['停住']:,} 步"),
             ("别的：每个记录照剧情另推一遍，每一步在做什么、手是什么状态、发什么命令、报什么事都一样", not bad and not wrong, f"{sum(steps.values()):,} 步，问题 {len(wrong)}")]
    if bad or wrong:
        return refuse(items, bad + wrong)
    rows = [r for g in got for r in g["rows"]]
    rep = es.report(rows)
    differ, count = again(rep, extra)
    items.append(("5. 另写的脚本从原始记录重算报表里的每一个数", not differ, f"{count} 个数，不同 {len(differ)}"))
    if differ:
        return refuse(items, [f"有 {len(differ)} 个数对不上（只列名字：核对没过，不看成败）", *differ])
    text = ["# 新入口 · 甲：碗放柜顶以后接别的话", "", "## 核对（第 6 节第 4、5 条）", "", *item_table(items), *es.lines(rep, rows), "## 开销", "", *hs.table(["批", "回合", "步", "并发", "秒", "MB"], [cost(name, steps[name]) for name in plans])]
    enough = rep["evidence"]["enough"] and not rep["halt"]
    batch.write_new({BASE / "main/report.json": dump({"passed": bool(enough and rep["tests"]["passed"]), "enough": enough, "commit": plans["top"]["commit"], "report_commit": batch.head(), "items": plain(items), **{k: v for k, v in rep.items() if k != "each"}, "each": {ed.SHORT[t]: v for t, v in rep["each"].items()}, "rows": rows}), BASE / "main/report.md": "\n".join(text) + "\n"})
    print("\n".join(text))
    return True


# ======================================================================
# 合成检查、假批次
# ======================================================================
def fake_one(root, name, commit, t):
    from cerebel.evaluation import entry_synth as syn
    save(Path(root) / name / t["file"], syn.fake_record(name, t), git_commit=commit, git_dirty=False, ckpt_sha256="x", ema="y", ema_after="y", batch=name, fixtures="random", scene_name="假的", start_desc=f"起点 {t['start']}")


def fake_old(root, t):
    """G 乙那份旧记录，也用假的。"""
    from cerebel.evaluation import stopgo_b_synth as sy
    x = {k: v for k, v in t.items() if k != "old"}
    save(Path(root) / t["old"], sy.fake_record("flow", dict(x, arm="A")), git_commit="旧的", git_dirty=False, ckpt_sha256="x", ema="y", ema_after="y", batch="flow", fixtures="random", scene_name="假的", start_desc=f"起点 {t['start']}")


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False, default=lambda v: v.item())))


def fake_batch(pool, name):
    T, commit = ed.tasks(name), batch.head()
    pool.starmap(fake_one, [(str(BASE), name, commit, t) for t in T], chunksize=4)
    (BASE / name / "plan.json").write_text(json.dumps({"tasks": T, "commit": commit, "ckpt_sha256": "x", "ema": "y"}))
    (BASE / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14, "ran": len(T)}))


def threads():
    import torch
    torch.set_num_threads(1)


def fake(root, scale=None, n_jobs=14, spoil=True):
    """假批次从头走完：接开炉子 → 核对 → 柜顶、炉子和盘子 → 核对、报表、重算；再故意弄错一处，核对都要停下、不写报表。scale：缩小的规模。→ [(名称, 过不过, 说明)]"""
    global BASE
    from cerebel.evaluation import entry_synth as syn
    keep, const, out, said = BASE, {k: getattr(ed, k) for k in ("N_TOP", "N_SIDE", "NEED_PAIRS", "NEED_EACH", "SAME")}, [], io.StringIO()
    BASE = Path(root)
    for k, v in (scale or {}).items():
        setattr(ed, k, v)
    ed.SAME = fake_same(ed.SAME)
    extra = [y for k in ("N_TOP", "N_SIDE", "NEED_PAIRS", "NEED_EACH") for y in (f"--{k.lower()}", str(getattr(ed, k)))]
    ok = lambda: verify_main(n_jobs, "cpu", syn.regions(), extra)
    try:
        (BASE / "synth").mkdir(parents=True, exist_ok=True)
        (BASE / "synth/report.json").write_text(json.dumps({"passed": True, "commit": batch.head()}))
        with contextlib.redirect_stdout(said), Pool(n_jobs, initializer=threads) as pool:
            fake_batch(pool, "same")
            pool.starmap(fake_old, [(str(BASE / "旧的"), t) for t in ed.tasks("same")])
            first = verify_same(n_jobs, BASE / "旧的")
            fake_batch(pool, "top")
            fake_batch(pool, "side")
        caught = spoils(ok) if spoil else {}
        with contextlib.redirect_stdout(said):
            went = first and ok()
        text = (BASE / "main/report.md").read_text() if went else said.getvalue()[-2500:]
        rep = load_json(BASE / "main/report.json") if went else None
        n = sum(1 for _ in BASE.rglob("*.npz"))
        out.append((f"假批次从头走完报表（{n:,} 个假记录）", bool(went) and all(x in text for x in ("## 证据够不够", "## 判据", "## 预测", "## 只描述", "## 逐个列", "## 没走到停满的", "## 开销")) and len(rep["predictions"]) == 10, "接开炉子的比法、核对、评分、另写的脚本重算都走通" if went else text))
        if spoil:
            out.append(("假批次里故意弄错一处，核对都停下、不写报表", all(caught.values()), f"{len(caught)} 种，没停下的 {[k for k, v in caught.items() if not v]}：" + "、".join(caught)))
    finally:
        BASE = keep
        for k, v in const.items():
            setattr(ed, k, v)
    return out


def fake_same(same):
    """假场景里，每个去向抬过手、退开了的最小 10 个。"""
    from cerebel.evaluation import stopgo_b_design as bd
    from cerebel.evaluation import stopgo_b_synth as sy
    T = [t for t in bd.tasks("flow") if t["episode"] < 40]
    with Pool(14, initializer=threads) as pool:
        ends = pool.starmap(sy.fake_record, [("flow", t) for t in T], chunksize=4)
    return {k: tuple(t["episode"] for t, r in zip(T, ends) if t["target"] == k and r["meta"]["lifts"] and r["meta"]["finish"] != "handback:not_clear")[:10] for k in same}


def spoils(ok):
    """→ {弄错了什么: 停下了没有}。每种改完试一遍，再改回来。"""
    got, plans = {}, {n: BASE / n / "plan.json" for n in ("top", "side")}
    T = load_json(plans["top"])["tasks"]
    raw = lambda name, t: BASE / name / t["file"]
    whole = next(t["episode"] for t in T if t["arm"] == "new" and hs.load(raw("top", t))["meta"]["finish"] == "plan_complete" and hs.load(raw("top", t))["pred5"][-1])
    new, old = (next(t for t in T if (t["arm"], t["episode"]) == (w, whole)) for w in ("new", "old"))
    s = hs.load(raw("top", new))["meta"]["lifts"][0]["step"]        # 停满那一步
    side = load_json(plans["side"])["tasks"][0]

    @contextlib.contextmanager
    def files(*paths):
        was = {p: p.read_bytes() for p in paths}
        try:
            yield
        finally:
            for p, b in was.items():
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

    def rewrite(path, f):
        def change():
            x = load_json(path)
            f(x)
            path.write_text(json.dumps(x))
        return change
    bump = lambda k, i: lambda r: r[k].__setitem__(i, np.nextafter(r[k][i], np.inf))
    attempt("停满以前的状态差一位", *record("top", old, bump("state_obj_pos", (s, 2, 1))))
    attempt("抬手的命令", *record("top", new, lambda r: r["action_cmd"].__setitem__((s + 6, 2), r["action_cmd"][s + 6, 2] + 1e-6)))
    attempt("停住的命令", *record("top", new, lambda r: r["action_cmd"].__setitem__((s - 6, 1), 1e-6)))
    attempt("没验过就移位", *record("top", new, lambda r: r["phase"].__setitem__(s + 10, 1)))
    attempt("停满那一步的谓词", *record("top", new, lambda r: r["pred5"].__setitem__(s - 20 - 41, not r["pred5"][s - 20 - 41])))
    attempt("随机流", *record("side", side, lambda r: r["meta"]["samples"][0].update(noise="x")))
    attempt("拒了一句拿稳了说的话", *record("top", new, lambda r: r["meta"]["layer"].append({"kind": "refused", "step": s, "text": "x", "info": {}})))
    attempt("没有提交干净", *record("side", side, lambda r: r["meta"].update(git_dirty=True)))
    attempt("少一个回合", [raw("top", old)], raw("top", old).unlink)
    attempt("多一个回合", [raw("side", side)], lambda: shutil.copy(raw("side", side), raw("side", side).with_name("多的.npz")))
    raw("side", side).with_name("多的.npz").unlink()
    attempt("种子错了", [raw("top", old), plans["top"]], lambda: (record("top", old, lambda r: r["meta"].update(seed=1))[1](), rewrite(plans["top"], lambda x: next(t for t in x["tasks"] if t["file"] == old["file"]).update(seed=1))()))
    attempt("几批不在同一个提交上", [plans["side"]], rewrite(plans["side"], lambda x: x.update(commit="1" * 40)))
    attempt("下一句的次序", [plans["top"]], rewrite(plans["top"], lambda x: x["tasks"][0].update(then=[pd.PICK])))
    keep = es.tally
    es.tally = lambda g: (lambda v: dict(v, touch=v["touch"] + 1))(keep(g))
    try:
        attempt("报表算错一个数，另写的脚本对不上", [], lambda: None)
    finally:
        es.tally = keep
    return got


SMALL = {"N_TOP": 33, "N_SIDE": 11, "NEED_PAIRS": 20, "NEED_EACH": 1}      # 故意弄错的那些用小批次：每种都要从头核一遍


def synth():
    from cerebel.evaluation import entry_synth as syn
    batch.need_clean()
    with tempfile.TemporaryDirectory() as d:
        items = syn.items(d)
        items += [(f"小批次：{a}", b, c) for a, b, c in fake(Path(d) / "small", SMALL)] + fake(Path(d) / "full", spoil=False)
    ok, lines = all(x for _, x, _ in items), ["# 甲：合成检查和假批次", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" for name, ok, _ in items))
    return ok


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {c: sub.add_parser(c) for c in ("synth", "run", "verify", "worker")}
    for p in P.values():
        p.add_argument("--out", default=ed.OUT)
    P["run"].add_argument("--jobs", type=int, default=14)
    P["verify"].add_argument("what", choices=("same", "main"))
    for c in ("run", "worker"):
        P[c].add_argument("batch", choices=ed.BATCHES)
    P["worker"].add_argument("i", type=int)
    P["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (synth() if a.cmd == "synth" else run(a.batch, a.jobs) if a.cmd == "run" else verify_same() if a.what == "same" else verify_main()) else 1)


if __name__ == "__main__":
    main()
