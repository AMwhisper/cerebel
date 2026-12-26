"""把"放完先抬手"写进「拿起、停住」的流程 · 核对的运行入口（任务与结果见 docs/gen2/retreat.md"写进流程"一节；清单在 evaluation/adopt_design.py）。

    python scripts/gen2_adopt.py synth      # 第 1 条：合成检查（adopt_synth、edge_synth），不开仿真 → synth/
    python scripts/gen2_adopt.py teach      # 重新教一遍卡片和口令，校验值要和 C 那时的相同 → system/
    python scripts/gen2_adopt.py run        # 第 2～5 条的 105 回合；上面两样没过就拒绝 → run/
    python scripts/gen2_adopt.py verify     # 依次与旧记录逐位比，有一条不过就停 → run/report.json

每一条都可以加 --out <目录>，换一个输出目录：之后改过 runtime/pickwait.py，要把同一套核对重做一遍时用（修两处边角那次是 runs/gen2_retreat_fix）。
默认输出在 runs/gen2_retreat_adopt/，不覆盖已有的；跑批的办法见 evaluation/batch.py。只核一致，不算成功率。以后用采用的流程的新入口：run_pickwait(..., **pickwait_flow.FLOW)。
"""
import argparse
import json
import os
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from cerebel.config import ROOT
from cerebel.evaluation import adopt_design as ad
from cerebel.evaluation import adopt_stats as st
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import retreat_design as rd
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import SOURCES, TEXT

BASE, OLD_SYSTEM = Path(ad.OUT), Path(ad.OLD_C) / "system"
WHAT = {"synth/report.json": "合成检查", "system/teach.json": "教卡片"}
ITEMS = (("2", ("off", "off_card"), "关着：与 C 的旧记录从头到尾逐位相同"), ("3", ("on",), "打开、明说：与 E 的退开从头到尾逐位相同"), ("4", ("on_card",), "打开、照卡片，教和用是两个进程：与 E 的退开从头到尾逐位相同"), ("5", ("entry",), "E 的旧做法（它自己的中间层和记录器）三支都还能复现"))
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def file_sha(p):
    from cerebel.provenance import sha256_file
    return sha256_file(p)


def needs():
    for path, what in WHAT.items():
        p = BASE / path
        if not p.exists() or not load_json(p)["passed"]:
            raise SystemExit(f"{what}还没有过，不能往下跑")
        if not batch.same_code(load_json(p)["commit"]):
            raise SystemExit(f"{what}之后改过代码：先重做")


def synth_part(name):
    import importlib
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        return importlib.import_module(f"cerebel.evaluation.{name}").items(d)


def synth():
    batch.need_clean()
    with Pool(2) as pool:
        items = sum(pool.map(synth_part, ("adopt_synth", "edge_synth"), chunksize=1), [])
    ok = all(x for _, x, _ in items)
    lines = ["# 第 1 条：合成检查", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


def teach():
    """只在这个进程里写；照卡片的回合在别的进程里，只从磁盘读。卡片的内容和校验值要与 C 那时教的相同。"""
    from cerebel.evaluation.pickwait_synth import teach as write
    from cerebel.runtime.cards import CardStore
    batch.need_clean()
    root = BASE / "system"
    if root.exists():
        raise SystemExit(f"{root} 已存在，不覆盖")
    up, cards = write(root)
    old, new = load_json(OLD_SYSTEM / "teach.json"), {"sha256": {"upper": file_sha(up), pd.SKILL: file_sha(cards / f"{pd.SKILL}.json")}, "said": CardStore(cards).say(pd.SKILL)}
    ok = all(new[k] == old[k] for k in new) and {"upper": file_sha(OLD_SYSTEM / "upper.json"), pd.SKILL: file_sha(OLD_SYSTEM / f"cards/{pd.SKILL}.json")} == old["sha256"]
    batch.write_new({root / "teach.json": dump({"passed": ok, "pid": os.getpid(), "time": time.strftime("%F %T"), "commit": batch.head(), **new})})
    print(f"{new['said']}\n口令和卡片的校验值与 C 那时教的{'相同' if ok else '不同'}；进程 {os.getpid()} 退出")
    return ok


def memory_of(arm):
    """照卡片的两组：关着的读 C 那时的旧卡片，打开的读重新教的。"""
    root = {"off_card": OLD_SYSTEM, "on_card": BASE / "system"}.get(arm)
    return root


def run(n_jobs):
    needs()
    return batch.launch(__file__, BASE / "run", "run", {"tasks": ad.tasks(), "memory": load_json(BASE / "system/teach.json")["sha256"]}, n_jobs, ("--out", str(BASE)))


def worker(name, i, n):
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import pickwait as pw
    from cerebel.evaluation import retreat as rr
    from cerebel.evaluation.pickwait_flow import FLOW
    from cerebel.policies.loading import weights_digest
    out = BASE / name
    todo = [t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any(specs[k]["text"] != TEXT[k] for k in SOURCES) or (specs[8]["text"], specs[8]["goal"]) != (pd.STOVE, pd.STOVE_GOAL):
        raise SystemExit("指令与编号对不上")
    scene = LiberoGoalScene(specs[pd.SCENE]["task_id"], substeps=True)
    if len(scene.init_states) != pd.STARTS or {t["scene"] for t in todo} != {pd.SCENE}:
        raise SystemExit(f"官方起点有 {len(scene.init_states)} 个，或者场景不对")
    for t in todo:
        t0, init = time.time(), scene.init_states[t["start"]]
        if t["arm"] == "entry":
            log = rr.RetreatLog(scene, pd.STOVE_GOAL)
            r = rr.run_retreat(scene, kit, t, init, log)
        else:
            log, root = pw.PickLog(scene, pd.STOVE_GOAL), memory_of(t["arm"])
            r = pw.run_pickwait(scene, kit, t, init, log, root and (root / "upper.json", root / "cards"), **(FLOW if t["arm"] in st.ON else {}))
        meta = dict(info, batch=name, **t, **{k: v for k, v in r.items() if k not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=f"init_states[{t['start']}]", pid=os.getpid(), seconds=round(time.time() - t0, 2), tau=None)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)
    scene.close()
    if file_sha(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


def check(plan, t):
    """一个新记录：来源信息、照卡片的几项，再与旧记录逐位比。"""
    p, res = BASE / "run" / t["file"], {"file": t["file"], "arm": t["arm"], "steps": 0, "cols": 0, "keys": 0, "lifted": 0, "finish": None}
    if not p.exists():
        return res | {"bad": ["没有这个记录"]}
    rec = hs.load(p)
    m, want = rec["meta"], {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": "run"}
    bad = [f"{k} = {m.get(k)}，应为 {v}" for k, v in want.items() if m.get(k) != v]
    if memory_of(t["arm"]):
        bad += st.card_faults(m, plan["memory"], load_json(memory_of(t["arm"]) / "teach.json")["pid"])
    if t["arm"] in st.ON:
        from cerebel.evaluation.pickwait_flow import FLOW
        x = FLOW["lift_off"]
        bad += [] if m["lift_off"] == {"after": sorted(x.after), "before": sorted(x.before), "up": x.up, "least": x.least, "steps": x.steps} else ["用的配置不是现在采用的"]
    n, cols, keys, d = st.compare(rec, hs.load(t["old"]), t["arm"])
    return res | {"steps": n, "cols": cols, "keys": keys, "finish": m["finish"], "lifted": len(m.get("lifts") or m.get("inserts") or []), "bad": bad + [f"与旧记录不同：{y}" for y in d]}


def verify(n_jobs=8):
    batch.need_clean()
    plan = load_json(BASE / "run/plan.json")
    if plan["tasks"] != json.loads(json.dumps(ad.tasks())):
        raise SystemExit("plan.json 的清单与设计不同")
    if n_jobs == 1:
        got = list(map(partial(check, plan), plan["tasks"]))
    else:
        with Pool(n_jobs) as pool:
            got = pool.map(partial(check, plan), plan["tasks"], chunksize=2)
    items = []
    for no, arms, what in ITEMS:                                    # 依次看，有一条不过就停
        for arm in arms:
            g = [x for x in got if x["arm"] == arm]
            bad = [f"{x['file']}：{y}" for x in g for y in x["bad"]]
            items.append((f"{no}. {what}（{ad.NAMES[arm]}）", not bad and len(g) == ad.ARMS[arm], f"{len(g)} 回合、{sum(x['steps'] for x in g):,} 步，每回合比 {min(x['cols'] for x in g)} 列、{min(x['keys'] for x in g)} 项记录信息；抬了手的 {sum(x['lifted'] for x in g)} 回合；不同 {len(bad)}"))
        if not all(ok for _, ok, _ in items):
            print("\n".join(item_table(items)), *[f"{x['file']}：{y}" for x in got if x["arm"] in arms for y in x["bad"]][:30], sep="\n")
            print("有一条没过：停。没有写报表")
            return False
    q = [json.loads(x) for x in open(BASE / "run/queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / "run").rglob("*.npz"))
    lines = ["# 第 2～5 条：与旧记录逐位比", "", *item_table(items), f"开销：{len(got)} 回合、{sum(x['steps'] for x in got):,} 步，{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB。只核一致，不当成新的成功率"]
    batch.write_new({BASE / "run/report.json": dump({"passed": True, "commit": plan["commit"], "report_commit": batch.head(), "items": plain(items), "rows": got}), BASE / "run/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return True


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    P = {c: sub.add_parser(c) for c in ("synth", "teach", "run", "verify", "worker")}
    for p in P.values():
        p.add_argument("--out", default=ad.OUT)
    P["run"].add_argument("--jobs", type=int, default=14)
    P["worker"].add_argument("batch", choices=("run",))
    P["worker"].add_argument("i", type=int)
    P["worker"].add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    ok = run(a.jobs) if a.cmd == "run" else {"synth": synth, "teach": teach, "verify": verify}[a.cmd]()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    assert rd.CABINET in SOURCES
    main()
