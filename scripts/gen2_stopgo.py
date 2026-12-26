"""停、继续、换、取消 · 甲：核对的运行入口（设计见 docs/gen2/stop_go.md 第 8 节；清单在 evaluation/stopgo_design.py）。只核对不对，不算成功率，不看成败。

    python scripts/gen2_stopgo.py synth                     # 第 1 条：合成检查，不开仿真 → synth/
    python scripts/gen2_adopt.py synth|teach|run|verify --out runs/gen2_stopgo/flow      # 第 2 条：流程 105 回合，不套这一层
    python scripts/gen2_stopgo.py verify flow               # 第 2 条：那 105 回合再和 runs/gen2_refuse/ 的逐位比
    python scripts/gen2_stopgo.py run|verify memory         # 第 2 条：「教一次」25 回合，不套
    python scripts/gen2_stopgo.py run|verify wrap           # 第 3 条：30 回合，套了、不喊停
    python scripts/gen2_stopgo.py run|verify same           # 第 4 条：F 的"停后重算"110 回合，走真接口
golden 10 组用 scripts/refactor/run_golden.sh、check_golden.sh。乙没有批准：这里没有它的入口。

输出在 runs/gen2_stopgo/，不覆盖已有的；跑批的办法见 evaluation/batch.py。合成检查没过、之后改过代码都拒绝。有一条不过就停，不写报表。
"""
import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import adopt_design as ad
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_design as pa
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import stopgo_design as sd
from cerebel.evaluation import stopgo_stats as st
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import SOURCES, TEXT

BASE = Path(sd.OUT)
MEMORY = Path("runs/gen2_memory")
CARDS = {"off_card": Path(ad.OLD_C) / "system", "on_card": Path(sd.OLD_REFUSE) / "flow/system"}      # 照卡片的两组读哪一份口令和卡片：和旧记录那时一样
WHAT = {"flow": "第 2 条：没套这一层，流程 105 回合，与 runs/gen2_refuse/ 的旧记录逐位相同", "memory": "第 2 条：没套这一层，「教一次」25 回合，与 runs/gen2_refuse/ 的旧记录逐位相同",
        "wrap": "第 3 条：套了、不喊停，30 回合，与 runs/gen2_refuse/ 的旧记录逐位相同", "same": "第 4 条：走真接口，与 F 的“停后重算”逐位相同"}
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def synth():
    from cerebel.evaluation import stopgo_synth
    batch.need_clean()
    with tempfile.TemporaryDirectory() as d:
        items = stopgo_synth.items(d)
    ok, lines = all(x for _, x, _ in items), ["# 第 8 节第 1 条：合成检查", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(f"{'过' if ok else '没过'} {name}" for name, ok, _ in items))
    return ok


def tasks_of(name):
    if name == "flow":
        return [dict(t, old=f"{sd.OLD_REFUSE}/flow/run/{t['file']}") for t in ad.tasks()]
    return sd.tasks(name, load_json(Path(sd.OLD_PAUSE) / "stops.json")["t"] if name == "same" else None)


# ======================================================================
# 运行
# ======================================================================
def run(name, n_jobs):
    needs()
    return batch.launch(__file__, BASE / name, name, {"design_sha256": sd.DESIGN_SHA256, "tasks": tasks_of(name)}, n_jobs)


def one_memory(scene, kit, specs, t, starts):
    from cerebel.evaluation import memory_run as mr
    root, log = MEMORY / "systems" / t["system"], mr.MemoryLog(scene, kit.goals)
    return log, mr.run_memory(scene, kit, root / "upper.json", root / "cards", t["say"], t["seed"], starts[t["start"]][0], log), {"tau": None}


def one_wrap(scene, kit, specs, t, starts):
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.pickwait_flow import FLOW
    log, root = sg.StopLog(scene, pd.STOVE_GOAL), CARDS.get(t["arm"])
    return log, sg.run_flow(scene, kit, t, starts[t["start"]][0], log, root and (root / "upper.json", root / "cards"), **(FLOW if t["arm"] in ("on", "on_card") else {})), {"tau": None}


def one_same(scene, kit, specs, t, starts):
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.pause import PauseLog
    log, (init, _, fixtures) = PauseLog(scene), starts[t["start"]]
    return log, sg.run_basic(scene, kit, t, specs[t["instr"]]["text"], [s["goal"] for s in specs], init, fixtures, log), {"fixtures": "random" if fixtures is None else "demo"}


def worker(name, i, n):
    """照抄 gen2_refuse.py、gen2_adopt.py、gen2_pause.py 各自的 worker，合成一个。"""
    needs()
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any(specs[k]["text"] != TEXT[k] for k in SOURCES) or (specs[8]["text"], specs[8]["goal"]) != (pd.STOVE, pd.STOVE_GOAL) or [s["task_id"] for s in specs] != list(pa.SCENE):
        raise SystemExit("指令与编号、场景对不上")
    scene, at, demos, one = None, None, None, {"memory": one_memory, "wrap": one_wrap, "same": one_same}[name]
    for t in todo:
        t0 = time.time()
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at, demos = LiberoGoalScene(specs[t.get("instr", t["scene"])]["task_id"], substeps=True), t["scene"], None
        demo = name == "same" and t["instr"] == pa.DEMO
        if demo and demos is None:
            from cerebel.evaluation.stopgo import demo_starts
            demos = demo_starts(scene, kit.cfg)
        starts = demos if demo else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
        log, r, more = one(scene, kit, specs, t, starts)
        meta = dict(info, batch=name, **t, **{k: v for k, v in r.items() if k not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=starts[t["start"]][1], pid=os.getpid(), seconds=round(time.time() - t0, 2), **more)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(t["file"], flush=True)
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def where(name):
    return BASE / ("flow/run" if name == "flow" else name)


def check(name, plan, t):
    """一个新记录：来源，与旧记录逐位比；再故意改坏一处，应当查得出。"""
    p, old = where(name) / t["file"], hs.load(t["old"])
    if not p.exists():
        return {"file": t["file"], "bad": ["没有这个记录"], "steps": 0, "cols": 0, "keys": 0, "tally": {}, "spoiled": 0}
    rec = hs.load(p)
    want = {**{k: v for k, v in t.items() if k != "old"}, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    bad = [f"{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]
    n, cols, keys, d = st.compare(rec, old, name)
    if name == "same":                                              # 停、继续各一次：第 t 步停，停满 80 步
        said = [(x["kind"], x["step"]) for x in rec["meta"]["layer"]]
        bad += [] if said == [("paused", said[0][1]), ("unpaused", said[0][1] + pa.HOLD)] and rec["meta"]["t"] == said[0][1] else [f"这一层报的 {said}"]
    g, hit = np.random.default_rng([20261226, t.get("seed", 0), len(t["file"])]), 0
    for _ in range(4):
        hit += bool(st.compare(st.spoiled(rec, g, name)[0], old, name)[3])
    return {"file": t["file"], "bad": bad + [f"与旧记录不同：{x}" for x in d], "steps": n, "cols": cols, "keys": keys, "tally": st.tally(rec, name), "spoiled": hit}


def verify(name, n_jobs=12):
    batch.need_clean()
    needs()
    plan, T = load_json(where(name) / "plan.json"), tasks_of(name)
    if plan["tasks"] != json.loads(json.dumps(ad.tasks() if name == "flow" else T)):
        raise SystemExit("plan.json 的清单与设计不同")
    with Pool(n_jobs) as pool:
        got = pool.map(partial(check, name, plan), T, chunksize=2)
    bad, n = [f"{x['file']}：{y}" for x in got for y in x["bad"]], Counter()
    for x in got:
        n.update(x["tally"])
    part = "；其中" + "、".join(f"{k} {v:,}" for k, v in n.items()) + "；首次成立的步、做到第几步、怎么结束的也都在记录信息里比" if name == "same" else ""
    items = [(WHAT[name], not bad, f"{len(got)} 回合、{sum(x['steps'] for x in got):,} 步，每回合比 {min(x['cols'] for x in got)}～{max(x['cols'] for x in got)} 列、{min(x['keys'] for x in got)} 项以上的记录信息{part}。不同 {len(bad)}"),
             ("故意改坏", all(x["spoiled"] == 4 for x in got), f"每个新记录随机改坏一处（数组改一个数的最低一位，或者改一项记录信息），各 4 次：{sum(x['spoiled'] for x in got)}/{4 * len(got)} 查得出")]
    if not all(ok for _, ok, _ in items):
        print("\n".join(item_table(items)), *bad[:30], "有一条没过：停。没有写报表", sep="\n")
        return False
    out = where(name) if name != "flow" else BASE / "flow/refuse"
    q = [json.loads(x) for x in open(where(name) / "queue.jsonl")]
    size = sum((where(name) / t["file"]).stat().st_size for t in T)
    lines = [f"# {WHAT[name]}", "", *item_table(items), f"开销：{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB。只核一致，不报成功率"]
    batch.write_new({out / "report.json": dump({"passed": True, "commit": plan["commit"], "report_commit": batch.head(), "items": plain(items), "rows": got}), out / "report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth")
    for c in ("run", "verify", "worker"):
        p = sub.add_parser(c)
        p.add_argument("batch", choices=(*(("flow",) if c == "verify" else ()), *sd.BATCHES))
        if c == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        if c == "run":
            p.add_argument("--jobs", type=int, default=13)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (synth() if a.cmd == "synth" else run(a.batch, a.jobs) if a.cmd == "run" else verify(a.batch)) else 1)


if __name__ == "__main__":
    main()
