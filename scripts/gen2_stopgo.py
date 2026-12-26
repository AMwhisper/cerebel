"""停、继续、换、取消 · 甲、补一、补二：核对的运行入口（设计见 docs/gen2/stop_go.md；清单在 evaluation/stopgo_design.py）。只核对不对，不算成功率，不看成败。

    python scripts/gen2_stopgo.py synth                     # 第 1 条：合成检查，原来的和补一、补二的，不开仿真 → synth/
    python scripts/gen2_adopt.py synth|teach|run|verify --out runs/gen2_stopgo/flow      # 第 2 条：流程 105 回合，不套这一层
    python scripts/gen2_stopgo.py verify flow               # 第 2 条：那 105 回合再和 runs/gen2_refuse/ 的逐位比
    python scripts/gen2_stopgo.py run|verify memory         # 第 2 条：「教一次」25 回合，不套
    python scripts/gen2_stopgo.py run|verify wrap           # 第 3 条：30 回合，套了、不喊停
    python scripts/gen2_stopgo.py run|verify same           # 第 4 条：F 的"停后重算"110 回合，走真接口
    python scripts/gen2_stopgo.py run|verify swap           # 补一：真仿真里停下来换个地方放，30 回合
    python scripts/gen2_stopgo.py twin --out <新目录> --old <旧目录>    # 补二：上面几批的每个记录，和以前那次重跑的逐位比 → 新目录/twin/
golden 10 组用 scripts/refactor/run_golden.sh、check_golden.sh。乙没有批准：这里没有它的入口。

每一条都可以加 --out <目录>（补一用 runs/gen2_stopgo_fix、_fix2，补二用 _fix3）；默认 runs/gen2_stopgo/，是甲那次的。不覆盖已有的；跑批的办法见 evaluation/batch.py。合成检查没过、之后改过代码都拒绝。有一条不过就停，不写报表。
"""
import argparse
import importlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import Pool, get_context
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
        "wrap": "第 3 条：套了、不喊停，30 回合，与 runs/gen2_refuse/ 的旧记录逐位相同", "same": "第 4 条：走真接口，与 F 的“停后重算”逐位相同", "swap": "真仿真里停下来换个地方放，30 回合，只看接口对不对"}
SWAPS = {"1": "停之前和旧记录逐位相同；停的 20 步命令另算，爪子发 0，内部目标不动，不采样", "2": "该接的接了、该拒的拒了（拿没拿稳从状态另算）", "3": "接了以后下一步就采样，做的是新的那句，旧动作一个都不发，随机流 = 种子 + 2 × 1,000,000",
         "4": "从停到换没发过张爪；从停到新去向报放好，移位器没走", "5": "每一步手的状态，和另从命令、事件推的一样", "6": "后面停满、抬手、开炉子照旧；报的事齐，不丢不重"}
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs():
    p = BASE / "synth/report.json"
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit("合成检查还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit("合成检查之后改过代码：先重做")


def synth_part(name):
    with tempfile.TemporaryDirectory() as d:
        return importlib.import_module(f"cerebel.evaluation.{name}").items(d)


def synth():
    batch.need_clean()
    with ThreadPoolExecutor(2) as two:                              # 两份各开自己的进程，同时跑
        parts = list(two.map(synth_part, ("stopgo_synth", "stopgo_fix_synth")))
    items = sum(parts, [])
    ok, lines = all(x for _, x, _ in items), ["# 合成检查", "", "## 原来的", "", *item_table(parts[0]), "", "## 补一、补二", "", *item_table(parts[1])]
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
    return batch.launch(__file__, BASE / name, name, {"design_sha256": sd.DESIGN_SHA256, "tasks": tasks_of(name)}, n_jobs, ("--out", str(BASE)))


def one_memory(scene, kit, specs, t, starts):
    from cerebel.evaluation import memory_run as mr
    root, log = MEMORY / "systems" / t["system"], mr.MemoryLog(scene, kit.goals)
    return log, mr.run_memory(scene, kit, root / "upper.json", root / "cards", t["say"], t["seed"], starts[t["start"]][0], log), {"tau": None}


def one_wrap(scene, kit, specs, t, starts):
    from cerebel.evaluation import stopgo as sg
    from cerebel.evaluation.pickwait_flow import FLOW
    log, root = (sg.SwapLog if "to" in t else sg.StopLog)(scene, pd.STOVE_GOAL), CARDS.get(t["arm"])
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
    scene, at, demos, one = None, None, None, {"memory": one_memory, "wrap": one_wrap, "same": one_same, "swap": one_wrap}[name]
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


def source(rec, plan, t):
    """记录的来源和清单对不对 → 不对的项。"""
    want = {**{k: v for k, v in t.items() if k != "old"}, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"]}
    return [f"{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]


def check(name, plan, t):
    """一个新记录：来源，与旧记录逐位比；再故意改坏一处，应当查得出。"""
    p, old = where(name) / t["file"], hs.load(t["old"])
    if not p.exists():
        return {"file": t["file"], "bad": ["没有这个记录"], "steps": 0, "cols": 0, "keys": 0, "tally": {}, "spoiled": 0}
    rec = hs.load(p)
    bad = source(rec, plan, t)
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


def noises(seeds, device):
    """{种子: 刚设成这个种子的随机流的摘要}。要和中间层用同一种设备：显卡和 CPU 的随机流内部状态不一样。"""
    import torch

    from cerebel.evaluation.redirect import digest
    return {s: digest(torch.Generator(device=device).manual_seed(s).get_state().numpy()) for s in seeds}


def check_swap(root, plan, fresh, t):
    """root：记录在哪（另起的进程里 BASE 是默认的，要传进来）。最后把停之前的数随机改坏一位，4 次，应当查得出。"""
    p = root / t["file"]
    if not p.exists():
        return {**t, "bad": ["1. 没有这个记录"], "source": [], "spoiled": 0}
    rec, old = hs.load(p), hs.load(t["old"])
    out = {**{k: t[k] for k in ("file", "arm", "target", "to", "episode", "seed")}, **st.swap_check(rec, old, t, fresh.get), "source": source(rec, plan, t), "spoiled": 0}
    g, cols = np.random.default_rng([20261226, t["seed"], t["target"]]), sorted(k for k in old if (k in hs.STEP_KEYS or k in hs.STATE_KEYS) and old[k].dtype.kind in "fiub")
    for _ in range(4):
        k = cols[int(g.integers(len(cols)))]
        r = dict(rec, **{k: rec[k].copy()})
        v = r[k][: out["P"]].reshape(-1)                            # 前 P 行，和原来共用内存
        v.view(np.uint8)[int(g.integers(v.size)) * v.itemsize] ^= 1
        out["spoiled"] += any(b[0] == "1" for b in st.swap_check(r, old, t, fresh.get)["bad"])
    return out


def verify_swap(n_jobs=12):
    """补一另加的 30 回合：逐条核；接了的，另把换过去以后的第一段动作用同一个模型从记录里重算一遍。"""
    batch.need_clean()
    needs()
    plan, T = load_json(where("swap") / "plan.json"), tasks_of("swap")
    if plan["tasks"] != json.loads(json.dumps(T)):
        raise SystemExit("plan.json 的清单与设计不同")
    from cerebel.evaluation.stopgo import first_chunk
    kit, n = batch.rig()[0], 0
    fresh = noises([t["seed"] + 2 * st.SEED_STEP for t in T], kit.device)
    with get_context("spawn").Pool(n_jobs) as pool:                 # 这个进程已经用了显卡，不能 fork
        got = pool.map(partial(check_swap, where("swap"), plan, fresh), T, chunksize=2)
    for t, r in zip(T, got):
        if r.get("went") == "unpaused":
            rec, E = hs.load(where("swap") / t["file"]), r["P"] + t["hold"]
            new, old = (first_chunk(kit, rec, E, TEXT[k], t["seed"] + 2 * st.SEED_STEP) for k in (t["to"], t["target"]))
            seen = rec["action_policy"][E: E + len(new)]
            n += 1
            r["bad"] += [] if hs.same(seen, new[: len(seen)]) and not hs.same(seen, old[: len(seen)]) else ["3. 换过去以后的第一段动作，和重算的不同，或者和旧的那句分不开"]
    bad = [f"{r['file']}：{b}" for r in got for b in [*r["source"], *r["bad"]]]
    items = [(f"{i}. {text}", not any(b[0] == i for r in got for b in r["bad"]), f"{len(got)} 回合，不对的 {sum(b[0] == i for r in got for b in r['bad'])}" + (f"；第一段动作重算 {n} 个，逐位相同，换成旧的那句重算就不同" if i == "3" else "")) for i, text in SWAPS.items()]
    items.insert(0, ("来源、清单", not any(r["source"] for r in got), f"提交 {plan['commit'][:7]}，默认中层的校验值，种子和起点"))
    items.append(("故意改坏", all(r["spoiled"] == 4 for r in got), f"每个记录在停之前随机改坏一个数的最低一位，各 4 次：{sum(r['spoiled'] for r in got)}/{4 * len(got)} 查得出"))
    if not all(ok for _, ok, _ in items):
        print("\n".join(item_table(items)), *bad[:30], "有一条没过：停。没有写报表", sep="\n")
        return False
    name = {1: "炉子", 5: "柜顶", 9: "盘子"}
    rows = [[("照卡片" if r["arm"] == "on_card" else "明说"), str(r["episode"]), f"{name[r['target']]} → {name[r['to']]}", str(r["P"]), {"unpaused": "接了", "refused": "拒绝", "handback": "没拿稳，交还"}[r["went"]], str(r["firm"]), str(r["opened"] or "没张过"), str(r["placed"] or "没放成"), "在" if r["stay"] else "不在", str(r["lit"] or "没有"), r["finish"]] for r in got]
    c, q = Counter(r["went"] for r in got), [json.loads(x) for x in open(where("swap") / "queue.jsonl")]
    lines = [f"# {WHAT['swap']}", "", *item_table(items), "", f"换：接了 {c['unpaused']}，拒绝 {c['refused']}，停着时没拿稳 {c['handback']}。新去向已下达 {c['unpaused']} 个，报放好 {sum(bool(r['placed']) for r in got)} 个，结束时还在位 {sum(r['stay'] for r in got)} 个。不是成功率，不拿来判过没过", "",
             *hs.table(["说法", "编号", "原来 → 换成", "停的那步", "换", "最后 10 步稳几步", "换过去第几步张爪", "报放好的步", "结束时在位", "炉子报做完的步", "怎么结束"], rows), "", f"开销：{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{sum(r['steps'] for r in got):,} 步"]
    batch.write_new({where("swap") / "report.json": dump({"passed": True, "commit": plan["commit"], "report_commit": batch.head(), "items": plain(items), "rows": got}), where("swap") / "report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return True


def twin_one(new, old, name, t):
    """同一个回合，两次重跑的记录逐位比：两边的列本来就一样，全都比；再故意改坏 4 次。"""
    p, q = (Path(root) / ("flow/run" if name == "flow" else name) / t["file"] for root in (new, old))
    if not p.exists() or not q.exists():
        return {"batch": name, "file": t["file"], "bad": ["少了一边的记录"], "steps": 0, "cols": 0, "keys": 0, "spoiled": 0, "commits": []}
    a, b = hs.load(p), hs.load(q)
    n, cols, keys, d = st.compare(a, b, "flow")
    g = np.random.default_rng([20261226, 2, t.get("seed", 0), len(t["file"])])
    return {"batch": name, "file": t["file"], "bad": d, "steps": n, "cols": cols, "keys": keys, "spoiled": sum(bool(st.compare(st.spoiled(a, g, "flow")[0], b, "flow")[3]) for _ in range(4)), "commits": [a["meta"]["git_commit"], b["meta"]["git_commit"]]}


def twin(old, n_jobs=12):
    batch.need_clean()
    needs()
    if Path(old).resolve() == BASE.resolve():
        raise SystemExit("新旧是同一个目录")
    names, rows, got = ("flow", *sd.BATCHES), [], []
    with Pool(n_jobs) as pool:
        for name in names:
            T = tasks_of(name)
            r = pool.map(partial(twin_one, str(BASE), old, name), T, chunksize=2)
            now, was = ({x["commits"][i] for x in r if x["commits"]} for i in (0, 1))
            ok = not any(x["bad"] for x in r) and all(x["spoiled"] == 4 for x in r) and len(now) == len(was) == 1 and now != was
            rows.append([name, ok, f"{len(r)} 回合、{sum(x['steps'] for x in r):,} 步，每回合比 {min(x['cols'] for x in r)} 列、{min(x['keys'] for x in r)} 项以上的记录信息。不同 {sum(bool(x['bad']) for x in r)}；故意改坏 {sum(x['spoiled'] for x in r)}/{4 * len(r)} 查得出；提交 {'、'.join(x[:7] for x in now)} 对 {'、'.join(x[:7] for x in was)}"])
            got += r
    print("\n".join(item_table(rows)))
    if not all(ok for _, ok, _ in rows):
        print(*[f"{x['batch']}/{x['file']}：{y}" for x in got for y in x["bad"]][:30], "有一条没过：停。没有写报表", sep="\n")
        return False
    batch.write_new({BASE / "twin/report.json": dump({"passed": True, "old": old, "report_commit": batch.head(), "items": plain(rows), "rows": got}), BASE / "twin/report.md": "\n".join([f"# 和 {old} 的记录逐位相同", "", *item_table(rows)]) + "\n"})
    return True


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth").add_argument("--out", default=sd.OUT)
    p = sub.add_parser("twin")
    p.add_argument("--out", required=True)
    p.add_argument("--old", required=True)
    for c in ("run", "verify", "worker"):
        p = sub.add_parser(c)
        p.add_argument("--out", default=sd.OUT)
        p.add_argument("batch", choices=(*(("flow",) if c == "verify" else ()), *sd.BATCHES))
        if c == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        if c == "run":
            p.add_argument("--jobs", type=int, default=13)
    a = ap.parse_args()
    os.chdir(ROOT)
    BASE = Path(a.out)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    sys.exit(0 if (synth() if a.cmd == "synth" else twin(a.old) if a.cmd == "twin" else run(a.batch, a.jobs) if a.cmd == "run" else verify_swap() if a.batch == "swap" else verify(a.batch)) else 1)


if __name__ == "__main__":
    main()
