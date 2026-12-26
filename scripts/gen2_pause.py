"""随时停、随时续 · 主实验的运行入口（设计、种子、判据见 docs/gen2/pause.md 第 1～10 节；写死的数在 evaluation/pause_design.py）。

    python scripts/gen2_pause.py synth          # 第 6 节第 1 条：合成检查，不开仿真 → synth/
    python scripts/gen2_pause.py run old        # 第 6 节第 2 条：旧评估的种子，11 条各 5 回合，只跑 A，同时录逐步摘要；合成检查没过就拒绝
    python scripts/gen2_pause.py verify old     # 与旧 results.json、V2.1 的逐步记录、两份逐步摘要比 → old/report.json
    python scripts/gen2_pause.py run a          # A 1,100 回合；上面两样没过就拒绝
    python scripts/gen2_pause.py stops          # 只拿 A 首次成立的步算停点 → stops.json；不打印做成多少
    python scripts/gen2_pause.py run bcd        # B、C、D 各 1,100 回合，必须和 A 在同一个提交上
    python scripts/gen2_pause.py verify main    # 先核第 6 节第 3～8 条，有一条不过就停、不看成败；都过了才算分、出表 → main/report.json

输出在 runs/gen2_pause/，不覆盖已有的；跑批的办法见 evaluation/batch.py：同一个没有未提交改动的提交上跑，中断了用同一条命令续跑。
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cerebel.config import ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pause_design as pd
from cerebel.evaluation import pause_report as pr
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation.batch import load_json

BASE = Path("runs/gen2_pause")
OLD_EVAL = Path("runs/libero/names_aug_objaug/eval_ep0100_n50_s0/results.json")
OLD_STEPS = {1: Path("runs/gen2_v2_1/a1/P1_i1_dev0"), 4: Path("runs/gen2_v2_1/a1/P1_i4_dev0")}      # 同一模型、同一种子的逐步记录，成功以后多录了 60 步
OLD_TRACES = (Path("runs/refactor_golden/ref/eval_0_4_6.trace"), Path("runs/gen2_v2_1/stdcheck/post/p1_default.trace"))
TRACED, TRACE_N = (0, 4, 6, 7), 3
NEEDS = {"old": ("synth/report.json",), "a": ("synth/report.json", "old/report.json"), "bcd": ("synth/report.json", "old/report.json")}
WHAT = {"synth/report.json": "合成检查", "old/report.json": "旧种子的核对"}
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]


def needs(name):
    for path in NEEDS[name]:
        p = BASE / path
        if not p.exists() or not load_json(p)["passed"]:
            raise SystemExit(f"{WHAT[path]}还没有过，不能往下跑")
        if not batch.same_code(load_json(p)["commit"]):
            raise SystemExit(f"{WHAT[path]}之后改过代码：先重做")


def write(name, commit, items, lines, **more):
    batch.write_new({BASE / name / "report.json": dump({"commit": commit, "report_commit": batch.head(), "items": plain(items), **more}), BASE / name / "report.md": "\n".join(lines) + "\n"})


def synth():
    from cerebel.evaluation import pause_synth
    batch.need_clean()
    items = pause_synth.items()
    ok, text = all(x for _, x, _ in items), ["# 第 6 节第 1 条：合成检查", "", *item_table(items)]
    write("synth", batch.head(), items, text, passed=ok)
    print("\n".join(text))
    return ok


# ======================================================================
# 运行
# ======================================================================
def tasks_of(name):
    if name != "bcd":
        return pd.tasks(name)
    if not (BASE / "stops.json").exists():
        raise SystemExit("停点还没有算")
    s = load_json(BASE / "stops.json")
    if s["commit"] != load_json(BASE / "a/plan.json")["commit"]:
        raise SystemExit("停点不是从这一批 A 算的")
    return pd.tasks("bcd", s["t"])


def run(name, n_jobs):
    needs(name)
    if name == "bcd" and batch.head() != load_json(BASE / "a/plan.json")["commit"]:
        raise SystemExit("四支要在同一个提交上跑：现在的提交和 A 的不同")
    return batch.launch(__file__, BASE / name, name, {"design_sha256": pd.DESIGN_SHA256, "tasks": tasks_of(name)}, n_jobs)


def demo_starts(scene, cfg):
    """#4 的起点：示教切开那一刻的状态，连设施位姿一起 → [(扁平状态, 说明, 设施位姿)]。与 eval_libero.py 的 split_frame_starts 同一办法；脚本之间不互相导入，所以这里另写。"""
    import h5py

    from cerebel.envs.libero.specs import COMPOSITE_TASK
    out = []
    with h5py.File(cfg.states_path, "r") as ext, h5py.File(ROOT / "data/LIBERO-datasets/libero_goal" / f"{COMPOSITE_TASK}_demo.hdf5", "r") as raw:
        g = ext[COMPOSITE_TASK]
        for d in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
            if "split_frame" in g[d].attrs:                         # 抽屉从未打开的示教没有切分点
                f = int(g[d].attrs["split_frame"])
                out.append((raw["data"][d]["states"][f], f"{d}@split_frame={f}", scene.demo_fixture_placement(raw["data"][d].attrs["model_file"])))
    return out


def worker(name, i, n):
    needs(name)
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation.pause import PauseLog, run_pause
    from cerebel.policies.loading import weights_digest
    from cerebel.provenance import sha256_file
    out = BASE / name
    todo = sorted((t for t in load_json(out / "plan.json")["tasks"][i::n] if not (out / t["file"]).exists()), key=lambda t: t["scene"])
    if not todo:
        return
    kit, specs, info = batch.rig()
    if len(specs) != pd.INSTRUCTIONS or [s["task_id"] for s in specs] != list(pd.SCENE):
        raise SystemExit("指令与场景的编号对不上")
    if name == "old":                                               # 逐步摘要由场景自己的开关产生，做法同 run_golden.sh
        (out / "trace").mkdir(parents=True, exist_ok=True)
        os.environ["CEREBEL_TRACE"] = str(out / "trace" / f"worker{i}_{os.getpid()}.trace")
    scene, at, demos = None, None, None
    for t in todo:
        t0, k = time.time(), t["instr"]
        if at != t["scene"]:
            if scene is not None:
                scene.close()
            scene, at, demos = LiberoGoalScene(specs[k]["task_id"], substeps=True), t["scene"], None
        if k == pd.DEMO and demos is None:
            demos = demo_starts(scene, kit.cfg)
        starts = demos if k == pd.DEMO else [(s, f"init_states[{j}]", None) for j, s in enumerate(scene.init_states)]
        if len(starts) != pd.STARTS:
            raise SystemExit(f"#{k} 有 {len(starts)} 个起点，应为 {pd.STARTS}")
        init, desc, fixtures = starts[t["start"]]
        log = PauseLog(scene)
        r = run_pause(scene, kit, t, specs[k]["text"], [s["goal"] for s in specs], init, fixtures, log)
        meta = dict(info, batch=name, **t, **{a: b for a, b in r.items() if a not in t}, ema_after=weights_digest(kit.policy.state_dict()), scene_name=scene.name, start_desc=desc, fixtures="random" if fixtures is None else "demo", pid=os.getpid(), seconds=round(time.time() - t0, 2))
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(t["file"], flush=True)                                # 核对之前不看成败
    scene.close()
    if sha256_file(info["ckpt"]) != info["ckpt_sha256"]:
        raise SystemExit("模型文件变了")


# ======================================================================
# 核对
# ======================================================================
def load(name, plan, t):
    """读一个记录并核来源、自洽 → (记录或 None, 问题)。"""
    p = BASE / name / t["file"]
    if not p.exists():
        return None, [f"{t['file']} 没有"]
    rec = hs.load(p)
    want = {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "ema_after": plan["ema"], "batch": name, "fixtures": "demo" if t["instr"] == pd.DEMO else "random"}
    bad = [f"{t['file']}：{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v]
    return rec, bad + [f"{t['file']}：{x}" for x in pt.self_check(rec)]


def plan_of(name):
    plan = load_json(BASE / name / "plan.json")
    return plan, [] if plan["tasks"] == json.loads(json.dumps(tasks_of(name))) else [f"{name}/plan.json 的清单与设计不同"]


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def segments(paths):
    """逐步摘要 → {种子: [一段的行（第一行是 reset）]}。"""
    out = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.startswith("reset"):
                cur = [line]
                out.setdefault(int(line.split("seed=")[1].split()[0]), []).append(cur)
            else:
                cur.append(line)
    return out


def against_steps(rec, old):
    """与 V2.1 的逐步记录逐位比，到新副口径停下，或者旧记录结束 → (步数, 不同的项)。旧记录的 pred 就是自己那条指令的谓词；几何只比与目标无关的。"""
    n = min(len(rec["action_cmd"]), len(old["action_cmd"]))
    d = [k for k in ("action_cmd", "action_policy", "goal_pos", "goal_ori", "gripper_action", "pred_obj_pos") if not hs.same(rec[k][:n], old[k][:n])]
    d += [k for k in hs.STATE_KEYS if not hs.same(rec[k][:n + 1], old[k][:n + 1])]
    return n, d + ([] if ((rec["own"][:n] == 1) == old["pred"][:n]).all() else ["谓词"])


def verify_old():
    batch.need_clean()
    plan, bad = plan_of("old")
    recs = {}
    for t in plan["tasks"]:
        rec, x = load("old", plan, t)
        recs[t["instr"], t["episode"]] = rec
        bad += x
    items = [("齐全与自洽：任务步、谓词、计数、首次成立、收尾、采样从逐步记录重算相同", not bad, f"{len(recs)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    old = {(r["index"], e["episode"]): e for r in load_json(OLD_EVAL)["per_instruction"] for e in r["episodes"]}
    diff = []
    for i, rec in recs.items():
        m, o = rec["meta"], old[i]
        got = {"success": m["success"], "steps": m["first"] or pd.MAX_TASK, "achieved": m["achieved"], "unavailable": m["unavailable"], "goal_true_at_start": m["goal_true_at_start"], "seed": m["seed"], "fixtures": m["fixtures"], "start": m["start_desc"]}
        diff += [f"#{i[0]} {i[1]} 号 {k}：{v}，旧的 {o[k]}" for k, v in got.items() if (o[k].rsplit(" (", 1)[0] if k == "start" else o[k]) != v]
    items.append(("2. 55 回合：做没做成、首次成立的步、那一刻新成立的和不能算的谓词，与旧 results.json 相同", not diff and len(recs) == 55, f"{len(recs)} 回合，不同 {len(diff)}"))
    wrong, steps, n = [], 0, 0
    for k, d in OLD_STEPS.items():
        eps = {e["episode"]: e for e in load_json(d / "results.json")["per_instruction"][0]["episodes"]}
        for e in range(pd.OLD_N):
            o = hs.load(d / "steps" / f"{k:02d}_ep{e:03d}.npz")
            if (o["meta"]["seed"], o["meta"]["ema"], eps[e]["seed"]) != (recs[k, e]["meta"]["seed"], plan["ema"], recs[k, e]["meta"]["seed"]):
                raise SystemExit(f"{d} 的 {e} 号不是同一个种子或模型")
            m, x = against_steps(recs[k, e], o)
            steps, n = steps + m, n + 1
            wrong += [f"#{k} {e} 号，前 {m} 步：{x}"] if x else []
    items.append(("2. #1、#4 与 V2.1 的逐步记录：状态、实发命令、谓词逐位相同，比到新副口径停下或者旧记录结束", not wrong, f"{n} 回合、{steps:,} 步，不同 {len(wrong)}"))
    mine, theirs, other, lines, pairs = segments(sorted((BASE / "old/trace").glob("*.trace"))), [segments([p]) for p in OLD_TRACES], [], 0, 0
    for k in TRACED:
        for e in range(TRACE_N):
            seed = pd.OLD_SEED * k + e
            m = recs[k, e]["meta"]
            full = [s for s in mine.get(seed, []) if len(s) == m["steps"] + 1]      # 中断过的那一段不完整，不算
            olds = [s for f in theirs for s in f.get(seed, [])]
            if not full or any(s != full[0] for s in full) or not olds:
                other.append(f"种子 {seed}：摘要不全")
                continue
            for s in olds:
                pairs, lines = pairs + 1, lines + len(s) - 1
                other += [] if s == full[0][: len(s)] and len(s) - 1 == (m["first"] or pd.MAX_TASK) else [f"种子 {seed} 的摘要不同"]
    items.append(("2. #0、#4、#6、#7 与两份旧的逐步摘要相同（起点、每步的命令和状态），比到首次成立或超时", not other, f"{len(TRACED) * TRACE_N} 回合，{pairs} 段、{lines:,} 步，不同 {len(other)}"))
    if diff or wrong or other:
        return refuse(items, diff + wrong + other)
    text = ["# 第 6 节第 2 条：新入口跑 A，与旧评估相同", "", *item_table(items), cost("old", len(recs), sum(r["meta"]["steps"] for r in recs.values()))]
    write("old", plan["commit"], items, text, passed=True)
    print("\n".join(text))
    return True


def cost(name, n, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return f"开销（{name}）：{n:,} 回合、{steps:,} 步，{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB"


def first_of(t):
    with np.load(BASE / "a" / t["file"]) as z:
        return json.loads(str(z["meta"]))["first"]


def stops(n_jobs):
    """只读 A 首次成立的步，按写死的随机表算停点，存盘。"""
    batch.need_clean()
    plan, bad = plan_of("a")
    left = batch.missing(BASE / "a", plan["tasks"])
    if bad or left:
        raise SystemExit(f"A 还没有跑全：差 {len(left)} 个")
    with Pool(n_jobs) as pool:
        first = pool.map(first_of, plan["tasks"], chunksize=16)
    U = pd.table()
    T = {pd.key(t["instr"], t["episode"]): f or pd.MAX_TASK for t, f in zip(plan["tasks"], first)}
    t = {pd.key(k, e): pd.stop_step(U[k][e], T[pd.key(k, e)]) for k in range(pd.INSTRUCTIONS) for e in range(pd.EPISODES)}
    batch.write_new({BASE / "stops.json": dump({"commit": plan["commit"], "u_seed": pd.U_SEED, "T": T, "t": t})})
    print(f"{len(t)} 个停点已存盘，都在 1 到 T − 1 之间")
    return True


def check(plans, U, ke):
    """一条指令、一个编号的四支：齐全、自洽、前缀、停的整段、停住的命令、随机流、停点。不看成败。"""
    k, e = ke
    R, bad = {}, []
    for w in pd.ARMS:
        name = "a" if w == "A" else "bcd"
        t = next(t for t in plans[name]["index"][k, e] if t["arm"] == w)
        R[w], x = load(name, plans[name], t)
        bad += x
    if bad:
        return {"bad": bad, "n": 0, "steps": {}, "count": {}, "gap": 0.0, "wrong": []}
    count, wrong = pt.group_check(R, U)
    gaps = [pt.hold_gap(R[w]) for w in pd.PAUSED]
    return {"bad": [], "n": len(R), "steps": {w: r["meta"]["steps"] for w, r in R.items()}, "count": dict(count, hold=sum(a for a, _ in gaps)), "gap": max(b for _, b in gaps), "wrong": [f"#{k} {e} 号 {x}" for x in wrong]}


def score(ke):
    k, e = ke
    R = {w: hs.load(BASE / ("a" if w == "A" else "bcd") / f"steps/{w}_i{k:02d}_ep{e:03d}.npz") for w in pd.ARMS}
    return [pt.row_of(R[w]) for w in pd.ARMS], dict(pt.stop_of(R["C"]), instr=k, episode=e)


def verify_main(n_jobs=14):
    batch.need_clean()                                              # 报表代码也要是提交过的
    plans, bad = {}, []
    for name in ("a", "bcd"):
        plans[name], x = plan_of(name)
        bad += x
        index = plans[name]["index"] = {}
        for t in plans[name]["tasks"]:
            index.setdefault((t["instr"], t["episode"]), []).append(t)
    if plans["a"]["commit"] != plans["bcd"]["commit"]:
        bad.append("四支不在同一个提交上")
    U, todo = np.random.default_rng(pd.U_SEED).random((pd.INSTRUCTIONS, 100)), [(k, e) for k in range(pd.INSTRUCTIONS) for e in range(pd.EPISODES)]
    pool = None if n_jobs == 1 else Pool(n_jobs)
    each = lambda f: list(map(f, todo)) if pool is None else pool.map(f, todo, chunksize=4)
    got = each(partial(check, plans, U))
    bad += [x for g in got for x in g["bad"]]
    items = [("8. 回合齐全，同一个提交，没有未提交的改动；每个记录自己前后对得上：停的步、任务步、谓词、计数、首次成立、收尾、采样、观测历史、夹爪", not bad, f"{sum(g['n'] for g in got):,} 个记录，提交 {plans['a']['commit'][:7]}，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    wrong, n, gap = [x for g in got for x in g["wrong"]], Counter(), max(g["gap"] for g in got)
    for g in got:
        n.update(g["count"])
    has = lambda *w: any(any(y in x for y in w) for x in wrong)
    items += [("3. 同编号四支，到第 t 步逐位相同；B 和 C 从停下到续做之前整段逐位相同", not has("前缀", "停的整段"), f"前缀 {n['prefix_steps']:,} 步，停的 {n['pause_steps']:,} 步"),
              ("4. t 正好在一块的末尾：B 与 C 整条相同，D 与 A 整条相同", not has("没有剩下的动作"), f"{n['no_left']} 个编号、{n['whole_steps']:,} 步"),
              ("5. 停住的命令另写程序从 State 重算相同；爪子命令恰好是 0，内部目标 80 步不变", gap < pt.TOL, f"{n['hold']:,} 步，最大差 {gap:.1e}"),
              ("6. 第 n 次采样时的随机流，四支都有的那些次数上相同；B 做到的剩下的动作与 A 那一块逐位相同", not has("随机流", "B 剩下的动作"), f"{n['noise']:,} 次采样，{n['left_actions']:,} 个动作"),
              ("7. 停点由 A 的逐步谓词和重新生成的随机表另算，相同", not has("停点"), f"{len(todo):,} 个")]
    if wrong or not all(ok for _, ok, _ in items):
        return refuse(items, wrong)
    x = each(score)
    rows, stop = [r for a, _ in x for r in a], [s for _, s in x]
    rep = pr.report(rows, stop)
    total = {w: sum(g["steps"][w] for g in got) for w in pd.ARMS}
    text = [f"# 随时停、随时续：{len(rows):,} 回合", "", *item_table(items), *pr.lines(rep, rows, stop), cost("a", len(todo), total["A"]), cost("bcd", 3 * len(todo), sum(total[w] for w in pd.ARMS[1:]))]
    write("main", plans["a"]["commit"], items, text, passed=rep["tests"]["passed"], **rep, rows=rows, stops=stop)
    print("\n".join(text[:40]), f"……全部的表见 {BASE / 'main/report.md'}", sep="\n")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth")
    sub.add_parser("stops")
    p = sub.add_parser("run")
    p.add_argument("batch", choices=tuple(NEEDS))
    p.add_argument("--jobs", type=int, default=14)
    p = sub.add_parser("verify")
    p.add_argument("batch", choices=("old", "main"))
    p.add_argument("--jobs", type=int, default=14)
    p = sub.add_parser("worker")
    p.add_argument("batch", choices=tuple(NEEDS))
    p.add_argument("i", type=int)
    p.add_argument("n", type=int)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    ok = synth() if a.cmd == "synth" else stops(14) if a.cmd == "stops" else run(a.batch, a.jobs) if a.cmd == "run" else verify_old() if a.batch == "old" else verify_main(a.jobs)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
