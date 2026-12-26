"""移位时给"保持朝向"的力气封顶 · 运行入口（设计、种子、判据见 docs/gen2/reposition_cap.md；写死的数在 evaluation/cap_design.py）。

    python scripts/gen2_cap.py synth               # 合成检查，不开仿真 → synth/
    python scripts/gen2_cap.py run same            # 新入口跑"原样"：D 链 37、86、1、5 号
    python scripts/gen2_cap.py verify same         # 与正式批旧记录逐位相同 → same/report.json
    python scripts/gen2_cap.py run probe           # 9 条新链各 2 个起点，旧评估的种子，原样
    python scripts/gen2_cap.py verify probe        # 炉子开关在，谓词开头是假的、做完能变真，首次成立的步与旧评估相同 → probe/report.json
    python scripts/gen2_cap.py run first           # 首批 334 回合；上面三样没过就拒绝
    python scripts/gen2_cap.py verify first        # 先核第 6 节第 2、3、5 条，有一条不过就停、不看成败；都过了才按第 4 节选 → first/report.json
    python scripts/gen2_cap.py run formal          # 正式批 1,300 回合；首批没有选出来，或者换了提交，就拒绝
    python scripts/gen2_cap.py verify formal       # 同样先核再算分 → formal/report.json

输出在 runs/gen2_cap/，不覆盖已有的；跑批的办法见 evaluation/batch.py。
"""
import argparse
import json
import os
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cerebel.config import REGIONS_PATH, ROOT
from cerebel.evaluation import batch
from cerebel.evaluation import cap_design as cd
from cerebel.evaluation import cap_stats as cs
from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import jam_stats as js
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.redirect_design import GOAL

BASE, OLD, JAM = Path("runs/gen2_cap"), Path("runs/gen2_handoff/formal/steps"), Path("runs/gen2_jam/steps")
OLD_EVAL = "runs/libero/names_aug_objaug/eval_ep0100_n50_s0/results.json"
NEEDS = {"same": ("synth",), "probe": ("synth",), "first": ("synth", "same", "probe"), "formal": ("synth", "same", "probe", "first")}
WHAT = {"synth": "合成检查", "same": "“原样”的核对", "probe": "9 条新链的核对", "first": "首批"}
STOVE = cd.TEXTS[cd.SECOND]
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])
plain = lambda items: [[a, bool(b), c] for a, b, c in items]
region = lambda: load_json(REGIONS_PATH)["instructions"][STOVE]
old_file = lambda e: OLD / f"D_p10_ep{e:03d}.npz"


def needs(name):
    for x in NEEDS[name]:
        p = BASE / x / "report.json"
        if not p.exists() or not load_json(p)["passed"]:
            raise SystemExit(f"{WHAT[x]}还没有过，不能往下跑")
        if not batch.same_code(load_json(p)["commit"]):
            raise SystemExit(f"{WHAT[x]}之后改过代码：先重做")
    if name == "formal" and load_json(BASE / "first/plan.json")["commit"] != batch.head():
        raise SystemExit("首批和正式批要用同一个提交")


def handed():
    """D 链十步已交接的编号，从旧记录推；同时核 17 个卡住、150 个到位。"""
    metas = {e: js.meta_of(old_file(e)) for e in range(hd.BATCHES["formal"]["n"])}
    stuck, *_ = js.episode_list(metas)
    eps = [e for e, m in metas.items() if m["r"] is not None]
    if stuck != js.STUCK or (len(stuck), len(eps)) != (cd.STUCK_N, cd.STUCK_N + cd.OK_N):
        raise SystemExit(f"推出来的清单与设计不同：卡住 {stuck}，交接 {len(eps)}")
    return eps


def tasks(name):
    return cd.tasks(name, handed=handed() if name == "first" else None, chosen=load_json(BASE / "first/report.json")["pick"]["chosen"] if name == "formal" else None)


def synth():
    from cerebel.evaluation import cap_synth
    batch.need_clean()
    items = cap_synth.items()
    ok = all(x for _, x, _ in items)
    lines = ["# 合成检查", "", *item_table(items)]
    batch.write_new({BASE / "synth/report.json": dump({"passed": ok, "commit": batch.head(), "items": plain(items)}), BASE / "synth/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


# ======================================================================
# 运行
# ======================================================================
def demo_starts(cfg, a, scene):
    """D 链的起点：任务 3 示教在 split_frame 时刻的状态，连设施位姿一起（与 gen2_jam.py 同一办法；脚本之间不互相导入，结果由"原样"逐位核对）。"""
    import h5py

    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.envs.libero.specs import COMPOSITE_TASK
    segments, _, _ = load_segments(cfg)
    _, val = split_by_demo(segments, a.n_val_demos, a.split_seed)   # 只用来注明来源
    val_demos, out = {s["demo"] for s in val if s["task"] == COMPOSITE_TASK}, []
    with h5py.File(cfg.states_path, "r") as ext, h5py.File(ROOT / "data/LIBERO-datasets/libero_goal" / f"{COMPOSITE_TASK}_demo.hdf5", "r") as raw:
        g = ext[COMPOSITE_TASK]
        for d in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
            if "split_frame" in g[d].attrs:
                f = int(g[d].attrs["split_frame"])
                out.append((raw["data"][d]["states"][f], f"{d}@split_frame={f} ({'val' if d in val_demos else 'train'})", scene.demo_fixture_placement(raw["data"][d].attrs["model_file"])))
    return out


def run(name, n_jobs):
    needs(name)
    return batch.launch(__file__, BASE / name, name, {"design_sha256": cd.DESIGN_SHA256, "tasks": tasks(name)}, n_jobs)


def worker(name, i, n):
    needs(name)
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation import cap
    from cerebel.policies.loading import load_policy
    out = BASE / name
    todo = [t for t in sorted(load_json(out / "plan.json")["tasks"], key=lambda t: t["first"])[i::n] if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if tuple(s["text"] for s in specs) != cd.TEXTS:
        raise SystemExit("指令与编号对不上")
    scene, key = None, None
    for t in todo:
        if key != t["first"]:                                       # 每条链用自己的场景：D 链要改设施的摆放，不和别的混用
            if scene is not None:
                scene.close()
            key, t1 = t["first"], cd.TEXTS[t["first"]]
            scene = LiberoGoalScene(specs[key]["task_id"], substeps=True)
            starts = demo_starts(kit.cfg, load_policy(hd.CKPT, "cpu")[1], scene) if key == cd.D_CHAIN else [(x, f"init_states[{j}]", None) for j, x in enumerate(scene.init_states)]
            if len(starts) != cd.STARTS:
                raise SystemExit(f"#{key} 的起点有 {len(starts)} 个")
        t0, (init, desc, fixtures) = time.time(), starts[t["start"]]
        D = name in ("same", "first")                               # 与旧记录比的：几何取第一件事的；其余一律用碗和炉子
        log = cap.CapLog(scene, kit.goals[t1] if D else GOAL[1], full=D, goals=(kit.goals[t1], kit.goals[STOVE]))
        r = cap.run_chain(scene, kit, t1, STOVE, t["seed"], init, fixtures, t["way"], log, chain="D" if key == cd.D_CHAIN else f"#{key}")
        meta = dict(info, batch=name, **r, **{k: v for k, v in t.items() if k not in r}, record=True, start_desc=desc, texts=[t1, STOVE], start_pred=log.start_pred, joints=list(scene.state_spec.joints), scene_name=scene.name, seconds=round(time.time() - t0, 2), tau=None)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)      # 核对之前不看成败
    scene.close()


# ======================================================================
# 核对
# ======================================================================
def load(name, plan, t):
    """→ (记录或 None, 问题)。来源信息、自己前后对不对得上；首批另核手臂的逐子步记录。"""
    p = BASE / name / t["file"]
    if not p.exists():
        return None, [f"{t['file']} 没有"]
    rec = hs.load(p)
    want = {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "batch": name}
    bad = [f"{k} = {rec['meta'].get(k)}，应为 {v}" for k, v in want.items() if rec["meta"].get(k) != v] + cs.self_check(rec, region())
    bad += [] if rec["meta"]["start_pred"] == [False, False] else [f"起点上谓词就是真的：{rec['meta']['start_pred']}"]
    if not bad and name in ("same", "first"):
        bad += hs.self_check(rec, load_json(REGIONS_PATH)["instructions"]) + js.self_check(rec, js.elbow()) + js.cross_diff(rec, rec)
    if not bad and name in ("probe", "formal"):
        bad += [] if rec["cap_q"].tobytes() == np.ascontiguousarray(rec["flat"][:-1, 1:8]).tobytes() and all(len(rec[f"cap_{k}"]) == rec["meta"]["steps"] for k in ("q", "goal_ori", "ee_ori", "limit")) else ["每步的关节角与扁平状态不同，或长度不对"]
    return rec, [f"{t['file']}：{x}" for x in bad]


def plan_of(name):
    plan = load_json(BASE / name / "plan.json")
    return plan, [] if plan["tasks"] == json.loads(json.dumps(tasks(name))) else ["plan.json 的清单与设计不同"]


def cost(name, n, steps):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum(p.stat().st_size for p in (BASE / name).rglob("*.npz"))
    return f"开销：{n} 回合、{steps:,} 步，{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB"


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def write(name, plan, items, lines, **more):
    batch.write_new({BASE / name / "report.json": dump({"commit": plan["commit"], "report_commit": batch.head(), "items": plain(items), **more}), BASE / name / "report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))


def each(f, plan, todo, n_jobs):
    if n_jobs == 1:
        return [f(plan, x) for x in todo]
    with Pool(n_jobs) as p:
        return p.map(partial(f, plan), todo, chunksize=2)


def verify_same(n_jobs=4):
    batch.need_clean()
    plan, bad = plan_of("same")
    diff, steps = [], 0
    for t in plan["tasks"]:
        rec, x = load("same", plan, t)
        bad += x
        if rec is not None:
            d, steps = cs.same_as_old(rec, hs.load(old_file(t["episode"]))), steps + rec["meta"]["steps"]
            diff += [f"{t['file']}：{d}"] if d else []
    items = [("齐全与自洽", not bad, f"{len(plan['tasks'])} 个记录，问题 {len(bad)}"), ("1. 新入口跑“原样”，与正式批旧记录逐位相同", not diff, f"D 链 {[t['episode'] for t in plan['tasks']]} 号，{steps:,} 步，不同 {len(diff)}")]
    if bad or diff:
        return refuse(items, bad + diff)
    write("same", plan, items, ["# 第 6 节第 1 条：新入口跑“原样”", "", *item_table(items), cost("same", len(plan["tasks"]), steps)], passed=True)
    return True


def verify_probe(n_jobs=4):
    batch.need_clean()
    plan, bad = plan_of("probe")
    ev = {x["index"]: x["episodes"] for x in load_json(OLD_EVAL)["per_instruction"]}
    diff, rows, steps, true = [], [], 0, {k: 0 for k in cd.OTHERS}
    for t in plan["tasks"]:
        rec, x = load("probe", plan, t)
        bad += x
        if rec is None:
            continue
        m, o, k = rec["meta"], ev[t["first"]][t["episode"]], t["first"]
        hit = np.flatnonzero(rec["pred"][:300])
        first = int(hit[0]) + 1 if len(hit) else None
        steps, true[k] = steps + m["steps"], true[k] + (first is not None)
        diff += [] if (first is not None, first or 300, m["seed"], m["start_desc"]) == (o["success"], o["steps"], o["seed"], o["start"]) else [f"{t['file']}：首次成立 {first}，旧评估 {o['success']} {o['steps']}"]
        diff += [] if any("knob" in j or "stove" in j for j in m["joints"]) else [f"{t['file']}：场景里没有炉子开关"]
        rows.append([f"#{k} {cd.SHORT[k]}", t["episode"], m["scene_name"], str(m["start_pred"]), first or "没有", m["r"] or "—", "是" if m["start_checks"] and m["start_checks"][0]["repositioned"] else "否"])
    items = [("齐全与自洽；两件事的谓词在起点上都是假的", not bad, f"{len(plan['tasks'])} 个记录，问题 {len(bad)}"), ("4. 9 条新链：炉子开关在；第一件事首次成立的步和成败与旧评估相同", not diff, f"不同 {len(diff)}"), ("4. 每条链的第一件事都见过变真", all(true.values()), f"{true}")]
    if not all(ok for _, ok, _ in items):
        return refuse(items, bad + diff)
    write("probe", plan, items, ["# 第 6 节第 4 条：9 条新链", "", *item_table(items), *hs.table(["第一件事", "编号", "场景", "起点上两个谓词", "首次成立的步", "报完成", "移过位"], rows), cost("probe", len(rows), steps)], passed=True)
    return True


def first_check(plan, t):
    rec, bad = load("first", plan, t)
    if bad:
        return {"bad": bad}
    return {"bad": [], "steps": rec["meta"]["steps"], "moved": int((rec["phase"] >= 0).sum()), "free": int(np.isin(rec["phase"], cd.CAPPED_PHASES).sum()), **cs.against(rec, hs.load(old_file(t["episode"])), region())}


def first_row(plan, t):
    return cs.first_row(hs.load(BASE / "first" / t["file"]), region(), js.elbow())


def old_row(plan, e):
    """旧记录的一行；53 个有逐子步接触记录的，另带移位中的碰撞。"""
    rec, p = hs.load(old_file(e)), JAM / f"D_p10_ep{e:03d}.npz"
    rec["meta"].update(first=cd.D_CHAIN, way="as_is")
    row = cs.basic(rec, region())
    if p.exists():
        con = js.row_of(hs.load(p), js.elbow(), region())["move"]
        row.update(collision=con["collision"], crash_max=max([v["max"] for k, v in con["contact"].items() if k in js.KINDS and v["max"] is not None], default=0.0))
    return row


def torque(plan, rows, stuck):
    """没救回的（没到位或者整条链没做成的）：移位末步第 0 个子步的力矩拆分。"""
    miss = [r for r in rows if r["episode"] in stuck and not (r["arrived"] and r["success"])]
    if not miss:
        return {}
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs
    from cerebel.evaluation.cap import TorqueSplit
    scene, out = LiberoGoalScene(instruction_specs()[cd.D_CHAIN]["task_id"]), {}
    scene.reset(seed=0)
    split = TorqueSplit(scene.physics)
    for r in miss:
        rec = hs.load(BASE / "first" / f"first/{cd.D_CHAIN:02d}_{r['way']}_ep{r['episode']:03d}.npz")
        i = cs.SUB * (r["r"] + r["n"] - 1)
        S, gap = split(rec, i)
        hit = (rec["jam_limit_sub"] == i) & (rec["jam_limit_joint"] == [str(j) for j in rec["jam_joints"]].index("robot0_joint4")) & (rec["jam_limit_side"] > 0)
        out.setdefault(r["way"], {})[str(r["episode"])] = {"joint4": S[:, 3].tolist(), "joint6": [float(S[0, 5]), float(S[1, 5]), float(rec["jam_tau_req"][i, 5])], "gap": gap, "limit4": float(rec["jam_limit_force"][hit].max()) if hit.any() else 0.0}
    scene.close()
    return out


def verify_first(n_jobs=10):
    batch.need_clean()
    plan, bad = plan_of("first")
    got = each(first_check, plan, plan["tasks"], n_jobs)
    bad += [x for g in got for x in g["bad"]]
    items = [("5. 齐全；与自己前后对得上：报完成的步、移位的相、手臂的逐子步记录", not bad, f"{len(got)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    diff = [f"{t['file']} 到第 {g['n']} 步：{g['diff']}" for t, g in zip(plan["tasks"], got) if g["diff"]]
    by = {w: [g for t, g in zip(plan["tasks"], got) if t["way"] == w] for w in cd.CANDIDATES}
    whole = {w: sum(g["whole"] for g in v) for w, v in by.items()}
    items += [("2. 第一条被改动的命令之前与旧记录逐位相同，从没改动过的整条相同", not diff, f"{len(got)} 对、{sum(g['n'] for g in got):,} 步，不同 {len(diff)}"),
              (f"2. 封顶 3 度，从没改动过的正好 {cd.NEVER} 个；松开没有", whole == {"cap3": cd.NEVER, "release": 0}, f"{whole}"),
              ("3. 每一步移位命令从 State 重算相同；松开那一支，控制器的朝向目标贴着手此刻的朝向", True, f"移位 {sum(g['moved'] for g in got):,} 步；松开的平移、下降 {sum(g['free'] for g in by['release']):,} 步，都在 1e−5 弧度以内")]
    if not all(ok for _, ok, _ in items):
        return refuse(items, diff)
    rows = each(first_row, plan, plan["tasks"], n_jobs)
    old = {r["episode"]: r for r in each(old_row, plan, sorted({t["episode"] for t in plan["tasks"]}), n_jobs)}
    pick = cs.choose(rows, js.STUCK)
    splits = torque(plan, rows, js.STUCK)
    pred = cs.predictions(rows, pick)
    lines = ["# 首批：救不救得回来，选一个", "", *item_table(items), *cs.first_lines(rows, old, pick, splits, {w: {"whole_ok": whole[w]} for w in whole}), "## 预测（只看首批的）", "", *hs.table(["", "内容", "数", "判定"], [p for p in pred if p[2] != "正式批没跑"]), cost("first", len(got), sum(g["steps"] for g in got))]
    write("first", plan, items, lines, passed=pick["chosen"] is not None, pick=pick, predictions=pred, rows=rows, old=list(old.values()), splits=splits)
    return True


def formal_check(plan, pair):
    a, b = pair
    (x, bad), (y, more) = load("formal", plan, a), load("formal", plan, b)
    if bad or more:
        return {"bad": bad + more}
    return {"bad": [], "steps": x["meta"]["steps"] + y["meta"]["steps"], "moved": int((x["phase"] >= 0).sum() + (y["phase"] >= 0).sum()), **cs.against(x, y, region())}


def formal_row(plan, t):
    return cs.formal_row(hs.load(BASE / "formal" / t["file"]), region(), js.elbow())


def verify_formal(n_jobs=16):
    batch.need_clean()
    plan, bad = plan_of("formal")
    first = load_json(BASE / "first/report.json")
    chosen = first["pick"]["chosen"]
    base = {(t["first"], t["episode"]): t for t in plan["tasks"] if t["way"] == "as_is"}
    todo = [(t, base[t["first"], t["episode"]]) for t in plan["tasks"] if t["way"] == chosen]
    got = each(formal_check, plan, todo, n_jobs)
    bad += [x for g in got for x in g["bad"]]
    bad += [] if plan["commit"] == load_json(BASE / "first/plan.json")["commit"] else ["首批和正式批不是同一个提交"]
    items = [("5. 齐全；与自己前后对得上；两件事的谓词在每个起点上都是假的", not bad, f"{2 * len(got)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    diff = [f"{t[0]['file']} 到第 {g['n']} 步：{g['diff']}" for t, g in zip(todo, got) if g["diff"]]
    items += [("4. 两支在第一条被改动的命令之前逐位相同，从没改动过的整条相同", not diff, f"{len(got)} 对、{sum(g['n'] for g in got):,} 步，整条相同 {sum(g['whole'] for g in got)} 对，不同 {len(diff)}"), ("3. 每一步移位命令从 State 重算相同", True, f"{sum(g['moved'] for g in got):,} 步")]
    if diff:
        return refuse(items, diff)
    rows = each(formal_row, plan, plan["tasks"], n_jobs)
    P = cs.pairs(rows, chosen)
    T = cs.tests(P)
    pred = cs.predictions(first["rows"], first["pick"], rows, T)
    lines = [f"# 正式批：原样 对 {cd.NAMES[chosen]}", "", *item_table(items), *cs.formal_lines(rows, chosen, T, P), "## 预测", "", *hs.table(["", "内容", "数", "判定"], pred), cost("formal", len(rows), sum(g["steps"] for g in got))]
    write("formal", plan, items, lines, passed=True, chosen=chosen, tests=T, predictions=pred, rows=rows)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("synth")
    for c in ("run", "worker", "verify"):
        p = sub.add_parser(c)
        p.add_argument("batch", choices=tuple(NEEDS))
        if c == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        if c == "run":
            p.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n)
    ok = synth() if a.cmd == "synth" else run(a.batch, a.jobs) if a.cmd == "run" else {"same": verify_same, "probe": verify_probe, "first": verify_first, "formal": verify_formal}[a.batch]()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
