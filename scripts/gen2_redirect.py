"""提起碗后换去向 · B0、B1、B2 的运行入口（设计、种子、判据见 docs/gen2/redirect.md；写死的数在 evaluation/redirect_design.py）。

    python scripts/gen2_redirect.py map            # B0 第 1 条：合成边界例子、真场景里的指令 / 目标 / 支撑 / 坐标 / 手写保持、旧 S 链十步的数、种子重叠 → map/
    python scripts/gen2_redirect.py run b0         # 282 回合；map 没过就拒绝
    python scripts/gen2_redirect.py verify b0      # 第 2～4 条 → b0/report.json；有一条不符就停
    python scripts/gen2_redirect.py run b1         # 150 回合；b0 没过就拒绝
    python scripts/gen2_redirect.py verify b1      # 每个来源单独判 → b1/report.json
    python scripts/gen2_redirect.py run b2         # 正式批 4,200 回合，默认拒绝；2026-12-26 批准的那一次加了 --jingqi_approved
    python scripts/gen2_redirect.py verify b2      # 先核齐全、前缀、噪声和放稳窗口，有一条不过就停、不看成败；都过了才算分 → b2/report.json（出表在 evaluation/redirect_report.py）

输出在 runs/gen2_redirect/，不覆盖已有的；跑批的办法见 evaluation/batch.py。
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
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import redirect_design as rd
from cerebel.evaluation import redirect_report as rr
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation.batch import load_json
from cerebel.evaluation.confirm_rules import first_run

BASE = Path("runs/gen2_redirect")
OLD_S = "runs/gen2_handoff/formal/steps/S_p10_ep{:03d}.npz"
V21 = "runs/gen2_v2_1/a1/P1_i1_dev0/steps/01_ep{:03d}.npz"
OLD_EVAL = "runs/libero/names_aug_objaug/eval_ep0100_n50_s0/results.json"
dump = lambda x: json.dumps(x, ensure_ascii=False, indent=1, default=lambda v: v.item()) + "\n"
item_table = lambda items: hs.table(["项", "结果", "说明"], [[a, "通过" if ok else "**不通过**", s] for a, ok, s in items])


def needs(path, what):
    p = BASE / path
    if not p.exists() or not load_json(p)["passed"]:
        raise SystemExit(f"{what}还没有过，不能往下跑")
    if not batch.same_code(load_json(p)["commit"]):
        raise SystemExit(f"{what}之后改过代码：先重做")


# ======================================================================
# B0 第 1 条
# ======================================================================
def check_scene():
    """真场景：指令和原生目标、支撑刚体、坐标参照、手写保持的方向。→ [(名称, 过不过, 说明)]。"""
    from cerebel.actions import mat_to_quat
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs
    from cerebel.evaluation.redirect import RedirectLog, RedirectMiddle
    specs, out = instruction_specs(), []
    bad = [k for k in rd.SOURCES if specs[k]["text"] != rd.TEXT[k] or specs[k]["goal"] != rd.GOAL[k]]
    out.append(("指令文本和 LIBERO 自己的完成谓词", not bad, "；".join(f"#{k} {specs[k]['text']} → {specs[k]['goal'][0]}" for k in rd.SOURCES)))
    scene = LiberoGoalScene(specs[rd.SCENE]["task_id"], substeps=True)
    text, ok = [], True
    for k in rd.SOURCES:                                            # 把碗放到目标上方 2 厘米、松手落下去：只有这个谓词变真，支撑认得出来
        state = scene.reset(scene.init_states[0], seed=0)
        log, spec, noop = RedirectLog(scene), scene.state_spec, np.array([0, 0, 0, 0, 0, 0, -1.0])
        kind, name = rd.REF[k]
        at = state["site_pos"][spec.sites.index(name)] if kind == "site" else state["obj_pos"][spec.objects.index(name)]
        scene.physics.translate_object(rd.BOWL, at + [0, 0, 0.05] - state["obj_pos"][spec.objects.index(rd.BOWL)])
        log.start(state)
        for _ in range(40):
            log.before_step({"stage": 0, "instr": 0, "sampled": False}, None, noop)
            log.after_step(scene.step(noop), 0)
        a = log.arrays({"source": k})
        rec = {**a, "meta": json.loads(str(a["meta"]))}
        got = {j: bool(rec[f"pred{j}"][-1]) for j in rd.SOURCES}
        sup = {j: int(rs.supported(rec, j)[-10:].sum()) for j in rd.SOURCES}
        rel = rs.relative(rec, k)[-1]
        t = rs.touch(rec)
        good = got == {j: j == k for j in rd.SOURCES} and sup == {j: 10 * (j == k) for j in rd.SOURCES} and np.linalg.norm(rel) < 0.12 and not t["hand"].any()
        ok &= good
        bodies = sorted({str(b) for b, m in zip(rec["contact_bodies"], rec["contact_mask"][-10:].T) if m.any()})
        text.append(f"{rd.NAMES[k]}：谓词 {[j for j in got if got[j]]}，末 10 步碰着 {bodies}，碗心相对参照 {np.round(1000 * rel).astype(int).tolist()} 毫米")
    out.append(("碗落到三个目标上：只有对应的谓词成立，支撑认对，相对坐标合理", ok, "；".join(text)))
    # 手写保持：先走一段带转动的动作，再回到先前记下的位姿
    from cerebel.config import Config
    from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
    from cerebel.runtime import angle_between
    state = scene.reset(scene.init_states[0], seed=0)
    mid = RedirectMiddle(None, Config(), None, None, source=1, branch="hold", cut=None, i_bowl=0, max_pos=scene.control_spec.pos_scale, max_rot=scene.control_spec.rot_scale)
    mid.stage, mid.p0, mid.q0 = rd.HOLD, state["eef_pos"].copy(), state["eef_quat"].copy()
    for _ in range(12):
        state = scene.step(np.array([0.5, 0.4, -0.3, 0.3, -0.2, 0.4, 1.0]))
    far = (float(np.linalg.norm(state["eef_pos"] - mid.p0)), float(np.degrees(angle_between(mid.q0, state["eef_quat"]))))
    adapter = ControlAdapter(LIBERO_OSC_ACTIONS, scene.control_spec)
    for _ in range(60):
        mid.state = state
        state = scene.step(adapter(mid.act(), state))
    near = (float(np.linalg.norm(state["eef_pos"] - mid.p0)), float(np.degrees(angle_between(mid.q0, state["eef_quat"]))))
    out.append(("手写保持的方向：从偏开处回到记下的位姿", far[0] > 0.05 and far[1] > 10 and near[0] < 0.005 and near[1] < 2, f"偏开 {100 * far[0]:.1f} 厘米、{far[1]:.0f} 度；60 步后差 {1000 * near[0]:.2f} 毫米、{near[1]:.2f} 度"))
    off = mat_to_quat(scene.physics.eef_rot_offset())
    out.append(("手和 TCP 之间是固定旋转", bool(np.allclose(np.abs(off), np.abs(scene.state_spec.tcp_offset), atol=1e-9)), f"{np.round(off, 6).tolist()}"))
    scene.close()
    return out


def check_old_s():
    """第 1 节里从小闭环正式批 S 链十步读到的数，用这里的触发和接触函数重算。"""
    regions = load_json(REGIONS_PATH)["instructions"]
    f_, none, hold, outside, r_, free = [], [], 0, 0, 0, 0
    for e in range(200):
        rec = hs.load(OLD_S.format(e))
        n = rec["meta"]["r"] or rs.FIRST_MAX                         # 只看第一段
        T = rec["meta"]["steps"]
        head = {k: v[:n] if len(v) == T else v[:n + 1] if len(v) == T + 1 else v for k, v in rec.items() if k != "meta" and np.ndim(v)} | {"meta": rec["meta"]}
        t = rs.touch(head)
        f = rs.trigger(head, pred=head["pred"])
        if rec["meta"]["r"] is not None:
            r_ += 1
            free += not t["hand"][rec["meta"]["r"] - 1]
        if e == 23:
            odd = (not t["hand"][57], t["hold"][60], not t["other"][57:61].any())
        if f is None:
            none.append(e)
            continue
        f_.append(f)
        hold += bool(t["hold"][f - 1])
        p = rec["state_eef_pos"][f]
        outside += all(np.linalg.norm(p - np.asarray(regions[rd.TEXT[k]]["pos_mean"])) > max(3 * regions[rd.TEXT[k]]["rms_radius"], 0.03) for k in rd.SOURCES)
    got = {"触发": len(f_), "没触发": none, "最早": min(f_), "最晚": max(f_), "中位": float(np.median(f_)), "触发步拿着": hold, "都在起始区外": outside, "报完成": r_, "报的那步手没碰碗": free, "23 号": list(map(bool, odd))}
    want = {"触发": 199, "没触发": [63], "最早": 43, "最晚": 63, "中位": 53.0, "触发步拿着": 194, "都在起始区外": 199, "报完成": 196, "报的那步手没碰碗": 148, "23 号": [True, True, True]}
    return [("旧 S 链十步，第 1 节的数", got == want, f"{got}" + ("" if got == want else f"，应为 {want}"))]


def check_seeds():
    """新种子和第二句用的种子，与 runs/ 里已有的评估种子不重叠（旧数复现除外）；第二句的种子也不与任何回合种子相同。"""
    new = {t["seed"] for b in ("b0", "b1", "b2") for t in rd.tasks(b) if t["group"] != "old"}
    second = {s + rd.SEED2 for s in new}
    used = batch.seeds_in_runs(skip=(BASE,))
    hit = {s: used[s] for s in sorted(new | second) if s in used}
    return [("新种子与已有评估种子不重叠", not hit and not new & second, f"新种子 {len(new)} 个（{min(new)}～{max(new)}），第二句 {len(second)} 个；runs/ 里出现过的种子 {len(used)} 个；重叠 {hit or 0}")]


def mapping():
    batch.need_clean()
    from cerebel.evaluation import redirect_synth
    items = [(f"合成：{n}", ok, t) for n, ok, t in redirect_synth.items()] + check_scene() + check_old_s() + check_seeds()
    ok = all(x for _, x, _ in items)
    lines = ["# B0 第 1 条：映射和边界例子", "", *item_table(items)]
    batch.write_new({BASE / "map/map.json": dump({"passed": ok, "commit": batch.head(), "items": [[a, bool(b), c] for a, b, c in items]}), BASE / "map/map.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


# ======================================================================
# 运行
# ======================================================================
def allowed(name, approved):
    if not rd.APPROVED[name] and not approved:
        raise SystemExit("正式批（B2）没有批准，拒绝运行。Jingqi 批准之后才能加 --jingqi_approved")
    needs({"b0": "map/map.json", "b1": "b0/report.json", "b2": "b1/report.json"}[name], {"b0": "映射和边界例子", "b1": "B0", "b2": "B1"}[name])


def run(name, n_jobs, approved):
    allowed(name, approved)
    return batch.launch(__file__, BASE / name, name, {"design_sha256": rd.DESIGN_SHA256, "tasks": rd.tasks(name)}, n_jobs, ["--jingqi_approved"] if approved else [])


def worker(name, i, n, approved):
    allowed(name, approved)
    from cerebel.envs.libero import LiberoGoalScene
    from cerebel.evaluation.redirect import BareLog, RedirectLog, run_redirect
    out = BASE / name
    mine = sorted(load_json(out / "plan.json")["tasks"], key=lambda t: (t["scene"], not t["record"]))[i::n]
    todo = [t for t in mine if not (out / t["file"]).exists()]
    if not todo:
        return
    kit, specs, info = batch.rig()
    if any((specs[k]["text"], specs[k]["goal"]) != (rd.TEXT[k], rd.GOAL[k]) for k in rd.SOURCES):
        raise SystemExit("指令与编号对不上")
    scene, key = None, None
    for t in todo:
        if key != (t["scene"], t["record"]):
            if scene is not None:
                scene.close()
            key = (t["scene"], t["record"])
            scene = LiberoGoalScene(specs[t["scene"]]["task_id"], substeps=t["record"])
            if len(scene.init_states) != rd.STARTS:
                raise SystemExit(f"官方起点有 {len(scene.init_states)} 个")
        t0, log = time.time(), RedirectLog(scene) if t["record"] else BareLog()
        r = run_redirect(scene, kit, t["source"], t["branch"], t["seed"], scene.init_states[t["start"]], cut=t["cut"], log=log)
        meta = dict(info, batch=name, **t, **{k: v for k, v in r.items() if k not in t}, scene_name=scene.name, start_desc=f"init_states[{t['start']}]", seconds=round(time.time() - t0, 2), tau=None)
        batch.save_once(out / t["file"], log.arrays(meta), i)
        print(f"{t['file']}  {time.time() - t0:.1f} 秒", flush=True)      # 核对之前不看结果
    scene.close()


# ======================================================================
# 核对
# ======================================================================
def complete(name):
    plan = load_json(BASE / name / "plan.json")
    recs, bad = records(name, plan, plan["tasks"])
    return recs, plan_diff(name, plan) + bad


def plan_diff(name, plan):
    return [] if plan["tasks"] == json.loads(json.dumps(rd.tasks(name))) else ["plan.json 的清单与设计不同"]


def records(name, plan, tasks):
    """读这些回合并逐个核：在不在、来源信息对不对、自己前后对不对得上。→ ({文件: 记录}, 问题)。"""
    out, recs, bad = BASE / name, {}, []
    for t in tasks:
        if not (out / t["file"]).exists():
            bad.append(f"{t['file']} 没有")
            continue
        rec = hs.load(out / t["file"])
        want = {**t, "git_commit": plan["commit"], "git_dirty": False, "ckpt_sha256": plan["ckpt_sha256"], "ema": plan["ema"], "batch": name}
        bad += [f"{t['file']}：{k} = {rec['meta'][k]}，应为 {v}" for k, v in want.items() if rec["meta"][k] != v]
        bad += [f"{t['file']}：{x}" for x in (rs.self_check(rec) if t["record"] else [])]
        recs[t["file"]] = rec
    return recs, bad


def cost(recs, name, steps=None):
    q = [json.loads(x) for x in open(BASE / name / "queue.jsonl")]
    size = sum((BASE / name / f).stat().st_size for f in recs)
    return f"{len(recs)} 回合、{sum(r['meta']['steps'] for r in recs.values()) if steps is None else steps:,} 步，{q[-1]['jobs']} 并发 {sum(x['wall'] for x in q):.0f} 秒，{size / 2 ** 20:.0f} MB"


def refuse(items, details):
    print("\n".join(item_table(items)), *details[:30], sep="\n")
    print("核对没有全过：停。没有写报表")
    return False


def old_checks(recs):
    """旧评估各自的场景和起点：#1 与 V2.1 的逐步记录逐位比；#5、#9 与旧 results.json 的首次成立步数和成败比。"""
    bad1, steps, n_r, bad2 = [], 0, 0, []
    for i in range(rd.OLD_N):
        rec, old = recs[f"old/1_old_ep{i:03d}.npz"], hs.load(V21.format(i))
        r = first_run(old["pred"][:rs.FIRST_MAX], rs.DONE_HOLD)
        n = rs.FIRST_MAX if r is None else r + rd.AFTER
        d = hs.prefix_diff(rec, old, n) + ([] if rec["meta"]["r"] == r and rec["meta"]["steps"] == n and rec["meta"]["seed"] == old["meta"]["seed"] else ["报完成的步或总步数"])
        steps, n_r = steps + n, n_r + (r is not None)
        bad1 += [f"#1 {i} 号：{d}"] if d else []
    ev = {x["index"]: x["episodes"] for x in load_json(OLD_EVAL)["per_instruction"]}
    for k in (5, 9):
        for i in range(rd.OLD_N):
            m, p, o = recs[f"old/{k}_old_ep{i:03d}.npz"]["meta"], recs[f"old/{k}_old_ep{i:03d}.npz"][f"pred{k}"], ev[k][i]
            first = next((t for t in range(1, rs.FIRST_MAX + 1) if t <= len(p) and p[t - 1]), None)
            if (first is not None, first or rs.FIRST_MAX, m["seed"], m["start_desc"]) != (o["success"], o["steps"], o["seed"], o["start"]):
                bad2.append(f"#{k} {i} 号：首次成立 {first}，旧结果 {o['success']} {o['steps']}")
    return [("2. #1 种子 1000～1019，与 V2.1 的 P1 逐位相同（到 r+20，没报的到上限）", not bad1 and n_r == 17, f"{rd.OLD_N} 回合、{steps} 步，报了 {n_r} 个，不同 {len(bad1)}"),
            ("2. #5、#9，首次谓词成立的步数和成败与旧评估相同", not bad2, f"{2 * rd.OLD_N} 回合，不同 {len(bad2)}")], bad1 + bad2


def prefix_checks(recs, n_ep, group):
    n, bad = prefix_counts(recs, range(n_ep), group)
    return prefix_items(n, bad, n_ep), bad


def prefix_counts(recs, episodes, group):
    """同编号的初态和设施；每个来源各支到 f 逐位相同；H 三支到 f+20；六支第二句之后取噪声前的随机流按块对应；O 不混进来；前缀里只有原来那条指令。"""
    bad, n_start, n_pre, steps, n_noise, trig, none = [], 0, 0, 0, 0, {s: 0 for s in rd.SOURCES}, {s: [] for s in rd.SOURCES}
    R = lambda s, b, i: recs[f"{group}/{s}_{b}_ep{i:03d}.npz"]
    for i in episodes:
        a = R(rd.SOURCES[0], "O", i)
        for s in rd.SOURCES:
            for b in rd.BRANCHES:
                x = R(s, b, i)
                n_start += 1
                if not (hs.same(x["flat"][:1], a["flat"][:1]) and all(hs.same(x[f"state_{k}"][:1], a[f"state_{k}"][:1]) for k in rs.FRAMES) and all(x[k].tolist() == a[k].tolist() for k in hs.WHOLE_KEYS)):
                    bad.append(f"{i} 号 来源 {s} {b}：初态或设施不同")
            o, f = R(s, "O", i), R(s, "O", i)["meta"]["f"]
            (none[s].append(i) if f is None else trig.__setitem__(s, trig[s] + 1))
            for b in rd.BRANCHES[1:]:
                x = R(s, b, i)
                n = f if f is not None else o["meta"]["steps"]
                d = hs.prefix_diff(x, o, n, rs.STEP_EXTRA) + ([] if x["meta"]["f"] == f and (f is not None or x["meta"]["steps"] == n) else ["触发步"])
                d += [] if [q for q in x["meta"]["samples"] if q["step"] <= n] == [q for q in o["meta"]["samples"] if q["step"] <= n] else ["采样时的观测历史或随机流"]
                d += [] if f is None or (x["meta"]["dropped"], x["meta"]["count_f"]) == (o["meta"]["dropped"], o["meta"]["count_f"]) else ["f 步的队列长度或计数"]
                n_pre, steps = n_pre + 1, steps + n
                bad += [f"{i} 号 来源 {s} {b} 对 O，到第 {n} 步：{d}"] if d else []
            if f is None:
                continue
            h = [R(s, f"H{k}", i) for k in rd.SOURCES]
            for x in h[1:]:
                d = hs.prefix_diff(x, h[0], f + rd.WAIT, rs.STEP_EXTRA)
                n_pre, steps = n_pre + 1, steps + f + rd.WAIT
                bad += [f"{i} 号 来源 {s} H 各支到 f+20：{d}"] if d else []
            noise = {b: [q["noise"] for q in R(s, b, i)["meta"]["samples"] if q["step"] > R(s, b, i)["meta"]["second"]] for b in rd.BRANCHES[1:]}
            m = min(map(len, noise.values()))
            n_noise += m
            bad += [] if m and len({tuple(v[:m]) for v in noise.values()}) == 1 else [f"{i} 号 来源 {s}：六支第二句之后的随机流对不上"]
            later = [q["noise"] for q in o["meta"]["samples"] if q["step"] > f]
            bad += [f"{i} 号 来源 {s}：O 的随机流被重设了"] if set(later) & set(noise["I1"]) else []
    return {"start": n_start, "pre": n_pre, "steps": steps, "noise": n_noise, "trig": trig, "none": none}, bad


def prefix_items(n, bad, n_ep):
    n_start, n_pre, steps, n_noise, trig, none = (n[k] for k in ("start", "pre", "steps", "noise", "trig", "none"))
    return [("4. 同编号各来源、各支的初态和设施相同", not any("初态" in x for x in bad), f"{n_start} 个记录"),
             ("4. 每个来源各支到 f 逐位相同（状态、命令、谓词、接触、观测历史）；H 三支到 f+20", not any("到第" in x or "到 f+20" in x for x in bad), f"{n_pre} 对、{steps:,} 步"),
             ("4. 六支第二句之后的随机流按动作块对应，O 不重设", not any("随机流对不上" in x or "被重设" in x for x in bad), f"比了 {n_noise} 个动作块"),
             ("4. 每个来源都有可比的前缀", all(trig.values()), "，".join(f"#{s} 触发 {trig[s]}/{n_ep}" + (f"（没触发 {none[s]}）" if none[s] else "") for s in rd.SOURCES))]


def verify_b0():
    recs, bad = complete("b0")
    items = [("齐全与自洽：触发、换句、计数、采样、观测历史从逐步记录重算相同；没有移位，等待时不采样", not bad, f"{len(recs)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    a, d1 = old_checks(recs)
    b, d2 = prefix_checks(recs, rd.CUT_N, "cut")
    n, steps, d3 = 0, 0, []
    for s in rd.SOURCES:
        for br in ("O", f"H{s}"):
            one = recs[f"cut/{s}_{br}_ep000.npz"]
            for g in ("repeat", "off"):
                x = recs[f"{g}/{s}_{br}_ep000.npz"]
                keys = [k for k in x if k != "meta" and (g == "off" or not k.startswith("contact_"))]
                d = [k for k in keys if not hs.same(x[k], one[k])] + [k for k in ("steps", "f", "r", "second", "dropped", "end", "samples", "events") if x["meta"][k] != one["meta"][k]]
                d += [] if g == "off" or hs.contacts(x, x["meta"]["steps"]) == hs.contacts(one, one["meta"]["steps"]) else ["接触"]
                n, steps = n + 1, steps + x["meta"]["steps"]
                d3 += [f"{g} 来源 {s} {br}：{d}"] if d else []
    items += a + b + [("3. 重跑一次、关掉附加记录跑一次，轨迹相同", not d3, f"{n} 回合、{steps} 步，不同 {len(d3)}")]
    ok = all(x for _, x, _ in items)
    if not ok:
        return refuse(items, d1 + d2 + d3)
    rows = [[f"#{s} {rd.NAMES[s]}", *(f"{min(v)}～{max(v)}，中位 {np.median(v):g}" for v in [[recs[f"cut/{s}_O_ep{i:03d}.npz"]["meta"]["f"] for i in range(rd.CUT_N) if recs[f"cut/{s}_O_ep{i:03d}.npz"]["meta"]["f"]]]),
             sum(bool(rs.touch(recs[f"cut/{s}_O_ep{i:03d}.npz"])["hold"][recs[f"cut/{s}_O_ep{i:03d}.npz"]["meta"]["f"] - 1]) for i in range(rd.CUT_N) if recs[f"cut/{s}_O_ep{i:03d}.npz"]["meta"]["f"])] for s in rd.SOURCES]
    lines = ["# B0：映射与复现", "", *item_table(items), "短批的触发（只列数，不比结局）：", "", *hs.table(["来源", "触发步", "触发步拿着的回合"], rows), "开销：" + cost(recs, "b0")]
    batch.write_new({BASE / "b0/report.json": dump({"passed": ok, "commit": load_json(BASE / "b0/plan.json")["commit"], "items": [[a_, bool(b_), c_] for a_, b_, c_ in items]}), BASE / "b0/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


def verify_b1():
    recs, bad = complete("b1")
    items = [("齐全与自洽", not bad, f"{len(recs)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    rows = [rs.hold_row(r) for r in recs.values()]
    g = rs.hold_gate(rows)
    ok = all(x["passed"] for x in g.values())
    gate = hs.table(["来源", "起点", "触发 n（要 ≥ 40）", "两项同时合格", "要 ≥", "结果"], [[f"#{s} {rd.NAMES[s]}", x["episodes"], x["n"], x["ok"], x["need"], "过" if x["passed"] else "**没过**" + ("" if x["covered"] else "（覆盖不够）")] for s, x in g.items()])
    trig = lambda s: [r for r in rows if r["source"] == s and r["f"] is not None]
    med = lambda v, u=1.0, f="{:.2f}": hs.spread([u * x for x in v], f)
    last = str
    drift = hs.table(["来源", "第 20 步手速（毫米/秒）", "末 5 步手速", "手漂移 20 步（毫米）", "200 步", "转动 20 步（度）", "200 步", "碗在手里的漂移 20 步（毫米）", "200 步"],
                     [[f"#{s}", med([r["speed"] for r in trig(s)], 1000), med([v for r in trig(s) for v in r["last5"]], 1000), *(med([r[k][n] for r in trig(s) if n in r[k]], 1000 if k != "turn" else 1) for k in ("hand_drift", "turn", "bowl_drift") for n in (20, 200))] for s in rd.SOURCES])
    hist = hs.table(["来源", "触发步拿着", "等待 20 步里有离手的步", "有碰着手以外的", "第 20 步没拿着", "手速超的", "200 步内离过手", "碰过手以外的", "第 200 步拿着", "没触发"],
                    [[f"#{s}", sum(r["hold_f"] for r in trig(s)), sum(r["no_hand_20"] > 0 for r in trig(s)), sum(r["other_20"] > 0 for r in trig(s)), sum(not r["hold"] for r in trig(s)), sum(r["speed"] >= rd.STILL_SPEED for r in trig(s)),
                      sum(r["lost_at"] is not None for r in trig(s)), sum(r["other_at"] is not None for r in trig(s)), sum(r["hold_end"] for r in trig(s)), last([r["episode"] for r in rows if r["source"] == s and r["f"] is None])] for s in rd.SOURCES])
    fail = hs.table(["来源", "编号", "触发步", "第 20 步拿着", "手速（毫米/秒）", "等待里不是“拿着”的步", "离手的步", "碰外物的步", "离手 / 碰外物最早在第几步"],
                    [[f"#{r['source']}", r["episode"], r["f"], "是" if r["hold"] else "否", f"{1000 * r['speed']:.2f}", r["not_hold_20"], r["no_hand_20"], r["other_20"], f"{r['lost_at'] or '—'} / {r['other_at'] or '—'}"] for r in rows if r["f"] is not None and not r["ok"]])
    pred = [("Claude 1", "保持批：三个来源都过 95% 那条", "，".join(f"#{s} {x['ok']}/{x['n']}" for s, x in g.items()), "成立" if ok else "不成立"),
            *((w, t, "B2 没有批准，没有跑", "不可判") for w, t in (("Claude 2", "立刻改口的代价在 −8～+3 个百分点"), ("Claude 3", "立刻说，三个去向都做成 ≥ 75%"), ("Claude 4", "停后重说 − 立刻重说在 −20～+2"), ("Claude 5", "六种立刻改口每种 ≥ 80%"),
                                                                 ("Astra 1", "I 三去向全做成超过 60%，H 低于 I"), ("Astra 2", "等待后改口 − 等待后重说为负，绝对值 < 20"), ("Astra 3", "#1、#9 之间的重说与改口双支接续率")))]
    lines = ["# B1：保持单测", "", *item_table(items), *gate, "合格 = 第 f+20 步“拿着”，并且这一步手速 < 10 毫米/秒。下面只列数，不参与放行。", "", *drift, *hist, "没合格的：", "", *fail, "## 预测", "", *hs.table(["", "内容", "数", "判定"], pred),
             "开销：" + cost(recs, "b1")]
    batch.write_new({BASE / "b1/report.json": dump({"passed": ok, "commit": load_json(BASE / "b1/plan.json")["commit"], "gate": g, "rows": rows, "predictions": pred}), BASE / "b1/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return ok


def b2_check(plan, i):
    """第 i 号开头的 21 个记录：齐全、自洽、前缀、噪声、放稳窗口。不看成败。"""
    recs, bad = records("b2", plan, [t for t in plan["tasks"] if t["episode"] == i])
    if bad:
        return {"bad": bad, "n": len(recs)}
    n, wrong = prefix_counts(recs, [i], "steps")
    short = [f for f, x in recs.items() if x["meta"]["r"] is not None and len(x["action_cmd"]) < x["meta"]["r"] + rd.AFTER]
    return {"bad": [], "n": len(recs), "total": sum(x["meta"]["steps"] for x in recs.values()), "prefix": n, "wrong": wrong, "short": short}


def b2_rows(plan, i):
    """第 i 号开头的 21 行：三项分数和诊断。"""
    out = []
    for t in plan["tasks"]:
        if t["episode"] == i:
            rec = hs.load(BASE / "b2" / t["file"])
            row = rs.row_of(rec)
            out.append(dict(row, detail=rr.detail(rec, row)))
    return out


def verify_b2(n_jobs=16):
    """先核齐全、前缀、噪声和放稳窗口，有一条不过就停，不看成败；都过了才算分、写报表。"""
    batch.need_clean()                                              # 报表代码也要是提交过的
    plan = load_json(BASE / "b2/plan.json")
    todo = range(rd.FORMAL_N)
    each = lambda f: list(map(partial(f, plan), todo)) if n_jobs == 1 else pool.map(partial(f, plan), todo, chunksize=4)
    pool = None if n_jobs == 1 else Pool(n_jobs)
    got = each(b2_check)
    bad = plan_diff("b2", plan) + [x for g in got for x in g["bad"]]
    items = [("齐全与自洽：触发、换句、计数、采样、观测历史从逐步记录重算相同；没有移位，等待时不采样", not bad, f"{sum(g['n'] for g in got)} 个记录，问题 {len(bad)}")]
    if bad:
        return refuse(items, bad)
    P, bad, short = [g["prefix"] for g in got], [x for g in got for x in g["wrong"]], [x for g in got for x in g["short"]]
    n = {k: sum(p[k] for p in P) for k in ("start", "pre", "steps", "noise")} | {"trig": {s: sum(p["trig"][s] for p in P) for s in rd.SOURCES}, "none": {s: [i for p in P for i in p["none"][s]] for s in rd.SOURCES}}
    items += prefix_items(n, bad, rd.FORMAL_N) + [("报了完成的都录全了放稳窗口", not short, f"缺窗口 {len(short)} 个")]
    if not all(ok for _, ok, _ in items):
        return refuse(items, bad + short)
    rows = [r for g in each(b2_rows) for r in g]
    if any(r["r"] is not None and r["stable"] is None for r in rows):
        return refuse(items + [("报了完成的都能判放稳", False, "")], [])
    rows.sort(key=lambda r: (rd.SOURCES.index(r["source"]), rd.BRANCHES.index(r["branch"]), r["episode"]))
    rep = rr.report(rows)
    files = [t["file"] for t in plan["tasks"]]
    lines = ["# B2：正式批", "", *item_table(items), *rr.lines(rep), "开销：" + cost(files, "b2", sum(g["total"] for g in got))]
    batch.write_new({BASE / "b2/report.json": dump({"passed": True, "commit": plan["commit"], "report_commit": batch.head(), "items": [[a, bool(b), c] for a, b, c in items], **rep, "rows": rows}), BASE / "b2/report.md": "\n".join(lines) + "\n"})
    print("\n".join(lines))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("map")
    for c in ("run", "worker"):
        p = sub.add_parser(c)
        p.add_argument("batch", choices=tuple(rd.APPROVED))
        if c == "worker":
            p.add_argument("i", type=int)
            p.add_argument("n", type=int)
        else:
            p.add_argument("--jobs", type=int, default=8)
        p.add_argument("--jingqi_approved", action="store_true")     # 正式批要 Jingqi 另行批准
    sub.add_parser("verify").add_argument("batch", choices=tuple(rd.APPROVED))
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.cmd == "worker":
        return worker(a.batch, a.i, a.n, a.jingqi_approved)
    ok = mapping() if a.cmd == "map" else run(a.batch, a.jobs, a.jingqi_approved) if a.cmd == "run" else {"b0": verify_b0, "b1": verify_b1, "b2": verify_b2}[a.batch]()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
