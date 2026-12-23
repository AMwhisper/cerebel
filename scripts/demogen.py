"""示教生成 v2 的各阶段（设计见 CLAUDE.md"示教生成 v2"；实现在 cerebel.demogen）。每个阶段的报告写到 runs/demogen/<阶段>/，
已有 report.md 时拒绝覆盖。

    python -u scripts/demogen.py p1     # 独立复算（只读）：β、逐轴回归、生成后的理论预测、ICC、设施增强范围
    python -u scripts/demogen.py p3     # 来源与过渡窗口（只读；目标谓词要用 LIBERO 逐帧设状态）
    python -u scripts/demogen.py p2     # 零偏移闭环重放（P3 的候选来源）：成功率、穿透、抓取稳定性阈值、接触规则自洽
    python -u scripts/demogen.py p25 --group A|B|C|D   # P2.5：零偏移重放的忠实度对照，四组各一个进程（可以并行）
    python -u scripts/demogen.py p25 --report          # 合并四组：B 组与 P2 的重复性核对、忠实度、配对检验、分支
    python -u scripts/demogen.py p26 --group A~F       # P2.6：六组重跑并保存逐步轨迹与隐藏状态（E、F 不加额外保持）
    python -u scripts/demogen.py p26 --h1              # P2.6-H1：版本与模型参数（只读）
    python -u scripts/demogen.py p26 --h2 --part k --nparts n   # P2.6-H2：微扰敏感性（F 组为基准，可以分份并行）
    python -u scripts/demogen.py p26 --report          # P2.6 的报告
    python -u scripts/demogen.py p26b --group EG|FG [--sim nativeccd_off] | --onestep orig|self:<轨迹目录> --part k --nparts n | --report   # P2.6 第二轮
    python -u scripts/demogen.py p26c --seg            # P2.6 最后一轮：截段重放（P2.6-C，起点 t_c − 5 / t_c / t_lift / t_r − 5）
    python -u scripts/demogen.py p26c --warm           # 热启动（qacc_warmstart）的单因素对照（完整快照）
    python -u scripts/demogen.py p26c --group DG       # D+G 全量零偏移重放
    python -u scripts/demogen.py p26c --report         # P2.6 最后一轮的报告（含出口核对）
    python -u scripts/demogen.py p4 --part k --nparts 3   # P4 有限规模试生成（300 次尝试，只作诊断），按指令分 3 份并行
    python -u scripts/demogen.py p4 --report             # P4 的报告 → runs/demogen/p4/，生成数据 → data/cerebel/demogen/pilot_p4.hdf5
    python -u scripts/demogen.py p4b --phase equiv --part k --nparts 3    # P4b 第 3 步：69 条共同示教用带暂停的代码路径重跑（等价性）
    python -u scripts/demogen.py p4b --phase rescue --part k --nparts 3   # P4b 第 4、5 步：44 条增量越界的示教各补救重放一次、完整重筛
    python -u scripts/demogen.py p4b --report                              # P4b 的报告 → runs/demogen/p4b/，恢复的 → pilot_p4b.hdf5
    python -u scripts/demogen.py g1 --step requests                        # G1 步 1：请求表（136 × 40）→ runs/demogen/g1/requests.json
    python -u scripts/demogen.py g1 --step regression --part k --nparts 3  # G1 步 2：用 G1 的代码路径重跑 P4 / P4b 的 113 条并逐个比较
    python -u scripts/demogen.py g1 --step regression_merge                # 合并回归 → regression.json
    python -u scripts/demogen.py g1 --step run --part k --nparts n         # G1 步 3：全量生成（按来源连续分份；已完成的来源跳过）
    python -u scripts/demogen.py g1 --step report                          # G1 步 4：报告 → runs/demogen/g1/，g1_common.hdf5、g1_absolute_only.hdf5
    python -u scripts/demogen.py t --step plan                             # T 正式训练（docs/demogen/t.md）：18 条命令、参照摘要、运行版本 → runs/demogen/t/
    python -u scripts/demogen.py t --step gate --run runs/demogen/g3b/smoke_C4   # 反例测试：gate 必须判不通过
    python -u scripts/demogen.py t --step run                              # 排队、逐轮核对、C4 s0 首轮放行、第一次并发的核对（--retry <组名> 重跑一次）
    python -u scripts/demogen.py t --step accept                           # 逐组验收 → accept.json；--step report → report.md、results.json
    python -u scripts/demogen.py e --step plan                             # E1 的作业清单（docs/demogen/eval.md；只读 accept.json）→ runs/demogen/e1/plan.json
    python -u scripts/demogen.py e --step run --dir <作业目录> --jobs n    # 评估队列（--retry a,b --why、--mark_infra a --why、--only a,b）
    python -u scripts/demogen.py e --step check --dir <作业目录>           # 重核全部已完成作业的产物；--step repair --file queue.jsonl --why：末尾破损的恢复
    python -u scripts/demogen.py e --step plan --outdir runs/demogen/e1_v2 # 新版 E1 清单（按当前提交）；--step analyze --dir <清单目录>：E1 的齐全核对与汇总
    python -u scripts/demogen.py e0 --step manifest|lists|plan|neg|conc|fault|analyze   # E0：用旧模型验证评估管线 → runs/demogen/e0/
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from cerebel.config import ROOT

OUT = ROOT / "runs/demogen"
RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"
DATA_OUT = ROOT / "data/cerebel/demogen"
SHORT = {"put the bowl on the stove": "#1", "put the cream cheese in the bowl": "#7",
         "put the wine bottle on top of the cabinet": "#2"}


def out_dir(stage, force=False):
    d = OUT / stage
    if (d / "report.md").exists() and not force:
        raise SystemExit(f"{d}/report.md 已存在，不覆盖")
    d.mkdir(parents=True, exist_ok=True)
    return d


def write(d, lines, data):
    (d / "report.md").write_text("\n".join(lines) + "\n")
    (d / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float))
    print("\n".join(lines))
    print(f"\n报告：{d}/report.md")


# ======================================================================
# P1：独立复算（只读）
# ======================================================================
def cmd_p1(args):
    import h5py
    from cerebel.config import Config
    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.demogen import stats as S
    from cerebel.demogen.design import R_MAX
    from cerebel.demogen.sources import INSTRUCTIONS, load_sources
    from cerebel.evaluation.follow import cluster_key, load_run

    d = out_dir("p1", args.force)
    sources, instructions, _ = load_sources()
    L, data = ["# 示教生成 v2 · P1 独立复算（只读）\n"], {"beta": {}, "axis": {}, "theory": {}, "icc": {}, "fixture_range": {}}
    L.append("数据：当前划分的训练示教；事件 = 第一次闭合命令；e = 事件那一步 EefTarget 标签的水平位置（基座系）；"
             "x = 被操作物体第 0 帧的水平位置。单位毫米。\n")
    L.append("## 1. 标量 β（按示教自助法 10,000 次，种子 42）\n")
    L.append("| 指令 | n | β | 95% 区间 | 残差标准差 X / Y（毫米） |")
    L.append("|---|---|---|---|---|")
    xe = {}
    for text in INSTRUCTIONS:
        ss = [s for s in sources if s["text"] == text]
        x = 1000 * np.array([s["x0"] for s in ss])
        e = 1000 * np.array([s["e_tc"] for s in ss])
        xe[text] = (x, e)
        b = S.scalar_beta(x, e)
        lo, hi = np.percentile(S.scalar_beta_boot(x, e), [2.5, 97.5])
        r = S.residual_std(x, e, b)
        data["beta"][SHORT[text]] = {"n": len(ss), "beta": b, "ci": [lo, hi], "resid_std_mm": r.tolist()}
        L.append(f"| {SHORT[text]} | {len(ss)} | {b:.3f} | [{lo:.3f}, {hi:.3f}] | {r[0]:.2f} / {r[1]:.2f} |")
    L.append("\n## 2. 逐轴带截距回归 e_j = α_j + β_j·x_j + ε\n")
    L.append("| 指令 | βx | βy | R²x | R²y |")
    L.append("|---|---|---|---|---|")
    regs = {}
    for text in INSTRUCTIONS:
        reg = regs[text] = S.axis_regression(*xe[text])
        data["axis"][SHORT[text]] = {k: v.tolist() for k, v in reg.items()}
        L.append(f"| {SHORT[text]} | {reg['beta'][0]:.3f} | {reg['beta'][1]:.3f} | {reg['r2'][0]:.3f} | {reg['r2'][1]:.3f} |")
    r_mm = 1000 * R_MAX
    D_pure, D_mix = S.disk_var(r_mm), S.disk_var(r_mm, 0.5)
    L.append(f"\n## 3. 理论预测（D：纯生成 {D_pure:.1f} mm²，q_k = 0.5 混合 {D_mix:.1f} mm²；方差按总体）\n")
    L.append("| 指令 | 方向 | R′² 纯生成 | R′² 50% 混合 | ΔMSE 原始 → 混合（mm²） |")
    L.append("|---|---|---|---|---|")
    for text in INSTRUCTIONS:
        reg = regs[text]
        for j, ax in enumerate("XY"):
            p = S.theory(reg["V"][j], reg["C"][j], reg["Ve"][j], D_pure)
            m = S.theory(reg["V"][j], reg["C"][j], reg["Ve"][j], D_mix)
            data["theory"][f"{SHORT[text]} {ax}"] = {"r2_pure": p[0], "r2_mix": m[0], "dmse": m[1], "dmse_mix": m[2]}
            L.append(f"| {SHORT[text]} | {ax} | {p[0]:.3f} | {m[0]:.3f} | {m[1]:.1f} → {m[2]:.1f} |")
    L.append("\n## 4. ICC（3c 基线，按初始状态分簇，每簇 2 回合，方差分析形式；种子 0 / 种子 1）\n")
    L.append("| 模型 | #1 | #7 | #2 |")
    L.append("|---|---|---|---|")
    root = ROOT / "runs/libero"
    for m in ("names", "names_aug", "names_objaug", "names_aug_objaug", "names_aug_objaug_eeft"):
        cells = []
        for k in (1, 7, 2):
            vals = []
            for suf in ("", "_s1"):
                _, base = load_run(root / f"{m}{suf}/exp3c_i{k}_base/results.json")
                g = {}
                for e in base.values():
                    g.setdefault(cluster_key(e), []).append(float(e["success"]))
                vals.append(S.icc_anova([g[c] for c in sorted(g)]))
            data["icc"][f"{m} #{k}"] = vals
            cells.append(" / ".join("不可定义" if np.isnan(v) else f"{v:.3f}" for v in vals))
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L.append("\n不可定义：该组基线 100/100 成功，组内与组间方差都是 0。")
    cfg = Config()
    segs, _, _ = load_segments(cfg)
    train, _ = split_by_demo(segs)
    tr = {(s["task"], s["demo"]) for s in train}
    with h5py.File(cfg.states_path, "r") as f:
        allq = np.concatenate([f[t][dm]["fixture_qpos"][()] for t in f for dm in f[t]])
        trq = np.concatenate([f[t][dm]["fixture_qpos"][()] for t in f for dm in f[t] if (t, dm) in tr])
        n_all = sum(len(f[t]) for t in f)
    with h5py.File(ROOT / "data/cerebel/libero_goal_states_aug.hdf5", "r") as g:
        lo, hi = g.attrs["value_lo"], g.attrs["value_hi"]
    same = {"train_vs_all": bool(np.array_equal(trq.min(0), allq.min(0)) and np.array_equal(trq.max(0), allq.max(0))),
            "train_vs_file": bool(np.array_equal(trq.min(0), lo) and np.array_equal(trq.max(0), hi))}
    data["fixture_range"] = {"n_train_demos": len(tr), "n_all_demos": n_all, "lo": trq.min(0).tolist(),
                             "hi": trq.max(0).tolist(), **same}
    L.append("\n## 5. 设施增强范围（4 个关节的最小值、最大值）\n")
    L.append(f"- 只用 {len(tr)} 条训练示教 与 全部 {n_all} 条：8 个边界{'逐位相同' if same['train_vs_all'] else '不同'}；"
             f"与 libero_goal_states_aug.hdf5 的 value_lo / value_hi：{'逐位相同' if same['train_vs_file'] else '不同'}。")
    write(d, L, data)


# ======================================================================
# P3：来源与过渡窗口（只读）
# ======================================================================
def cmd_p3(args):
    from cerebel.demogen.design import M, window1_fits, window2_fits, window_len
    from cerebel.demogen.sources import INSTRUCTIONS, goal_holds, lift_ok, load_sources, one_grasp, window_counts

    d = out_dir("p3", args.force)
    sources, instructions, train = load_sources()
    goal = goal_holds(sources, RAW_DIR)
    L = ["# 示教生成 v2 · P3 来源与过渡窗口（只读）\n"]
    L.append("## 1. 恰好一次闭合、一次张开\n")
    L.append("| 指令 | 合格 / 全部 | 异常（闭合次数, 张开次数） |")
    L.append("|---|---|---|")
    for text in INSTRUCTIONS:
        ss = [s for s in sources if s["text"] == text]
        bad = [s for s in ss if not one_grasp(s)]
        L.append(f"| {SHORT[text]} | {len(ss) - len(bad)}/{len(ss)} | "
                 + "，".join(f"{s['demo']}（{s['n_close']}, {s['n_open']}）" for s in bad) + " |")
    for s in sources:
        s["goal_ok"] = goal[(s["task"], s["demo"])]
        s["candidate"] = one_grasp(s) and lift_ok(s) and s["goal_ok"]
    L.append("\n## 2. 候选来源（恰好一次闭合 / 张开、t_c < t_lift < t_r、源片段目标谓词成立）\n")
    L.append("| 指令 | 候选 | 一次抓取但不合格的（原因） |")
    L.append("|---|---|---|")
    for text in INSTRUCTIONS:
        ss = [s for s in sources if s["text"] == text]
        why = [f"{s['demo']}（{'目标谓词' if not s['goal_ok'] else 't_lift'}）" for s in ss if one_grasp(s) and not s["candidate"]]
        L.append(f"| {SHORT[text]} | {sum(s['candidate'] for s in ss)} | {'，'.join(why) or '—'} |")
    cand = [s for s in sources if s["candidate"]]
    L.append(f"\n共 {len(cand)} 条。")
    L.append("\n## 3. 过渡窗口可容纳（窗口长度 L = ⌈1.5|d| / v⌉；只数候选来源）\n")
    L.append("| 条件 | " + " | ".join(f"{r} 厘米（L = {window_len(r / 100)}）" for r in (2, 5, 7)) + " |")
    L.append("|---|---|---|---|")
    table = {}
    for name, fn in (("v2 条件（窗口 1 + 窗口 2）", lambda s, n: window1_fits(s, n) and window2_fits(s, s["t_lift"], s["t_r"], n)),
                     ("参照：只用'释放前 5 步'", lambda s, n: s["t_lift"] + n <= s["t_r"] - M)):
        cells = []
        for r in (2, 5, 7):
            n = window_len(r / 100)
            c = [sum(fn(s, n) for s in cand if s["text"] == t) for t in INSTRUCTIONS]
            table[f"{name} {r}"] = c
            cells.append(" / ".join(map(str, c)) + f" = {sum(c)}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    n7 = window_len(0.07)
    fail = [f"{SHORT[s['text']]} {s['demo']}（{'窗口 1' if not window1_fits(s, n7) else ''}"
            f"{'窗口 2' if not window2_fits(s, s['t_lift'], s['t_r'], n7) else ''}）"
            for s in cand if not (window1_fits(s, n7) and window2_fits(s, s["t_lift"], s["t_r"], n7))]
    L.append(f"\n7 厘米放不下的来源：{'，'.join(fail)}")
    wc = window_counts(train)
    k7 = instructions.index("put the cream cheese in the bowl")
    w7 = {(s["task"], s["demo"]): wc[(s["task"], s["demo"], 0)] for s in sources if s["instr"] == k7}
    multi = sum(n for (t, dm), n in w7.items() if not one_grasp(next(s for s in sources if (s["task"], s["demo"]) == (t, dm))))
    tot = sum(w7.values())
    L.append("\n## 4. #7 的多次抓取示教\n")
    L.append(f"- #7 训练窗口 {tot} 个，其中来自多次抓取示教 {multi} 个（{100 * multi / tot:.2f}%）；"
             f"q_7 = 0.5 时期望降到 {50 * multi / tot:.2f}%（生成池只用合格来源）。")
    keep = ("task", "demo", "instr", "text", "obj", "T", "n_close", "n_open", "t_c", "t_r", "t_lift", "t_near", "t_peak",
            "t_far", "peak_ok", "goal_ok", "candidate")
    rows = [{k: s[k] for k in keep} | {"x0": s["x0"].tolist(), "e_tc": s["e_tc"].tolist()} for s in sources]
    write(d, L, {"sources": rows, "window_table": table, "n7_windows": tot, "n7_multi": multi})


# ======================================================================
# 重放的公共部分（P2、P4）
# ======================================================================
L_MAX = 25                                                          # 抓取稳定性阈值校准到的最长窗口


def load_candidates():
    """P3 的候选来源（runs/demogen/p3/results.json 里 candidate 为真的）→ (来源列表, 指令表)。"""
    from cerebel.demogen.sources import load_sources
    rows = json.load(open(OUT / "p3/results.json"))["sources"]
    cand = {(r["task"], r["demo"]) for r in rows if r["candidate"]}
    srcs, instructions, _ = load_sources()
    out = [s for s in srcs if (s["task"], s["demo"]) in cand]
    assert len(out) == len(cand), (len(out), len(cand))
    return out, instructions


def source_raw(task, demo):
    """原始示教的扁平状态与 model_file。"""
    import h5py
    with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as f:
        d = f["data"][demo]
        return d["states"][()], d.attrs["model_file"]


def source_actions(task, demo):
    """原始示教的 7 维增量动作。"""
    import h5py
    with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as f:
        return f["data"][demo]["actions"][()].astype(np.float64)


def source_extracted(task, demo):
    """提取文件里的原始量（逐帧设状态读出，与训练数据同一套读法）。"""
    import h5py
    from cerebel.config import Config
    with h5py.File(Config().states_path, "r") as f:
        d = f[task][demo]
        return {k: d[k][()].astype(np.float64) for k in ("eef_pos", "eef_quat", "obj_pos", "obj_quat")}


def setup_source(rp, s, goal, offset_xy, seed=0, sync=False, settle=10, flat0=None, gripper_open=False):
    """一个来源、一个请求的偏移：设第 0 帧 + 示教的设施摆放 → 平移被操作物体 →（完全同步）→ 保持 settle 步 → 有效性（Replayer.setup）。
    flat0：代替源示教第 0 帧的扁平状态（H2 的微扰）。"""
    states, mf = source_raw(s["task"], s["demo"])
    return rp.setup(states[0] if flat0 is None else flat0, rp.scene.demo_fixture_placement(mf), s["obj"], offset_xy, goal,
                    seed=seed, sync=sync, settle=settle, gripper_open=gripper_open)


def run_source(rp, s, goal, d_A):
    """setup_source 之后：按过渡窗口生成命令（窗口长度按实测偏移 d_A）并重放，整理记录。d_A = 0：o ≡ 0。"""
    from cerebel.demogen.design import offset_traj, window_len
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.replay import (contact_violations, finger_penetration, grasp_frames, step_rows,
                                        support_classes)
    L = window_len(d_A)
    o, _, _ = offset_traj(s["T"], d_A, s["t_lift"], L, L)
    cmds, lab = commands_from_labels(s["labels"], o)
    run = rp.run(cmds)
    rec, T = run["rec"], s["T"]
    rows, step = step_rows(rec, run["step0"], T)
    tw = np.array([rp.scene.target_to_world(c)[0] for c in cmds])
    out = dict(run=run, L=L, d_A=np.asarray(d_A, dtype=np.float64), o=o, cmds=cmds, labels=lab, rows=rows, step=step,
               success=rp.check(goal), support=support_classes(rec, rows[0], s["obj"]),
               pen=finger_penetration(rec), readback=float(np.abs(tw - run["goal_pos"]).max()),
               tcp=rec["tcp_pos"][rows], tcp_mat=rec["tcp_mat"][rows], obj_p=rec["obj_pos"][rows])
    out["p_eo"], out["R_eo"] = grasp_frames(rec, rows, s["obj"])
    out["violations"] = lambda windows: contact_violations(rec, step, windows, s["obj"], out["support"])
    return out


def replay_once(rp, s, goal, offset_xy, seed=0):
    """setup_source + run_source（零偏移时不平移，o ≡ 0）。无效时只有 {"setup": ...}。"""
    st = setup_source(rp, s, goal, offset_xy, seed)
    if not st["valid"]:
        return {"setup": st}
    out = run_source(rp, s, goal, st["d_A"] if np.any(offset_xy) else np.zeros(2))
    out["setup"] = st
    return out


# ======================================================================
# P2：零偏移闭环重放
# ======================================================================
def cmd_p2(args):
    from cerebel.demogen.design import window2_fits, window2_max_len
    from cerebel.demogen.replay import Replayer, source_finger_penetration, stability_curve
    from cerebel.demogen.sources import INSTRUCTIONS
    from cerebel.envs.libero import instruction_specs, task_id_by_name

    d = out_dir("p2", args.force)
    srcs, instructions = load_candidates()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    per, rp, cur = [], None, None
    for n, s in enumerate(srcs):
        if s["task"] != cur:
            if rp:
                rp.close()
            rp, cur = Replayer(task_id_by_name(s["task"])), s["task"]
        r = replay_once(rp, s, goal_of[s["text"]], (0.0, 0.0))
        assert r["setup"]["valid"], (s["demo"], r["setup"]["why"])
        L1 = min(21, s["t_near"] - 1)
        L2 = min(21, window2_max_len(s, s["t_lift"], s["t_r"]))
        viol = r["violations"]([(1, 0, L1), (2, s["t_lift"], L2)])
        dp, dr = stability_curve(r["p_eo"], r["R_eo"], s["t_lift"], L_MAX)
        eef_err = np.linalg.norm(r["tcp"] - s["eef"], axis=1)
        states, _ = source_raw(s["task"], s["demo"])                  # 对照：源示教本身（逐帧设状态，设施已是示教的摆放）
        src_pen = source_finger_penetration(rp.scene, states[:s["T"]])
        per.append({"task": s["task"], "demo": s["demo"], "text": s["text"], "T": s["T"], "success": bool(r["success"]),
                    "pen": r["pen"][0], "pen_step": int(r["step"][r["pen"][1]]) if r["pen"][1] is not None else None,
                    "src_pen": src_pen[0], "src_pen_frame": src_pen[1],
                    "eef_err": eef_err, "readback": r["readback"], "dp": dp, "dr": dr, "L1": L1, "L2": L2,
                    "fits": [bool(window2_fits(s, s["t_lift"], s["t_r"], L)) for L in range(1, L_MAX + 1)],
                    "violations": viol[:5], "n_violations": len(viol), "support": sorted(r["support"]),
                    "contacts0": r["setup"]["contacts0"], "settle_drift": float(np.linalg.norm(r["setup"]["d_A"])),
                    "t_lift": s["t_lift"], "t_r": s["t_r"]})
        print(f"[{n + 1}/{len(srcs)}] {SHORT[s['text']]} {s['demo']}：成功 {r['success']}，手指最大穿透 {1000 * r['pen'][0]:.2f} 毫米，"
              f"违规 {len(viol)}，末端差中位 {1000 * np.median(eef_err):.2f} 毫米", flush=True)
    rp.close()

    L = ["# 示教生成 v2 · P2 零偏移闭环重放（P3 的 136 条候选来源）\n",
         "流程：源示教第 0 帧 + 示教的设施摆放 → 不平移 → 保持 10 步落稳 → 绝对模式执行 EefTarget 标签（o ≡ 0）；子步记录器全程开着。\n"]
    stop = []
    L.append("## 1. 谓词成功率（终态 s_T）与逐步末端位置差（实际 TCP − 源示教的末端，毫米）\n")
    L.append("| 指令 | 成功 | 末端差 中位 / 95 分位 / 最大 | 读回 goal_pos 与下发目标的最大差 |")
    L.append("|---|---|---|---|")
    passed = {t: [x for x in per if x["text"] == t and x["success"]] for t in INSTRUCTIONS}
    for t in INSTRUCTIONS:
        xs = [x for x in per if x["text"] == t]
        e = 1000 * np.concatenate([x["eef_err"] for x in xs])
        rate = len(passed[t]) / len(xs)
        if rate < 0.8:
            stop.append(f"{SHORT[t]} 成功率 {rate:.0%} < 80%")
        L.append(f"| {SHORT[t]} | {len(passed[t])}/{len(xs)} | {np.median(e):.2f} / {np.percentile(e, 95):.2f} / {e.max():.2f} | "
                 f"{max(x['readback'] for x in xs):.1e} 米 |")
    fails = [f"{SHORT[x['text']]} {x['demo']}" for x in per if not x["success"]]
    L.append(f"\n失败的来源：{'，'.join(fails) or '无'}")
    L.append("\n## 2. 手指穿透（每个来源全部子步的最大值；手指对物体、设施、桌面）\n")
    L.append("| 指令 | 中位 | 95 分位 | 最大（来源，重放步） | τ_pen（通过的来源里的最大值） |")
    L.append("|---|---|---|---|---|")
    th = {"tau_pen": {}, "tau_p": {}, "tau_R": {}, "L_max": L_MAX, "units": "米 / 弧度"}
    for t in INSTRUCTIONS:
        xs = [x for x in per if x["text"] == t]
        pen = np.array([x["pen"] for x in xs]) * 1000
        j = int(np.argmax(pen))
        tau = max(x["pen"] for x in passed[t])
        th["tau_pen"][SHORT[t]] = tau
        if pen.max() > 5:
            stop.append(f"{SHORT[t]} 手指穿透最大 {pen.max():.2f} 毫米 > 5 毫米")
        L.append(f"| {SHORT[t]} | {np.median(pen):.2f} | {np.percentile(pen, 95):.2f} | {pen[j]:.2f}（{xs[j]['demo']}，第 {xs[j]['pen_step']} 步） | "
                 f"{1000 * tau:.2f} 毫米 |")
    L.append("\n对照：源示教本身（逐帧设状态，不推进物理）的手指最大穿透（毫米）：")
    for t in INSTRUCTIONS:
        xs = [x for x in per if x["text"] == t]
        sp = np.array([x["src_pen"] for x in xs]) * 1000
        j = int(np.argmax(sp))
        over = [f"{x['demo']}（重放 {1000 * x['pen']:.2f}，源 {1000 * x['src_pen']:.2f}）" for x in xs if x["pen"] > 0.005]
        L.append(f"- {SHORT[t]}：中位 {np.median(sp):.2f}、95 分位 {np.percentile(sp, 95):.2f}、最大 {sp[j]:.2f}（{xs[j]['demo']}，第 {xs[j]['src_pen_frame']} 帧）；"
                 f"重放 > 5 毫米的来源：{'，'.join(over) or '无'}")
    L.append("\n## 3. 抓取稳定性阈值（虚拟窗口 [t_lift, t_lift + L)；只用通过、且 t_lift + L ≤ min(t_far, t_r − M) 的来源）\n")
    L.append("每格：有效来源数，τ_p（毫米）/ τ_R（度）。中位、95 分位、产生最大值的来源见 thresholds.json。\n")
    L.append("| L | " + " | ".join(SHORT[t] for t in INSTRUCTIONS) + " |")
    L.append("|---|---|---|---|")
    for Lw in range(1, L_MAX + 1):
        cells = []
        for t in INSTRUCTIONS:
            v = [x for x in passed[t] if x["fits"][Lw - 1]]
            key = f"{SHORT[t]}"
            if not v:
                th["tau_p"].setdefault(key, {})[Lw] = None
                th["tau_R"].setdefault(key, {})[Lw] = None
                cells.append("0")
                continue
            dp = np.array([x["dp"][Lw - 1] for x in v])
            dr = np.array([x["dr"][Lw - 1] for x in v])
            jp, jr = int(np.argmax(dp)), int(np.argmax(dr))
            th["tau_p"].setdefault(key, {})[Lw] = {"tau": float(dp.max()), "n": len(v), "median": float(np.median(dp)),
                                                   "p95": float(np.percentile(dp, 95)), "argmax": v[jp]["demo"]}
            th["tau_R"].setdefault(key, {})[Lw] = {"tau": float(dr.max()), "n": len(v), "median": float(np.median(dr)),
                                                   "p95": float(np.percentile(dr, 95)), "argmax": v[jr]["demo"]}
            cells.append(f"{len(v)}，{1000 * dp.max():.2f} / {np.degrees(dr.max()):.2f}")
        L.append(f"| {Lw} | " + " | ".join(cells) + " |")
    L.append("\n## 4. 自洽检查：零偏移重放在各自的虚拟窗口里违反接触规则的来源数\n")
    L.append("窗口 1 = [0, L)，窗口 2 = [t_lift, t_lift + L)；L 取 21，放不下时取能放下的最大值（窗口 2 不满足 z_e(t_peak) ≥ z_e(t_r) + h_2 时不检查）。\n")
    L.append("| 指令 | 违规来源 / 全部 | 比例 | 违规（第一条） |")
    L.append("|---|---|---|---|")
    for t in INSTRUCTIONS:
        xs = [x for x in per if x["text"] == t]
        bad = [x for x in xs if x["n_violations"]]
        frac = len(bad) / len(xs)
        if frac > 0.05:
            stop.append(f"{SHORT[t]} 自洽检查违规 {frac:.1%} > 5%")
        L.append(f"| {SHORT[t]} | {len(bad)}/{len(xs)} | {frac:.1%} | "
                 + "；".join(f"{x['demo']} 第 {x['violations'][0][1]} 步 {x['violations'][0][3]}" for x in bad[:6]) + " |")
    L.append("\n窗口长度（每个来源实际用的）：" + "；".join(
        f"{SHORT[t]} 窗口 1 {min(x['L1'] for x in per if x['text'] == t)}~{max(x['L1'] for x in per if x['text'] == t)}、"
        f"窗口 2 {min(x['L2'] for x in per if x['text'] == t)}~{max(x['L2'] for x in per if x['text'] == t)}" for t in INSTRUCTIONS))
    L.append("\n## 判定\n")
    L.append("- " + ("；".join(stop) + " → 停下" if stop else "全部判据通过：成功率都 ≥ 80%，手指穿透都 ≤ 5 毫米，自洽检查违规都 ≤ 5%。"))
    (d / "thresholds.json").write_text(json.dumps(th, ensure_ascii=False, indent=1))
    rows = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in x.items() if k != "eef_err"}
            | {"eef_err_median": float(np.median(x["eef_err"])), "eef_err_max": float(x["eef_err"].max())} for x in per]
    write(d, L, {"sources": rows, "stop": stop})


# ======================================================================
# P2.5：零偏移重放的忠实度对照（四组：增量 / 绝对 × 是否完全同步）
# ======================================================================
GROUPS = {"A": ("delta", False, 10), "B": ("absolute", False, 10), "C": ("delta", True, 10), "D": ("absolute", True, 10),
          "E": ("delta", True, 0), "F": ("absolute", True, 0),        # (控制方式, 完全同步, 额外保持的步数[, 夹爪累积量设成张开饱和值])
          "EG": ("delta", True, 0, True), "FG": ("absolute", True, 0, True),
          "DG": ("absolute", True, 10, True)}                     # P2.6 最后一轮：D + G（G 在同步之后、保持之前）


def p25_group(args):
    return run_group(args.group, OUT / "p25", args.force)


def run_group(g, d, force=False, trace=False, sim_opts=None):
    from cerebel.actions import quat_to_mat
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.design import window2_max_len
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.replay import (Replayer, finger_penetration, grasp_frames, stability_curve, step_rows,
                                        support_classes)
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS, TCP_OFFSET_QUAT

    control, sync, hold, *more = GROUPS[g]
    gopen = bool(more and more[0])
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"group_{g}.json"
    if path.exists() and not force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    tdir = d / "traces" / g
    if trace:
        tdir.mkdir(parents=True, exist_ok=True)
    srcs, _ = load_candidates()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    C = quat_to_mat(TCP_OFFSET_QUAT)
    per, rp, cur = [], None, None
    for n, s in enumerate(srcs):
        if s["task"] != cur:
            if rp:
                rp.close()
            rp, cur = Replayer(task_id_by_name(s["task"]), control=control, sim_opts=sim_opts), s["task"]
            rp.scene.substeps.forces = True
        goal = goal_of[s["text"]]
        if trace:
            rp.watch(s["obj"])
        st = setup_source(rp, s, goal, (0.0, 0.0), seed=0, sync=sync, settle=hold, gripper_open=gopen)
        T = s["T"]
        cmds = source_actions(s["task"], s["demo"])[:T] if control == "delta" else commands_from_labels(s["labels"], np.zeros((T, 2)))[0]
        run = rp.run(cmds, t_close=s["t_c"])
        success = bool(rp.check(goal))
        rec = run["rec"]
        rows, step = step_rows(rec, run["step0"], T)
        tcp0 = rec["tcp_pos"][rows]
        ext = source_extracted(s["task"], s["demo"])
        i_obj = OBJECTS.index(s["obj"])
        err = np.linalg.norm(tcp0 - s["eef"], axis=1)
        p_eo, R_eo = grasp_frames(rec, rows, s["obj"])
        po, Ro = Fd.orig_grasp_frames(ext["eef_pos"][:T], ext["eef_quat"][:T], ext["obj_pos"][:T, i_obj], ext["obj_quat"][:T, i_obj], C)
        D = {L: Fd.drift(p_eo, R_eo, s["t_lift"], L) for L in (15, 21)}
        Do = {L: Fd.drift(po, Ro, s["t_lift"], L) for L in (15, 21)}
        support = support_classes(rec, rows[0], s["obj"])
        targets = Fd.target_classes(goal, s["obj"], rec["classes"])
        cmap = Fd.category_map(rec["classes"], s["obj"], OBJECTS, [c for c in rec["classes"] if c in ("wooden_cabinet_1", "flat_stove_1", "wine_rack_1")], targets)
        w2max = window2_max_len(s, s["t_lift"], s["t_r"])
        win = {}
        for L in (15, 21):
            win[f"W1_{L}"] = (0, min(L, s["t_near"] - 1))
            win[f"W2_{L}"] = (s["t_lift"], min(L, w2max))
        masks = Fd.phase_masks(rec, step, s["t_lift"], win)
        pen = Fd.penetration_table(rec, cmap, masks)
        viol = {L: Fd.violations_detail(rec, step, [(1, *win[f"W1_{L}"]), (2, *win[f"W2_{L}"])], s["obj"], support, s["t_lift"])
                for L in (15, 21)}
        E2, Einf = Fd.target_error(run["goal_pos"], tcp0)
        p2pen = finger_penetration(rec)
        L1p2, L2p2 = min(21, s["t_near"] - 1), min(21, w2max)
        dp_c, dr_c = stability_curve(p_eo, R_eo, s["t_lift"], L_MAX)
        row = {"task": s["task"], "demo": s["demo"], "text": s["text"], "T": T, "t_c": s["t_c"], "t_lift": s["t_lift"],
               "t_r": s["t_r"], "success": success, "dev0": float(err[0]), "dev_tc": float(err[s["t_c"]]),
               "dev_median": float(np.median(err)), "dev_max": float(err.max()),
               "D": {L: list(v) for L, v in D.items()}, "D_orig": {L: list(v) for L, v in Do.items()},
               "pen": pen, "pen_detail": Fd.max_penetration_detail(rec, step, run["goal_pos"], cmap),
               "violations": {L: v for L, v in viol.items()}, "windows": {k: list(v) for k, v in win.items()},
               "targets": sorted(targets), "support": sorted(support),
               "E2_median": float(np.median(E2)), "Einf_max": float(Einf.max()), "n_Einf_gt_50mm": int((Einf > 0.05).sum()),
               "poses": st["poses"], "contacts0": st["contacts0"],
               # 与 P2 对照（B 组的重复性核对）：同样的量、同样的算法
               "p2": {"pen": p2pen[0], "pen_step": int(step[p2pen[1]]) if p2pen[1] is not None else None,
                      "n_violations": len(rp_violations(rec, step, s, support, L1p2, L2p2)),
                      "eef_err_median": float(np.median(err)), "eef_err_max": float(err.max()),
                      "dp": dp_c.tolist(), "dr": dr_c.tolist()}}
        if control == "delta":
            contact = Fd.robot_contact_steps(rec, step, T)
            ts, an, ap = Fd.free_space_steps(tcp0, cmds, s["t_c"], contact)
            row["alpha"] = {"t": ts, "norm": an.tolist(), "par": ap.tolist()}
        if g == "A":                                                # 原始示教的 α（逐帧设状态读接触）
            states, _ = source_raw(s["task"], s["demo"])
            cont = np.zeros(T, bool)
            rob = [rp.scene.substeps.classes.index(c) for c in ("arm", "palm", "finger_l", "finger_r")]
            snap = []
            for t in range(T):
                rp.scene.set_state(states[t])
                cc, _ = rp.scene.substeps.snapshot()
                r = np.isin(cc, rob)
                snap.append(bool((r[:, 0] ^ r[:, 1]).any()))
            for t in range(T - 1):
                cont[t] = snap[t] or snap[t + 1]
            ts, an, ap = Fd.free_space_steps(ext["eef_pos"][:T], source_actions(s["task"], s["demo"])[:T], s["t_c"], cont)
            row["alpha_orig"] = {"t": ts, "norm": an.tolist(), "par": ap.tolist()}
        if trace:
            row["snapshots"] = rec_snapshots(rp)
            save_trace(tdir / f"{s['task']}__{s['demo']}.npz", run, rec, rows, step, cmds, i_obj)
        per.append(row)
        print(f"[{g} {n + 1}/{len(srcs)}] {SHORT[s['text']]} {s['demo']}：成功 {success}，第 0 步偏差 {1000 * err[0]:.2f} 毫米，"
              f"D_p(15) {1000 * D[15][0]:.2f}（原始 {1000 * Do[15][0]:.2f}）毫米，D_R(15) {np.degrees(D[15][1]):.2f}（{np.degrees(Do[15][1]):.2f}）度",
              flush=True)
    rp.close()
    path.write_text(json.dumps({"group": g, "control": control, "sync": sync, "hold": hold, "gripper_open": gopen,
                                "sim_opts": sim_opts or {}, "sources": per}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


def rec_snapshots(rp):
    return list(rp.scene.substeps.snapshots)


def save_trace(path, run, rec, rows, step, cmds, i_obj):
    """逐步（第 0 个子步，20 Hz）与逐子步（500 Hz，只限重放）的轨迹，给 P2.6-B 的分叉定位与 #7 的失败分类用。"""
    cls = rec["classes"]
    obj_c = cls.index(["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"][i_obj])
    fl, fr = cls.index("finger_l"), cls.index("finger_r")
    m = step >= 0
    idx = np.where(m)[0]
    n = len(rec["meta"])
    left, right = np.zeros(n, bool), np.zeros(n, bool)
    depth, force, slip = np.zeros(n), np.zeros(n), np.zeros(n)
    cc, sub = rec["contact_class"], rec["contact_sub"]
    for f, arr in ((fl, left), (fr, right)):
        sel = ((cc[:, 0] == f) & (cc[:, 1] == obj_c)) | ((cc[:, 1] == f) & (cc[:, 0] == obj_c))
        arr[sub[sel]] = True
        np.maximum.at(depth, sub[sel], rec["contact_depth"][sel])
        np.add.at(force, sub[sel], np.nan_to_num(rec["contact_force"][sel]))
        np.maximum.at(slip, sub[sel], np.nan_to_num(rec["contact_slip"][sel]))
    np.savez_compressed(path, tcp_pos=rec["tcp_pos"][rows], tcp_mat=rec["tcp_mat"][rows], obj_pos=rec["obj_pos"][rows],
                        obj_quat=rec["obj_quat"][rows], obj_qvel=rec["obj_qvel"][rows], finger_qpos=rec["finger_qpos"][rows],
                        finger_qvel=rec["finger_qvel"][rows], ctrl=rec["ctrl"][rows], goal_pos=run["goal_pos"], goal_ori=run["goal_ori"],
                        cmds=np.asarray(cmds), flats=run["flats"], sub_step=step[idx], sub_index=rec["meta"][idx, 1],
                        sub_left=left[idx], sub_right=right[idx], sub_depth=depth[idx], sub_force=force[idx], sub_slip=slip[idx],
                        sub_obj_pos=rec["obj_pos"][idx, i_obj], sub_tcp_pos=rec["tcp_pos"][idx], sub_niter=rec["solver_niter"][idx],
                        ctrl_step0=rec["ctrl"][idx[:25]])


def rp_violations(rec, step, s, support, L1, L2):
    """与 P2 相同的接触规则自洽检查（窗口 1 = [0, L1)，窗口 2 = [t_lift, t_lift + L2)）。"""
    from cerebel.demogen.replay import contact_violations
    return contact_violations(rec, step, [(1, 0, L1), (2, s["t_lift"], L2)], s["obj"], support)


def p25_report(args):
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.sources import INSTRUCTIONS
    from cerebel.evaluation.follow import mcnemar_exact

    d = out_dir("p25", args.force)
    G = {g: json.load(open(d / f"group_{g}.json"))["sources"] for g in "ABCD"}
    keys = [(x["task"], x["demo"]) for x in G["B"]]
    assert all([(x["task"], x["demo"]) for x in G[g]] == keys for g in "ACD"), "四组的来源顺序不同"
    K = {g: {(x["task"], x["demo"]): x for x in G[g]} for g in "ABCD"}
    TH = {"put the bowl on the stove": 39, "put the cream cheese in the bowl": 35, "put the wine bottle on top of the cabinet": 36}
    stop, L = [], ["# 示教生成 v2 · P2.5 零偏移重放的忠实度对照\n"]
    L.append("四组（136 条候选来源，全部零偏移，都开子步记录器）：A 原始增量动作、不同步；B EefTarget 绝对目标、不同步（= P2）；"
             "C 原始增量动作、完全同步；D EefTarget 绝对目标、完全同步。保持落稳都是 10 步。\n")

    # ---------------- B 组的重复性核对 ----------------
    p2 = {(x["task"], x["demo"]): x for x in json.load(open(OUT / "p2/results.json"))["sources"]}
    mis = []
    for k in keys:
        x, y = K["B"][k]["p2"], p2[k]
        diff = [f for f, a, b in (("success", K["B"][k]["success"], y["success"]), ("T", K["B"][k]["T"], y["T"]),
                                  ("pen", x["pen"], y["pen"]), ("pen_step", x["pen_step"], y["pen_step"]),
                                  ("n_violations", x["n_violations"], y["n_violations"]),
                                  ("eef_err_median", x["eef_err_median"], y["eef_err_median"]),
                                  ("eef_err_max", x["eef_err_max"], y["eef_err_max"]), ("dp", x["dp"], y["dp"]), ("dr", x["dr"], y["dr"]))
                if a != b]
        if diff:
            mis.append(f"{k[1]}（{','.join(diff)}）")
    L.append("## 0. B 组与 P2 的重复性核对\n")
    L.append("- 逐来源比较终态谓词、步数、手指最大穿透与所在步、P2 窗口的违规数、末端差的中位与最大、L = 1~25 的 D_p、D_R：" +
             ("136/136 逐位相同。" if not mis else f"**不同 {len(mis)} 个：{'，'.join(mis[:10])}**"))
    if mis:
        stop.append("B 组与 P2 不同")

    # ---------------- 忠实度 ----------------
    def F(x, dp=Fd.DELTA_P):
        return Fd.faithful(x["success"], x["D"]["15"][0], x["D"]["15"][1], x["D_orig"]["15"][0], x["D_orig"]["15"][1], dp)

    by = lambda g, t: [x for x in G[g] if x["text"] == t]
    L.append("\n## 1. 终态谓词与忠实度 F（D 在 [t_lift, t_lift + 15) 上，δ_R = 5°；括号里是 δ_p = 2 / 10 毫米）\n")
    L.append("| 组 | " + " | ".join(f"{SHORT[t]} 成功" for t in INSTRUCTIONS) + " | " + " | ".join(f"{SHORT[t]} F" for t in INSTRUCTIONS)
             + " | 合计 F（δ_p = 2 / 10） |")
    L.append("|---|" + "---|" * 7)
    summ = {}
    for g in "ABCD":
        cnt = {t: int(sum(F(x) for x in by(g, t))) for t in INSTRUCTIONS}
        tot = {dp: int(sum(F(x, dp) for x in G[g])) for dp in (0.002, 0.005, 0.010)}
        summ[g] = {"success": {SHORT[t]: sum(x["success"] for x in by(g, t)) for t in INSTRUCTIONS},
                   "F": {SHORT[t]: cnt[t] for t in INSTRUCTIONS}, "F_total": tot[0.005], "F_total_dp2": tot[0.002],
                   "F_total_dp10": tot[0.010], "pass": all(cnt[t] >= TH[t] for t in INSTRUCTIONS)}
        L.append(f"| {g} | " + " | ".join(f"{summ[g]['success'][SHORT[t]]}/{len(by(g, t))}" for t in INSTRUCTIONS) + " | "
                 + " | ".join(f"{cnt[t]}/{len(by(g, t))}{' ✓' if cnt[t] >= TH[t] else ''}" for t in INSTRUCTIONS)
                 + f" | {tot[0.005]}/136（{tot[0.002]} / {tot[0.010]}） |")
    L.append("\n合格线（F ≥ 80%）：#1 ≥ 39/48、#7 ≥ 35/43、#2 ≥ 36/45（✓ = 达到）。")
    exp_b = ([36, 36, 36], 108, 104, 112)
    got_b = ([summ["B"]["F"][SHORT[t]] for t in INSTRUCTIONS], summ["B"]["F_total"], summ["B"]["F_total_dp2"], summ["B"]["F_total_dp10"])
    L.append(f"- B 组对照预期（Astra 已复算）：预期 {exp_b[0]} = {exp_b[1]}，δ_p 2 / 10 毫米 {exp_b[2]} / {exp_b[3]}；"
             f"实际 {got_b[0]} = {got_b[1]}，{got_b[2]} / {got_b[3]}：{'相同' if got_b == exp_b else '**不同**'}。")
    if got_b != exp_b:
        stop.append("B 组的忠实度与预期不同")

    # ---------------- 配对检验 ----------------
    def pair(a, b, xs=None):
        ks = xs or keys
        fa = [F(K[a][k]) for k in ks]
        fb = [F(K[b][k]) for k in ks]
        n10 = int(sum(x and not y for x, y in zip(fa, fb)))
        n01 = int(sum(y and not x for x, y in zip(fa, fb)))
        n11 = int(sum(x and y for x, y in zip(fa, fb)))
        return {"both": n11, "only_" + a: n10, "only_" + b: n01, "neither": len(ks) - n11 - n10 - n01, "p": mcnemar_exact(n10, n01)}
    L.append("\n## 2. 配对检验（F，按来源配对，McNemar 精确检验，双侧）\n")
    L.append("| 比较 | 范围 | 两边都忠实 | 只有前者 | 只有后者 | 都不忠实 | p |")
    L.append("|---|---|---|---|---|---|---|")
    tests = {}
    for a, b, role in (("C", "D", "主检验"), ("A", "C", "诊断：同步的作用（增量）"), ("B", "D", "诊断：同步的作用（绝对）")):
        for scope, ks in [("合并 136", None)] + [(SHORT[t], [k for k in keys if K["B"][k]["text"] == t]) for t in INSTRUCTIONS]:
            r = pair(a, b, ks)
            tests[f"{a}{b} {scope}"] = r
            L.append(f"| {a} 对 {b}（{role}） | {scope} | {r['both']} | {r['only_' + a]} | {r['only_' + b]} | {r['neither']} | {r['p']:.3g} |")
    main = tests["CD 合并 136"]
    fc, fd = summ["C"]["F_total"], summ["D"]["F_total"]
    favored = "C" if fc > fd else ("D" if fd > fc else None)
    sig = main["p"] < 0.05
    degr = []
    if favored:
        other = "D" if favored == "C" else "C"
        degr = [SHORT[t] for t in INSTRUCTIONS if summ[other]["F"][SHORT[t]] - summ[favored]["F"][SHORT[t]] >= 5]
    if degr:
        branch = 1
    elif sig and favored == "C":
        branch = 2
    elif sig and favored == "D" and summ["D"]["pass"]:
        branch = 3
    elif not sig and summ["C"]["pass"] and summ["D"]["pass"]:
        branch = 4
    elif not sig and summ["C"]["pass"] != summ["D"]["pass"]:
        branch = 5
    elif not summ["C"]["pass"] and not summ["D"]["pass"]:
        branch = 6
    else:
        branch = None
    names = {1: "单条指令严重退化 → 停下诊断", 2: "增量模式显著占优 → 讨论增量式生成与偏移反馈",
             3: "绝对模式显著占优，且三条指令都达到 80% → 保留绝对模式", 4: "差异不显著，两组都达到 80% → 优先保留绝对模式",
             5: "差异不显著，只有一组达标 → 停下审阅；不把'不显著'解释为'等效'", 6: "两组都不达标 → 继续诊断重放失真", None: "没有匹配的分支"}
    L.append(f"\n- 主检验 C 对 D：C 忠实 {fc}/136，D 忠实 {fd}/136，p = {main['p']:.3g}（{'显著' if sig else '不显著'}）；"
             f"占优的一方 {favored or '无（相同）'}；严重退化（占优一方在某条指令上少 ≥ 5 条）：{'、'.join(degr) or '无'}；"
             f"C 达标 {summ['C']['pass']}，D 达标 {summ['D']['pass']}。")
    L.append(f"- **触发第六节的分支 {branch}：{names[branch]}**")

    # ---------------- 第 0 步与 t_c 的偏差 ----------------
    L.append("\n## 3. 实际末端与源示教的偏差（毫米）\n")
    L.append("| 组 | 第 0 步 中位 / 最大 | 第 0 步 > 5 毫米的来源 | t_c 时 中位 / 95 分位 | 全程中位的中位 |")
    L.append("|---|---|---|---|---|")
    for g in "ABCD":
        d0 = np.array([x["dev0"] for x in G[g]]) * 1000
        dt = np.array([x["dev_tc"] for x in G[g]]) * 1000
        over = [f"{SHORT[x['text']]} {x['demo']}" for x in G[g] if x["dev0"] > 0.005]
        L.append(f"| {g} | {np.median(d0):.2f} / {d0.max():.2f} | {len(over)}{'（' + '，'.join(over[:6]) + '）' if over else ''} | {np.median(dt):.2f} / {np.percentile(dt, 95):.2f} | "
                 f"{1000 * np.median([x['dev_median'] for x in G[g]]):.2f} |")

    # ---------------- 指定来源的滑移 ----------------
    L.append("\n## 4. #1 demo_23、demo_30 的抓取漂移（D_p 毫米 / D_R 度，[t_lift, t_lift + 15)；原始示教在前）\n")
    for dm in ("demo_23", "demo_30"):
        k = next((k for k in keys if k[1] == dm and K["B"][k]["text"] == "put the bowl on the stove"), None)
        if k is None:
            continue
        o = K["B"][k]["D_orig"]["15"]
        L.append(f"- {dm}：原始 {1000 * o[0]:.2f} / {np.degrees(o[1]):.2f}；" + "；".join(
            f"{g} {1000 * K[g][k]['D']['15'][0]:.2f} / {np.degrees(K[g][k]['D']['15'][1]):.2f}（F = {int(F(K[g][k]))}）" for g in "ABCD"))

    # ---------------- 穿透 ----------------
    L.append("\n## 5. 手指穿透（五类；每格：> 5 毫米的来源数 / 最大值毫米）\n")
    for ph, res in (("replay", "500"), ("replay", "20"), ("settle", "500"), ("W1_15", "500"), ("W2_15", "500"), ("W1_21", "500"), ("W2_21", "500")):
        L.append(f"\n**阶段 {ph}，{res} Hz**\n")
        L.append("| 组 | 指令 | " + " | ".join(Fd.CATS) + " |")
        L.append("|---|---|" + "---|" * len(Fd.CATS))
        for g in "ABCD":
            for t in INSTRUCTIONS:
                xs = by(g, t)
                cells = []
                for c in Fd.CATS:
                    v = np.array([x["pen"][ph][c][res] for x in xs]) * 1000
                    cells.append(f"{int((v > 5).sum())} / {v.max():.2f}")
                L.append(f"| {g} | {SHORT[t]} | " + " | ".join(cells) + " |")
    L.append("\n**严重穿透（任一类 > 5 毫米，正式重放）的来源数**\n")
    L.append("| 组 | 500 Hz | 20 Hz |")
    L.append("|---|---|---|")
    sev = {}
    for g in "ABCD":
        sev[g] = {res: sum(any(x["pen"]["replay"][c][res] > 0.005 for c in Fd.CATS) for x in G[g]) for res in ("500", "20")}
        L.append(f"| {g} | {sev[g]['500']} | {sev[g]['20']} |")
    L.append("\n**最大穿透那个子步的机制量（正式重放、500 Hz；只列穿透 > 5 毫米的来源，中位）**\n")
    L.append("| 组 | 来源数 | 类别 | 实际位置误差（毫米） | TCP 速度（毫米/秒） | 法向力（牛） |")
    L.append("|---|---|---|---|---|---|")
    for g in "ABCD":
        ds = [x["pen_detail"] for x in G[g] if x["pen_detail"] and x["pen_detail"]["depth"] > 0.005]
        if not ds:
            L.append(f"| {g} | 0 | — | — | — | — |")
            continue
        cats = {}
        for q in ds:
            cats[q["category"]] = cats.get(q["category"], 0) + 1
        sp = [q["tcp_speed"] for q in ds if q["tcp_speed"] is not None]
        fo = [q["normal_force"] for q in ds if q["normal_force"] is not None]
        L.append(f"| {g} | {len(ds)} | {cats} | {1000 * np.median([q['pos_error'] for q in ds]):.1f} | "
                 f"{1000 * np.median(sp) if sp else float('nan'):.1f} | {np.median(fo) if fo else float('nan'):.1f} |")

    # ---------------- 物理质量（忠实的来源里） ----------------
    L.append("\n## 6. 物理质量（只看忠实的来源）：穿透 > 5 毫米（正式重放、500 Hz，按类）与严格接触违规（虚拟窗口 L = 15 / 21）\n")
    L.append("| 组 | 忠实的来源 | " + " | ".join(Fd.CATS) + " | 违规 L = 15 | 违规 L = 21 |")
    L.append("|---|---|" + "---|" * (len(Fd.CATS) + 2))
    for g in "ABCD":
        fx = [x for x in G[g] if F(x)]
        cells = [str(sum(x["pen"]["replay"][c]["500"] > 0.005 for x in fx)) for c in Fd.CATS]
        L.append(f"| {g} | {len(fx)} | " + " | ".join(cells) + f" | {sum(x['violations']['15']['n'] > 0 for x in fx)} | "
                 f"{sum(x['violations']['21']['n'] > 0 for x in fx)} |")
    L.append("\n**严格接触违规（全部来源）：有违规的来源数，第一次违规的原因（前几种）、持续时间中位 / 最大（毫秒）**\n")
    L.append("| 组 | 指令 | L = 15 | L = 21 | 第一次违规（L = 21） | 持续时间 |")
    L.append("|---|---|---|---|---|---|")
    for g in "ABCD":
        for t in INSTRUCTIONS:
            xs = by(g, t)
            v15 = sum(x["violations"]["15"]["n"] > 0 for x in xs)
            v21 = [x for x in xs if x["violations"]["21"]["n"] > 0]
            reasons = {}
            for x in v21:
                f0 = x["violations"]["21"]["first"]
                key = f"W{f0['window']} {f0['reason'].split('：', 1)[1]}"
                reasons[key] = reasons.get(key, 0) + 1
            dur = [u for x in v21 for u in x["violations"]["21"]["durations_ms"]]
            L.append(f"| {g} | {SHORT[t]} | {v15} | {len(v21)} | {reasons or '—'} | "
                     + (f"{np.median(dur):.0f} / {max(dur)}" if dur else "—") + " |")

    # ---------------- 目标误差 ----------------
    L.append("\n## 7. 设置目标那一刻的 e = p* − p（毫米）\n")
    L.append("| 组 | E₂ 中位的中位 | E_∞ 最大 | 有 E_∞ > 50 毫米的步的来源 | 这样的步数合计 |")
    L.append("|---|---|---|---|---|")
    for g in "ABCD":
        L.append(f"| {g} | {1000 * np.median([x['E2_median'] for x in G[g]]):.2f} | {1000 * max(x['Einf_max'] for x in G[g]):.1f} | "
                 f"{sum(x['n_Einf_gt_50mm'] > 0 for x in G[g])} | {sum(x['n_Einf_gt_50mm'] for x in G[g])} |")

    # ---------------- α ----------------
    L.append("\n## 8. 自由空间的单步响应比例 α（增量模式；中位 [四分位距]，步数）\n")
    L.append("条件：t < t_c；末端比抓取高度（t_c 时的末端 z）高 ≥ 80 毫米；以这一步为中间的连续三个命令两两方向夹角 ≤ 15°、幅值最大 / 最小 ≤ 1.25；"
             "命令对应的位移 ≥ 10 毫米；这一步没有接触（重放：子步记录器；原始示教：第 t、t+1 帧逐帧设状态）。"
             "理论（理想临界阻尼）：α_steady ≈ 0.2655，α_first ≈ 0.1260；Astra 在原始示教上：α_norm 0.239 / 0.247 / 0.226，α_∥ 0.237 / 0.245 / 0.218。\n")
    L.append("| 数据 | 指令 | 步数 | α_norm | α_∥ |")
    L.append("|---|---|---|---|---|")
    alpha = {}
    q = lambda v: f"{np.median(v):.3f} [{np.percentile(v, 25):.3f}, {np.percentile(v, 75):.3f}]" if len(v) else "—"
    for name, g, key in (("原始示教", "A", "alpha_orig"), ("A 组重放", "A", "alpha"), ("C 组重放", "C", "alpha")):
        for t in INSTRUCTIONS:
            an = np.concatenate([x[key]["norm"] for x in by(g, t)] or [np.zeros(0)])
            ap = np.concatenate([x[key]["par"] for x in by(g, t)] or [np.zeros(0)])
            alpha[f"{name} {SHORT[t]}"] = {"n": len(an), "norm": float(np.median(an)) if len(an) else None,
                                           "par": float(np.median(ap)) if len(ap) else None}
            L.append(f"| {name} | {SHORT[t]} | {len(an)} | {q(an)} | {q(ap)} |")

    # ---------------- 预测对照 ----------------
    over_c = sum(x["dev0"] > 0.005 for x in G["C"])
    over_d = sum(x["dev0"] > 0.005 for x in G["D"])
    d0 = {g: np.median([x["dev0"] for x in G[g]]) * 1000 for g in "ABCD"}
    ks = [k for k in keys if k[1] in ("demo_23", "demo_30") and K["B"][k]["text"] == "put the bowl on the stove"]
    slip_gone = {g: all(F(K[g][k]) for k in ks) for g in "AC"}
    amax = max(v["norm"] for k, v in alpha.items() if not k.startswith("原始") and v["norm"] is not None)
    L.append("\n## 9. 预测对照\n")
    L.append(f"- 完全同步后第 0 步偏差 > 5 毫米的来源：C {over_c}、D {over_d}（不同步：A {sum(x['dev0'] > 0.005 for x in G['A'])}、"
             f"B {sum(x['dev0'] > 0.005 for x in G['B'])}）；第 0 步偏差中位 A {d0['A']:.2f} → C {d0['C']:.2f}，B {d0['B']:.2f} → D {d0['D']:.2f} 毫米。")
    L.append(f"- 增量模式更忠实：C {fc} 对 D {fd}（p = {main['p']:.3g}）。")
    L.append(f"- demo_23、demo_30 的严重滑移在增量模式下消失（两条都忠实）：A {slip_gone['A']}，C {slip_gone['C']}。")
    L.append(f"- 同一时间分辨率下增量模式的严重穿透更少：500 Hz C {sev['C']['500']} 对 D {sev['D']['500']}，20 Hz C {sev['C']['20']} 对 D {sev['D']['20']}。")
    L.append(f"- 自由空间实测 α < 0.5：重放各组各指令 α_norm 中位的最大值 {amax:.3f}。")
    L.append("\n## 判定\n")
    L.append("- " + ("；".join(stop) + " → 停下" if stop else "B 组重复性核对与忠实度预期都相同。") + f" 触发分支 {branch}：{names[branch]}。")
    (d / "summary.json").write_text(json.dumps({"summary": summ, "tests": tests, "branch": branch, "favored": favored,
                                                "degradation": degr, "severe_pen": sev, "alpha": alpha, "stop": stop},
                                               ensure_ascii=False, indent=1, default=float))
    write(d, L, {"groups": {g: G[g] for g in "ABCD"}})


# ======================================================================
# P2.6-H1：版本与模型参数（只读）
# ======================================================================
H1_BODIES = {"被操作物体与其他物体": ["akita_black_bowl_1_main", "cream_cheese_1_main", "wine_bottle_1_main", "plate_1_main"],
             "设施": ["flat_stove_1_main", "flat_stove_1_base", "flat_stove_1_burner", "flat_stove_1_burner_plate", "flat_stove_1_button",
                    "wooden_cabinet_1_main", "wooden_cabinet_1_base", "wooden_cabinet_1_cabinet_top", "wooden_cabinet_1_cabinet_middle",
                    "wooden_cabinet_1_cabinet_bottom", "wine_rack_1_main"],
             "桌面": ["table"],
             "夹爪": ["gripper0_right_gripper", "gripper0_leftfinger", "gripper0_finger_joint1_tip", "gripper0_rightfinger",
                    "gripper0_finger_joint2_tip"]}
GEOM_ATTRS = ("size", "friction", "solref", "solimp", "condim", "margin", "priority", "solmix")
JOINT_ATTRS = ("damping", "armature", "frictionloss", "stiffness")
OPTION_ATTRS = ("timestep", "solver", "iterations", "tolerance", "ls_iterations", "noslip_iterations", "cone", "impratio", "integrator")


def xml_defaults(root):
    """<default> 树 → {类名: (父类名, {标签: 属性字典})}；顶层 <default> 的类名记为 main。"""
    out = {}

    def walk(el, parent):
        name = el.get("class", "main")
        out[name] = (parent, {c.tag: dict(c.attrib) for c in el if c.tag != "default"})
        for c in el:
            if c.tag == "default":
                walk(c, name)
    for el in root.findall("default"):
        walk(el, None)
    return out


def xml_explicit(el, tag, attr, defaults, childclass):
    """元素的属性在 XML 里有没有显式值（元素本身，或它的 <default> 类链；类 = class 属性 → 祖先的 childclass → main）。"""
    if attr in el.attrib:
        return True
    cls = el.get("class") or childclass or "main"
    seen = set()
    while cls is not None and cls not in seen:
        seen.add(cls)
        parent, d = defaults.get(cls, (None, {}))
        if attr in d.get(tag, {}):
            return True
        cls = parent if cls != "main" else None
        if cls is None and "main" not in seen and "main" in defaults:
            cls = "main"
    return False


def p26_h1(args):
    import importlib.metadata as md
    import re
    import xml.etree.ElementTree as ET
    import h5py
    import mujoco
    from cerebel.envs.libero import LiberoGoalScene

    d = OUT / "p26"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "h1_params.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    ver = {}
    for pkg in ("robosuite", "mujoco", "libero", "numpy"):
        try:
            ver[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            ver[pkg] = None
    try:
        ver["robosuite 声明的依赖"] = [r for r in (md.requires("robosuite") or []) if "mujoco" in r.lower()]
    except md.PackageNotFoundError:
        ver["robosuite 声明的依赖"] = None
    req = (ROOT / "third_party/LIBERO/requirements.txt").read_text() if (ROOT / "third_party/LIBERO/requirements.txt").exists() else ""
    ver["third_party LIBERO requirements"] = [x.strip() for x in req.splitlines() if re.search("robosuite|mujoco", x, re.I)]
    setup = (ROOT / "third_party/LIBERO/setup.py").read_text() if (ROOT / "third_party/LIBERO/setup.py").exists() else ""
    ver["third_party LIBERO setup.py 里提到的"] = [x.strip() for x in setup.splitlines() if re.search("robosuite|mujoco", x, re.I)]
    raw = {}
    for f in sorted(RAW_DIR.glob("*_demo.hdf5"))[:3]:
        with h5py.File(f, "r") as h:
            a = h["data"].attrs
            ea = json.loads(a["env_args"])
            raw[f.name] = {"tag": str(a.get("tag")), "env_args 里与版本有关的键": {k: v for k, v in ea.items() if re.search("version|robosuite|mujoco", k, re.I)}}
    sc = LiberoGoalScene(1)
    sc.reset(seed=0)
    m = sc.physics.mj_model
    root = ET.fromstring(sc.env.env.model.get_xml())
    defaults = xml_defaults(root)
    childclass = {}

    def walk(el, cc):
        for c in el:
            if c.tag == "body":
                walk(c, c.get("childclass") or cc)
            elif c.tag in ("geom", "joint", "freejoint"):
                childclass[("joint" if c.tag == "freejoint" else c.tag, c.get("name"))] = (c, cc)
    wb = root.find("worldbody")
    walk(wb, None)
    name = lambda t, i: mujoco.mj_id2name(m, t, i)
    rows = []
    for group, bodies in H1_BODIES.items():
        for b in bodies:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if bid < 0:
                continue
            body = {"group": group, "body": b, "mass": float(m.body_mass[bid]), "inertia": m.body_inertia[bid].tolist(), "geoms": [], "joints": []}
            for gid in range(m.ngeom):
                if int(m.geom_bodyid[gid]) != bid or (int(m.geom_contype[gid]) == 0 and int(m.geom_conaffinity[gid]) == 0):
                    continue
                gname = name(mujoco.mjtObj.mjOBJ_GEOM, gid)
                el, cc = childclass.get(("geom", gname), (None, None))
                vals = {"size": m.geom_size[gid].tolist(), "friction": m.geom_friction[gid].tolist(), "solref": m.geom_solref[gid].tolist(),
                        "solimp": m.geom_solimp[gid].tolist(), "condim": int(m.geom_condim[gid]), "margin": float(m.geom_margin[gid]),
                        "priority": int(m.geom_priority[gid]), "solmix": float(m.geom_solmix[gid])}
                src = {a: ("XML" if el is not None and xml_explicit(el, "geom", a, defaults, cc) else ("默认" if el is not None else "未知（XML 里找不到这个 geom）"))
                       for a in GEOM_ATTRS}
                body["geoms"].append({"name": gname, "type": int(m.geom_type[gid]), "values": vals, "source": src})
            for jid in range(m.njnt):
                if int(m.jnt_bodyid[jid]) != bid:
                    continue
                jname = name(mujoco.mjtObj.mjOBJ_JOINT, jid)
                dof = int(m.jnt_dofadr[jid])
                el, cc = childclass.get(("joint", jname), (None, None))
                vals = {"damping": float(m.dof_damping[dof]), "armature": float(m.dof_armature[dof]),
                        "frictionloss": float(m.dof_frictionloss[dof]), "stiffness": float(m.jnt_stiffness[jid])}
                src = {a: ("XML" if el is not None and xml_explicit(el, "joint", a, defaults, cc) else ("默认" if el is not None else "未知"))
                       for a in JOINT_ATTRS}
                body["joints"].append({"name": jname, "type": int(m.jnt_type[jid]), "values": vals, "source": src})
            rows.append(body)
    acts = []
    act_el = {a.get("name"): a for a in root.iter() if a.tag in ("motor", "position", "general", "velocity") and a.get("name")}
    for i in range(m.nu):
        an = name(mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if not an.startswith("gripper0"):
            continue
        el = act_el.get(an)
        acts.append({"name": an, "tag": None if el is None else el.tag, "gainprm": m.actuator_gainprm[i][:3].tolist(),
                     "biasprm": m.actuator_biasprm[i][:3].tolist(), "ctrlrange": m.actuator_ctrlrange[i].tolist(),
                     "forcerange": m.actuator_forcerange[i].tolist(), "ctrllimited": int(m.actuator_ctrllimited[i]),
                     "forcelimited": int(m.actuator_forcelimited[i]), "xml_attrs": None if el is None else dict(el.attrib)})
    opt_el = root.find("option")
    opt = {"timestep": m.opt.timestep, "solver": int(m.opt.solver), "iterations": int(m.opt.iterations), "tolerance": m.opt.tolerance,
           "ls_iterations": int(m.opt.ls_iterations), "noslip_iterations": int(m.opt.noslip_iterations), "cone": int(m.opt.cone),
           "impratio": m.opt.impratio, "integrator": int(m.opt.integrator)}
    opt_src = {k: ("XML" if opt_el is not None and k in opt_el.attrib else "默认") for k in OPTION_ATTRS}
    sc.close()
    out = {"versions": ver, "raw_files": raw, "bodies": rows, "gripper_actuators": acts, "option": opt, "option_source": opt_src,
           "option_xml": None if opt_el is None else dict(opt_el.attrib),
           "notes": "版本：原始文件只有 libero-v1 标签，记为未知；third_party 里 LIBERO 的依赖声明只是间接证据。"
                    "参数来源：XML = 元素本身或它的 <default> 类链里有显式值；默认 = 当前 MuJoCo 的内置默认值（可能随版本变化）。"}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({"versions": ver, "raw_files": raw, "option": opt, "option_source": opt_src}, ensure_ascii=False, indent=1, default=float))
    print(f"写入 {path}")


# ======================================================================
# P2.6-H2：微扰敏感性（F 组为基准：绝对目标、完全同步、无额外保持）
# ======================================================================
H2_SALT, H2_R, H2_N = 2612, 1e-4, 5                                 # 种子盐、半径 0.1 毫米、每条来源 5 次


def p26_h2(args):
    from cerebel.actions import quat_to_mat
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.replay import Replayer, grasp_frames, step_rows
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS, TCP_OFFSET_QUAT

    d = OUT / "p26"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"h2_part{args.part}of{args.nparts}.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    srcs, _ = load_candidates()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    C = quat_to_mat(TCP_OFFSET_QUAT)
    out, rp, cur = [], None, None
    for idx, s in enumerate(srcs):
        if idx % args.nparts != args.part:
            continue
        if s["task"] != cur:
            if rp:
                rp.close()
            rp, cur = Replayer(task_id_by_name(s["task"]), control="absolute"), s["task"]
        goal, T = goal_of[s["text"]], s["T"]
        states, mf = source_raw(s["task"], s["demo"])
        fixtures = rp.scene.demo_fixture_placement(mf)
        ext = source_extracted(s["task"], s["demo"])
        i_obj = OBJECTS.index(s["obj"])
        po, Ro = Fd.orig_grasp_frames(ext["eef_pos"][:T], ext["eef_quat"][:T], ext["obj_pos"][:T, i_obj], ext["obj_quat"][:T, i_obj], C)
        Do = Fd.drift(po, Ro, s["t_lift"], 15)
        cmds = commands_from_labels(s["labels"], np.zeros((T, 2)))[0]
        rng = np.random.default_rng([H2_SALT, idx])
        th0 = float(rng.uniform(0, 2 * np.pi))
        ref = rp.setup(states[0], fixtures, s["obj"], (0.0, 0.0), goal, seed=0, settle=0, sync=True)["contacts0"]   # 未扰动的初始接触
        qadr = rp.scene.physics._free_joint(s["obj"])[0]
        row = {"index": idx, "task": s["task"], "demo": s["demo"], "text": s["text"], "seed": [H2_SALT, idx], "theta0": th0,
               "contacts0_ref": ref, "D_orig": list(Do), "pert": []}
        for j in range(H2_N):
            th = th0 + 2 * np.pi * j / H2_N
            flat = np.array(states[0], dtype=np.float64)
            flat[1 + qadr:1 + qadr + 2] += H2_R * np.array([np.cos(th), np.sin(th)])   # 只改物体的水平位置，速度、朝向、其他物体都不动
            st = rp.setup(flat, fixtures, s["obj"], (0.0, 0.0), goal, seed=0, settle=0, sync=True)
            run = rp.run(cmds)
            success = bool(rp.check(goal))
            rows, _ = step_rows(run["rec"], run["step0"], T)
            p_eo, R_eo = grasp_frames(run["rec"], rows, s["obj"])
            D15, D21 = Fd.drift(p_eo, R_eo, s["t_lift"], 15), Fd.drift(p_eo, R_eo, s["t_lift"], 21)
            row["pert"].append({"j": j + 1, "theta": th, "success": success, "D15": list(D15), "D21": list(D21),
                                "F": Fd.faithful(success, D15[0], D15[1], Do[0], Do[1]), "contacts0": st["contacts0"],
                                "contacts_changed": st["contacts0"] != ref})
        out.append(row)
        print(f"[H2 {args.part}/{args.nparts}] {SHORT[s['text']]} {s['demo']}：F = {[int(x['F']) for x in row['pert']]}，"
              f"D_p(15) = {[round(1000 * x['D15'][0], 2) for x in row['pert']]} 毫米", flush=True)
    rp.close()
    path.write_text(json.dumps({"part": args.part, "nparts": args.nparts, "radius": H2_R, "n": H2_N, "salt": H2_SALT, "sources": out},
                               ensure_ascii=False, default=float))
    print(f"写入 {path}")


# ======================================================================
# P2.6 的报告
# ======================================================================
DIV_TH = {"obj_pos": 0.002, "obj_rot": np.radians(2.0), "rel_pos": 0.002, "rel_rot": np.radians(2.0), "angvel": 0.5}


def wxyz_mat(q):
    from cerebel.actions import quat_to_mat
    return quat_to_mat([q[1], q[2], q[3], q[0]])


def trace_series(z, i_obj):
    """一个重放轨迹 → 逐步（20 Hz）的被操作物体位置、朝向、TCP 系下的位姿、角速度（世界系）、每步两指是否接触。"""
    T = len(z["tcp_pos"])
    R_e = z["tcp_mat"].reshape(T, 3, 3)
    p_o = z["obj_pos"][:, i_obj]
    R_o = np.stack([wxyz_mat(q) for q in z["obj_quat"][:, i_obj]])
    p_eo = np.einsum("tji,tj->ti", R_e, p_o - z["tcp_pos"])
    R_eo = np.einsum("tji,tjk->tik", R_e, R_o)
    w = np.einsum("tij,tj->ti", R_o, z["obj_qvel"][:, i_obj, 3:6])   # 自由关节的角速度在物体系，换到世界系
    st, sb, left, right = z["sub_step"], z["sub_index"], z["sub_left"], z["sub_right"]
    cl, cr, cl0, cr0 = np.zeros(T, bool), np.zeros(T, bool), np.zeros(T, bool), np.zeros(T, bool)
    cl[st[left]] = True                                             # 500 Hz：这一步的 25 个子步里有没有接触
    cr[st[right]] = True
    cl0[st[left & (sb == 0)]] = True                                # 20 Hz：这一步开始时（第 0 个子步）有没有接触
    cr0[st[right & (sb == 0)]] = True
    return {"p_o": p_o, "R_o": R_o, "p_eo": p_eo, "R_eo": R_eo, "w": np.linalg.norm(w, axis=1), "cl": cl, "cr": cr,
            "cl0": cl0, "cr0": cr0}


def first_divergence(a, b, contact="500"):
    """两条逐步序列第一次分开的步与量 → {量: 步}（没分开的量不列）。阈值 DIV_TH；接触：两指的接触状态不同
    （contact = "500"：一步里任一子步；"20"：每步第 0 个子步，与原始示教的状态帧可比）。
    物体在 TCP 系下的位姿（rel_pos、rel_rot）只从两边都已有手指接触的那一步起比较：接触之前它只反映 TCP 路径的差别。"""
    from cerebel.actions import rot_angle
    T = min(len(a["p_o"]), len(b["p_o"]))
    kl, kr = ("cl", "cr") if contact == "500" else ("cl0", "cr0")
    fc = lambda x: next((t for t in range(T) if x[kl][t] or x[kr][t]), T)
    t_rel = max(fc(a), fc(b))
    tests = {"obj_pos": lambda t: np.linalg.norm(a["p_o"][t] - b["p_o"][t]) > DIV_TH["obj_pos"],
             "obj_rot": lambda t: rot_angle(a["R_o"][t], b["R_o"][t]) > DIV_TH["obj_rot"],
             "rel_pos": lambda t: t >= t_rel and np.linalg.norm(a["p_eo"][t] - b["p_eo"][t]) > DIV_TH["rel_pos"],
             "rel_rot": lambda t: t >= t_rel and rot_angle(a["R_eo"][t], b["R_eo"][t]) > DIV_TH["rel_rot"],
             "angvel": lambda t: abs(a["w"][t] - b["w"][t]) > DIV_TH["angvel"],
             "contact": lambda t: (a[kl][t] != b[kl][t]) or (a[kr][t] != b[kr][t])}
    out = {}
    for name, f in tests.items():
        for t in range(T):
            if f(t):
                out[name] = t
                break
    return out


def p26_report(args):
    from cerebel.actions import log_so3, quat_to_mat
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.replay import Replayer, stability
    from cerebel.demogen.sources import INSTRUCTIONS
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS, TCP_OFFSET_QUAT
    from cerebel.evaluation.follow import mcnemar_exact

    d = out_dir("p26", args.force)
    groups = "ABCDEF"
    G = {g: json.load(open(d / f"group_{g}.json"))["sources"] for g in groups}
    keys = [(x["task"], x["demo"]) for x in G["B"]]
    K = {g: {(x["task"], x["demo"]): x for x in G[g]} for g in groups}
    text_of = {k: K["B"][k]["text"] for k in keys}
    TH = {"put the bowl on the stove": 39, "put the cream cheese in the bowl": 35, "put the wine bottle on top of the cabinet": 36}
    I1, I7 = INSTRUCTIONS[0], INSTRUCTIONS[1]

    def F(x, dp=Fd.DELTA_P):
        return bool(Fd.faithful(x["success"], x["D"]["15"][0], x["D"]["15"][1], x["D_orig"]["15"][0], x["D_orig"]["15"][1], dp))

    by = lambda g, t: [x for x in G[g] if x["text"] == t]
    L = ["# 示教生成 v2 · P2.6 零偏移重放失真的定位（A、B、H1、H2、隐藏状态）\n"]
    data = {}

    # ---------------- 0. A~D 重跑与 P2.5 ----------------
    L.append("## 0. A~D 组重跑（开着逐步轨迹与隐藏状态的记录）与 P2.5 的对照\n")
    rep = {}
    for g in "ABCD":
        old = {(x["task"], x["demo"]): x for x in json.load(open(OUT / "p25" / f"group_{g}.json"))["sources"]}
        bad = []
        for k in keys:
            a, b = K[g][k], old[k]
            diff = [f for f in b if f in a and a[f] != b[f]]
            if diff:
                bad.append(f"{k[1]}（{','.join(diff)}）")
        rep[g] = bad
        L.append(f"- {g}：P2.5 记录的全部字段 " + ("136/136 逐位相同" if not bad else f"**不同 {len(bad)} 个：{'，'.join(bad[:5])}**"))
    data["rerun_mismatch"] = rep

    # ---------------- 1. E、F 与 C→E、D→F ----------------
    L.append("\n## 1. P2.6-A 取消额外保持（E = 增量 + 同步 + 0 步，F = 绝对 + 同步 + 0 步）\n")
    L.append("| 组 | 成功 #1 / #7 / #2 | F #1 / #7 / #2 | F 合计（δ_p 2 / 5 / 10） | 终态失败 / 成功但漂移超限 #1、#7、#2 | 达标 | 第 0 步 > 5 毫米 | 第 0 步偏差最大（毫米） |")
    L.append("|---|---|---|---|---|---|---|---|")
    summ = {}
    for g in groups:
        cnt = {t: sum(F(x) for x in by(g, t)) for t in INSTRUCTIONS}
        summ[g] = {"F": {SHORT[t]: cnt[t] for t in INSTRUCTIONS}, "pass": all(cnt[t] >= TH[t] for t in INSTRUCTIONS),
                   "total": {dp: sum(F(x, dp) for x in G[g]) for dp in (0.002, 0.005, 0.010)}}
        dec = "、".join(f"{sum(not x['success'] for x in by(g, t))}/{sum(x['success'] and not F(x) for x in by(g, t))}" for t in INSTRUCTIONS)
        L.append(f"| {g} | " + " / ".join(str(sum(x["success"] for x in by(g, t))) for t in INSTRUCTIONS) + " | "
                 + " / ".join(f"{cnt[t]}{'✓' if cnt[t] >= TH[t] else ''}" for t in INSTRUCTIONS)
                 + f" | {summ[g]['total'][0.002]} / {summ[g]['total'][0.005]} / {summ[g]['total'][0.010]} | {dec} | {'是' if summ[g]['pass'] else '否'} | "
                 + f"{sum(x['dev0'] > 0.005 for x in G[g])} | {1000 * max(x['dev0'] for x in G[g]):.4f} |")
    data["summary"] = summ

    def pair_list(a, b):
        imp, deg = [], []
        for k in keys:
            fa, fb = F(K[a][k]), F(K[b][k])
            if fa == fb:
                continue
            xa, xb = K[a][k], K[b][k]
            item = (f"{SHORT[text_of[k]]} {k[1]}：终态 {int(xa['success'])}→{int(xb['success'])}，D_p {1000 * xa['D']['15'][0]:.1f}→"
                    f"{1000 * xb['D']['15'][0]:.1f} 毫米，D_R {np.degrees(xa['D']['15'][1]):.1f}→{np.degrees(xb['D']['15'][1]):.1f} 度")
            (imp if fb else deg).append(item)
        return imp, deg, mcnemar_exact(len(deg), len(imp))
    for a, b in (("C", "E"), ("D", "F"), ("E", "F")):
        imp, deg, pval = pair_list(a, b)
        data[f"pair {a}{b}"] = {"improved": imp, "degraded": deg, "p": pval}
        L.append(f"\n**{a} → {b}**：改善（{b} 才忠实）{len(imp)}，退化（只有 {a} 忠实）{len(deg)}，McNemar p = {pval:.3g}（诊断用）")
        for t in INSTRUCTIONS:
            L.append(f"- {SHORT[t]}：改善 {sum(x.startswith(SHORT[t] + ' ') for x in imp)}、退化 {sum(x.startswith(SHORT[t] + ' ') for x in deg)}")
        if imp:
            L.append("  - 改善：" + "；".join(imp))
        if deg:
            L.append("  - 退化：" + "；".join(deg))

    # ---------------- 2. 隐藏状态（E、F） ----------------
    L.append("\n## 2. 隐藏状态（E、F 两组；只记录，不修）\n")
    labels = ("rebuilt", "injected_before_forward", "after_first_forward", "after_sync", "before_first_close", "two_finger_contact")
    L.append("| 组 | 时刻 | 来源数 | 仿真时间（中位） | ‖qacc_warmstart‖ 中位 [最小, 最大] | 求解器迭代（岛 0，中位） | 夹爪 current_action（出现的值） | 夹爪 ctrl（中位） |")
    L.append("|---|---|---|---|---|---|---|---|")
    hid = {}
    for g in "EF":
        for lab in labels:
            sn = [y for x in G[g] for y in x.get("snapshots", []) if y["label"] == lab]
            if not sn:
                L.append(f"| {g} | {lab} | 0 | — | — | — | — | — |")
                continue
            wn = np.array([y["warmstart_norm"] for y in sn])
            ga = sorted({tuple(float(v) for v in np.round(y["gripper_current_action"], 4)) for y in sn if y.get("gripper_current_action") is not None})
            gc = np.median([y["ctrl"][7:9] for y in sn], axis=0)
            hid[f"{g} {lab}"] = {"n": len(sn), "warmstart_median": float(np.median(wn)), "gripper_current_action": [list(v) for v in ga]}
            L.append(f"| {g} | {lab} | {len(sn)} | {np.median([y['time'] for y in sn]):.3f} | {np.median(wn):.3g} [{wn.min():.3g}, {wn.max():.3g}] | "
                     f"{np.median([y['solver_niter'][0] for y in sn]):.0f} | {ga[:4]}{'……' if len(ga) > 4 else ''} | {np.round(gc, 4).tolist()} |")
    ij = {tuple(float(v) for v in np.round(y["osc_initial_joint"], 6)) for g in "EF" for x in G[g] for y in x.get("snapshots", []) if y.get("osc_initial_joint")}
    L.append(f"\n- OSC 的 initial_joint：所有来源、所有时刻只有 {len(ij)} 种取值：{[list(v) for v in list(ij)[:2]]}（机器人的初始关节构型，来自环境配置，不随源示教变化）。")
    ctrl0 = []
    for g in "EF":
        for x in G[g]:
            z = np.load(d / "traces" / g / f"{x['task']}__{x['demo']}.npz")
            ctrl0.append(z["ctrl_step0"][:, 7:9])
    c0 = np.array(ctrl0)
    L.append(f"- 第一步实际执行的夹爪控制量（ctrl[7:9]）：第 0 个子步 中位 {np.round(np.median(c0[:, 0], axis=0), 4).tolist()}，"
             f"第 24 个子步 中位 {np.round(np.median(c0[:, -1], axis=0), 4).tolist()}；全开是 [0.04, −0.04]。")
    gy = [y["osc_goal_ori"] for g in "EF" for x in G[g] for y in x.get("snapshots", []) if y["label"] == "after_sync"]
    L.append(f"- 同步之后 OSC 的目标朝向由 reset_goal 设成 update(force=True) 刚读到的实际朝向（robosuite osc.py 的实现；快照只记了目标朝向，{len(gy)} 个）。")
    data["hidden"] = hid

    # ---------------- 3. 绝对目标的旋转增量（B、D） ----------------
    L.append("\n## 3. 绝对目标相对当时朝向的旋转增量（B、D 组；按 OSC 的旋转缩放 0.5 弧度折算）\n")
    for g in "BD":
        amax, n_over, src_over, n_zero, n_steps = 0.0, 0, 0, 0, 0
        for x in G[g]:
            z = np.load(d / "traces" / g / f"{x['task']}__{x['demo']}.npz")
            Rg, Rc = z["goal_ori"], z["tcp_mat"].reshape(-1, 3, 3)
            a = np.array([log_so3(Rg[t] @ Rc[t].T) / 0.5 for t in range(len(Rg))])
            m = np.abs(a).max(axis=1)
            amax = max(amax, float(m.max()))
            n_over += int((m > 1).sum())
            src_over += int((m > 1).any())
            n_zero += int(np.all(a == 0, axis=1).sum())
            n_steps += len(a)
        L.append(f"- {g}：{n_steps} 步，最大分量 {amax:.3f}；超过增量模式表达范围（任一分量 > 1）{n_over} 步、{src_over} 个来源；零旋转增量 {n_zero} 步。")

    # ---------------- 4. P2.6-B 第一次分叉（#1） ----------------
    L.append("\n## 4. P2.6-B 第一次分叉（#1）\n")
    k1 = [k for k in keys if text_of[k] == I1]
    drift = [k for k in k1 if any(K[g][k]["success"] and not F(K[g][k]) for g in groups)]
    for dm in ("demo_23", "demo_30"):
        k = next(k for k in k1 if k[1] == dm)
        if k not in drift:
            drift.append(k)
    ctl_pool = sorted(k for k in k1 if all(F(K[g][k]) for g in groups))
    ctl = [ctl_pool[i] for i in sorted(np.random.default_rng(0).choice(len(ctl_pool), 5, replace=False))]
    L.append(f"来源：#1 中在 A~F 任一组成功但漂移超限的 {len(drift)} 条（含 demo_23、demo_30）+ 所有组都忠实的对照 5 条（种子 0 抽取：{[k[1] for k in ctl]}）。"
             "量与阈值：物体位置 / 朝向、物体在 TCP 系下的位置 / 朝向（2 毫米 / 2°）、物体角速度（0.5 rad/s）、两指的接触状态。步号相对 t_c。\n")
    C = quat_to_mat(TCP_OFFSET_QUAT)
    i_obj = OBJECTS.index("akita_black_bowl_1")
    rp = Replayer(task_id_by_name(k1[0][0]))
    rec_cls = None
    rows_b, in_window = [], []
    L.append("| 来源 | 各组结局（F / 漂移 / 失败） | 两指首次接触（左 / 右，相对 t_c，F 组） | 实际离桌（F 组，相对 t_c） | 组间第一次分开（组对，步，量） | 与原始示教第一次分开（F 组：步，量） | D_p（按源 t_lift / 按自身离桌，F 组，毫米） |")
    L.append("|---|---|---|---|---|---|---|")
    for k in drift + ctl:
        s0 = K["F"][k]
        tc, tl = s0["t_c"], s0["t_lift"]
        outc = {g: ("F" if F(K[g][k]) else ("漂移" if K[g][k]["success"] else "失败")) for g in groups}
        ser, zs = {}, {}
        for g in groups:
            z = np.load(d / "traces" / g / f"{k[0]}__{k[1]}.npz")
            zs[g], ser[g] = z, trace_series(z, i_obj)
        # 组间：结局不同（忠实 vs 漂移）的组对
        pairs = []
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                if {outc[a], outc[b]} == {"F", "漂移"}:
                    fd = first_divergence(ser[a], ser[b])
                    if fd:
                        q = min(fd, key=fd.get)
                        pairs.append((fd[q] - tc, f"{a}{b}", q))
        pairs.sort()
        # 与原始示教：提取文件的状态帧 + 逐帧设状态读两指接触
        ext = source_extracted(*k)
        states, mf = source_raw(*k)
        T = s0["T"]
        R_o = np.stack([quat_to_mat(q) for q in ext["obj_quat"][:T, i_obj]])
        R_e = np.stack([quat_to_mat(q) @ C for q in ext["eef_quat"][:T]])
        p_o = ext["obj_pos"][:T, i_obj]
        rp.scene.use_demo_fixtures(mf)
        if rec_cls is None:
            rp.scene.reset(states[0], seed=0, settle=0)
            rec_cls = rp.scene.substeps.classes
            dof = rp.scene.physics._free_joint("akita_black_bowl_1")[1]
            nq = rp.scene.physics.model.nq
        fl, fr, ob = rec_cls.index("finger_l"), rec_cls.index("finger_r"), rec_cls.index("akita_black_bowl_1")
        cl, cr = np.zeros(T, bool), np.zeros(T, bool)
        for t in range(T):
            rp.scene.set_state(states[t])
            cc, _ = rp.scene.substeps.snapshot()
            cl[t] = bool((((cc[:, 0] == fl) & (cc[:, 1] == ob)) | ((cc[:, 1] == fl) & (cc[:, 0] == ob))).any())
            cr[t] = bool((((cc[:, 0] == fr) & (cc[:, 1] == ob)) | ((cc[:, 1] == fr) & (cc[:, 0] == ob))).any())
        w_o = np.array([np.linalg.norm(R_o[t] @ states[t][1 + nq + dof + 3:1 + nq + dof + 6]) for t in range(T)])
        orig = {"p_o": p_o, "R_o": R_o, "p_eo": np.einsum("tji,tj->ti", R_e, p_o - ext["eef_pos"][:T]),
                "R_eo": np.einsum("tji,tjk->tik", R_e, R_o), "w": w_o, "cl0": cl, "cr0": cr}
        fo = first_divergence(ser["F"], orig, contact="20")
        qo = min(fo, key=fo.get) if fo else None
        zF = zs["F"]
        li = np.where(zF["sub_left"])[0]
        ri = np.where(zF["sub_right"])[0]
        st, sb = zF["sub_step"], zF["sub_index"]
        fc = lambda idx: None if not len(idx) else round(float(st[idx[0]] + sb[idx[0]] / 25 - tc), 2)
        z_o = ser["F"]["p_o"][:, 2]
        own = next((t for t in range(len(z_o)) if z_o[t] >= z_o[0] + 0.02), None)
        d_own = stability(ser["F"]["p_eo"], ser["F"]["R_eo"], own, min(15, len(z_o) - own)) if own is not None else (float("nan"), float("nan"))
        div_step = pairs[0][0] if pairs else (fo[qo] - tc if qo else None)
        first_contact = min([v for v in (fc(li), fc(ri)) if v is not None], default=None)
        lift_rel = None if own is None else own - tc
        if k in drift and div_step is not None and first_contact is not None and lift_rel is not None:
            in_window.append(first_contact - 1 <= div_step <= lift_rel)
        rows_b.append({"demo": k[1], "outcomes": outc, "pairs": pairs[:3], "orig_div": None if qo is None else (fo[qo] - tc, qo),
                       "first_contact": (fc(li), fc(ri)), "lift_own": lift_rel, "lift_src": tl - tc, "D_src": s0["D"]["15"][0], "D_own": d_own[0],
                       "control": k in ctl})
        L.append(f"| {k[1]}{'（对照）' if k in ctl else ''} | {' '.join(f'{g}:{outc[g]}' for g in groups)} | {fc(li)} / {fc(ri)} | {lift_rel}（源 {tl - tc}） | "
                 + ("；".join(f"{p} 第 {t} 步 {q}" for t, p, q in pairs[:3]) or "结局都相同") + " | "
                 + ("—" if qo is None else f"第 {fo[qo] - tc} 步 {qo}") + f" | {1000 * s0['D']['15'][0]:.1f} / {1000 * d_own[0]:.1f} |")
    rp.close()
    data["divergence"] = rows_b
    L.append(f"\n- 分叉（组间有不同结局时取最早的组对，否则取 F 组与原始示教）落在\"手指接触建立 → 实际抬升\"之间的来源："
             f"{sum(in_window)}/{len(in_window)}（只算漂移来源；区间 = [第一次手指接触 − 1 步, F 组实际离桌]）。")

    # ---------------- 5. #7 终态失败的分类 ----------------
    L.append("\n## 5. #7 终态失败的分类（C、D、E、F）\n")
    k7 = [k for k in keys if text_of[k] == I7]
    goal7 = next(x["goal"] for x in instruction_specs() if x["text"] == I7)
    rp = Replayer(task_id_by_name(k7[0][0]))
    i7 = OBJECTS.index("cream_cheese_1")
    cls7 = {}
    for g in "CDEF":
        for k in k7:
            x = K[g][k]
            if x["success"]:
                continue
            z = np.load(d / "traces" / g / f"{k[0]}__{k[1]}.npz")
            zo = z["obj_pos"][:, i7, 2]
            tr = x["t_r"]
            lifted = np.where(zo >= zo[0] + 0.02)[0]
            if not len(lifted):
                c = "没抓起"
            else:
                tl = int(lifted[0])
                ser = trace_series(z, i7)
                rel = np.linalg.norm(ser["p_eo"][tl:tr] - ser["p_eo"][tl], axis=1)
                if len(rel) and (rel.max() > 0.03 or (zo[tl:tr] < zo[0] + 0.01).any()):
                    c = "搬运中掉落"
                else:
                    _, mf = source_raw(*k)
                    rp.scene.use_demo_fixtures(mf)
                    ever = False
                    for t in range(tr, len(z["flats"])):
                        rp.scene.set_state(z["flats"][t])
                        if rp.scene.check(goal7):
                            ever = True
                            break
                    c = "进碗后又掉出" if ever else "放到碗外"
            cls7.setdefault(g, {}).setdefault(c, []).append(k[1])
    rp.close()
    L.append("| 组 | 失败数 | 没抓起 | 搬运中掉落 | 放到碗外 | 进碗后又掉出 |")
    L.append("|---|---|---|---|---|---|")
    for g in "CDEF":
        c = cls7.get(g, {})
        L.append(f"| {g} | {sum(len(v) for v in c.values())} | " + " | ".join(
            f"{len(c.get(n, []))}{'（' + '、'.join(c[n]) + '）' if c.get(n) else ''}" for n in ("没抓起", "搬运中掉落", "放到碗外", "进碗后又掉出")) + " |")
    data["fail7"] = cls7

    # ---------------- 6. H1 ----------------
    h1 = json.load(open(d / "h1_params.json"))
    L.append("\n## 6. H1 版本与模型参数（只读；完整的表在 h1_params.json）\n")
    v = h1["versions"]
    L.append(f"- 版本：原始文件只有 tag = libero-v1，env_args 里没有版本字段 → **录制时的 robosuite / MuJoCo 版本未知**。"
             f"third_party 里 LIBERO 的 requirements.txt 写的是 {v['third_party LIBERO requirements']}（间接证据），没有写 MuJoCo；"
             f"robosuite 声明的依赖是 {v['robosuite 声明的依赖']}。当前环境：robosuite {v['robosuite']}、MuJoCo {v['mujoco']}。")
    o, osrc = h1["option"], h1["option_source"]
    L.append("- 仿真选项：" + "，".join(f"{k} = {o[k]}（{osrc[k]}）" for k in o) + "。solver 2 = Newton，cone 1 = elliptic，integrator 0 = Euler。")
    L.append("\n| 刚体 | 质量（千克） | 碰撞几何体数 | friction | solref | solimp | condim | 来源（friction / solref / solimp / condim） |")
    L.append("|---|---|---|---|---|---|---|---|")
    for b in h1["bodies"]:
        if not b["geoms"] and not b["joints"]:
            continue
        g0 = b["geoms"][0] if b["geoms"] else None
        uniq = lambda key: sorted({tuple(float(v) for v in np.round(gg["values"][key], 6)) if isinstance(gg["values"][key], list) else gg["values"][key] for gg in b["geoms"]})
        if g0:
            srcs = " / ".join("、".join(sorted({gg["source"][a] for gg in b["geoms"]})) for a in ("friction", "solref", "solimp", "condim"))
            L.append(f"| {b['body']} | {b['mass']:.4g} | {len(b['geoms'])} | {uniq('friction')} | {uniq('solref')} | {uniq('solimp')} | {uniq('condim')} | {srcs} |")
    L.append("\n| 关节 | damping | armature | frictionloss | 来源 |")
    L.append("|---|---|---|---|---|")
    for b in h1["bodies"]:
        for j in b["joints"]:
            L.append(f"| {j['name']} | {j['values']['damping']:g} | {j['values']['armature']:g} | {j['values']['frictionloss']:g} | "
                     + "，".join(f"{a} {j['source'][a]}" for a in ("damping", "armature", "frictionloss")) + " |")
    for a in h1["gripper_actuators"]:
        L.append(f"- 夹爪执行器 {a['name']}（{a['tag']}）：gain {a['gainprm']}、bias {a['biasprm']}、ctrlrange {a['ctrlrange']}、forcerange {a['forcerange']}（XML 显式：{sorted(a['xml_attrs'])}）")

    # ---------------- 7. H2 ----------------
    L.append("\n## 7. H2 微扰敏感性（F 组为基准；每条来源 5 次，被操作物体水平挪 0.1 毫米，方向 = 随机初始角 + 五等分）\n")
    H = []
    for f in sorted(d.glob("h2_part*of*.json")):
        H += json.load(open(f))["sources"]
    H.sort(key=lambda r: r["index"])
    data["h2_n"] = len(H)
    L.append(f"- 共 {len(H)} 条来源、{sum(len(r['pert']) for r in H)} 次重放；初始接触关系被扰动改变的重放 {sum(p['contacts_changed'] for r in H for p in r['pert'])} 次。")
    L.append("\n| 范围 | N | 未扰动 F | F̄_pert | S_any | S_flip | 忠实→不忠实 | 不忠实→忠实 | 其中终态翻转 / 稳定性翻转 | R_p 中位（毫米） |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    h2s = {}
    for scope, ts in [(SHORT[t], [t]) for t in INSTRUCTIONS] + [("合并", list(INSTRUCTIONS))]:
        rs = [r for r in H if r["text"] in ts]
        N = len(rs)
        f0 = [F(K["F"][(r["task"], r["demo"])]) for r in rs]
        fj = [[bool(p["F"]) for p in r["pert"]] for r in rs]
        s0 = [K["F"][(r["task"], r["demo"])]["success"] for r in rs]
        sj = [[p["success"] for p in r["pert"]] for r in rs]
        s_any = np.mean([any(x != a for x in b) for a, b in zip(f0, fj)])
        s_flip = np.mean([x != a for a, b in zip(f0, fj) for x in b])
        fbar = np.mean([x for b in fj for x in b])
        down = sum(a and not x for a, b in zip(f0, fj) for x in b)
        up = sum((not a) and x for a, b in zip(f0, fj) for x in b)
        term = stab = 0                                             # F 翻转里：终态也翻转的 / 终态没变（只是漂移变了）的
        for a, b, a2, b2 in zip(f0, fj, s0, sj):
            for x, y in zip(b, b2):
                if x != a:
                    if y != a2:
                        term += 1
                    else:
                        stab += 1
        Rp = [max(p["D15"][0] for p in r["pert"] + [{"D15": K["F"][(r["task"], r["demo"])]["D"]["15"]}])
              - min(p["D15"][0] for p in r["pert"] + [{"D15": K["F"][(r["task"], r["demo"])]["D"]["15"]}]) for r in rs]
        h2s[scope] = {"N": N, "F0": float(np.mean(f0)), "Fbar": float(fbar), "S_any": float(s_any), "S_flip": float(s_flip),
                      "down": down, "up": up, "terminal": term, "stability": stab, "Rp_median": float(np.median(Rp))}
        L.append(f"| {scope} | {N} | {np.mean(f0):.1%} | {fbar:.1%} | {s_any:.1%} | {s_flip:.1%} | {down} | {up} | {term} / {stab} | {1000 * np.median(Rp):.2f} |")
    data["h2"] = h2s
    big = []
    for r in H:
        k = (r["task"], r["demo"])
        d0 = K["F"][k]["D"]["15"]
        dp = [p["D15"][0] for p in r["pert"]]
        dr = [p["D15"][1] for p in r["pert"]]
        Rp_, Mp = max(dp + [d0[0]]) - min(dp + [d0[0]]), max(abs(x - d0[0]) for x in dp)
        RR, MR = max(dr + [d0[1]]) - min(dr + [d0[1]]), max(abs(x - d0[1]) for x in dr)
        if Rp_ > 0.01 or Mp > 0.01:
            big.append(f"{SHORT[r['text']]} {r['demo']}：R_p {1000 * Rp_:.1f}、M_p {1000 * Mp:.1f} 毫米，R_R {np.degrees(RR):.1f}、M_R {np.degrees(MR):.1f} 度")
    L.append("\n- R_p > 10 毫米或 M_p > 10 毫米的来源（只作描述；R = 6 次重放（含未扰动）的极差，M = 5 次扰动相对未扰动的最大偏差）："
             + ("；".join(big) if big else "无"))

    # ---------------- 8. 预测对照 ----------------
    L.append("\n## 8. 预测对照\n")
    dE, dF = max(x["dev0"] for x in G["E"]), max(x["dev0"] for x in G["F"])
    up_any = summ["E"]["total"][0.005] > summ["C"]["total"][0.005] or summ["F"]["total"][0.005] > summ["D"]["total"][0.005]
    slip = {dm: {g: not F(K[g][next(k for k in k1 if k[1] == dm)]) for g in groups} for dm in ("demo_23", "demo_30")}
    L.append(f"- E、F 第 0 步偏差接近数值精度：E 最大 {1000 * dE:.2e} 毫米，F 最大 {1000 * dF:.2e} 毫米。")
    L.append(f"- 取消保持后至少一组 F 合计提高：C {summ['C']['total'][0.005]} → E {summ['E']['total'][0.005]}，D {summ['D']['total'][0.005]} → F {summ['F']['total'][0.005]}："
             f"{'是' if up_any else '否'}；两组都达标：{'是' if summ['E']['pass'] and summ['F']['pass'] else '否'}。")
    L.append(f"- demo_23、demo_30 在 E、F 里仍不忠实：demo_23 E {slip['demo_23']['E']}、F {slip['demo_23']['F']}；demo_30 E {slip['demo_30']['E']}、F {slip['demo_30']['F']}。")
    L.append(f"- #1 的分叉落在\"手指接触建立 → 实际抬升\"之间：{sum(in_window)}/{len(in_window)}。")
    L.append(f"- S_any：#1 {h2s['#1']['S_any']:.1%}，合并 {h2s['合并']['S_any']:.1%}（警戒线 20%）。")
    L.append(f"- F̄_pert 与未扰动 F 的差：合并 {100 * (h2s['合并']['Fbar'] - h2s['合并']['F0']):+.1f} 个百分点；"
             + "，".join(f"{SHORT[t]} {100 * (h2s[SHORT[t]]['Fbar'] - h2s[SHORT[t]]['F0']):+.1f}" for t in INSTRUCTIONS) + "。")
    L.append(f"- #1 抓取漂移对微扰的敏感性高于 #7：稳定性翻转 #1 {h2s['#1']['stability']}、#7 {h2s['#7']['stability']}；R_p 中位 #1 {1000 * h2s['#1']['Rp_median']:.2f}、#7 {1000 * h2s['#7']['Rp_median']:.2f} 毫米。")

    # ---------------- 9. 出口 ----------------
    L.append("\n## 9. 出口 A / B 目前满足到哪一步\n")
    passing = [g for g in groups if summ[g]["pass"]]
    L.append(f"- 出口 A（同一个统一配置三条指令都达到 80%）：{'满足：' + '、'.join(passing) if passing else '不满足——A~F 六种配置都没有三条同时达标'}。")
    L.append("- 出口 B：(a) P2.6-A、B、H1、H2 已完成，C 还没做 → 不满足；(b) 有证据提示异常的隐藏状态 / 初始化因素里，完全同步（A→C、B→D）与额外保持（C→E、D→F）"
             "做过单因素对照，夹爪的 current_action、qacc_warmstart 还没做 → 不满足；(c) 还没有确认有效的修复；(d) 目前测过的配置都不达标；(e) 待 C 与单因素对照之后判断。")
    write(d, L, data)


def cmd_p26(args):
    if args.report:
        return p26_report(args)
    if args.h1:
        return p26_h1(args)
    if args.h2:
        return p26_h2(args)
    assert args.group in GROUPS, "p26 要给 --group A~F、--h1、--h2 或 --report"
    return run_group(args.group, OUT / "p26", args.force, trace=True)


# ======================================================================
# P2.6 第二轮：单步检验
# ======================================================================
def onestep_body_sets(m, obj, target_names):
    """刚体分类（单步检验的分组用）：指垫（Box）、手指主体（Mesh）、手掌、机器人其他、物体、设施、被操作物体、放置目标。"""
    import mujoco
    nm = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    root = lambda i: nm(int(m.body_rootid[i]))
    ids = range(m.nbody)
    objs = {"akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"}
    fix = {"wooden_cabinet_1", "flat_stove_1", "wine_rack_1"}
    out = {"pad": {i for i in ids if nm(i) in ("gripper0_finger_joint1_tip", "gripper0_finger_joint2_tip")},
           "mesh": {i for i in ids if nm(i) in ("gripper0_leftfinger", "gripper0_rightfinger")},
           "palm": {i for i in ids if nm(i) in ("gripper0_right_gripper", "gripper0_eef")},
           "robot": {i for i in ids if root(i) == "robot0_base"},
           "object": {i for i in ids if root(i).replace("_main", "") in objs},
           "fixture": {i for i in ids if root(i).replace("_main", "") in fix},
           "manip": {i for i in ids if root(i) == obj + "_main"},
           "target": {i for i in ids if root(i).replace("_main", "") in target_names}}
    return out


def p26b_onestep(args):
    import mujoco
    from cerebel.demogen.fidelity import target_classes
    from cerebel.demogen.onestep import restore_and_step, state_errors, valid_steps
    from cerebel.demogen.replay import Replayer
    from cerebel.envs.libero import instruction_specs, task_id_by_name

    sim = {"nativeccd_off": {"nativeccd": False}, "current": None}[args.sim]
    sub = ("v0" if args.sim == "current" else args.sim) if mujoco.__version__ == "3.8.1" else f"mj{mujoco.__version__.replace('.', '')}"
    kind = args.onestep
    tag = "orig" if kind == "orig" else "self"
    d = OUT / "p26b" / sub
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"onestep_{tag}_part{args.part}of{args.nparts}.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    tdir = None if kind == "orig" else Path(kind.split(":", 1)[1])
    srcs, _ = load_candidates()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    rows, rp, cur = [], None, None
    for idx, s in enumerate(srcs):
        if idx % args.nparts != args.part:
            continue
        if s["task"] != cur:
            if rp:
                rp.close()
            rp, cur = Replayer(task_id_by_name(s["task"]), control="delta", sim_opts=sim), s["task"]
            rp.scene.substeps.forces = True
        raw, mf = source_raw(s["task"], s["demo"])
        acts = source_actions(s["task"], s["demo"])
        T = len(acts)
        if tdir is None:
            states = raw
        else:
            z = np.load(tdir / f"{s['task']}__{s['demo']}.npz")
            states, acts = z["flats"], z["cmds"]
            assert np.array_equal(acts, source_actions(s["task"], s["demo"])[:len(acts)]), "自身对照的命令应当就是原始动作"
        rp.scene.reset(states[0], seed=0, fixtures=rp.scene.demo_fixture_placement(mf), settle=0)
        rp.apply_sim_opts()
        ph = rp.scene.physics
        m = ph.mj_model
        qadr, dofadr = ph._free_joint(s["obj"])
        bs = onestep_body_sets(m, s["obj"], {c for c in target_classes(goal_of[s["text"]], s["obj"],
                                                                         ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1",
                                                                          "wooden_cabinet_1", "flat_stove_1", "wine_rack_1"])})
        steps = valid_steps(acts[:T])
        step0 = rp.scene.substeps.step_index + 1
        errs = []
        for t in steps:
            pred = restore_and_step(rp, states, acts, t)
            errs.append(state_errors(pred, states[t + 1], m.nq, qadr, dofadr))
        rec = rp.scene.substeps.arrays()
        meta, cb, csub, cf = rec["meta"], rec["contact_body"], rec["contact_sub"], rec["contact_force"]
        robot = bs["robot"]
        isin = lambda b, S: np.isin(b, list(S)) if S else np.zeros(len(b), bool)
        a, b = cb[:, 0], cb[:, 1]
        rob_a, rob_b = isin(a, robot), isin(b, robot)
        nonrob = rob_a ^ rob_b                                         # 机器人与非机器人的接触
        def pair(S1, S2):
            return (isin(a, S1) & isin(b, S2)) | (isin(b, S1) & isin(a, S2))
        P = {"pad_obj": pair(bs["pad"], bs["object"]), "mesh_obj": pair(bs["mesh"], bs["object"]),
             "palm_objfix": pair(bs["palm"], bs["object"] | bs["fixture"]),
             "grip_manip": pair(bs["pad"] | bs["mesh"] | bs["palm"], bs["manip"]), "manip_target": pair(bs["manip"], bs["target"])}
        step_of_sub = meta[:, 0] - step0
        sub_idx = meta[:, 1]
        for i, t in enumerate(steps):
            m_sub = step_of_sub[csub] == i
            row = {"src": idx, "task": s["task"], "demo": s["demo"], "text": s["text"], "t": t, "t_c": s["t_c"], "t_lift": s["t_lift"],
                   "t_r": s["t_r"], **errs[i],
                   "robot_any": bool((m_sub & nonrob).any()), "sub0_robot": bool((m_sub & nonrob & (sub_idx[csub] == 0)).any())}
            for k, v in P.items():
                row[k] = bool((m_sub & v).any())
            for k in ("pad_obj", "mesh_obj"):
                sel = m_sub & P[k]
                row[k + "_substeps"] = int(len(np.unique(csub[sel])))
                row[k + "_force"] = float(np.nansum(np.where(sel, cf, 0.0)))
            rows.append(row)
        print(f"[单步 {tag} {sub} {args.part}/{args.nparts}] {SHORT[s['text']]} {s['demo']}：{len(steps)} 步，"
              f"物体位置误差中位 {np.median([e['obj_pos_mm'] for e in errs]):.4f} 毫米，关节 {np.median([e['arm_q'] for e in errs]):.2e} rad", flush=True)
    rp.close()
    path.write_text(json.dumps({"kind": kind, "sim": args.sim, "mujoco": mujoco.__version__, "rows": rows}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


ONESTEP_GROUPS = ("all", "free", "pad", "mesh", "palm", "carry", "release", "union", "establish", "existing")
ONESTEP_NAMES = {"all": "全部有效步", "free": "(1) 机械臂自由空间", "pad": "(2) 指垫 Box 与物体接触", "mesh": "(3) 手指主体 Mesh 与物体接触",
                 "palm": "(4) 手掌与物体或设施接触", "carry": "(5) 搬运持握", "release": "(6) 释放与放置", "union": "接触并集（2~6）",
                 "establish": "接触建立步", "existing": "已有接触步"}
EXPECT_STEPS = {"#1": 4451, "#7": 4069, "#2": 4411}


def load_onestep(d, tag):
    rows = []
    for f in sorted(d.glob(f"onestep_{tag}_part*of*.json")):
        rows += json.load(open(f))["rows"]
    return {(r["task"], r["demo"], r["t"]): r for r in rows}


def onestep_labels(ref):
    """参考分组：由 3.8.1 默认设置在原始状态上的单步检验产生 → {键: 标签集合}。"""
    out = {}
    for k, r in ref.items():
        t, tl, tr = r["t"], r["t_lift"], r["t_r"]
        lab = {"all"}
        if not r["robot_any"]:
            lab.add("free")
        if r["pad_obj"]:
            lab.add("pad")
        if r["mesh_obj"]:
            lab.add("mesh")
        if r["palm_objfix"]:
            lab.add("palm")
        if tl is not None and tr is not None and tl <= t < tr and r["grip_manip"]:
            lab.add("carry")
        if (tr is not None and tr <= t <= tr + 5) or r["manip_target"]:
            lab.add("release")
        if lab & {"pad", "mesh", "palm", "carry", "release"}:
            lab.add("union")
        if r["robot_any"] and not r["sub0_robot"]:
            lab.add("establish")
        if r["sub0_robot"]:
            lab.add("existing")
        out[k] = lab
    return out


def p26b_step0():
    """第 0 步的只读复核（数字现算）。"""
    import glob
    import h5py
    import mujoco
    from cerebel.demogen import fidelity as Fd
    L = ["## 第 0 步：只读复核\n"]
    tasks = {"#1": "put_the_bowl_on_the_stove", "#7": "put_the_cream_cheese_in_the_bowl", "#2": "put_the_wine_bottle_on_top_of_the_cabinet"}
    n = same = 0
    err = 0.0
    dt = set()
    for task in tasks.values():
        with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as f:
            for dm in f["data"]:
                dd = f["data"][dm]
                q = np.concatenate([dd["obs"]["joint_states"][()], dd["obs"]["gripper_states"][()]], 1)[:-1]
                qs = dd["states"][1:, 1:10]
                n += len(q)
                same += int(np.all(q == qs, axis=1).sum())
                err = max(err, float(np.abs(q - qs).max()))
                dt.add((str(dd["states"].dtype), str(dd["actions"].dtype)))
    L.append("- create_dataset.py：states、actions 从原始采集文件原样复制；先按记录的 model_file 重建环境、设原始第 0 帧，再逐个 env.step 原始动作得到 obs；"
             "\"状态一致\"的断言被注释掉，误差 > 0.01 只打印警告；dones / rewards 由脚本构造；跳过前 cap_index = 5 步，没有筛掉重放失败的示教。")
    L.append(f"- q_obs(t) = q_states(t+1)（机械臂 7 + 夹爪 2）：#1 / #7 / #2 全部 150 条示教 {same}/{n} 帧逐元素相同，最大误差 {err}。")
    fl = sorted(glob.glob(str(OUT / "p26/traces/E/*.npz")))
    dt_e = {(str(np.load(f)["flats"].dtype), str(np.load(f)["cmds"].dtype)) for f in fl}
    L.append(f"- dtype：原始 states / actions {sorted(dt)}；E 组 flats / cmds {sorted(dt_e)}（{len(fl)} 条）。")
    v = np.concatenate([np.load(f)["sub_niter"] for g in "ABCDEF" for f in glob.glob(str(OUT / f"p26/traces/{g}/*.npz"))])
    L.append(f"- 求解器：A~F 六组 {len(v)} 个正式重放子步，迭代次数中位 {np.median(v):.0f}、最大 {v.max()}、达到 100 的 {int((v >= 100).sum())}。")
    sn = [y for g in "EF" for x in json.load(open(OUT / f"p26/group_{g}.json"))["sources"] for y in x["snapshots"]]
    term = sum(1 for y in sn if y["solver_niter"][0] < 100 and (y["improvement"] is None or y["improvement"] < 1e-8 or (y["gradient"] or 1) < 1e-8))
    L.append(f"- 快照：{len(sn)} 个都没有达到迭代上限，{term} 个的最后一次迭代满足 improvement 或 gradient < tolerance（1e-8）。")
    F = lambda x: Fd.faithful(x["success"], x["D"]["15"][0], x["D"]["15"][1], x["D_orig"]["15"][0], x["D_orig"]["15"][1])
    Gs = {g: {(x["task"], x["demo"]): F(x) for x in json.load(open(OUT / f"p26/group_{g}.json"))["sources"] if x["text"] == "put the bowl on the stove"} for g in "BDF"}
    L.append(f"- #1 在 B / D / F 三组的忠实度结局一致：{sum(Gs['B'][k] == Gs['D'][k] == Gs['F'][k] for k in Gs['B'])}/{len(Gs['B'])}。")
    L.append(f"- MuJoCo {mujoco.__version__}：mjDSBL_NATIVECCD 存在（{int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)}），模型默认的 disableflags = 0，即默认开启。"
             "几何类型：碗 40 个 Box、奶酪 1 个 Box、酒瓶 21 个 Box，指垫 Box，手指主体与手掌 Mesh。")
    L.append("- 碰撞分派（实测）：#1 demo_0 第 30~69 帧逐帧设状态，开、关 nativeccd 时夹爪的接触：Box×Box 39 个（接触对 × 帧）完全相同，Box×Mesh 8 个都不同，"
             "与\"关闭 nativeccd 不影响指垫与物体之间的 Box×Box 接触\"一致。\"3.2.3 引入、3.3.0 起默认开启\"是版本历史，这里没有独立核对。")
    L.append("- 旧版环境（MuJoCo 2.3.7，cerebel_mj237）：按 environment.yml 新建，只换 mujoco；pip freeze 与锁文件比较，179 个包里只有 mujoco 3.8.1 → 2.3.7 不同"
             "（freeze_diff_packages.txt）。pip check 报 hf-libero 0.1.5 声明 mujoco ≥ 3.0.0；场景与记录器在 2.3.7 下能跑（记录器做了 solver_iter 的兼容）。\n")
    return L


def p26b_report(args):
    import h5py
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.onestep import ERR_KEYS
    from cerebel.evaluation.follow import mcnemar_exact

    d = out_dir("p26b", args.force)
    L = ["# 示教生成 v2 · P2.6 第二轮：动力学诊断\n"]
    data = {}
    L += p26b_step0()
    F = lambda x: bool(Fd.faithful(x["success"], x["D"]["15"][0], x["D"]["15"][1], x["D_orig"]["15"][0], x["D_orig"]["15"][1]))
    TH = {"#1": 39, "#7": 35, "#2": 36}
    short = lambda x: SHORT[x["text"]]

    # ---------------- 第 1 步 ----------------
    L.append("## 第 1 步：夹爪累积量的单因素对照（3.8.1；G = 同步之后把夹爪的 current_action 设成张开饱和值 (1, −1)）\n")
    L.append("G 的初值是假设：截掉的 5 步之后手指仍在张开，候选来源保留的前 8 步全是张开命令（136/136，核对过）。\n")
    grp = {"E": OUT / "p26/group_E.json", "F": OUT / "p26/group_F.json", "EG": d / "v0/group_EG.json", "FG": d / "v0/group_FG.json"}
    Gd = {g: json.load(open(p_))["sources"] for g, p_ in grp.items()}
    K = {g: {(x["task"], x["demo"]): x for x in Gd[g]} for g in Gd}
    keys = [(x["task"], x["demo"]) for x in Gd["F"]]
    L.append("| 组 | 成功 #1 / #7 / #2 | F #1 / #7 / #2 | F 合计 | 达标 |")
    L.append("|---|---|---|---|---|")
    summ = {}
    for g in ("E", "EG", "F", "FG"):
        cnt = {sh: sum(F(x) for x in Gd[g] if short(x) == sh) for sh in ("#1", "#7", "#2")}
        summ[g] = cnt
        L.append(f"| {g} | " + " / ".join(str(sum(x["success"] for x in Gd[g] if short(x) == sh)) for sh in ("#1", "#7", "#2"))
                 + " | " + " / ".join(f"{cnt[sh]}{'✓' if cnt[sh] >= TH[sh] else ''}" for sh in cnt) + f" | {sum(cnt.values())} | "
                 + ("是" if all(cnt[sh] >= TH[sh] for sh in cnt) else "否") + " |")
    data["step1"] = summ
    for a, b in (("F", "FG"), ("E", "EG")):
        imp, deg = [], []
        for k in keys:
            fa, fb = F(K[a][k]), F(K[b][k])
            if fa != fb:
                xa, xb = K[a][k], K[b][k]
                kind = "终态" if xa["success"] != xb["success"] else "稳定性"
                (imp if fb else deg).append(f"{short(xa)} {k[1]}（{kind}；D_p {1000 * xa['D']['15'][0]:.1f}→{1000 * xb['D']['15'][0]:.1f} 毫米）")
        L.append(f"\n**{a} → {b}**：改善 {len(imp)}、退化 {len(deg)}，McNemar p = {mcnemar_exact(len(deg), len(imp)):.3g}；"
                 f"终态翻转 {sum('终态' in x for x in imp + deg)}、稳定性翻转 {sum('稳定性' in x for x in imp + deg)}")
        if imp:
            L.append("- 改善：" + "；".join(imp))
        if deg:
            L.append("- 退化：" + "；".join(deg))
    L.append("\n**前 10 步夹爪开度与原始示教的误差**（开度 = 两指关节位置之差；毫米，所有来源 × 前 10 步）\n")
    L.append("| 组 | 中位 | P95 | 最大 |")
    L.append("|---|---|---|---|")
    tr_dirs = {"E": OUT / "p26/traces/E", "F": OUT / "p26/traces/F", "EG": d / "v0/traces/EG", "FG": d / "v0/traces/FG"}
    for g in ("E", "EG", "F", "FG"):
        errs = []
        for k in keys:
            z = np.load(tr_dirs[g] / f"{k[0]}__{k[1]}.npz")
            with h5py.File(ROOT / "data/cerebel/libero_goal_states.hdf5", "r") as f:
                gq = f[k[0]][k[1]]["gripper_qpos"][:10]
            errs.append(1000 * np.abs((z["finger_qpos"][:10, 0] - z["finger_qpos"][:10, 1]) - (gq[:, 0] - gq[:, 1])))
        e = np.concatenate(errs)
        L.append(f"| {g} | {np.median(e):.3f} | {np.percentile(e, 95):.3f} | {e.max():.3f} |")

    # ---------------- 第 2、3 步：单步检验 ----------------
    L.append("\n## 第 2 步：3.8.1 的单步检验与误差底\n")
    ref = load_onestep(d / "v0", "orig")
    labels = onestep_labels(ref)
    cnt = {sh: sum(1 for r in ref.values() if SHORT[r["text"]] == sh) for sh in ("#1", "#7", "#2")}
    L.append(f"- 有效步：#1 {cnt['#1']}、#7 {cnt['#7']}、#2 {cnt['#2']}，合计 {sum(cnt.values())}（预期 4,451 / 4,069 / 4,411 = 12,931："
             f"{'相同' if cnt == EXPECT_STEPS else '**不同**'}）。")
    stop = [] if cnt == EXPECT_STEPS else ["有效步数与预期不同"]
    runs = {"E_v0（原始示教，3.8.1）": (d / "v0", "orig"), "B_v0（E 组轨迹自身，3.8.1）": (d / "v0", "self")}
    for name, sub in (("nativeccd_off", "v₁ 关闭 nativeccd"), ("mj237", "v₂ MuJoCo 2.3.7")):
        if list((d / name).glob("onestep_orig_part*")):
            runs[f"E_v（原始示教，{sub}）"] = (d / name, "orig")
        if list((d / name).glob("onestep_self_part*")):
            runs[f"B_v（自身轨迹，{sub}）"] = (d / name, "self")
    R = {n: load_onestep(*v) for n, v in runs.items()}
    med = {}

    def stats(rows, key):
        v = np.array([r[key] for r in rows])
        return (float(np.median(v)), float(np.percentile(v, 95)), float(v.max())) if len(v) else (np.nan, np.nan, np.nan)
    for n, rr in R.items():
        med[n] = {}
        for g in ONESTEP_GROUPS:
            rows = [rr[k] for k in rr if k in labels and g in labels[k]]
            med[n][g] = {key: stats(rows, key) for key in ERR_KEYS}
            med[n][g]["n"] = len(rows)
        for sh in ("#1", "#7", "#2"):
            rows = [rr[k] for k in rr if k in labels and "union" in labels[k] and SHORT[rr[k]["text"]] == sh]
            med[n][f"union {sh}"] = {key: stats(rows, key) for key in ERR_KEYS}
    data["onestep"] = med
    unit = {"arm_q": "rad", "arm_qd": "rad/s", "grip_mm": "毫米", "obj_pos_mm": "毫米", "obj_rot_deg": "度", "obj_lin_mmps": "毫米/秒", "obj_ang": "rad/s"}
    for g in ONESTEP_GROUPS:
        L.append(f"\n**{ONESTEP_NAMES[g]}**（中位 / P95 / 最大）\n")
        L.append("| 数据 | 步数 | " + " | ".join(f"{k}（{unit[k]}）" for k in ERR_KEYS) + " |")
        L.append("|---|---|" + "---|" * len(ERR_KEYS))
        for n in R:
            m_ = med[n][g]
            L.append(f"| {n} | {m_['n']} | " + " | ".join(f"{m_[k][0]:.3g} / {m_[k][1]:.3g} / {m_[k][2]:.3g}" for k in ERR_KEYS) + " |")
    # 逐来源分布
    L.append("\n**逐来源的分布**（每条来源在接触并集帧上的中位数，再取来源间的四分位；E_v0 / B_v0）\n")
    L.append("| 指标 | E_v0：P25 / P50 / P75 | B_v0：P25 / P50 / P75 |")
    L.append("|---|---|---|")
    for key in ("obj_pos_mm", "arm_q"):
        cells = []
        for n in ("E_v0（原始示教，3.8.1）", "B_v0（E 组轨迹自身，3.8.1）"):
            per = {}
            for k, r in R[n].items():
                if k in labels and "union" in labels[k]:
                    per.setdefault(k[:2], []).append(r[key])
            v = np.array([np.median(x) for x in per.values()])
            cells.append(" / ".join(f"{q:.3g}" for q in np.percentile(v, [25, 50, 75])))
        L.append(f"| {key} | {cells[0]} | {cells[1]} |")
    # 几何体
    L.append("\n**指垫 Box 与手指主体 Mesh**（参考分组，3.8.1 原始示教）\n")
    pad = [r for r in ref.values() if r["pad_obj"]]
    mesh = [r for r in ref.values() if r["mesh_obj"]]
    un = [ref[k] for k in ref if "union" in labels[k]]
    fc_pad, fc_mesh = {}, {}
    for r in sorted(ref.values(), key=lambda r: r["t"]):
        if r["pad_obj"]:
            fc_pad.setdefault((r["task"], r["demo"]), r["t"] - r["t_c"])
        if r["mesh_obj"]:
            fc_mesh.setdefault((r["task"], r["demo"]), r["t"] - r["t_c"])
    L.append(f"- 接触并集帧 {len(un)} 个里，有指垫–物体接触的 {sum(r['pad_obj'] for r in un)}（{sum(r['pad_obj'] for r in un) / max(len(un), 1):.1%}），"
             f"有手指主体–物体接触的 {sum(r['mesh_obj'] for r in un)}（{sum(r['mesh_obj'] for r in un) / max(len(un), 1):.1%}）。")
    L.append(f"- 每帧的接触子步数（中位）：指垫 {np.median([r['pad_obj_substeps'] for r in pad]) if pad else 0:.0f}、手指主体 "
             f"{np.median([r['mesh_obj_substeps'] for r in mesh]) if mesh else 0:.0f}；每子步平均法向力（中位，牛）：指垫 "
             f"{np.median([r['pad_obj_force'] / max(r['pad_obj_substeps'], 1) for r in pad]) if pad else 0:.2f}、手指主体 "
             f"{np.median([r['mesh_obj_force'] / max(r['mesh_obj_substeps'], 1) for r in mesh]) if mesh else 0:.2f}。")
    L.append(f"- 首次接触（有效步里，相对 t_c，中位）：指垫 {np.median(list(fc_pad.values())) if fc_pad else float('nan'):.1f} 步（{len(fc_pad)} 条来源），"
             f"手指主体 {np.median(list(fc_mesh.values())) if fc_mesh else float('nan'):.1f} 步（{len(fc_mesh)} 条来源）。")
    # 分辨力判据
    e0, b0 = med["E_v0（原始示教，3.8.1）"]["union"], med["B_v0（E 组轨迹自身，3.8.1）"]["union"]
    res_ok = all(b0[k][0] <= 0.1 * e0[k][0] for k in ("obj_pos_mm", "arm_q"))
    L.append(f"\n- **分辨力判据**（接触并集帧，中位数）：物体位置 B_v0 {b0['obj_pos_mm'][0]:.3g} 对 E_v0 {e0['obj_pos_mm'][0]:.3g} 毫米；"
             f"关节位置 B_v0 {b0['arm_q'][0]:.3g} 对 E_v0 {e0['arm_q'][0]:.3g} rad → {'满足' if res_ok else '**不满足**'} B_v0 ≤ 0.1·E_v0。")
    if not res_ok:
        stop.append("分辨力判据不满足")
    data["resolution_ok"] = res_ok

    L.append("\n## 第 3 步：候选设置的单步检验\n")
    gate = {}
    for name, sub in (("v₁ 关闭 nativeccd", "关闭 nativeccd"), ("v₂ MuJoCo 2.3.7", "MuJoCo 2.3.7")):
        en, bn = f"E_v（原始示教，{name}）", f"B_v（自身轨迹，{name}）"
        if en not in med or bn not in med:
            L.append(f"- {name}：结果不全，没有判定。")
            continue
        ev, bv = med[en], med[bn]
        c1 = all(bv["union"][k][0] <= 0.1 * e0[k][0] for k in ("obj_pos_mm", "arm_q"))
        c2 = ev["union"]["obj_pos_mm"][0] <= 0.5 * e0["obj_pos_mm"][0]
        c3 = ev["union"]["arm_q"][0] <= 0.5 * e0["arm_q"][0]
        per = {sh: (ev[f"union {sh}"]["obj_pos_mm"][0] <= 0.5 * med["E_v0（原始示教，3.8.1）"][f"union {sh}"]["obj_pos_mm"][0] and
                    ev[f"union {sh}"]["arm_q"][0] <= 0.5 * med["E_v0（原始示教，3.8.1）"][f"union {sh}"]["arm_q"][0]) for sh in ("#1", "#7", "#2")}
        c4 = sum(per.values()) >= 2
        gate[name] = c1 and c2 and c3 and c4
        L.append(f"- {name}：(1) B_v ≤ 0.1·E_v0：{c1}（物体 {bv['union']['obj_pos_mm'][0]:.3g} 毫米、关节 {bv['union']['arm_q'][0]:.3g} rad）；"
                 f"(2) 物体位置 E_v {ev['union']['obj_pos_mm'][0]:.3g} ≤ 0.5 × {e0['obj_pos_mm'][0]:.3g}：{c2}；"
                 f"(3) 关节位置 E_v {ev['union']['arm_q'][0]:.3g} ≤ 0.5 × {e0['arm_q'][0]:.3g}：{c3}；"
                 f"(4) 逐条同时满足 (2)(3)：{per} → {c4}。**{'进入第 4 步' if gate[name] else '不进入第 4 步'}**")
        L.append(f"  - 描述：自由空间 物体 {ev['free']['obj_pos_mm'][0]:.3g} 对 {med['E_v0（原始示教，3.8.1）']['free']['obj_pos_mm'][0]:.3g} 毫米、"
                 f"关节 {ev['free']['arm_q'][0]:.3g} 对 {med['E_v0（原始示教，3.8.1）']['free']['arm_q'][0]:.3g} rad；"
                 f"接触建立步 物体 {ev['establish']['obj_pos_mm'][0]:.3g} 对 {med['E_v0（原始示教，3.8.1）']['establish']['obj_pos_mm'][0]:.3g}；"
                 f"已有接触步 物体 {ev['existing']['obj_pos_mm'][0]:.3g} 对 {med['E_v0（原始示教，3.8.1）']['existing']['obj_pos_mm'][0]:.3g} 毫米。")
    data["gate"] = gate
    L.append("\n**逐条（接触并集帧，物体位置 / 关节位置的中位数）**\n")
    L.append("| 指令 | E_v0 | v₁ 关闭 nativeccd | v₂ MuJoCo 2.3.7 |")
    L.append("|---|---|---|---|")
    e0k = med["E_v0（原始示教，3.8.1）"]
    for sh in ("#1", "#7", "#2"):
        cell = lambda n: f"{med[n][f'union {sh}']['obj_pos_mm'][0]:.3g} 毫米 / {med[n][f'union {sh}']['arm_q'][0]:.3g} rad" if n in med else "—"
        L.append(f"| {sh} | {cell('E_v0（原始示教，3.8.1）')} | {cell('E_v（原始示教，v₁ 关闭 nativeccd）')} | {cell('E_v（原始示教，v₂ MuJoCo 2.3.7）')} |")
    L.append("\n**按几何体与阶段（物体位置中位数相对 E_v0 的变化）**：" + "；".join(
        f"{ONESTEP_NAMES[g]} v₁ {100 * (med['E_v（原始示教，v₁ 关闭 nativeccd）'][g]['obj_pos_mm'][0] / e0k[g]['obj_pos_mm'][0] - 1):+.1f}%、"
        f"v₂ {100 * (med['E_v（原始示教，v₂ MuJoCo 2.3.7）'][g]['obj_pos_mm'][0] / e0k[g]['obj_pos_mm'][0] - 1):+.1f}%"
        for g in ("free", "pad", "mesh", "palm", "establish", "existing")
        if "E_v（原始示教，v₁ 关闭 nativeccd）" in med and "E_v（原始示教，v₂ MuJoCo 2.3.7）" in med) + "。")
    L.append("\n**候选设置下 E 组配置的全程重放**（为误差底 B_v 跑的，只作描述，不是第 4 步）\n")
    L.append("| 设置 | 成功 #1 / #7 / #2 | F #1 / #7 / #2 | F 合计 | 达标 |")
    L.append("|---|---|---|---|---|")
    for name, pth in (("3.8.1（P2.6 的 E）", OUT / "p26/group_E.json"), ("关闭 nativeccd", d / "nativeccd_off/group_E.json"),
                      ("MuJoCo 2.3.7", d / "mj237/group_E.json")):
        if not pth.exists():
            continue
        GG = json.load(open(pth))["sources"]
        cnt = {sh: sum(F(x) for x in GG if short(x) == sh) for sh in ("#1", "#7", "#2")}
        L.append(f"| {name} | " + " / ".join(str(sum(x["success"] for x in GG if short(x) == sh)) for sh in cnt) + " | "
                 + " / ".join(f"{cnt[sh]}{'✓' if cnt[sh] >= TH[sh] else ''}" for sh in cnt) + f" | {sum(cnt.values())} | "
                 + ("是" if all(cnt[sh] >= TH[sh] for sh in cnt) else "否") + " |")
    if gate and not any(gate.values()):
        L.append("\n**都不达标 → 跳过第 4 步。结论限定为：本轮测试的候选没有达到预设的改善幅度，H1 尚未得到充分支持。**")
    elif any(gate.values()):
        L.append(f"\n达标的候选（当前测试中与原始数据动力学最一致的候选设置）：{[k for k, v in gate.items() if v]} → 第 4 步。")
    L.append("\n## 判定\n")
    L.append("- " + ("；".join(stop) + " → 停下" if stop else "有效步数与预期相同，分辨力判据满足。"))
    data["stop"] = stop
    write(d, L, data)


def cmd_p26b(args):
    """P2.6 第二轮：--group EG / FG（3.8.1，第 1 步）；--group E/D/F --sim nativeccd_off|current（第 3、4 步的候选设置）；
    --onestep <名字>（第 2、3 步的单步检验）；--report。"""
    if args.report:
        return p26b_report(args)
    if args.onestep:
        return p26b_onestep(args)
    sim = {"nativeccd_off": {"nativeccd": False}, "current": None}[args.sim]
    sub = "v0" if args.sim == "current" else args.sim
    import mujoco
    if mujoco.__version__ != "3.8.1":
        sub = f"mj{mujoco.__version__.replace('.', '')}"
    return run_group(args.group, OUT / "p26b" / sub, args.force, trace=True, sim_opts=sim)


# ======================================================================
# P2.6 最后一轮：截段重放（C）、热启动的单因素对照、D+G、微扰确认
# ======================================================================
I1, I7, I2 = "put the bowl on the stove", "put the cream cheese in the bowl", "put the wine bottle on top of the cabinet"
C1_DRIFT_FG = ("demo_5", "demo_6", "demo_23", "demo_29", "demo_30", "demo_31", "demo_38", "demo_39", "demo_40", "demo_41", "demo_47")
C1_FAITH_FG = ("demo_0", "demo_8", "demo_15", "demo_24", "demo_26", "demo_27", "demo_37", "demo_44", "demo_48")
C1_CONTROL = ("demo_17", "demo_18", "demo_22", "demo_3", "demo_36")
C2_SRC = ("demo_12", "demo_19", "demo_28", "demo_35")
C7_SRC = ("demo_4", "demo_29", "demo_42")
WARM_SRC = ("demo_23", "demo_30", "demo_18")
TH80 = {"#1": 39, "#7": 35, "#2": 36}


def faithful_row(x):
    from cerebel.demogen import fidelity as Fd
    return bool(Fd.faithful(x["success"], x["D"]["15"][0], x["D"]["15"][1], x["D_orig"]["15"][0], x["D_orig"]["15"][1]))


def p26c_check_lists():
    """核对任务给出的来源清单：P2.6-B 的 20 条漂移来源 = FG 下仍漂移的 11 条 + FG 下已忠实的 9 条；5 条对照在 FG 下都忠实。"""
    dv = json.load(open(OUT / "p26/results.json"))["divergence"]
    drift = {x["demo"] for x in dv if not x["control"]}
    ctrl = {x["demo"] for x in dv if x["control"]}
    fg = {x["demo"]: x for x in json.load(open(OUT / "p26b/v0/group_FG.json"))["sources"] if x["text"] == I1}
    bad = {d for d in drift if not faithful_row(fg[d])}
    assert drift == set(C1_DRIFT_FG) | set(C1_FAITH_FG) and bad == set(C1_DRIFT_FG), "来源清单与 P2.6-B / FG 的记录不同"
    assert ctrl == set(C1_CONTROL) and all(faithful_row(fg[d]) for d in C1_CONTROL), "对照来源与记录不同"
    return fg


def p26c_specs(by):
    """截段重放的 (指令, 示教, 起点名, 起点步)。"""
    out = []
    for text, demos, starts in ((I1, C1_DRIFT_FG + C1_FAITH_FG + C1_CONTROL, ("t_c-5", "t_c", "t_lift")),
                                (I2, C2_SRC, ("t_c-5", "t_c", "t_lift")), (I7, C7_SRC, ("t_r-5",))):
        for dm in demos:
            s = by[(text, dm)]
            t = {"t_c-5": s["t_c"] - 5, "t_c": s["t_c"], "t_lift": s["t_lift"], "t_r-5": s["t_r"] - 5}
            out += [(text, dm, nm, int(t[nm])) for nm in starts]
    return out


def p26c_seg(args):
    """第 1 步：P2.6-C 截段重放（3.8.1 默认设置，EefTarget 绝对目标，不保持）。起点 s_t 取原始 HDF5 的状态；
    Replayer.setup_mid：设扁平状态并 forward → update(force=True) → 夹爪 current_action = 命令历史积分 → qacc_warmstart = 0。
    重放第 j 步 ↔ 源帧 t + j；D 在源帧 [t_lift, t_lift + 15) 上算（起点在 t_lift 之后的 #7 不算 D、F，只评价释放与终态）。"""
    from cerebel.actions import quat_to_mat
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.onestep import gripper_accumulate
    from cerebel.demogen.replay import Replayer, grasp_frames, step_rows
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS, TCP_OFFSET_QUAT

    d = OUT / "p26c"
    tdir = d / "traces" / "seg"
    tdir.mkdir(parents=True, exist_ok=True)
    path = d / "seg.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    p26c_check_lists()
    srcs, _ = load_candidates()
    by = {(s["text"], s["demo"]): s for s in srcs}
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    C = quat_to_mat(TCP_OFFSET_QUAT)
    rows, rp, cur = [], None, None
    specs = p26c_specs(by)
    for n, (text, dm, name, t0) in enumerate(specs):
        s = by[(text, dm)]
        if s["task"] != cur:
            if rp:
                rp.close()
            rp, cur = Replayer(task_id_by_name(s["task"]), control="absolute"), s["task"]
        goal, T, i_obj = goal_of[text], s["T"], OBJECTS.index(s["obj"])
        states, mf = source_raw(s["task"], dm)
        acts = source_actions(s["task"], dm)
        g0 = gripper_accumulate(acts, t0)
        rp.setup_mid(states[t0], rp.scene.demo_fixture_placement(mf), g0)
        cmds = commands_from_labels(s["labels"], np.zeros((T, 2)))[0]
        assert np.array_equal(cmds[:, -1], acts[:T, 6]), "命令的夹爪维应当就是原始动作的夹爪维"
        run = rp.run(cmds[t0:])
        success = bool(rp.check(goal))
        rec = run["rec"]
        r_, _ = step_rows(rec, run["step0"], T - t0)
        p_eo, R_eo = grasp_frames(rec, r_, s["obj"])
        tcp0 = rec["tcp_pos"][r_]
        err = np.linalg.norm(tcp0 - s["eef"][t0:T], axis=1)
        ext = source_extracted(s["task"], dm)
        po, Ro = Fd.orig_grasp_frames(ext["eef_pos"][:T], ext["eef_quat"][:T], ext["obj_pos"][:T, i_obj], ext["obj_quat"][:T, i_obj], C)
        Do = Fd.drift(po, Ro, s["t_lift"], 15)
        row = {"task": s["task"], "demo": dm, "text": text, "start": name, "t0": t0, "T": T, "t_c": s["t_c"], "t_lift": s["t_lift"],
               "t_r": s["t_r"], "gripper0": g0.tolist(), "gripper_init_assumed": bool(t0 < 8), "success": success,
               "dev0": float(err[0]), "dev_max": float(err.max()), "D_orig": list(Do), "D": None, "F": None, "stable": None}
        if t0 <= s["t_lift"]:
            D = Fd.drift(p_eo, R_eo, s["t_lift"] - t0, 15)
            row["D"] = list(D)
            row["stable"] = bool(D[0] <= Do[0] + Fd.DELTA_P and D[1] <= Do[1] + Fd.DELTA_R)
            row["F"] = bool(Fd.faithful(success, D[0], D[1], Do[0], Do[1]))
        if text == I7:                                              # 释放过程：搬运中掉落 / 进碗后又掉出 / 放到碗外 / 成功
            j_r = s["t_r"] - t0
            rel = np.linalg.norm(p_eo[:j_r] - p_eo[0], axis=1)
            ever = False
            for j in range(j_r, len(run["flats"])):
                rp.scene.set_state(run["flats"][j])
                if rp.check(goal):
                    ever = True
                    break
            row["release"] = ("成功" if success else "搬运中掉落" if rel.max() > 0.03 else "进碗后又掉出" if ever else "放到碗外")
            row["carry_rel_max"] = float(rel.max())
        np.savez_compressed(tdir / f"{s['task']}__{dm}__{name}.npz", flats=run["flats"], p_eo=p_eo, R_eo=R_eo, tcp=tcp0,
                            obj_pos=rec["obj_pos"][r_, i_obj], cmds=cmds[t0:])
        rows.append(row)
        dtxt = f"D_p {1000 * row['D'][0]:.2f}（原始 {1000 * Do[0]:.2f}）毫米，D_R {np.degrees(row['D'][1]):.2f} 度，F {row['F']}" if row["D"] else row.get("release")
        print(f"[C {n + 1}/{len(specs)}] {SHORT[text]} {dm} 从 {name}（第 {t0} 步）：成功 {success}，起点偏差 {1000 * err[0]:.3f} 毫米，{dtxt}", flush=True)
    rp.close()
    path.write_text(json.dumps({"rows": rows}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


def p26c_warm(args):
    """第 1 步之二：热启动（qacc_warmstart）的单因素对照。#1 demo_23、demo_30、对照 demo_18 的 FG 自身轨迹上，在首次闭合（t_c）
    和离桌（t_lift）那一步执行之前取完整快照（Replayer.full_snapshot）；先验证"从完整快照恢复、继续 FG 的命令"逐位复现不中断的
    轨迹（≤ 1e-12），不能就停下；再只把 qacc_warmstart 清零，其余相同。恢复前先按 FG 的流程重建同一条来源的场景（设施摆放相同）。"""
    from cerebel.actions import rot_angle
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.replay import Replayer, grasp_frames, step_rows
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS

    d = OUT / "p26c"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "warm.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    fg = p26c_check_lists()
    if not faithful_row(fg["demo_18"]):
        raise SystemExit("demo_18 在 FG 下不忠实，按约定停下")
    srcs, _ = load_candidates()
    by = {(s["text"], s["demo"]): s for s in srcs}
    goal = next(x["goal"] for x in instruction_specs() if x["text"] == I1)
    out = []
    rp = Replayer(task_id_by_name(by[(I1, WARM_SRC[0])]["task"]), control="absolute")
    for dm in WARM_SRC:
        s = by[(I1, dm)]
        T, tc, tl, i_obj = s["T"], s["t_c"], s["t_lift"], OBJECTS.index(s["obj"])
        cmds = commands_from_labels(s["labels"], np.zeros((T, 2)))[0]
        Do = fg[dm]["D_orig"]["15"]

        def series(run, n):
            rec = run["rec"]
            r_, _ = step_rows(rec, run["step0"], n)
            p_eo, R_eo = grasp_frames(rec, r_, s["obj"])
            return p_eo, R_eo, rec["obj_pos"][r_, i_obj], rec["obj_quat"][r_, i_obj]

        setup_source(rp, s, goal, (0.0, 0.0), sync=True, settle=0, gripper_open=True)
        base = rp.run(cmds, snap_at=(tc, tl))
        b_succ = bool(rp.check(goal))
        bp, bR, bo, bq = series(base, T)
        bD = Fd.drift(bp, bR, tl, 15)
        ztr = np.load(OUT / f"p26b/v0/traces/FG/{s['task']}__{dm}.npz")
        rep = {"flats_equal_FG_trace": bool(np.array_equal(base["flats"], ztr["flats"])),
               "D_equal_FG": bool(list(bD) == list(fg[dm]["D"]["15"])), "success_equal_FG": b_succ == fg[dm]["success"]}
        row = {"demo": dm, "T": T, "t_c": tc, "t_lift": tl, "D_orig": list(Do), "base": {"D": list(bD), "success": b_succ,
               "F": bool(Fd.faithful(b_succ, *bD, *Do))}, "base_reproduces_FG": rep, "snaps": {}, "restored": {}}
        for t0 in (tc, tl):
            sn = base["snaps"][t0]
            row["snaps"][str(t0)] = {"qacc_warmstart_norm": float(np.linalg.norm(sn["qacc_warmstart"])),
                                     "qacc_warmstart_max": float(np.abs(sn["qacc_warmstart"]).max()), "gripper": sn["gripper"].tolist(),
                                     "controller_keys": sorted(sn["controller"])}
            for variant in ("full", "zero_warmstart"):
                if variant == "zero_warmstart" and not row["restored"][f"{t0}/full"]["reproduces"]:
                    row["restored"][f"{t0}/{variant}"] = None
                    continue
                setup_source(rp, s, goal, (0.0, 0.0), sync=True, settle=0, gripper_open=True)
                rp.restore_snapshot(sn, warmstart=(variant == "full"))
                r = rp.run(cmds[t0:])
                succ = bool(rp.check(goal))
                diff = np.abs(r["flats"] - base["flats"][t0:]).max(axis=1)
                p, R, o, q = series(r, T - t0)
                D = Fd.drift(p, R, tl - t0, 15)
                first = lambda m: (int(np.argmax(m)) + t0) if m.any() else None
                d_o = np.linalg.norm(o - bo[t0:], axis=1)
                d_rel = np.linalg.norm(p - bp[t0:], axis=1)
                d_relR = np.array([rot_angle(R[j], bR[t0 + j]) for j in range(len(R))])
                res = {"max_abs_diff": float(diff.max()), "reproduces": bool(diff.max() <= 1e-12),
                       "first_diff_gt0": first(diff > 0), "first_diff_gt1e-12": first(diff > 1e-12), "first_diff_gt1e-6": first(diff > 1e-6),
                       "first_obj_pos_gt2mm": first(d_o > DIV_TH["obj_pos"]), "first_rel_pos_gt2mm": first(d_rel > DIV_TH["rel_pos"]),
                       "first_rel_rot_gt2deg": first(d_relR > DIV_TH["rel_rot"]),
                       "max_obj_pos_diff_mm": float(1000 * d_o.max()), "D": list(D), "success": succ, "F": bool(Fd.faithful(succ, *D, *Do))}
                row["restored"][f"{t0}/{variant}"] = res
                print(f"[热启动 {dm}] 从第 {t0} 步恢复（{variant}）：最大差 {res['max_abs_diff']:.3g}，D_p {1000 * D[0]:.2f}（不中断 {1000 * bD[0]:.2f}）毫米，"
                      f"D_R {np.degrees(D[1]):.2f}（{np.degrees(bD[1]):.2f}）度，成功 {succ}，F {res['F']}", flush=True)
                if variant == "full" and not res["reproduces"]:
                    print(f"  !! 从完整快照恢复没有复现不中断的轨迹（最大差 {res['max_abs_diff']:.3g}），按约定停下，不做清零对照", flush=True)
        out.append(row)
        print(f"[热启动 {dm}] 不中断的 FG 与 P2.6 第二轮的 FG 记录：{rep}", flush=True)
    rp.close()
    path.write_text(json.dumps({"rows": out}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


def p26c_report(args):
    """P2.6 最后一轮的报告：截段重放、热启动对照、D+G 对 D、微扰确认（D+G 没有三条同时过线时跳过）、出口核对与预测对照。"""
    from cerebel.demogen.replay import Replayer
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.evaluation.follow import mcnemar_exact

    d = out_dir("p26c", args.force)
    L = ["# 示教生成 v2 · P2.6 最后一轮：截段重放、热启动、D+G\n",
         "设计、实现细节与预测见 CLAUDE.md\"P2.6 最后一轮\"（开跑前提交）。3.8.1 默认设置。\n"]
    data = {}
    seg = json.load(open(d / "seg.json"))["rows"]
    warm = json.load(open(d / "warm.json"))["rows"]
    fg = p26c_check_lists()
    mm = lambda x: 1000 * x
    deg = np.degrees

    # ---------------- 第 1 步：截段重放 ----------------
    L.append("## 第 1 步：P2.6-C 截段重放（EefTarget 绝对目标，不保持；起点 = 原始 HDF5 的 s_t，夹爪累积量按命令历史积分，qacc_warmstart = 0）\n")
    L.append(f"- 来源清单核对通过（P2.6-B 的 20 条漂移来源 = FG 下仍漂移的 11 条 + FG 下已忠实的 9 条；5 条对照在 FG 下都忠实）。"
             f"起点 < 8 的 {sum(r['gripper_init_assumed'] for r in seg)} 次；起点处 TCP 与源示教的偏差最大 {mm(max(r['dev0'] for r in seg)):.2g} 毫米。")
    by1 = {(r["demo"], r["start"]): r for r in seg if r["text"] == I1}
    starts = ("t_c-5", "t_c", "t_lift")
    strata = (("FG 下仍漂移（恢复数）", C1_DRIFT_FG, True), ("FG 下已忠实（退化数）", C1_FAITH_FG, False), ("正常对照（忠实数）", C1_CONTROL, None))
    short_name = {"FG 下仍漂移（恢复数）": "FG 漂移", "FG 下已忠实（退化数）": "FG 忠实", "正常对照（忠实数）": "对照"}
    L.append("\n**#1 分层**（每格：按 F 计；括号里是稳定性超限的来源数）\n")
    L.append("| 分层 | 来源数 | 从 t_c − 5 | 从 t_c | 从 t_lift |")
    L.append("|---|---|---|---|---|")
    strat_out = {}
    for name, ds, kind in strata:
        cells = []
        for st in starts:
            f = sum(by1[(dm, st)]["F"] for dm in ds)
            uns = sum(not by1[(dm, st)]["stable"] for dm in ds)
            n_ = f if kind in (True, None) else len(ds) - f
            cells.append(f"{n_}/{len(ds)}（{uns}）")
            strat_out.setdefault(name, {})[st] = {"count": n_, "unstable": uns}
        L.append(f"| {name} | {len(ds)} | " + " | ".join(cells) + " |")
    data["strata"] = strat_out
    L.append("\n**#1 逐来源**（D_p 毫米 / D_R 度，S = 终态成功，F = 忠实；FG = 第二轮的 FG 全程重放）\n")
    L.append("| 来源 | 分层 | 原始 D_p / D_R | FG | 从 t_c − 5 | 从 t_c | 从 t_lift | 模式 |")
    L.append("|---|---|---|---|---|---|---|---|")
    pat = {}
    for name, ds, _ in strata:
        for dm in ds:
            x = fg[dm]
            r = [by1[(dm, st)] for st in starts]
            if name.startswith("正常"):
                p_ = "对照"
            elif r[0]["stable"]:
                p_ = "从 t_c − 5 出发就正常"
            elif not r[2]["stable"]:
                p_ = "从 t_lift 出发仍滑"
            elif not r[1]["stable"]:
                p_ = "从 t_c 出发仍滑、从 t_lift 出发正常"
            else:
                p_ = "从 t_c − 5 出发仍滑、从 t_c 出发正常（未预设）"
            pat[dm] = p_
            cell = lambda q: f"{mm(q['D'][0]):.1f} / {deg(q['D'][1]):.1f} {'S' if q['success'] else '✗'}{'F' if q['F'] else ''}"
            L.append(f"| {dm} | {short_name[name]} | {mm(x['D_orig']['15'][0]):.1f} / {deg(x['D_orig']['15'][1]):.1f} | "
                     f"{mm(x['D']['15'][0]):.1f} / {deg(x['D']['15'][1]):.1f} {'F' if faithful_row(x) else ''} | "
                     + " | ".join(cell(q) for q in r) + f" | {p_} |")
    data["pattern"] = pat
    cnt = {}
    for dm in C1_DRIFT_FG + C1_FAITH_FG:
        cnt[pat[dm]] = cnt.get(pat[dm], []) + [dm]
    L.append("\n**判读（只作诊断；按稳定性，20 条漂移来源）**：" + "；".join(f"{k} {len(v)}（{'、'.join(v)}）" for k, v in cnt.items()) + "。")
    dd = [abs(by1[(dm, "t_c-5")]["D"][0] - fg[dm]["D"]["15"][0]) for dm in C1_DRIFT_FG + C1_FAITH_FG + C1_CONTROL]
    L.append(f"- 从 t_c − 5 出发的 D_p 与 FG 全程重放的 D_p 之差：中位 {mm(np.median(dd)):.3f}、最大 {mm(max(dd)):.2f} 毫米（25 条）。")
    lift20 = [dm for dm in C1_DRIFT_FG + C1_FAITH_FG if not by1[(dm, "t_lift")]["stable"]]
    L.append(f"- 从 t_lift 出发稳定性仍超限：{len(lift20)}/20（{'、'.join(lift20)}）。")
    L.append("\n**#2**（FG 全程重放里这 4 条都终态失败）\n")
    L.append("| 来源 | 从 t_c − 5 | 从 t_c | 从 t_lift |")
    L.append("|---|---|---|---|")
    by2 = {(r["demo"], r["start"]): r for r in seg if r["text"] == I2}
    for dm in C2_SRC:
        L.append(f"| {dm} | " + " | ".join(f"{mm(q['D'][0]):.1f} / {deg(q['D'][1]):.1f} {'S' if q['success'] else '✗'}{'F' if q['F'] else ''}"
                                         for q in (by2[(dm, st)] for st in starts)) + " |")
    data["c2"] = {f"{dm}/{st}": by2[(dm, st)] for dm in C2_SRC for st in starts}
    rise = {st: [] for st in starts}
    for dm in C2_SRC:
        for st in starts:
            z = np.load(d / "traces/seg" / f"{by2[(dm, st)]['task']}__{dm}__{st}.npz")["obj_pos"][:, 2]
            rise[st].append((z.max() - z[0], z[-1] - z[0]))
    L.append("\n- 酒瓶高度（相对起点）：" + "；".join(f"从 {st} 最大升高 {mm(min(a for a, _ in v)):.1f}~{mm(max(a for a, _ in v)):.1f} 毫米、结束时 "
                                                  f"{mm(min(b for _, b in v)):.1f}~{mm(max(b for _, b in v)):.1f} 毫米" for st, v in rise.items())
             + "。从 t_c − 5、t_c 出发酒瓶没有被带走（D_p 156~201 毫米：物体没有跟着 TCP 走；结束时比起点高约 23 毫米，推测是被碰倒躺在桌上，没有逐帧看）。")
    # #7：截段重放与 FG 全程重放的释放分类（FG 用第二轮的轨迹，规则相同）
    goal7 = next(x["goal"] for x in instruction_specs() if x["text"] == I7)
    srcs, _ = load_candidates()
    by = {(s["text"], s["demo"]): s for s in srcs}
    rp = Replayer(task_id_by_name(by[(I7, C7_SRC[0])]["task"]))
    fg7 = {x["demo"]: x for x in json.load(open(OUT / "p26b/v0/group_FG.json"))["sources"] if x["text"] == I7}
    L.append("\n**#7**（起点 t_r − 5；只评价释放过程和终态）\n")
    L.append("| 来源 | 截段：终态 / 释放 | 起点到 t_r 物体在 TCP 系下的最大位移 | FG 全程：终态 / 释放 |")
    L.append("|---|---|---|---|")
    c7 = {}
    for dm in C7_SRC:
        r = next(q for q in seg if q["text"] == I7 and q["demo"] == dm)
        s = by[(I7, dm)]
        z = np.load(OUT / f"p26b/v0/traces/FG/{s['task']}__{dm}.npz")
        if fg7[dm]["success"]:
            cf = "成功"
        else:
            _, mf = source_raw(s["task"], dm)
            rp.scene.use_demo_fixtures(mf)
            ever = False
            for t in range(s["t_r"], len(z["flats"])):
                rp.scene.set_state(z["flats"][t])
                if rp.check(goal7):
                    ever = True
                    break
            cf = "进碗后又掉出" if ever else "放到碗外"
        c7[dm] = {"seg": r["release"], "fg": cf}
        L.append(f"| {dm} | {'成功' if r['success'] else '失败'} / {r['release']} | {mm(r['carry_rel_max']):.2f} 毫米 | "
                 f"{'成功' if fg7[dm]['success'] else '失败'} / {cf} |")
    rp.close()
    data["c7"] = c7

    # ---------------- 第 1 步之二：热启动 ----------------
    L.append("\n## 第 1 步之二：热启动（qacc_warmstart）的单因素对照（FG 自身轨迹上的完整快照）\n")
    L.append("| 来源 | 快照 | 不中断的 FG 与第二轮逐位相同 | 完整快照恢复：最大差 | 清零：最大差 | 清零：第一次差 > 0 / > 1e-12 / > 1e-6 的步 | "
             "D_p（不中断 → 清零，毫米） | D_R（度） | F（不中断 → 清零） |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    wout = []
    for w in warm:
        rep = w["base_reproduces_FG"]
        for t0, nm in ((w["t_c"], "t_c"), (w["t_lift"], "t_lift")):
            f_, z_ = w["restored"][f"{t0}/full"], w["restored"][f"{t0}/zero_warmstart"]
            ok = all(rep.values())
            L.append(f"| {w['demo']} | {nm}（第 {t0} 步） | {'是' if ok else '否'} | {f_['max_abs_diff']:.3g} | {z_['max_abs_diff']:.3g} | "
                     f"{z_['first_diff_gt0']} / {z_['first_diff_gt1e-12']} / {z_['first_diff_gt1e-6']} | "
                     f"{mm(w['base']['D'][0]):.3f} → {mm(z_['D'][0]):.3f} | {deg(w['base']['D'][1]):.3f} → {deg(z_['D'][1]):.3f} | "
                     f"{w['base']['F']} → {z_['F']} |")
            wout.append({"demo": w["demo"], "at": nm, "dDp_mm": abs(mm(z_["D"][0] - w["base"]["D"][0])), "F_same": w["base"]["F"] == z_["F"],
                         "full_reproduces": f_["reproduces"], "zero_max_diff": z_["max_abs_diff"],
                         "zero_first_obj_2mm": z_["first_obj_pos_gt2mm"], "zero_first_rel_2mm": z_["first_rel_pos_gt2mm"]})
    data["warm"] = wout
    L.append(f"\n- 物体位置、TCP 系下的物体位姿第一次差 > 2 毫米 / 2° 的步：清零的 6 次对照里都没有出现"
             f"（{sum(x['zero_first_obj_2mm'] is None and x['zero_first_rel_2mm'] is None for x in wout)}/6）。"
             f"|ΔD_p| 最大 {max(x['dDp_mm'] for x in wout):.2g} 毫米，F 相同 {sum(x['F_same'] for x in wout)}/6。")
    L.append("- 快照里的 qacc_warmstart 范数：" + "，".join(f"{w['demo']} " + " / ".join(f"{v['qacc_warmstart_norm']:.3g}" for v in w["snaps"].values())
                                                       for w in warm) + "（t_c / t_lift）。")

    # ---------------- 第 2 步：D+G ----------------
    L.append("\n## 第 2 步：D+G 全量零偏移重放（D = 绝对目标、完全同步、保持 10 步；G 在同步之后、保持之前）\n")
    Kd = {(x["task"], x["demo"]): x for x in json.load(open(OUT / "p26/group_D.json"))["sources"]}
    Kg = {(x["task"], x["demo"]): x for x in json.load(open(d / "group_DG.json"))["sources"]}
    assert set(Kd) == set(Kg)
    L.append("| 组 | 成功 #1 / #7 / #2 | F #1 / #7 / #2 | F 合计 | 终态失败 / 成功但漂移超限（#1、#7、#2） | 过线 | 第 0 步偏差中位（毫米） |")
    L.append("|---|---|---|---|---|---|---|")
    summ = {}
    for g, K in (("D", Kd), ("D+G", Kg)):
        sh = lambda x: SHORT[x["text"]]
        cntF = {k: sum(faithful_row(x) for x in K.values() if sh(x) == k) for k in ("#1", "#7", "#2")}
        cntS = {k: sum(x["success"] for x in K.values() if sh(x) == k) for k in ("#1", "#7", "#2")}
        split = "、".join(f"{sum(not x['success'] for x in K.values() if sh(x) == k)}/{sum(x['success'] and not faithful_row(x) for x in K.values() if sh(x) == k)}"
                         for k in ("#1", "#7", "#2"))
        ok = all(cntF[k] >= TH80[k] for k in cntF)
        summ[g] = {"F": cntF, "success": cntS, "pass": ok}
        L.append(f"| {g} | " + " / ".join(str(cntS[k]) for k in cntS) + " | " + " / ".join(f"{cntF[k]}{'✓' if cntF[k] >= TH80[k] else ''}" for k in cntF)
                 + f" | {sum(cntF.values())} | {split} | {'是' if ok else '否'} | {mm(np.median([x['dev0'] for x in K.values()])):.3f} |")
    imp, dgr = [], []
    for k in Kd:
        a, b = Kd[k], Kg[k]
        fa, fb = faithful_row(a), faithful_row(b)
        if fa != fb:
            kind = "终态" if a["success"] != b["success"] else "稳定性"
            (imp if fb else dgr).append(f"{SHORT[a['text']]} {k[1]}（{kind}；D_p {mm(a['D']['15'][0]):.1f} → {mm(b['D']['15'][0]):.1f} 毫米，"
                                        f"D_R {deg(a['D']['15'][1]):.1f} → {deg(b['D']['15'][1]):.1f} 度）")
    p = mcnemar_exact(len(dgr), len(imp))
    L.append(f"\n**D → D+G**：改善 {len(imp)}、退化 {len(dgr)}，McNemar p = {p:.3g}；终态翻转 {sum('终态' in x for x in imp + dgr)}、"
             f"稳定性翻转 {sum('稳定性' in x for x in imp + dgr)}。")
    if imp:
        L.append("- 改善：" + "；".join(imp))
    if dgr:
        L.append("- 退化：" + "；".join(dgr))
    data["step2"] = {"summary": summ, "improved": imp, "degraded": dgr, "p": p}
    passed = summ["D+G"]["pass"]

    # ---------------- 第 3 步 ----------------
    L.append("\n## 第 3 步：微扰确认\n")
    if not passed:
        L.append("D+G 没有三条同时过线（#1 " + f"{summ['D+G']['F']['#1']}/48 < 39" + "），按约定跳过。")
    data["step3"] = None if not passed else "未实现"

    # ---------------- 第 4 步：出口与预测 ----------------
    def any_pass():
        out = {}
        for g, path in (("A", OUT / "p26/group_A.json"), ("B", OUT / "p26/group_B.json"), ("C", OUT / "p26/group_C.json"),
                        ("D", OUT / "p26/group_D.json"), ("E", OUT / "p26/group_E.json"), ("F", OUT / "p26/group_F.json"),
                        ("EG", OUT / "p26b/v0/group_EG.json"), ("FG", OUT / "p26b/v0/group_FG.json"), ("D+G", d / "group_DG.json")):
            rows = json.load(open(path))["sources"]
            out[g] = {k: sum(faithful_row(x) for x in rows if SHORT[x["text"]] == k) for k in ("#1", "#7", "#2")}
        return out
    allg = any_pass()
    data["configs"] = allg
    L.append("\n## 第 4 步：出口核对\n")
    L.append("3.8.1 默认设置下测过的统一配置（F #1 / #7 / #2，合格线 39 / 35 / 36）：" + "；".join(
        f"{g} {v['#1']}/{v['#7']}/{v['#2']}" for g, v in allg.items()) + "。")
    n_ok = [g for g, v in allg.items() if all(v[k] >= TH80[k] for k in v)]
    L.append(f"\n- **出口 A**：{'满足（' + '、'.join(n_ok) + '）' if n_ok else '不满足'}——(i) 零偏移合格线没有一个统一配置满足"
             f"{'' if not n_ok else '（见上）'}；(ii) 来源稳健性没有测（第 3 步按约定跳过）。")
    zero_ok = all(x["dDp_mm"] < 1 and x["F_same"] for x in wout)
    L.append("- **出口 B**（逐条）：")
    L.append("  - (a) P2.6-A、B、C、H1、H2 都已完成（C 本轮完成）；录制时的 robosuite / MuJoCo 版本仍是未知 → 满足。")
    L.append("  - (b) 有证据提示异常的隐藏状态或初始化因素都做过单因素对照：完全同步（A→C、B→D）、额外保持（C→E、D→F）、"
             "夹爪累积量（E→E+G、F→F+G、D→D+G）、qacc_warmstart（本轮，" + ("对后续轨迹的影响 ≤ " + f"{max(x['zero_max_diff'] for x in wout):.2g}" if zero_ok else "有影响") +
             "）；仿真设置（nativeccd、2.3.7）做过单步检验。OSC 的 initial_joint 只有一种取值，没有异常证据 → 满足（待审阅确认）。")
    L.append("  - (c) G 物理上合理，已纳入候选配置；兼容修复的组合效果已验证（D+G、E+G、F+G）。版本候选按决定不采用 → 满足。")
    L.append(f"  - (d)（修订版）没有一个统一配置同时满足零偏移合格线和来源稳健性条件：没有配置满足零偏移合格线 → {'满足' if not n_ok else '不满足'}。")
    L.append("  - (e) 没有已有明确证据支持、尚未处理的实现错误：截段起点与完整快照的恢复都核对过（完整快照逐位复现；截段起点处 TCP 与源示教的偏差 < 1e-4 毫米）"
             " → 满足（待审阅确认；从原始离桌状态出发会让 FG 下忠实的 2 条来源退化，这是原始状态在 3.8.1 下的行为，不是已知的实现错误）。")
    data["exitA"] = bool(n_ok)
    L.append("\n按逐条核对，出口 B 的 (a)~(e) 都满足，其中 (b)、(e) 有判断成分，待审阅确认。结论只写到\"在当前诊断范围内仍存在未消除的重放失真\"，"
             "不声称失真在物理上不可修复。出口 B 允许的是采用替代验收的有限规模 P4；按任务要求没有启动，用哪个统一配置待审阅。")

    L.append("\n## 预测对照\n")
    lift_bad = [dm for dm in ("demo_23", "demo_30") if not by1[(dm, "t_lift")]["stable"]]
    impr = [dm for dm in ("demo_23", "demo_30") if by1[(dm, "t_lift")]["D"][0] < 0.5 * fg[dm]["D"]["15"][0]]
    nF = {g: sum(faithful_row(x) for x in K.values()) for g, K in (("D", Kd), ("D+G", Kg))}
    lift_vs_fg = "、".join(f"{dm} 从离桌 {mm(by1[(dm, 't_lift')]['D'][0]):.1f} 对 FG {mm(fg[dm]['D']['15'][0]):.1f} 毫米" for dm in ("demo_23", "demo_30"))
    pred = {"warm": zero_ok, "dg_pass": passed, "lift_23_30_still": bool(lift_bad), "lift_half": len(lift20) >= 11,
            "dg_vs_d_le2": abs(nF["D+G"] - nF["D"]) <= 2, "lift_23_30_improve": bool(impr)}
    yn = lambda b: "成立" if b else "不成立"
    L.append(f"- Claude：清零热启动后三条来源的漂移变化都 < 1 毫米、忠实度不变（6 个对照）——{yn(pred['warm'])}；D+G 三条同时过线——{yn(pred['dg_pass'])}；"
             f"从离桌出发 demo_23、30 至少一条仍超过忠实度门槛——{yn(pred['lift_23_30_still'])}（{'、'.join(lift_bad) or '无'}）；"
             f"20 条漂移来源里从离桌出发仍超限的占一半以上——{yn(pred['lift_half'])}（{len(lift20)}/20）。")
    L.append(f"- Astra：清零热启动——{yn(pred['warm'])}；D+G 三条同时过线——{yn(pred['dg_pass'])}；D+G 与 D 的忠实来源总数相差不超过 2——"
             f"{yn(pred['dg_vs_d_le2'])}（{nF['D']} 对 {nF['D+G']}）；从离桌出发 demo_23、30 至少一条明显改善——{yn(pred['lift_23_30_improve'])}"
             f"（{lift_vs_fg}）。")
    data["predictions"] = pred
    write(d, L, data)


def cmd_p26c(args):
    """P2.6 最后一轮：--seg（截段重放）、--warm（热启动对照）、--group DG（D+G 全量）、--report。"""
    if args.report:
        return p26c_report(args)
    if args.seg:
        return p26c_seg(args)
    if args.warm:
        return p26c_warm(args)
    assert args.group == "DG", "p26c 要给 --seg、--warm、--group DG 或 --report"
    return run_group("DG", OUT / "p26c", args.force, trace=True)


# ======================================================================
# P4：采用出口 B 替代验收的有限规模试生成（300 次尝试，只作诊断）
# ======================================================================
P4_EXPECT = {I1: (29, 24, 12, 14, 38), I7: (34, 23, 28, 43, 29), I2: (35, 40, 13, 44, 25)}
P4_UNFAITHFUL = {(I1, "demo_29"), (I1, "demo_38"), (I7, "demo_23"), (I7, "demo_29"), (I2, "demo_35")}
P4_RADII = (0.02, 0.04, 0.05, 0.06, 0.07)
P4_DIRS = (("+x", (1.0, 0.0)), ("-x", (-1.0, 0.0)), ("+y", (0.0, 1.0)), ("-y", (0.0, -1.0)))
P4_PHASES = ("settle", "replay", "W1", "W2")
PEN_MARGIN = 0.001                                                  # 穿透：相对零偏移的余量（米）
PEN_CAP = 0.005                                                     # 只报告：加 5 毫米绝对上限
FIXTURE_NAMES = ("wooden_cabinet_1", "flat_stove_1", "wine_rack_1")
REASON_ORDER = ("挪动无效", "窗口放不下", "终态失败", "非目标物体位移", "接触违规", "抓取漂移", "穿透")


def train_split():
    """当前划分（与训练相同：n_val_demos = 2、split_seed = 42）→ (训练片段, 验证片段, 指令表, 配置)。"""
    from cerebel.config import Config
    from cerebel.data.libero_goal import load_segments, split_by_demo
    cfg = Config()
    segs, instructions, _ = load_segments(cfg)
    train, val = split_by_demo(segs, 2, 42)
    return train, val, instructions, cfg


def p4_sources():
    """来源抽样：三条指令按 #1、#7、#2 的顺序，候选来源按 demo 编号升序，共用 default_rng(0) 依次无放回各抽 5 条。
    与预期不同、或来源不在训练示教里就报错。"""
    srcs, _ = load_candidates()
    rng = np.random.default_rng(0)
    out = []
    for text in (I1, I7, I2):
        lst = sorted([s for s in srcs if s["text"] == text], key=lambda s: int(s["demo"][5:]))
        chosen = [lst[i] for i in rng.choice(len(lst), 5, replace=False)]
        got = tuple(int(s["demo"][5:]) for s in chosen)
        if got != P4_EXPECT[text]:
            raise SystemExit(f"{SHORT[text]} 抽到的来源 {got} 与预期 {P4_EXPECT[text]} 不同，停下")
        out += chosen
    train, val, _, _ = train_split()
    tr = {(s["task"], s["demo"]) for s in train}
    va = {(s["task"], s["demo"]) for s in val}
    for s in out:
        if (s["task"], s["demo"]) not in tr or (s["task"], s["demo"]) in va:
            raise SystemExit(f"来源 {s['task']} {s['demo']} 不是训练示教")
    return out


def p4_norm_range(ckpt):
    """策略归一化器的动作范围：[-1, 1] ↔ x = (±1 − offset) / scale（float32 缓冲区按 float64 算）→ (lo, hi, scale, offset)。"""
    import torch
    sd = torch.load(ROOT / ckpt, map_location="cpu", weights_only=False)["ema"]
    sc = sd["normalizer.action_scale"].double().numpy()
    of = sd["normalizer.action_offset"].double().numpy()
    return (-1 - of) / sc, (1 - of) / sc, sc, of


def p4_cmap(rec, s, goal):
    from cerebel.demogen import fidelity as Fd
    from cerebel.envs.libero.specs import OBJECTS
    targets = Fd.target_classes(goal, s["obj"], rec["classes"])
    return Fd.category_map(rec["classes"], s["obj"], OBJECTS, [c for c in rec["classes"] if c in FIXTURE_NAMES], targets), targets


def p4_run_zero(rp, s, goal):
    """该来源 D+G 零偏移重放（同步、G、保持 10 步、绝对目标）→ 记录器数组、逐步行、支撑、成功、有效抓取、逐步分类穿透。"""
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.replay import grasp_frames, step_rows, support_classes
    T = s["T"]
    setup_source(rp, s, goal, (0.0, 0.0), sync=True, settle=10, gripper_open=True)
    run = rp.run(commands_from_labels(s["labels"], np.zeros((T, 2)))[0], t_close=s["t_c"])
    success = bool(rp.check(goal))
    rec = run["rec"]
    rows, step = step_rows(rec, run["step0"], T)
    p_eo, R_eo = grasp_frames(rec, rows, s["obj"])
    support = support_classes(rec, rows[0], s["obj"])
    cmap, _ = p4_cmap(rec, s, goal)
    per_step, settle = Fd.step_category_max(rec, step, cmap, T)
    return {"rec": rec, "step": step, "rows": rows, "support": support, "success": success, "cmap": cmap,
            "D15": Fd.drift(p_eo, R_eo, s["t_lift"], 15), "grasp": Fd.valid_grasp(rec, step, s["obj"], support),
            "per_step": per_step, "settle": settle, "pen": Fd.penetration_table(rec, cmap, Fd.phase_masks(rec, step, s["t_lift"], {}))}


def p4_phase_value(z, phase, k, t_lift, L1, L2):
    """零偏移重放（p4_run_zero 的结果）在某个阶段、某一类的手指最大穿透（500 Hz）。W1 = [0, L1)，W2 = [t_lift, t_lift + L2)。"""
    if phase == "settle":
        return float(z["settle"][k])
    if phase == "replay":
        return float(z["per_step"][:, k].max())
    a, L = (0, L1) if phase == "W1" else (t_lift, L2)
    seg = z["per_step"][a:a + L, k]
    return float(seg.max()) if len(seg) else 0.0


def p4_refs(text, task, goal, cache):
    """同指令、D+G 零偏移下忠实的来源的逐步分类穿透（P95 回退用）。重跑一遍，并与 P2.6 最后一轮的 group_DG.json
    逐来源核对（终态、D(15)、落稳与正式重放两个阶段五类的穿透），不同就停下。"""
    from cerebel.demogen.replay import Replayer
    from cerebel.envs.libero import task_id_by_name
    if text in cache:
        return cache[text]
    dg = [x for x in json.load(open(OUT / "p26c/group_DG.json"))["sources"] if x["text"] == text and faithful_row(x)]
    srcs, _ = load_candidates()
    by = {(s["text"], s["demo"]): s for s in srcs}
    rp = Replayer(task_id_by_name(task), control="absolute")
    rp.scene.substeps.forces = True
    out = []
    for x in dg:
        s = by[(text, x["demo"])]
        z = p4_run_zero(rp, s, goal)
        same = (z["success"] == x["success"] and list(z["D15"]) == x["D"]["15"]
                and all(z["pen"][ph][c]["500"] == x["pen"][ph][c]["500"] for ph in ("settle", "replay") for c in z["pen"][ph]))
        if not same:
            raise SystemExit(f"P95 参照 {SHORT[text]} {x['demo']} 的重跑与 group_DG.json 不同，停下")
        out.append({"demo": x["demo"], "t_lift": s["t_lift"], "per_step": z["per_step"], "settle": z["settle"]})
        print(f"  [P95 参照 {SHORT[text]} {x['demo']}] 与 group_DG.json 相同", flush=True)
    rp.close()
    cache[text] = out
    return out


def p4_p95(refs, phase, k, L1, L2):
    return float(np.percentile([p4_phase_value(r, phase, k, r["t_lift"], L1, L2) for r in refs], 95))


def p4_judge(cx, row, run, cmds, lab, o, L1, L2, R_prev0):
    """重放之后的全部筛选与标签（P4 与 P4b 共用；P4 用 L1 = L2 = L，P4b 用实际窗口长度）。row 原地更新（P4 的字段）。
    cx：来源级的上下文 {"rp", "s", "goal", "z"（D+G 零偏移重放）, "refs"（P95 参照）, "unmoved", "dlo", "dhi", "esc", "eof", "po", "Ro"}。
    R_prev0：第 0 步之前的目标朝向（保持结束时控制器的目标朝向）。→ {"a_d", "g_pos", "g_rot", "tcp0"}。"""
    from cerebel.actions import rot_angle
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.labels import delta_labels, forward_reconstruct, grade, reconstruction_error
    from cerebel.demogen.replay import contact_violations, grasp_frames, step_rows, support_classes, unmoved_displacement
    rp, s, goal, z, refs = cx["rp"], cx["s"], cx["goal"], cx["z"], cx["refs"]
    dlo, dhi, esc, eof, po, Ro = cx["dlo"], cx["dhi"], cx["esc"], cx["eof"], cx["po"], cx["Ro"]
    T, obj = s["T"], s["obj"]
    success = bool(rp.check(goal))
    rec = run["rec"]
    rows, step = step_rows(rec, run["step0"], T)
    tcp0, Rc = rec["tcp_pos"][rows], rec["tcp_mat"][rows]
    p_eo, R_eo = grasp_frames(rec, rows, obj)
    support = support_classes(rec, rows[0], obj)
    cmap, _ = p4_cmap(rec, s, goal)
    # 标签：读回核对、增量标签、正向重建、分级、EefTarget 归一化范围
    tw = np.array([rp.scene.target_to_world(c)[0] for c in cmds])
    a_d = delta_labels(tcp0, Rc, run["goal_pos"], run["goal_ori"], cmds[:, 6])
    P_, R_, nz = forward_reconstruct(tcp0, Rc, a_d, R_prev0=np.array(R_prev0))
    pe, re_ = reconstruction_error(P_, R_, run["goal_pos"], run["goal_ori"])
    g_pos, g_rot = grade(a_d, dlo, dhi)
    e_out = int(np.any(np.abs(lab * esc + eof) > 1, axis=1).sum())
    row.update(readback=float(np.abs(tw - run["goal_pos"]).max()), recon_pos=pe, recon_rot=re_, zero_rot=int(nz),
               grade_pos=[int((g_pos == g).sum()) for g in (0, 1, 2)], grade_rot=[int((g_rot == g).sum()) for g in (0, 1, 2)],
               eeft_out_frames=e_out)
    # 跟踪：实际 TCP 与平移后的源末端路径；t_c 时刻末端相对物体的位姿与源示教之差
    trk = np.linalg.norm(tcp0 - (s["eef"][:T] + np.c_[o, np.zeros(T)]), axis=1)
    row["tracking_mm"] = {"median": float(1000 * np.median(trk)), "p95": float(1000 * np.percentile(trk, 95)), "max": float(1000 * trk.max())}
    tc = s["t_c"]
    row["tc_rel"] = {"dp_mm": float(1000 * np.linalg.norm(p_eo[tc] - po[tc])), "dR_deg": float(np.degrees(rot_angle(R_eo[tc], Ro[tc])))}
    # 筛选 1：终态、非目标物体
    um = unmoved_displacement(rec, step, cx["unmoved"])
    row.update(success=success, unmoved_max=max(um.values()) if um else 0.0, unmoved=um)
    if not success:
        row["reasons"].append("终态失败")
    if um and max(um.values()) >= 0.01:
        row["reasons"].append("非目标物体位移")
    # 筛选 2：接触规则（继承 / 新增）
    win = [(1, 0, L1), (2, s["t_lift"], L2)]
    viol = contact_violations(rec, step, win, obj, support, bodies=True)
    zv = contact_violations(z["rec"], z["step"], win, obj, z["support"], bodies=True)
    zkeys = {(w, bp) for _, _, w, _, bp in zv}
    bn = rp.scene.physics.model.body_id2name
    uniq = {}
    for sr, stp, w, why, bp in viol:
        uniq.setdefault((w, bp), {"window": w, "bodies": [bn(i) for i in bp], "reason": why, "inherited": (w, bp) in zkeys,
                                  "first_step": stp, "rows": 0})
        uniq[(w, bp)]["rows"] += 1
    row["violations"] = list(uniq.values())
    if viol:
        sr, stp, w, why, _ = viol[0]
        sb = int(rec["meta"][sr, 1])
        row["first_violation"] = {"step": stp, "substep": sb, "rel_t_lift": stp - s["t_lift"] + sb / 25, "window": w, "reason": why}
        row["reasons"].append("接触违规")
    # 筛选 3：双窗口忠实度
    row["drift"] = []
    bad = False
    for Lw in sorted({15, max(15, L2)}):
        Dg, Do = Fd.drift(p_eo, R_eo, s["t_lift"], Lw), Fd.drift(po, Ro, s["t_lift"], Lw)
        ok = bool(Dg[0] <= Do[0] + Fd.DELTA_P and Dg[1] <= Do[1] + Fd.DELTA_R)
        row["drift"].append({"L": Lw, "D": list(Dg), "D_orig": list(Do), "ok": ok})
        bad |= not ok
    if bad:
        row["reasons"].append("抓取漂移")
    # 筛选 4：穿透（五类 × 四个阶段，500 Hz 筛选；20 Hz 只报告）
    pen = Fd.penetration_table(rec, cmap, Fd.phase_masks(rec, step, s["t_lift"], {"W1": (0, L1), "W2": (s["t_lift"], L2)}))
    checks, cl_fail, pen_fail = [], [], []
    for ph in P4_PHASES:
        for kc, c in enumerate(Fd.CATS):
            src = p4_phase_value(z, ph, kc, s["t_lift"], L1, L2)
            fallback = not z["grasp"][0]                # 来源零偏移下没有建立有效抓取
            p95 = p4_p95(refs, ph, kc, L1, L2) if fallback and c in ("grasped", "target") else None
            thr, rule = (p95, "P95") if fallback and c == "grasped" else (src + PEN_MARGIN, "源+1")
            thr_c = p95 if fallback and c in ("grasped", "target") else src + PEN_MARGIN    # 并行统计：放置目标也回退
            g500 = pen[ph][c]["500"]
            checks.append({"phase": ph, "cat": c, "gen": g500, "gen20": pen[ph][c]["20"], "src": src, "thr": thr, "rule": rule,
                           "thr_claude": thr_c, "ok": g500 <= thr, "ok_claude": g500 <= thr_c})
            if g500 > thr:
                pen_fail.append(f"{c}/{ph}")
            if g500 > thr_c:
                cl_fail.append(f"{c}/{ph}")
    row["pen_checks"] = checks
    row["pen_fail"], row["pen_fail_claude"] = pen_fail, cl_fail
    if pen_fail:
        row["reasons"].append("穿透")
    row["deep"] = Fd.deep_penetrations(rec, step, cmap, PEN_CAP)
    row["grasp"] = Fd.valid_grasp(rec, step, obj, support)
    others = [rr for rr in row["reasons"] if rr != "穿透"]
    row["accepted"] = not row["reasons"]
    row["accepted_claude"] = not others and not cl_fail
    row["accepted_cap5"] = row["accepted"] and max(ck["gen"] for ck in checks) <= PEN_CAP
    return {"a_d": a_d, "g_pos": g_pos, "g_rot": g_rot, "tcp0": tcp0}


def p4_delta_replay(rp_d, run, fixtures, a_d, tcp0, goal, T, pose7):
    """在增量模式环境里用增量标签重放一次（从生成示教的 s_0 出发：setup_mid、G、qacc_warmstart = 0，再 reset_goal）。"""
    from cerebel.demogen.replay import GRIPPER_OPEN, step_rows
    rp_d.setup_mid(run["flats"][0], fixtures, GRIPPER_OPEN)
    rp_d.sync()
    rd = rp_d.run(a_d)
    rrec = rd["rec"]
    rrows, _ = step_rows(rrec, rd["step0"], T)
    dev = np.linalg.norm(rrec["tcp_pos"][rrows] - tcp0, axis=1)
    return {"success": bool(rp_d.check(goal)), "tcp_dev_mm_median": float(1000 * np.median(dev)),
            "tcp_dev_mm_max": float(1000 * dev.max()),
            "obj_end_dev_mm": float(1000 * np.linalg.norm(pose7(rd["flats"][-1])[:3] - pose7(run["flats"][-1])[:3]))}


def p4_part(args):
    """P4 的一份（按来源下标分份）：每条来源先重跑 D+G 零偏移（与 group_DG.json 核对），再做 20 次尝试。"""
    from cerebel.actions import quat_to_mat
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.design import offset_traj, segment_ids, window1_fits, window2_fits, window_len
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.replay import Replayer
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS, TCP_OFFSET_QUAT
    from cerebel.evaluation.diagnostics import unmoved_objects

    d = OUT / "p4"
    (d / "accepted").mkdir(parents=True, exist_ok=True)
    path = d / f"part{args.part}of{args.nparts}.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    srcs = p4_sources()
    _, _, _, cfg = train_split()
    unmoved = {t: [v["object"] for v in tab.values()] for t, tab in unmoved_objects(cfg, 2, 42).items()}
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    dlo, dhi, _, _ = p4_norm_range("runs/libero/names_aug_objaug/ep0100.pt")
    _, _, esc, eof = p4_norm_range("runs/libero/names_aug_objaug_eeft/ep0100.pt")
    dgrows = {(x["text"], x["demo"]): x for x in json.load(open(OUT / "p26c/group_DG.json"))["sources"]}
    C = quat_to_mat(TCP_OFFSET_QUAT)
    refs_cache, rows_out = {}, []
    rp = rp_d = cur = None
    for si, s in enumerate(srcs):
        if si * args.nparts // len(srcs) != args.part:                # 连续分份：3 份时正好按指令分
            continue
        text, T, obj = s["text"], s["T"], s["obj"]
        goal = goal_of[text]
        if s["task"] != cur:
            for r in (rp, rp_d):
                if r:
                    r.close()
            rp = Replayer(task_id_by_name(s["task"]), control="absolute")
            rp_d = Replayer(task_id_by_name(s["task"]), control="delta")
            rp.scene.substeps.forces = True
            cur = s["task"]
        states, mf = source_raw(s["task"], s["demo"])
        fixtures = rp.scene.demo_fixture_placement(mf)
        ext = source_extracted(s["task"], s["demo"])
        i_obj = OBJECTS.index(obj)
        po, Ro = Fd.orig_grasp_frames(ext["eef_pos"][:T], ext["eef_quat"][:T], ext["obj_pos"][:T, i_obj], ext["obj_quat"][:T, i_obj], C)
        # ---- 该来源的 D+G 零偏移重放（继承判断与穿透上限的参照），与 P2.6 最后一轮核对 ----
        z = p4_run_zero(rp, s, goal)
        x = dgrows[(text, s["demo"])]
        if not (z["success"] == x["success"] and list(z["D15"]) == x["D"]["15"]):
            raise SystemExit(f"{SHORT[text]} {s['demo']} 的 D+G 零偏移重跑与 group_DG.json 不同，停下")
        z_faithful = faithful_row(x)
        assert z_faithful == ((text, s["demo"]) not in P4_UNFAITHFUL)
        refs = p4_refs(text, s["task"], goal, refs_cache) if not z["grasp"][0] else None
        print(f"[P4 {SHORT[text]} {s['demo']}] 零偏移：成功 {z['success']}、忠实 {z_faithful}、有效抓取 {z['grasp']}", flush=True)
        nq = rp.scene.physics.mj_model.nq
        qa, va = rp.scene.physics._free_joint(obj)                 # 扁平状态 = [time, qpos(nq), qvel]
        vo = states[0, 1 + nq + va:1 + nq + va + 6]
        obj_v0 = {"lin": float(np.linalg.norm(vo[:3])), "ang": float(np.linalg.norm(vo[3:]))}   # 平移函数会把它清零（如实记录）
        pose7 = lambda flat: np.asarray(flat[1 + qa:1 + qa + 7], dtype=np.float64)              # 物体位置 + 四元数（wxyz）
        for ri, r in enumerate(P4_RADII):
            for dname, u in P4_DIRS:
                k_att = ri * len(P4_DIRS) + [n for n, _ in P4_DIRS].index(dname)
                req = (r * u[0], r * u[1])
                row = {"task": s["task"], "demo": s["demo"], "text": text, "attempt": k_att, "radius": r, "direction": dname,
                       "requested": list(req), "source_faithful": z_faithful, "source_grasp": z["grasp"][0], "obj_v0": obj_v0,
                       "reasons": [], "accepted": False, "accepted_claude": False, "accepted_cap5": False}
                st = setup_source(rp, s, goal, req, seed=0, sync=True, settle=10, gripper_open=True)
                row["valid"], row["why"] = bool(st["valid"]), st["why"]
                if st["d_A"] is not None:
                    row["achieved"] = [float(v) for v in st["d_A"]]
                    row["dz"] = st["dz"]
                if not st["valid"]:
                    row["reasons"] = ["挪动无效"]
                    rows_out.append(row)
                    print(f"  [{s['demo']} {r * 100:.0f} 厘米 {dname}] 挪动无效：{st['why']}", flush=True)
                    continue
                d_A = np.asarray(st["d_A"], dtype=np.float64)
                L = window_len(d_A)
                f1, f2 = bool(window1_fits(s, L)), bool(window2_fits(s, s["t_lift"], s["t_r"], L))
                row.update(L1=L, L2=L, fit1=f1, fit2=f2)
                if not (f1 and f2):
                    row["reasons"] = ["窗口放不下"]
                    rows_out.append(row)
                    print(f"  [{s['demo']} {r * 100:.0f} 厘米 {dname}] 窗口放不下（L = {L}，窗口 1 {f1}、窗口 2 {f2}）", flush=True)
                    continue
                o, _, _ = offset_traj(T, d_A, s["t_lift"], L, L)
                cmds, lab = commands_from_labels(s["labels"], o)
                run = rp.run(cmds, t_close=s["t_c"])
                cx = {"rp": rp, "s": s, "goal": goal, "z": z, "refs": refs, "unmoved": unmoved[text], "dlo": dlo, "dhi": dhi,
                      "esc": esc, "eof": eof, "po": po, "Ro": Ro}
                ev = p4_judge(cx, row, run, cmds, lab, o, L, L, st["poses"]["after_hold"]["goal_R"])
                a_d, g_pos, g_rot, tcp0 = ev["a_d"], ev["g_pos"], ev["g_rot"], ev["tcp0"]
                # 已接受的：存轨迹，并在增量模式环境里用增量标签重放一次
                if row["accepted"]:
                    row["delta_replay"] = p4_delta_replay(rp_d, run, fixtures, a_d, tcp0, goal, T, pose7)
                    seg, interp = segment_ids(T, s["t_lift"], L, L)
                    np.savez_compressed(d / "accepted" / f"{s['task']}__{s['demo']}__{k_att:02d}.npz", flats=run["flats"], eef_target=lab,
                                        delta=a_d, commands=cmds, grade_pos=g_pos, grade_rot=g_rot, offset=o, segment_id=seg.astype("S1"),
                                        is_interpolated=interp, tcp=tcp0, obj0_src=pose7(states[0]), obj0_new=pose7(run["flats"][0]))
                rows_out.append(row)
                dd = row["drift"][-1]
                print(f"  [{s['demo']} {r * 100:.0f} 厘米 {dname}] {'接受' if row['accepted'] else '拒绝：' + '、'.join(row['reasons'])}"
                      f"（d_A {1000 * np.linalg.norm(d_A):.1f} 毫米，L {L}，D_p {1000 * dd['D'][0]:.1f}/{1000 * (dd['D_orig'][0] + Fd.DELTA_P):.1f} 毫米）"
                      + (f"，增量重放 {'成功' if row['delta_replay']['success'] else '失败'}" if row["accepted"] else ""), flush=True)
    for r in (rp, rp_d):
        if r:
            r.close()
    path.write_text(json.dumps({"rows": rows_out}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


P4_N = 300


def p4_report(args):
    """P4 的报告：合并各份、汇总、对照预测，并把已接受的示教写进 data/cerebel/demogen/pilot_p4.hdf5。"""
    import h5py
    import mujoco
    from cerebel import provenance as Pv
    from cerebel.config import Config
    from cerebel.data.libero_goal import split_manifest
    from cerebel.demogen import design as Dg

    d = out_dir("p4", args.force)
    rows = []
    for f in sorted(d.glob("part*of*.json")):
        rows += json.load(open(f))["rows"]
    keys = {(r["task"], r["demo"], r["attempt"]) for r in rows}
    if len(rows) != P4_N or len(keys) != P4_N:
        raise SystemExit(f"尝试数 {len(rows)}（不重复 {len(keys)}）≠ {P4_N}，停下")
    srcs = p4_sources()
    order = [(s["text"], s["demo"]) for s in srcs]
    rows.sort(key=lambda r: (order.index((r["text"], r["demo"])), r["attempt"]))
    T_of = {(s["text"], s["demo"]): s["T"] for s in srcs}
    acc = [r for r in rows if r["accepted"]]
    pct = lambda a, n: f"{a}/{n}（{100 * a / n:.0f}%）" if n else "0/0"
    L = ["# 示教生成 v2 · P4：有限规模试生成（出口 B 的替代验收，300 次尝试，只作诊断）\n",
         "设计、筛选规则与预测见 CLAUDE.md\"P4\"（开跑前提交）。配置 D+G：绝对目标、完全同步、G、保持 10 步；MuJoCo 3.8.1 默认设置。\n"]
    data = {"rows": rows}

    # ---------------- 1. 总体 ----------------
    valid = [r for r in rows if r["valid"]]
    L.append("## 1. 接受率\n")
    L.append(f"- 总接受率 {pct(len(acc), P4_N)}；挪动有效 {len(valid)}/{P4_N}，其中接受 {pct(len(acc), len(valid))}；"
             f"窗口放不下 {sum('窗口放不下' in r['reasons'] for r in rows)}。")
    L.append("\n| 分组 | 尝试 | 挪动有效 | 接受 | 接受率 |")
    L.append("|---|---|---|---|---|")
    groups = [(f"半径 {int(100 * rr)} 厘米", lambda r, rr=rr: abs(r["radius"] - rr) < 1e-9) for rr in P4_RADII]
    groups += [("小半径 {2, 4} 厘米", lambda r: r["radius"] < 0.045), ("大半径 {6, 7} 厘米", lambda r: r["radius"] > 0.055)]
    groups += [(SHORT[t], lambda r, t=t: r["text"] == t) for t in (I1, I7, I2)]
    groups += [(f"方向 {n}", lambda r, n=n: r["direction"] == n) for n, _ in P4_DIRS]
    groups += [("来源零偏移下忠实", lambda r: r["source_faithful"]), ("来源零偏移下不忠实", lambda r: not r["source_faithful"])]
    summ = {}
    for name, f in groups:
        g = [r for r in rows if f(r)]
        na = sum(r["accepted"] for r in g)
        summ[name] = {"n": len(g), "valid": sum(r["valid"] for r in g), "accepted": na}
        L.append(f"| {name} | {len(g)} | {summ[name]['valid']} | {na} | {f'{100 * na / len(g):.0f}%' if g else '—'} |")
    data["groups"] = summ
    L.append("\n**按来源**（零偏移 D+G：忠实 / 有效抓取）\n")
    L.append("| 来源 | 零偏移忠实 | 零偏移有效抓取 | 挪动有效 | 接受 | 2 / 4 / 5 / 6 / 7 厘米的接受 | 增量重放成功 / 接受 |")
    L.append("|---|---|---|---|---|---|---|")
    for t, dm in order:
        g = [r for r in rows if (r["text"], r["demo"]) == (t, dm)]
        byr = " / ".join(str(sum(r["accepted"] for r in g if abs(r["radius"] - rr) < 1e-9)) for rr in P4_RADII)
        ga = [r for r in g if r["accepted"]]
        L.append(f"| {SHORT[t]} {dm} | {'是' if g[0]['source_faithful'] else '**否**'} | {'是' if g[0]['source_grasp'] else '否'} | "
                 f"{sum(r['valid'] for r in g)} | {len(ga)} | {byr} | {sum(r['delta_replay']['success'] for r in ga)}/{len(ga)} |")

    # ---------------- 2. 失败原因 ----------------
    L.append("\n## 2. 失败原因（首次失败原因按 挪动无效 → 窗口放不下 → 终态失败 → 非目标物体位移 → 接触违规 → 抓取漂移 → 穿透 的顺序）\n")
    L.append("| 原因 | 首次（全部） | 全部可判定（全部） | #1 全部 | #7 全部 | #2 全部 |")
    L.append("|---|---|---|---|---|---|")
    fr = {}
    for why in REASON_ORDER:
        first = sum(1 for r in rows if r["reasons"] and r["reasons"][0] == why)
        allr = {t: sum(why in r["reasons"] for r in rows if r["text"] == t) for t in (I1, I7, I2)}
        fr[why] = {"first": first, "all": sum(allr.values()), **{SHORT[t]: v for t, v in allr.items()}}
        L.append(f"| {why} | {first} | {fr[why]['all']} | " + " | ".join(str(allr[t]) for t in (I1, I7, I2)) + " |")
    data["reasons"] = fr
    why_moved = {}
    for r in rows:
        if not r["valid"]:
            why_moved[r["why"]] = why_moved.get(r["why"], 0) + 1
    L.append("\n- 挪动无效的原因：" + "；".join(f"{k} {v}" for k, v in sorted(why_moved.items(), key=lambda kv: -kv[1])) + "。")
    nfit = [r for r in rows if "窗口放不下" in r["reasons"]]
    if nfit:
        L.append("- 窗口放不下：" + "；".join(f"{SHORT[r['text']]} {r['demo']} {int(100 * r['radius'])} 厘米 {r['direction']}（L {r['L1']}，"
                                         f"窗口 1 {'放得下' if r['fit1'] else '放不下'}、窗口 2 {'放得下' if r['fit2'] else '放不下'}）" for r in nfit) + "。")
    # 接触违规：继承 / 新增
    vs = [v for r in rows for v in r.get("violations", [])]
    inh = sum(v["inherited"] for v in vs)
    va = [r for r in rows if r.get("violations")]
    L.append(f"- 接触违规（按尝试 × 窗口 × 刚体对去重）：{len(vs)} 条，继承 {inh}、新增 {len(vs) - inh}；有违规的尝试 {len(va)} 次，"
             f"其中只有继承的 {sum(all(v['inherited'] for v in r['violations']) for r in va)}、只有新增的 {sum(not any(v['inherited'] for v in r['violations']) for r in va)}。")
    kinds = {}
    for v in vs:
        k = (v["reason"], v["inherited"])
        kinds[k] = kinds.get(k, 0) + 1
    L.append("  - 按原因：" + "；".join(f"{k[0]}（{'继承' if k[1] else '新增'}）{n}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1])) + "。")
    fv = [r["first_violation"]["rel_t_lift"] for r in rows if r.get("first_violation")]
    if fv:
        L.append(f"  - 第一次非预期接触相对 t_lift 的时间（步）：中位 {np.median(fv):.2f}，范围 {min(fv):.2f}~{max(fv):.2f}。")
    data["violations"] = {"n": len(vs), "inherited": inh}

    # ---------------- 3. 忠实度、穿透 ----------------
    L.append("\n## 3. 忠实度与穿透\n")
    ran = [r for r in rows if "drift" in r]
    for t in (I1, I7, I2):
        g = [r for r in ran if r["text"] == t]
        dp = [1000 * (x["D"][0] - x["D_orig"][0]) for r in g for x in r["drift"]]
        if not dp:
            continue
        L.append(f"- {SHORT[t]}：跑完重放 {len(g)} 次；D_p^gen − D_p^orig 中位 {np.median(dp):.2f}、P95 {np.percentile(dp, 95):.2f} 毫米（两个窗口合计）；"
                 f"漂移超限 {sum('抓取漂移' in r['reasons'] for r in g)}、终态失败 {sum('终态失败' in r['reasons'] for r in g)}。")
    pf = {}
    for r in ran:
        for x in r["pen_fail"]:
            pf[x] = pf.get(x, 0) + 1
    L.append("- 穿透不通过（类 / 阶段：次数，500 Hz）：" + ("；".join(f"{k} {v}" for k, v in sorted(pf.items(), key=lambda kv: -kv[1])) or "无") + "。")
    deep = [(r, c, v) for r in ran for c, v in r["deep"].items()]
    L.append(f"- 穿透 > 5 毫米的样本（类 × 尝试）{len(deep)} 个" + ("：" if deep else "。"))
    for r, c, v in deep:
        L.append(f"  - {SHORT[r['text']]} {r['demo']} {int(100 * r['radius'])} 厘米 {r['direction']}：{c} {1000 * v['max_depth']:.2f} 毫米，"
                 f"法向力 {v['max_force'] if v['max_force'] is None else round(v['max_force'], 1)} 牛，持续 {v['longest_ms']} 毫秒，第 {v['first_step']} 步；"
                 f"{'接受' if r['accepted'] else '拒绝'}")
    only_main = [r for r in ran if not r["accepted"] and r["accepted_claude"]]
    only_cl = [r for r in ran if r["accepted"] and not r["accepted_claude"]]
    n_cl = sum(r["accepted_claude"] for r in rows)
    n_cap = sum(r["accepted_cap5"] for r in rows)
    L.append(f"- 并行统计（只报告）：推广回退版本（放置目标也回退到 P95）接受 {n_cl}（主规则 {len(acc)}）；只被主规则拒绝 {len(only_main)}、只被推广版本拒绝 {len(only_cl)}。"
             f"加 5 毫米绝对上限后接受 {n_cap}/{P4_N}。")
    data["parallel"] = {"claude": n_cl, "only_main_rejects": len(only_main), "only_claude_rejects": len(only_cl), "cap5": n_cap}

    # ---------------- 4. 标签与增量重放 ----------------
    L.append("\n## 4. 标签与增量重放\n")
    L.append(f"- goal_pos 读回与下发目标的最大差 {max(r['readback'] for r in ran):.2g} 米；正向重建误差最大：位置 {max(r['recon_pos'] for r in ran):.2g} 米、"
             f"朝向 {max(r['recon_rot'] for r in ran):.2g} 弧度；旋转恰好全零的步 {sum(r['zero_rot'] for r in ran)}。")
    gp = np.array([r["grade_pos"] for r in ran]).sum(0)
    gr = np.array([r["grade_rot"] for r in ran]).sum(0)
    L.append(f"- 增量标签分级（跑完重放的全部步）：平移 0 / 1 / 2 = {gp[0]} / {gp[1]} / {gp[2]}，旋转 {gr[0]} / {gr[1]} / {gr[2]}。")
    common = [r for r in acc if r["grade_pos"][2] == 0 and r["grade_rot"][2] == 0]
    L.append(f"- 已接受的 {len(acc)} 条里，有超出物理范围（|a| > 1）的步、不进入两种表示的共同集合的 {len(acc) - len(common)} 条；"
             f"EefTarget 标签超出 names_aug_objaug_eeft 归一化器范围的帧：全部重放 {sum(r['eeft_out_frames'] for r in ran)}、已接受 {sum(r['eeft_out_frames'] for r in acc)}。")
    ds = [r["delta_replay"] for r in acc]
    L.append(f"- 已接受的示教在增量模式环境里用增量标签重放：成功 {sum(x['success'] for x in ds)}/{len(ds)}"
             f"（共同集合里 {sum(r['delta_replay']['success'] for r in common)}/{len(common)}）；TCP 与绝对模式重放的差，每条的最大值中位 "
             f"{np.median([x['tcp_dev_mm_max'] for x in ds]) if ds else float('nan'):.2f} 毫米。")
    trk = [r["tracking_mm"]["max"] for r in ran]
    tcr = [r["tc_rel"]["dp_mm"] for r in ran]
    L.append(f"- 跟踪（实际 TCP 与平移后的源末端路径之差，每次的最大值）：中位 {np.median(trk):.2f}、最大 {max(trk):.2f} 毫米；"
             f"t_c 时刻末端相对物体的位置与源示教之差：中位 {np.median(tcr):.2f}、最大 {max(tcr):.2f} 毫米。")
    data["labels"] = {"grade_pos": gp.tolist(), "grade_rot": gr.tolist(), "common": len(common), "delta_success": sum(x["success"] for x in ds)}

    # ---------------- 5. 来源覆盖（只作预估） ----------------
    L.append("\n## 5. 来源覆盖与有效来源数（只作预估，P4 不作验收，验收以 G1 为准；固定网格的接受率不外推到 G1）\n")
    for t in (I1, I7, I2):
        W = {}
        for r in acc:
            if r["text"] == t:
                W[r["demo"]] = W.get(r["demo"], 0) + T_of[(t, r["demo"])] - 7
        neff = (sum(W.values()) ** 2 / sum(v * v for v in W.values())) if W else 0.0
        L.append(f"- {SHORT[t]}：被覆盖的抽样来源 {len(W)}/5；N_eff,src = {neff:.2f}（5 条来源等量时为 5）。")

    # ---------------- 6. 预测对照 ----------------
    rate = len(acc) / P4_N
    unf_ok = sorted({f"{SHORT[r['text']]} {r['demo']}" for r in acc if not r["source_faithful"]})
    grp = {"挪动无效": "挪动无效", "窗口放不下": "窗口放不下", "终态失败": "忠实度", "抓取漂移": "忠实度", "非目标物体位移": "非目标物体位移",
           "接触违规": "接触违规", "穿透": "穿透"}
    gcount = {}
    for g_ in set(grp.values()):
        gcount[g_] = sum(any(grp[x] == g_ for x in r["reasons"]) for r in rows)
    most = max(gcount.values())
    faith_most = gcount["忠实度"] == most and sum(v == most for v in gcount.values()) == 1
    r5 = summ["半径 5 厘米"]["accepted"]
    d1 = sum("抓取漂移" in r["reasons"] for r in rows if r["text"] == I1)
    d7 = sum("抓取漂移" in r["reasons"] for r in rows if r["text"] == I7)
    t7 = sum("终态失败" in r["reasons"] for r in rows if r["text"] == I7)
    g35 = sum(1 for r in rows if r["text"] == I2 and r["demo"] == "demo_35" and r.get("grasp", [False])[0])
    sm, lg = summ["小半径 {2, 4} 厘米"]["accepted"], summ["大半径 {6, 7} 厘米"]["accepted"]
    yn = lambda b: "成立" if b else "不成立"
    L.append("\n## 6. 预测对照\n")
    L.append("- 全部可判定原因的分组计数（一次尝试可计入多组）：" + "，".join(f"{k} {v}" for k, v in sorted(gcount.items(), key=lambda kv: -kv[1])) + "。")
    L.append(f"- Claude：总接受率在 35%~65%——{yn(0.35 <= rate <= 0.65)}（{100 * rate:.1f}%）；至少一条零偏移不忠实的来源产生合格示教——"
             f"{yn(bool(unf_ok))}（{'、'.join(unf_ok) or '无'}）；忠实度失败（漂移或终态）是最常见的失败原因——{yn(faith_most)}"
             f"（{gcount['忠实度']}，最多的是 {max(gcount, key=gcount.get)} {most}）；5 厘米档接受率 ≥ 50%——{yn(r5 >= 30)}（{r5}/60）。")
    L.append(f"- Astra：总接受率在 35%~65%——{yn(0.35 <= rate <= 0.65)}；至少一条零偏移不忠实的来源产生合格示教——{yn(bool(unf_ok))}；"
             f"#1 的抓取漂移拒绝比例高于 #7——{yn(d1 > d7)}（{d1}/100 对 {d7}/100）；#7 的终态失败比例高于抓取漂移失败比例——{yn(t7 > d7)}"
             f"（{t7} 对 {d7}）；#2 demo_35 至少一次建立抓取——{yn(g35 > 0)}（{g35}/20）；6~7 厘米的接受率低于 2~4 厘米——{yn(lg < sm)}（{lg}/120 对 {sm}/120）。")
    data["predictions"] = {"rate": rate, "unfaithful_accepted": unf_ok, "faith_most": faith_most, "r5": r5, "d1": d1, "d7": d7, "t7": t7,
                           "g35": g35, "small": sm, "large": lg, "group_counts": gcount}

    # ---------------- 7. 生成数据 ----------------
    out = DATA_OUT / "pilot_p4.hdf5"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} 已存在，不覆盖")
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    train, val, instructions, cfg = train_split()
    manifest = split_manifest(cfg, train, val, instructions)
    tr = {(s["task"], s["demo"]) for s in train}
    gen_cfg = {"design": {"H1": Dg.H1, "H2": Dg.H2, "M": Dg.M, "V": Dg.V, "LIFT": Dg.LIFT, "z_e": "EefTarget 标签的 z"},
               "radii": P4_RADII, "directions": [n for n, _ in P4_DIRS], "source_sampling": "default_rng(0)，#1、#7、#2 依次无放回各 5 条",
               "config": "D+G：绝对目标、完全同步、G、保持 10 步", "env_seed": 0, "settle_steps": 10, "mujoco": mujoco.__version__,
               "filters": "CLAUDE.md P4 第三节", "pen_margin": PEN_MARGIN}
    with h5py.File(out, "w") as f:
        f.attrs["generation_config"] = json.dumps(gen_cfg, ensure_ascii=False)
        f.attrs["split"] = json.dumps({"n_val_demos": 2, "split_seed": 42})
        f.attrs["extracted_sha256"] = Pv.sha256_file(Config().states_path)
        f.attrs["split_manifest_sha256"] = Pv.sha256_bytes(manifest.encode("utf-8"))
        f.attrs["provenance"] = json.dumps(Pv.collect(out_dir=d), ensure_ascii=False)   # 有未提交的改动时 diff 原文存到报告目录
        g = f.create_group("demos")
        for r in acc:
            if (r["task"], r["demo"]) not in tr:
                raise SystemExit(f"来源 {r['task']} {r['demo']} 不是训练示教")
            z = np.load(d / "accepted" / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
            T = T_of[(r["text"], r["demo"])]
            assert len(z["flats"]) == T + 1 and len(z["eef_target"]) == T
            h = g.create_group(f"{r['task']}__{r['demo']}__{r['attempt']:02d}")
            h.create_dataset("states", data=z["flats"])
            h.create_dataset("actions_eef_target", data=z["eef_target"])
            h.create_dataset("actions_delta", data=z["delta"])
            h.create_dataset("commands_absolute", data=z["commands"])
            h.create_dataset("delta_grade_pos", data=z["grade_pos"])
            h.create_dataset("delta_grade_rot", data=z["grade_rot"])
            h.create_dataset("source_frame_id", data=np.arange(T))
            h.create_dataset("segment_id", data=z["segment_id"])
            h.create_dataset("is_interpolated", data=z["is_interpolated"])
            h.create_dataset("offset", data=z["offset"])
            src = next(s for s in srcs if (s["text"], s["demo"]) == (r["text"], r["demo"]))
            for k, v in {"source_demo_ids": json.dumps([f"{r['task']}/{r['demo']}"]), "instruction": r["text"], "generation_seed": 0,
                         "attempt": r["attempt"], "sampled_offset": r["requested"], "achieved_offset": r["achieved"], "settle_steps": 10,
                         "env_mode": "absolute", "tracking_error_mm": json.dumps(r["tracking_mm"]), "reference_object_id": src["obj"],
                         "reference_pose_source": z["obj0_src"], "reference_pose_new": z["obj0_new"],
                         "applied_transform": json.dumps({"object_translation_xy": r["requested"], "trajectory_offset_xy": r["achieved"]}),
                         "windows": json.dumps([[0, r["L1"]], [src["t_lift"], r["L2"]]]),
                         "delta_common_set": bool(r["grade_pos"][2] == 0 and r["grade_rot"][2] == 0)}.items():
                h.attrs[k] = v
        rej = [{"source": f"{r['task']}/{r['demo']}", "requested": r["requested"], "achieved": r.get("achieved"), "reasons": r["reasons"],
                "why": r.get("why"), "first_violation": r.get("first_violation")} for r in rows if not r["accepted"]]
        f.create_dataset("rejected", data=json.dumps(rej, ensure_ascii=False))
    L.append(f"\n生成数据：{out}（已接受 {len(acc)} 条；被拒的 {P4_N - len(acc)} 次各存一行在 rejected）。")
    write(d, L, data)


# ======================================================================
# P4b：暂停式推进的补救重放（设计见 CLAUDE.md"P4b"）
# ======================================================================
P4B_FIELDS = ("accepted", "reasons", "success", "unmoved", "violations", "drift", "pen_checks", "deep", "grasp", "tracking_mm", "tc_rel",
              "delta_replay")
P4B_ARRAYS = ("flats", "eef_target", "delta", "commands", "offset", "tcp", "grade_pos", "grade_rot", "segment_id", "is_interpolated",
              "obj0_src", "obj0_new")
# 附表（Agents/tasks/P4b_expected_44.md，开跑前与 P4 的记录逐条核对过）：(指令, 来源, 尝试号) → (L, 首次越界步 t_f, 所在)
P4B_EXPECT = {
    **{(I1, "demo_12", a): (L, t, "W2") for a, L, t in ((7, 13, 68), (11, 16, 69), (15, 19, 69), (19, 22, 69))},
    **{(I1, "demo_14", a): (L, t, "W2") for a, L, t in ((7, 13, 74), (11, 16, 74), (15, 19, 74), (19, 22, 75))},
    (I1, "demo_24", 0): (7, 7, "W1*"), (I1, "demo_24", 15): (19, 68, "W2"), (I1, "demo_24", 19): (22, 68, "W2"),
    (I1, "demo_38", 11): (16, 62, "W2"),
    **{(I7, "demo_28", a): (L, t, w) for a, L, t, w in ((0, 7, 5, "W1"), (2, 7, 60, "W2"), (4, 13, 5, "W1"), (6, 13, 60, "W2"),
                                                       (8, 16, 6, "W1"), (10, 16, 60, "W2"))},
    **{(I7, "demo_34", a): (L, t, w) for a, L, t, w in ((4, 13, 7, "W1"), (6, 13, 69, "W2"), (8, 16, 8, "W1"), (10, 16, 68, "W2"),
                                                       (12, 19, 8, "W1"), (14, 19, 69, "W2"))},
    **{(I7, "demo_43", a): (L, t, w) for a, L, t, w in ((0, 7, 6, "W1"), (4, 13, 6, "W1"), (6, 13, 67, "W2"), (8, 16, 6, "W1"),
                                                       (10, 16, 67, "W2"), (12, 19, 6, "W1"), (14, 19, 68, "W2"))},
    **{(I2, "demo_25", a): (L, t, "W2") for a, L, t in ((9, 16, 52), (13, 19, 52))},
    **{(I2, "demo_35", a): (L, t, "W2") for a, L, t in ((5, 13, 51), (9, 16, 52), (13, 19, 53), (17, 22, 54))},
    **{(I2, "demo_40", a): (L, t, "W2") for a, L, t in ((5, 13, 59), (9, 16, 60), (13, 19, 60), (17, 22, 61))},
    **{(I2, "demo_44", a): (L, t, "W2") for a, L, t in ((1, 7, 42), (5, 13, 43), (9, 16, 43))},
}
P4B_HOLD_FAIL = {(I1, "demo_24", 0): 1.073465236038606, (I7, "demo_43", 0): 1.0026716861430436}   # 首次越界步上"保持"也不合法


def p4b_targets():
    """P4 的物理接受里：共同集合（平移、旋转分级 2 的步数都为 0）69 条、平移越界 44 条（与附表相同）。"""
    rows = json.load(open(OUT / "p4/results.json"))["rows"]
    acc = [r for r in rows if r["accepted"]]
    common = {(r["text"], r["demo"], r["attempt"]): r for r in acc if r["grade_pos"][2] == 0 and r["grade_rot"][2] == 0}
    rescue = {(r["text"], r["demo"], r["attempt"]): r for r in acc if r["grade_pos"][2] > 0}
    if len(common) != 69 or len(rescue) != 44 or set(rescue) != set(P4B_EXPECT) or any(r["grade_rot"][2] for r in acc):
        raise SystemExit(f"P4 的目标集合与预期不同（共同 {len(common)}、越界 {len(rescue)}），停下")
    return common, rescue


def p4b_same(a, b):
    """逐位相同（dtype、形状、字节）。"""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def p4b_part(args):
    """P4b 的一份（按指令分份）：--phase equiv（69 条共同示教的等价性）或 rescue（44 条补救）。每条来源先重跑 D+G 零偏移（与 group_DG.json 核对）。"""
    import time
    from cerebel.actions import POS_SCALE, ROT_SCALE, log_so3, quat_to_mat
    from cerebel.demogen import design as Dsg
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.labels import command_at
    from cerebel.demogen.pause import FAIL_BOTH, PauseSchedule, pause_segments
    from cerebel.demogen.replay import Replayer
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS, TCP_OFFSET_QUAT
    from cerebel.evaluation.diagnostics import unmoved_objects

    phase = args.phase
    assert phase in ("equiv", "rescue"), "p4b 要给 --phase equiv|rescue 或 --report"
    d = OUT / "p4b"
    for sub in ("accepted", "diagnostic"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    path = d / f"{phase}_part{args.part}of{args.nparts}.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    common, rescue = p4b_targets()
    targets = common if phase == "equiv" else rescue
    srcs = p4_sources()
    _, _, _, cfg = train_split()
    unmoved = {t: [v["object"] for v in tab.values()] for t, tab in unmoved_objects(cfg, 2, 42).items()}
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    dlo, dhi, _, _ = p4_norm_range("runs/libero/names_aug_objaug/ep0100.pt")
    _, _, esc, eof = p4_norm_range("runs/libero/names_aug_objaug_eeft/ep0100.pt")
    dgrows = {(x["text"], x["demo"]): x for x in json.load(open(OUT / "p26c/group_DG.json"))["sources"]}
    C = quat_to_mat(TCP_OFFSET_QUAT)
    cost = {"zero": [0, 0.0], "p95": [0, 0.0], "run": [0, 0.0], "delta": [0, 0.0]}
    refs_cache, rows_out = {}, []
    rp = rp_d = cur = None
    t_start = time.perf_counter()

    def stop(msg):
        path.with_suffix(".partial.json").write_text(json.dumps({"rows": rows_out, "stopped": msg}, ensure_ascii=False, default=float))
        raise SystemExit(msg + "，停下")

    for si, s in enumerate(srcs):
        if si * args.nparts // len(srcs) != args.part:
            continue
        text, T, obj = s["text"], s["T"], s["obj"]
        mine = sorted(k[2] for k in targets if k[:2] == (text, s["demo"]))
        goal = goal_of[text]
        if s["task"] != cur:
            for r in (rp, rp_d):
                if r:
                    r.close()
            rp = Replayer(task_id_by_name(s["task"]), control="absolute")
            rp_d = Replayer(task_id_by_name(s["task"]), control="delta")
            rp.scene.substeps.forces = True
            cur = s["task"]
        states, mf = source_raw(s["task"], s["demo"])
        fixtures = rp.scene.demo_fixture_placement(mf)
        ext = source_extracted(s["task"], s["demo"])
        i_obj = OBJECTS.index(obj)
        po, Ro = Fd.orig_grasp_frames(ext["eef_pos"][:T], ext["eef_quat"][:T], ext["obj_pos"][:T, i_obj], ext["obj_quat"][:T, i_obj], C)
        # ---- 第 2 步：该来源的 D+G 零偏移重跑（每条来源都跑，与 group_DG.json 核对）；P95 参照只在零偏移下没有有效抓取时 ----
        t0 = time.perf_counter()
        z = p4_run_zero(rp, s, goal)
        cost["zero"][0] += 1
        cost["zero"][1] += time.perf_counter() - t0
        x = dgrows[(text, s["demo"])]
        if not (z["success"] == x["success"] and list(z["D15"]) == x["D"]["15"]):
            stop(f"{SHORT[text]} {s['demo']} 的 D+G 零偏移重跑与 group_DG.json 不同")
        z_faithful = faithful_row(x)
        t0 = time.perf_counter()
        n_before = len(refs_cache.get(text, []))
        refs = p4_refs(text, s["task"], goal, refs_cache) if not z["grasp"][0] else None
        if refs is not None and not n_before:
            cost["p95"][0] += len(refs)
            cost["p95"][1] += time.perf_counter() - t0
        print(f"[P4b {phase} {SHORT[text]} {s['demo']}] 零偏移与 group_DG.json 相同（成功 {z['success']}、忠实 {z_faithful}、有效抓取 {z['grasp']}）；"
              f"目标尝试 {mine}", flush=True)
        if not mine:
            continue
        nq = rp.scene.physics.mj_model.nq
        qa, va = rp.scene.physics._free_joint(obj)
        vo = states[0, 1 + nq + va:1 + nq + va + 6]
        obj_v0 = {"lin": float(np.linalg.norm(vo[:3])), "ang": float(np.linalg.norm(vo[3:]))}
        pose7 = lambda flat: np.asarray(flat[1 + qa:1 + qa + 7], dtype=np.float64)
        cx = {"rp": rp, "s": s, "goal": goal, "z": z, "refs": refs, "unmoved": unmoved[text], "dlo": dlo, "dhi": dhi,
              "esc": esc, "eof": eof, "po": po, "Ro": Ro}
        D1, D2 = s["t_near"] - 1, min(s["t_far"], s["t_r"] - Dsg.M)
        tl = s["t_lift"]
        for k_att in mine:
            key = (text, s["demo"], k_att)
            p4r = targets[key]
            ri, di = divmod(k_att, len(P4_DIRS))
            r, (dname, u) = P4_RADII[ri], P4_DIRS[di]
            req = (r * u[0], r * u[1])
            assert (dname, abs(r - p4r["radius"]) < 1e-12, req) == (p4r["direction"], True, tuple(p4r["requested"]))
            row = {"task": s["task"], "demo": s["demo"], "text": text, "attempt": k_att, "radius": r, "direction": dname,
                   "requested": list(req), "source_faithful": z_faithful, "source_grasp": z["grasp"][0], "obj_v0": obj_v0,
                   "reasons": [], "accepted": False, "accepted_claude": False, "accepted_cap5": False, "p4b": phase}
            st = setup_source(rp, s, goal, req, seed=0, sync=True, settle=10, gripper_open=True)
            row["valid"], row["why"] = bool(st["valid"]), st["why"]
            row["achieved"] = [float(v) for v in st["d_A"]]
            row["dz"] = st["dz"]
            d_A = np.asarray(st["d_A"], dtype=np.float64)
            L = Dsg.window_len(d_A)
            if not st["valid"] or row["achieved"] != p4r["achieved"] or L != p4r["L1"]:
                stop(f"{SHORT[text]} {s['demo']} 尝试 {k_att} 的落稳结果与 P4 不同（有效 {st['valid']}、L {L}/{p4r['L1']}）")
            row.update(L1=L, L2=L, fit1=True, fit2=True)
            sch = PauseSchedule(T, d_A, L, tl, D1, D2)
            cmds, labs, offs, a_pre, Rcs = np.zeros((T, 7)), np.zeros((T, 10)), np.zeros((T, 2)), np.zeros((T, 3)), np.zeros((T, 3, 3))
            cvec = {}

            def choose(t):
                p_c, R_c = rp.controller_pose()
                Rcs[t] = R_c
                cvec[t] = []

                def legal(o):
                    c, _ = command_at(s["labels"][t], o)
                    a = (rp.scene.target_to_world(c)[0] - p_c) / POS_SCALE
                    cvec[t].append(a)
                    m = float(np.abs(a).max())
                    return m <= 1.0, m
                o = sch.step(t, legal)
                c, lb = command_at(s["labels"][t], o)
                cmds[t], labs[t], offs[t] = c, lb, o
                a_pre[t] = (rp.scene.target_to_world(c)[0] - p_c) / POS_SCALE
                return c

            def after(t, gp, go):
                if np.abs(log_so3(np.asarray(go) @ np.asarray(Rcs[t]).T) / ROT_SCALE).max() > 1.0:
                    sch.mark_rotation(t)

            t0 = time.perf_counter()
            run = rp.run_adaptive(T, choose, after=after, t_close=s["t_c"])
            cost["run"][0] += 1
            cost["run"][1] += time.perf_counter() - t0
            sm = sch.summary()
            L1a, L2a = sm["L1_act"], sm["L2_act"]
            if L1a is None or L2a is None or L1a > D1 or tl + L2a > D2:
                stop(f"{SHORT[text]} {s['demo']} 尝试 {k_att} 的窗口没有按时完成（{sm}）")
            ev = p4_judge(cx, row, run, cmds, labs, offs, L1a, L2a, st["poses"]["after_hold"]["goal_R"])
            a_d, g_pos, g_rot, tcp0 = ev["a_d"], ev["g_pos"], ev["g_rot"], ev["tcp0"]
            seg, interp = pause_segments(T, tl, sch.n1, sch.n2, L, L2a)
            arr = {"flats": run["flats"], "eef_target": labs, "delta": a_d, "commands": cmds, "offset": offs, "tcp": tcp0,
                   "grade_pos": g_pos, "grade_rot": g_rot, "segment_id": seg.astype("S1"), "is_interpolated": interp,
                   "obj0_src": pose7(states[0]), "obj0_new": pose7(run["flats"][0])}
            pre_ok = p4b_same(a_pre, a_d[:, :3])
            if not pre_ok:
                bad = np.where(~(a_pre == a_d[:, :3]).all(axis=1))[0]
                stop(f"{SHORT[text]} {s['demo']} 尝试 {k_att}：发命令前算的平移候选标签与事后的 delta_labels 不同（第 {bad[:5].tolist()} 步）")
            row["L1_act"], row["L2_act"] = L1a, L2a
            row["pause"] = {**sm, "pause_steps": np.where(sch.paused)[0].tolist(),
                            "cand": {str(t): sch.cand[t] for t in sorted(sch.cand) if sch.paused[t] or "hold" in sch.cand[t]
                                     or (sm["failed"] and t == sm["failed"]["step"])},
                            "out_pos": int((np.abs(a_d[:, :3]) > 1).any(axis=1).sum()), "out_rot": int((np.abs(a_d[:, 3:6]) > 1).any(axis=1).sum()),
                            "out_z": int((np.abs(a_d[:, 2]) > 1).sum()), "deadline": [D1, D2],
                            "slack_used": [L1a - L, L2a - L], "slack": [D1 - L, D2 - (tl + L)]}
            row["rescue_ok"] = sm["failed"] is None
            row["common"] = bool(row["rescue_ok"] and row["accepted"] and g_pos.max() < 2 and g_rot.max() < 2)
            p4z = np.load(OUT / "p4/accepted" / f"{s['task']}__{s['demo']}__{k_att:02d}.npz")
            if phase == "equiv":
                eq = {"n_pause": sm["n_pause"] == 0, "failed": sm["failed"] is None, "L_act": (L1a, L2a) == (L, L), "pre": pre_ok}
                eq.update({f"arr:{k}": p4b_same(arr[k], p4z[k]) for k in P4B_ARRAYS})
            else:
                tf = int(np.where(p4z["grade_pos"] == 2)[0][0])
                eL, etf, eloc = P4B_EXPECT[key]
                kind = sch.kind[tf]
                loc = ("W1" if kind == "w1" else "W2" if kind == "w2" else "out") + ("*" if tf in (L, tl + L) and kind != "fixed" else "")
                adv = cvec[tf][0]
                oprev = p4z["offset"][tf - 1] if tf > 0 else np.zeros(2)
                hold_ref = p4z["delta"][tf, 0:3] - np.r_[(p4z["offset"][tf] - oprev) / 0.05, 0.0]
                hold_max = sch.cand[tf].get("hold")
                first = "pause" if sch.paused[tf] else (sm["failed"]["reason"] if sm["failed"] and sm["failed"]["step"] == tf else "other")
                want = FAIL_BOTH if key in P4B_HOLD_FAIL else "pause"
                eq = {"t_f": tf == etf, "L": L == eL, "loc": loc == eloc,
                      "prefix_flats": p4b_same(run["flats"][:tf + 1], p4z["flats"][:tf + 1]), "prefix_tcp": p4b_same(tcp0[:tf + 1], p4z["tcp"][:tf + 1]),
                      **{f"prefix_{k}": p4b_same(arr[k][:tf], p4z[k][:tf]) for k in ("commands", "delta", "offset")},
                      "no_pause_before": not sch.paused[:tf].any() and (sm["failed"] is None or sm["failed"]["step"] >= tf),
                      "adv_label": p4b_same(adv, p4z["delta"][tf, 0:3]),
                      "adv_max": abs(sch.cand[tf]["advance"] - float(np.abs(p4z["delta"][tf, 0:3]).max())) <= 1e-12,
                      "hold_max": hold_max is not None and abs(hold_max - float(np.abs(hold_ref).max())) <= 1e-12,
                      "first_decision": first == want, "pre": pre_ok}
                if key in P4B_HOLD_FAIL:
                    eq["hold_value"] = hold_max is not None and abs(hold_max - P4B_HOLD_FAIL[key]) <= 1e-12
                row["t_f"], row["first_decision"], row["hold_max_tf"], row["adv_max_tf"] = tf, first, hold_max, sch.cand[tf]["advance"]
            # 第 5 步：共同合格的做增量重放
            if row["common"]:
                t0 = time.perf_counter()
                row["delta_replay"] = p4_delta_replay(rp_d, run, fixtures, a_d, tcp0, goal, T, pose7)
                cost["delta"][0] += 1
                cost["delta"][1] += time.perf_counter() - t0
            if phase == "equiv":
                new = json.loads(json.dumps({k: row.get(k) for k in P4B_FIELDS}, default=float))
                eq.update({f"row:{k}": new[k] == p4r.get(k) for k in P4B_FIELDS})
            row["checks"] = eq
            rows_out.append(row)
            bad = [k for k, v in eq.items() if not v]
            tag = f"{SHORT[text]} {s['demo']} {int(100 * r)} 厘米 {dname}（尝试 {k_att}）"
            if bad:
                stop(f"{tag}：{'等价性' if phase == 'equiv' else '前缀 / 首个决定'}核对不符：{bad}")
            if row["common"] and phase == "rescue":
                dr = row["delta_replay"]
                if not dr["success"] or dr["tcp_dev_mm_max"] > 0.1:
                    stop(f"{tag}：补救成功的共同示教增量重放不符（成功 {dr['success']}，TCP 差最大 {dr['tcp_dev_mm_max']:.4f} 毫米）")
            if phase == "rescue":
                extra = {"n1": sch.n1, "n2": sch.n2, "paused": sch.paused,
                         "cand_adv": np.array([sch.cand.get(t, {}).get("advance", np.nan) for t in range(T)]),
                         "cand_hold": np.array([sch.cand.get(t, {}).get("hold", np.nan) for t in range(T)]),
                         "goal_pos": run["goal_pos"], "goal_ori": run["goal_ori"]}
                sub = "accepted" if row["common"] else "diagnostic"
                np.savez_compressed(d / sub / f"{s['task']}__{s['demo']}__{k_att:02d}.npz", **arr, **extra)
                row["same_as_p4"] = all(p4b_same(arr[k], p4z[k]) for k in P4B_ARRAYS)
            dd = row["drift"][-1]
            fl = sm["failed"]
            print(f"  [{tag}] 暂停 {sm['n_pause']}（W1 {sm['n_pause_w1']}、W2 {sm['n_pause_w2']}），L_act {L1a}/{L2a}（L {L}）；"
                  + (f"补救失败：第 {fl['step']} 步 {fl['reason']}；" if fl else "")
                  + ("物理接受" if row["accepted"] else "物理拒绝：" + "、".join(row["reasons"]))
                  + f"；{'共同合格' if row['common'] else '不合格'}（越界 平移 {row['pause']['out_pos']} 步、旋转 {row['pause']['out_rot']} 步；"
                  f"D_p {1000 * dd['D'][0]:.1f}/{1000 * (dd['D_orig'][0] + Fd.DELTA_P):.1f} 毫米）"
                  + (f"；增量重放 {'成功' if row['delta_replay']['success'] else '失败'}，TCP 差最大 {row['delta_replay']['tcp_dev_mm_max']:.4f} 毫米"
                     if row["common"] else "") + f"；核对 {len(eq)} 项全部相同", flush=True)
    for r in (rp, rp_d):
        if r:
            r.close()
    path.write_text(json.dumps({"rows": rows_out, "cost": cost, "wall": time.perf_counter() - t_start}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


def p4b_report(args):
    """P4b 的报告：合并两个阶段的各份，汇总（CLAUDE.md"P4b"的统计口径），对照预测；写 equivalence.json、common_manifest.json、
    data/cerebel/demogen/pilot_p4b.hdf5（只放 44 条中恢复的）。"""
    import h5py
    import mujoco
    from cerebel import provenance as Pv
    from cerebel.config import Config
    from cerebel.data.libero_goal import split_manifest
    from cerebel.demogen import design as Dg
    from cerebel.demogen.pause import FAIL_ORDER

    d = out_dir("p4b", args.force)
    common, rescue = p4b_targets()
    eqr, rsr, cost, wall = [], [], {}, {}
    for phase, lst in (("equiv", eqr), ("rescue", rsr)):
        parts = sorted(d.glob(f"{phase}_part*of*.json"))
        if list(d.glob(f"{phase}_part*.partial.json")):
            raise SystemExit(f"{phase} 有中途停下的份，停下")
        wall[phase] = 0.0
        for f in parts:
            j = json.load(open(f))
            lst += j["rows"]
            wall[phase] = max(wall[phase], j["wall"])
            for k, (n, t) in j["cost"].items():
                c = cost.setdefault((phase, k), [0, 0.0])
                c[0] += n
                c[1] += t
    ek = {(r["text"], r["demo"], r["attempt"]) for r in eqr}
    rk = {(r["text"], r["demo"], r["attempt"]) for r in rsr}
    if ek != set(common) or rk != set(rescue) or len(eqr) != 69 or len(rsr) != 44:
        raise SystemExit(f"行数与目标不符（等价 {len(eqr)}、补救 {len(rsr)}），停下")
    srcs = p4_sources()
    order = [(s["text"], s["demo"]) for s in srcs]
    T_of = {(s["text"], s["demo"]): s["T"] for s in srcs}
    src_of = {(s["text"], s["demo"]): s for s in srcs}
    key = lambda r: (order.index((r["text"], r["demo"])), r["attempt"])
    eqr.sort(key=key)
    rsr.sort(key=key)
    p4rows = {(r["text"], r["demo"], r["attempt"]): r for r in json.load(open(OUT / "p4/results.json"))["rows"]}
    rec_ = [r for r in rsr if r["common"]]
    nrec = len(rec_)
    cm = lambda r: f"{int(round(100 * r['radius']))}"
    grp = lambda r: f"{SHORT[r['text']]} {r['direction']}"
    L = ["# 示教生成 v2 · P4b：暂停式推进的补救重放\n",
         "设计、规则、预期与预测见 CLAUDE.md\"P4b\"（开跑前提交）。配置 D+G（绝对目标、完全同步、G、保持 10 步），MuJoCo 3.8.1 默认设置；"
         "筛选全部沿用 P4，只把窗口换成实际长度。\n"]
    data = {"equiv": eqr, "rescue": rsr}

    # ---------------- 0. 核对 ----------------
    L.append("## 0. 核对\n")
    L.append("- 第 2 步：每个阶段、每条来源的 D+G 零偏移重跑都与 group_DG.json 相同（终态、D(15)）；#2 demo_35 的 P95 参照（36 条来源）与 group_DG.json 相同"
             "（终态、D(15)、落稳与正式重放五类穿透）。不同时程序会停下。")
    n_chk = sum(len(r["checks"]) for r in eqr)
    L.append(f"- 第 3 步（等价性）：69 条共同示教用带暂停的代码路径重跑，{sum(all(r['checks'].values()) for r in eqr)}/69 条的全部核对相同"
             f"（每条 {len(eqr[0]['checks'])} 项、共 {n_chk} 项：暂停 0、补救失败 0、L_act = L、发命令前算的平移候选标签与事后的 delta_labels 逐位相同、"
             f"NPZ 的 12 个数组逐位相同、results 行的 12 个筛选字段相同）。")
    L.append(f"- 第 4 步（前缀与首个决定）：44 条 {sum(all(r['checks'].values()) for r in rsr)}/44 与附表相同（t_f、L、所在、首次越界步之前的轨迹逐位相同、"
             "t_f 上推进候选的平移标签逐位相同、两个候选的 max|a_pos| 与全精度重算相差 ≤ 1e-12、首个决定）；"
             f"首个决定：暂停 {sum(r['first_decision'] == 'pause' for r in rsr)}，两种都不合法 {sum(r['first_decision'] == '两种都不合法' for r in rsr)}。")
    hv = {f"{SHORT[r['text']]} {r['demo']} 尝试 {r['attempt']}": r["hold_max_tf"] for r in rsr if r["first_decision"] != "pause"}
    L.append("  - 首个决定即失败的两条，保持候选的 max|a_pos|：" + "；".join(f"{k} {v!r}" for k, v in hv.items()) + "。")
    L.append(f"- 发命令前算的平移候选标签与事后的 delta_labels 逐位相同：等价 {sum(r['checks']['pre'] for r in eqr)}/69，补救 {sum(r['checks']['pre'] for r in rsr)}/44。")
    same = [r for r in rsr if r["same_as_p4"]]
    L.append(f"- 补救重放里与 P4 的轨迹逐位相同（12 个数组）的：{len(same)} 条（" + "、".join(f"{SHORT[r['text']]} {r['demo']} 尝试 {r['attempt']}" for r in same) + "）。")
    rp_ = [r for r in rsr if r["common"]]
    if rp_:
        L.append(f"- 第 5 步：恢复的 {len(rp_)} 条增量重放全部终态成功，TCP 与绝对模式之差每条最大值的最大 "
                 f"{max(r['delta_replay']['tcp_dev_mm_max'] for r in rp_):.2g} 毫米（排查线 0.1）。")

    # ---------------- 1. 主结果 ----------------
    L.append("\n## 1. 主结果\n")
    L.append(f"- 恢复（共同合格）{nrec}/44；合并后的共同集合 69 + {nrec} = {69 + nrec}（物理接受 113 的 {100 * (69 + nrec) / 113:.1f}%）。"
             "工程目标 ≥ 33/44 是提议，不是验收线。")
    L.append("\n| 分组 | 补救对象 | 恢复 |")
    L.append("|---|---|---|")
    gtab = {}
    for name, f in ([(SHORT[t], lambda r, t=t: r["text"] == t) for t in (I1, I7, I2)]
                    + [(f"{x} 厘米", lambda r, x=x: cm(r) == x) for x in ("2", "4", "5", "6", "7")]
                    + [(g, lambda r, g=g: grp(r) == g) for g in ("#1 -y", "#1 +x", "#7 +x", "#7 +y", "#2 -x")]
                    + [(f"{SHORT[t]} {dm}", lambda r, t=t, dm=dm: (r["text"], r["demo"]) == (t, dm)) for t, dm in order]):
        g = [r for r in rsr if f(r)]
        if not g:
            continue
        gtab[name] = [sum(r["common"] for r in g), len(g)]
        L.append(f"| {name} | {len(g)} | {gtab[name][0]} |")
    data["groups"] = gtab
    radii = ("2", "4", "5", "6", "7")
    p4c = [sum(cm(r) == x for r in common.values()) for x in radii]
    mg = [p4c[i] + sum(cm(r) == x for r in rec_) for i, x in enumerate(radii)]
    phys = [sum(cm(r) == x for r in list(common.values()) + list(rescue.values())) for x in radii]
    L.append("\n**合并后的共同集合，按半径**（2 / 4 / 5 / 6 / 7 厘米）\n")
    L.append(f"- 物理接受 {' / '.join(map(str, phys))}；P4 共同 {' / '.join(map(str, p4c))}；P4 + P4b {' / '.join(map(str, mg))}。")
    L.append(f"- 5 厘米档共同数 {mg[2]}/60（P4：{p4c[2]}/60）。")
    n7 = lambda S: sum(1 for r in S if r["text"] == I7 and cm(r) == "5" and r["direction"] in ("+x", "+y"))
    L.append(f"- #7 的 5 厘米 +x、+y：物理接受 {n7(rescue.values()) + n7(common.values())}，P4 共同 {n7(common.values())}，P4 + P4b {n7(common.values()) + n7(rec_)}。")
    L.append("\n**按指令 × 方向**（物理接受 → P4 共同 → P4 + P4b 共同）\n")
    L.append("| 指令 | +x | −x | +y | −y |")
    L.append("|---|---|---|---|---|")
    dirs = [n for n, _ in P4_DIRS]
    tab = {}
    for t in (I1, I7, I2):
        cells = []
        for dn in dirs:
            a = sum(r["text"] == t and r["direction"] == dn for r in list(common.values()) + list(rescue.values()))
            b = sum(r["text"] == t and r["direction"] == dn for r in common.values())
            c = b + sum(r["text"] == t and r["direction"] == dn for r in rec_)
            cells.append(f"{a} → {b} → {c}")
            tab[f"{SHORT[t]} {dn}"] = [a, b, c]
        L.append(f"| {SHORT[t]} | " + " | ".join(cells) + " |")
    data["merged"] = {"by_radius": {"phys": phys, "p4": p4c, "p4b": mg}, "by_dir": tab}

    # ---------------- 2. 失败拆分 ----------------
    def first_fail(r):
        if r["pause"]["failed"]:
            return r["pause"]["failed"]["reason"]
        if r["reasons"]:
            return r["reasons"][0]
        if not r["common"]:
            return "标签越界"
        if not r["delta_replay"]["success"]:
            return "增量重放失败"
        return None
    for r in rsr:
        r["first_fail"] = first_fail(r)
    L.append("\n## 2. 失败拆分（首次失败环节：补救规则 → 物理重筛 → 增量重放）\n")
    order_f = list(FAIL_ORDER) + ["终态失败", "非目标物体位移", "接触违规", "抓取漂移", "穿透", "标签越界", "增量重放失败"]
    L.append("| 原因 | 首次 | 全部可判定 | " + " | ".join(("#1 -y", "#1 +x", "#7 +x", "#7 +y", "#2 -x")) + "（首次） |")
    L.append("|---|---|---|---|---|---|---|---|")
    ff = {}
    for why in order_f:
        first = [r for r in rsr if r["first_fail"] == why]
        allr = [r for r in rsr if why == (r["pause"]["failed"] or {}).get("reason") or why in r["reasons"]]
        if not first and not allr:
            continue
        ff[why] = {"first": len(first), "all": len(allr), **{g: sum(grp(r) == g for r in first) for g in ("#1 -y", "#1 +x", "#7 +x", "#7 +y", "#2 -x")}}
        L.append(f"| {why} | {len(first)} | {len(allr)} | " + " | ".join(str(ff[why][g]) for g in ("#1 -y", "#1 +x", "#7 +x", "#7 +y", "#2 -x")) + " |")
    L.append(f"| 恢复 | {nrec} | | " + " | ".join(str(sum(grp(r) == g for r in rec_)) for g in ("#1 -y", "#1 +x", "#7 +x", "#7 +y", "#2 -x")) + " |")
    data["fail"] = ff
    L.append("\n- 全部可判定：一条可计入多组；补救失败的诊断续跑轨迹也做了物理筛选，其物理原因计入。")

    # ---------------- 3. 暂停统计 ----------------
    L.append("\n## 3. 暂停统计（逐条；余量 = 附表的时限余量，用掉的 = L_act − L）\n")
    L.append("| 指令 | 来源 | 半径 | 方向 | L | t_f | 暂停 W1 / W2 | L1_act / L2_act | 用掉 / 余量（W1；W2） | 补救 | 首次失败步（所在） | P4 越界 W1 / W2 / 窗口外、z 轴 | 物理 | 共同 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    risk = {}
    for r in rsr:
        z4 = np.load(OUT / "p4/accepted" / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
        s = src_of[(r["text"], r["demo"])]
        bad = np.where((np.abs(z4["delta"][:, :3]) > 1).any(axis=1))[0]
        Lr, tl = r["L1"], s["t_lift"]
        w1 = int(sum(1 <= t <= Lr for t in bad))
        w2 = int(sum(tl + 1 <= t <= tl + Lr for t in bad))
        nz = int((np.abs(z4["delta"][:, 2]) > 1).sum())
        risk[(r["text"], r["demo"], r["attempt"])] = (w1, w2, len(bad) - w1 - w2, nz)
        pz = r["pause"]
        fl = pz["failed"]
        L.append(f"| {SHORT[r['text']]} | {r['demo']} | {cm(r)} | {r['direction']} | {Lr} | {r['t_f']} | {pz['n_pause_w1']} / {pz['n_pause_w2']} | "
                 f"{pz['L1_act']} / {pz['L2_act']} | {pz['slack_used'][0]}/{pz['slack'][0]}；{pz['slack_used'][1]}/{pz['slack'][1]} | "
                 f"{'成功' if not fl else fl['reason']} | {'' if not fl else str(fl['step']) + '（' + fl['kind'] + '）'} | "
                 f"{w1} / {w2} / {len(bad) - w1 - w2}，z {nz} | {'接受' if r['accepted'] else '、'.join(r['reasons'])} | {'是' if r['common'] else '否'} |")
    npz = [r["pause"]["n_pause"] for r in rsr]
    L.append(f"\n- 暂停次数：合计 {sum(npz)}，每条中位 {np.median(npz):.0f}、最大 {max(npz)}；恢复的 {nrec} 条中位 "
             f"{np.median([r['pause']['n_pause'] for r in rec_]) if rec_ else float('nan'):.0f}。")
    for g in ("#1 -y", "#1 +x", "#7 +x", "#7 +y", "#2 -x"):
        gg = [r for r in rsr if grp(r) == g]
        L.append(f"  - {g}：暂停 W1 {sum(r['pause']['n_pause_w1'] for r in gg)}、W2 {sum(r['pause']['n_pause_w2'] for r in gg)}；"
                 f"补救失败 {sum(bool(r['pause']['failed']) for r in gg)}/{len(gg)}（"
                 + ("、".join(f"{k} {v}" for k, v in sorted({x: sum((r['pause']['failed'] or {}).get('reason') == x for r in gg) for x in FAIL_ORDER}.items()) if v)
                    or "无") + "）。")
    # 补救失败与附表风险列
    fl_rows = [r for r in rsr if r["pause"]["failed"]]
    fixed = [r for r in fl_rows if r["pause"]["failed"]["reason"] == "固定步越界"]
    late = [r for r in fl_rows if r["pause"]["failed"]["reason"] == "终点逾期"]
    L.append(f"- 补救失败与附表风险列：固定步越界 {len(fixed)} 条，其中 P4 有窗口外越界的 {sum(risk[(r['text'], r['demo'], r['attempt'])][2] > 0 for r in fixed)}、"
             f"有 z 轴越界的 {sum(risk[(r['text'], r['demo'], r['attempt'])][3] > 0 for r in fixed)}；"
             f"P4 有窗口外越界的 {sum(v[2] > 0 for v in risk.values())} 条里补救失败 {sum(risk[(r['text'], r['demo'], r['attempt'])][2] > 0 for r in fl_rows)}；"
             f"终点逾期 {len(late)} 条，其所在窗口的余量 " + "、".join(
                 f"{r['pause']['slack'][0 if r['pause']['failed']['kind'] == 'w1' else 1]}" for r in late) + "。")
    data["risk"] = {f"{k[1]}:{k[2]}:{SHORT[k[0]]}": v for k, v in risk.items()}

    # ---------------- 4. 配对对照 ----------------
    L.append("\n## 4. 配对对照（44 条，P4 轨迹 → P4b 轨迹；只描述）\n")
    pr = [(p4rows[(r["text"], r["demo"], r["attempt"])], r) for r in rsr]
    dD = lambda x, i, j: 1000 * x["drift"][i]["D"][j] if j == 0 else np.degrees(x["drift"][i]["D"][j])
    for nm, i in (("L = 15", 0), ("L = max(15, L2)", -1)):
        a = [dD(p, i, 0) for p, _ in pr]
        b = [dD(q, i, 0) for _, q in pr]
        a2 = [dD(p, i, 1) for p, _ in pr]
        b2 = [dD(q, i, 1) for _, q in pr]
        L.append(f"- D_p（{nm}）中位 {np.median(a):.2f} → {np.median(b):.2f} 毫米，最大 {max(a):.2f} → {max(b):.2f}；"
                 f"D_R 中位 {np.median(a2):.2f} → {np.median(b2):.2f}°，最大 {max(a2):.2f} → {max(b2):.2f}°。")
    for k in ("median", "max"):
        a = [p["tracking_mm"][k] for p, _ in pr]
        b = [q["tracking_mm"][k] for _, q in pr]
        L.append(f"- 跟踪误差（每条的{'中位' if k == 'median' else '最大'}）：中位 {np.median(a):.2f} → {np.median(b):.2f} 毫米，最大 {max(a):.2f} → {max(b):.2f}。")
    a = [p["tc_rel"]["dp_mm"] for p, _ in pr]
    b = [q["tc_rel"]["dp_mm"] for _, q in pr]
    a2 = [p["tc_rel"]["dR_deg"] for p, _ in pr]
    b2 = [q["tc_rel"]["dR_deg"] for _, q in pr]
    L.append(f"- t_c 时刻物体在 TCP 系下的位姿差：位置中位 {np.median(a):.2f} → {np.median(b):.2f} 毫米（最大 {max(a):.2f} → {max(b):.2f}），"
             f"朝向中位 {np.median(a2):.2f} → {np.median(b2):.2f}°。")
    cats = sorted({c["cat"] for p, _ in pr for c in p["pen_checks"]}, key=lambda c: ("grasped", "target", "other_obj", "fixture", "table").index(c)
                  if c in ("grasped", "target", "other_obj", "fixture", "table") else 9)
    pen = lambda x, c: 1000 * max(ck["gen"] for ck in x["pen_checks"] if ck["cat"] == c and ck["phase"] == "replay")
    L.append("- 正式重放的手指最大穿透（每条，中位 / 最大，毫米，P4 → P4b）：" + "；".join(
        f"{c} {np.median([pen(p, c) for p, _ in pr]):.2f}/{max(pen(p, c) for p, _ in pr):.2f} → {np.median([pen(q, c) for _, q in pr]):.2f}/{max(pen(q, c) for _, q in pr):.2f}"
        for c in cats) + "。")
    vi = lambda x: (sum(v["inherited"] for v in x["violations"]), sum(not v["inherited"] for v in x["violations"]))
    L.append(f"- 接触违规（去重条数，继承 / 新增）：P4 {sum(vi(p)[0] for p, _ in pr)} / {sum(vi(p)[1] for p, _ in pr)} → "
             f"P4b {sum(vi(q)[0] for _, q in pr)} / {sum(vi(q)[1] for _, q in pr)}；物理接受 44 → {sum(q['accepted'] for _, q in pr)}。")
    data["paired"] = [{"key": [q["text"], q["demo"], q["attempt"]], "p4": {k: p[k] for k in ("drift", "tracking_mm", "tc_rel", "violations")},
                       "p4b": {k: q[k] for k in ("drift", "tracking_mm", "tc_rel", "violations")}} for p, q in pr]

    # ---------------- 5. 诊断样本 ----------------
    diag = [r for r in rsr if r["pause"]["failed"] and r["accepted"]]
    L.append("\n## 5. 诊断样本\n")
    L.append(f"- 绝对合格、补救失败（补救失败但物理筛选全部通过）：{len(diag)} 条；按失败原因："
             + ("、".join(f"{x} {sum(r['pause']['failed']['reason'] == x for r in diag)}" for x in FAIL_ORDER if any(r['pause']['failed']['reason'] == x for r in diag)) or "无") + "。")
    L.append(f"- 补救失败 {len(fl_rows)} 条里，物理重筛不通过的 {len(fl_rows) - len(diag)} 条。诊断轨迹在 runs/demogen/p4b/diagnostic/（共 {44 - nrec} 条：补救失败或物理拒绝）。")

    # ---------------- 6. 来源覆盖与有效来源数 ----------------
    L.append("\n## 6. 来源覆盖与有效来源数（共同集合；P4 → P4 + P4b）\n")
    cov = {}
    for t in (I1, I7, I2):
        out = []
        for S in (list(common.values()), list(common.values()) + rec_):
            W = {}
            for r in S:
                if r["text"] == t:
                    W[r["demo"]] = W.get(r["demo"], 0) + T_of[(t, r["demo"])] - 7
            out.append((len(W), (sum(W.values()) ** 2 / sum(v * v for v in W.values())) if W else 0.0))
        cov[SHORT[t]] = out
        L.append(f"- {SHORT[t]}：被覆盖的抽样来源 {out[0][0]}/5 → {out[1][0]}/5；N_eff,src {out[0][1]:.2f} → {out[1][1]:.2f}。")
    data["coverage"] = cov

    # ---------------- 7. 增量重放 ----------------
    L.append("\n## 7. 增量重放（恢复的示教）\n")
    if rec_:
        dv = [r["delta_replay"]["tcp_dev_mm_max"] for r in rec_]
        L.append(f"- 终态成功 {sum(r['delta_replay']['success'] for r in rec_)}/{nrec}；TCP 与绝对模式之差（每条的最大值）中位 {np.median(dv):.2g}、最大 {max(dv):.2g} 毫米。")
    else:
        L.append("- 没有恢复的示教。")

    # ---------------- 8. 仿真成本 ----------------
    L.append("\n## 8. 仿真成本（重放次数，各份累计的墙钟秒数；两个阶段各 3 份并行）\n")
    nm = {"zero": "零偏移参照", "p95": "P95 参照", "run": "生成重放", "delta": "增量重放"}
    for phase in ("equiv", "rescue"):
        L.append(f"- {'等价性（69）' if phase == 'equiv' else '补救（44）'}：" + "；".join(
            f"{nm[k]} {cost[(phase, k)][0]} 次、{cost[(phase, k)][1]:.0f} 秒" for k in ("run", "delta", "zero", "p95")) + f"；最慢一份的墙钟 {wall[phase]:.0f} 秒。")
    data["cost"] = {f"{a}:{b}": v for (a, b), v in cost.items()}
    data["wall"] = wall

    # ---------------- 9. 预测对照 ----------------
    yn = lambda b: "成立" if b else "不成立"
    r5 = mg[2]
    g24 = sum(r["common"] for r in rsr if grp(r) in ("#1 -y", "#2 -x"))
    f7 = {}
    for r in rsr:
        if grp(r) == "#7 +x" and r["first_fail"]:
            f7[r["first_fail"]] = f7.get(r["first_fail"], 0) + 1
    top = max(f7.values()) if f7 else 0
    fixed_most = f7.get("固定步越界", 0) == top and top > 0 and sum(v == top for v in f7.values()) == 1
    L.append("\n## 9. 预测对照\n")
    L.append(f"- Claude（讨论中登记）：44 条里恢复 ≥ 33 条——{yn(nrec >= 33)}（{nrec}）；5 厘米档共同合格从 12/60 升到 ≥ 20/60——{yn(r5 >= 20)}（{r5}/60）。")
    L.append(f"- Claude（开跑前补登记）：恢复 ≥ 33/44——{yn(nrec >= 33)}；恢复数落在 24~32——{yn(24 <= nrec <= 32)}（{nrec}）；"
             f"#1 −y 与 #2 −x 共 24 条恢复 ≥ 20 条——{yn(g24 >= 20)}（{g24}/24）；#7 +x 的 10 条里最常见的首次失败原因是\"固定步越界\"（严格最多）——"
             f"{yn(fixed_most)}（" + ("、".join(f"{k} {v}" for k, v in sorted(f7.items(), key=lambda kv: -kv[1])) or "无失败")
             + f"；恢复 {sum(r['common'] for r in rsr if grp(r) == '#7 +x')}）。")
    pre7 = [r for r in rsr if grp(r) == "#7 +x" and r["pause"]["failed"] and r["pause"]["failed"]["reason"] == "两种都不合法"]
    L.append(f"- Astra（任务文件审阅 1/2）：恢复 ≥ 33/44——{yn(nrec >= 33)}；5 厘米档共同合格 ≥ 20/60——{yn(r5 >= 20)}（{r5}/60）；"
             f"#7 +x 在进入固定段之前就两种候选都不合法的（描述，不是预测）：{len(pre7)} 条" + ("（" + "、".join(
                 f"{r['demo']} 尝试 {r['attempt']} 第 {r['pause']['failed']['step']} 步" for r in pre7) + "）" if pre7 else "") + "。")
    data["predictions"] = {"recovered": nrec, "r5": r5, "g24": g24, "f7": f7, "fixed_most": fixed_most}

    # ---------------- 10. 口径说明 ----------------
    L.append("\n## 10. 口径说明\n")
    L.append(f"- 69 + {nrec} = {69 + nrec} 是\"统一规则\"在 P4 固定网格上接受数的下界：187 条物理拒绝没有在新规则下重跑。")
    L.append("- P4 每条指令只有 5 条来源、偏移是四个轴向的固定网格，不外推 G1 的圆盘抽样。")

    # ---------------- 产出：equivalence.json、common_manifest.json、pilot_p4b.hdf5 ----------------
    (d / "equivalence.json").write_text(json.dumps([{"task": r["task"], "demo": r["demo"], "attempt": r["attempt"], "checks": r["checks"]} for r in eqr],
                                                   ensure_ascii=False, indent=1))
    both = sorted([(r, "P4") for r in common.values()] + [(r, "P4b") for r in rec_], key=lambda x: key(x[0]))
    man = [{"task": r["task"], "demo": r["demo"], "attempt": r["attempt"], "from": fr}
           | ({"rescue_of": {"task": r["task"], "demo": r["demo"], "attempt": r["attempt"]}} if fr == "P4b" else {}) for r, fr in both]
    if len({(m["task"], m["demo"], m["attempt"]) for m in man}) != len(man):
        raise SystemExit("合并清单里有重复的请求，停下")
    (d / "common_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    out = DATA_OUT / "pilot_p4b.hdf5"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} 已存在，不覆盖")
    train, val, instructions, cfg = train_split()
    manifest = split_manifest(cfg, train, val, instructions)
    tr = {(s["task"], s["demo"]) for s in train}
    gen_cfg = {"design": {"H1": Dg.H1, "H2": Dg.H2, "M": Dg.M, "V": Dg.V, "LIFT": Dg.LIFT, "z_e": "EefTarget 标签的 z"},
               "progress_rule": "暂停式推进（CLAUDE.md P4b）：本步推进合法就推进；否则只有保持上一偏移也合法、且仍能按时完成时才暂停一个索引；"
                                "禁止跳步追赶；两种都不合法 / 终点逾期 / 固定步越界 / 旋转越界判补救失败",
               "bound": 1.0, "bound_meaning": "增量标签平移、旋转各分量 |a| ≤ 1（物理边界）", "rescue_of": "P4 的物理接受、增量平移越界的 44 个请求",
               "config": "D+G：绝对目标、完全同步、G、保持 10 步", "env_seed": 0, "settle_steps": 10, "mujoco": mujoco.__version__,
               "filters": "与 P4 相同，窗口换成实际长度", "pen_margin": PEN_MARGIN}
    with h5py.File(out, "w") as f:
        f.attrs["generation_config"] = json.dumps(gen_cfg, ensure_ascii=False)
        f.attrs["split"] = json.dumps({"n_val_demos": 2, "split_seed": 42})
        f.attrs["extracted_sha256"] = Pv.sha256_file(Config().states_path)
        f.attrs["split_manifest_sha256"] = Pv.sha256_bytes(manifest.encode("utf-8"))
        f.attrs["provenance"] = json.dumps(Pv.collect(out_dir=d), ensure_ascii=False)
        g = f.create_group("demos")
        for r in rec_:
            if (r["task"], r["demo"]) not in tr:
                raise SystemExit(f"来源 {r['task']} {r['demo']} 不是训练示教")
            z = np.load(d / "accepted" / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
            T = T_of[(r["text"], r["demo"])]
            assert len(z["flats"]) == T + 1 and len(z["eef_target"]) == T
            h = g.create_group(f"{r['task']}__{r['demo']}__{r['attempt']:02d}")
            for name, k in (("states", "flats"), ("actions_eef_target", "eef_target"), ("actions_delta", "delta"), ("commands_absolute", "commands"),
                            ("delta_grade_pos", "grade_pos"), ("delta_grade_rot", "grade_rot"), ("segment_id", "segment_id"),
                            ("is_interpolated", "is_interpolated"), ("offset", "offset"), ("n1", "n1"), ("n2", "n2"), ("paused", "paused")):
                h.create_dataset(name, data=z[k])
            h.create_dataset("source_frame_id", data=np.arange(T))
            src = src_of[(r["text"], r["demo"])]
            for k, v in {"source_demo_ids": json.dumps([f"{r['task']}/{r['demo']}"]), "instruction": r["text"], "generation_seed": 0,
                         "attempt": r["attempt"], "sampled_offset": r["requested"], "achieved_offset": r["achieved"], "settle_steps": 10,
                         "env_mode": "absolute", "tracking_error_mm": json.dumps(r["tracking_mm"]), "reference_object_id": src["obj"],
                         "reference_pose_source": z["obj0_src"], "reference_pose_new": z["obj0_new"],
                         "applied_transform": json.dumps({"object_translation_xy": r["requested"], "trajectory_offset_xy": r["achieved"]}),
                         "windows": json.dumps([[0, r["L1_act"]], [src["t_lift"], r["L2_act"]]]), "delta_common_set": True,
                         "rescue_of": json.dumps({"task": r["task"], "demo": r["demo"], "attempt": r["attempt"]}),
                         "L1_act": r["L1_act"], "L2_act": r["L2_act"], "L_nominal": r["L1"], "n_pauses": r["pause"]["n_pause"]}.items():
                h.attrs[k] = v
    L.append(f"\n生成数据：{out}（44 条中恢复的 {nrec} 条）；合并清单 {d}/common_manifest.json（P4 的 69 条 + P4b 的 {nrec} 条）。")
    write(d, L, data)


# ======================================================================
# G1：全量生成（暂停式推进；设计见 CLAUDE.md"G1"）
# ======================================================================
G1_DIR = OUT / "g1"
G1_N, G1_QUOTA, G1_RMAX = 40, 10, 0.070
G1_COMMON, G1_ABS = "共同合格", "只在绝对模式下合格"
G1_CATS = ("挪动无效", "窗口放不下", "物理拒绝", G1_ABS, G1_COMMON)
G1_NK = {I1: 48, I7: 43, I2: 45}
G1_COVER = {I1: 39, I7: 35, I2: 36}
G1_NEFF = {I1: 38.11, I7: 33.64, I2: 35.35}
G1_R2_GATE = {I1: (0.579, 0.725), I7: (0.602, 0.685), I2: (0.539, 0.749)}
G1_ARRAYS = P4B_ARRAYS + ("n1", "n2", "paused")
G1_PHYS_ORDER = ("终态失败", "非目标物体位移", "接触违规", "抓取漂移", "穿透")


def g1_sources():
    """P3 的 136 条候选来源，顺序：#1、#7、#2，同一指令内按 demo 编号升序；全部须是训练示教。"""
    srcs, _ = load_candidates()
    order = {I1: 0, I7: 1, I2: 2}
    srcs = sorted(srcs, key=lambda s: (order[s["text"]], int(s["demo"][5:])))
    cnt = {t: sum(s["text"] == t for s in srcs) for t in (I1, I7, I2)}
    if cnt != G1_NK:
        raise SystemExit(f"候选来源数 {cnt} 与 48 / 43 / 45 不同，停下")
    train, val, _, _ = train_split()
    tr = {(s["task"], s["demo"]) for s in train}
    va = {(s["task"], s["demo"]) for s in val}
    for s in srcs:
        if (s["task"], s["demo"]) not in tr or (s["task"], s["demo"]) in va:
            raise SystemExit(f"来源 {s['task']} {s['demo']} 不是训练示教")
    return srcs


def g1_requests(args):
    """步 1：请求表 runs/demogen/g1/requests.json（136 × 40），SHA-256 另存 requests.sha256。已存在时拒绝。"""
    import hashlib
    from cerebel import provenance as Pv
    path, hpath = G1_DIR / "requests.json", G1_DIR / "requests.sha256"
    if path.exists() or hpath.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    G1_DIR.mkdir(parents=True, exist_ok=True)
    srcs = g1_sources()
    p3 = [r for r in json.load(open(OUT / "p3/results.json"))["sources"] if r["candidate"]]
    order = {I1: 0, I7: 1, I2: 2}
    p3 = sorted(p3, key=lambda r: (order[r["text"]], int(r["demo"][5:])))
    if [(r["task"], r["demo"]) for r in p3] != [(s["task"], s["demo"]) for s in srcs]:
        raise SystemExit("来源顺序与 P3 的候选不一致，停下")
    out = {"rule": "rng = numpy.random.default_rng([2026, i, j])；u1 = rng.random()，u2 = rng.random()；r = 0.070·sqrt(u1)，θ = 2π·u2；"
                   "请求偏移 = (r·cos θ, r·sin θ)（基座系，与世界系平行）",
           "sources": [], "requests": []}
    for i, s in enumerate(srcs):
        out["sources"].append({"i": i, "task": s["task"], "demo": s["demo"], "text": s["text"], "short": SHORT[s["text"]]})
        for j in range(G1_N):
            rng = np.random.default_rng([2026, i, j])
            u1, u2 = rng.random(), rng.random()
            r, th = G1_RMAX * np.sqrt(u1), 2 * np.pi * u2
            out["requests"].append({"i": i, "j": j, "seed": [2026, i, j], "u1": u1, "u2": u2, "r": float(r), "theta": float(th),
                                    "offset": [float(r * np.cos(th)), float(r * np.sin(th))]})
    rr = np.array([q["r"] for q in out["requests"]])
    if len(rr) != 136 * G1_N or rr.max() > G1_RMAX:
        raise SystemExit("请求数或半径不对，停下")
    raw = json.dumps(out, ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    h = hashlib.sha256(raw).hexdigest()
    hpath.write_text(h + "\n")
    assert Pv.sha256_file(path) == h
    emp = [float(np.mean(rr <= c)) for c in (0.02, 0.04, 0.05, 0.06)]
    th = [(c / G1_RMAX) ** 2 for c in (0.02, 0.04, 0.05, 0.06)]
    print(f"请求 {len(rr)} 个，来源 {len(srcs)} 条（#1 48、#7 43、#2 45，全部是训练示教，顺序与 P3 候选一致），r 最大 {1000 * rr.max():.3f} 毫米")
    print("r ≤ 2 / 4 / 5 / 6 厘米的比例：经验 " + " / ".join(f"{100 * v:.1f}%" for v in emp) + "；理论 " + " / ".join(f"{100 * v:.1f}%" for v in th))
    print(f"SHA-256 {h}")


def g1_load_requests():
    from cerebel import provenance as Pv
    path = G1_DIR / "requests.json"
    h = (G1_DIR / "requests.sha256").read_text().strip()
    if Pv.sha256_file(path) != h:
        raise SystemExit("请求表与记录的 SHA-256 不同，停下")
    return json.load(open(path)), h


class G1Ctx:
    """一个进程里的共用量：非目标物体清单、指令谓词、两种归一化器的范围、group_DG.json、P95 参照的缓存、每个任务的两个重放器。"""

    def __init__(self):
        from cerebel.actions import quat_to_mat
        from cerebel.envs.libero import instruction_specs
        from cerebel.envs.libero.specs import TCP_OFFSET_QUAT
        from cerebel.evaluation.diagnostics import unmoved_objects
        _, _, _, cfg = train_split()
        self.unmoved = {t: [v["object"] for v in tab.values()] for t, tab in unmoved_objects(cfg, 2, 42).items()}
        self.goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
        self.dlo, self.dhi, _, _ = p4_norm_range("runs/libero/names_aug_objaug/ep0100.pt")
        _, _, self.esc, self.eof = p4_norm_range("runs/libero/names_aug_objaug_eeft/ep0100.pt")
        self.dgrows = {(x["text"], x["demo"]): x for x in json.load(open(OUT / "p26c/group_DG.json"))["sources"]}
        self.C = quat_to_mat(TCP_OFFSET_QUAT)
        self.refs_cache, self.task, self.rp, self.rp_d = {}, None, None, None
        self.cost = {"zero": [0, 0.0], "p95": [0, 0.0], "run": [0, 0.0], "delta": [0, 0.0], "setup_only": [0, 0.0], "B": [0, 0.0]}

    def replayers(self, task):
        from cerebel.demogen.replay import Replayer
        from cerebel.envs.libero import task_id_by_name
        if task != self.task:
            self.close()
            self.rp = Replayer(task_id_by_name(task), control="absolute")
            self.rp_d = Replayer(task_id_by_name(task), control="delta")
            self.rp.scene.substeps.forces = True
            self.task = task
        return self.rp, self.rp_d

    def close(self):
        for r in (self.rp, self.rp_d):
            if r:
                r.close()
        self.rp = self.rp_d = self.task = None


def g1_source_ctx(ctx, s):
    """一条来源的准备：零偏移 D+G 重跑并与 group_DG.json 核对（终态、D(15)、落稳与正式重放两个阶段的五类穿透）；需要时取 P95 参照。"""
    import time
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen import design as Dsg
    from cerebel.envs.libero.specs import OBJECTS
    text, T, obj = s["text"], s["T"], s["obj"]
    goal = ctx.goal_of[text]
    rp, rp_d = ctx.replayers(s["task"])
    states, mf = source_raw(s["task"], s["demo"])
    fixtures = rp.scene.demo_fixture_placement(mf)
    ext = source_extracted(s["task"], s["demo"])
    i_obj = OBJECTS.index(obj)
    po, Ro = Fd.orig_grasp_frames(ext["eef_pos"][:T], ext["eef_quat"][:T], ext["obj_pos"][:T, i_obj], ext["obj_quat"][:T, i_obj], ctx.C)
    t0 = time.perf_counter()
    z = p4_run_zero(rp, s, goal)
    ctx.cost["zero"][0] += 1
    ctx.cost["zero"][1] += time.perf_counter() - t0
    x = ctx.dgrows[(text, s["demo"])]
    same = (z["success"] == x["success"] and list(z["D15"]) == x["D"]["15"]
            and all(z["pen"][ph][c]["500"] == x["pen"][ph][c]["500"] for ph in ("settle", "replay") for c in z["pen"][ph]))
    if not same:
        raise SystemExit(f"{SHORT[text]} {s['demo']} 的 D+G 零偏移重跑与 group_DG.json 不同，停下")
    t0 = time.perf_counter()
    had = text in ctx.refs_cache
    refs = p4_refs(text, s["task"], goal, ctx.refs_cache) if not z["grasp"][0] else None
    if refs is not None and not had:
        ctx.cost["p95"][0] += len(refs)
        ctx.cost["p95"][1] += time.perf_counter() - t0
    nq = rp.scene.physics.mj_model.nq
    qa, va = rp.scene.physics._free_joint(obj)
    vo = states[0, 1 + nq + va:1 + nq + va + 6]
    pose7 = lambda flat: np.asarray(flat[1 + qa:1 + qa + 7], dtype=np.float64)
    cx = {"rp": rp, "s": s, "goal": goal, "z": z, "refs": refs, "unmoved": ctx.unmoved[text], "dlo": ctx.dlo, "dhi": ctx.dhi,
          "esc": ctx.esc, "eof": ctx.eof, "po": po, "Ro": Ro}
    return {"s": s, "goal": goal, "rp": rp, "rp_d": rp_d, "states": states, "fixtures": fixtures, "z": z, "faithful": faithful_row(x),
            "grasp": bool(z["grasp"][0]), "fallback": refs is not None, "pose7": pose7, "cx": cx,
            "obj_v0": {"lin": float(np.linalg.norm(vo[:3])), "ang": float(np.linalg.norm(vo[3:]))},
            "D1": s["t_near"] - 1, "D2": min(s["t_far"], s["t_r"] - Dsg.M)}


# ---------------- G1 停下点的审阅（看过 7 例之后修订的增量重放判据；CLAUDE.md"G1 停下点的审阅"） ----------------
G1_LINE = 1e-4                                  # 0.1 毫米（米）：联合标记与离桌前早期分叉的线
G1_TOL_POS, G1_TOL_ROT = 1e-12, 1e-6            # 局部检查的容差（米、弧度；沿用 EefTarget 1a）
G1_FIRST = (1e-12, 1e-9, 1e-7, 1e-6, 1e-4)      # "第一次超过"的门槛（米；含 diag_delta.py 的 1e-7）
G1_CASES7 = ((I1, "demo_0", 2), (I1, "demo_19", 6), (I7, "demo_32", 7), (I2, "demo_5", 13), (I2, "demo_17", 38), (I2, "demo_24", 10),
             (I2, "demo_44", 3))                # 上次超出 0.1 毫米排查线的 7 例
G1_FLAG_WHY = ("A 终态失败", "TCP 差 > 0.1 毫米", "物体差 > 0.1 毫米", "接触后早期分叉")


def g1_local_check(p_c, R_c, a, gp, go, grip, R_prev0):
    """逐帧局部检查：用每一步执行前控制器读到的 grip site 位姿 (p_c, R_c) 与送入的增量 a 正向重建目标——
    p̂ = p_c + 0.05·a_pos；R̂ = Exp(0.5·a_rot)·R_c，a_rot 三维恰好全为 0 时 R̂ = 读回的上一步目标朝向 go[t − 1]（第 0 步用 R_prev0）——
    与读回的 goal_pos / goal_ori 比较（位置按每步的欧氏距离）。另查有限值、平移与旋转每一分量 |a| ≤ 1、夹爪维等于命令的夹爪维 grip。"""
    from cerebel.actions import POS_SCALE, ROT_SCALE, exp_so3, rot_angle
    p_c, R_c, a, gp, go = (np.asarray(x, dtype=np.float64) for x in (p_c, R_c, a, gp, go))
    T = len(a)
    pe, re_, zs, missing = np.zeros(T), np.zeros(T), [], False
    for t in range(T):
        P = p_c[t] + POS_SCALE * a[t, :3]
        if np.all(a[t, 3:6] == 0.0):
            zs.append(t)
            prev = go[t - 1] if t > 0 else (None if R_prev0 is None else np.asarray(R_prev0, dtype=np.float64))
            if prev is None:                        # 第 0 步零旋转却没有"之前的目标朝向"：不能核对，记为不通过
                missing, R = True, None
            else:
                R = prev
        else:
            R = exp_so3(ROT_SCALE * a[t, 3:6]) @ R_c[t]
        pe[t] = np.linalg.norm(P - gp[t])
        re_[t] = np.inf if R is None else rot_angle(R, go[t])
    finite = bool(all(np.isfinite(x).all() for x in (p_c, R_c, a, gp, go)))
    ap_, ar_ = float(np.abs(a[:, :3]).max()), float(np.abs(a[:, 3:6]).max())
    grip_eq = bool(np.array_equal(a[:, 6], np.asarray(grip, dtype=np.float64)))
    ok = bool(finite and not missing and pe.max() <= G1_TOL_POS and re_.max() < G1_TOL_ROT and ap_ <= 1.0 and ar_ <= 1.0 and grip_eq)
    return {"ok": ok, "pos_max_m": float(pe.max()), "rot_max_rad": float(re_.max()), "zero_rot": len(zs), "zero_rot_steps": zs,
            "missing_prev0": missing, "finite": finite, "a_pos_max": ap_, "a_rot_max": ar_, "gripper_equal": grip_eq}


def g1_first_over(dv, thr):
    idx = np.where(dv > thr)[0]
    return int(idx[0]) if len(idx) else None


def g1_cmp(dv, ov, s):
    """一组对比（A/O、B/O 或 A/B）。dv：逐步 TCP 差（米；下标 t = 第 t 步执行前）；ov：逐步被操作物体位置差（米；下标 t = 执行后的 s_(t+1)）。
    字段与 diag_delta.py 相同（逐位核对用），另加三个阶段（t < t_lift、[t_lift, t_r)、t ≥ t_r）的最大差。"""
    tl, tr = s["t_lift"], s["t_r"]
    mx = lambda v: float(1000 * v.max()) if len(v) else None
    out = {"tcp_max_mm": float(1000 * dv.max()), "tcp_argmax": int(dv.argmax()), "obj_max_mm": float(1000 * ov.max()),
           "first_tcp_gt": {f"{thr:g}": g1_first_over(dv, thr) for thr in G1_FIRST},
           "first_obj_gt": {f"{thr:g}": g1_first_over(ov, thr) for thr in G1_FIRST},
           "tcp_at_t0_m": float(dv[0]),
           "tcp_max_before_tr_mm": float(1000 * dv[:tr].max()), "tcp_max_from_tr_mm": float(1000 * dv[tr:].max()),
           "obj_max_before_tr_mm": float(1000 * ov[:tr].max()), "obj_max_from_tr_mm": float(1000 * ov[tr:].max()),
           "tcp_max_before_tlift_mm": float(1000 * dv[:tl].max())}
    out["phases"] = {k: {"tcp_max_mm": mx(dv[a:b]), "obj_max_mm": mx(ov[a:b])}
                     for k, a, b in (("pre_lift", 0, tl), ("carry", tl, tr), ("release", tr, len(dv)))}
    return out


def g1_replay(rp, flat0, fixtures, cmds):
    """从 s_0 重新起步后执行 cmds：setup_mid（设施、扁平状态、update(force=True)、G、qacc_warmstart = 0）→ sync → run。
    与 p4_delta_replay、diag_delta.py 的 replay 相同；另读同步后控制器的目标朝向（只读）。→ (run, tcp [T, 3], tcp_mat [T, 3, 3], 同步后的目标朝向)。"""
    from cerebel.demogen.replay import GRIPPER_OPEN, step_rows
    rp.setup_mid(flat0, fixtures, GRIPPER_OPEN)
    rp.sync()
    R0 = np.array(rp.poses()["goal_R"], dtype=np.float64)
    rd = rp.run(cmds)
    rows, _ = step_rows(rd["rec"], rd["step0"], len(cmds))
    return rd, rd["rec"]["tcp_pos"][rows], rd["rec"]["tcp_mat"][rows], R0


def g1_Rc_forward(rp, flats, T):
    """补核用：把存档的 s_t 设回仿真、forward 后读控制器的 grip site（与记录器第 0 个子步、set_goal 读到的是同一个量）→ (R_c [T, 3, 3], p_c [T, 3])。"""
    ph = rp.scene.physics
    P, R = np.zeros((T, 3)), np.zeros((T, 3, 3))
    for t in range(T):
        ph.set_flat_state(flats[t])
        P[t], R[t] = ph.controller_eef_pose()
    return R, P


def g1_sha(x):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()[:16]


G1_KEEP = None                                  # 步 2（固化个例的子步证据）用：设成 dict 时，g1_delta_eval 把 O、A、B 的数组与记录留在里面（默认 None，不留）


def g1_delta_eval(cost, s, goal, fixtures, pose7, rp_d, flats, a_d, cmds, tcp_O, Rc_O, gp_O, go_O, R0_O, succ_O, tag, k_O=math.inf, rec_O=None,
                  step0_O=None):
    """修订后的增量重放判据（共同合格的示教；第二次修订之后冻结）。O = 生成轨迹本身；A = 增量模式、增量标签、从 s_0 开环重放；
    B = 同样的绝对命令从 s_0 重新起步。
    硬停（写 hardstops_rev2/ 后 SystemExit）：O、A 的逐帧局部检查（含非有限值）；补核时 forward 读出的 p_c 与存档的 TCP 不同；
    无接触段的早期分叉——存在 t ≤ k 且 t < t_lift，使 A 对 O 的 TCP 差 > 0.1 毫米（k = O 正式重放里第一个机器人–外界接触所在的步，见
    replay.contact_boundary；补核时没有 k，按 k = ∞）。
    联合标记（不停、不改变分类）：A 终态失败；全程 A 对 O 的 TCP 差 > 0.1 毫米；被操作物体位置差 > 0.1 毫米；接触后早期分叉
    （t < t_lift 的第一次超线发生在 t > k）。被标记的、以及任何 t < t_lift 超线的都补做 B；t < t_lift 超线的另做专项诊断（O、A、B 各自第一次外界接触、
    超线之前的接触与穿透）。Rc_O = None（补核）：A 重放之后由存档的 s_t forward 读出。
    → {"old"（与 p4_delta_replay 相同的四项）, 局部检查, k, 早期分叉, 联合标记, 对比}。"""
    import time
    from cerebel.demogen.replay import Replayer, early_divergence, first_robot_contact, robot_contact_summary
    from cerebel.envs.libero import task_id_by_name
    T, tl = s["T"], s["t_lift"]
    t0 = time.perf_counter()
    rdA, tA, RA, R0A = g1_replay(rp_d, flats[0], fixtures, a_d)
    succA = bool(rp_d.check(goal))
    dA = np.linalg.norm(tA - tcp_O, axis=1)
    old = {"success": succA, "tcp_dev_mm_median": float(1000 * np.median(dA)), "tcp_dev_mm_max": float(1000 * dA.max()),
           "obj_end_dev_mm": float(1000 * np.linalg.norm(pose7(rdA["flats"][-1])[:3] - pose7(flats[-1])[:3]))}
    ev = {"old": old, "Rc_from": "recorder"}
    hard = []
    if Rc_O is None:
        Rc_O, Pf = g1_Rc_forward(rp_d, flats, T)
        ev["Rc_from"] = "forward"
        ev["p_c_forward_equal"] = p4b_same(Pf, tcp_O)
        if not ev["p_c_forward_equal"]:
            hard.append("forward 读出的 p_c 与存档的 TCP 不同")
    ev["Rc_O_sha256"] = g1_sha(Rc_O)
    ev["local_O"] = g1_local_check(tcp_O, Rc_O, a_d, gp_O, go_O, cmds[:, 6], R0_O)
    ev["local_A"] = g1_local_check(tA, RA, a_d, rdA["goal_pos"], rdA["goal_ori"], cmds[:, 6], R0A)
    objO = np.array([pose7(f)[:3] for f in flats[1:]])
    objA = np.array([pose7(f)[:3] for f in rdA["flats"][1:]])
    oA = np.linalg.norm(objA - objO, axis=1)
    ev["early_tcp_mm"] = float(1000 * dA[:tl].max())
    ev["k"] = None if k_O == math.inf else int(k_O)
    ed = early_divergence(dA, tl, k_O, G1_LINE)
    ev["early"] = None if ed is None else {"kind": ed[0], "t_first": ed[1], "k": ev["k"], "tcp_mm_at_first": float(1000 * dA[ed[1]])}
    after = ed is not None and ed[0] == "接触后早期分叉"
    reasons = [w for w, c in zip(G1_FLAG_WHY, (not succA, dA.max() > G1_LINE, oA.max() > G1_LINE, after)) if c]
    ev.update(flag=bool(reasons), flag_reasons=reasons, success={"O": bool(succ_O), "A": succA, "B": None}, cmp={"A/O": g1_cmp(dA, oA, s)})
    cost["delta"][0] += 1
    cost["delta"][1] += time.perf_counter() - t0
    if not ev["local_O"]["ok"]:
        hard.append("O 的逐帧局部检查")
    if not ev["local_A"]["ok"]:
        hard.append("A 的逐帧局部检查")
    if ed is not None and ed[0] == "无接触段的早期分叉":
        hard.append("无接触段的早期分叉")
    rdB = None
    if reasons or ed is not None:
        t0 = time.perf_counter()
        rpB = Replayer(task_id_by_name(s["task"]), control="absolute")
        rdB, tB, _, _ = g1_replay(rpB, flats[0], fixtures, cmds)
        succB = bool(rpB.check(goal))
        rpB.close()
        objB = np.array([pose7(f)[:3] for f in rdB["flats"][1:]])
        ev["success"]["B"] = succB
        ev["cmp"]["B/O"] = g1_cmp(np.linalg.norm(tB - tcp_O, axis=1), np.linalg.norm(objB - objO, axis=1), s)
        ev["cmp"]["A/B"] = g1_cmp(np.linalg.norm(tA - tB, axis=1), np.linalg.norm(objA - objB, axis=1), s)
        cost["B"][0] += 1
        cost["B"][1] += time.perf_counter() - t0
    if ed is not None:                      # 专项诊断：O、A、B 各自第一次外界接触，超线之前（重放步 < t1）的机器人–外界接触与穿透
        t1, dg = ed[1], {}
        for who, rec_, st0_ in (("O", rec_O, step0_O), ("A", rdA["rec"], rdA["step0"]), ("B", rdB["rec"], rdB["step0"])):
            dg[who] = None if rec_ is None else {"first": first_robot_contact(rec_, st0_, T), "before_first_exceed": robot_contact_summary(rec_, st0_, T, t1)}
        key = lambda f: None if f is None else (f["step"], f["substep"])
        fo = dg["O"]["first"] if dg["O"] else None
        for who in ("A", "B"):
            fw = dg[who]["first"]
            dg[f"{who}_earlier_than_O"] = None if fo is None or fw is None else key(fw) < key(fo)
            dg[f"{who}_other_differs"] = None if fo is None or fw is None else (fw["robot"], fw["other"]) != (fo["robot"], fo["other"])
        ev["early"]["contacts"] = dg
    if G1_KEEP is not None:
        G1_KEEP.update(flats_O=flats, flats_A=rdA["flats"], flats_B=None if rdB is None else rdB["flats"], tcp_O=tcp_O, tcp_A=tA,
                       tcp_B=None if rdB is None else tB, rec_O=rec_O, rec_A=rdA["rec"], rec_B=None if rdB is None else rdB["rec"],
                       step0=(step0_O, rdA["step0"], None if rdB is None else rdB["step0"]), Rc_O=Rc_O, gp_O=gp_O, go_O=go_O, R0_O=R0_O,
                       a_d=a_d, cmds=cmds, A_goal=(rdA["goal_pos"], rdA["goal_ori"], RA, R0A))
    if hard:
        hp = G1_DIR / "hardstops_rev2"
        hp.mkdir(parents=True, exist_ok=True)
        with open(hp / f"{s['task']}__{s['demo']}__{tag:02d}.json", "x") as f:
            f.write(json.dumps({"hard": hard, **ev}, ensure_ascii=False, default=float))
        raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {tag}：硬停（{'、'.join(hard)}），停下（判据已冻结：查代码、状态恢复与观测对齐）")
    return ev


def g1_attempt(ctx, sc, req, k_att, meta):
    """一个请求（G1 的代码路径）：落稳有效性 → 名义窗口 → 暂停式推进重放（补救失败则诊断续跑）→ 全部筛选（实际窗口）→ 两类标签与分级
    → 归类；共同合格的做增量重放（修订后的判据：逐帧局部检查与无接触段的早期分叉硬停，联合标记不停、不改变分类；见 g1_delta_eval）。
    每个执行了重放的请求都记接触边界 k（contact_k，null = ∞）与第一次机器人–外界接触。
    → (row, arr 或 None)。meta：写进 row 的请求信息。"""
    import time
    from cerebel.actions import POS_SCALE, ROT_SCALE, log_so3
    from cerebel.demogen import design as Dsg
    from cerebel.demogen.labels import command_at
    from cerebel.demogen.pause import PauseSchedule, pause_segments
    s, goal, rp, rp_d, pose7 = sc["s"], sc["goal"], sc["rp"], sc["rp_d"], sc["pose7"]
    T, tl = s["T"], s["t_lift"]
    row = {**meta, "task": s["task"], "demo": s["demo"], "text": s["text"], "attempt": k_att, "requested": [float(v) for v in req],
           "source_faithful": sc["faithful"], "source_grasp": sc["grasp"], "obj_v0": sc["obj_v0"],
           "reasons": [], "accepted": False, "accepted_claude": False, "accepted_cap5": False}
    t0 = time.perf_counter()
    st = setup_source(rp, s, goal, tuple(req), seed=0, sync=True, settle=10, gripper_open=True)
    row["valid"], row["why"] = bool(st["valid"]), st["why"]
    if st["d_A"] is not None:
        row["achieved"] = [float(v) for v in st["d_A"]]
        row["dz"] = st["dz"]
    if not st["valid"]:
        row.update(category="挪动无效", first_reason="挪动无效", all_reasons=["挪动无效"])
        ctx.cost["setup_only"][0] += 1
        ctx.cost["setup_only"][1] += time.perf_counter() - t0
        return row, None
    d_A = np.asarray(st["d_A"], dtype=np.float64)
    L = Dsg.window_len(d_A)
    f1, f2 = bool(Dsg.window1_fits(s, L)), bool(Dsg.window2_fits(s, tl, s["t_r"], L))
    row.update(L1=L, L2=L, fit1=f1, fit2=f2)
    if not (f1 and f2):
        row.update(category="窗口放不下", first_reason="窗口放不下", all_reasons=["窗口放不下"])
        ctx.cost["setup_only"][0] += 1
        ctx.cost["setup_only"][1] += time.perf_counter() - t0
        return row, None
    sch = PauseSchedule(T, d_A, L, tl, sc["D1"], sc["D2"])
    cmds, labs, offs, a_pre, Rcs = np.zeros((T, 7)), np.zeros((T, 10)), np.zeros((T, 2)), np.zeros((T, 3)), np.zeros((T, 3, 3))

    def choose(t):
        p_c, R_c = rp.controller_pose()
        Rcs[t] = R_c

        def legal(o):
            c, _ = command_at(s["labels"][t], o)
            a = (rp.scene.target_to_world(c)[0] - p_c) / POS_SCALE
            m = float(np.abs(a).max())
            return m <= 1.0, m
        o = sch.step(t, legal)
        c, lb = command_at(s["labels"][t], o)
        cmds[t], labs[t], offs[t] = c, lb, o
        a_pre[t] = (rp.scene.target_to_world(c)[0] - p_c) / POS_SCALE
        return c

    def after(t, gp, go):
        if np.abs(log_so3(np.asarray(go) @ np.asarray(Rcs[t]).T) / ROT_SCALE).max() > 1.0:
            sch.mark_rotation(t)

    run = rp.run_adaptive(T, choose, after=after, t_close=s["t_c"])
    from cerebel.demogen.replay import contact_boundary, first_robot_contact
    k_O = contact_boundary(run["rec"], run["step0"], T)        # 接触边界（第二次修订）；记录缺失或步号对不齐就报错
    row["contact_k"] = None if k_O == math.inf else int(k_O)
    row["first_contact"] = first_robot_contact(run["rec"], run["step0"], T)
    sm = sch.summary()
    L1a, L2a = sm["L1_act"], sm["L2_act"]
    if L1a is None or L2a is None or L1a > sc["D1"] or tl + L2a > sc["D2"]:
        raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {k_att} 的窗口没有按时完成（{sm}），停下")
    ev = p4_judge(sc["cx"], row, run, cmds, labs, offs, L1a, L2a, st["poses"]["after_hold"]["goal_R"])
    a_d, g_pos, g_rot, tcp0 = ev["a_d"], ev["g_pos"], ev["g_rot"], ev["tcp0"]
    if not p4b_same(a_pre, a_d[:, :3]):
        raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {k_att}：发命令前算的平移候选标签与事后的 delta_labels 不同，停下")
    ctx.cost["run"][0] += 1
    ctx.cost["run"][1] += time.perf_counter() - t0
    seg, interp = pause_segments(T, tl, sch.n1, sch.n2, L, L2a)
    arr = {"flats": run["flats"], "eef_target": labs, "delta": a_d, "commands": cmds, "offset": offs, "tcp": tcp0,
           "grade_pos": g_pos, "grade_rot": g_rot, "segment_id": seg.astype("S1"), "is_interpolated": interp,
           "obj0_src": pose7(sc["states"][0]), "obj0_new": pose7(run["flats"][0]), "n1": sch.n1, "n2": sch.n2, "paused": sch.paused,
           "cand_adv": np.array([sch.cand.get(t, {}).get("advance", np.nan) for t in range(T)]),
           "cand_hold": np.array([sch.cand.get(t, {}).get("hold", np.nan) for t in range(T)]),
           "goal_pos": run["goal_pos"], "goal_ori": run["goal_ori"]}
    row["L1_act"], row["L2_act"] = L1a, L2a
    row["pause"] = {**sm, "pause_steps": np.where(sch.paused)[0].tolist(),
                    "out_pos": int((np.abs(a_d[:, :3]) > 1).any(axis=1).sum()), "out_rot": int((np.abs(a_d[:, 3:6]) > 1).any(axis=1).sum()),
                    "deadline": [sc["D1"], sc["D2"]], "slack_used": [L1a - L, L2a - L], "slack": [sc["D1"] - L, sc["D2"] - (tl + L)]}
    rescue_ok = sm["failed"] is None
    if not rescue_ok:
        f = sm["failed"]
        a = a_d[f["step"]]
        ax = ("x", "y", "z")[int(np.argmax(np.abs(a[:3])))] if np.abs(a[:3]).max() > 1 else ("rx", "ry", "rz")[int(np.argmax(np.abs(a[3:6])))]
        row["rescue_fail"] = {**f, "axis": ax, "value": float(np.abs(a[:6]).max())}
    if rescue_ok and (g_pos.max() >= 2 or g_rot.max() >= 2):
        raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {k_att}：补救成功却有 |a| > 1 的步，停下")
    cat = "物理拒绝" if not row["accepted"] else (G1_COMMON if rescue_ok else G1_ABS)
    allr = ([row["rescue_fail"]["reason"]] if not rescue_ok else []) + list(row["reasons"])
    row.update(category=cat, all_reasons=allr, first_reason=allr[0] if allr else None, rescue_ok=rescue_ok)
    row["delta_replay"] = None
    if cat == G1_COMMON:                    # 修订后的判据（G1 停下点的审阅）：局部检查与早期分叉硬停；联合标记不停、不改变分类
        from cerebel.demogen.replay import step_rows
        rows_, _ = step_rows(run["rec"], run["step0"], T)
        ev = g1_delta_eval(ctx.cost, s, goal, sc["fixtures"], pose7, rp_d, run["flats"], a_d, cmds, tcp0, run["rec"]["tcp_mat"][rows_],
                           run["goal_pos"], run["goal_ori"], st["poses"]["after_hold"]["goal_R"], row["success"], k_att,
                           k_O=k_O, rec_O=run["rec"], step0_O=run["step0"])
        row["delta_replay"] = ev.pop("old")
        row["delta_check"] = ev
    return row, arr


def g1_regression(args):
    """步 2：用 G1 的代码路径、P4 的请求，重跑 P4 共同集合 69 条与 P4b 的 44 条，与 P4 / P4b 的轨迹文件和筛选字段逐个比较。按指令分份。"""
    path = G1_DIR / f"regression{args.tag}_part{args.part}of{args.nparts}.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    G1_DIR.mkdir(parents=True, exist_ok=True)
    common, rescue = p4b_targets()
    p4b_rows = {(r["text"], r["demo"], r["attempt"]): r for r in json.load(open(OUT / "p4b/results.json"))["rescue"]}
    targets = {**{k: ("P4", v) for k, v in common.items()}, **{k: ("P4b", p4b_rows[k]) for k in rescue}}
    srcs = g1_sources()
    idx = {(s["text"], s["demo"]): i for i, s in enumerate(srcs)}
    p4s = p4_sources()
    ctx, out = G1Ctx(), []
    for si, s in enumerate(p4s):
        if si * args.nparts // len(p4s) != args.part:
            continue
        mine = sorted(k[2] for k in targets if k[:2] == (s["text"], s["demo"]))
        if not mine:
            continue
        sc = g1_source_ctx(ctx, s)
        print(f"[G1 回归 {SHORT[s['text']]} {s['demo']}] 零偏移与 group_DG.json 相同；请求 {mine}", flush=True)
        for k_att in mine:
            key = (s["text"], s["demo"], k_att)
            src, ref = targets[key]
            row, arr = g1_attempt(ctx, sc, tuple(ref["requested"]), k_att, {"i": idx[(s["text"], s["demo"])], "regression_of": src})
            if src == "P4":
                fpath = OUT / "p4/accepted" / f"{s['task']}__{s['demo']}__{k_att:02d}.npz"
                want_cat = G1_COMMON
            else:
                sub = "accepted" if ref["common"] else "diagnostic"
                fpath = OUT / "p4b" / sub / f"{s['task']}__{s['demo']}__{k_att:02d}.npz"
                want_cat = G1_COMMON if ref["common"] else G1_ABS
            zf = np.load(fpath)
            chk = {}
            for k in G1_ARRAYS:
                if k in zf.files:
                    chk[f"arr:{k}"] = p4b_same(arr[k], zf[k])
                else:                                           # P4 的文件没有 n1 / n2 / 暂停标记：应为"不暂停"
                    T, L, tl = s["T"], row["L1"], s["t_lift"]
                    exp = {"n1": np.array([min(t, L) for t in range(tl)] + [L] * (T - tl), dtype=int),
                           "n2": np.array([0] * tl + [min(t - tl, L) for t in range(tl, T)], dtype=int),
                           "paused": np.zeros(T, dtype=bool)}[k]
                    chk[f"arr:{k}"] = p4b_same(arr[k], exp)
            new = json.loads(json.dumps({k: row.get(k) for k in P4B_FIELDS}, default=float))
            chk.update({f"row:{k}": new[k] == ref.get(k) for k in P4B_FIELDS})
            chk["category"] = row["category"] == want_cat
            bad = [k for k, v in chk.items() if not v]
            out.append({"task": s["task"], "demo": s["demo"], "text": s["text"], "attempt": k_att, "from": src, "file": str(fpath.relative_to(ROOT)),
                        "category": row["category"], "checks": chk, "delta_check": row.get("delta_check")})
            print(f"  [{SHORT[s['text']]} {s['demo']} 尝试 {k_att}（{src}）] {row['category']}；核对 {len(chk)} 项"
                  + ("全部相同" if not bad else f"不同：{bad}"), flush=True)
            if bad:
                path.write_text(json.dumps({"rows": out, "stopped": True}, ensure_ascii=False, default=float))
                raise SystemExit("G1 回归与 P4 / P4b 不同，停下")
    ctx.close()
    path.write_text(json.dumps({"rows": out, "cost": ctx.cost}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


def g1_regression_merge(args):
    path = G1_DIR / f"regression{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    rows, cost = [], {}
    for f in sorted(G1_DIR.glob(f"regression{args.tag}_part*of*.json")):
        j = json.load(open(f))
        if j.get("stopped"):
            raise SystemExit(f"{f} 是中途停下的，停下")
        rows += j["rows"]
        for k, (n, t) in j["cost"].items():
            c = cost.setdefault(k, [0, 0.0])
            c[0] += n
            c[1] += t
    keys = {(r["text"], r["demo"], r["attempt"]) for r in rows}
    ok = len(rows) == 113 == len(keys) and all(all(r["checks"].values()) for r in rows)
    summ = {"n": len(rows), "all_equal": ok, "from": {k: sum(r["from"] == k for r in rows) for k in ("P4", "P4b")},
            "category": {c: sum(r["category"] == c for r in rows) for c in G1_CATS}, "checks_per_row": len(rows[0]["checks"]) if rows else 0,
            "cost": cost}
    dcs = [r["delta_check"] for r in rows if r.get("delta_check")]
    if dcs:                                 # 修订后的判据（tag 不为空的回归）：局部检查与联合标记的汇总
        summ["delta_check"] = {"n": len(dcs), "local_O_ok": sum(x["local_O"]["ok"] for x in dcs), "local_A_ok": sum(x["local_A"]["ok"] for x in dcs),
                               "O_pos_max_m": max(x["local_O"]["pos_max_m"] for x in dcs), "O_rot_max_rad": max(x["local_O"]["rot_max_rad"] for x in dcs),
                               "A_pos_max_m": max(x["local_A"]["pos_max_m"] for x in dcs), "A_rot_max_rad": max(x["local_A"]["rot_max_rad"] for x in dcs),
                               "early_tcp_mm_max": max(x["early_tcp_mm"] for x in dcs), "flagged": sum(x["flag"] for x in dcs),
                               "early_divergence": sum(x.get("early") is not None for x in dcs),
                               "k_none": sum("k" in x and x["k"] is None for x in dcs),
                               "k_range": [min((x["k"] for x in dcs if x.get("k") is not None), default=None),
                                           max((x["k"] for x in dcs if x.get("k") is not None), default=None)],
                               "flagged_cases": [f"{SHORT[r['text']]} {r['demo']} 尝试 {r['attempt']}：{'、'.join(r['delta_check']['flag_reasons'])}"
                                                 for r in rows if r.get("delta_check") and r["delta_check"]["flag"]]}
    path.write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(summ, ensure_ascii=False))
    if not ok:
        raise SystemExit("G1 回归不全部相同，停下")


def g1_run(args):
    """步 3：全量生成（按来源连续分份）。每条来源写 sources/<i>.json（最后写；存在即已完成，续跑时跳过）。"""
    import time
    outdir = Path(args.outdir) if args.outdir else G1_DIR
    reqs, h = g1_load_requests()
    srcs = g1_sources()
    if [(x["task"], x["demo"]) for x in reqs["sources"]] != [(s["task"], s["demo"]) for s in srcs]:
        raise SystemExit("请求表的来源与当前候选不同，停下")
    only = {int(v) for v in args.sources.split(",")} if args.sources else None
    (outdir / "sources").mkdir(parents=True, exist_ok=True)
    for sub in ("common", "absolute_only"):
        (outdir / "npz" / sub).mkdir(parents=True, exist_ok=True)
    byi = {}
    for q in reqs["requests"]:
        byi.setdefault(q["i"], []).append(q)
    ctx = G1Ctx()
    for i, s in enumerate(srcs):
        if (only is not None and i not in only) or (only is None and i * args.nparts // len(srcs) != args.part):
            continue
        spath = outdir / "sources" / f"{i:03d}.json"
        if spath.exists():
            print(f"[G1 {i:03d} {SHORT[s['text']]} {s['demo']}] 已完成，跳过", flush=True)
            continue
        t_src = time.perf_counter()
        c0 = {k: list(v) for k, v in ctx.cost.items()}
        sc = g1_source_ctx(ctx, s)
        rows, ncom = [], 0
        qs = sorted(byi[i], key=lambda q: q["j"])
        assert [q["j"] for q in qs] == list(range(G1_N))
        for q in qs:
            if ncom >= G1_QUOTA:
                break
            row, arr = g1_attempt(ctx, sc, q["offset"], q["j"], {"i": i, "j": q["j"], "seed": q["seed"], "r": q["r"], "theta": q["theta"]})
            if row["category"] in (G1_COMMON, G1_ABS):
                sub = "common" if row["category"] == G1_COMMON else "absolute_only"
                np.savez_compressed(outdir / "npz" / sub / f"{s['task']}__{s['demo']}__{q['j']:02d}.npz", **arr)
            ncom += row["category"] == G1_COMMON
            rows.append(row)
            print(f"  [{i:03d} {SHORT[s['text']]} {s['demo']} j{q['j']:02d}] r {1000 * q['r']:.1f} 毫米：{row['category']}"
                  + (f"（{row['first_reason']}）" if row["category"] != G1_COMMON and row.get("first_reason") else "")
                  + (f"，暂停 {row['pause']['n_pause']}" if "pause" in row else ""), flush=True)
        cost = {k: [ctx.cost[k][0] - c0[k][0], ctx.cost[k][1] - c0[k][1]] for k in ctx.cost}
        rec = {"i": i, "task": s["task"], "demo": s["demo"], "text": s["text"], "requests_sha256": h, "criterion": "rev2", "faithful": sc["faithful"],
               "grasp": sc["grasp"], "fallback": sc["fallback"], "executed": len(rows), "unexecuted": G1_N - len(rows), "common": ncom,
               "counts": {c: sum(r["category"] == c for r in rows) for c in G1_CATS}, "rows": rows,
               "timing": {"wall": time.perf_counter() - t_src, "cost": cost}}
        tmp = spath.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, default=float))
        tmp.rename(spath)
        print(f"[G1 {i:03d} {SHORT[s['text']]} {s['demo']}] 执行 {len(rows)}，共同合格 {ncom}，只在绝对模式下合格 {rec['counts'][G1_ABS]}，"
              f"{rec['timing']['wall']:.0f} 秒", flush=True)
    ctx.close()


def g1_done_records(d=None):
    """sources/ 里已完成的来源记录 {i: rec}。"""
    d = d or G1_DIR
    return {int(f.stem): json.load(open(f)) for f in sorted((d / "sources").glob("*.json"))}


def g1_diag_same(dc, row, arr, s, ref):
    """7 例：与 diag/delta_replay_cases.jsonl 的一条逐位比较（JSON 往返后相等）→ 不同的项的列表。"""
    rt = lambda x: json.loads(json.dumps(x))
    new = {"t_c": s["t_c"], "t_lift": s["t_lift"], "t_r": s["t_r"], "T": s["T"], "L1_act": row["L1_act"], "L2_act": row["L2_act"],
           "n_pause": row["pause"]["n_pause"], "zero_rot": row["zero_rot"], "max_abs_a_pos": float(np.abs(arr["delta"][:, :3]).max()),
           "max_abs_a_rot": float(np.abs(arr["delta"][:, 3:6]).max()),
           "success": {"orig": row["success"], "A_delta": dc["success"]["A"], "B_abs_restart": dc["success"]["B"]}}
    bad = [k for k, v in new.items() if rt(v) != ref[k]]
    for dk, mk in (("A_delta_vs_orig", "A/O"), ("B_absrestart_vs_orig", "B/O"), ("A_vs_B", "A/B")):
        if mk not in dc["cmp"]:
            bad.append(f"{mk}（没有做）")
            continue
        bad += [f"{mk}:{k}" for k in ref[dk] if rt(dc["cmp"][mk][k]) != ref[dk][k]]
    return bad


def g1_check16(args):
    """修订后的步 2：上次超线的 7 例 + 9 条正常对照（每条指令在已完成的来源里按来源序号、尝试号排序的前 3 条共同合格示教），用 G1 的代码路径重新生成。
    核对：都是共同合格；O、A 局部检查与早期分叉检查通过（不通过时 g1_attempt 已硬停）；forward 读出的 R_c 与记录器的 tcp_mat 逐位相同；
    7 例全部被联合标记，A/O、B/O（与 A/B）的各项与 diag 逐位相同；9 条对照的 row 字段与轨迹数组与存档逐位相同。"""
    path = G1_DIR / "check16.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    reqs, _ = g1_load_requests()
    srcs = g1_sources()
    idx = {(s["text"], s["demo"]): i for i, s in enumerate(srcs)}
    byij = {(q["i"], q["j"]): q for q in reqs["requests"]}
    diag = {}
    for line in open(G1_DIR / "diag" / "delta_replay_cases.jsonl"):
        x = json.loads(line)
        diag[x["case"]] = x
    done = g1_done_records()
    cases = [("7 例", idx[(t, d_)], j) for t, d_, j in G1_CASES7]
    for t in (I1, I7, I2):
        lst = sorted((rec["i"], r["j"]) for rec in done.values() if rec["text"] == t for r in rec["rows"] if r["category"] == G1_COMMON)
        cases += [("对照", i, j) for i, j in lst[:3]]
    cases.sort(key=lambda c: (c[1], c[2]))
    ctx, out, sc, cur = G1Ctx(), [], None, None
    for kind, i, j in cases:
        s = srcs[i]
        if cur != i:
            sc, cur = g1_source_ctx(ctx, s), i
        q = byij[(i, j)]
        row, arr = g1_attempt(ctx, sc, q["offset"], j, {"i": i, "j": j, "seed": q["seed"], "r": q["r"], "theta": q["theta"]})
        name = f"{SHORT[s['text']]} {s['demo']} j{j}"
        chk = {"common": row["category"] == G1_COMMON}
        dc = row.get("delta_check")
        if dc:
            Rf, Pf = g1_Rc_forward(sc["rp_d"], arr["flats"], s["T"])
            chk.update(local_O=dc["local_O"]["ok"], local_A=dc["local_A"]["ok"], early=dc["early_tcp_mm"] <= 1000 * G1_LINE,
                       Rc_forward_equal=g1_sha(Rf) == dc["Rc_O_sha256"], p_c_forward_equal=p4b_same(Pf, arr["tcp"]))
            if kind == "7 例":
                chk["flagged"] = dc["flag"]
                bad = g1_diag_same(dc, row, arr, s, diag[name])
                chk["diag_equal"] = not bad
            else:
                rec = done[i]
                ref = next(r for r in rec["rows"] if r["j"] == j)
                rt = lambda x: json.loads(json.dumps(x, default=float))
                bad = [k for k in ref if rt(row.get(k)) != ref[k]]
                zf = np.load(G1_DIR / "npz" / "common" / f"{s['task']}__{s['demo']}__{j:02d}.npz")
                bad += [f"arr:{k}" for k in zf.files if not p4b_same(arr[k], zf[k])]
                chk["stored_equal"] = not bad
                chk["not_flagged"] = not dc["flag"]          # 只记录（对照未必不被标记）
        else:
            bad = []
        ok = all(v for k, v in chk.items() if k != "not_flagged")
        out.append({"kind": kind, "case": name, "i": i, "j": j, "checks": chk, "diff": bad, "delta_replay": row["delta_replay"],
                    "delta_check": dc})
        print(f"[{kind} {name}] " + ("核对全部通过" if ok else f"**不同**：{[k for k, v in chk.items() if not v]} {bad}")
              + (f"；联合标记 {dc['flag']}（{'、'.join(dc['flag_reasons'])}）" if dc else ""), flush=True)
        if not ok:
            path.write_text(json.dumps({"rows": out, "stopped": True}, ensure_ascii=False, indent=1, default=float))
            raise SystemExit("步 2 的核对与预期不同，停下")
    ctx.close()
    summ = {"n": len(out), "all_ok": True, "flagged_7": sum(r["checks"].get("flagged", False) for r in out if r["kind"] == "7 例"),
            "flagged_controls": sum(not r["checks"].get("not_flagged", True) for r in out if r["kind"] == "对照"),
            "local_O_pos_max_m": max(r["delta_check"]["local_O"]["pos_max_m"] for r in out),
            "local_O_rot_max_rad": max(r["delta_check"]["local_O"]["rot_max_rad"] for r in out),
            "local_A_pos_max_m": max(r["delta_check"]["local_A"]["pos_max_m"] for r in out),
            "local_A_rot_max_rad": max(r["delta_check"]["local_A"]["rot_max_rad"] for r in out),
            "early_tcp_mm_max": max(r["delta_check"]["early_tcp_mm"] for r in out), "cost": ctx.cost}
    path.write_text(json.dumps({"summary": summ, "rows": out}, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(summ, ensure_ascii=False, default=float))


G1_CASE58 = ("put_the_cream_cheese_in_the_bowl", "demo_10", 13)      # 第二次修订的触发个例（#7 demo_10 尝试 13）


def g1_case_demo10(args):
    """第二次修订的步 2：固化 #7 demo_10 尝试 13 的子步证据（只读，不入库；输出 case_demo10_j13/）。用 G1 的代码路径重新生成 O、A、B（记录器开着），
    从原始子步核验 k 与 O、A、B 各自第一次外界接触、第 k 步的接触行数；核对这次碰撞是否符合现有筛选；按 diag_hardstop.py 的算法重算各项，
    与 diag/hardstop_demo10_j13.json 逐位比较；按新规则判定（k < 47 才是接触后早期分叉）。"""
    global G1_KEEP
    from cerebel.demogen.replay import contact_boundary, first_robot_contact, replay_contact_rows, robot_contact_summary
    out = G1_DIR / "case_demo10_j13"
    if out.exists():
        raise SystemExit(f"{out} 已存在，不覆盖")
    ref = json.load(open(G1_DIR / "diag" / "hardstop_demo10_j13.json"))
    old_hs = json.load(open(G1_DIR / "hardstops" / f"{G1_CASE58[0]}__{G1_CASE58[1]}__{G1_CASE58[2]:02d}.json"))
    reqs, _ = g1_load_requests()
    srcs = g1_sources()
    i = next(k for k, s in enumerate(srcs) if (s["task"], s["demo"]) == G1_CASE58[:2])
    s, j = srcs[i], G1_CASE58[2]
    q = next(x for x in reqs["requests"] if x["i"] == i and x["j"] == j)
    ctx = G1Ctx()
    sc = g1_source_ctx(ctx, s)
    G1_KEEP = {}
    try:
        row, arr = g1_attempt(ctx, sc, q["offset"], j, {"i": i, "j": j, "seed": q["seed"], "r": q["r"], "theta": q["theta"]})
        K = G1_KEEP
    finally:
        G1_KEEP = None
    T, tc, tl, tr = s["T"], s["t_c"], s["t_lift"], s["t_r"]
    dc = row["delta_check"]
    p7 = sc["pose7"]
    obj = {w: np.array([p7(f)[:3] for f in K[f"flats_{w}"][1:]]) for w in "OAB"}
    fing = {w: np.array([f[1 + 7] - f[1 + 8] for f in K[f"flats_{w}"][1:]]) for w in "OAB"}
    tcp = {w: K[f"tcp_{w}"] for w in "OAB"}

    def stats(dv, ov):                      # 与 diag_hardstop.py 的 stats 相同
        mx = lambda v: float(1000 * v.max()) if len(v) else None
        return {"phases": {k: {"tcp_max_mm": mx(dv[a:b]), "obj_max_mm": mx(ov[a:b])}
                           for k, a, b in (("[0,t_c)", 0, tc), ("[t_c,t_lift)", tc, tl), ("[t_lift,t_r)", tl, tr), ("[t_r,T)", tr, len(dv)))},
                "first_tcp_gt": {f"{t:g}": g1_first_over(dv, t) for t in G1_FIRST}, "first_obj_gt": {f"{t:g}": g1_first_over(ov, t) for t in G1_FIRST}}
    gpA, goA, RA, R0A = K["A_goal"]
    locO = g1_local_check(K["tcp_O"], K["Rc_O"], K["a_d"], K["gp_O"], K["go_O"], K["cmds"][:, 6], K["R0_O"])
    locA = g1_local_check(K["tcp_A"], RA, K["a_d"], gpA, goA, K["cmds"][:, 6], R0A)
    new = {"case": f"#7 {s['demo']} j{j}", "i": i, "T": T, "t_c": tc, "t_lift": tl, "t_r": tr, "requested": q["offset"], "achieved": row["achieved"],
           "n_pause": row["pause"]["n_pause"], "L1_act": row["L1_act"], "L2_act": row["L2_act"],
           "success": {"O": row["success"], "A": dc["success"]["A"], "B": dc["success"]["B"]},
           "local": {k: {kk: v[kk] for kk in ("ok", "pos_max_m", "rot_max_rad")} for k, v in (("O", locO), ("A", locA))},
           "obj_z0_mm": float(1000 * obj["O"][0, 2])}
    for a, b in (("A", "O"), ("B", "O"), ("A", "B")):
        new[f"{a}/{b}"] = stats(np.linalg.norm(tcp[a] - tcp[b], axis=1), np.linalg.norm(obj[a] - obj[b], axis=1))
        new[f"{a}/{b}"]["finger_gap_max_mm"] = float(1000 * np.abs(fing[a] - fing[b]).max())
    new["O_trace"] = [{"t": t, "obj_dz_mm": float(1000 * (obj["O"][t, 2] - obj["O"][0, 2])), "finger_gap_mm": float(1000 * fing["O"][t]),
                       "A_tcp_um": float(1e6 * np.linalg.norm(tcp["A"][t] - tcp["O"][t])), "B_tcp_um": float(1e6 * np.linalg.norm(tcp["B"][t] - tcp["O"][t])),
                       "A_obj_um": float(1e6 * np.linalg.norm(obj["A"][t] - obj["O"][t])), "B_obj_um": float(1e6 * np.linalg.norm(obj["B"][t] - obj["O"][t]))}
                      for t in range(tc - 2, tl + 3)]
    rt = lambda x: json.loads(json.dumps(x))
    diff = [k for k in ref if rt(new.get(k)) != ref[k]]
    diff_old = [k for k in ("Rc_O_sha256", "local_O", "local_A", "early_tcp_mm", "success") if rt(dc[k]) != {**old_hs, "success": {**old_hs["success"], "B": dc["success"]["B"]}}[k]]
    diff_old += [] if rt(dc["cmp"]["A/O"]) == old_hs["cmp"]["A/O"] else ["cmp:A/O"]
    # 子步证据：k、O / A / B 各自第一次外界接触、第 k 步各接触对的行数、超线之前的接触与穿透
    st0 = dict(zip("OAB", K["step0"]))
    recs = {w: K[f"rec_{w}"] for w in "OAB"}
    k = contact_boundary(recs["O"], st0["O"], T)
    ev = {"k": None if k == math.inf else int(k), "first_contact": {w: first_robot_contact(recs[w], st0[w], T) for w in "OAB"}}
    t1 = dc["early"]["t_first"] if dc.get("early") else None
    ev["before_first_exceed"] = {w: robot_contact_summary(recs[w], st0[w], T, t1 if t1 is not None else T) for w in "OAB"}
    names = recs["O"]["classes"]
    for w in "OAB":                         # 第 k 步里每个接触对（含环境之间的）的行数与最大穿透
        r_ = recs[w]
        meta, sub = r_["meta"], r_["contact_sub"]
        rows_k = np.where(meta[:, 0] - st0[w] == ev["k"])[0] if ev["k"] is not None else np.zeros(0, int)
        cnt = {}
        for jj in np.where(np.isin(sub, rows_k))[0]:
            a_, b_ = sorted((names[int(r_["contact_class"][jj, 0])], names[int(r_["contact_class"][jj, 1])]))
            x = cnt.setdefault(f"{a_}–{b_}", {"rows": 0, "max_depth_mm": 0.0, "first_substep": int(meta[sub[jj], 1])})
            x["rows"] += 1
            x["max_depth_mm"] = max(x["max_depth_mm"], 1000 * float(r_["contact_depth"][jj]))
        ev.setdefault("rows_at_k", {})[w] = cnt
        jx, _, _ = replay_contact_rows(r_, st0[w], T)
        ev.setdefault("robot_external_rows_total", {})[w] = int(len(jx))
    # 现有筛选：碰撞是否在过渡窗口之外；放置目标的穿透是否 ≤ 来源值 + 1 毫米
    L1a, L2a = row["L1_act"], row["L2_act"]
    ev["filters"] = {"accepted": row["accepted"], "category": row["category"], "windows": [[0, L1a], [tl, L2a]],
                     "k_in_W1": ev["k"] is not None and ev["k"] < L1a, "k_in_W2": ev["k"] is not None and tl <= ev["k"] < tl + L2a,
                     "violations": row["violations"],
                     "target_pen": [{kk: c_[kk] for kk in ("phase", "gen", "src", "thr", "rule", "ok")} for c_ in row["pen_checks"] if c_["cat"] == "target"]}
    judge = {"k_lt_47": ev["k"] is not None and ev["k"] < 47, "kind": dc["early"]["kind"] if dc.get("early") else None,
             "t_first": t1, "expected_kind": "接触后早期分叉" if (ev["k"] is not None and ev["k"] < 47) else "无接触段的早期分叉"}
    judge["consistent"] = judge["kind"] == judge["expected_kind"] and t1 == 47
    out.mkdir(parents=True)
    np.savez_compressed(out / "attempt.npz", **arr)
    np.savez_compressed(out / "replays.npz", **{f"flats_{w}": K[f"flats_{w}"] for w in "OAB"}, **{f"tcp_{w}": tcp[w] for w in "OAB"})
    (out / "row.json").write_text(json.dumps(row, ensure_ascii=False, default=float))
    res = {"diff_vs_hardstop_demo10_j13": diff, "diff_vs_first_revision_hardstop": diff_old, "evidence": ev, "judge": judge, "recomputed": new,
           "cost": ctx.cost}
    (out / "case.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    ctx.close()
    print(json.dumps({"diff": diff, "diff_old": diff_old, "k": ev["k"], "first_contact": ev["first_contact"], "rows_at_k": ev["rows_at_k"],
                      "filters": {kk: ev["filters"][kk] for kk in ("accepted", "category", "windows", "k_in_W1", "k_in_W2")},
                      "target_pen": ev["filters"]["target_pen"], "judge": judge}, ensure_ascii=False, default=float))
    if diff or diff_old or not judge["consistent"] or not row["accepted"]:
        raise SystemExit("步 2：数值或判定与预期不同，停下")


def g1_recheck(args):
    """修订后的步 3：补核停下前已完成的来源里的共同合格示教（没有 delta_check 的行）。用存档的生成轨迹（npz/common）重跑 A，不重新生成；
    O 的 R_c 由存档的 s_t forward 读出。核对旧指标（A 终态、TCP 差、物体末帧差）逐位复现；局部检查、早期分叉检查不通过就硬停；
    被联合标记的补做 B。按来源连续分份，输出 recheck/part<k>of<n>.json。"""
    out_dir = G1_DIR / "recheck"
    path = out_dir / f"part{args.part}of{args.nparts}.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    out_dir.mkdir(parents=True, exist_ok=True)
    srcs = g1_sources()
    done = g1_done_records()
    todo = sorted(i for i, rec in done.items() if any(r["category"] == G1_COMMON and "delta_check" not in r for r in rec["rows"]))
    ctx, out = G1Ctx(), []
    for k, i in enumerate(todo):
        if k * args.nparts // len(todo) != args.part:
            continue
        s, rec = srcs[i], done[i]
        assert (rec["task"], rec["demo"]) == (s["task"], s["demo"])
        goal = ctx.goal_of[s["text"]]
        _, rp_d = ctx.replayers(s["task"])
        _, mf = source_raw(s["task"], s["demo"])
        fixtures = rp_d.scene.demo_fixture_placement(mf)
        qa, _ = rp_d.scene.physics._free_joint(s["obj"])
        pose7 = lambda flat: np.asarray(flat[1 + qa:1 + qa + 7], dtype=np.float64)
        for r in rec["rows"]:
            if r["category"] != G1_COMMON or "delta_check" in r:
                continue
            z = np.load(G1_DIR / "npz" / "common" / f"{s['task']}__{s['demo']}__{r['j']:02d}.npz")
            ev = g1_delta_eval(ctx.cost, s, goal, fixtures, pose7, rp_d, z["flats"], z["delta"], z["commands"], z["tcp"], None,
                               z["goal_pos"], z["goal_ori"], None, r["success"], r["j"])
            old = json.loads(json.dumps(ev.pop("old")))
            same = old == r["delta_replay"]
            out.append({"i": i, "j": r["j"], "task": s["task"], "demo": s["demo"], "text": s["text"], "attempt": r["j"], "old_equal": same,
                        "old": old, "delta_check": ev})
            print(f"  [{i:03d} {SHORT[s['text']]} {s['demo']} j{r['j']:02d}] 旧指标{'逐位复现' if same else '**不同**'}；局部检查 O {ev['local_O']['ok']}、"
                  f"A {ev['local_A']['ok']}；联合标记 {ev['flag']}" + (f"（{'、'.join(ev['flag_reasons'])}）" if ev["flag"] else ""), flush=True)
            if not same:
                path.write_text(json.dumps({"rows": out, "stopped": True}, ensure_ascii=False, default=float))
                raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {r['j']}：旧指标没有逐位复现（{old} 对 {r['delta_replay']}），停下")
    ctx.close()
    path.write_text(json.dumps({"rows": out, "cost": ctx.cost}, ensure_ascii=False, default=float))
    print(f"写入 {path}（{len(out)} 条）")


def g1_recheck_merge(args):
    path = G1_DIR / "recheck" / "recheck.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    rows, cost = [], {}
    for f in sorted((G1_DIR / "recheck").glob("part*of*.json")):
        j = json.load(open(f))
        if j.get("stopped"):
            raise SystemExit(f"{f} 是中途停下的，停下")
        rows += j["rows"]
        for k, (n, t) in j["cost"].items():
            c = cost.setdefault(k, [0, 0.0])
            c[0] += n
            c[1] += t
    done = g1_done_records()
    want = {(rec["task"], rec["demo"], r["j"]) for rec in done.values() for r in rec["rows"] if r["category"] == G1_COMMON and "delta_check" not in r}
    got = {(r["task"], r["demo"], r["attempt"]) for r in rows}
    dcs = [r["delta_check"] for r in rows]
    summ = {"n": len(rows), "complete": got == want and len(got) == len(rows), "old_equal": sum(r["old_equal"] for r in rows),
            "p_c_forward_equal": sum(x["p_c_forward_equal"] for x in dcs),
            "local_O_ok": sum(x["local_O"]["ok"] for x in dcs), "local_A_ok": sum(x["local_A"]["ok"] for x in dcs),
            "O_pos_max_m": max(x["local_O"]["pos_max_m"] for x in dcs), "O_rot_max_rad": max(x["local_O"]["rot_max_rad"] for x in dcs),
            "A_pos_max_m": max(x["local_A"]["pos_max_m"] for x in dcs), "A_rot_max_rad": max(x["local_A"]["rot_max_rad"] for x in dcs),
            "early_tcp_mm_max": max(x["early_tcp_mm"] for x in dcs), "flagged": sum(x["flag"] for x in dcs),
            "flagged_by_instruction": {SHORT[t]: [sum(r["delta_check"]["flag"] for r in rows if r["text"] == t), sum(r["text"] == t for r in rows)]
                                       for t in (I1, I7, I2)},
            "flag_reasons": {w: sum(w in x["flag_reasons"] for x in dcs) for w in G1_FLAG_WHY},
            "flagged_cases": [f"{SHORT[r['text']]} {r['demo']} j{r['attempt']}：{'、'.join(r['delta_check']['flag_reasons'])}" for r in rows if r["delta_check"]["flag"]],
            "cost": cost}
    path.write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(summ, ensure_ascii=False, default=float))
    if not summ["complete"] or summ["old_equal"] != len(rows):
        raise SystemExit("补核不完整或旧指标没有全部复现，停下")


def g1_resume_check(args):
    """续跑之后的确定性核对（不同就停）：
    (1) 孤立轨迹：npz_orphans/（停在 0.1 毫米排查线时留下的）、npz_orphans2/（第一次续跑被停掉时留下的，含来源 130 的部分），与重新生成的同名轨迹逐数组相同；
    (2) 7 例重新生成后与 diag/delta_replay_cases.jsonl 逐位相同；
    (3) 原设计的续跑核对：rerun_check/ 里从头重跑的 2 条来源（77、130），与 sources/、npz/ 逐位相同（来源文件去掉耗时；
        第二次修订新增的字段 criterion、contact_k、first_contact、delta_check 里的 k 与 early 也去掉，rerun_check 是第一次修订的代码跑的）；
    (4) 来源 58 尝试 13 与第二次修订步 2 的结果（case_demo10_j13/ 的 row.json、attempt.npz）逐位相同。"""
    path = G1_DIR / "resume_check.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    srcs = g1_sources()
    done = g1_done_records()
    res = {"orphans": [], "cases7": [], "rerun": [], "case58": []}

    def npz_diff(a, b):
        return [k for k in a.files if k not in b.files or not p4b_same(a[k], b[k])] + [k for k in b.files if k not in a.files]
    for od in ("npz_orphans", "npz_orphans2"):
        for sub in ("common", "absolute_only"):
            for f in sorted((G1_DIR / od / sub).glob("*.npz")):
                g = G1_DIR / "npz" / sub / f.name
                if not g.exists():
                    res["orphans"].append({"dir": od, "file": f"{sub}/{f.name}", "same": False, "why": "续跑没有生成同名文件"})
                    continue
                bad = npz_diff(np.load(f), np.load(g))
                res["orphans"].append({"dir": od, "file": f"{sub}/{f.name}", "same": not bad, "diff": bad})
    diag = {json.loads(line)["case"]: json.loads(line) for line in open(G1_DIR / "diag" / "delta_replay_cases.jsonl")}
    idx = {(s["text"], s["demo"]): i for i, s in enumerate(srcs)}
    for t, d_, j in G1_CASES7:
        i = idx[(t, d_)]
        s = srcs[i]
        r = next(x for x in done[i]["rows"] if x["j"] == j)
        z = np.load(G1_DIR / "npz" / "common" / f"{s['task']}__{s['demo']}__{j:02d}.npz")
        bad = g1_diag_same(r["delta_check"], r, z, s, diag[f"{SHORT[t]} {d_} j{j}"])
        res["cases7"].append({"case": f"{SHORT[t]} {d_} j{j}", "i": i, "criterion": done[i].get("criterion", "rev1"), "flag": r["delta_check"]["flag"],
                              "same": not bad, "diff": bad})

    def strip(rec):
        rec = json.loads(json.dumps(rec))
        rec.pop("timing", None)
        rec.pop("criterion", None)
        for r in rec["rows"]:
            r.pop("contact_k", None)
            r.pop("first_contact", None)
            if r.get("delta_check"):
                r["delta_check"].pop("k", None)
                r["delta_check"].pop("early", None)
        return rec
    rd = G1_DIR / "rerun_check"
    for f in sorted((rd / "sources").glob("*.json")):
        a, b = strip(json.load(open(f))), strip(json.load(open(G1_DIR / "sources" / f.name)))
        bad = [] if a == b else ["source_json"]
        nf = 0
        for sub in ("common", "absolute_only"):
            for g in sorted((rd / "npz" / sub).glob(f"{a['task']}__{a['demo']}__*.npz")):
                nf += 1
                bad += [f"{sub}/{g.name}:{k}" for k in npz_diff(np.load(g), np.load(G1_DIR / "npz" / sub / g.name))]
        res["rerun"].append({"i": a["i"], "source": f"{SHORT[a['text']]} {a['demo']}", "criterion_main": done[a["i"]].get("criterion", "rev1"),
                             "same": not bad, "diff": bad, "files": nf})
    cd = G1_DIR / "case_demo10_j13"
    i = idx[(I7, G1_CASE58[1])]
    s = srcs[i]
    r = next(x for x in done[i]["rows"] if x["j"] == G1_CASE58[2])
    ref = json.load(open(cd / "row.json"))
    bad = [] if json.loads(json.dumps(r)) == ref else [k for k in set(ref) | set(r) if json.loads(json.dumps(r.get(k))) != ref.get(k)]
    bad += [f"arr:{k}" for k in npz_diff(np.load(cd / "attempt.npz"), np.load(G1_DIR / "npz" / "common" / f"{s['task']}__{s['demo']}__{G1_CASE58[2]:02d}.npz"))]
    res["case58"].append({"case": f"#7 {G1_CASE58[1]} j{G1_CASE58[2]}", "same": not bad, "diff": bad,
                          "early": r["delta_check"].get("early", {}) and {k: r["delta_check"]["early"][k] for k in ("kind", "t_first", "k")}})
    summ = {k: [sum(x["same"] for x in v), len(v)] for k, v in res.items()}
    path.write_text(json.dumps({"summary": summ, **res}, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False))
    bad_all = [(k, x) for k, v in res.items() for x in v if not x["same"]]
    for k, x in bad_all:
        print(f"  不同：{k} {x}")
    if bad_all:
        raise SystemExit("确定性核对有不同，停下")


G1_BANDS = ("[0,2)", "[2,4)", "[4,5)", "[5,6)", "[6,7]")
G1_FAIL_ORDER = ("挪动无效", "窗口放不下", "两种都不合法", "终点逾期", "固定步越界", "旋转越界") + G1_PHYS_ORDER + ("增量重放失败",)


def g1_band(d):
    r = 100 * float(np.linalg.norm(d))
    return 0 if r < 2 else 1 if r < 4 else 2 if r < 5 else 3 if r < 6 else 4


def g1_sector(d):
    th = np.degrees(np.arctan2(d[1], d[0]))
    return int(((th + 22.5) % 360) // 45)


def g1_neff(W):
    return (sum(W.values()) ** 2 / sum(v * v for v in W.values())) if W else 0.0


def g1_report(args):
    """步 4：G1 的报告、results.json、support.json，以及 g1_common.hdf5、g1_absolute_only.hdf5。"""
    import h5py
    import mujoco
    from cerebel import provenance as Pv
    from cerebel.config import Config
    from cerebel.data.libero_goal import split_manifest
    from cerebel.demogen import design as Dg
    from cerebel.demogen import stats as S
    from cerebel.demogen.sources import load_sources

    d = G1_DIR
    if (d / "report.md").exists():
        raise SystemExit(f"{d}/report.md 已存在，不覆盖")
    outs = {"common": DATA_OUT / "g1_common.hdf5", "absolute_only": DATA_OUT / "g1_absolute_only.hdf5"}
    for o in outs.values():
        if o.exists():
            raise SystemExit(f"{o} 已存在，不覆盖")
    reqs, h = g1_load_requests()
    srcs = g1_sources()
    recs = []
    for i in range(len(srcs)):
        f = d / "sources" / f"{i:03d}.json"
        if not f.exists():
            raise SystemExit(f"来源 {i} 没有完成（{f} 不存在），停下")
        recs.append(json.load(open(f)))
        assert recs[-1]["requests_sha256"] == h and (recs[-1]["task"], recs[-1]["demo"]) == (srcs[i]["task"], srcs[i]["demo"])
    rows = [r for rec in recs for r in rec["rows"]]
    T_of = {(s["task"], s["demo"]): s["T"] for s in srcs}
    win = lambda r: T_of[(r["task"], r["demo"])] - 7
    com = [r for r in rows if r["category"] == G1_COMMON]
    abs_ = [r for r in rows if r["category"] == G1_ABS]
    texts = (I1, I7, I2)
    # 修订后的增量重放判据（G1 停下点的审阅）：停下前已完成的来源（用旧代码跑的，timing.cost 里没有 "B"）的共同合格示教，
    # 联合标记与 A/O 指标取自补核 recheck/recheck.json；续跑的来源取自它自己的 delta_check。
    resumed = {rec["i"] for rec in recs if "B" in rec["timing"]["cost"]}
    rcx = {(x["task"], x["demo"], x["attempt"]): x for x in json.load(open(d / "recheck" / "recheck.json"))["rows"]}
    for rec in recs:
        for r in rec["rows"]:
            r["resumed"] = rec["i"] in resumed
            if r["category"] != G1_COMMON:
                continue
            if rec["i"] in resumed:
                assert "delta_check" in r
                r["dc_from"] = "第二次续跑" if rec.get("criterion") == "rev2" else "续跑"
            else:
                x = rcx.pop((r["task"], r["demo"], r["attempt"]))
                assert "delta_check" not in r and x["old_equal"] and x["old"] == r["delta_replay"]
                r["delta_check"], r["dc_from"] = x["delta_check"], "补核"
    if rcx:
        raise SystemExit(f"补核里有 {len(rcx)} 条不在来源记录里，停下")
    L = ["# 示教生成 v2 · G1：全量生成（暂停式推进）\n",
         "设计、筛选、预期与预测见 CLAUDE.md\"G1\"（开跑前提交）。D+G 配置，MuJoCo 3.8.1 默认设置；筛选、标签、暂停规则、实际窗口、诊断续跑全部沿用 P4b。"
         f"请求表 SHA-256 `{h}`。只描述，不做假设检验；不外推到训练结果。\n",
         "**增量重放的判据修订过两次，都在看过个案之后**（CLAUDE.md\"G1 停下点的审阅\"\"G1 续跑离桌前分叉的审阅\"，都在开跑前提交；第二次之后冻结）："
         "原来的\"全程 TCP 差 ≤ 0.1 毫米\"排查线触发后停下；第一次修订后逐帧局部检查与离桌前早期分叉是硬停，联合标记不停、不剔除、不改变分类；"
         "第二次修订把早期分叉的硬停限在 O 第一次机器人–外界接触之前（t ≤ k），接触之后的离桌前超线记为\"接触后早期分叉\"（联合标记）。"
         "修订后的判据不声称满足原线，原线下的结果见第 8 节的敏感性；修订的经过见第 10 节。"
         f"停下前已完成的 {len(recs) - len(resumed)} 条来源的联合标记取自补核（用存档的轨迹重跑 A），"
         f"第一次续跑完成 {sum(1 for rec in recs if rec['i'] in resumed and rec.get('criterion') != 'rev2')} 条，"
         f"第二次续跑完成 {sum(1 for rec in recs if rec.get('criterion') == 'rev2')} 条。\n"]
    data = {"requests_sha256": h, "resumed_sources": sorted(resumed)}

    # ---------------- 1. 验收 ----------------
    L.append("## 1. 验收（既定的两关，按共同合格计）\n")
    L.append("| 指令 | N_k | 共同合格 | 来源覆盖（要求） | N_eff,src（要求） | 只在绝对模式下合格：覆盖 / N_eff | 两类合并：覆盖 / N_eff |")
    L.append("|---|---|---|---|---|---|---|")
    acc = {}
    for t in texts:
        def cov(S_):
            W = {}
            for r in S_:
                if r["text"] == t:
                    W[r["demo"]] = W.get(r["demo"], 0) + win(r)
            return len(W), g1_neff(W)
        c, a, u = cov(com), cov(abs_), cov(com + abs_)
        ok_c, ok_n = c[0] >= G1_COVER[t], c[1] >= G1_NEFF[t]
        acc[SHORT[t]] = {"n": sum(r["text"] == t for r in com), "cover": c[0], "neff": c[1], "cover_ok": ok_c, "neff_ok": ok_n,
                         "abs": {"n": sum(r["text"] == t for r in abs_), "cover": a[0], "neff": a[1]}, "union": {"cover": u[0], "neff": u[1]}}
        L.append(f"| {SHORT[t]} | {G1_NK[t]} | {acc[SHORT[t]]['n']} | {c[0]}/{G1_NK[t]}（≥ {G1_COVER[t]}）{'通过' if ok_c else '**不通过**'} | "
                 f"{c[1]:.2f}（≥ {G1_NEFF[t]}）{'通过' if ok_n else '**不通过**'} | {a[0]}/{G1_NK[t]} / {a[1]:.2f}（{acc[SHORT[t]]['abs']['n']} 条） | "
                 f"{u[0]}/{G1_NK[t]} / {u[1]:.2f} |")
    data["acceptance"] = acc

    # ---------------- 2. 漏斗 ----------------
    def funnel(R, nreq):
        ex = len(R)
        v = [r for r in R if r["valid"]]
        fi = [r for r in v if r.get("fit1") and r.get("fit2")]
        ph = [r for r in fi if r["category"] in (G1_COMMON, G1_ABS)]
        cm = [r for r in ph if r["category"] == G1_COMMON]
        ab = [r for r in ph if r["category"] == G1_ABS]
        return {"requests": nreq, "executed": ex, "unexecuted": nreq - ex if nreq is not None else None, "valid": len(v), "fit": len(fi),
                "phys": len(ph), "common": len(cm), "common_win": sum(win(r) for r in cm), "abs": len(ab), "abs_win": sum(win(r) for r in ab)}
    fcols = "| 分组 | 请求 | 已执行 | 未执行 | 落稳有效 | 窗口放得下 | 物理接受 | 共同合格（条 / 窗口） | 只在绝对模式下合格（条 / 窗口） |"
    fsep = "|---|---|---|---|---|---|---|---|---|"
    frow = lambda name, f: (f"| {name} | {'' if f['requests'] is None else f['requests']} | {f['executed']} | {'' if f['unexecuted'] is None else f['unexecuted']} | "
                            f"{f['valid']} | {f['fit']} | {f['phys']} | {f['common']} / {f['common_win']} | {f['abs']} / {f['abs_win']} |")
    L.append("\n## 2. 漏斗\n")
    L.append("**按指令**\n")
    L += [fcols, fsep]
    fd = {}
    for t in texts:
        fd[SHORT[t]] = funnel([r for r in rows if r["text"] == t], G1_N * G1_NK[t])
        L.append(frow(SHORT[t], fd[SHORT[t]]))
    fd["合计"] = funnel(rows, G1_N * len(srcs))
    L.append(frow("合计", fd["合计"]))
    data["funnel"] = {"instruction": fd}
    for key, name in (("achieved", "实测偏移 |d_A|"), ("requested", "请求偏移")):
        L.append(f"\n**按半径带（{name}，厘米）**：每格 = 已执行 → 物理接受 → 共同合格（窗口）\n")
        L.append("| 指令 | " + " | ".join(G1_BANDS) + (" | 无实测 |" if key == "achieved" else " |"))
        L.append("|---|" + "---|" * (len(G1_BANDS) + (1 if key == "achieved" else 0)))
        bd = {}
        for t in texts:
            R = [r for r in rows if r["text"] == t]
            cells = []
            for b in range(len(G1_BANDS)):
                g = [r for r in R if r.get(key) is not None and g1_band(r[key]) == b]
                f = funnel(g, None)
                bd[f"{SHORT[t]} {G1_BANDS[b]}"] = f
                cells.append(f"{f['executed']} → {f['phys']} → {f['common']}（{f['common_win']}）")
            if key == "achieved":
                cells.append(str(sum(r.get("achieved") is None for r in R)))
            L.append(f"| {SHORT[t]} | " + " | ".join(cells) + " |")
        over = sum(1 for r in rows if r.get(key) is not None and 100 * np.linalg.norm(r[key]) > 7)
        L.append(f"\n- 最后一档里超过 7 厘米的：{over} 个。")
        data["funnel"][f"band_{key}"] = bd
        L.append(f"\n**按方向扇区（{name}；扇区 k 以 k·45° 为中心，0 = +x，逆时针）**：每格 = 已执行 → 物理接受 → 共同合格（窗口）\n")
        L.append("| 指令 | " + " | ".join(f"S{k}（{45 * k}°）" for k in range(8)) + " | 原点（原始示教） |")
        L.append("|---|" + "---|" * 9)
        sd = {}
        orig = {t: [x for x in load_sources()[0] if x["text"] == t] for t in texts}
        for t in texts:
            R = [r for r in rows if r["text"] == t]
            cells = []
            for k in range(8):
                g = [r for r in R if r.get(key) is not None and g1_sector(r[key]) == k]
                f = funnel(g, None)
                sd[f"{SHORT[t]} S{k}"] = f
                cells.append(f"{f['executed']} → {f['phys']} → {f['common']}（{f['common_win']}）")
            cells.append(f"{len(orig[t])}（{sum(x['T'] - 7 for x in orig[t])}）")
            L.append(f"| {SHORT[t]} | " + " | ".join(cells) + " |")
        data["funnel"][f"sector_{key}"] = sd
    L.append("\n**共同合格，半径带 × 扇区（实测偏移；每格 = 条数 / 有效窗口数）**\n")
    bxs = {}
    for t in texts:
        L.append(f"- {SHORT[t]}：\n")
        L.append("  | 半径带 | " + " | ".join(f"S{k}" for k in range(8)) + " | 合计 |")
        L.append("  |---|" + "---|" * 9)
        for b in range(len(G1_BANDS)):
            cells = []
            for k in range(8):
                g = [r for r in com if r["text"] == t and g1_band(r["achieved"]) == b and g1_sector(r["achieved"]) == k]
                bxs[f"{SHORT[t]} {G1_BANDS[b]} S{k}"] = [len(g), sum(win(r) for r in g)]
                cells.append(f"{len(g)} / {sum(win(r) for r in g)}")
            gb = [r for r in com if r["text"] == t and g1_band(r["achieved"]) == b]
            L.append(f"  | {G1_BANDS[b]} | " + " | ".join(cells) + f" | {len(gb)} / {sum(win(r) for r in gb)} |")
    data["funnel"]["common_band_sector"] = bxs
    # 逐来源
    L.append("\n## 3. 逐来源\n")
    L.append("| # | 指令 | 来源 | 零偏移忠实 | 零偏移有效抓取 | P95 回退 | 执行 | 未执行 | 挪动无效 | 窗口放不下 | 物理拒绝 | 只在绝对模式下合格 | 共同合格 | 达到 10 条 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rec in recs:
        c = rec["counts"]
        L.append(f"| {rec['i']} | {SHORT[rec['text']]} | {rec['demo']} | {'是' if rec['faithful'] else '**否**'} | {'是' if rec['grasp'] else '否'} | "
                 f"{'是' if rec['fallback'] else ''} | {rec['executed']} | {rec['unexecuted']} | {c['挪动无效']} | {c['窗口放不下']} | {c['物理拒绝']} | "
                 f"{c[G1_ABS]} | {c[G1_COMMON]} | {'是' if rec['common'] >= G1_QUOTA else '**否**'} |")
    reach = {SHORT[t]: [sum(rec["common"] >= G1_QUOTA for rec in recs if rec["text"] == t), G1_NK[t]] for t in texts}
    L.append("\n- 达到 10 条共同合格的来源：" + "；".join(f"{k} {v[0]}/{v[1]}（{100 * v[0] / v[1]:.0f}%）" for k, v in reach.items())
             + f"；走了 P95 回退的来源 {sum(rec['fallback'] for rec in recs)} 条（"
             + "、".join(f"{SHORT[rec['text']]} {rec['demo']}" for rec in recs if rec["fallback"]) + "）。")
    zf = {SHORT[t]: [sum(rec["common"] >= G1_QUOTA for rec in recs if rec["text"] == t and rec["faithful"] == fa) for fa in (True, False)] for t in texts}
    L.append("- 零偏移下忠实 / 不忠实的来源里达到 10 条的：" + "；".join(
        f"{SHORT[t]} {zf[SHORT[t]][0]}/{sum(rec['faithful'] for rec in recs if rec['text'] == t)}、"
        f"{zf[SHORT[t]][1]}/{sum(not rec['faithful'] for rec in recs if rec['text'] == t)}" for t in texts) + "。")
    data["sources"] = [{k: rec[k] for k in ("i", "task", "demo", "text", "faithful", "grasp", "fallback", "executed", "unexecuted", "common", "counts")}
                       for rec in recs]
    data["reach10"] = reach

    # ---------------- 4. 拒绝原因 ----------------
    L.append("\n## 4. 拒绝原因（首次 / 全部可判定；顺序：挪动无效 → 窗口放不下 → 补救规则 → 物理重筛 → 增量重放）\n")
    L.append("| 原因 | 首次 | 全部 | #1 首次 | #7 首次 | #2 首次 |")
    L.append("|---|---|---|---|---|---|")
    rej = [r for r in rows if r["category"] != G1_COMMON]
    rd = {}
    for why in G1_FAIL_ORDER:
        first = [r for r in rej if r.get("first_reason") == why]
        allr = [r for r in rej if why in r.get("all_reasons", [])]
        if not first and not allr:
            continue
        rd[why] = {"first": len(first), "all": len(allr), **{SHORT[t]: sum(r["text"] == t for r in first) for t in texts}}
        L.append(f"| {why} | {len(first)} | {len(allr)} | " + " | ".join(str(rd[why][SHORT[t]]) for t in texts) + " |")
    data["reasons"] = rd
    rf = [r for r in rows if r.get("rescue_fail")]
    tab = {}
    for r in rf:
        f = r["rescue_fail"]
        k = (f["reason"], {"w1": "窗口 1", "w2": "窗口 2", "fixed": "固定步"}[f["kind"]], f["axis"])
        tab[k] = tab.get(k, 0) + 1
    L.append(f"\n- 补救失败 {len(rf)} 次（其中物理拒绝 {sum(r['category'] == '物理拒绝' for r in rf)}、只在绝对模式下合格 {sum(r['category'] == G1_ABS for r in rf)}），"
             "按原因 × 所在 × 轴：" + "；".join(f"{a}、{b}、{c} {n}" for (a, b, c), n in sorted(tab.items(), key=lambda kv: -kv[1])) + "。")
    mv = {}
    for r in rows:
        if r["category"] == "挪动无效":
            mv[r["why"]] = mv.get(r["why"], 0) + 1
    L.append("- 挪动无效的原因（前 8 位）：" + "；".join(f"{k} {v}" for k, v in sorted(mv.items(), key=lambda kv: -kv[1])[:8]) + "。")
    nf = [r for r in rows if r["category"] == "窗口放不下"]
    L.append(f"- 窗口放不下 {len(nf)} 次：窗口 1 放不下 {sum(not r['fit1'] for r in nf)}、窗口 2 放不下 {sum(not r['fit2'] for r in nf)}。")
    data["rescue_fail"] = {f"{a}|{b}|{c}": n for (a, b, c), n in tab.items()}

    # ---------------- 5. R² ----------------
    L.append("\n## 5. R²（P1 的定义；逐轴带截距回归；毫米）\n")
    orig_all, _, _ = load_sources()
    cand = {(s["task"], s["demo"]) for s in srcs}
    src_of = {(s["task"], s["demo"]): s for s in srcs}
    gen_x, gen_e, gen_w = {t: [] for t in texts}, {t: [] for t in texts}, {t: [] for t in texts}
    gxe = {}                                # (task, demo, attempt) → (x, e)，第 8 节的敏感性共用
    for r in com:
        z = np.load(d / "npz" / "common" / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
        s = src_of[(r["task"], r["demo"])]
        gen_x[r["text"]].append(1000 * z["obj0_new"][:2])
        gen_e[r["text"]].append(1000 * z["eef_target"][s["t_c"], :2])
        gen_w[r["text"]].append(win(r))
        gxe[(r["task"], r["demo"], r["attempt"])] = (gen_x[r["text"]][-1], gen_e[r["text"]][-1])
    L.append("| 指令 | 轴 | (a) 原始训练示教 | (b) P3 筛选后的来源 | (c) G1 共同合格 | (d) 加权（q = 0.5） | 门槛 | (d) 达到 |")
    L.append("|---|---|---|---|---|---|---|---|")
    r2 = {}
    for t in texts:
        oa = [x for x in orig_all if x["text"] == t]
        ob = [x for x in oa if (x["task"], x["demo"]) in cand]
        xa, ea = 1000 * np.array([x["x0"] for x in oa]), 1000 * np.array([x["e_tc"] for x in oa])
        xb, eb = 1000 * np.array([x["x0"] for x in ob]), 1000 * np.array([x["e_tc"] for x in ob])
        xc, ec = np.array(gen_x[t]), np.array(gen_e[t])
        ra, rb, rc = S.axis_regression(xa, ea), S.axis_regression(xb, eb), S.axis_regression(xc, ec)
        wa = np.array([x["T"] - 7 for x in oa], dtype=np.float64)
        wc = np.array(gen_w[t], dtype=np.float64)
        q = 0.5
        w = np.r_[(1 - q) * wa / wa.sum(), q * wc / wc.sum()]
        rdw = S.axis_regression_weighted(np.r_[xa, xc], np.r_[ea, ec], w)
        r2[SHORT[t]] = {"n": [len(oa), len(ob), len(xc)], "a": ra["r2"].tolist(), "b": rb["r2"].tolist(), "c": rc["r2"].tolist(), "d": rdw["r2"].tolist(),
                        "beta_c": rc["beta"].tolist(), "beta_d": rdw["beta"].tolist(), "V_d": rdw["V"].tolist(), "gate": list(G1_R2_GATE[t]),
                        "ok": [bool(rdw["r2"][j] >= G1_R2_GATE[t][j]) for j in range(2)]}
        for j, ax in enumerate("XY"):
            L.append(f"| {SHORT[t]} | {ax} | {ra['r2'][j]:.3f}（n {len(oa)}） | {rb['r2'][j]:.3f}（n {len(ob)}） | {rc['r2'][j]:.3f}（n {len(xc)}） | "
                     f"{rdw['r2'][j]:.3f} | {G1_R2_GATE[t][j]} | {'是' if r2[SHORT[t]]['ok'][j] else '**否**'} |")
    L.append("\n- (a) 与 P1 的 R²x / R²y 相同（#1 0.238 / 0.624，#7 0.339 / 0.493，#2 0.205 / 0.531）时，说明 x、e 的取法一致。"
             "(d) 不是 G1 的验收关，G3 再按实际采样核实；全局 R² 高也可能缺某一侧，要和第 2 节的方向统计一起看。")
    data["r2"] = r2

    # ---------------- 6. 训练支撑 ----------------
    sup = {}
    for t in texts:
        pa = [{"xy": [float(v) for v in x["x0"]], "source": f"{x['task']}/{x['demo']}", "attempt": None} for x in orig_all if x["text"] == t]
        pb = []
        for r in com:
            if r["text"] == t:
                z = np.load(d / "npz" / "common" / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
                pb.append({"xy": [float(v) for v in z["obj0_new"][:2]], "source": f"{r['task']}/{r['demo']}", "attempt": r["attempt"]})
        sup[SHORT[t]] = {"a_original": pa, "b_generated": pb}
    (d / "support.json").write_text(json.dumps({"frame": "world", "unit": "m", "points": sup}, ensure_ascii=False, indent=1))
    L.append("\n## 6. 训练支撑（support.json；世界系水平位置）\n")
    L.append("参照点 = 原始训练示教的被操作物体位置沿 8 个扇区中心方向挪 2 / 5 厘米；距离 = 到最近支撑点的水平距离（毫米），(a) ∪ (b)，括号里是只对 (a)。\n")
    L.append("| 指令 | 支撑点 (a) / (b) | 挪动 | " + " | ".join(f"S{k} 中位 / P90" for k in range(8)) + " |")
    L.append("|---|---|---|" + "---|" * 8)
    sd = {}
    for t in texts:
        A = np.array([p_["xy"] for p_ in sup[SHORT[t]]["a_original"]])
        B = np.array([p_["xy"] for p_ in sup[SHORT[t]]["b_generated"]]).reshape(-1, 2)
        U = np.r_[A, B]
        for dist in (0.02, 0.05):
            cells = []
            for k in range(8):
                u = np.array([np.cos(np.radians(45 * k)), np.sin(np.radians(45 * k))])
                P = A + dist * u
                du = 1000 * np.min(np.linalg.norm(P[:, None, :] - U[None], axis=2), axis=1)
                da = 1000 * np.min(np.linalg.norm(P[:, None, :] - A[None], axis=2), axis=1)
                sd[f"{SHORT[t]} {int(100 * dist)}cm S{k}"] = {"union": [float(np.median(du)), float(np.percentile(du, 90)), float(du.max())],
                                                             "a_only": [float(np.median(da)), float(np.percentile(da, 90)), float(da.max())]}
                cells.append(f"{np.median(du):.1f} / {np.percentile(du, 90):.1f}（{np.median(da):.1f}）")
            L.append(f"| {SHORT[t]} | {len(A)} / {len(B)} | {int(100 * dist)} 厘米 | " + " | ".join(cells) + " |")
    data["support_dist"] = sd

    # ---------------- 7. 增量重放（修订后的判据）与联合标记 ----------------
    dcs = [r["delta_check"] for r in com]
    f3 = lambda v: "—" if v is None else f"{v:.3g}"
    dv = np.array([r["delta_replay"]["tcp_dev_mm_max"] for r in com])
    ovm = np.array([x["cmp"]["A/O"]["obj_max_mm"] for x in dcs])
    early = np.array([x["early_tcp_mm"] for x in dcs])
    nA = sum(x["success"]["A"] for x in dcs)
    L.append("\n## 7. 增量重放（修订后的判据）与联合标记\n")
    L.append("O = 生成轨迹本身（训练用它的状态和两套标签）；A = 增量模式环境里用增量标签从 s_0 开环重放；B = 同样的绝对命令从 s_0 重新起步"
             "（setup_mid、G、qacc_warmstart = 0），只对被联合标记的做。TCP 的下标 t 是第 t 步执行前，被操作物体位置的下标 t 是执行后的 s_(t+1)。\n")
    L.append(f"- A 终态成功 {nA}/{len(com)}；A 对 O 的 TCP 差（每条全程的最大值）中位 {np.median(dv):.2g}、P99 {np.percentile(dv, 99):.2g}、最大 {dv.max():.3g} 毫米；"
             f"被操作物体位置差（每条全程的最大值）中位 {np.median(ovm):.2g}、P99 {np.percentile(ovm, 99):.2g}、最大 {ovm.max():.3g} 毫米。")
    L.append(f"- 离桌前（t < t_lift）的 TCP 差最大 {early.max():.2g} 毫米（早期分叉的硬停线 0.1 毫米）。")
    L.append(f"- 原线（全程 TCP 差 ≤ 0.1 毫米，A 终态成功）不符的 {sum(not r['delta_replay']['success'] or r['delta_replay']['tcp_dev_mm_max'] > 0.1 for r in com)} 条"
             "（见第 8 节的版本一）。")
    L.append("\n**7.1 逐帧局部检查**（全部共同合格；容差：位置 ≤ 1e-12 米、朝向 < 1e-6 弧度；零旋转时沿用读回的上一步目标朝向）\n")
    L.append("| 对象 | 条数 | 通过 | 位置差最大（米） | 朝向差最大（弧度） | 零旋转沿用的步数 | 有限值 | 每一分量 |a| ≤ 1（平移最大 / 旋转最大） | 夹爪维等于命令 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    loc = {}
    for who in ("O", "A"):
        xs = [x[f"local_{who}"] for x in dcs]
        loc[who] = {"n": len(xs), "ok": sum(v["ok"] for v in xs), "pos_max_m": max(v["pos_max_m"] for v in xs), "rot_max_rad": max(v["rot_max_rad"] for v in xs),
                    "zero_rot": sum(v["zero_rot"] for v in xs), "finite": sum(v["finite"] for v in xs),
                    "a_pos_max": max(v["a_pos_max"] for v in xs), "a_rot_max": max(v["a_rot_max"] for v in xs), "gripper_equal": sum(v["gripper_equal"] for v in xs)}
        g = loc[who]
        L.append(f"| {who} | {g['n']} | {g['ok']} | {g['pos_max_m']:.2g} | {g['rot_max_rad']:.2g} | {g['zero_rot']} | {g['finite']}/{g['n']} | "
                 f"{g['a_pos_max']:.4f} / {g['a_rot_max']:.4f} | {g['gripper_equal']}/{g['n']} |")
    nfw = [x for x in dcs if x["Rc_from"] == "forward"]
    L.append(f"\n- O 的 R_c：续跑的 {len(dcs) - len(nfw)} 条取记录器第 0 个子步；补核的 {len(nfw)} 条由存档的 s_t forward 读出，"
             f"同时读出的 p_c 与存档的 TCP 逐位相同 {sum(x['p_c_forward_equal'] for x in nfw)}/{len(nfw)}。")
    data["local_checks"] = {**loc, "early_tcp_mm_max": float(early.max()), "Rc_forward": len(nfw),
                            "p_c_forward_equal": sum(x["p_c_forward_equal"] for x in nfw)}
    L.append("\n**7.2 联合标记**（不停、不剔除、不改变分类与 10 / 40 的计数；分母 = 该指令的全部共同合格。每条来源的停止只看共同合格数、与标记无关，"
             "所以这是不被停止规则截断的比率；上次停下时的 7 / (410 + 7) 不作为比率）\n")
    L.append("| 指令 | 共同合格 | 联合标记 | 占比 | A 终态失败 | TCP 差 > 0.1 毫米 | 物体差 > 0.1 毫米 | 接触后早期分叉 | 其中补核 / 续跑 / 第二次续跑 | 事后复审 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    fl = {}
    for t in texts:
        C = [r for r in com if r["text"] == t]
        F = [r for r in C if r["delta_check"]["flag"]]
        why = {w: sum(w in r["delta_check"]["flag_reasons"] for r in F) for w in G1_FLAG_WHY}
        rev_why = ((["> 5%"] if len(F) > 0.05 * len(C) else []) + (["有 A 终态失败"] if why["A 终态失败"] else [])
                   + (["有接触后早期分叉"] if why["接触后早期分叉"] else []))
        rev = bool(rev_why)
        rev_txt = f"**是**（{'、'.join(rev_why)}）" if rev else "否"
        fl[SHORT[t]] = {"common": len(C), "flagged": len(F), "rate": len(F) / len(C) if C else None, **why, "review": rev, "review_why": rev_why,
                        "recheck": sum(r["dc_from"] == "补核" for r in F), "resumed": sum(r["dc_from"] == "续跑" for r in F),
                        "resumed2": sum(r["dc_from"] == "第二次续跑" for r in F)}
        L.append(f"| {SHORT[t]} | {len(C)} | {len(F)} | {100 * len(F) / len(C):.1f}% | {why['A 终态失败']} | {why['TCP 差 > 0.1 毫米']} | {why['物体差 > 0.1 毫米']} | "
                 f"{why['接触后早期分叉']} | {fl[SHORT[t]]['recheck']} / {fl[SHORT[t]]['resumed']} / {fl[SHORT[t]]['resumed2']} | {rev_txt} |")
    Fall = [r for r in com if r["delta_check"]["flag"]]
    L.append(f"\n- 合计 {len(Fall)}/{len(com)}（{100 * len(Fall) / len(com):.1f}%）；触发事后复审的指令："
             + ("、".join(f"{k}（{'、'.join(v['review_why'])}）" for k, v in fl.items() if v["review"]) or "无")
             + "。复审的规则：联合标记 > 5%、有 A 终态失败、或有接触后早期分叉；5% 是看过 7 例后定的复审触发器，不是验收线；接触后早期分叉每一例都要在 G2 前逐例复审。")
    data["joint_flag"] = fl
    if Fall:
        L.append("\n**被标记的逐条（最大差，毫米；三个阶段 = 离桌前 / 搬运 / 释放后，即 t < t_lift、[t_lift, t_r)、t ≥ t_r）**\n")
        L.append("| 示教 | 来自 | 触发 | 终态 O / A / B | A/O TCP | A/O 物体 | B/O TCP | B/O 物体 | A/B TCP | A/B 物体 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        ph3 = lambda c, k: " / ".join(f3(c["phases"][p_][k]) for p_ in ("pre_lift", "carry", "release"))
        sb = lambda b: "—" if b is None else ("成功" if b else "**失败**")
        for r in Fall:
            x = r["delta_check"]
            cm = x["cmp"]
            L.append(f"| {SHORT[r['text']]} {r['demo']} j{r['attempt']} | {r['dc_from']} | {'、'.join(x['flag_reasons'])} | "
                     f"{sb(x['success']['O'])} / {sb(x['success']['A'])} / {sb(x['success']['B'])} | "
                     + " | ".join(ph3(cm[k], q) for k in ("A/O", "B/O", "A/B") for q in ("tcp_max_mm", "obj_max_mm")) + " |")
        L.append("\n**被标记的逐条：第一次超过 1e-12 / 1e-9 / 1e-6 / 1e-4 米的步（TCP 是执行前的下标，物体是执行后 s_(t+1) 的下标；— = 没有超过）**\n")
        L.append("| 示教 | t_lift / t_r | A/O TCP | A/O 物体 | B/O TCP | B/O 物体 | A/B TCP | A/B 物体 |")
        L.append("|---|---|---|---|---|---|---|---|")
        fo = lambda dct: " / ".join("—" if dct[k] is None else str(dct[k]) for k in ("1e-12", "1e-09", "1e-06", "0.0001"))
        for r in Fall:
            s = src_of[(r["task"], r["demo"])]
            cm = r["delta_check"]["cmp"]
            L.append(f"| {SHORT[r['text']]} {r['demo']} j{r['attempt']} | {s['t_lift']} / {s['t_r']} | "
                     + " | ".join(fo(cm[k][q]) for k in ("A/O", "B/O", "A/B") for q in ("first_tcp_gt", "first_obj_gt")) + " |")
        L.append("\n- B 只在被标记的子集上做，不据此推断 A 与 B 整体的优劣。")
    data["joint_flag_cases"] = [{"case": f"{SHORT[r['text']]} {r['demo']} j{r['attempt']}", "from": r["dc_from"], "reasons": r["delta_check"]["flag_reasons"],
                                 "success": r["delta_check"]["success"], "cmp": r["delta_check"]["cmp"]} for r in Fall]
    data["delta_replay"] = {"A_success": nA, "n": len(com), "tcp_max_median": float(np.median(dv)), "tcp_max_p99": float(np.percentile(dv, 99)),
                            "tcp_max_max": float(dv.max()), "obj_max_median": float(np.median(ovm)), "obj_max_max": float(ovm.max())}

    # ---------------- 7.3 离桌前的早期分叉与接触边界 k；7.4 确定性核对 ----------------
    rk = [r for r in com if "contact_k" in r]
    L.append("\n**7.3 接触边界 k 与离桌前的早期分叉**（第二次修订；k = O 正式重放里第一个机器人–外界接触所在的策略步。已完成的 100 条来源没有重算 k）\n")
    L.append("| 指令 | 有 k 的共同合格 | k 中位 | k 范围 | 无接触（k = ∞） | 离桌前超线：接触后（联合标记） / 无接触段（硬停） |")
    L.append("|---|---|---|---|---|---|")
    kd = {}
    for t in texts:
        R = [r for r in rk if r["text"] == t]
        ks = [r["contact_k"] for r in R if r["contact_k"] is not None]
        ea = sum((r["delta_check"].get("early") or {}).get("kind") == "接触后早期分叉" for r in R)
        eh = sum((r["delta_check"].get("early") or {}).get("kind") == "无接触段的早期分叉" for r in R)
        kd[SHORT[t]] = {"n": len(R), "median": float(np.median(ks)) if ks else None, "min": min(ks) if ks else None, "max": max(ks) if ks else None,
                        "inf": sum(r["contact_k"] is None for r in R), "after_contact": ea, "no_contact": eh}
        L.append(f"| {SHORT[t]} | {len(R)} | {'' if not ks else f'{np.median(ks):g}'} | {'' if not ks else f'{min(ks)}~{max(ks)}'} | {kd[SHORT[t]]['inf']} | {ea} / {eh} |")
    ks_all = [r for r in rows if "contact_k" in r]
    L.append(f"\n- 所有执行了重放、记了 k 的请求 {len(ks_all)} 个（含被拒的），无接触 {sum(r['contact_k'] is None for r in ks_all)} 个。")
    E = [r for r in com if r["delta_check"].get("early")]
    data["contact_k"] = kd
    if E:
        L.append("\n**离桌前超线的逐条专项诊断**（TCP 下标 t = 第 t 步执行前；接触的步是重放步、零基；时间先后不等于因果；不能用 A 或 B 自己更早的撞击替 O 豁免）\n")
        L.append("| 示教 | 来自 | 种类 | k | 第一次超线 t（TCP 差，毫米） | 离桌前最大差 A/O / B/O / A/B | 终态 A / B | O 第一次外界接触 | A | B | A / B 比 O 早？对象不同？ |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        fc = lambda f: "—" if f is None else f"第 {f['step']} 步第 {f['substep']} 子步 {f['robot']}–{f['other']}（{1000 * f['depth']:.2f} 毫米）"
        for r in E:
            x, e = r["delta_check"], r["delta_check"]["early"]
            cs = e.get("contacts") or {}
            cm = x["cmp"]
            pre = lambda k_: f3(cm[k_]["phases"]["pre_lift"]["tcp_max_mm"]) if k_ in cm else "—"
            g = lambda w: (cs.get(w) or {}).get("first")
            L.append(f"| {SHORT[r['text']]} {r['demo']} j{r['attempt']} | {r['dc_from']} | {e['kind']} | {'∞' if e['k'] is None else e['k']} | "
                     f"{e['t_first']}（{e['tcp_mm_at_first']:.3g}） | {pre('A/O')} / {pre('B/O')} / {pre('A/B')} | "
                     f"{'成功' if x['success']['A'] else '**失败**'} / {'—' if x['success']['B'] is None else ('成功' if x['success']['B'] else '**失败**')} | "
                     f"{fc(g('O'))} | {fc(g('A'))} | {fc(g('B'))} | "
                     f"A {cs.get('A_earlier_than_O')}、{cs.get('A_other_differs')}；B {cs.get('B_earlier_than_O')}、{cs.get('B_other_differs')} |")
        L.append("\n超线之前（重放步 < 第一次超线的步）O 的机器人–外界接触（类别对：首次步 / 子步，末次步，行数，最大穿透毫米）：\n")
        for r in E:
            cs = r["delta_check"]["early"].get("contacts") or {}
            for w in ("O", "A", "B"):
                if cs.get(w):
                    sm = cs[w]["before_first_exceed"]
                    L.append(f"- {SHORT[r['text']]} {r['demo']} j{r['attempt']} {w}：" + ("；".join(
                        f"{c_['robot']}–{c_['other']} {c_['first_step']} / {c_['first_substep']}，{c_['last_step']}，{c_['rows']} 行，{1000 * c_['max_depth']:.2f}"
                        for c_ in sm) or "无") + "。")
    data["early_divergence"] = [{"case": f"{SHORT[r['text']]} {r['demo']} j{r['attempt']}", "from": r["dc_from"], **r["delta_check"]["early"]} for r in E]
    L.append("\n**7.4 确定性核对**\n")
    det = {}
    for fname, title in (("regression.json", "回归（原判据）"), ("regression_rev.json", "回归（第一次修订）"), ("regression_rev2.json", "回归（第二次修订）")):
        if (d / fname).exists():
            sm_ = json.load(open(d / fname))["summary"]
            det[fname] = {"n": sm_["n"], "all_equal": sm_["all_equal"], "delta_check": sm_.get("delta_check")}
            L.append(f"- {title}：{sm_['n']} 条{'逐位相同' if sm_['all_equal'] else '**有不同**'}"
                     + (f"；局部检查 O {sm_['delta_check']['local_O_ok']}、A {sm_['delta_check']['local_A_ok']}，离桌前最大差 {sm_['delta_check']['early_tcp_mm_max']:.2g} 毫米，"
                        f"早期分叉 {sm_['delta_check'].get('early_divergence', '—')}" if sm_.get("delta_check") else "") + "。")
    if (d / "check16.json").exists():
        sm_ = json.load(open(d / "check16.json"))["summary"]
        det["check16"] = sm_
        L.append(f"- 7 例与 9 条对照（第一次修订的步 2）：{sm_['n']} 条全部核对通过；7 例被标记 {sm_['flagged_7']}，对照被标记 {sm_['flagged_controls']}。")
    rcs = json.load(open(d / "recheck" / "recheck.json"))["summary"]
    det["recheck"] = {k_: rcs[k_] for k_ in ("n", "old_equal", "p_c_forward_equal", "local_O_ok", "local_A_ok", "flagged")}
    L.append(f"- 补核（第一次修订的步 3）：{rcs['n']} 条旧指标逐位复现 {rcs['old_equal']}，forward 读出的 p_c 与存档相同 {rcs['p_c_forward_equal']}。")
    cj = json.load(open(d / "case_demo10_j13" / "case.json"))
    det["case_demo10_j13"] = {"diff": cj["diff_vs_hardstop_demo10_j13"], "judge": cj["judge"], "k": cj["evidence"]["k"]}
    L.append(f"- #7 demo_10 尝试 13（第二次修订的步 2）：与 hardstop_demo10_j13.json 的不同项 {len(cj['diff_vs_hardstop_demo10_j13'])} 个；k = {cj['evidence']['k']}，"
             f"第一次超线 t = {cj['judge']['t_first']}，判为{cj['judge']['kind']}。")
    rsc = json.load(open(d / "resume_check.json"))
    det["resume_check"] = rsc["summary"]
    L.append("- 续跑：" + "；".join(f"{ {'orphans': '孤立轨迹（两次中断留下的）', 'cases7': '7 例与 diag', 'rerun': '从头重跑的 2 条来源', 'case58': '来源 58 尝试 13 与步 2'}[k_] } "
                                   f"{v[0]}/{v[1]} 逐位相同" for k_, v in rsc["summary"].items()) + "。")
    data["determinism"] = det

    # ---------------- 8. 敏感性 ----------------
    def acc_of(C):
        out = {}
        for t in texts:
            W = {}
            for r in C:
                if r["text"] == t:
                    W[r["demo"]] = W.get(r["demo"], 0) + win(r)
            ne = g1_neff(W)
            out[SHORT[t]] = {"n": sum(r["text"] == t for r in C), "win": sum(W.values()), "cover": len(W), "neff": ne,
                             "cover_ok": len(W) >= G1_COVER[t], "neff_ok": ne >= G1_NEFF[t]}
        return out

    def r2_of(C):
        out = {}
        for t in texts:
            oa = [x for x in orig_all if x["text"] == t]
            xa, ea = 1000 * np.array([x["x0"] for x in oa]), 1000 * np.array([x["e_tc"] for x in oa])
            Ct = [r for r in C if r["text"] == t]
            xc = np.array([gxe[(r["task"], r["demo"], r["attempt"])][0] for r in Ct])
            ec = np.array([gxe[(r["task"], r["demo"], r["attempt"])][1] for r in Ct])
            rc = S.axis_regression(xc, ec)
            wa = np.array([x["T"] - 7 for x in oa], dtype=np.float64)
            wc = np.array([win(r) for r in Ct], dtype=np.float64)
            w = np.r_[0.5 * wa / wa.sum(), 0.5 * wc / wc.sum()]
            rdw = S.axis_regression_weighted(np.r_[xa, xc], np.r_[ea, ec], w)
            out[SHORT[t]] = {"c": rc["r2"].tolist(), "d": rdw["r2"].tolist(), "ok": [bool(rdw["r2"][j] >= G1_R2_GATE[t][j]) for j in range(2)]}
        return out
    r2_all = r2_of(com)
    for t in texts:                         # 与第 5 节逐位相同（同一套算法）
        assert r2_all[SHORT[t]]["c"] == r2[SHORT[t]]["c"] and r2_all[SHORT[t]]["d"] == r2[SHORT[t]]["d"]
    vers = [("全部共同合格", "—", com),
            ("版本一", "原线不符者（A 终态失败，或全程 TCP 差 > 0.1 毫米）",
             [r for r in com if r["delta_replay"]["success"] and r["delta_replay"]["tcp_dev_mm_max"] <= 0.1]),
            ("版本二", "全部联合标记者（版本一 + 物体差 > 0.1 毫米 + 接触后早期分叉）", [r for r in com if not r["delta_check"]["flag"]])]
    sens, flips = {}, []
    for name, why, C in vers:
        sens[name] = {"removed": len(com) - len(C), "n": len(C), "acceptance": acc_of(C), "r2": r2_of(C),
                      "band": {SHORT[t]: [sum(r["text"] == t and g1_band(r["achieved"]) == b for r in C) for b in range(len(G1_BANDS))] for t in texts}}
        if name != "全部共同合格":
            for t in texts:
                for gate in ("cover_ok", "neff_ok"):
                    if sens[name]["acceptance"][SHORT[t]][gate] != acc[SHORT[t]][gate]:
                        flips.append(f"{name}：{SHORT[t]} 的{'来源覆盖' if gate == 'cover_ok' else ' N_eff'}由{'过变不过' if acc[SHORT[t]][gate] else '不过变过'}")
            for t in texts:
                for j, ax in enumerate("XY"):
                    if sens[name]["r2"][SHORT[t]]["ok"][j] != r2[SHORT[t]]["ok"][j]:
                        sens[name].setdefault("r2_gate_changes", []).append(f"{SHORT[t]} {ax}")
    L.append("\n## 8. 敏感性（同一批已执行的请求，不补抽；去掉的示教不重新抽请求，来源的 10 / 40 计数不变）\n")
    L.append("| 版本 | 去掉 | 条数 | " + " | ".join(f"{SHORT[t]}：条 / 覆盖 / N_eff" for t in texts) + " | 两关 |")
    L.append("|---|---|---|" + "---|" * len(texts) + "---|")
    for name, why, C in vers:
        a_ = sens[name]["acceptance"]
        ok_all = all(a_[SHORT[t]]["cover_ok"] and a_[SHORT[t]]["neff_ok"] for t in texts)
        L.append(f"| {name} | {why}（{sens[name]['removed']}） | {sens[name]['n']} | "
                 + " | ".join(f"{a_[SHORT[t]]['n']} / {a_[SHORT[t]]['cover']}{'' if a_[SHORT[t]]['cover_ok'] else '**✗**'} / "
                              f"{a_[SHORT[t]]['neff']:.2f}{'' if a_[SHORT[t]]['neff_ok'] else '**✗**'}" for t in texts)
                 + f" | {'全部通过' if ok_all else '**有不通过**'} |")
    L.append("\n**R²（(c) G1 共同合格 / (d) 加权 q = 0.5；X / Y）**\n")
    L.append("| 版本 | " + " | ".join(f"{SHORT[t]} (c)" + f" | {SHORT[t]} (d)（门槛 {G1_R2_GATE[t][0]} / {G1_R2_GATE[t][1]}）" for t in texts) + " |")
    L.append("|---|" + "---|---|" * len(texts))
    for name, _, _ in vers:
        rr = sens[name]["r2"]
        L.append(f"| {name} | " + " | ".join(f"{rr[SHORT[t]]['c'][0]:.3f} / {rr[SHORT[t]]['c'][1]:.3f} | "
                                            f"{rr[SHORT[t]]['d'][0]:.3f}{'' if rr[SHORT[t]]['ok'][0] else '✗'} / {rr[SHORT[t]]['d'][1]:.3f}{'' if rr[SHORT[t]]['ok'][1] else '✗'}"
                                            for t in texts) + " |")
    L.append("\n**漏斗里的共同数（按实测偏移的半径带，厘米）**\n")
    L.append("| 版本 | 指令 | " + " | ".join(G1_BANDS) + " | 合计 |")
    L.append("|---|---|" + "---|" * (len(G1_BANDS) + 1))
    for name, _, _ in vers:
        for t in texts:
            b_ = sens[name]["band"][SHORT[t]]
            L.append(f"| {name} | {SHORT[t]} | " + " | ".join(str(v) for v in b_) + f" | {sum(b_)} |")
    L.append("\n- 验收结论的翻转：" + ("；".join(flips) if flips else "没有（三个版本两关的过 / 不过都相同）") + "。"
             + "".join(f" {name} 的 R² 门槛状态有变化：{'、'.join(sens[name]['r2_gate_changes'])}。" for name, _, _ in vers if sens[name].get("r2_gate_changes")))
    data["sensitivity"] = {**sens, "flips": flips}
    if flips:
        L.insert(3, "**敏感性让验收结论翻转（提交审阅）：" + "；".join(flips) + "（见第 8 节）。**\n")

    # ---------------- 9. 成本 ----------------
    tot = {}
    for rec in recs:
        for k, (n, t_) in rec["timing"]["cost"].items():
            c = tot.setdefault(k, [0, 0.0])
            c[0] += n
            c[1] += t_
    walls = [rec["timing"]["wall"] for rec in recs]
    nm = {"zero": "零偏移参照", "p95": "P95 参照", "run": "生成重放（含筛选）", "delta": "增量重放 A", "setup_only": "只做落稳（挪动无效、窗口放不下）",
          "B": "B 诊断（被联合标记的）"}
    L.append("\n## 9. 成本（各来源累计；停下前的 47 条来源是旧代码跑的，没有 B；两次中断里被停掉的部分没有计入）\n")
    L.append("- 全量生成：" + "；".join(f"{nm[k]} {v[0]} 次、{v[1] / 60:.1f} 分钟" for k, v in tot.items() if v[0])
             + f"；每条来源墙钟中位 {np.median(walls):.0f} 秒、合计 {sum(walls) / 60:.1f} 分钟（并行前）。")
    for fname, title in (("regression.json", "回归（原判据）"), ("regression_rev.json", "回归（第一次修订）"), ("regression_rev2.json", "回归（第二次修订）"),
                         ("check16.json", "7 例与对照（第一次修订的步 2）"), ("recheck/recheck.json", "补核（第一次修订的步 3）"),
                         ("case_demo10_j13/case.json", "#7 demo_10 尝试 13 的子步证据（第二次修订的步 2）")):
        if (d / fname).exists():
            j_ = json.load(open(d / fname))
            cst = j_["summary"]["cost"] if "summary" in j_ else j_["cost"]
            L.append(f"- {title}：" + "；".join(f"{nm[k]} {v[0]} 次、{v[1]:.0f} 秒" for k, v in cst.items() if v[0]) + "。")
    data["cost"] = tot

    # ---------------- 10. 协议修订的记录 ----------------
    n_orig = sum(not r["delta_replay"]["success"] or r["delta_replay"]["tcp_dev_mm_max"] > 0.1 for r in com)
    n_pre = [r for r in com if r["delta_check"]["early_tcp_mm"] > 1000 * G1_LINE]
    n_after = [r for r in n_pre if (r["delta_check"].get("early") or {}).get("kind") == "接触后早期分叉"]
    n_hard = [r for r in n_pre if (r["delta_check"].get("early") or {}).get("kind") == "无接触段的早期分叉"]
    L.append("\n## 10. 协议修订的记录（增量重放的判据）\n")
    L.append("| 版本 | 定下的时候 | 规则 | 触发修订的个例 | 在全部共同合格上受影响的条数 |")
    L.append("|---|---|---|---|---|")
    L.append(f"| 原线 | P4b（P4 的 69 条最大 0.0146 毫米） | 增量重放终态成功且全程 TCP 差 ≤ 0.1 毫米，否则停下 | 7 例（#1 demo_0 j2、demo_19 j6，#7 demo_32 j7，"
             f"#2 demo_5 j13、demo_17 j38、demo_24 j10、demo_44 j3）超线，G1 在已完成 47 条来源时停下 | 不符原线 {n_orig} 条（第 8 节版本一去掉的） |")
    L.append(f"| 第一次修订 | 看过 7 例之后 | 硬停：局部检查、非有限值、离桌前（t < t_lift）TCP 差 > 0.1 毫米；其余超线记联合标记 | #7 demo_10 j13 离桌前 0.145 毫米，"
             f"续跑在完成 100 条来源时停下 | 原线不符的 {n_orig} 条都不再停；离桌前超线 {len(n_pre)} 条，在第一次修订下都是硬停 |")
    L.append(f"| 第二次修订（冻结） | 看过 #7 demo_10 j13 之后 | 早期分叉的硬停只在 t ≤ k 且 t < t_lift；t > k 的离桌前超线记\"接触后早期分叉\"（联合标记、逐例复审） | — | "
             f"离桌前超线 {len(n_pre)} 条里接触后早期分叉 {len(n_after)}、无接触段硬停 {len(n_hard)} |")
    data["revisions"] = {"orig_line_fail": n_orig, "pre_lift_exceed": len(n_pre), "after_contact": len(n_after), "no_contact_hard": len(n_hard)}

    # ---------------- 11. 预测对照 ----------------
    yn = lambda b: "成立" if b else "不成立"
    allcov = all(acc[SHORT[t]]["cover_ok"] for t in texts)
    alln = all(acc[SHORT[t]]["neff_ok"] for t in texts)
    nfail = [SHORT[t] for t in texts if not acc[SHORT[t]]["neff_ok"]]
    ntot = len(com)
    frac = {k: v[0] / v[1] for k, v in reach.items()}
    c7 = [r for r in com if r["text"] == I7]
    s0 = sum(g1_sector(r["achieved"]) == 0 for r in c7)
    allr2 = all(all(r2[SHORT[t]]["ok"]) for t in texts)
    le5 = all(fl[SHORT[t]]["flagged"] <= 0.05 * fl[SHORT[t]]["common"] for t in texts)
    aF_res = sum(not r["delta_check"]["success"]["A"] for r in com if r["dc_from"] in ("续跑", "第二次续跑"))
    ec2 = [r for r in com if r["dc_from"] == "第二次续跑" and (r["delta_check"].get("early") or {}).get("kind") == "接触后早期分叉"
           and (r["task"], r["demo"], r["attempt"]) != G1_CASE58]
    cov2 = acc[SHORT[I2]]["cover"]
    aF_all = sum(not r["delta_check"]["success"]["A"] for r in com)
    L.append("\n## 11. 预测对照\n")
    L.append(f"- Claude 1：三条指令的来源覆盖都过线——{yn(allcov)}（" + "、".join(f"{SHORT[t]} {acc[SHORT[t]]['cover']}" for t in texts) + "）。")
    L.append(f"- Claude 2：三条指令的 N_eff 都过线——{yn(alln)}（" + "、".join(f"{SHORT[t]} {acc[SHORT[t]]['neff']:.2f}" for t in texts) + "）"
             + (f"；不过的：{'、'.join(nfail)}" if nfail else "") + "。")
    L.append(f"- Claude 3：共同合格总数落在 950~1200——{yn(950 <= ntot <= 1200)}（{ntot}）。")
    L.append(f"- Claude 4：#7 达到 10 条的来源比例低于 #1、#2 各自的比例——{yn(frac['#7'] < frac['#1'] and frac['#7'] < frac['#2'])}"
             f"（#1 {frac['#1']:.2f}、#7 {frac['#7']:.2f}、#2 {frac['#2']:.2f}）。")
    L.append(f"- Claude 5：#7 共同合格里实测偏移在 +x 扇区的占比 < 1/16——{yn(len(c7) > 0 and s0 / len(c7) < 1 / 16)}（{s0}/{len(c7)}"
             + (f" = {s0 / len(c7):.3f}" if c7 else "") + "）。")
    L.append(f"- Claude 6：(d) 层 6 个 R² 全部达到门槛——{yn(allr2)}。")
    L.append(f"- Claude 7（停下点的审阅时登记）：三条指令的联合标记都 ≤ 该指令共同合格数的 5%——{yn(le5)}（"
             + "、".join(f"{SHORT[t]} {fl[SHORT[t]]['flagged']}/{fl[SHORT[t]]['common']}" for t in texts) + "）。")
    L.append(f"- Claude 8（停下点的审阅时登记）：全部续跑中至少出现 1 条 A 终态失败——{yn(aF_res >= 1)}（两次续跑 {aF_res} 条；连同补核共 {aF_all} 条）。")
    L.append(f"- Claude 9（续跑离桌前分叉的审阅时登记）：剩下 36 条来源里至少再出现 1 例接触后早期分叉——{yn(len(ec2) >= 1)}（{len(ec2)} 例"
             + ("：" + "、".join(f"{SHORT[r['text']]} {r['demo']} j{r['attempt']}" for r in ec2) if ec2 else "") + "；不算 #7 demo_10 尝试 13）。")
    L.append(f"- Claude 10（续跑离桌前分叉的审阅时登记）：#2 的来源覆盖最终过线（≥ 36/45）——{yn(cov2 >= 36)}（{cov2}/45）。")
    L.append("- Astra：未登记。")
    data["predictions"] = {"cover_all": allcov, "neff_all": alln, "neff_fail": nfail, "total_common": ntot, "reach_frac": frac,
                           "c7_sector0": [s0, len(c7)], "r2_all": allr2, "flag_le5_all": le5, "A_fail_resumed": aF_res, "A_fail_all": aF_all,
                           "after_contact_early_new": len(ec2), "cover_2": cov2}
    L.append("\n口径：只描述；不外推到训练结果；\"未执行\"与\"被拒绝\"分开报。G1 的接受数只针对这张请求表与这套规则。"
             "增量重放的判据看过个案之后修订过两次（第 10 节），第二次之后冻结。")

    # ---------------- 产出：results.json、HDF5 ----------------
    keep = ("i", "j", "seed", "task", "demo", "text", "attempt", "r", "theta", "requested", "achieved", "dz", "valid", "why", "L1", "fit1", "fit2",
            "L1_act", "L2_act", "category", "first_reason", "all_reasons", "reasons", "rescue_fail", "first_violation", "tracking_mm", "tc_rel",
            "delta_replay", "delta_check", "dc_from", "resumed", "contact_k", "first_contact", "source_faithful", "source_grasp")
    data["rows"] = [{k: r.get(k) for k in keep} | ({"n_pause": r["pause"]["n_pause"]} if "pause" in r else {}) for r in rows]
    data["unexecuted"] = {"total": sum(rec["unexecuted"] for rec in recs), **{SHORT[t]: sum(rec["unexecuted"] for rec in recs if rec["text"] == t) for t in texts}}
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    train, val, instructions, cfg = train_split()
    manifest = split_manifest(cfg, train, val, instructions)
    tr = {(s["task"], s["demo"]) for s in train}
    prov = json.dumps(Pv.collect(out_dir=d), ensure_ascii=False)
    for kind, out in outs.items():
        S_ = com if kind == "common" else abs_
        gen_cfg = {"design": {"H1": Dg.H1, "H2": Dg.H2, "M": Dg.M, "V": Dg.V, "LIFT": Dg.LIFT, "z_e": "EefTarget 标签的 z"},
                   "requests": "runs/demogen/g1/requests.json（136 × 40，70 毫米圆盘内按面积均匀）", "requests_sha256": h,
                   "progress_rule": "暂停式推进（CLAUDE.md P4b）：本步推进合法就推进；否则只有保持上一偏移也合法、且仍能按时完成时才暂停一个索引；"
                                    "禁止跳步追赶；两种都不合法 / 终点逾期 / 固定步越界 / 旋转越界判补救失败",
                   "bound": 1.0, "bound_meaning": "增量标签平移、旋转各分量 |a| ≤ 1（物理边界）", "quota": G1_QUOTA, "max_attempts": G1_N,
                   "set": "共同合格（物理筛选全部通过、补救成功）" if kind == "common" else "只在绝对模式下合格（物理筛选全部通过、补救失败）",
                   "config": "D+G：绝对目标、完全同步、G、保持 10 步", "env_seed": 0, "settle_steps": 10, "mujoco": mujoco.__version__,
                   "filters": "与 P4 相同，窗口换成实际长度", "pen_margin": PEN_MARGIN}
        with h5py.File(out, "w") as f:
            f.attrs["generation_config"] = json.dumps(gen_cfg, ensure_ascii=False)
            f.attrs["split"] = json.dumps({"n_val_demos": 2, "split_seed": 42})
            f.attrs["extracted_sha256"] = Pv.sha256_file(Config().states_path)
            f.attrs["split_manifest_sha256"] = Pv.sha256_bytes(manifest.encode("utf-8"))
            f.attrs["requests_sha256"] = h
            f.attrs["provenance"] = prov
            g = f.create_group("demos")
            for r in S_:
                if (r["task"], r["demo"]) not in tr:
                    raise SystemExit(f"来源 {r['task']} {r['demo']} 不是训练示教")
                z = np.load(d / "npz" / kind / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
                T = T_of[(r["task"], r["demo"])]
                assert len(z["flats"]) == T + 1 and len(z["eef_target"]) == T
                hh = g.create_group(f"{r['task']}__{r['demo']}__{r['attempt']:02d}")
                for name, k in (("states", "flats"), ("actions_eef_target", "eef_target"), ("actions_delta", "delta"), ("commands_absolute", "commands"),
                                ("delta_grade_pos", "grade_pos"), ("delta_grade_rot", "grade_rot"), ("segment_id", "segment_id"),
                                ("is_interpolated", "is_interpolated"), ("offset", "offset"), ("n1", "n1"), ("n2", "n2"), ("paused", "paused")):
                    hh.create_dataset(name, data=z[k])
                hh.create_dataset("source_frame_id", data=np.arange(T))
                s = src_of[(r["task"], r["demo"])]
                at = {"source_demo_ids": json.dumps([f"{r['task']}/{r['demo']}"]), "instruction": r["text"], "generation_seed": json.dumps(r["seed"]),
                      "attempt": r["attempt"], "sampled_offset": r["requested"], "achieved_offset": r["achieved"], "settle_steps": 10,
                      "env_mode": "absolute", "tracking_error_mm": json.dumps(r["tracking_mm"]), "reference_object_id": s["obj"],
                      "reference_pose_source": z["obj0_src"], "reference_pose_new": z["obj0_new"],
                      "applied_transform": json.dumps({"object_translation_xy": r["requested"], "trajectory_offset_xy": r["achieved"]}),
                      "windows": json.dumps([[0, r["L1_act"]], [s["t_lift"], r["L2_act"]]]), "delta_common_set": kind == "common",
                      "L1_act": r["L1_act"], "L2_act": r["L2_act"], "L_nominal": r["L1"], "n_pauses": r["pause"]["n_pause"]}
                at["contact_boundary"] = json.dumps({"computed": "contact_k" in r, "k": r.get("contact_k"), "k_inf": "contact_k" in r and r["contact_k"] is None,
                                                     "first_contact": r.get("first_contact")}, ensure_ascii=False)
                if kind == "absolute_only":
                    at["rescue_fail"] = json.dumps(r["rescue_fail"], ensure_ascii=False)
                else:                       # 修订后的增量重放判据：联合标记与 A/O 指标（被标记的另有 B/O、A/B）
                    x = r["delta_check"]
                    at["joint_flag"] = bool(x["flag"])
                    at["joint_flag_reasons"] = json.dumps(x["flag_reasons"], ensure_ascii=False)
                    at["delta_check_from"] = r["dc_from"]
                    at["early_divergence"] = json.dumps(x.get("early"), ensure_ascii=False)
                    at["delta_replay"] = json.dumps({"success_A": x["success"]["A"], "early_tcp_mm": x["early_tcp_mm"], **r["delta_replay"],
                                                     "A_vs_O": x["cmp"]["A/O"]}, ensure_ascii=False)
                    if x["flag"]:
                        at["delta_replay_B"] = json.dumps({"success_B": x["success"]["B"], "B_vs_O": x["cmp"]["B/O"], "A_vs_B": x["cmp"]["A/B"]},
                                                          ensure_ascii=False)
                for k, v in at.items():
                    hh.attrs[k] = v
        L.append(f"\n生成数据：{out}（{len(S_)} 条）。")
    write(d, L, data)


# ======================================================================
# G2 第 0 步：手掌与手臂接触的只读审计（设计见 CLAUDE.md"G2 第 0 步"；不改 G1 的任何结果）
# ======================================================================
G2A_DIR = OUT / "g2_audit"
G2A_ARMPALM = ("arm", "palm")
G2A_STAGES = ("settle", "replay", "W1", "W2")
G2A_STAGE_ZH = {"settle": "落稳", "replay": "正式重放", "W1": "W1", "W2": "W2"}
G2A_ROLE_ZH = {"grasped": "被抓物体", "target": "放置目标", "other_obj": "其他物体", "fixture": "设施", "table": "桌面"}
G2A_SETTLE = 10


def g2a_align(rec, T, settle=G2A_SETTLE):
    """记录器的步号对齐：落稳段 = 策略步 0…settle − 1（种类 hold），正式重放 = 策略步 settle…settle + T − 1（种类 step），每步 SUBSTEPS 个子步，
    按记录顺序；接触行指向存在的子步。→ step0（= settle）；不符就 SystemExit。"""
    from cerebel.demogen.replay import SUBSTEPS, replay_contact_rows
    from cerebel.envs.libero.substeps import KINDS
    meta = np.asarray(rec.get("meta", np.zeros((0, 3))))
    n = settle + T
    ok = (meta.ndim == 2 and len(meta) == n * SUBSTEPS and np.array_equal(meta[:, 0], np.repeat(np.arange(n), SUBSTEPS))
          and np.array_equal(meta[:, 1], np.tile(np.arange(SUBSTEPS), n))
          and np.all(meta[:settle * SUBSTEPS, 2] == KINDS.index("hold")) and np.all(meta[settle * SUBSTEPS:, 2] == KINDS.index("step")))
    if not ok:
        raise SystemExit(f"接触记录与落稳 {settle} 步 + 正式重放 {T} 步对不齐，停下")
    try:
        replay_contact_rows(rec, settle, T)
    except ValueError as e:
        raise SystemExit(f"接触记录缺失或对不齐（{e}），停下")
    return settle


def g2a_runs(sub_rows):
    """按子步去重后的行号（升序）→ (最长连续段的子步数, 段数)。"""
    if not len(sub_rows):
        return 0, 0
    br = np.where(np.diff(sub_rows) != 1)[0]
    lens = np.diff(np.r_[0, br + 1, len(sub_rows)])
    return int(lens.max()), int(len(lens))


def g2a_contacts(rec, step0, masks, cmap, robot, body_name):
    """一端属于 robot（类别名的集合）、另一端是外界刚体（不是机器人）的接触，按（机器人类别, 外界刚体名）与阶段汇总 →
    {(机器人类别, 外界刚体名): {"role", "robot_bodies", "stages": {阶段: {"max_mm", "n_sub", "total_ms", "longest_ms", "segments", "first"}}}}。
    first = [策略步号（相对正式重放的第一步；落稳段为负）, 子步号]。机器人自碰、环境之间的接触不算。"""
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.replay import ROBOT, class_ids
    cc, sub, depth, body, meta = rec["contact_class"], rec["contact_sub"], rec["contact_depth"], rec["contact_body"], rec["meta"]
    if not len(cc):
        return {}
    rob_all = np.isin(cc, class_ids(rec, ROBOT))
    one = rob_all[:, 0] ^ rob_all[:, 1]
    rs = np.where(rob_all[:, 0], 0, 1)
    ar = np.arange(len(cc))
    rc, oc, rb, ob = cc[ar, rs], cc[ar, 1 - rs], body[ar, rs], body[ar, 1 - rs]
    sel = np.where(one & np.isin(rc, class_ids(rec, robot)))[0]
    names = rec["classes"]
    groups = {}
    for j in sel:
        groups.setdefault((names[int(rc[j])], body_name(int(ob[j]))), []).append(j)
    out = {}
    for key, js in groups.items():
        js = np.array(js)
        role = int(cmap[int(oc[js[0]])])
        x = {"role": Fd.CATS[role] if role >= 0 else None, "robot_bodies": sorted({body_name(int(b)) for b in rb[js]}), "stages": {}}
        for stg, m in masks.items():
            jj = js[m[sub[js]]]
            if not len(jj):
                continue
            rows = np.unique(sub[jj])
            longest, seg = g2a_runs(rows)
            r0 = rows[0]
            x["stages"][stg] = {"max_mm": float(1000 * depth[jj].max()), "n_sub": int(len(rows)), "total_ms": 2.0 * len(rows),
                                "longest_ms": 2.0 * longest, "segments": seg, "first": [int(meta[r0, 0] - step0), int(meta[r0, 1])]}
        if x["stages"]:
            out[key] = x
    return out


def g2a_masks(rec, step0, t_lift, L1, L2):
    """阶段掩码（子步行）：落稳 = 种类 hold；正式重放 = 种类 step；W1 = 重放步 [0, L1)；W2 = 重放步 [t_lift, t_lift + L2)。"""
    from cerebel.envs.libero.substeps import KINDS
    meta = rec["meta"]
    st = meta[:, 0] - step0
    rep = meta[:, 2] == KINDS.index("step")
    return {"settle": meta[:, 2] == KINDS.index("hold"), "replay": rep, "W1": rep & (st >= 0) & (st < L1),
            "W2": rep & (st >= t_lift) & (st < t_lift + L2)}


def g2a_compare(gen, ref):
    """生成对零偏移参照（同一刚体对、同一阶段）→ 每对、每阶段的 {gen, ref, diff_mm, status}；status：已有 / 新增 / 只在参照。"""
    out = []
    for key in sorted(set(gen) | set(ref)):
        g, r = gen.get(key), ref.get(key)
        x = {"robot": key[0], "body": key[1], "role": (g or r)["role"], "robot_bodies": (g or r)["robot_bodies"], "stages": {}}
        for stg in G2A_STAGES:
            gs = g["stages"].get(stg) if g else None
            rs_ = r["stages"].get(stg) if r else None
            if gs is None and rs_ is None:
                continue
            st = "已有" if gs and rs_ else ("新增" if gs else "只在参照")
            x["stages"][stg] = {"gen": gs, "ref": rs_, "status": st,
                                "diff_mm": None if gs is None else gs["max_mm"] - (rs_["max_mm"] if rs_ else 0.0)}
        out.append(x)
    return out


def g2a_init(args):
    if G2A_DIR.exists():
        raise SystemExit(f"{G2A_DIR} 已存在，不覆盖")
    (G2A_DIR / "parts").mkdir(parents=True)
    print(f"建立 {G2A_DIR}")


def g2a_part(args):
    """一份（按来源下标分份）：每条来源先用 G1 的参照路径重跑零偏移 D+G（g1_source_ctx 与 group_DG.json 核对），再用 G1 的执行路径（g1_attempt）
    重新生成该来源全部物理接受的示教；同轨核对；读 O 与零偏移参照的接触。"""
    import time
    if not G2A_DIR.exists():
        raise SystemExit(f"{G2A_DIR} 不存在：先跑 g2a --init")
    path = G2A_DIR / "parts" / f"part{args.part}of{args.nparts}.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    reqs, h = g1_load_requests()
    srcs = g1_sources()
    byij = {(q["i"], q["j"]): q for q in reqs["requests"]}
    g1rows = json.load(open(G1_DIR / "results.json"))["rows"]
    acc = {}
    for r in g1rows:
        if r["category"] in (G1_COMMON, G1_ABS):
            acc.setdefault(r["i"], []).append(r)
    g1src = g1_done_records()
    ctx = G1Ctx()
    out = {"sources": [], "demos": [], "requests_sha256": h}
    for i, s in enumerate(srcs):
        if i * args.nparts // len(srcs) != args.part:
            continue
        t0 = time.perf_counter()
        sc = g1_source_ctx(ctx, s)            # 零偏移参照：终态、D(15)、两指五类穿透与 group_DG.json 不同就停
        rec0 = g1src[i]
        src_chk = {"faithful": sc["faithful"] == rec0["faithful"], "grasp": sc["grasp"] == rec0["grasp"], "fallback": sc["fallback"] == rec0["fallback"]}
        T, tl = s["T"], s["t_lift"]
        z = sc["z"]
        st0z = g2a_align(z["rec"], T)
        bn = sc["rp"].scene.physics.model.body_id2name
        cmap = z["cmap"]
        out["sources"].append({"i": i, "task": s["task"], "demo": s["demo"], "text": s["text"], "checks": src_chk, "aligned": True,
                               "n_accepted": len(acc.get(i, []))})
        if not all(src_chk.values()):
            path.write_text(json.dumps({**out, "stopped": True}, ensure_ascii=False, default=float))
            raise SystemExit(f"来源 {i} 的零偏移参照与 G1 的来源记录不同（{src_chk}），停下")
        for r in sorted(acc.get(i, []), key=lambda x: x["j"]):
            j = r["j"]
            q = byij[(i, j)]
            row, arr = g1_attempt(ctx, sc, q["offset"], j, {"i": i, "j": j, "seed": q["seed"], "r": q["r"], "theta": q["theta"]})
            rec = ctx.rp.scene.substeps.arrays()          # O 的记录（A、B 用别的重放器）
            sub = "common" if r["category"] == G1_COMMON else "absolute_only"
            zf = np.load(G1_DIR / "npz" / sub / f"{s['task']}__{s['demo']}__{j:02d}.npz")
            same = {k: p4b_same(arr[k], zf[k]) for k in zf.files}
            chk = {"flats": same["flats"], "commands": same["commands"], "offset": same["offset"], "all_arrays": all(same.values()),
                   "category": row["category"] == r["category"], "L_act": [row["L1_act"], row["L2_act"]] == [r["L1_act"], r["L2_act"]]}
            st0 = g2a_align(rec, T)
            L1, L2 = row["L1_act"], row["L2_act"]
            mg, mz = g2a_masks(rec, st0, tl, L1, L2), g2a_masks(z["rec"], st0z, tl, L1, L2)
            if not cmap.tolist() == p4_cmap(rec, s, sc["goal"])[0].tolist():
                raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {j}：角色映射与零偏移参照不同，停下")
            ap = g2a_compare(g2a_contacts(rec, st0, mg, cmap, G2A_ARMPALM, bn), g2a_contacts(z["rec"], st0z, mz, cmap, G2A_ARMPALM, bn))
            fg = g2a_compare(g2a_contacts(rec, st0, mg, cmap, ("finger_l", "finger_r"), bn), g2a_contacts(z["rec"], st0z, mz, cmap, ("finger_l", "finger_r"), bn))
            d = {"i": i, "j": j, "task": s["task"], "demo": s["demo"], "text": s["text"], "category": r["category"],
                 "flag": (r.get("delta_check") or {}).get("flag"), "flag_reasons": (r.get("delta_check") or {}).get("flag_reasons"),
                 "t_lift": tl, "t_c": s["t_c"], "t_r": s["t_r"], "T": T, "L1_act": L1, "L2_act": L2, "checks": chk, "armpalm": ap, "fingers": fg}
            if (s["task"], s["demo"], j) == G1_CASE58:     # #7 demo_10 尝试 13：第 44~46 步的局部峰值（O 手掌–碗）与全程最大值分开
                cc_, sb_, dp_, bd_ = rec["contact_class"], rec["contact_sub"], rec["contact_depth"], rec["contact_body"]
                stp = rec["meta"][sb_, 0] - st0
                pi, bi = rec["classes"].index("palm"), rec["classes"].index("akita_black_bowl_1")
                pb = ((cc_[:, 0] == pi) & (cc_[:, 1] == bi)) | ((cc_[:, 1] == pi) & (cc_[:, 0] == bi))
                loc = pb & (stp >= 44) & (stp <= 46)
                full = pb & (stp >= 0)
                d["case58"] = {"local_44_46_mm": float(1000 * dp_[loc].max()), "full_replay_mm": float(1000 * dp_[full].max()),
                               "full_replay_step": int(stp[full][np.argmax(dp_[full])]), "pair_bodies": sorted({bn(int(b)) for b in bd_[pb].ravel()})}
            out["demos"].append(d)
            if not all(v for k, v in chk.items()):
                path.write_text(json.dumps({**out, "stopped": True}, ensure_ascii=False, default=float))
                raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {j}：同轨核对不同（{[k for k, v in chk.items() if not v]}），停下")
        out["sources"][-1]["wall"] = time.perf_counter() - t0
        print(f"[G2a {i:03d} {SHORT[s['text']]} {s['demo']}] 零偏移参照相同；复现 {len(acc.get(i, []))} 条，同轨核对全部相同"
              f"（{time.perf_counter() - t0:.0f} 秒）", flush=True)
    ctx.close()
    out["cost"] = ctx.cost
    path.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print(f"写入 {path}")


def g2a_dist(v):
    v = np.asarray(v, dtype=float)
    return {"n": int(len(v)), "median": float(np.median(v)) if len(v) else None, "p90": float(np.percentile(v, 90)) if len(v) else None,
            "p99": float(np.percentile(v, 99)) if len(v) else None, "max": float(v.max()) if len(v) else None}


def g2a_report(args):
    """合并各份、出报告：runs/demogen/g2_audit/report.md、results.json、contacts.jsonl（逐条的接触表）、sametrack.json。"""
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen import stats as S
    from cerebel.demogen.sources import load_sources
    d = G2A_DIR
    if (d / "report.md").exists():
        raise SystemExit(f"{d}/report.md 已存在，不覆盖")
    parts = sorted((d / "parts").glob("part*of*.json"))
    P = [json.load(open(f)) for f in parts]
    if any(p.get("stopped") for p in P):
        raise SystemExit("有中途停下的份，停下")
    srcs_out = sorted((x for p in P for x in p["sources"]), key=lambda x: x["i"])
    demos = sorted((x for p in P for x in p["demos"]), key=lambda x: (x["i"], x["j"]))     # 与 G1 的顺序相同（浮点求和的顺序）
    g1rows = json.load(open(G1_DIR / "results.json"))["rows"]
    want = {(r["task"], r["demo"], r["j"]) for r in g1rows if r["category"] in (G1_COMMON, G1_ABS)}
    got = {(x["task"], x["demo"], x["j"]) for x in demos}
    if len(srcs_out) != 136 or got != want or len(demos) != len(want):
        raise SystemExit(f"复现不完整（来源 {len(srcs_out)}、示教 {len(demos)}/{len(want)}），停下")
    texts = (I1, I7, I2)
    srcs = g1_sources()
    src_of = {(s["task"], s["demo"]): s for s in srcs}
    com = [x for x in demos if x["category"] == G1_COMMON]
    L = ["# 示教生成 v2 · G2 第 0 步：手掌与手臂接触的只读审计\n",
         "设计、预期与预测见 CLAUDE.md\"G1 的审阅\"\"G2 第 0 步\"（开跑前提交）。只复现与统计：不改 G1 的任何结果，不设剔除线、不剔除示教。"
         "O 用 G1 的执行路径（g1_attempt）与 requests.json 里同一个请求重新生成；零偏移参照用 G1 的参照路径（g1_source_ctx）。只描述，不做假设检验。\n"]
    data = {}
    # ---------------- 1. 同轨核对 ----------------
    nc = {k: sum(x["checks"][k] for x in demos) for k in demos[0]["checks"]}
    L.append("## 1. 同轨核对\n")
    L.append(f"- 物理接受的 {len(demos)} 条（共同合格 {len(com)}、只在绝对模式下合格 {len(demos) - len(com)}）：与 G1 存档的 NPZ 逐位相同——flats {nc['flats']}、commands {nc['commands']}、"
             f"offset {nc['offset']}、存档里的全部数组 {nc['all_arrays']}；类别相同 {nc['category']}；实际窗口相同 {nc['L_act']}。")
    L.append(f"- 零偏移参照 {len(srcs_out)} 条：终态、D(15)、两指的五类穿透（落稳、正式重放）与 group_DG.json 相同 {len(srcs_out)}（不同时 g1_source_ctx 已停下）；"
             f"零偏移忠实、有效抓取、P95 回退与 G1 的来源记录相同 {sum(all(x['checks'].values()) for x in srcs_out)}。")
    L.append(f"- 记录器的步号：{len(demos)} 条 O 与 {len(srcs_out)} 条参照都对齐（落稳 10 步 + 正式重放 T 步，每步 25 个子步）。")
    data["sametrack"] = {"demos": nc, "n_demos": len(demos), "sources": len(srcs_out)}
    (d / "sametrack.json").write_text(json.dumps({"demos": [{k: x[k] for k in ("i", "j", "task", "demo", "category", "checks")} for x in demos],
                                                  "sources": srcs_out}, ensure_ascii=False, indent=1))

    # ---------------- 2. 按指令、角色、阶段 ----------------
    def stage_items(x, which="armpalm"):
        for p_ in x[which]:
            for stg, v in p_["stages"].items():
                yield p_, stg, v
    L.append("\n## 2. arm / palm 与外界刚体的接触（按指令、角色、阶段；每条示教对每个刚体对只计一次）\n")
    L.append("每格：有接触的示教条数（新增 / 已有），最大穿透毫米（中位 / P90 / P99 / 最大），总时长毫秒（中位 / P90 / P99 / 最大）。"
             "\"新增\" = 同一来源的零偏移参照里同一刚体对、同一阶段没有接触；参照按生成示教的实际窗口切。"
             "一条示教在同一角色、同一阶段有几个刚体对时，取最大的那个值，只要有一对是新增就记为新增。\n")
    tab = {}
    for subset_name, S_ in (("全部物理接受", demos), ("共同合格", com)):
        L.append(f"\n**{subset_name}（{len(S_)} 条）**\n")
        L.append("| 指令 | 角色 | 阶段 | 示教条数（新增 / 已有） | 最大穿透（中位 / P90 / P99 / 最大） | 总时长 | 最长连续段 |")
        L.append("|---|---|---|---|---|---|---|")
        for t in texts:
            for role in Fd.CATS:
                for stg in G2A_STAGES:
                    per = {}
                    for x in S_:
                        if x["text"] != t:
                            continue
                        for p_, st_, v in stage_items(x):
                            if p_["role"] != role or st_ != stg or v["gen"] is None:
                                continue
                            key = (x["task"], x["demo"], x["j"])
                            cur = per.get(key)
                            if cur is None or v["gen"]["max_mm"] > cur["max_mm"]:
                                per[key] = {**v["gen"], "status": v["status"] if cur is None else ("新增" if "新增" in (v["status"], cur["status"]) else "已有")}
                    if not per:
                        continue
                    vals = list(per.values())
                    nn = sum(v["status"] == "新增" for v in vals)
                    dm, dt, dl = g2a_dist([v["max_mm"] for v in vals]), g2a_dist([v["total_ms"] for v in vals]), g2a_dist([v["longest_ms"] for v in vals])
                    tab[f"{subset_name}|{SHORT[t]}|{role}|{stg}"] = {"n": len(vals), "new": nn, "existing": len(vals) - nn, "depth": dm, "total_ms": dt, "longest_ms": dl}
                    f_ = lambda q: f"{q['median']:.2f} / {q['p90']:.2f} / {q['p99']:.2f} / {q['max']:.2f}"
                    g_ = lambda q: f"{q['median']:.0f} / {q['p90']:.0f} / {q['p99']:.0f} / {q['max']:.0f}"
                    L.append(f"| {SHORT[t]} | {G2A_ROLE_ZH[role]} | {G2A_STAGE_ZH[stg]} | {len(vals)}（{nn} / {len(vals) - nn}） | {f_(dm)} | {g_(dt)} | {g_(dl)} |")
    data["by_instruction_role_stage"] = tab

    # ---------------- 3. 按来源的深度差 ----------------
    L.append("\n## 3. 按来源：生成对零偏移参照，同对同阶段的深度差（毫米；新增的参照深度记 0）\n")
    L.append("| 指令 | 来源 | 物理接受 | 有 arm / palm 接触的（对 × 阶段）项 | 深度差 中位 / P90 / 最大 | 深度差 > 1 毫米的示教 |")
    L.append("|---|---|---|---|---|---|")
    by_src = {}
    for x in demos:
        by_src.setdefault((x["text"], x["demo"]), []).append(x)
    sd = {}
    for s in srcs:
        X = by_src.get((s["text"], s["demo"]), [])
        diffs = [v["diff_mm"] for x in X for _, _, v in stage_items(x) if v["diff_mm"] is not None]
        nb = sum(any((v["diff_mm"] or 0) > 1.0 for _, _, v in stage_items(x)) for x in X)
        dd = g2a_dist(diffs) if diffs else None
        sd[f"{SHORT[s['text']]} {s['demo']}"] = {"n": len(X), "items": len(diffs), "diff": dd, "n_gt1": nb}
        if X:
            L.append(f"| {SHORT[s['text']]} | {s['demo']} | {len(X)} | {len(diffs)} | "
                     + (f"{dd['median']:.2f} / {dd['p90']:.2f} / {dd['max']:.2f}" if dd else "—") + f" | {nb} |")
    data["by_source"] = sd

    # ---------------- 4. 列表 ----------------
    gt1 = [x for x in demos if any((v["diff_mm"] or 0) > 1.0 for _, _, v in stage_items(x))]
    kg = {(x["task"], x["demo"], x["j"]) for x in gt1}
    in_gt1 = lambda x: (x["task"], x["demo"], x["j"]) in kg
    newc = [(x, p_, stg, v) for x in demos for p_, stg, v in stage_items(x) if v["status"] == "新增"]
    L.append(f"\n## 4. 列表\n\n深度差 > 1 毫米的示教 {len(gt1)} 条（共同合格 {sum(x['category'] == G1_COMMON for x in gt1)}、只在绝对模式下合格 "
             f"{sum(x['category'] == G1_ABS for x in gt1)}）；全部新增接触 {len(newc)} 项（对 × 阶段）、涉及 {len({(x['task'], x['demo'], x['j']) for x, *_ in newc})} 条示教。\n")
    L.append("**深度差 > 1 毫米的（对 × 阶段）项**\n")
    L.append("| 示教 | 类别 | 联合标记 | 刚体对 | 角色 | 阶段 | 生成 / 参照最大穿透（毫米） | 深度差 | 总时长 / 最长连续（毫秒） | 第一次接触（步, 子步） | 新增 / 已有 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rows_gt1 = []
    for x in gt1:
        for p_, stg, v in stage_items(x):
            if (v["diff_mm"] or 0) > 1.0:
                rows_gt1.append((x, p_, stg, v))
                g = v["gen"]
                L.append(f"| {SHORT[x['text']]} {x['demo']} j{x['j']} | {'共同' if x['category'] == G1_COMMON else '绝对'} | "
                         f"{'是' if x['flag'] else ('否' if x['flag'] is False else '—')} | {p_['robot']}–{p_['body']} | {G2A_ROLE_ZH[p_['role']]} | {G2A_STAGE_ZH[stg]} | "
                         f"{g['max_mm']:.2f} / {(v['ref'] or {}).get('max_mm', 0.0):.2f} | {v['diff_mm']:.2f} | {g['total_ms']:.0f} / {g['longest_ms']:.0f} | "
                         f"{g['first'][0]}, {g['first'][1]} | {v['status']} |")
    L.append("\n**全部新增接触（对 × 阶段）**\n")
    L.append("| 示教 | 类别 | 联合标记 | 刚体对 | 角色 | 阶段 | 最大穿透（毫米） | 总时长 / 最长连续（毫秒） | 第一次接触（步, 子步） |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for x, p_, stg, v in newc:
        g = v["gen"]
        L.append(f"| {SHORT[x['text']]} {x['demo']} j{x['j']} | {'共同' if x['category'] == G1_COMMON else '绝对'} | "
                 f"{'是' if x['flag'] else ('否' if x['flag'] is False else '—')} | {p_['robot']}–{p_['body']} | {G2A_ROLE_ZH[p_['role']]} | {G2A_STAGE_ZH[stg]} | "
                 f"{g['max_mm']:.2f} | {g['total_ms']:.0f} / {g['longest_ms']:.0f} | {g['first'][0]}, {g['first'][1]} |")
    data["gt1"] = [{"case": f"{SHORT[x['text']]} {x['demo']} j{x['j']}", "category": x["category"], "flag": x["flag"], "pair": [p_["robot"], p_["body"]],
                    "role": p_["role"], "stage": stg, **v} for x, p_, stg, v in rows_gt1]
    data["new"] = [{"case": f"{SHORT[x['text']]} {x['demo']} j{x['j']}", "category": x["category"], "flag": x["flag"], "pair": [p_["robot"], p_["body"]],
                    "role": p_["role"], "stage": stg, **v} for x, p_, stg, v in newc]
    c58 = [x for x in demos if "case58" in x]
    if c58:
        c = c58[0]["case58"]
        ref = json.load(open(G1_DIR / "case_demo10_j13" / "case.json"))["evidence"]["before_first_exceed"]["O"]
        rv = next((y["max_depth"] for y in ref if (y["robot"], y["other"]) == ("palm", "akita_black_bowl_1")), None)
        same = rv is not None and abs(1000 * rv - c["local_44_46_mm"]) == 0.0
        L.append(f"\n- #7 demo_10 尝试 13：O 手掌–碗在第 44~46 步的局部峰值 {c['local_44_46_mm']:.4f} 毫米（G1 个例固化里超线之前的值 {1000 * rv:.4f}，"
                 f"{'逐位相同' if same else '**不同**'}）；全程最大 {c['full_replay_mm']:.4f} 毫米（第 {c['full_replay_step']} 步）。两者不混用。")
        data["case58"] = {**c, "g1_case_mm": 1000 * rv, "same": same}

    # ---------------- 5. 敏感性 ----------------
    orig_all, _, _ = load_sources()
    T_of = {(s["task"], s["demo"]): s["T"] for s in srcs}
    win = lambda x: T_of[(x["task"], x["demo"])] - 7
    gxe = {}
    for x in com:
        z = np.load(G1_DIR / "npz" / "common" / f"{x['task']}__{x['demo']}__{x['j']:02d}.npz")
        gxe[(x["task"], x["demo"], x["j"])] = (1000 * z["obj0_new"][:2], 1000 * z["eef_target"][src_of[(x["task"], x["demo"])]["t_c"], :2])
    ach = {(r["task"], r["demo"], r["j"]): r["achieved"] for r in g1rows}

    def acc_of(C):
        o = {}
        for t in texts:
            W = {}
            for x in C:
                if x["text"] == t:
                    W[x["demo"]] = W.get(x["demo"], 0) + win(x)
            ne = g1_neff(W)
            o[SHORT[t]] = {"n": sum(x["text"] == t for x in C), "cover": len(W), "neff": ne, "cover_ok": len(W) >= G1_COVER[t], "neff_ok": ne >= G1_NEFF[t]}
        return o

    def r2_of(C):
        o = {}
        for t in texts:
            oa = [x for x in orig_all if x["text"] == t]
            ob = [x for x in oa if (x["task"], x["demo"]) in src_of]
            xa, ea = 1000 * np.array([x["x0"] for x in oa]), 1000 * np.array([x["e_tc"] for x in oa])
            xb, eb = 1000 * np.array([x["x0"] for x in ob]), 1000 * np.array([x["e_tc"] for x in ob])
            Ct = [x for x in C if x["text"] == t]
            xc = np.array([gxe[(x["task"], x["demo"], x["j"])][0] for x in Ct])
            ec = np.array([gxe[(x["task"], x["demo"], x["j"])][1] for x in Ct])
            wa = np.array([x["T"] - 7 for x in oa], dtype=np.float64)
            wc = np.array([win(x) for x in Ct], dtype=np.float64)
            rdw = S.axis_regression_weighted(np.r_[xa, xc], np.r_[ea, ec], np.r_[0.5 * wa / wa.sum(), 0.5 * wc / wc.sum()])
            o[SHORT[t]] = {"a": S.axis_regression(xa, ea)["r2"].tolist(), "b": S.axis_regression(xb, eb)["r2"].tolist(),
                           "c": S.axis_regression(xc, ec)["r2"].tolist(), "d": rdw["r2"].tolist(),
                           "ok": [bool(rdw["r2"][k] >= G1_R2_GATE[t][k]) for k in range(2)]}
        return o
    g1res = json.load(open(G1_DIR / "results.json"))
    full_acc, full_r2 = acc_of(com), r2_of(com)
    for t in texts:                         # 全部共同合格时与 G1 的报告逐位相同（同一套算法）
        a_, g_ = full_acc[SHORT[t]], g1res["acceptance"][SHORT[t]]
        assert (a_["n"], a_["cover"], a_["neff"]) == (g_["n"], g_["cover"], g_["neff"]), (a_, g_)
        assert all(full_r2[SHORT[t]][k] == g1res["r2"][SHORT[t]][k] for k in ("a", "b", "c", "d")), SHORT[t]
    keep = [x for x in com if not in_gt1(x)]
    sens = {"全部共同合格": {"n": len(com), "acceptance": full_acc, "r2": full_r2}, "去掉深度差 > 1 毫米": {"n": len(keep), "acceptance": acc_of(keep), "r2": r2_of(keep)}}
    for name, C in (("全部共同合格", com), ("去掉深度差 > 1 毫米", keep)):
        sens[name]["band"] = {SHORT[t]: [sum(x["text"] == t and g1_band(ach[(x["task"], x["demo"], x["j"])]) == b for x in C) for b in range(len(G1_BANDS))]
                              for t in texts}
    L.append("\n## 5. 敏感性（只作参考，不是新门槛；共同合格里去掉\"深度差 > 1 毫米\"的示教）\n")
    L.append("| 版本 | 条数 | " + " | ".join(f"{SHORT[t]}：条 / 覆盖 / N_eff" for t in texts) + " | 两关 |")
    L.append("|---|---|" + "---|" * len(texts) + "---|")
    for name in sens:
        a_ = sens[name]["acceptance"]
        L.append(f"| {name} | {sens[name]['n']} | " + " | ".join(
            f"{a_[SHORT[t]]['n']} / {a_[SHORT[t]]['cover']}{'' if a_[SHORT[t]]['cover_ok'] else '**✗**'} / {a_[SHORT[t]]['neff']:.2f}{'' if a_[SHORT[t]]['neff_ok'] else '**✗**'}"
            for t in texts) + f" | {'全部通过' if all(a_[SHORT[t]]['cover_ok'] and a_[SHORT[t]]['neff_ok'] for t in texts) else '**有不通过**'} |")
    L.append("\n**R² 四层（X / Y；(a)、(b) 不随生成示教变化）**\n")
    L.append("| 版本 | 指令 | (a) | (b) | (c) | (d)（门槛） |")
    L.append("|---|---|---|---|---|---|")
    for name in sens:
        for t in texts:
            rr = sens[name]["r2"][SHORT[t]]
            L.append(f"| {name} | {SHORT[t]} | {rr['a'][0]:.3f} / {rr['a'][1]:.3f} | {rr['b'][0]:.3f} / {rr['b'][1]:.3f} | {rr['c'][0]:.3f} / {rr['c'][1]:.3f} | "
                     f"{rr['d'][0]:.3f}{'' if rr['ok'][0] else '✗'} / {rr['d'][1]:.3f}{'' if rr['ok'][1] else '✗'}（{G1_R2_GATE[t][0]} / {G1_R2_GATE[t][1]}） |")
    L.append("\n**漏斗里的共同数（按实测偏移的半径带，厘米）**\n")
    L.append("| 版本 | 指令 | " + " | ".join(G1_BANDS) + " | 合计 |")
    L.append("|---|---|" + "---|" * (len(G1_BANDS) + 1))
    for name in sens:
        for t in texts:
            b_ = sens[name]["band"][SHORT[t]]
            L.append(f"| {name} | {SHORT[t]} | " + " | ".join(map(str, b_)) + f" | {sum(b_)} |")
    abs_ = [x for x in demos if x["category"] == G1_ABS]
    L.append(f"\n- 只在绝对模式下合格的 {len(abs_)} 条单独报告：深度差 > 1 毫米的 {sum(in_gt1(x) for x in abs_)} 条（"
             + "、".join(f"{SHORT[t]} {sum(in_gt1(x) and x['text'] == t for x in abs_)}/{sum(x['text'] == t for x in abs_)}" for t in texts) + "），不进这一版敏感性。")
    data["sensitivity"] = sens

    # ---------------- 6. 两指的对照 ----------------
    L.append("\n## 6. 两指与外界刚体的接触（对照；已有的穿透筛选在量，不纳入新增 / 已有的判读）\n")
    L.append("| 指令 | 角色 | 阶段 | 示教条数（新增 / 已有） | 最大穿透（中位 / P90 / P99 / 最大） | 深度差 > 1 毫米的条数 |")
    L.append("|---|---|---|---|---|---|")
    ftab = {}
    for t in texts:
        for role in Fd.CATS:
            for stg in G2A_STAGES:
                per = {}
                for x in demos:
                    if x["text"] != t:
                        continue
                    for p_, st_, v in stage_items(x, "fingers"):
                        if p_["role"] != role or st_ != stg or v["gen"] is None:
                            continue
                        key = (x["task"], x["demo"], x["j"])
                        cur = per.get(key)
                        dd_ = v["diff_mm"]
                        if cur is None:
                            per[key] = {"max_mm": v["gen"]["max_mm"], "new": v["status"] == "新增", "diff": dd_}
                        else:
                            per[key] = {"max_mm": max(cur["max_mm"], v["gen"]["max_mm"]), "new": cur["new"] or v["status"] == "新增", "diff": max(cur["diff"], dd_)}
                if not per:
                    continue
                vals = list(per.values())
                dm = g2a_dist([v["max_mm"] for v in vals])
                nn = sum(v["new"] for v in vals)
                ftab[f"{SHORT[t]}|{role}|{stg}"] = {"n": len(vals), "new": nn, "depth": dm, "n_gt1": sum(v["diff"] > 1.0 for v in vals)}
                L.append(f"| {SHORT[t]} | {G2A_ROLE_ZH[role]} | {G2A_STAGE_ZH[stg]} | {len(vals)}（{nn} / {len(vals) - nn}） | "
                         f"{dm['median']:.2f} / {dm['p90']:.2f} / {dm['p99']:.2f} / {dm['max']:.2f} | {ftab[f'{SHORT[t]}|{role}|{stg}']['n_gt1']} |")
    data["fingers"] = ftab

    # ---------------- 7. 预测对照 ----------------
    frac = {SHORT[t]: (sum(in_gt1(x) for x in com if x["text"] == t), sum(x["text"] == t for x in com)) for t in texts}
    tot = sum(in_gt1(x) for x in com)
    yn = lambda b: "成立" if b else "不成立"
    rates = {k: v[0] / v[1] for k, v in frac.items()}
    top7 = rates["#7"] > rates["#1"] and rates["#7"] > rates["#2"]
    L.append("\n## 7. 预测对照\n")
    L.append(f"- Claude 1：共同合格里存在 arm / palm 外界刚体对、深度差 > 1 毫米的示教，占比 ≤ 10%——{yn(tot / len(com) <= 0.10)}（{tot}/{len(com)} = {tot / len(com):.3f}）。")
    L.append(f"- Claude 2：这个占比在三条指令中 #7 最高——{yn(top7)}（" + "、".join(f"{k} {v[0]}/{v[1]} = {rates[k]:.3f}" for k, v in frac.items()) + "）。")
    L.append("- Astra：未登记。")
    data["predictions"] = {"frac_gt1_common": tot / len(com), "by_instruction": frac, "p1": tot / len(com) <= 0.10, "p2": top7}
    L.append("\n口径：只描述；不设事后剔除线；系统性的新增深碰撞交审阅决定，不在本任务里处理。")

    cost = {}
    for p in P:
        for k, (n, t_) in p["cost"].items():
            c_ = cost.setdefault(k, [0, 0.0])
            c_[0] += n
            c_[1] += t_
    L.append("\n成本：" + "；".join(f"{k} {v[0]} 次、{v[1] / 60:.1f} 分钟" for k, v in cost.items() if v[0])
             + f"；来源墙钟合计 {sum(x.get('wall', 0) for x in srcs_out) / 60:.1f} 分钟（并行前）。")
    data["cost"] = cost
    with open(d / "contacts.jsonl", "x") as f:
        for x in demos:
            f.write(json.dumps({k: x[k] for k in ("i", "j", "task", "demo", "text", "category", "flag", "flag_reasons", "t_lift", "L1_act", "L2_act",
                                                  "armpalm", "fingers") if k in x} | ({"case58": x["case58"]} if "case58" in x else {}), ensure_ascii=False) + "\n")
    write(d, L, data)


def cmd_g2a(args):
    if args.init:
        return g2a_init(args)
    if args.report:
        return g2a_report(args)
    return g2a_part(args)


# ======================================================================
# G2 第 0 步之二：#7 碗的运动审计（设计见 docs/demogen/g2.md；只读，不改 G1 与 g2_audit 的结果）
# ======================================================================
G2B_DIR = OUT / "g2_bowl"
G2B_BOWL = "akita_black_bowl_1"
G2B_THR = (2.0, 5.0, 10.0)                       # 毫米；10 是复审的触发线，2、5 只作描述
G2B_TOUCH_ZH = {"palm": "手掌", "finger_l": "左指", "finger_r": "右指", "cream_cheese_1": "奶酪", "arm": "手臂"}
G2B_SEGS = ("[0,t_c)", "[t_c,t_lift)", "[t_lift,t_r)", "[t_r,T)")


def g2b_zaxis(q):
    """四元数（wxyz，单位）→ 旋转矩阵的第三列（刚体的 z 轴，世界系）。"""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)


def g2b_mj_normalize4(v):
    """MuJoCo 的 mju_normalize4（xquat 由自由关节的 qpos 四元数这样得到）：模长与 1 差 ≤ mjMINVAL（1e-15）时原样，否则乘以 1 / 模长。"""
    n = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3])
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if abs(n - 1) <= 1e-15:
        return np.array(v, dtype=np.float64)
    inv = 1 / n
    return np.array([v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv])


def g2b_metrics(rec, step0, T, s):
    """碗在正式重放全部子步上的运动与接触（时间轴用来源的 t_c、t_lift、t_r）。→ (指标 dict, 序列 dict)。
    位移相对正式重放第 0 步第 0 个子步；倾角 = 碗的 z 轴与参照时刻 z 轴的夹角。接触只算与碗的、排除支撑面（第 0 步第 0 个子步时与碗接触的非机器人类别）。"""
    from cerebel.demogen.replay import ROBOT, class_ids
    from cerebel.envs.libero.specs import OBJECTS
    from cerebel.envs.libero.substeps import KINDS
    meta = rec["meta"]
    rep = np.where(meta[:, 2] == KINDS.index("step"))[0]
    st, su = meta[rep, 0] - step0, meta[rep, 1]
    ib, ic = OBJECTS.index(G2B_BOWL), OBJECTS.index(s["obj"])
    P, Q = rec["obj_pos"][rep, ib], rec["obj_quat"][rep, ib]
    d3 = 1000 * np.linalg.norm(P - P[0], axis=1)
    dh = 1000 * np.linalg.norm(P[:, :2] - P[0, :2], axis=1)
    zz = g2b_zaxis(Q)
    tilt = np.degrees(np.arccos(np.clip(zz @ zz[0], -1.0, 1.0)))
    tc, tl, tr = s["t_c"], s["t_lift"], s["t_r"]
    seg = {}
    for name, a, b in zip(G2B_SEGS, (0, tc, tl, tr), (tc, tl, tr, T)):
        m = (st >= a) & (st < b)
        if m.any():
            e = np.where(m)[0][-1]
            seg[name] = {"d3_max": float(d3[m].max()), "dh_max": float(dh[m].max()), "tilt_max": float(tilt[m].max()),
                         "d3_end": float(d3[e]), "dh_end": float(dh[e]), "tilt_end": float(tilt[e])}
    pre = st < tr
    out = {"review_d3": float(d3[pre].max()), "review_dh": float(dh[pre].max()), "review_tilt": float(tilt[pre].max()), "segments": seg,
           "full_d3": float(d3.max())}
    fr = su == 0                                     # 帧 s_t（t = 0…T − 1）
    cz = rec["obj_pos"][rep, ic, 2][fr]
    up = np.where(cz - cz[0] >= 0.02)[0]
    out["gen_lift"] = int(st[fr][up[0]]) if len(up) else None
    # 接触
    cls = list(rec["classes"])
    bci = cls.index(G2B_BOWL)
    cc, sub = rec["contact_class"], rec["contact_sub"]
    pos_of = np.full(len(meta), -1)
    pos_of[rep] = np.arange(len(rep))
    has_b = (cc == bci).any(axis=1) & (pos_of[sub] >= 0)
    other = np.where(cc[:, 0] == bci, cc[:, 1], cc[:, 0])
    rob = set(class_ids(rec, ROBOT))
    sup = {int(other[j]) for j in np.where(has_b & (sub == rep[0]))[0]} - rob
    cheese = cls.index(s["obj"])
    rel = has_b & ~np.isin(other, list(sup)) & (other != bci)
    out["support"] = sorted(cls[k] for k in sup)
    ft = None
    if rel.any():
        jj = np.where(rel)[0]
        p0 = int(pos_of[sub[jj]].min())
        who = sorted({cls[int(other[j])] for j in jj if pos_of[sub[j]] == p0})
        ft = {"pos": p0, "step": int(st[p0]), "substep": int(su[p0]), "who": who}
    out["first_touch"] = ft
    cbj = np.where(has_b & (other == cheese))[0]
    cb = None
    if len(cbj):
        p0 = int(pos_of[sub[cbj]].min())
        cb = {"pos": p0, "step": int(st[p0]), "substep": int(su[p0])}
    out["first_cheese_bowl"] = cb
    out["before_cheese_bowl_d3"] = (float(d3[:cb["pos"]].max()) if cb["pos"] > 0 else 0.0) if cb else out["review_d3"]
    cr = {}
    for thr in G2B_THR:
        ix = np.where(d3 >= thr)[0]
        if not len(ix):
            cr[f"{thr:g}"] = None
            continue
        p = int(ix[0])
        rel_t = "没有触碰" if ft is None else ("越线早于触碰" if p < ft["pos"] else ("同一子步" if p == ft["pos"] else "越线晚于触碰"))
        cr[f"{thr:g}"] = {"pos": p, "step": int(st[p]), "substep": int(su[p]), "vs_touch": rel_t, "vs_close": "早于闭合" if st[p] < tc else "不早于闭合"}
    out["crossing"] = cr
    dur = {}
    for k in sorted({int(other[j]) for j in np.where(rel)[0]} | ({cheese} if len(cbj) else set())):
        jj = np.where(has_b & (other == k))[0]
        rows = np.unique(pos_of[sub[jj]])
        dur[cls[k]] = {name: 2.0 * int(((st[rows] >= a) & (st[rows] < b)).sum()) for name, a, b in zip(G2B_SEGS, (0, tc, tl, tr), (tc, tl, tr, T))}
        dur[cls[k]]["first"] = [int(st[rows[0]]), int(su[rows[0]])]
    out["durations_ms"] = dur
    return out, {"d3": d3.astype(np.float32), "dh": dh.astype(np.float32), "tilt": tilt.astype(np.float32)}


def g2b_init(args):
    if G2B_DIR.exists():
        raise SystemExit(f"{G2B_DIR} 已存在，不覆盖")
    for sub in ("parts", "series", "curves"):
        (G2B_DIR / sub).mkdir(parents=True)
    print(f"建立 {G2B_DIR}")


def g2b_part(args):
    """一份（#7 的来源，按来源分份）：用 g2a 的原路径复现 #7 全部物理接受的示教与零偏移参照（g1_source_ctx、g1_attempt），同轨核对，量碗的运动与接触。"""
    import time
    if not G2B_DIR.exists():
        raise SystemExit(f"{G2B_DIR} 不存在：先跑 g2b --init")
    path = G2B_DIR / "parts" / f"part{args.part}of{args.nparts}.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    reqs, h = g1_load_requests()
    srcs = g1_sources()
    byij = {(q["i"], q["j"]): q for q in reqs["requests"]}
    g1rows = json.load(open(G1_DIR / "results.json"))["rows"]
    acc = {}
    for r in g1rows:
        if r["text"] == I7 and r["category"] in (G1_COMMON, G1_ABS):
            acc.setdefault(r["i"], []).append(r)
    audit = {}
    for line in open(G2A_DIR / "contacts.jsonl"):
        x = json.loads(line)
        if x["text"] == I7:
            audit[(x["task"], x["demo"], x["j"])] = x
    g1src = g1_done_records()
    idx7 = [i for i, s in enumerate(srcs) if s["text"] == I7]
    ctx = G1Ctx()
    out = {"sources": [], "demos": []}
    for k, i in enumerate(idx7):
        if k * args.nparts // len(idx7) != args.part:
            continue
        t0 = time.perf_counter()
        s = srcs[i]
        sc = g1_source_ctx(ctx, s)
        rec0 = g1src[i]
        chk = {"faithful": sc["faithful"] == rec0["faithful"], "grasp": sc["grasp"] == rec0["grasp"], "fallback": sc["fallback"] == rec0["fallback"]}
        T, tl = s["T"], s["t_lift"]
        z = sc["z"]
        st0z = g2a_align(z["rec"], T)
        zm, zs = g2b_metrics(z["rec"], st0z, T, s)
        np.savez_compressed(G2B_DIR / "series" / f"zero__{s['task']}__{s['demo']}.npz", **zs)
        bn = sc["rp"].scene.physics.model.body_id2name
        m_ = sc["rp"].scene.physics.model
        qa, _ = sc["rp"].scene.physics._free_joint(G2B_BOWL)
        jid = int(m_.body_jntadr[m_.body_name2id(sc["rp"].scene.physics.object_root_body(G2B_BOWL))])
        joint_ok = int(m_.jnt_type[jid]) == 0 and int(m_.jnt_qposadr[jid]) == qa and m_.body_id2name(int(m_.jnt_bodyid[jid])) == f"{G2B_BOWL}_main"
        out["sources"].append({"i": i, "task": s["task"], "demo": s["demo"], "checks": chk, "joint_ok": joint_ok, "bowl_qposadr": qa, "zero": zm,
                               "n_accepted": len(acc.get(i, []))})
        if not all(chk.values()) or not joint_ok:
            path.write_text(json.dumps({**out, "stopped": True}, ensure_ascii=False, default=float))
            raise SystemExit(f"来源 {i}：零偏移参照或碗的关节核对不符（{chk}，关节 {joint_ok}），停下")
        cmap = z["cmap"]
        for r in sorted(acc.get(i, []), key=lambda x: x["j"]):
            j = r["j"]
            q = byij[(i, j)]
            row, arr = g1_attempt(ctx, sc, q["offset"], j, {"i": i, "j": j, "seed": q["seed"], "r": q["r"], "theta": q["theta"]})
            rec = ctx.rp.scene.substeps.arrays()
            sub_ = "common" if r["category"] == G1_COMMON else "absolute_only"
            zf = np.load(G1_DIR / "npz" / sub_ / f"{s['task']}__{s['demo']}__{j:02d}.npz")
            c = {"all_arrays": all(p4b_same(arr[k_], zf[k_]) for k_ in zf.files), "category": row["category"] == r["category"],
                 "L_act": [row["L1_act"], row["L2_act"]] == [r["L1_act"], r["L2_act"]]}
            st0 = g2a_align(rec, T)
            rep_f = np.where((rec["meta"][:, 0] >= st0) & (rec["meta"][:, 1] == 0))[0]      # 每个正式步第 0 个子步 = 帧 s_t
            from cerebel.envs.libero.specs import OBJECTS
            ib = OBJECTS.index(G2B_BOWL)
            c["bowl_pos_eq_qpos"] = p4b_same(rec["obj_pos"][rep_f, ib], arr["flats"][:T, 1 + qa:1 + qa + 3])
            qq = arr["flats"][:T, 1 + qa + 3:1 + qa + 7]
            c["bowl_quat_eq_mj_normalized_qpos"] = p4b_same(rec["obj_quat"][rep_f, ib], np.array([g2b_mj_normalize4(v) for v in qq]))
            quat_raw_equal = int((rec["obj_quat"][rep_f, ib] == qq).all(axis=1).sum())    # 只作记录：qpos 模长与 1 差 > 1e-15 的帧，xquat 是归一化后的值
            L1, L2 = row["L1_act"], row["L2_act"]
            mg, mz = g2a_masks(rec, st0, tl, L1, L2), g2a_masks(z["rec"], st0z, tl, L1, L2)
            ap = g2a_compare(g2a_contacts(rec, st0, mg, cmap, G2A_ARMPALM, bn), g2a_contacts(z["rec"], st0z, mz, cmap, G2A_ARMPALM, bn))
            fg = g2a_compare(g2a_contacts(rec, st0, mg, cmap, ("finger_l", "finger_r"), bn),
                             g2a_contacts(z["rec"], st0z, mz, cmap, ("finger_l", "finger_r"), bn))
            ref = audit[(s["task"], s["demo"], j)]
            rt = lambda x: json.loads(json.dumps(x, default=float))
            c["audit_contacts"] = rt(ap) == ref["armpalm"] and rt(fg) == ref["fingers"]
            gm, gs = g2b_metrics(rec, st0, T, s)
            np.savez_compressed(G2B_DIR / "series" / f"{s['task']}__{s['demo']}__{j:02d}.npz", **gs)
            out["demos"].append({"i": i, "j": j, "task": s["task"], "demo": s["demo"], "category": r["category"], "achieved": r["achieved"],
                                 "quat_raw_equal_frames": [quat_raw_equal, T],
                                 "requested": r["requested"], "flag": (r.get("delta_check") or {}).get("flag"),
                                 "t_c": s["t_c"], "t_lift": tl, "t_r": s["t_r"], "T": T, "checks": c, "gen": gm})
            if not all(c.values()):
                path.write_text(json.dumps({**out, "stopped": True}, ensure_ascii=False, default=float))
                raise SystemExit(f"{SHORT[s['text']]} {s['demo']} 尝试 {j}：同轨核对不符（{[k_ for k_, v in c.items() if not v]}），停下")
        out["sources"][-1]["wall"] = time.perf_counter() - t0
        print(f"[G2b {i:03d} #7 {s['demo']}] 复现 {len(acc.get(i, []))} 条，同轨核对全部相同；零偏移 step < t_r 最大三维位移 {zm['review_d3']:.2f} 毫米"
              f"（{time.perf_counter() - t0:.0f} 秒）", flush=True)
    ctx.close()
    out["cost"] = ctx.cost
    path.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print(f"写入 {path}")


def g2b_report(args):
    """合并、交叉检查、出报告：runs/demogen/g2_bowl/report.md、results.json、bowl_table.jsonl（逐条表）、sametrack.json、curves/。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = G2B_DIR
    if (d / "report.md").exists():
        raise SystemExit(f"{d}/report.md 已存在，不覆盖")
    P = [json.load(open(f)) for f in sorted((d / "parts").glob("part*of*.json"))]
    if any(p.get("stopped") for p in P):
        raise SystemExit("有中途停下的份，停下")
    srcs_out = sorted((x for p in P for x in p["sources"]), key=lambda x: x["i"])
    demos = sorted((x for p in P for x in p["demos"]), key=lambda x: (x["i"], x["j"]))
    g1rows = json.load(open(G1_DIR / "results.json"))["rows"]
    want = {(r["task"], r["demo"], r["j"]) for r in g1rows if r["text"] == I7 and r["category"] in (G1_COMMON, G1_ABS)}
    if {(x["task"], x["demo"], x["j"]) for x in demos} != want or len(demos) != len(want) or len(srcs_out) != 43:
        raise SystemExit(f"复现不完整（来源 {len(srcs_out)}、示教 {len(demos)}/{len(want)}），停下")
    zero = {(x["task"], x["demo"]): x["zero"] for x in srcs_out}
    # 第 0 步审计里的"81 条"
    f81 = set()
    for line in open(G2A_DIR / "contacts.jsonl"):
        x = json.loads(line)
        if x["text"] == I7 and x["category"] == G1_COMMON and any((v["diff_mm"] or 0) > 1.0 for p in x["armpalm"] for v in p["stages"].values()):
            f81.add((x["task"], x["demo"], x["j"]))
    if len(f81) != 81:
        raise SystemExit(f"第 0 步审计里的 #7 深度差 > 1 毫米的共同合格是 {len(f81)} 条，不是 81，停下")
    key = lambda x: (x["task"], x["demo"], x["j"])
    # 交叉检查：共同集合 NPZ 的 flats[0 : t_lift + 1]（含来源 t_lift 那一帧），碗相对第 0 帧的最大水平位移；碗自由关节的 qpos 起点取各份核对过的值
    qas = {x["bowl_qposadr"] for x in srcs_out}
    if len(qas) != 1:
        raise SystemExit(f"碗自由关节的 qpos 起点不唯一（{qas}），停下")
    qa = qas.pop()
    hmax = {}
    for x in demos:
        if x["category"] != G1_COMMON:
            continue
        fl = np.load(G1_DIR / "npz" / "common" / f"{x['task']}__{x['demo']}__{x['j']:02d}.npz")["flats"]
        p = fl[:x["t_lift"] + 1, 1 + qa:1 + qa + 2]
        hmax[key(x)] = float(1000 * np.linalg.norm(p - p[0], axis=1).max())
    over = [k_ for k_, v in hmax.items() if v > 10.0]
    over_not81 = [k_ for k_ in over if k_ not in f81]
    v14 = hmax[("put_the_cream_cheese_in_the_bowl", "demo_14", 32)]
    xcheck = {"over10": len(over), "over10_not81": len(over_not81), "demo_14_j32_mm": round(v14, 2), "cases": [f"{k_[1]} j{k_[2]}" for k_ in sorted(over)]}
    ok_x = xcheck["over10"] == 14 and xcheck["over10_not81"] == 12 and xcheck["demo_14_j32_mm"] == 35.85
    (d / "crosscheck.json").write_text(json.dumps({**xcheck, "values": {f"{k_[1]} j{k_[2]}": hmax[k_] for k_ in sorted(over)}, "ok": ok_x}, ensure_ascii=False, indent=1))
    if not ok_x:
        raise SystemExit(f"交叉检查与预期不同（{xcheck}），取法可能有误，停下")
    # 逐条表
    for x in demos:
        x["zero"] = zero[(x["task"], x["demo"])]
        x["in81"] = key(x) in f81
        x["sector"] = g1_sector(x["achieved"])
        x["g10"], x["z10"] = x["gen"]["review_d3"] >= 10.0, x["zero"]["review_d3"] >= 10.0
    com = [x for x in demos if x["category"] == G1_COMMON]
    abs_ = [x for x in demos if x["category"] == G1_ABS]
    L = ["# 示教生成 v2 · G2 第 0 步之二：#7 碗的运动审计\n",
         "设计、判据与预测见 docs/demogen/g2.md（开跑前提交）。只读复现与统计：不改 G1 与 g2_audit 的结果，不剔除、不设新门槛。"
         "10 毫米只是复审的触发线，2、5 毫米只作描述。只描述，不做假设检验。\n"]
    data = {}
    nc = {k_: sum(x["checks"][k_] for x in demos) for k_ in demos[0]["checks"]}
    L.append("## 1. 同轨核对与交叉检查\n")
    L.append(f"- #7 物理接受的 {len(demos)} 条（共同合格 {len(com)}、只在绝对模式下合格 {len(abs_)}）：与 G1 存档的 NPZ 全部数组逐位相同 {nc['all_arrays']}；类别相同 {nc['category']}；"
             f"实际窗口相同 {nc['L_act']}；重算的掌 / 臂与两指接触表（生成与零偏移两边）与 g2_audit 的 contacts.jsonl 逐位相同 {nc['audit_contacts']}；"
             f"每个正式步第 0 个子步碗的 xpos 与 flats 里自由关节的 qpos 逐位相同 {nc['bowl_pos_eq_qpos']}，xquat 与按 MuJoCo 公式归一化后的 qpos 四元数逐位相同 "
             f"{nc['bowl_quat_eq_mj_normalized_qpos']}（不归一化时逐位相同的帧 {sum(x['quat_raw_equal_frames'][0] for x in demos)}/{sum(x['quat_raw_equal_frames'][1] for x in demos)}）。")
    L.append(f"- 零偏移参照 {len(srcs_out)} 条：与 group_DG.json 相同（不同时 g1_source_ctx 已停下），零偏移忠实、有效抓取、P95 回退与 G1 的来源记录相同 "
             f"{sum(all(x['checks'].values()) for x in srcs_out)}；碗根刚体上的关节是自由关节、qpos 起点一致 {sum(x['joint_ok'] for x in srcs_out)}。全部记录对齐（落稳 10 步 + 正式重放 T 步，每步 25 个子步）。")
    L.append(f"- 交叉检查（共同集合 NPZ 的 flats[0 : t_lift + 1]，碗相对第 0 帧的最大水平位移）：严格 > 10 毫米 {xcheck['over10']} 条（预期 14），"
             f"其中不在 81 条里的 {xcheck['over10_not81']} 条（预期 12），demo_14 尝试 32 为 {xcheck['demo_14_j32_mm']} 毫米（预期 35.85）——相同。")
    data["sametrack"] = {"demos": nc, "n": len(demos), "sources": len(srcs_out)}
    data["crosscheck"] = xcheck
    (d / "sametrack.json").write_text(json.dumps({"demos": [{k_: x[k_] for k_ in ("i", "j", "task", "demo", "category", "checks")} for x in demos],
                                                  "sources": [{k_: x[k_] for k_ in ("i", "task", "demo", "checks", "joint_ok")} for x in srcs_out]},
                                                 ensure_ascii=False, indent=1))
    # 2. 四格表
    L.append("\n## 2. 四格表（step < t_r 的碗最大三维位移；生成 ≥ 10 毫米 × 同源零偏移 ≥ 10 毫米）\n")
    L.append("| 类别 | 生成 ≥ 10、零偏移 ≥ 10 | 生成 ≥ 10、零偏移 < 10（新增越线） | 生成 < 10、零偏移 ≥ 10 | 生成 < 10、零偏移 < 10 |")
    L.append("|---|---|---|---|---|")
    four = {}
    for name, S_ in (("共同合格", com), ("只在绝对模式下合格", abs_), ("合计", demos)):
        c4 = [sum(x["g10"] and x["z10"] for x in S_), sum(x["g10"] and not x["z10"] for x in S_), sum(not x["g10"] and x["z10"] for x in S_),
              sum(not x["g10"] and not x["z10"] for x in S_)]
        four[name] = c4
        L.append(f"| {name}（{len(S_)}） | " + " | ".join(map(str, c4)) + " |")
    zr = [x["zero"]["review_d3"] for x in srcs_out]
    L.append(f"\n- 零偏移参照（{len(srcs_out)} 条来源）的 step < t_r 最大三维位移：中位 {np.median(zr):.2f}、最大 {max(zr):.2f} 毫米；≥ 10 毫米的来源 {sum(v >= 10 for v in zr)} 条。")
    data["four"] = four
    # 3. 新增越线
    fmt_ft = lambda ft: "—" if ft is None else f"{'、'.join(G2B_TOUCH_ZH.get(w, w) for w in ft['who'])}（{ft['step']}, {ft['substep']}）"
    def fmt_cr(c):
        return "—" if c is None else f"{c['step']}, {c['substep']}（{c['vs_touch']}，{c['vs_close']}）"
    newx = [x for x in demos if x["g10"] and not x["z10"]]
    L.append(f"\n## 3. 新增越线（生成 ≥ 10 毫米、同源零偏移 < 10 毫米）：{len(newx)} 条\n")
    if newx:
        L.append("| 示教 | 类别 | 实测偏移（毫米，扇区） | step < t_r 最大三维 / 水平（零偏移） | 各段最大三维位移 / 倾角（[0,t_c) · [t_c,t_lift) · [t_lift,t_r)） | 第一个碰碗者（步, 子步） | 越过 10 毫米（步, 子步） | 首次奶酪–碗（步, 子步）与之前的最大位移 | 在 81 条里 | 联合标记 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for x in sorted(newx, key=lambda x: -x["gen"]["review_d3"]):
            g = x["gen"]
            segs = " · ".join(f"{g['segments'][n]['d3_max']:.1f} / {g['segments'][n]['tilt_max']:.1f}°" if n in g["segments"] else "—" for n in G2B_SEGS[:3])
            cb = g["first_cheese_bowl"]
            cbs = "—" if cb is None else f"{cb['step']}, {cb['substep']}"
            L.append(f"| #7 {x['demo']} j{x['j']} | {'共同' if x['category'] == G1_COMMON else '绝对'} | "
                     f"{1000 * np.hypot(*x['achieved']):.1f}（S{x['sector']}） | {g['review_d3']:.2f} / {g['review_dh']:.2f}（{x['zero']['review_d3']:.2f}） | {segs} | "
                     f"{fmt_ft(g['first_touch'])} | {fmt_cr(g['crossing']['10'])} | "
                     f"{cbs}；{g['before_cheese_bowl_d3']:.2f} | "
                     f"{'是' if x['in81'] else '否'} | {'是' if x['flag'] else ('否' if x['flag'] is False else '—')} |")
    both = sorted([x for x in demos if x["g10"] and x["z10"]], key=lambda x: -(x["gen"]["review_d3"] - x["zero"]["review_d3"]))
    L.append(f"\n两边都 ≥ 10 毫米的 {len(both)} 条" + ("，生成与零偏移之差最大的几条：" if both else "。"))
    for x in both[:5]:
        L.append(f"- #7 {x['demo']} j{x['j']}（{'共同' if x['category'] == G1_COMMON else '绝对'}）：生成 {x['gen']['review_d3']:.2f}、零偏移 {x['zero']['review_d3']:.2f}，"
                 f"差 {x['gen']['review_d3'] - x['zero']['review_d3']:+.2f} 毫米；第一个碰碗者 {fmt_ft(x['gen']['first_touch'])}。")
    data["new_cross"] = [{"case": f"#7 {x['demo']} j{x['j']}", "category": x["category"], "achieved": x["achieved"], "sector": x["sector"], "in81": x["in81"],
                          "flag": x["flag"], "gen": x["gen"], "zero_review_d3": x["zero"]["review_d3"]} for x in newx]
    data["both10"] = [{"case": f"#7 {x['demo']} j{x['j']}", "gen": x["gen"]["review_d3"], "zero": x["zero"]["review_d3"]} for x in both]
    # 4. 分布
    def dist_row(name, S_):
        v = np.array([x["gen"]["review_d3"] for x in S_])
        if not len(v):
            return None
        return {"n": len(v), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "p99": float(np.percentile(v, 99)), "max": float(v.max()),
                **{f"ge{t:g}": int((v >= t).sum()) for t in G2B_THR}}
    L.append("\n## 4. 分布（step < t_r 的碗最大三维位移，毫米）\n")
    L.append("| 分组 | 条数 | 中位 | P90 | P99 | 最大 | ≥ 2 | ≥ 5 | ≥ 10 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    dist = {}
    groups = [("全部", demos), ("共同合格", com), ("只在绝对模式下合格", abs_), ("共同合格·在 81 条里", [x for x in com if x["in81"]]),
              ("共同合格·不在 81 条里", [x for x in com if not x["in81"]])]
    groups += [(f"扇区 S{k_}", [x for x in demos if x["sector"] == k_]) for k_ in range(8)]
    for name, S_ in groups:
        r_ = dist_row(name, S_)
        if r_:
            dist[name] = r_
            L.append(f"| {name} | {r_['n']} | {r_['median']:.2f} | {r_['p90']:.2f} | {r_['p99']:.2f} | {r_['max']:.2f} | {r_['ge2']} | {r_['ge5']} | {r_['ge10']} |")
    L.append("\n**按来源**（零偏移的值在括号里）\n")
    L.append("| 来源 | 条数 | 中位 | 最大 | ≥ 2 | ≥ 5 | ≥ 10 | 零偏移 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for so in srcs_out:
        S_ = [x for x in demos if (x["task"], x["demo"]) == (so["task"], so["demo"])]
        r_ = dist_row(so["demo"], S_)
        if r_:
            dist[f"来源 {so['demo']}"] = {**r_, "zero": so["zero"]["review_d3"]}
            L.append(f"| {so['demo']} | {r_['n']} | {r_['median']:.2f} | {r_['max']:.2f} | {r_['ge2']} | {r_['ge5']} | {r_['ge10']} | {so['zero']['review_d3']:.2f} |")
    data["dist"] = dist
    # 5. 第一个碰碗者
    def tcat(ft):
        if ft is None:
            return "没有触碰"
        w = ft["who"]
        if len(w) > 1:
            return "同时（" + "、".join(G2B_TOUCH_ZH.get(v, v) for v in w) + "）"
        return {"palm": "手掌", "finger_l": "左指", "finger_r": "右指", "cream_cheese_1": "奶酪"}.get(w[0], f"其他（{w[0]}）")
    L.append("\n## 5. 第一个碰碗者（排除支撑面）\n")
    L.append("| 分组 | " + "、".join(["手掌", "左指", "右指", "奶酪", "其他 / 同时 / 没有"]) + " |")
    L.append("|---|---|")
    ftc = {}
    for name, S_ in (("越线（≥ 10）", [x for x in demos if x["g10"]]), ("新增越线", newx), ("不越线（< 10）", [x for x in demos if not x["g10"]])):
        cnt = {}
        for x in S_:
            c_ = tcat(x["gen"]["first_touch"])
            cnt[c_] = cnt.get(c_, 0) + 1
        ftc[name] = cnt
        L.append(f"| {name}（{len(S_)}） | " + "；".join(f"{k_} {v}" for k_, v in sorted(cnt.items(), key=lambda kv: -kv[1])) + " |")
    zc = {}
    for so in srcs_out:
        c_ = tcat(so["zero"]["first_touch"])
        zc[c_] = zc.get(c_, 0) + 1
    L.append(f"\n- 零偏移参照（{len(srcs_out)} 条来源）：" + "；".join(f"{k_} {v}" for k_, v in sorted(zc.items(), key=lambda kv: -kv[1])) + "。")
    data["first_touch"] = {**ftc, "零偏移参照": zc}
    # 6. 曲线
    pick = {key(x) for x in demos if x["g10"]}
    for name, S_ in (("共同合格", com), ("只在绝对模式下合格", abs_)):
        for x in sorted([x for x in S_ if not x["g10"]], key=lambda x: -x["gen"]["review_d3"])[:3]:
            pick.add(key(x))
    n_curves = 0
    for x in demos:
        if key(x) not in pick:
            continue
        gs = np.load(d / "series" / f"{x['task']}__{x['demo']}__{x['j']:02d}.npz")
        zs = np.load(d / "series" / f"zero__{x['task']}__{x['demo']}.npz")
        tt = np.arange(len(gs["d3"])) / 25.0
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(tt, gs["d3"], color="#1f5fa8", lw=1.6, label="generated (O)")
        ax.plot(np.arange(len(zs["d3"])) / 25.0, zs["d3"], color="#a0a0a0", lw=1.2, ls="--", label="zero-offset ref")
        g = x["gen"]
        marks = [(x["t_c"], "t_c", "#444444", "-"), (x["t_lift"], "t_lift (src)", "#444444", "--"), (x["t_r"], "t_r", "#444444", ":")]
        if g["gen_lift"] is not None:
            marks.append((g["gen_lift"], "lift (gen)", "#2e8b57", "--"))
        if g["first_touch"]:
            marks.append((g["first_touch"]["step"] + g["first_touch"]["substep"] / 25.0, "first touch: " + "+".join(g["first_touch"]["who"]), "#c0392b", "-"))
        if g["first_cheese_bowl"]:
            marks.append((g["first_cheese_bowl"]["step"] + g["first_cheese_bowl"]["substep"] / 25.0, "cheese-bowl", "#d68910", "-"))
        ytop = max(float(gs["d3"].max()), float(zs["d3"].max()), 10.5) * 0.98
        for t_, lab, col, ls in marks:
            ax.axvline(t_, color=col, ls=ls, lw=1.0)
            ax.text(t_, ytop, lab, rotation=90, va="top", ha="right", fontsize=7, color=col)
        for thr in G2B_THR:
            ax.axhline(thr, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_xlabel("replay step (25 substeps per step)")
        ax.set_ylabel("bowl 3D displacement (mm)")
        ax.set_title(f"#7 {x['demo']} attempt {x['j']} ({'common' if x['category'] == G1_COMMON else 'absolute only'}); "
                     f"max before t_r {g['review_d3']:.1f} mm, zero-offset {x['zero']['review_d3']:.1f} mm", fontsize=9)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(d / "curves" / f"{x['demo']}__{x['j']:02d}.png", dpi=110)
        plt.close(fig)
        n_curves += 1
    L.append(f"\n## 6. 曲线\n\n`curves/` 里 {n_curves} 张：全部复审触发（≥ 10 毫米）的示教，加上共同合格、只在绝对模式下合格两组里各自不越线中最大的 3 条。"
             "每张图画碗的三维位移随步变化，生成（实线）与零偏移参照（虚线）叠在一起，标出 t_c、来源 t_lift、生成实际离桌、t_r、第一次碰碗、第一次奶酪–碗接触；横虚线是 2 / 5 / 10 毫米。")
    # 7. 预测
    yn = lambda b: "成立" if b else "不成立"
    fing = sum(set(x["gen"]["first_touch"]["who"]) <= {"finger_l", "finger_r"} for x in newx if x["gen"]["first_touch"])
    L.append("\n## 7. 预测对照\n")
    L.append(f"- Claude 1：至少有 1 条示教属于新增越线——{yn(len(newx) >= 1)}（{len(newx)} 条）。")
    L.append(f"- Claude 2：新增越线的示教里，第一个碰到碗的是手指的占多数——{yn(len(newx) > 0 and fing > len(newx) / 2)}（{fing}/{len(newx)}）。")
    L.append("- Astra：未登记。")
    data["predictions"] = {"new_cross": len(newx), "finger_first": fing}
    L.append("\n口径：只描述，不剔除，不设新门槛；10 毫米只是复审的触发线；复审由 Jingqi 与审阅者决定，不在本任务里处理。")
    cost = {}
    for p in P:
        for k_, (n, t_) in p["cost"].items():
            c_ = cost.setdefault(k_, [0, 0.0])
            c_[0] += n
            c_[1] += t_
    L.append("\n成本：" + "；".join(f"{k_} {v[0]} 次、{v[1] / 60:.1f} 分钟" for k_, v in cost.items() if v[0])
             + f"；来源墙钟合计 {sum(x.get('wall', 0) for x in srcs_out) / 60:.1f} 分钟（并行前）。")
    data["cost"] = cost
    with open(d / "bowl_table.jsonl", "x") as f:
        for x in demos:
            f.write(json.dumps({k_: x[k_] for k_ in ("i", "j", "task", "demo", "category", "achieved", "requested", "sector", "flag", "in81", "t_c", "t_lift",
                                                    "t_r", "T", "gen", "zero")}, ensure_ascii=False, default=float) + "\n")
    write(d, L, data)


def cmd_g2b(args):
    if args.init:
        return g2b_init(args)
    if args.report:
        return g2b_report(args)
    return g2b_part(args)


# ======================================================================
# G2 第 0c 步：#7 几何代理（只读，不跑新物理；设计见 docs/demogen/g2.md）
# ======================================================================
G0C_DIR = OUT / "g2_proxy"
G0C_TASK = "put_the_cream_cheese_in_the_bowl"
G0C_CHEESE = "cream_cheese_1"


def g0c_qposadr():
    """#7 场景里奶酪、碗自由关节的 qpos 下标：按根刚体名、关节类型核对（只为读下标构造一次场景，不重放、不 step）。→ {物体: 下标}。"""
    from cerebel.envs.libero import LiberoGoalScene, task_id_by_name
    sc = LiberoGoalScene(task_id_by_name(G0C_TASK))
    ph = sc.physics
    m = ph.model
    out = {}
    for o in (G0C_CHEESE, G2B_BOWL):
        qa, _ = ph._free_joint(o)
        jid = int(m.body_jntadr[m.body_name2id(ph.object_root_body(o))])
        if not (int(m.jnt_type[jid]) == 0 and int(m.jnt_qposadr[jid]) == qa and m.body_id2name(int(m.jnt_bodyid[jid])) == f"{o}_main"):
            raise SystemExit(f"{o} 的自由关节核对不符，停下")
        out[o] = qa
    sc.close()
    return out


def g0c_dist(fl, qa, t):
    """flats 的第 t 帧：(d_act, d_init) 毫米。d_act = |奶酪_xy(t) − 碗_xy(t)|，d_init = |奶酪_xy(t) − 碗_xy(0)|。"""
    c = fl[t, 1 + qa[G0C_CHEESE]:1 + qa[G0C_CHEESE] + 2]
    b = fl[t, 1 + qa[G2B_BOWL]:1 + qa[G2B_BOWL] + 2]
    b0 = fl[0, 1 + qa[G2B_BOWL]:1 + qa[G2B_BOWL] + 2]
    return float(1000 * np.linalg.norm(c - b)), float(1000 * np.linalg.norm(c - b0))


def g0c_report(args):
    """#7 物理接受的 554 条（G1 存档 NPZ 的 flats）与零偏移参照（P2.6 最后一轮 D+G 轨迹的 flats，先与 g2_bowl 的零偏移序列、group_DG.json 核对）。"""
    d = G0C_DIR
    if d.exists():
        raise SystemExit(f"{d} 已存在，不覆盖")
    qa = g0c_qposadr()
    srcs = g1_sources()
    sidx = {(s["task"], s["demo"]): s for s in srcs}
    bt = {(x["task"], x["demo"], x["j"]): x for x in (json.loads(line) for line in open(G2B_DIR / "bowl_table.jsonl"))}
    if len(bt) != 554:
        raise SystemExit(f"g2_bowl 的逐条表有 {len(bt)} 条，不是 554，停下")
    rows = []
    for (task, demo, j), x in sorted(bt.items(), key=lambda kv: (kv[1]["i"], kv[1]["j"])):
        s = sidx[(task, demo)]
        sub = "common" if x["category"] == G1_COMMON else "absolute_only"
        fl = np.load(G1_DIR / "npz" / sub / f"{task}__{demo}__{j:02d}.npz")["flats"]
        T, tr = s["T"], s["t_r"]
        if len(fl) != T + 1:
            raise SystemExit(f"{demo} 尝试 {j}：flats 有 {len(fl)} 帧，不是 T + 1 = {T + 1}，停下")
        aT, iT = g0c_dist(fl, qa, T)
        ar, ir = g0c_dist(fl, qa, tr)
        g10, z10 = x["gen"]["review_d3"] >= 10.0, x["zero"]["review_d3"] >= 10.0
        four = "两边都 ≥ 10" if g10 and z10 else ("新增越线" if g10 else ("只有零偏移 ≥ 10" if z10 else "两边都 < 10"))
        rows.append({"i": x["i"], "j": j, "task": task, "demo": demo, "category": x["category"], "sector": x["sector"], "in81": x["in81"], "flag": x["flag"],
                     "review_d3": x["gen"]["review_d3"], "zero_review_d3": x["zero"]["review_d3"], "cross": g10, "four": four, "T": T, "t_r": tr,
                     "d_act_T": aT, "d_init_T": iT, "diff_T": iT - aT, "d_act_tr": ar, "d_init_tr": ir, "diff_tr": ir - ar})
    r_obs = max(r["d_act_T"] for r in rows)
    for r in rows:
        r["outside"] = r["d_init_T"] > r_obs
    com = [r for r in rows if r["category"] == G1_COMMON]
    out_ = [r for r in rows if r["outside"]]
    med = lambda v: float(np.median(v)) if len(v) else None
    xc = {"r_obs_mm": round(r_obs, 4), "outside": len(out_), "outside_common": sum(r["category"] == G1_COMMON for r in out_),
          "outside_abs": sum(r["category"] == G1_ABS for r in out_),
          "common_cross": sum(r["cross"] for r in com), "common_cross_median_diff": round(med([r["diff_T"] for r in com if r["cross"]]), 2),
          "common_new": sum(r["four"] == "新增越线" for r in com), "common_new_median_diff": round(med([r["diff_T"] for r in com if r["four"] == "新增越线"]), 2)}
    want = {"r_obs_mm": 29.3244, "outside": 5, "outside_common": 2, "outside_abs": 3, "common_cross": 31, "common_cross_median_diff": 0.53,
            "common_new": 18, "common_new_median_diff": -3.45}
    bad = {k: (xc[k], v) for k, v in want.items() if xc[k] != v}
    if bad:
        raise SystemExit(f"交叉核对与预期不同（{bad}），取法可能有误，停下")
    # 零偏移参照：P2.6 最后一轮 D+G 组的轨迹；先核对它与 G1 的零偏移参照（g2_bowl 的零偏移序列）一致、终态与 group_DG.json 相同
    dg = {(x["text"], x["demo"]): x for x in json.load(open(OUT / "p26c" / "group_DG.json"))["sources"]}
    zrows, zchk = [], []
    for s in srcs:
        if s["text"] != I7:
            continue
        fl = np.load(OUT / "p26c" / "traces" / "DG" / f"{s['task']}__{s['demo']}.npz")["flats"]
        T, tr = s["T"], s["t_r"]
        b = fl[:T, 1 + qa[G2B_BOWL]:1 + qa[G2B_BOWL] + 3]
        d3 = (1000 * np.linalg.norm(b - b[0], axis=1)).astype(np.float32)
        ser = np.load(G2B_DIR / "series" / f"zero__{s['task']}__{s['demo']}.npz")["d3"][::25]
        same = len(fl) == T + 1 and len(ser) == T and np.array_equal(d3, ser)
        zchk.append({"demo": s["demo"], "bowl_series_equal": bool(same), "max_abs_diff_mm": float(np.abs(d3.astype(float) - ser.astype(float)).max())})
        if not same:
            raise SystemExit(f"零偏移参照 {s['demo']}：P2.6 D+G 轨迹的碗位移与 g2_bowl 的零偏移序列不一致，停下")
        aT, iT = g0c_dist(fl, qa, T)
        ar, ir = g0c_dist(fl, qa, tr)
        zrows.append({"demo": s["demo"], "success": dg[(I7, s["demo"])]["success"], "d_act_T": aT, "d_init_T": iT, "diff_T": iT - aT,
                      "d_act_tr": ar, "d_init_tr": ir, "diff_tr": ir - ar, "outside": iT > r_obs})
    d.mkdir(parents=True)
    L = ["# 示教生成 v2 · G2 第 0c 步：#7 几何代理\n",
         "设计见 docs/demogen/g2.md（开跑前提交）。只读，不跑新物理：位置取 G1 存档 NPZ 的 flats（自由关节 qpos 的位置分量）。"
         "d_act = |奶酪_xy − 碗_xy|，d_init = |奶酪_xy − 碗_xy(0)|（碗_xy(0) = 正式重放第 0 步）。r_obs = 554 条生成示教里终帧 d_act 的观测最大值，只是样本最大值，不是容差；"
         "d_init > r_obs 记为\"超出观测范围\"（不叫\"依赖推碗\"；终态也会受落下之后的碰撞影响）。只描述，不设新门。\n"]
    L.append("## 1. 交叉核对\n")
    L.append(f"- 奶酪、碗自由关节的 qpos 下标 {qa[G0C_CHEESE]}、{qa[G2B_BOWL]}（按根刚体名与关节类型核对）。")
    L.append(f"- r_obs = {xc['r_obs_mm']} 毫米（预期 29.3244）；超出观测范围 {xc['outside']} 条（共同合格 {xc['outside_common']}、只在绝对模式下合格 {xc['outside_abs']}；"
             f"预期 5、2、3）；共同集合越线 {xc['common_cross']} 条的 d_init − d_act 中位 {xc['common_cross_median_diff']:+.2f} 毫米（预期 +0.53），"
             f"新增越线 {xc['common_new']} 条 {xc['common_new_median_diff']:+.2f} 毫米（预期 −3.45）——相同。")
    L.append(f"- 零偏移参照：P2.6 最后一轮 D+G 轨迹的碗位移与 g2_bowl 的零偏移序列逐位相同 {sum(z['bowl_series_equal'] for z in zchk)}/{len(zchk)}（float32）。")

    def dist(v):
        v = np.asarray(v, dtype=float)
        return {"n": int(len(v)), "min": float(v.min()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "p99": float(np.percentile(v, 99)),
                "max": float(v.max())} if len(v) else None
    fmt = lambda q: "—" if q is None else f"{q['min']:.2f} / {q['median']:.2f} / {q['p90']:.2f} / {q['p99']:.2f} / {q['max']:.2f}"
    L.append("\n## 2. 分布（毫米；最小 / 中位 / P90 / P99 / 最大）\n")
    L.append("| 分组 | 条数 | d_act(T) | d_init(T) | d_init − d_act(T) | d_act(t_r) | d_init(t_r) | d_init − d_act(t_r) | 超出观测范围 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    groups = [("全部", rows), ("共同合格", com), ("只在绝对模式下合格", [r for r in rows if r["category"] == G1_ABS]),
              ("越线（≥ 10）", [r for r in rows if r["cross"]]), ("不越线（< 10）", [r for r in rows if not r["cross"]])]
    groups += [(f"四格：{k}", [r for r in rows if r["four"] == k]) for k in ("两边都 ≥ 10", "新增越线", "只有零偏移 ≥ 10", "两边都 < 10")]
    groups += [(f"共同合格·四格：{k}", [r for r in com if r["four"] == k]) for k in ("两边都 ≥ 10", "新增越线")]
    groups += [(f"扇区 S{k}", [r for r in rows if r["sector"] == k]) for k in range(8)]
    dd = {}
    for name, R in groups:
        if not R:
            continue
        q = {k: dist([r[k] for r in R]) for k in ("d_act_T", "d_init_T", "diff_T", "d_act_tr", "d_init_tr", "diff_tr")}
        dd[name] = {"n": len(R), **q, "outside": sum(r["outside"] for r in R)}
        L.append(f"| {name} | {len(R)} | " + " | ".join(fmt(q[k]) for k in ("d_act_T", "d_init_T", "diff_T", "d_act_tr", "d_init_tr", "diff_tr"))
                 + f" | {dd[name]['outside']} |")
    L.append("\n**按来源**（中位；括号里是该来源零偏移参照的值）\n")
    L.append("| 来源 | 条数 | d_act(T) | d_init(T) | d_init − d_act(T) | d_init − d_act(t_r) | 越线 | 超出观测范围 |")
    L.append("|---|---|---|---|---|---|---|---|")
    zby = {z["demo"]: z for z in zrows}
    for s in srcs:
        if s["text"] != I7:
            continue
        R = [r for r in rows if r["demo"] == s["demo"]]
        if not R:
            continue
        z = zby[s["demo"]]
        L.append(f"| {s['demo']} | {len(R)} | {np.median([r['d_act_T'] for r in R]):.2f}（{z['d_act_T']:.2f}） | {np.median([r['d_init_T'] for r in R]):.2f}（{z['d_init_T']:.2f}） | "
                 f"{np.median([r['diff_T'] for r in R]):+.2f}（{z['diff_T']:+.2f}） | {np.median([r['diff_tr'] for r in R]):+.2f}（{z['diff_tr']:+.2f}） | "
                 f"{sum(r['cross'] for r in R)} | {sum(r['outside'] for r in R)} |")
    L.append("\n## 3. 超出观测范围的逐条（d_init(T) > r_obs）\n")
    L.append("| 示教 | 类别 | 扇区 | d_act(T) | d_init(T) | d_init − d_act(T) | d_act(t_r) | d_init(t_r) | step < t_r 碗最大位移（零偏移） | 四格 | 在 81 条里 | 联合标记 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(out_, key=lambda r: -r["d_init_T"]):
        L.append(f"| #7 {r['demo']} j{r['j']} | {'共同' if r['category'] == G1_COMMON else '绝对'} | S{r['sector']} | {r['d_act_T']:.2f} | {r['d_init_T']:.2f} | {r['diff_T']:+.2f} | "
                 f"{r['d_act_tr']:.2f} | {r['d_init_tr']:.2f} | {r['review_d3']:.2f}（{r['zero_review_d3']:.2f}） | {r['four']} | {'是' if r['in81'] else '否'} | "
                 f"{'是' if r['flag'] else ('否' if r['flag'] is False else '—')} |")
    zs = [z for z in zrows if z["success"]]
    L.append(f"\n## 4. 零偏移参照（{len(zrows)} 条来源；终态成功的 {len(zs)} 条单列）\n")
    for name, Z in (("全部零偏移参照", zrows), ("终态成功的零偏移参照", zs)):
        q = {k: dist([z[k] for z in Z]) for k in ("d_act_T", "d_init_T", "diff_T", "d_act_tr", "d_init_tr", "diff_tr")}
        L.append(f"- {name}（{len(Z)}）：d_act(T) {fmt(q['d_act_T'])}；d_init(T) {fmt(q['d_init_T'])}；d_init − d_act(T) {fmt(q['diff_T'])}；"
                 f"d_init − d_act(t_r) {fmt(q['diff_tr'])}；d_init(T) > r_obs 的 {sum(z['outside'] for z in Z)} 条。")
    L.append("\n口径：只描述，不设新门；r_obs 是 554 条生成示教的样本最大值，不是容差；主描述固定为 554 条。")
    data = {"qposadr": qa, "r_obs_mm": r_obs, "crosscheck": xc, "dist": dd, "outside": out_, "rows": rows, "zero": zrows, "zero_check": zchk}
    write(d, L, data)


def cmd_g0c(args):
    return g0c_report(args)


# ======================================================================
# G2 第一段：共同集合的双表示数据（只建数据、只核验；设计见 docs/demogen/g2.md）
# ======================================================================
G2D_DIR = OUT / "g2_dual"
G2D_H5 = DATA_OUT / "g2_dual.hdf5"
G2D_FIELDS = ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")
G2D_BOUNDARY = ("put_the_wine_bottle_on_top_of_the_cabinet__demo_15__02", "put_the_wine_bottle_on_top_of_the_cabinet__demo_15__16",
                "put_the_wine_bottle_on_top_of_the_cabinet__demo_17__02")    # 终态边界：在线成功、set_state 后重算接触为假（第一段停点的审阅）


def g2d_key(task, demo, j):
    return f"{task}__{demo}__{j:02d}"


def g2d_init(args):
    if G2D_DIR.exists() or G2D_H5.exists():
        raise SystemExit(f"{G2D_DIR} 或 {G2D_H5} 已存在，不覆盖")
    for sub in ("demos", "parts"):
        (G2D_DIR / sub).mkdir(parents=True)
    print(f"建立 {G2D_DIR}")


def g2d_part(args):
    """一份（共同合格示教所在的来源，按来源分份）：恢复来源示教的设施摆放，对 G1 存档的 flats 逐帧 set_state、read_state，读出七个原始量；逐条核验；存 demos/<键>.npz。"""
    import time
    import h5py
    from cerebel.actions import eef_target_labels, rot6d_to_mat, rot_angle
    from cerebel.demogen.labels import command_at
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import JOINTS, OBJECTS, ROBOT_BASE_POS, ROBOT_BASE_QUAT
    root = Path(args.outdir) if args.outdir else G2D_DIR          # --outdir：第 12 份重跑写到新目录，不覆盖原停点的文件
    if not G2D_DIR.exists():
        raise SystemExit(f"{G2D_DIR} 不存在：先跑 g2d --init")
    if args.outdir:
        for sub in ("parts", "demos"):
            (root / sub).mkdir(parents=True, exist_ok=True)
    path = root / "parts" / f"part{args.part}of{args.nparts}.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    srcs = g1_sources()
    g1rows = [r for r in json.load(open(G1_DIR / "results.json"))["rows"] if r["category"] == G1_COMMON]
    by_src = {}
    for r in g1rows:
        by_src.setdefault(r["i"], []).append(r)
    idx = sorted(by_src)
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    h5 = h5py.File(DATA_OUT / "g1_common.hdf5", "r")
    out, scene, cur_task = {"demos": []}, None, None
    for k, i in enumerate(idx):
        if k * args.nparts // len(idx) != args.part:
            continue
        t0 = time.perf_counter()
        s = srcs[i]
        if s["task"] != cur_task:
            if scene is not None:
                scene.close()
            scene, cur_task = LiberoGoalScene(task_id_by_name(s["task"])), s["task"]
            ph = scene.physics
            m = ph.model
            qobj = [ph._free_joint(o)[0] for o in OBJECTS]
            qfix = [int(m.get_joint_qpos_addr(jn)) for jn in JOINTS]
            gj = sorted(n for n in (m.joint_id2name(q) for q in range(m.njnt)) if n and n.startswith("gripper0_finger_joint"))
            qgrip = [int(m.get_joint_qpos_addr(n)) for n in gj]
        _, mf = source_raw(s["task"], s["demo"])
        scene.use_demo_fixtures(mf)
        T, tc, tl, tr = s["T"], s["t_c"], s["t_lift"], s["t_r"]
        goal = goal_of[s["text"]]
        for r in sorted(by_src[i], key=lambda x: x["j"]):
            j = r["j"]
            key = g2d_key(s["task"], s["demo"], j)
            g = h5["demos"][key]
            z = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")
            fl = g["states"][()]
            delta, eeft, cmds = g["actions_delta"][()], g["actions_eef_target"][()], g["commands_absolute"][()]
            frames = [scene.set_state(f) for f in fl]                # 与提取训练数据相同的读法（LiberoGoalScene.set_state → read_state）
            success_T = bool(scene.check(goal))                       # 最后设的是 s_T
            X = {f_: np.stack([fr[f_] for fr in frames]) for f_ in G2D_FIELDS}
            c, info = {}, {}
            # 1. 与 G1 存档可比的项逐位相同
            c["states_eq_npz"] = p4b_same(fl, z["flats"])
            c["obj_pos_eq_qpos"] = p4b_same(X["obj_pos"], np.stack([fl[:, 1 + q:1 + q + 3] for q in qobj], axis=1))
            qn = np.stack([np.stack([g2b_mj_normalize4(v) for v in fl[:, 1 + q + 3:1 + q + 7]]) for q in qobj], axis=1)     # wxyz
            c["obj_quat_eq_normalized_qpos"] = p4b_same(X["obj_quat"], qn[..., [1, 2, 3, 0]])
            info["obj_quat_raw_equal_frames"] = int((X["obj_quat"] == fl[:, [1 + q + 3 + v for q in qobj for v in (1, 2, 3, 0)]].reshape(len(fl), 4, 4)).all(axis=(1, 2)).sum())
            c["fixture_qpos_eq_qpos"] = p4b_same(X["fixture_qpos"], fl[:, [1 + q for q in qfix]])
            c["gripper_qpos_eq_qpos"] = p4b_same(X["gripper_qpos"], fl[:, [1 + q for q in qgrip]])
            c["eef_pos_eq_tcp"] = p4b_same(X["eef_pos"][:T], z["tcp"])
            info["eef_pos_tcp_max_abs_diff_m"] = float(np.abs(X["eef_pos"][:T] - z["tcp"]).max())
            win = json.loads(g.attrs["windows"])
            c["events_windows"] = (win == [[0, r["L1_act"]], [tl, r["L2_act"]]] and len(fl) == T + 1 and len(delta) == T)
            c["segment_interp"] = p4b_same(g["segment_id"][()], z["segment_id"]) and p4b_same(g["is_interpolated"][()], z["is_interpolated"])
            c["labels_eq_npz"] = p4b_same(delta, z["delta"]) and p4b_same(eeft, z["eef_target"]) and p4b_same(cmds, z["commands"])
            # 2. 原始命令反算（EefTarget 1a 的公式）
            lab, zr = eef_target_labels(X["eef_pos"][:T], X["eef_quat"][:T], delta, ROBOT_BASE_POS, ROBOT_BASE_QUAT)
            pe = np.linalg.norm(lab[:, :3] - eeft[:, :3], axis=1)
            re_ = np.array([rot_angle(rot6d_to_mat(lab[t, 3:9]), rot6d_to_mat(eeft[t, 3:9])) for t in range(T)])
            info.update(recon_pos_max_m=float(pe.max()), recon_rot_max_rad=float(re_.max()), recon_zero_rot=int(zr.sum()))
            c["recon"] = bool(pe.max() <= 1e-9 and re_.max() < 1e-6 and np.array_equal(lab[:, 9], eeft[:, 9]))
            # 3. EefTarget 标签换回绝对命令
            c["eeft_to_command"] = p4b_same(np.stack([command_at(eeft[t], np.zeros(2))[0] for t in range(T)]), cmds)
            # 4. 增量标签的范围（全部 7 维：前 6 维与夹爪分开报告）
            c["delta_bounds"] = bool(np.isfinite(delta).all() and np.isfinite(eeft).all() and np.abs(delta[:, :6]).max() <= 1.0
                                     and np.abs(delta[:, 6]).max() <= 1.0)
            info["delta_abs_max_6"] = float(np.abs(delta[:, :6]).max())
            info["delta_abs_max_grip"] = float(np.abs(delta[:, 6]).max())
            # 5. 终态谓词：在线成功（G1 的 delta_check.success.O）为主；set_state 后重算的结果另记，只在与锁定的 3 条不符时停
            info["check5_setstate"] = success_T
            c["check5_online"] = bool(r["delta_check"]["success"]["O"])
            c["check5_setstate_as_expected"] = success_T == (key not in G2D_BOUNDARY)
            np.savez_compressed(root / "demos" / f"{key}.npz", **X)
            out["demos"].append({"key": key, "i": i, "j": j, "task": s["task"], "demo": s["demo"], "text": s["text"], "T": T, "t_c": tc, "t_lift": tl, "t_r": tr,
                                 "checks": c, "info": info})
            if not all(c.values()):
                path.write_text(json.dumps({**out, "stopped": True}, ensure_ascii=False, default=float))
                h5.close()
                raise SystemExit(f"{key}：核验不符（{[k_ for k_, v in c.items() if not v]}；{info}），停下")
        print(f"[G2d {i:03d} {SHORT[s['text']]} {s['demo']}] {len(by_src[i])} 条核验全部通过（{time.perf_counter() - t0:.0f} 秒）", flush=True)
    if scene is not None:
        scene.close()
    h5.close()
    path.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print(f"写入 {path}")


G2D_RERUN = G2D_DIR / "part12_rerun"
G2D_RERUN_PART = (12, 16)                       # 原第 12 份（在核验 5 上停下），在 part12_rerun/ 里重跑


def g2d_records(root):
    """root/parts 下各份的记录 → (记录列表, 是否有中途停下的份)。"""
    P = [json.load(open(f)) for f in sorted((root / "parts").glob("part*of*.json"))]
    return [x for p in P for x in p["demos"]], [str(f) for f, p in zip(sorted((root / "parts").glob("part*of*.json")), P) if p.get("stopped")]


def g2d_check4_one(delta):
    delta = np.asarray(delta)
    return {"finite": bool(np.isfinite(delta).all()), "abs_max_6": float(np.abs(delta[:, :6]).max()), "abs_max_grip": float(np.abs(delta[:, 6]).max()),
            "ok_6": bool(np.abs(delta[:, :6]).max() <= 1.0), "ok_grip": bool(np.abs(delta[:, 6]).max() <= 1.0)}


def g2d_check4(args):
    """续跑的步 1：核验 4 改为增量标签全部 7 维（|a| ≤ 1、有限），对已核过的 1064 条从 G1 存档的标签重算（只读）→ check4.json。"""
    import h5py
    path = G2D_DIR / "check4.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    recs, _ = g2d_records(G2D_DIR)
    h5 = h5py.File(DATA_OUT / "g1_common.hdf5", "r")
    out = {x["key"]: g2d_check4_one(h5["demos"][x["key"]]["actions_delta"][()]) for x in recs}
    h5.close()
    bad = [k for k, v in out.items() if not (v["finite"] and v["ok_6"] and v["ok_grip"])]
    summ = {"n": len(out), "pass": len(out) - len(bad), "abs_max_6": max(v["abs_max_6"] for v in out.values()),
            "abs_max_grip": max(v["abs_max_grip"] for v in out.values()), "bad": bad}
    path.write_text(json.dumps({"summary": summ, "rows": out}, ensure_ascii=False, indent=1))
    print(json.dumps(summ, ensure_ascii=False))
    if bad or len(out) != 1064:
        raise SystemExit("核验 4（7 维）有不通过的、或条数不是 1064，停下")


def g2d_ledger(args):
    """续跑的步 2 后半与步 3：第 12 份重跑与先前两条的交叉对照、清单去重（= G1 共同集合 1122 个键）、核验 4（7 维，全部从 G1 存档重算）与核验 5 的台账 → ledger.json。"""
    import h5py
    path = G2D_DIR / "ledger.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    old, stopped = g2d_records(G2D_DIR)
    rer, rstop = g2d_records(G2D_RERUN)
    if rstop or len(rer) != 60:
        raise SystemExit(f"第 12 份重跑没有完整写出（{len(rer)} 条，停下的份 {rstop}），停下")
    rkeys = {x["key"] for x in rer}
    stale = [x for x in old if x["key"] in rkeys]                      # 原第 12 份先前写出的两条
    if stopped != [str(G2D_DIR / "parts" / f"part{G2D_RERUN_PART[0]}of{G2D_RERUN_PART[1]}.json")] or len(stale) != 2:
        raise SystemExit(f"原停点的份不是预期的那一份（{stopped}，与重跑重叠 {len(stale)} 条），停下")
    # 交叉对照：先前两条与重跑逐项相同（核验 4、5 的口径改了，按改前改后分别对）
    rby = {x["key"]: x for x in rer}
    cross = []
    for x in stale:
        y = rby[x["key"]]
        a, b = np.load(G2D_DIR / "demos" / f"{x['key']}.npz"), np.load(G2D_RERUN / "demos" / f"{x['key']}.npz")
        same_arr = sorted(a.files) == sorted(b.files) and all(p4b_same(a[k], b[k]) for k in a.files)
        same_c = all(x["checks"][k] == y["checks"][k] for k in x["checks"] if k not in ("success_T", "delta_bounds"))
        same_i = all(x["info"][k] == y["info"][k] for k in x["info"] if k != "delta_abs_max") and x["info"]["delta_abs_max"] == y["info"]["delta_abs_max_6"]
        same_5 = x["checks"]["success_T"] == y["info"]["check5_setstate"]
        same_meta = all(x[k] == y[k] for k in ("i", "j", "task", "demo", "text", "T", "t_c", "t_lift", "t_r"))
        cross.append({"key": x["key"], "arrays": same_arr, "checks": same_c, "info": same_i, "check5_setstate": same_5, "meta": same_meta,
                      "same": same_arr and same_c and same_i and same_5 and same_meta})
    keep = [x for x in old if x["key"] not in rkeys] + rer
    keys = [x["key"] for x in keep]
    g1rows = json.load(open(G1_DIR / "results.json"))["rows"]
    com = {g2d_key(r["task"], r["demo"], r["j"]): r for r in g1rows if r["category"] == G1_COMMON}
    dedup = {"n": len(keys), "unique": len(set(keys)), "equal_g1_common": set(keys) == set(com) and len(keys) == len(com) == 1122}
    # 核验 4（7 维）：全部从 G1 存档重算；与 check4.json（1064 条）、重跑里的结果相同
    c4f = json.load(open(G2D_DIR / "check4.json"))["rows"]
    h5 = h5py.File(DATA_OUT / "g1_common.hdf5", "r")
    rows = []
    for x in sorted(keep, key=lambda x: (x["i"], x["j"])):
        k = x["key"]
        c4 = g2d_check4_one(h5["demos"][k]["actions_delta"][()])
        c4_same = (c4 == c4f[k]) if k in c4f else (c4["ok_6"] and c4["ok_grip"] and c4["finite"]) == x["checks"]["delta_bounds"] \
            and c4["abs_max_6"] == x["info"]["delta_abs_max_6"] and c4["abs_max_grip"] == x["info"]["delta_abs_max_grip"]
        fromr = k in rkeys
        setstate = x["info"]["check5_setstate"] if fromr else x["checks"]["success_T"]
        online = bool(com[k]["delta_check"]["success"]["O"])
        other = {kk: v for kk, v in x["checks"].items() if kk not in ("success_T", "delta_bounds", "check5_online", "check5_setstate_as_expected")}
        rows.append({"key": k, "i": x["i"], "j": x["j"], "task": x["task"], "demo": x["demo"], "text": x["text"], "T": x["T"], "t_c": x["t_c"],
                     "t_lift": x["t_lift"], "t_r": x["t_r"], "record": "part12_rerun" if fromr else "parts", "checks_1to3": other, "info": x["info"],
                     "check4": c4, "check4_consistent": bool(c4_same), "check5_online": online, "check5_setstate": bool(setstate),
                     "terminal_boundary": k in G2D_BOUNDARY,
                     "npz": str((G2D_RERUN if fromr else G2D_DIR) / "demos" / f"{k}.npz")})
    h5.close()
    false_set = sorted(r["key"] for r in rows if not r["check5_setstate"])
    exp = {"cross_same": all(c["same"] for c in cross), "dedup": dedup["equal_g1_common"] and dedup["unique"] == dedup["n"],
           "checks_1to3": all(all(r["checks_1to3"].values()) for r in rows), "check4": all(r["check4"]["finite"] and r["check4"]["ok_6"] and r["check4"]["ok_grip"]
                                                                                        for r in rows),
           "check4_consistent": all(r["check4_consistent"] for r in rows), "check5_online_all": all(r["check5_online"] for r in rows),
           "check5_setstate_false_is_locked3": false_set == sorted(G2D_BOUNDARY)}
    summ = {"ok": all(exp.values()), "expect": exp, "cross": cross, "dedup": dedup, "check5_setstate_false": false_set,
            "check4_abs_max_6": max(r["check4"]["abs_max_6"] for r in rows), "check4_abs_max_grip": max(r["check4"]["abs_max_grip"] for r in rows),
            "n_rows": len(rows)}
    path.write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if k != "cross"}, ensure_ascii=False, default=float))
    if not summ["ok"]:
        raise SystemExit(f"台账与预期不同（{[k for k, v in exp.items() if not v]}），停下")


def g2d_boundary(args):
    """续跑的步 4：锁定的 3 条从生成路径重新复现 O（只写到 boundary/），逐条确认同因：全轨迹与 G1 存档逐位相同；在线成功为真；
    最后一个子步积分之前的接触表（在线的 sim.data）里酒瓶与柜子有接触；同一状态 forward 之后接触重算、谓词为假；新建场景独立 set_state(s_T) 之后谓词为假。"""
    import mujoco
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs, task_id_by_name
    d = G2D_DIR / "boundary"
    if d.exists():
        raise SystemExit(f"{d} 已存在，不覆盖")
    reqs, _ = g1_load_requests()
    srcs = g1_sources()
    byij = {(q["i"], q["j"]): q for q in reqs["requests"]}
    idx = {(s["task"], s["demo"]): i for i, s in enumerate(srcs)}
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    g1rows = {g2d_key(r["task"], r["demo"], r["j"]): r for r in json.load(open(G1_DIR / "results.json"))["rows"]}
    bottle, cab = "wine_bottle_1", "wooden_cabinet_1"

    def bottle_cabinet_contacts(ph):
        """当前 sim.data 接触表里酒瓶与柜子（根刚体名以 wooden_cabinet_1 开头）的接触：[(酒瓶的 geom, 柜子的刚体, 有符号距离)]。"""
        m, dd = ph.mj_model, ph.mj_data
        n = int(dd.ncon)
        g1_, g2_, dist = np.array(dd.contact.geom1[:n]), np.array(dd.contact.geom2[:n]), np.array(dd.contact.dist[:n])
        out = []
        for k_ in range(n):
            b1, b2 = int(m.geom_bodyid[g1_[k_]]), int(m.geom_bodyid[g2_[k_]])
            r1, r2 = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[b])) or "" for b in (b1, b2))
            for (ra, ga), (rb, bb) in (((r1, g1_[k_]), (r2, b2)), ((r2, g2_[k_]), (r1, b1))):
                if ra.startswith(bottle) and rb.startswith(cab):
                    out.append([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(ga)), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(bb)), float(dist[k_])])
        return out
    d.mkdir(parents=True)
    ctx, res = G1Ctx(), []
    for key in G2D_BOUNDARY:
        task, demo, jj = key.split("__")
        j = int(jj)
        i = idx[(task, demo)]
        s = srcs[i]
        goal = goal_of[s["text"]]
        sc = g1_source_ctx(ctx, s)
        q = byij[(i, j)]
        row, arr = g1_attempt(ctx, sc, q["offset"], j, {"i": i, "j": j, "seed": q["seed"], "r": q["r"], "theta": q["theta"]})
        rp, ph = ctx.rp, ctx.rp.scene.physics
        zf = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")
        r = {"key": key, "category": row["category"], "arrays_equal": all(p4b_same(arr[k], zf[k]) for k in zf.files),
             "live_state_equal_sT": p4b_same(rp.flat(), zf["flats"][-1])}
        r["online"] = bool(rp.check(goal))
        r["online_g1"] = bool(g1rows[key]["delta_check"]["success"]["O"])
        r["live_contacts"] = bottle_cabinet_contacts(ph)
        r["live_roots"] = sorted(ph.contacts_of(bottle))
        ph.forward()
        r["forward_check"] = bool(rp.check(goal))
        r["forward_contacts"] = bottle_cabinet_contacts(ph)
        r["forward_roots"] = sorted(ph.contacts_of(bottle))
        sc2 = LiberoGoalScene(task_id_by_name(task))
        _, mf = source_raw(task, demo)
        sc2.use_demo_fixtures(mf)
        sc2.set_state(zf["flats"][-1])
        r["setstate_check"] = bool(sc2.check(goal))
        r["setstate_contacts"] = bottle_cabinet_contacts(sc2.physics)
        sc2.close()
        r["same_cause"] = bool(r["arrays_equal"] and r["live_state_equal_sT"] and r["category"] == G1_COMMON and r["online"] and r["online_g1"]
                               and len(r["live_contacts"]) > 0 and not r["forward_check"] and not r["forward_contacts"] and not r["setstate_check"]
                               and not r["setstate_contacts"])
        res.append(r)
        print(f"[边界 {key}] 同轨 {r['arrays_equal']}；在线 {r['online']}（接触 {len(r['live_contacts'])} 条，距离 "
              + ", ".join(f"{c_[2]:.2e}" for c_ in r["live_contacts"]) + f"）；forward 后 {r['forward_check']}；新建场景 set_state 后 {r['setstate_check']}；"
              f"同因 {r['same_cause']}", flush=True)
    ctx.close()
    ok = all(r["same_cause"] for r in res)
    (d / "boundary.json").write_text(json.dumps({"ok": ok, "rows": res}, ensure_ascii=False, indent=1, default=float))
    if not ok:
        raise SystemExit("锁定的 3 条不全是同一个原因，停下")


def g2d_build(args):
    """续跑的步 5：合成 data/cerebel/demogen/g2_dual.hdf5（1122 条）并回读核对；清单（1122 条共同合格 + 301 条只在绝对模式下合格）与 G1 的两个 HDF5 核对；报告。
    前提：台账（ledger.json）与锁定 3 条的同因确认（boundary/boundary.json）都通过。"""
    import h5py
    from cerebel import provenance as Pv
    from cerebel.config import Config
    from cerebel.data.libero_goal import split_manifest
    d = G2D_DIR
    if (d / "report.md").exists() or G2D_H5.exists():
        raise SystemExit("报告或 g2_dual.hdf5 已存在，不覆盖")
    led = json.load(open(d / "ledger.json"))
    bnd = json.load(open(d / "boundary" / "boundary.json"))
    if not led["summary"]["ok"] or not bnd["ok"]:
        raise SystemExit("台账或锁定 3 条的同因确认没有通过，不合成")
    rows = led["rows"]
    g1rows = json.load(open(G1_DIR / "results.json"))["rows"]
    com = {g2d_key(r["task"], r["demo"], r["j"]): r for r in g1rows if r["category"] == G1_COMMON}
    abs_ = {g2d_key(r["task"], r["demo"], r["j"]): r for r in g1rows if r["category"] == G1_ABS}
    # 元数据：g2_audit、g2_bowl、g2_proxy
    aud = {}
    for line in open(G2A_DIR / "contacts.jsonl"):
        x = json.loads(line)
        diffs = [v["diff_mm"] for p in x["armpalm"] for v in p["stages"].values() if v["diff_mm"] is not None]
        aud[g2d_key(x["task"], x["demo"], x["j"])] = {"armpalm_max_depth_diff_mm": max(diffs) if diffs else None, "gt1mm": bool(diffs) and max(diffs) > 1.0}
    bowl = {}
    for line in open(G2B_DIR / "bowl_table.jsonl"):
        x = json.loads(line)
        g10, z10 = x["gen"]["review_d3"] >= 10.0, x["zero"]["review_d3"] >= 10.0
        ft = x["gen"]["first_touch"]
        bowl[g2d_key(x["task"], x["demo"], x["j"])] = {"review_d3_mm": x["gen"]["review_d3"], "zero_review_d3_mm": x["zero"]["review_d3"],
                                                        "four": "两边都 ≥ 10" if g10 and z10 else ("新增越线" if g10 else ("只有零偏移 ≥ 10" if z10 else "两边都 < 10")),
                                                        "first_touch": None if ft is None else ft["who"]}
    prox = {g2d_key(r["task"], r["demo"], r["j"]): {"d_act_mm": r["d_act_T"], "d_init_mm": r["d_init_T"], "outside": r["outside"]}
            for r in json.load(open(G0C_DIR / "results.json"))["rows"]}
    srcs = g1_sources()
    sidx = {(s["task"], s["demo"]): s for s in srcs}
    train, val, instructions, cfg = train_split()
    manifest = split_manifest(cfg, train, val, instructions)
    g1h = h5py.File(DATA_OUT / "g1_common.hdf5", "r")
    prov = json.dumps(Pv.collect(out_dir=d), ensure_ascii=False)
    LABELS = ("actions_delta", "actions_eef_target", "commands_absolute", "segment_id", "is_interpolated", "source_frame_id", "offset")
    written = {}
    with h5py.File(G2D_H5, "x") as f:
        f.attrs["description"] = ("G2 第一段：G1 共同合格示教的双表示数据。状态从 O（生成轨迹本身）读：恢复来源示教的设施摆放后，对 G1 存档的 flats 逐帧 set_state、read_state"
                                  "（与 scripts/extract_states.py 相同）；训练只用前 T 帧（states[t] ↔ actions[t]），s_T 在 final/；两套标签共享同一状态与同一版本。"
                                  "终态成功以在线判断（check5_online）为主，set_state 后重算的结果另记（check5_setstate）；terminal_boundary 标出 3 条终态边界示教"
                                  "（以后增强时不产生变体）。元数据只用于关联，不喂策略。")
        f.attrs["g1_common_sha256"] = Pv.sha256_file(DATA_OUT / "g1_common.hdf5")
        f.attrs["requests_sha256"] = g1h.attrs["requests_sha256"]
        f.attrs["extracted_sha256"] = Pv.sha256_file(Config().states_path)
        f.attrs["split"] = json.dumps({"n_val_demos": 2, "split_seed": 42})
        f.attrs["split_manifest_sha256"] = Pv.sha256_bytes(manifest.encode("utf-8"))
        f.attrs["provenance"] = prov
        gd = f.create_group("demos")
        for x in rows:
            key = x["key"]
            r = com[key]
            s = sidx[(x["task"], x["demo"])]
            Xn = np.load(x["npz"])
            T = x["T"]
            g1 = g1h["demos"][key]
            h = gd.create_group(key)
            src = {}
            for f_ in G2D_FIELDS:
                src[f_] = Xn[f_][:T]
                src[f"final/{f_}"] = Xn[f_][T:T + 1]
            for name in LABELS:
                src[name] = g1[name][()]
            for name, v in src.items():
                h.create_dataset(name, data=v)
            dc = r.get("delta_check") or {}
            cbd = json.loads(g1.attrs["contact_boundary"])
            meta = {"g1": {"source_demo_ids": json.loads(g1.attrs["source_demo_ids"]), "generation_seed": json.loads(g1.attrs["generation_seed"]),
                           "requested_offset": r["requested"], "achieved_offset": r["achieved"], "sector": g1_sector(r["achieved"]),
                           "joint_flag": dc.get("flag"), "joint_flag_reasons": dc.get("flag_reasons"), "early_divergence": dc.get("early"),
                           "contact_k": (("∞" if cbd["k_inf"] else cbd["k"]) if cbd["computed"] else "未计算"), "delta_check_from": r.get("dc_from")},
                    "g2_audit": aud[key], "g2_bowl": bowl.get(key, "不适用"), "g2_proxy": prox.get(key, "不适用")}
            at = {"key": key, "task": x["task"], "source_demo": x["demo"], "instruction": x["text"], "attempt": x["j"], "T": T, "t_c": x["t_c"], "t_lift": x["t_lift"],
                  "t_r": x["t_r"], "L1_act": r["L1_act"], "L2_act": r["L2_act"], "windows": g1.attrs["windows"], "reference_object_id": s["obj"],
                  "label_delta": "G1 存档的 actions_delta（7 维，不截断）", "label_eef_target": "G1 存档的 actions_eef_target（10 维，基座系）",
                  "check5_online": x["check5_online"], "check5_setstate": x["check5_setstate"], "terminal_boundary": x["terminal_boundary"],
                  "metadata": json.dumps(meta, ensure_ascii=False, default=float)}
            for k_, v in at.items():
                h.attrs[k_] = v
            written[key] = (src, at)
    # 回读核对：重新打开，逐条比较全部数据集与属性；键集合 = 1122；七个原始量的逐帧形状、dtype 与原始提取文件一致
    ref = h5py.File(Config().states_path, "r")
    t0 = sorted(ref.keys())[0]
    rd0 = ref[t0][sorted(ref[t0].keys())[0]]
    want = {f_: (rd0[f_].shape[1:], rd0[f_].dtype) for f_ in G2D_FIELDS}
    ref.close()
    rb = {"keys_equal": False, "datasets": 0, "datasets_equal": 0, "attrs_equal": 0, "fields_shape_dtype": 0}
    with h5py.File(G2D_H5, "r") as f:
        ks = set(f["demos"].keys())
        rb["keys_equal"] = ks == set(com) == set(written) and len(ks) == 1122
        for key, (src, at) in written.items():
            h = f["demos"][key]
            for name, v in src.items():
                rb["datasets"] += 1
                rb["datasets_equal"] += int(p4b_same(h[name][()], v))
            rb["attrs_equal"] += int(all((h.attrs[k_] == v) if not isinstance(v, (bool, np.bool_)) else bool(h.attrs[k_]) == v for k_, v in at.items())
                                     and set(h.attrs.keys()) == set(at))
            rb["fields_shape_dtype"] += int(all((h[f_].shape[1:], h[f_].dtype) == want[f_] and (h[f"final/{f_}"].shape[1:], h[f"final/{f_}"].dtype) == want[f_]
                                                for f_ in G2D_FIELDS))
        rb["boundary_flags"] = sorted(k_ for k_ in ks if bool(f["demos"][k_].attrs["terminal_boundary"]))
    g1h.close()
    rb["ok"] = (rb["keys_equal"] and rb["datasets_equal"] == rb["datasets"] and rb["attrs_equal"] == 1122 and rb["fields_shape_dtype"] == 1122
                and rb["boundary_flags"] == sorted(G2D_BOUNDARY))
    # 清单：与 G1 的两个 HDF5 核对集合相等
    with h5py.File(DATA_OUT / "g1_common.hdf5", "r") as a, h5py.File(DATA_OUT / "g1_absolute_only.hdf5", "r") as b:
        mk = {"common_equal_g1_common_h5": set(com) == set(a["demos"].keys()), "abs_equal_g1_abs_h5": set(abs_) == set(b["demos"].keys()),
              "disjoint": not (set(com) & set(abs_))}
    man = {"common": [{"key": k_, "identity": "共同合格：双表示，data/cerebel/demogen/g2_dual.hdf5", "terminal_boundary": k_ in G2D_BOUNDARY} for k_ in sorted(com)],
           "absolute_only": [{"key": k_, "identity": "只在绝对模式下合格：保持原身份，留在 data/cerebel/demogen/g1_absolute_only.hdf5；本步不建双表示"}
                             for k_ in sorted(abs_)], "checks": mk}
    with open(d / "manifest.json", "x") as fm:
        fm.write(json.dumps(man, ensure_ascii=False, indent=1))
    sha = Pv.sha256_file(G2D_H5)
    (d / "readback.json").write_text(json.dumps({**rb, "manifest": mk, "h5_sha256": sha}, ensure_ascii=False, indent=1))
    if not rb["ok"] or not all(mk.values()):
        raise SystemExit(f"回读或清单核对不符（{rb}，{mk}），停下")
    # 报告
    S = led["summary"]
    nrow = len(rows)
    c13 = {k_: sum(r["checks_1to3"][k_] for r in rows) for k_ in rows[0]["checks_1to3"]}
    mx = lambda k_: max(r["info"][k_] for r in rows)
    texts = (I1, I7, I2)
    L = ["# 示教生成 v2 · G2 第一段：共同集合的双表示数据\n",
         "设计见 docs/demogen/g2.md（开跑前提交）；核验 5 的口径在看过结果之后修订（\"G2 第 0c 步与第一段停点的审阅\"）。只建数据、只核验：不增强、不拟合归一化、不改采样、不训练；"
         "G1 的结果不变。\n",
         "## 1. 五项核验（1122 条）\n",
         f"- 核验 1（读出的原始量与 G1 存档可比的项逐位相同）：flats {c13['states_eq_npz']}、obj_pos {c13['obj_pos_eq_qpos']}、obj_quat（与按 MuJoCo 公式归一化后的 qpos 四元数）"
         f"{c13['obj_quat_eq_normalized_qpos']}、fixture_qpos {c13['fixture_qpos_eq_qpos']}、gripper_qpos {c13['gripper_qpos_eq_qpos']}、eef_pos 前 T 帧与 p_c "
         f"{c13['eef_pos_eq_tcp']}（最大差 {mx('eef_pos_tcp_max_abs_diff_m'):.3g} 米）；事件时刻与窗口 {c13['events_windows']}、segment_id 与 is_interpolated {c13['segment_interp']}、"
         f"标签与命令（HDF5 对 NPZ）{c13['labels_eq_npz']}。",
         f"- 核验 2（按 1a 公式从 eef_pos、eef_quat 与增量标签反算 EefTarget）：{c13['recon']}；位置差最大 {mx('recon_pos_max_m'):.3g} 米（≤ 1e-9），"
         f"朝向差最大 {mx('recon_rot_max_rad'):.3g} 弧度（< 1e-6）；旋转全零的步 {sum(r['info']['recon_zero_rot'] for r in rows)}。",
         f"- 核验 3（EefTarget 标签换回绝对命令与 commands_absolute 逐位相同）：{c13['eeft_to_command']}。",
         f"- 核验 4（增量标签全部 7 维 |a| ≤ 1、有限；全部从 G1 存档重算）：前 6 维 {sum(r['check4']['ok_6'] for r in rows)}（|a| 最大 {S['check4_abs_max_6']:.5f}），"
         f"夹爪 {sum(r['check4']['ok_grip'] for r in rows)}（|a| 最大 {S['check4_abs_max_grip']:.5f}），有限 {sum(r['check4']['finite'] for r in rows)}。"
         "原代码只查了前 6 维，已改正（审阅第 5 条）。",
         f"- 核验 5：在线成功（G1 的 delta_check.success.O，主口径）{sum(r['check5_online'] for r in rows)}/{nrow}；set_state(s_T) 后重算（原预登记的口径，逐条保留）"
         f"{sum(r['check5_setstate'] for r in rows)}/{nrow}，为假的恰好是锁定的 3 条：" + "、".join(S["check5_setstate_false"]) + "。",
         "\n## 2. 锁定 3 条的同因确认（从生成路径重新复现 O；`boundary/boundary.json`）\n",
         "| 示教 | 与 G1 存档逐位相同 | 在线成功 | 在线接触表里酒瓶–柜子（有符号距离，米） | forward 之后 | 新建场景 set_state 之后 | 同因 |",
         "|---|---|---|---|---|---|---|"]
    for r in bnd["rows"]:
        L.append(f"| {r['key'].replace('put_the_wine_bottle_on_top_of_the_cabinet__', '#2 ')} | {'是' if r['arrays_equal'] else '否'} | {'真' if r['online'] else '假'} | "
                 + "；".join(f"{c_[0]}–{c_[1]} {c_[2]:.2e}" for c_ in r["live_contacts"]) + f" | {'真' if r['forward_check'] else '假'}（接触 {len(r['forward_contacts'])}） | "
                 f"{'真' if r['setstate_check'] else '假'}（接触 {len(r['setstate_contacts'])}） | {'是' if r['same_cause'] else '否'} |")
    L.append("\n三条都是同一个原因：在线判断用的接触表是最后一个子步积分之前算的，酒瓶在终帧正好处在与柜子接触的边界上。保留在 1122 条里，带 terminal_boundary 标记；以后增强时不产生变体。")
    L.append("\n## 3. 第 12 份重跑与清单去重\n")
    L.append("- 第 12 份在 `part12_rerun/` 重跑全部 60 条（8 条来源）；与原停点先前写出的两条（demo_15 尝试 1、尝试 2）逐项对照："
             + "；".join(f"{c_['key'].split('__', 1)[1]} {'相同' if c_['same'] else '**不同**'}" for c_ in S["cross"]) + "（核验 4、5 的口径按改前改后分别对）。")
    L.append(f"- 去重：其余 15 份 {S['dedup']['n'] - 60} 条 + 重跑 60 条 = {S['dedup']['n']} 条，键不重复 {S['dedup']['unique']}，与 G1 共同集合相等 {S['dedup']['equal_g1_common']}。")
    L.append("\n## 4. 合成与回读\n")
    L.append(f"- `data/cerebel/demogen/g2_dual.hdf5`：{len(written)} 条（" + "、".join(f"{SHORT[t]} {sum(r['text'] == t for r in rows)}" for t in texts)
             + f"），训练帧合计 {sum(r['T'] for r in rows)}。回读：键集合 = 1122 {rb['keys_equal']}；数据集 {rb['datasets_equal']}/{rb['datasets']} 与来源逐位相同；"
             f"属性 {rb['attrs_equal']}/1122 相同；七个原始量（含 final/）的逐帧形状与 dtype 与原始提取文件一致 {rb['fields_shape_dtype']}/1122；terminal_boundary 为真的恰好是锁定的 3 条。")
    L.append(f"- 清单 `manifest.json`：共同合格 {len(com)} 条（双表示）、只在绝对模式下合格 {len(abs_)} 条（保持原身份）；与 g1_common.hdf5、g1_absolute_only.hdf5 的键集合相等 "
             f"{mk['common_equal_g1_common_h5']}、{mk['abs_equal_g1_abs_h5']}，两者不相交 {mk['disjoint']}。")
    L.append(f"- g2_dual.hdf5 的 SHA-256 `{sha}`。")
    L.append("\n不做：增强、归一化拟合、采样器、训练。")
    data = {"n": len(written), "checks_1to3": c13, "check4": {"abs_max_6": S["check4_abs_max_6"], "abs_max_grip": S["check4_abs_max_grip"]},
            "check5": {"online": sum(r["check5_online"] for r in rows), "setstate": sum(r["check5_setstate"] for r in rows), "setstate_false": S["check5_setstate_false"]},
            "boundary": bnd["rows"], "cross": S["cross"], "dedup": S["dedup"], "readback": rb, "manifest": mk, "h5_sha256": sha}
    write(d, L, data)


def cmd_g2d(args):
    if args.init:
        return g2d_init(args)
    if args.check4:
        return g2d_check4(args)
    if args.ledger:
        return g2d_ledger(args)
    if args.boundary:
        return g2d_boundary(args)
    if args.build:
        return g2d_build(args)
    return g2d_part(args)


# ======================================================================
# G2 设施增强 F（设计见 docs/demogen/g2.md；核心与 A′ 共用 cerebel.demogen.fixaug）
# ======================================================================
G2F_DIR = OUT / "g2_fix"
G2F_H5 = DATA_OUT / "g2_fix.hdf5"
G2F_AUG = ROOT / "data/cerebel/libero_goal_states_aug.hdf5"           # 原始数据的 A′ 变体（只读）
G2F_RAW = ROOT / "data/LIBERO-datasets/libero_goal"
G2F_TRIALS = 2
G2F_SPLIT_SHA = "bba639e3db39fd0b09acd6aa9df8b4656d2a6d63898d26b9f9d9f44c11239416"


def g2f_range_train():
    """关节范围：只用完整原始训练集的 480 条去重示教（与 train_libero.py 相同的划分），提取文件里这些示教全部帧的 fixture_qpos → (lo, hi, 训练示教集合)。"""
    import h5py
    from cerebel.config import Config
    train, _, _, _ = train_split()
    demos = sorted({(s["task"], s["demo"]) for s in train})
    with h5py.File(Config().states_path, "r") as f:
        q = np.concatenate([f[t][d]["fixture_qpos"][()] for t, d in demos])
    return q.min(0), q.max(0), set(demos)


def g2f_legacy(args):
    """第一关（旧模式）：按 scripts/augment_fixtures.py 的遍历与随机数顺序（default_rng(0) 连续抽，任务按训练片段的出现顺序，片段按（示教号, 起点），
    关节按 JOINTS 顺序，只对没动过且有范围的关节抽）重跑全部原始训练片段，写到 runs/demogen/g2_fix/legacy/，再与 libero_goal_states_aug.hdf5 逐位比较。"""
    import time
    from collections import defaultdict
    import h5py
    from cerebel.config import Config
    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.demogen.fixaug import REASONS, UNMOVED_TOL, FixtureAugmenter, primary_reason, segment_end
    from cerebel.envs.libero import JOINTS, LiberoGoalScene, instruction_specs, task_id_by_name
    d = G2F_DIR / "legacy"
    if d.exists():
        raise SystemExit(f"{d} 已存在，不覆盖")
    d.mkdir(parents=True)
    out_path = d / "libero_goal_states_aug_legacy.hdf5"
    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, 2, 42)
    goal_of = {s["text"]: s["goal"] for s in instruction_specs()}
    with h5py.File(cfg.states_path, "r") as f:                      # 旧脚本：全部示教的范围（P1 核对过与只用训练示教的 8 个端点相同）
        allq = np.concatenate([f[t][dd]["fixture_qpos"][()] for t in f for dd in f[t]])
    lo, hi = allq.min(0), allq.max(0)
    rng = np.random.default_rng(0)
    by_task = defaultdict(list)
    for s in train:
        by_task[s["task"]].append(s)
    skipped, trials, accepted = [], 0, 0
    primary, flags = dict.fromkeys(REASONS, 0), dict.fromkeys(REASONS, 0)
    t0 = time.time()
    with h5py.File(out_path, "x") as out, h5py.File(cfg.states_path, "r") as ext:
        out.attrs.update(trials=G2F_TRIALS, seed=0, n_val_demos=2, split_seed=42, unmoved_tol=json.dumps(UNMOVED_TOL), joints=json.dumps(JOINTS),
                         value_lo=lo, value_hi=hi)
        for task, segs in by_task.items():
            scene = LiberoGoalScene(task_id_by_name(task))
            aug = FixtureAugmenter(scene)
            usable = [j for j in JOINTS if hi[JOINTS.index(j)] - lo[JOINTS.index(j)] >= UNMOVED_TOL[aug.joint[j]["kind"]]]
            with h5py.File(G2F_RAW / f"{task}_demo.hdf5", "r") as raw:
                for s in sorted(segs, key=lambda s: (int(s["demo"].split("_")[1]), s["start"])):
                    dr = raw["data"][s["demo"]]
                    scene.use_demo_fixtures(dr.attrs["model_file"])
                    states = dr["states"][()]
                    text, start, n = instructions[s["instr"]], s["start"], len(s["action"])
                    end = segment_end(start, n, len(states))
                    q = ext[task][s["demo"]]["fixture_qpos"][start:start + n]
                    untouched = [j for j in JOINTS if np.ptp(q[:, JOINTS.index(j)]) < UNMOVED_TOL[aug.joint[j]["kind"]]]
                    if not aug.goal_ok(states, start, end, goal_of[text]):
                        skipped.append(f"{task}/{s['demo']}@{start}")
                        continue
                    g = out.require_group(f"{task}/{s['demo']}").create_group(f"s{start}")
                    g.attrs.update(instruction=text, start=start, length=n, end=end, untouched=json.dumps(untouched))
                    k = 0
                    for j in untouched:
                        if j not in usable:
                            continue
                        ji = JOINTS.index(j)
                        values = rng.uniform(lo[ji], hi[ji], G2F_TRIALS)
                        for r in aug.check(states, start, n, end, j, values, goal_of[text]):
                            trials += 1
                            for reason, hit in r["flags"].items():
                                flags[reason] += hit
                            if r["ok"]:
                                accepted += 1
                                v = g.create_group(f"v{k}")
                                v.create_dataset("site_pos", data=r["site_pos"])
                                v.create_dataset("fixture_qpos", data=r["fixture_qpos"])
                                v.attrs.update(joint=j, joint_index=ji, value=float(r["value"]), original_mean=float(q[:, ji].mean()))
                                k += 1
                            else:
                                primary[primary_reason(r["flags"])] += 1
                    g.attrs["n_variants"] = k
            scene.close()
            print(f"  [旧模式] {task}：{len(segs)} 个片段，累计 {time.time() - t0:.0f} 秒", flush=True)
    # 与原文件逐位比较：键、形状、dtype、数组、业务属性（时间戳、路径不比）
    cmp = g2f_compare_aug(out_path, G2F_AUG)
    old = json.load(open(str(G2F_AUG).replace(".hdf5", "_stats.json")))
    st = {"segments": len(train), "skipped": skipped, "groups": cmp["groups_new"], "accepted": accepted, "trials": trials, "primary": primary, "flags": flags,
          "stats_equal_old": {"skipped": skipped == old["skipped"], "accepted": accepted == old["accepted"], "trials": trials == old["trials"],
                              "primary": primary == old["primary"], "flags": flags == old["flags"]}, "compare": cmp, "seconds": time.time() - t0}
    st["ok"] = cmp["ok"] and all(st["stats_equal_old"].values()) and len(skipped) == 2 and cmp["groups_new"] == 526 and (accepted, trials) == (1969, 2772) \
        and primary == {"support_contact": 64, "new_contact": 739, "goal_predicate": 0}
    (d / "legacy.json").write_text(json.dumps(st, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: v for k, v in st.items() if k != "compare"} | {"compare": {k: v for k, v in cmp.items() if k != "diff"}}, ensure_ascii=False, default=float))
    if not st["ok"]:
        raise SystemExit(f"旧模式与 libero_goal_states_aug.hdf5 不同（{cmp.get('diff', [])[:5]}），停下")


def g2f_compare_aug(a_path, b_path):
    """两个 A′ 格式的变体文件逐位比较：键、形状、dtype、数组、业务属性（文件的 trials / seed / 划分 / 阈值 / 关节 / 范围；片段组与变体的全部属性）。不比时间戳与路径。"""
    import h5py
    diff = []
    biz_file = ("trials", "seed", "n_val_demos", "split_seed", "unmoved_tol", "joints", "value_lo", "value_hi")
    eq = lambda x, y: (np.array_equal(np.asarray(x), np.asarray(y)) and np.asarray(x).dtype == np.asarray(y).dtype) if isinstance(x, np.ndarray) or isinstance(y, np.ndarray) else x == y
    n_groups = [0, 0]
    with h5py.File(a_path, "r") as A, h5py.File(b_path, "r") as B:
        for k in biz_file:
            if not eq(A.attrs[k], B.attrs[k]):
                diff.append(f"file.attrs:{k}")
        items = {}
        for F_, tag in ((A, 0), (B, 1)):
            def visit(name, obj, tag=tag):
                items.setdefault(name, [None, None])[tag] = obj
            F_.visititems(visit)
        n_arr = 0
        for name, (x, y) in items.items():
            if x is None or y is None:
                diff.append(f"only_in_{'new' if y is None else 'old'}:{name}")
                continue
            if isinstance(x, h5py.Dataset):
                n_arr += 1
                if not (x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x[()], y[()])):
                    diff.append(f"data:{name}")
            if set(x.attrs) != set(y.attrs) or any(not eq(x.attrs[k], y.attrs[k]) for k in x.attrs):
                diff.append(f"attrs:{name}")
            if isinstance(x, h5py.Group) and name.count("/") == 2:
                n_groups[0] += 1
            if isinstance(y, h5py.Group) and name.count("/") == 2:
                n_groups[1] += 1
    return {"ok": not diff, "diff": diff, "n_items": len(items), "n_datasets": n_arr, "groups_new": n_groups[0], "groups_old": n_groups[1]}


def g2f_targets():
    """生成模式的对象：G1 共同合格（g2_dual 的 1122 条）里非边界的 1119 条，按（来源序号, 尝试号）排序；另返回 3 条边界示教。"""
    g1rows = [r for r in json.load(open(G1_DIR / "results.json"))["rows"] if r["category"] == G1_COMMON]
    keys = sorted(((r["i"], r["j"], g2d_key(r["task"], r["demo"], r["j"])) for r in g1rows))
    return [x for x in keys if x[2] not in G2D_BOUNDARY], [x for x in keys if x[2] in G2D_BOUNDARY]


def g2f_struct(args):
    """步 3：结构预期（只读）→ runs/demogen/g2_fix/struct.json。"""
    import h5py
    from cerebel.config import Config
    from cerebel.data.libero_goal import split_manifest
    from cerebel.demogen.fixaug import UNMOVED_TOL
    from cerebel.envs.libero.specs import JOINTS
    G2F_DIR.mkdir(parents=True, exist_ok=True)
    path = G2F_DIR / "struct.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    lo, hi, tr_demos = g2f_range_train()
    train, val, instructions, cfg = train_split()
    man_sha = hashlib_sha(split_manifest(cfg, train, val, instructions).encode("utf-8"))
    with h5py.File(G2F_AUG, "r") as f:
        range_equal = bool(np.array_equal(lo, f.attrs["value_lo"]) and np.array_equal(hi, f.attrs["value_hi"]))
    srcs = g1_sources()
    seg = {(s["task"], s["demo"], instructions[s["instr"]]): s for s in train}
    from cerebel.demogen.fixaug import FixtureAugmenter
    from cerebel.envs.libero import LiberoGoalScene, task_id_by_name
    sc0 = LiberoGoalScene(task_id_by_name(srcs[0]["task"]))         # 只为从模型读关节类型与 qpos 下标（不重放、不 step）
    aug0 = FixtureAugmenter(sc0)
    kinds = {j_: aug0.joint[j_]["kind"] for j_ in JOINTS}
    qpos_ok = all(aug0.joint[j_]["qpos"] == 1 + G2F_QPOS[j_] for j_ in JOINTS)
    sc0.close()
    if not qpos_ok:
        raise SystemExit("设施关节的 qpos 下标与预期不同，停下")
    usable = [j for j in JOINTS if hi[JOINTS.index(j)] - lo[JOINTS.index(j)] >= UNMOVED_TOL[kinds[j]]]
    targets, bnd = g2f_targets()
    T_of = {(s["task"], s["demo"]): s["T"] for s in srcs}
    used_src = {(srcs[i]["task"], srcs[i]["demo"]) for i, _, _ in targets + bnd}
    elig, omoved, attempts = {}, [], {}
    ext = h5py.File(Config().states_path, "r")
    for i, j, key in targets:
        s = srcs[i]
        sg = seg[(s["task"], s["demo"], s["text"])]
        n = len(sg["action"])
        qs = ext[s["task"]][s["demo"]]["fixture_qpos"][sg["start"]:sg["start"] + n]
        fl = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")["flats"]
        e = []
        for j_ in JOINTS:
            ji = JOINTS.index(j_)
            src_un = np.ptp(qs[:, ji]) < UNMOVED_TOL[kinds[j_]]
            qo = fl[:, 1 + G2F_QPOS[j_]]
            o_un = np.ptp(qo) < UNMOVED_TOL[kinds[j_]]
            if src_un and not o_un:
                dev = np.abs(qo - qo[0])
                omoved.append({"key": key, "joint": j_, "ptp": float(np.ptp(qo)), "first_step": int(np.argmax(dev >= UNMOVED_TOL[kinds[j_]]))})
            if src_un and o_un and j_ in usable:
                e.append(j_)
        elig[key] = e
        attempts[s["text"]] = attempts.get(s["text"], 0) + G2F_TRIALS * len(e)
    ext.close()
    win = lambda key: T_of[tuple(key.split("__")[:2])] - 7
    res = {"joint_kinds": kinds, "qpos_ok": qpos_ok, "sources_in_train": len(used_src), "sources_all_in_train": used_src <= tr_demos, "n_train_demos": len(tr_demos),
           "split_manifest_sha256": man_sha, "split_equal": man_sha == G2F_SPLIT_SHA, "range_lo": lo.tolist(), "range_hi": hi.tolist(),
           "range_equal_aug": range_equal, "usable": usable, "n_targets": len(targets),
           "eligible_all_three": all(v == ["wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level", "flat_stove_1_button"] for v in elig.values()),
           "o_moved_src_unmoved": omoved, "attempts": {SHORT[t]: v for t, v in attempts.items()}, "attempts_total": sum(attempts.values()),
           "boundary": [k for _, _, k in bnd], "boundary_windows": sum(win(k) for _, _, k in bnd),
           "all_windows": sum(win(k) for _, _, k in targets + bnd)}
    exp = {"sources_all_in_train": True, "sources_in_train": 127, "split_equal": True, "range_equal_aug": True, "eligible_all_three": True,
           "o_moved": 0, "attempts": {"#1": 2256, "#7": 2124, "#2": 2334}, "attempts_total": 6714, "boundary_windows": 325, "all_windows": 108356}
    got = {"sources_all_in_train": res["sources_all_in_train"], "sources_in_train": res["sources_in_train"], "split_equal": res["split_equal"],
           "range_equal_aug": res["range_equal_aug"], "eligible_all_three": res["eligible_all_three"], "o_moved": len(omoved),
           "attempts": res["attempts"], "attempts_total": res["attempts_total"], "boundary_windows": res["boundary_windows"], "all_windows": res["all_windows"]}
    res["expect"], res["ok"] = exp, got == exp
    path.write_text(json.dumps({**res, "eligible": elig}, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("eligible",)}, ensure_ascii=False, default=float))
    if not res["ok"]:
        raise SystemExit(f"结构预期不符（{ {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]} }），停下")


def hashlib_sha(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


G2F_QPOS = {"wooden_cabinet_1_top_level": 37, "wooden_cabinet_1_middle_level": 38, "wooden_cabinet_1_bottom_level": 39, "flat_stove_1_button": 40}   # qpos 下标；g2f_part 里按模型核对


def g2f_demo(aug, scene, key, i, j, s, sg, ext, flats, lo, hi, usable, kinds, goal, dual):
    """生成模式的一条示教：一致性核对 → 原片段起止谓词 → 可抽的关节 → 按键的随机数抽值 → 逐个关节 check。→ (记录, {变体名: (site_pos, fixture_qpos)})。"""
    from cerebel.demogen.fixaug import UNMOVED_TOL, primary_reason
    from cerebel.envs.libero.specs import JOINTS
    T = s["T"]
    rec = {"key": key, "i": i, "j": j, "task": s["task"], "demo": s["demo"], "text": s["text"], "T": T}
    # 与 g2_dual 的核对：不改关节时逐帧读出的 site_pos、fixture_qpos（含 s_T）
    sp, fq = [], []
    for t in range(T + 1):
        aug._set(flats[t])
        a_, b_ = aug.read()
        sp.append(a_)
        fq.append(b_)
    sp, fq = np.stack(sp), np.stack(fq)
    rec["dual_equal"] = bool(len(flats) == T + 1 and dual["T"] == T and p4b_same(sp[:T], dual["site_pos"]) and p4b_same(fq[:T], dual["fixture_qpos"])
                             and p4b_same(sp[T:], dual["final_site_pos"]) and p4b_same(fq[T:], dual["final_fixture_qpos"]))
    rec["goal_ok"] = bool(aug.goal_ok(flats, 0, T, goal))
    qs = ext[s["task"]][s["demo"]]["fixture_qpos"][sg["start"]:sg["start"] + len(sg["action"])]
    elig, omoved = [], []
    for j_ in JOINTS:
        ji = JOINTS.index(j_)
        src_un = np.ptp(qs[:, ji]) < UNMOVED_TOL[kinds[j_]]
        qo = flats[:, aug.joint[j_]["qpos"]]
        o_un = np.ptp(qo) < UNMOVED_TOL[kinds[j_]]
        if src_un and not o_un:
            dev = np.abs(qo - qo[0])
            omoved.append({"joint": j_, "ptp": float(np.ptp(qo)), "first_step": int(np.argmax(dev >= UNMOVED_TOL[kinds[j_]]))})
        if src_un and o_un and j_ in usable:
            elig.append(j_)
    rec.update(eligible=elig, o_moved_src_unmoved=omoved)
    seed = [2026, 2, int(i), int(j)]
    rng = np.random.default_rng(seed)
    vals = {j_: rng.uniform(lo[JOINTS.index(j_)], hi[JOINTS.index(j_)], G2F_TRIALS) for j_ in usable}     # 固定顺序全部先抽，值只取决于键
    rec["seed"], rec["values"] = seed, {j_: v.tolist() for j_, v in vals.items()}
    tries, var = [], {}
    if not rec["goal_ok"]:
        rec["tries"] = tries
        return rec, var
    for j_ in elig:
        ji = JOINTS.index(j_)
        for k, r in enumerate(aug.check(flats, 0, T, T, j_, vals[j_], goal)):
            tries.append({"joint": j_, "joint_index": ji, "draw": k, "value": float(r["value"]), "ok": r["ok"], "flags": r["flags"],
                          "primary": primary_reason(r["flags"]), "partners": r["partners"], "original_mean": float(flats[:T, aug.joint[j_]["qpos"]].mean())})
            if r["ok"]:
                var[f"{j_}__d{k}"] = (r["site_pos"], r["fixture_qpos"])
    rec["tries"] = tries
    return rec, var


def g2f_part(args):
    """生成模式（步 4 的小样本用 --sample，步 5 的全量按来源分份）：结果写到 runs/demogen/g2_fix/{sample,parts}/，被接收的变体存成 npz。"""
    import time
    import h5py
    from cerebel.config import Config
    from cerebel.demogen.fixaug import UNMOVED_TOL, FixtureAugmenter
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import JOINTS
    if not (G2F_DIR / "struct.json").exists() or not json.load(open(G2F_DIR / "struct.json"))["ok"]:
        raise SystemExit("结构预期（步 3）没有通过，不跑生成模式")
    sub = "sample" if args.sample else "parts"
    root = G2F_DIR / sub
    path = root / (f"part{args.part}of{args.nparts}.json" if not args.sample else "sample.json")
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    (root / "variants").mkdir(parents=True, exist_ok=True)
    lo, hi, _ = g2f_range_train()
    train, _, instructions, _ = train_split()
    seg = {(s["task"], s["demo"], instructions[s["instr"]]): s for s in train}
    srcs = g1_sources()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    targets, bnd = g2f_targets()
    if args.sample:                                                  # 三条指令各取前 2 条（按来源序号、尝试号）
        pick = []
        for t in (I1, I7, I2):
            pick += [x for x in targets if srcs[x[0]].get("text") == t][:2]
        mine = pick
    else:
        idx = sorted({i for i, _, _ in targets})
        part_src = {i for k_, i in enumerate(idx) if k_ * args.nparts // len(idx) == args.part}
        mine = [x for x in targets if x[0] in part_src]
    ext = h5py.File(Config().states_path, "r")
    dual = h5py.File(DATA_OUT / "g2_dual.hdf5", "r")
    out, scene, cur, t0 = {"demos": []}, None, None, time.perf_counter()
    for i, j, key in mine:
        s = srcs[i]
        if s["task"] != cur:
            if scene is not None:
                scene.close()
            scene, cur = LiberoGoalScene(task_id_by_name(s["task"])), s["task"]
            aug = FixtureAugmenter(scene)
            kinds = {j_: aug.joint[j_]["kind"] for j_ in JOINTS}
            if any(aug.joint[j_]["qpos"] != 1 + G2F_QPOS[j_] for j_ in JOINTS):
                raise SystemExit("设施关节的 qpos 下标与预期不同，停下")
            usable = [j_ for j_ in JOINTS if hi[JOINTS.index(j_)] - lo[JOINTS.index(j_)] >= UNMOVED_TOL[kinds[j_]]]
            cur_src = None
        if cur_src != i:
            _, mf = source_raw(s["task"], s["demo"])
            scene.use_demo_fixtures(mf)
            cur_src = i
        flats = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")["flats"]
        g = dual["demos"][key]
        dd = {"T": int(g.attrs["T"]), "site_pos": g["site_pos"][()], "fixture_qpos": g["fixture_qpos"][()],
              "final_site_pos": g["final/site_pos"][()], "final_fixture_qpos": g["final/fixture_qpos"][()]}
        rec, var = g2f_demo(aug, scene, key, i, j, s, seg[(s["task"], s["demo"], s["text"])], ext, flats, lo, hi, usable, kinds, goal_of[s["text"]], dd)
        for name, (a_, b_) in var.items():
            np.savez_compressed(root / "variants" / f"{key}__{name}.npz", site_pos=a_, fixture_qpos=b_)
        out["demos"].append(rec)
        if not rec["dual_equal"] or not rec["goal_ok"] or rec["o_moved_src_unmoved"]:
            path.write_text(json.dumps({**out, "stopped": True}, ensure_ascii=False, default=float))
            raise SystemExit(f"{key}：与 g2_dual 不一致、原片段起止谓词异常，或 O 动了而来源没动（{rec['dual_equal']}、{rec['goal_ok']}、{rec['o_moved_src_unmoved']}），停下")
        print(f"  [F {key}] 可抽 {len(rec['eligible'])}，接收 {sum(x['ok'] for x in rec['tries'])}/{len(rec['tries'])}", flush=True)
    if args.sample:                                                  # 边界示教：原片段起止谓词不成立 → 跳过；构造的目标谓词拒绝（同一个 check）
        extra = []
        for i, j, key in bnd[:1]:
            s = srcs[i]
            if scene is not None:
                scene.close()
            scene, cur = LiberoGoalScene(task_id_by_name(s["task"])), s["task"]
            aug = FixtureAugmenter(scene)
            _, mf = source_raw(s["task"], s["demo"])
            scene.use_demo_fixtures(mf)
            fl = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")["flats"]
            extra.append({"case": "边界示教：原片段起止谓词", "key": key, "goal_ok": bool(aug.goal_ok(fl, 0, s["T"], goal_of[s["text"]])), "expect": False})
        i, j, key = next(x for x in mine if srcs[x[0]]["text"] == I7)
        s = srcs[i]
        scene.close()
        scene = LiberoGoalScene(task_id_by_name(s["task"]))
        aug = FixtureAugmenter(scene)
        _, mf = source_raw(s["task"], s["demo"])
        scene.use_demo_fixtures(mf)
        fl = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")["flats"]
        jt = "wooden_cabinet_1_top_level"
        r = aug.check(fl, 0, s["T"], s["T"], jt, [float(lo[JOINTS.index(jt)])], [["open", "wooden_cabinet_1_top_region"]])[0]
        extra.append({"case": "构造：目标改成上层抽屉打开，把上层抽屉拉到最开", "key": key, "flags": r["flags"], "ok": r["ok"], "partners": r["partners"],
                      "expect": "goal_predicate 为真"})
        out["extra"] = extra
        print(json.dumps(extra, ensure_ascii=False, default=float))
    if scene is not None:
        scene.close()
    ext.close()
    dual.close()
    out["seconds"] = time.perf_counter() - t0
    path.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print(f"写入 {path}（{len(out['demos'])} 条，{out['seconds']:.0f} 秒）")


def g2f_write(args):
    """步 5 的合并核对与步 6：小样本与全量里同一批键逐位相同；写出 data/cerebel/demogen/g2_fix.hdf5 与同名 _stats.json，回读逐位核对，记 SHA-256；报告。"""
    import h5py
    from cerebel import provenance as Pv
    from cerebel.config import Config
    from cerebel.data.libero_goal import split_manifest
    from cerebel.demogen.fixaug import REASON_ZH, REASONS, UNMOVED_TOL
    from cerebel.envs.libero.specs import JOINTS
    d = G2F_DIR
    stats_path = Path(str(G2F_H5).replace(".hdf5", "_stats.json"))
    if G2F_H5.exists() or stats_path.exists() or (d / "report.md").exists():
        raise SystemExit("g2_fix.hdf5、_stats.json 或报告已存在，不覆盖")
    P = [json.load(open(f)) for f in sorted((d / "parts").glob("part*of*.json"))]
    if any(p.get("stopped") for p in P):
        raise SystemExit("有中途停下的份，停下")
    recs = sorted((x for p in P for x in p["demos"]), key=lambda x: (x["i"], x["j"]))
    targets, bnd = g2f_targets()
    if [x["key"] for x in recs] != [k for _, _, k in targets]:
        raise SystemExit(f"全量的键与 1119 条非边界生成示教不一致（{len(recs)}），停下")
    if not all(x["dual_equal"] and x["goal_ok"] and not x["o_moved_src_unmoved"] for x in recs):
        raise SystemExit("有与 g2_dual 不一致、原片段起止谓词异常或 O 动了而来源没动的示教，停下")
    # 小样本与全量逐位相同（记录与变体数组）
    S = json.load(open(d / "sample" / "sample.json"))
    by = {x["key"]: x for x in recs}
    cons = []
    for x in S["demos"]:
        y = by[x["key"]]
        same_rec = json.loads(json.dumps(x)) == json.loads(json.dumps(y))
        names = sorted(f.name for f in (d / "sample" / "variants").glob(f"{x['key']}__*.npz"))
        names_full = sorted(f.name for f in (d / "parts" / "variants").glob(f"{x['key']}__*.npz"))
        same_arr = names == names_full and all(
            all(p4b_same(np.load(d / "sample" / "variants" / n)[k_], np.load(d / "parts" / "variants" / n)[k_]) for k_ in ("site_pos", "fixture_qpos")) for n in names)
        cons.append({"key": x["key"], "record": same_rec, "variants": same_arr, "n_variants": len(names)})
    if not all(c["record"] and c["variants"] for c in cons):
        raise SystemExit(f"小样本与全量不同（{cons}），停下")
    lo, hi, _ = g2f_range_train()
    train, val, instructions, cfg = train_split()
    manifest = split_manifest(cfg, train, val, instructions)
    srcs = g1_sources()
    T_of = {(s["task"], s["demo"]): s["T"] for s in srcs}
    usable = json.load(open(d / "struct.json"))["usable"]
    prov = json.dumps(Pv.collect(out_dir=d), ensure_ascii=False)
    written = {}
    with h5py.File(G2F_H5, "x") as f:
        f.attrs["description"] = ("G2 设施增强 F：只对 G1 共同合格的生成示教（g2_dual.hdf5 的 1122 条里非边界的 1119 条）做；规则沿用 A′（每个变体只改一个关节、整个片段同一个新值、"
                                  "逐帧设状态、三项检查、只存 site_pos 与 fixture_qpos 的前 T 帧，其余取 O）；变体的键 = 生成示教的键 + 关节 + 抽值序号；两种动作表示共享同一份变体，标签不变。"
                                  "3 条终态边界示教不产生变体。原始数据的变体继续用 libero_goal_states_aug.hdf5。")
        f.attrs["generation_config"] = json.dumps({"trials": G2F_TRIALS, "rng": "numpy.random.default_rng([2026, 2, i, j])，i = G1 来源序号，j = 尝试号；"
                                                   "按关节顺序（上抽屉、中抽屉、旋钮）各 rng.uniform(lo, hi, 2)",
                                                   "range": "完整原始训练集 480 条去重示教全部帧的 fixture_qpos", "value_lo": lo.tolist(), "value_hi": hi.tolist(),
                                                   "unmoved_tol": UNMOVED_TOL, "joints": list(JOINTS), "usable": usable,
                                                   "eligible": "来源那一段没动过 ∩ O 在 [0, T] 里没动过 ∩ 有可抽的范围", "end_frame": "s_T（O 的第 T 帧）"},
                                                  ensure_ascii=False)
        f.attrs["g2_dual_sha256"] = Pv.sha256_file(G2D_H5)
        f.attrs["g1_common_sha256"] = Pv.sha256_file(DATA_OUT / "g1_common.hdf5")
        f.attrs["aug_sha256"] = Pv.sha256_file(G2F_AUG)
        f.attrs["extracted_sha256"] = Pv.sha256_file(Config().states_path)
        f.attrs["split"] = json.dumps({"n_val_demos": 2, "split_seed": 42})
        f.attrs["split_manifest_sha256"] = Pv.sha256_bytes(manifest.encode("utf-8"))
        f.attrs["boundary_skipped"] = json.dumps([k for _, _, k in bnd])
        f.attrs["provenance"] = prov
        gd = f.create_group("demos")
        for x in recs:
            g = gd.create_group(x["key"])
            acc = [t for t in x["tries"] if t["ok"]]
            g.attrs.update(instruction=x["text"], start=0, length=x["T"], end=x["T"], untouched=json.dumps(x["eligible"]), eligible=json.dumps(x["eligible"]),
                           n_variants=len(acc), seed=json.dumps(x["seed"]), values=json.dumps(x["values"]))
            for t in acc:
                name = f"{t['joint']}__d{t['draw']}"
                z = np.load(d / "parts" / "variants" / f"{x['key']}__{name}.npz")
                v = g.require_group(t["joint"]).create_group(f"d{t['draw']}")
                v.create_dataset("site_pos", data=z["site_pos"])
                v.create_dataset("fixture_qpos", data=z["fixture_qpos"])
                at = {"generated_key": x["key"], "joint": t["joint"], "joint_index": t["joint_index"], "draw": t["draw"], "value": t["value"],
                      "seed": json.dumps(x["seed"]), "original_mean": t["original_mean"]}
                v.attrs.update(at)
                written[f"{x['key']}/{t['joint']}/d{t['draw']}"] = (z["site_pos"], z["fixture_qpos"], at)
    # 回读
    rb = {"variants": 0, "arrays_equal": 0, "attrs_equal": 0}
    with h5py.File(G2F_H5, "r") as f:
        rb["demo_keys_equal"] = set(f["demos"].keys()) == {x["key"] for x in recs}
        found = []
        f["demos"].visititems(lambda name, obj: found.append(name) if isinstance(obj, h5py.Group) and name.count("/") == 2 else None)
        rb["variant_keys_equal"] = set(found) == set(written)
        for name, (a_, b_, at) in written.items():
            v = f["demos"][name]
            rb["variants"] += 1
            rb["arrays_equal"] += int(p4b_same(v["site_pos"][()], a_) and p4b_same(v["fixture_qpos"][()], b_))
            rb["attrs_equal"] += int(set(v.attrs) == set(at) and all(v.attrs[k_] == at[k_] for k_ in at))
        rb["T_frames"] = all(f["demos"][n]["site_pos"].shape[0] == T_of[tuple(n.split("/")[0].split("__")[:2])] for n in written)
    rb["ok"] = rb["demo_keys_equal"] and rb["variant_keys_equal"] and rb["arrays_equal"] == rb["attrs_equal"] == rb["variants"] == len(written) and rb["T_frames"]
    sha = Pv.sha256_file(G2F_H5)
    # 统计
    texts = (I1, I7, I2)
    tab, part_all = {}, {}
    for t in texts:
        for j_ in JOINTS:
            T_ = [tr for x in recs if x["text"] == t for tr in x["tries"] if tr["joint"] == j_]
            if not T_:
                continue
            acc = [tr for tr in T_ if tr["ok"]]
            prim = {r: sum(tr["primary"] == r for tr in T_) for r in REASONS}
            flg = {r: sum(tr["flags"][r] for tr in T_) for r in REASONS}
            pa = {}
            for tr in T_:
                if not tr["ok"]:
                    for p_ in tr["partners"]:
                        pa[p_] = pa.get(p_, 0) + 1
                        part_all[p_] = part_all.get(p_, 0) + 1
            ext = (-min(tr["value"] for tr in acc) if j_ != "flat_stove_1_button" else max(tr["value"] for tr in acc)) if acc else None
            tab[f"{SHORT[t]}|{j_}"] = {"trials": len(T_), "accepted": len(acc), "primary": prim, "flags": flg, "partners": pa, "max_open_or_angle": ext}
    cov = {}
    for t in texts:
        X = [x for x in recs if x["text"] == t]
        B = [k for _, _, k in bnd if k.startswith(next(s["task"] for s in srcs if s["text"] == t) + "__")]
        cov[SHORT[t]] = {"demos": len(X), "with_variant": sum(any(tr["ok"] for tr in x["tries"]) for x in X), "boundary": len(B)}
    w_all = 108356
    w_cov = sum(T_of[(x["task"], x["demo"])] - 7 for x in recs if any(tr["ok"] for tr in x["tries"]))
    w_bnd = sum(T_of[tuple(k.split("__")[:2])] - 7 for _, _, k in bnd)
    trials = sum(v["trials"] for v in tab.values())
    accepted = sum(v["accepted"] for v in tab.values())
    st = {"trials": trials, "accepted": accepted, "per_instruction_joint": tab, "partners": part_all, "coverage": cov,
          "window_coverage": {"covered": w_cov, "all": w_all, "boundary": w_bnd}, "boundary_skipped": [k for _, _, k in bnd],
          "o_moved_src_unmoved": [], "value_range": {j_: [float(a), float(b)] for j_, a, b in zip(JOINTS, lo, hi)}, "sample_consistency": cons,
          "readback": rb, "sha256": sha, "seconds_parts": sum(p.get("seconds", 0) for p in P)}
    with open(stats_path, "x") as fp:
        json.dump(st, fp, ensure_ascii=False, indent=1, default=float)
    if not rb["ok"]:
        raise SystemExit(f"回读不符（{rb}），停下")
    # A′ 的同一张表（只描述）
    old = json.load(open(str(G2F_AUG).replace(".hdf5", "_stats.json")))["per_instruction_joint"]
    oldmax = {}
    with h5py.File(G2F_AUG, "r") as fa:
        for task in fa:
            for demo in fa[task]:
                for sg in fa[task][demo].values():
                    for v in sg.values():
                        key = (sg.attrs["instruction"], v.attrs["joint"])
                        val = float(v.attrs["value"])
                        cur = oldmax.get(key)
                        oldmax[key] = (min(val, cur) if cur is not None else val) if v.attrs["joint"] != "flat_stove_1_button" else max(val, cur if cur is not None else val)
    fmt = lambda j_, a, n, e: f"{a}/{n}" + ("" if e is None else (f"，最大拉开 {100 * e:.0f} 厘米" if j_ != "flat_stove_1_button" else f"，最大 {e:.2f} 弧度"))
    jz = {"wooden_cabinet_1_top_level": "上层抽屉", "wooden_cabinet_1_middle_level": "中层抽屉", "flat_stove_1_button": "旋钮"}
    L = ["# 示教生成 v2 · G2 设施增强 F\n",
         "设计见 docs/demogen/g2.md（开跑前提交）。只对生成示教做；原始数据的变体继续用 libero_goal_states_aug.hdf5。只生成、核验、报告：不做物体增强 B、不拟合归一化、"
         "不改采样器、不训练；G1 与 g2_dual 不变。只描述，不设新门。\n",
         "## 1. 第一关与结构核对\n"]
    lg = json.load(open(d / "legacy" / "legacy.json"))
    sj = json.load(open(d / "struct.json"))
    L.append(f"- 第一关（旧模式全量等价，`legacy/`）：528 个原始训练片段，跳过 {len(lg['skipped'])} 段（" + "、".join(lg["skipped"]) + f"），{lg['groups']} 组；"
             f"接受 {lg['accepted']}/{lg['trials']}；主拒绝原因 原有支撑接触 {lg['primary']['support_contact']}、新增接触 {lg['primary']['new_contact']}、"
             f"目标谓词 {lg['primary']['goal_predicate']}；与 libero_goal_states_aug.hdf5 的键、形状、dtype、数组、业务属性逐位相同（{lg['compare']['n_items']} 项、"
             f"{lg['compare']['n_datasets']} 个数组），统计与旧的 _stats.json 相同。另用重构后的旧脚本把输出写到暂存目录，与原文件同样逐位相同。")
    L.append("- A′ 的核心搬到 `cerebel/demogen/fixaug.py`，旧脚本改为从这里导入；tests/test_augment_fixtures.py 6 项通过（共享核心上构造的原有支撑接触、新增接触、目标谓词三种拒绝与接收）。")
    L.append(f"- 结构核对：来源 {sj['sources_in_train']} 条都在 {sj['n_train_demos']} 条原始训练示教里，划分清单哈希相同 {sj['split_equal']}；8 个范围端点与 A′ 文件的 value_lo / value_hi "
             f"逐位相同 {sj['range_equal_aug']}；{sj['n_targets']} 条非边界生成示教可抽的关节都恰好是上抽屉、中抽屉、旋钮 {sj['eligible_all_three']}；"
             f"\"O 动了而来源没动\" {len(sj['o_moved_src_unmoved'])} 条；应尝试 " + "、".join(f"{k} {v}" for k, v in sj["attempts"].items()) + f"，合计 {sj['attempts_total']}；"
             f"边界示教 {len(sj['boundary'])} 条 {sj['boundary_windows']} 个窗口；全体共同合格窗口 {sj['all_windows']}。")
    L.append("\n## 2. 接受 / 尝试（按指令 × 关节；括号外是接收数 / 尝试数，附接收的最大拉开量与旋钮最大角度）\n")
    L.append("| 指令 | 上层抽屉 | 中层抽屉 | 旋钮 | 合计 |")
    L.append("|---|---|---|---|---|")
    for t in texts:
        cells = [fmt(j_, tab[f"{SHORT[t]}|{j_}"]["accepted"], tab[f"{SHORT[t]}|{j_}"]["trials"], tab[f"{SHORT[t]}|{j_}"]["max_open_or_angle"]) for j_ in jz]
        a_ = sum(tab[f"{SHORT[t]}|{j_}"]["accepted"] for j_ in jz)
        n_ = sum(tab[f"{SHORT[t]}|{j_}"]["trials"] for j_ in jz)
        L.append(f"| {SHORT[t]} | " + " | ".join(cells) + f" | {a_}/{n_} = {100 * a_ / n_:.1f}% |")
    L.append(f"| 合计 | | | | {accepted}/{trials} = {100 * accepted / trials:.1f}% |")
    L.append("\n**对照：原始数据 A′ 的同一张表**（libero_goal_states_aug_stats.json，只描述）\n")
    L.append("| 指令 | 上层抽屉 | 中层抽屉 | 旋钮 |")
    L.append("|---|---|---|---|")
    for t in texts:
        cells = []
        for j_ in jz:
            o = old.get(f"{t} | {j_}")
            e = oldmax.get((t, j_))
            cells.append("—" if o is None else fmt(j_, o["accepted"], o["trials"], None if e is None else (-e if j_ != "flat_stove_1_button" else e)))
        L.append(f"| {SHORT[t]} | " + " | ".join(cells) + " |")
    L.append("\n## 3. 拒绝原因\n")
    L.append("| 指令 | 关节 | 拒绝 | 主原因（支撑 / 新增接触 / 谓词） | 全部命中（支撑 / 新增接触 / 谓词） | 接触对象 |")
    L.append("|---|---|---|---|---|---|")
    for t in texts:
        for j_ in jz:
            v = tab[f"{SHORT[t]}|{j_}"]
            L.append(f"| {SHORT[t]} | {jz[j_]} | {v['trials'] - v['accepted']} | " + " / ".join(str(v["primary"][r]) for r in REASONS) + " | "
                     + " / ".join(str(v["flags"][r]) for r in REASONS) + " | " + ("、".join(f"{k} {c}" for k, c in sorted(v["partners"].items(), key=lambda kv: -kv[1])) or "—") + " |")
    totp = {r: sum(v["primary"][r] for v in tab.values()) for r in REASONS}
    totf = {r: sum(v["flags"][r] for v in tab.values()) for r in REASONS}
    L.append(f"\n- 合计拒绝 {trials - accepted}：主原因 " + "，".join(f"{REASON_ZH[r]} {totp[r]}" for r in REASONS) + "；全部命中（不互斥）"
             + "，".join(f"{REASON_ZH[r]} {totf[r]}" for r in REASONS) + "；接触对象 " + "、".join(f"{k} {c}" for k, c in sorted(part_all.items(), key=lambda kv: -kv[1])) + "。")
    L.append("\n## 4. 覆盖\n")
    L.append("| 指令 | 非边界生成示教 | 有至少 1 个变体 | 比例 | 边界示教（跳过） |")
    L.append("|---|---|---|---|---|")
    for t in texts:
        c_ = cov[SHORT[t]]
        L.append(f"| {SHORT[t]} | {c_['demos']} | {c_['with_variant']} | {100 * c_['with_variant'] / c_['demos']:.1f}% | {c_['boundary']} |")
    L.append(f"\n- 按窗口加权（分母为全体共同合格 {w_all} 个窗口，按 T − 7）：有变体的示教占 {w_cov} 个窗口 = {100 * w_cov / w_all:.1f}%；"
             f"3 条边界示教 {w_bnd} 个窗口（{100 * w_bnd / w_all:.2f}%）跳过：" + "、".join(k for _, _, k in bnd) + "。")
    L.append(f"- 变体合计 {accepted} 个；每条示教的变体数分布 " + str(np.bincount([sum(tr['ok'] for tr in x['tries']) for x in recs]).tolist()) + "（下标 = 变体数）。")
    L.append("\n## 5. \"O 动了而来源没动\"\n\n- 0 条（预期 0）。")
    L.append("\n## 6. 一致性与成本\n")
    L.append("- 小样本（三条指令各前 2 条非边界生成示教）与全量里同一批键：" + "；".join(f"{c_['key'].split('__', 1)[1]} {'相同' if c_['record'] and c_['variants'] else '**不同**'}"
                                                                         f"（{c_['n_variants']} 个变体）" for c_ in cons) + "。")
    L.append("- 小样本另外确认：边界示教 #2 demo_15 尝试 2 的原片段终态谓词不成立（按规则跳过）；构造的例子（#7 demo_0 尝试 0，目标改成上层抽屉打开、把上层抽屉拉到最开）"
             "目标谓词那一项为真（同时有新增接触，按优先级主原因记成新增接触）。原有支撑接触在小样本与全量里" + ("都没有出现" if totf["support_contact"] == 0 else f"出现 {totf['support_contact']} 次")
             + "；这条路径由共享核心上的单元测试覆盖。")
    L.append(f"- 回读：示教键 {rb['demo_keys_equal']}、变体键 {rb['variant_keys_equal']}，{rb['arrays_equal']}/{rb['variants']} 个变体的数组、{rb['attrs_equal']}/{rb['variants']} 的属性逐位相同；"
             f"变体都是前 T 帧 {rb['T_frames']}。`data/cerebel/demogen/g2_fix.hdf5` 的 SHA-256 `{sha}`。")
    L.append(f"- 成本：全量 16 份的墙钟合计 {st['seconds_parts']:.0f} 秒（并行前）；第一关 {lg['seconds']:.0f} 秒。")
    L.append("\n口径：只描述；不设新门；不进入物体增强。")
    write(d, L, st)


def cmd_g2f(args):
    if args.legacy:
        return g2f_legacy(args)
    if args.struct:
        return g2f_struct(args)
    if args.write:
        return g2f_write(args)
    return g2f_part(args)


# ======================================================================
# G2 物体增强 B（设计见 docs/demogen/g2.md；核心与原物体增强共用 cerebel.demogen.objaug）
# ======================================================================
G2O_DIR = OUT / "g2_obj"
G2O_H5 = DATA_OUT / "g2_obj.hdf5"
G2O_OLD = ROOT / "data/cerebel/libero_goal_states_objaug.hdf5"      # 原始数据的物体变体（只读）
G2O_ARGS = {"per_object": 2, "s2_frac": 0.5, "max_attempts": 10, "tilt_max_deg": 90.0, "fixture_bias": 0.5, "fixture_sigma": 0.05,
            "s2_pos_sigma": 0.01, "s2_tilt_sigma_deg": 10.0, "s2_lift": 0.01, "settle_max": 3000, "seed": 0, "n_val_demos": 2,
            "split_seed": 42}                                       # 旧脚本 scripts/augment_objects.py 的默认参数（顺序同它的 argparse）
G2O_TAG = 3                                                         # 生成模式的随机数标记（F 是 2）


def g2o_ns(drop_lo, drop_hi, out=None, tasks=None):
    """旧脚本的参数表（vars 的键与顺序同旧脚本：默认参数、tasks、out、coverage，再加投放区）。"""
    from argparse import Namespace
    return Namespace(**G2O_ARGS, tasks=tasks, out=out, coverage=None, drop_lo=drop_lo, drop_hi=drop_hi)


def g2o_drop(train):
    """S1 投放区：训练数据里物体出现过的 xy 范围（与旧脚本 main 的算法逐行相同，72 维布局）。"""
    from cerebel.envs.libero.specs import OBJECTS
    allpos = np.concatenate([s["obs"][:, :36].reshape(-1, len(OBJECTS), 9)[:, :, :3].reshape(-1, 3) for s in train])
    return allpos[:, :2].min(0).tolist(), allpos[:, :2].max(0).tolist()


def g2o_slot(aug, states, start, n, end, o, cand, rng, goal, args, reset_warm):
    """一个名额（与旧脚本 main 的内层循环逐行相同）：抽采样方式（名额内不换）→ 最多 max_attempts 次尝试：S2 抽来源（没有来源就放弃这个名额）、
    采样、放稳、逐帧检查，第一个通过的被接收。reset_warm：每次放稳前把约束求解器的热启动 qacc_warmstart 置 0（生成模式；旧模式不复位，与旧文件等价）。
    返回 {"sampler", "tries": [每次尝试的记录], "accepted": None 或 {obj_pos, obj_quat, settled, support, source}}。"""
    from cerebel.demogen.objaug import primary
    smp = "S2" if rng.random() < args.s2_frac else "S1"
    out = {"sampler": smp, "tries": [], "accepted": None}
    for _ in range(args.max_attempts):
        src = None
        if smp == "S2":
            if not cand:
                out["tries"].append({"stage": "sample", "reason": "no_source", "source": ""})
                break
            src = cand[rng.integers(len(cand))]
            pose, why = aug.sample_s2(rng, src, args)
        else:
            pose, why = aug.sample_s1(rng, states[start], o, args)
        tag = src["source"] if src else ""
        if pose is None:
            out["tries"].append({"stage": "sample", "reason": why, "source": tag})
            continue
        if reset_warm:
            aug.scene.physics.mj_data.qacc_warmstart[:] = 0.0
        settled, why, _ = aug.settle(states[start], o, pose, args.settle_max)
        if settled is None:
            out["tries"].append({"stage": "settle", "reason": why, "source": tag, "pose": pose.tolist()})
            continue
        r = aug.check(states, start, n, end, o, settled, goal)
        t = {"stage": "check", "reason": primary(r["flags"]), "source": tag, "pose": pose.tolist(), "settled": settled.tolist(), "flags": r["flags"],
             "partners": r["partners"], "support": r["support"], "support_move": r["support_move"]}
        out["tries"].append(t)
        if not r["ok"]:
            continue
        out["accepted"] = {"obj_pos": r["obj_pos"], "obj_quat": r["obj_quat"], "settled": settled, "support": r["support"], "source": tag}
        break
    return out


def g2o_new_stat():
    from collections import Counter
    return {"slots": 0, "filled": 0, "attempts": 0, "accepted": 0, "reasons": Counter(), "flags": Counter(), "partners": Counter(), "support": Counter()}


def g2o_tally(st, sampler_tries, accepted_support):
    """一个名额的结果计入统计（计数方式与旧脚本 main 相同：每次尝试计 attempts；检查阶段的 flags 全部累加，拒绝时计主原因与接触对象；
    采样、放稳阶段的失败计原因；接收时计支撑集（设施级）。"""
    st["slots"] += 1
    for t in sampler_tries:
        st["attempts"] += 1
        if t["stage"] == "check":
            for reason, hit in t["flags"].items():
                st["flags"][reason] += hit
            if t["reason"] is not None:
                st["reasons"][t["reason"]] += 1
                for p in t["partners"]:
                    st["partners"][p] += 1
        else:
            st["reasons"][t["reason"]] += 1
    if accepted_support is not None:
        st["accepted"] += 1
        st["filled"] += 1
        st["support"]["+".join(sorted({x.split(":")[0] for x in accepted_support}))] += 1


def g2o_stats_json(stats):
    """旧脚本 _stats.json 里的 by_sampler_object 与 per_instruction（同样的汇总方式）。"""
    from collections import Counter, defaultdict
    by_so = defaultdict(lambda: {"slots": 0, "filled": 0, "attempts": 0, "accepted": 0, "reasons": Counter(), "support": Counter()})
    for (text, o, smp), st in stats.items():
        b = by_so[(smp, o)]
        for key in ("slots", "filled", "attempts", "accepted"):
            b[key] += st[key]
        b["reasons"].update(st["reasons"])
        b["support"].update(st["support"])
    conv = lambda d: {k: (dict(v) if isinstance(v, Counter) else v) for k, v in d.items()}
    return ({f"{s}|{o}": conv(b) for (s, o), b in by_so.items()},
            {f"{t}|{o}|{s}": conv(st) for (t, o, s), st in stats.items()})


def g2o_legacy(cli):
    """第一关（旧模式）：按 scripts/augment_objects.py main 的遍历顺序与随机数（每个名额 default_rng([seed, 任务, 示教号, 起点, 物体下标, 名额])，
    热启动不复位）重跑全部原始训练片段，写到 runs/demogen/g2_obj/legacy/，再与 libero_goal_states_objaug.hdf5 及其 _stats.json 逐位比较。
    --outdir、--tasks 只给暂存目录里的冒烟用（只比较这些任务的组）。"""
    import time
    from collections import defaultdict
    import h5py
    from cerebel.config import Config
    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.demogen.objaug import RAW_DIR, ObjectAugmenter, collect_sources, segment_end, tilt_deg
    from cerebel.envs.libero import OBJECTS, LiberoGoalScene, instruction_specs, task_id_by_name
    from cerebel.evaluation.diagnostics import unmoved_objects
    d = Path(cli.outdir) if cli.outdir else G2O_DIR / "legacy"
    if d.exists():
        raise SystemExit(f"{d} 已存在，不覆盖")
    d.mkdir(parents=True)
    out_path = d / "libero_goal_states_objaug_legacy.hdf5"
    stats_path = d / "libero_goal_states_objaug_legacy_stats.json"
    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, 2, 42)
    goal_of = {s["text"]: s["goal"] for s in instruction_specs()}
    unmoved = unmoved_objects(cfg, 2, 42)
    drop_lo, drop_hi = g2o_drop(train)
    args = g2o_ns(drop_lo, drop_hi, out=str(out_path), tasks=cli.tasks)
    t0 = time.time()
    sources, src_skipped = collect_sources(train, instructions, args)
    (d / "sources.json").write_text(json.dumps({"sources": sources, "skipped": {f"{o}|{w}": c for (o, w), c in src_skipped.items()}}, ensure_ascii=False))
    work = [s for s in train if not args.tasks or s["task"] in set(args.tasks.split(","))]
    by_task = defaultdict(list)
    for s in work:
        by_task[s["task"]].append(s)
    tasks_all = sorted({s["task"] for s in segments})
    stats = defaultdict(g2o_new_stat)
    skipped, n_variants = [], []
    with h5py.File(out_path, "x") as out:
        out.attrs.update(source=cfg.states_path, n_val_demos=args.n_val_demos, split_seed=args.split_seed,
                         args=json.dumps(vars(args)), objects=json.dumps(OBJECTS), created=time.strftime("%Y-%m-%d %H:%M:%S"))
        for task, segs in by_task.items():
            aug = ObjectAugmenter(LiberoGoalScene(task_id_by_name(task)))
            with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
                for s in sorted(segs, key=lambda s: (int(s["demo"].split("_")[1]), s["start"])):
                    dr = raw["data"][s["demo"]]
                    aug.scene.use_demo_fixtures(dr.attrs["model_file"])
                    states = dr["states"][()]
                    text, start, n = instructions[s["instr"]], s["start"], len(s["action"])
                    end = segment_end(start, n, len(states))
                    if not aug.goal_ok(states, start, end, goal_of[text]):
                        skipped.append(f"{task}/{s['demo']}@{start}")
                        continue
                    targets = [v["object"] for v in unmoved[text].values()]
                    g = out.require_group(f"{task}/{s['demo']}").create_group(f"s{start}")
                    g.attrs.update(instruction=text, start=start, length=n, end=end, non_target=json.dumps(targets))
                    k = 0
                    for o in targets:
                        cand = [x for x in sources.get(o, []) if x["instruction"] != text]
                        for slot in range(args.per_object):
                            rng = np.random.default_rng([args.seed, tasks_all.index(task), int(s["demo"].split("_")[1]), start, OBJECTS.index(o), slot])
                            res = g2o_slot(aug, states, start, n, end, o, cand, rng, goal_of[text], args, reset_warm=False)
                            acc = res["accepted"]
                            g2o_tally(stats[(text, o, res["sampler"])], res["tries"], None if acc is None else acc["support"])
                            if acc is None:
                                continue
                            oi = OBJECTS.index(o)
                            v = g.create_group(f"v{k}")
                            v.create_dataset("obj_pos", data=acc["obj_pos"])
                            v.create_dataset("obj_quat", data=acc["obj_quat"])
                            v.attrs.update(object=o, object_index=oi, sampler=res["sampler"], support=json.dumps(acc["support"]),
                                           source=acc["source"], settled_pose=acc["settled"],
                                           height=float(acc["obj_pos"][0, oi, 2]), tilt_deg=tilt_deg(acc["obj_quat"][0, oi]))
                            k += 1
                    g.attrs["n_variants"] = k
                    n_variants.append(k)
            aug.scene.close()
            print(f"  [旧模式] {task}：{len(segs)} 个片段，累计 {time.time() - t0:.0f} 秒", flush=True)
    nv = np.array(n_variants)
    by_so, per_instr = g2o_stats_json(stats)
    st = {"args": vars(args), "skipped": skipped, "variants_per_segment": np.bincount(nv).tolist(), "total_variants": int(nv.sum()),
          "seconds": round(time.time() - t0), "non_target": {t: [v["object"] for v in unmoved[t].values()] for t in instructions},
          "sources": {o: len(v) for o, v in sources.items()}, "source_skipped": {f"{o}|{w}": c for (o, w), c in src_skipped.items()},
          "by_sampler_object": by_so, "per_instruction": per_instr}
    with open(stats_path, "x") as fp:
        json.dump(st, fp, ensure_ascii=False, indent=1)
    cmp = g2o_compare(out_path, G2O_OLD, tasks=set(by_task) if args.tasks else None)
    res = {"compare": cmp, "seconds": time.time() - t0, "tasks": args.tasks}
    if not args.tasks:
        old = json.load(open(str(G2O_OLD).replace(".hdf5", "_stats.json")))
        keys = ("skipped", "variants_per_segment", "total_variants", "non_target", "sources", "source_skipped", "by_sampler_object", "per_instruction")
        new = json.loads(json.dumps(st))
        res["stats_equal_old"] = {k: new[k] == old[k] for k in keys}
        so = lambda smp, k: sum(v[k] for key, v in by_so.items() if key.startswith(smp + "|"))
        res["summary"] = {"skipped": skipped, "groups": cmp["groups_new"], "variants": int(nv.sum()),
                          "S1": {k: so("S1", k) for k in ("filled", "slots", "attempts")}, "S2": {k: so("S2", k) for k in ("filled", "slots", "attempts")}}
        res["ok"] = cmp["ok"] and all(res["stats_equal_old"].values()) and res["summary"] == {
            "skipped": ["put_the_wine_bottle_on_top_of_the_cabinet/demo_22@0", "put_the_bowl_on_the_plate/demo_49@0"], "groups": 526, "variants": 2652,
            "S1": {"filled": 1349, "slots": 1351, "attempts": 2511}, "S2": {"filled": 1303, "slots": 1329, "attempts": 2551}}
    else:
        res["ok"] = cmp["ok"]
    (d / "legacy.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "compare"} | {"compare": {k: v for k, v in cmp.items() if k != "diff"}}, ensure_ascii=False, default=float))
    if not res["ok"]:
        raise SystemExit(f"旧模式与 libero_goal_states_objaug.hdf5 不同（{cmp.get('diff', [])[:5]}），停下")


def g2o_compare(a_path, b_path, tasks=None):
    """两个物体变体文件逐位比较：键、形状、dtype、数组、业务属性（文件的划分、物体表与参数表——参数表去掉输出路径；片段组与变体的全部属性）。
    不比生成时间（created）与输出路径。tasks 给定时只比较这些任务下的项（冒烟用）。"""
    import h5py
    diff = []
    eq = lambda x, y: (np.array_equal(np.asarray(x), np.asarray(y)) and np.asarray(x).dtype == np.asarray(y).dtype) \
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray) else x == y
    n_groups, n_var = [0, 0], [0, 0]
    with h5py.File(a_path, "r") as A, h5py.File(b_path, "r") as B:
        for k in ("source", "n_val_demos", "split_seed", "objects"):
            if not eq(A.attrs[k], B.attrs[k]):
                diff.append(f"file.attrs:{k}")
        aa, ba = json.loads(A.attrs["args"]), json.loads(B.attrs["args"])
        for x in (aa, ba):
            x.pop("out", None)
            x.pop("tasks", None)
        if aa != ba:
            diff.append("file.attrs:args")
        if set(A.attrs) != set(B.attrs):
            diff.append("file.attrs:keys")
        items = {}
        for F_, tag in ((A, 0), (B, 1)):
            def visit(name, obj, tag=tag):
                if tasks is None or name.split("/")[0] in tasks:
                    items.setdefault(name, [None, None])[tag] = obj
            F_.visititems(visit)
        n_arr = 0
        for name, (x, y) in items.items():
            if x is None or y is None:
                diff.append(f"only_in_{'new' if y is None else 'old'}:{name}")
                continue
            if isinstance(x, h5py.Dataset):
                n_arr += 1
                if not (x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x[()], y[()]) and x[()].tobytes() == y[()].tobytes()):
                    diff.append(f"data:{name}")
            if set(x.attrs) != set(y.attrs) or any(not eq(x.attrs[k], y.attrs[k]) for k in x.attrs):
                diff.append(f"attrs:{name}")
            for z, c in ((x, 0), (y, 1)):
                if isinstance(z, h5py.Group) and name.count("/") == 2:
                    n_groups[c] += 1
                if isinstance(z, h5py.Group) and name.count("/") == 3:
                    n_var[c] += 1
    return {"ok": not diff, "diff": diff, "n_items": len(items), "n_datasets": n_arr, "groups_new": n_groups[0], "groups_old": n_groups[1],
            "variants_new": n_var[0], "variants_old": n_var[1]}


def g2o_read_all(aug, flats):
    """O 的每一帧（[0, T]，含 s_T）设状态后读出的 4 个物体位置 [T+1,4,3] 与朝向 [T+1,4,4] xyzw（不换物体）。"""
    P, Q = [], []
    for t in range(len(flats)):
        aug._set(flats[t])
        p, q = aug.read_objects()
        P.append(p)
        Q.append(q)
    return np.stack(P), np.stack(Q)


def g2o_disp(P, o):
    """物体 o 在 O 的 [0, T] 里相对第 0 帧的位移（米）→ (最大值, 第一次 ≥ 1 厘米的步或 None, 第一次 ≥ 1 毫米的步或 None)。"""
    from cerebel.envs.libero.specs import OBJECTS
    from cerebel.evaluation.diagnostics import OBJ_UNMOVED_TOL
    oi = OBJECTS.index(o)
    dev = np.linalg.norm(P[:, oi] - P[0, oi], axis=-1)
    first = lambda tol: int(np.argmax(dev >= tol)) if (dev >= tol).any() else None
    return float(dev.max()), first(OBJ_UNMOVED_TOL), first(1e-3)


def g2o_struct(cli):
    """步 3：结构预期（只读）→ runs/demogen/g2_obj/struct.json、sources.json（S2 终态池，供生成模式读）。"""
    import time
    import h5py
    from cerebel.demogen.objaug import ObjectAugmenter, collect_sources
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs, task_id_by_name
    from cerebel.evaluation.diagnostics import unmoved_objects
    path, spath = G2O_DIR / "struct.json", G2O_DIR / "sources.json"
    if path.exists() or spath.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    if not json.load(open(G2O_DIR / "legacy" / "legacy.json"))["ok"]:
        raise SystemExit("第一关没有通过，停下")
    t0 = time.time()
    train, _, instructions, cfg = train_split()
    old = json.load(open(str(G2O_OLD).replace(".hdf5", "_stats.json")))
    unmoved = unmoved_objects(cfg, 2, 42)
    nt = {t: [v["object"] for v in unmoved[t].values()] for t in instructions}
    drop_lo, drop_hi = g2o_drop(train)
    bits = lambda v: np.asarray(v, dtype=np.float64).tobytes()
    drop_equal = drop_lo == old["args"]["drop_lo"] and drop_hi == old["args"]["drop_hi"] and bits(drop_lo) == bits(old["args"]["drop_lo"]) \
        and bits(drop_hi) == bits(old["args"]["drop_hi"])
    args = g2o_ns(drop_lo, drop_hi)
    sources, src_skipped = collect_sources(train, instructions, args)
    sk = {f"{o}|{w}": c for (o, w), c in src_skipped.items()}
    leg = json.load(open(G2O_DIR / "legacy" / "sources.json"))
    src_json = json.loads(json.dumps(sources))
    with open(spath, "x") as fp:
        json.dump({"sources": sources, "skipped": sk}, fp, ensure_ascii=False)
    srcs = g1_sources()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    targets, bnd = g2f_targets()
    bset = {k for _, _, k in bnd}
    dual = h5py.File(G2D_H5, "r")
    per, scene, cur, cur_src = {}, None, None, None
    for i, j, key in sorted(targets + bnd):
        s = srcs[i]
        if s["task"] != cur:
            if scene is not None:
                scene.close()
            scene, cur, cur_src = LiberoGoalScene(task_id_by_name(s["task"])), s["task"], None
            aug = ObjectAugmenter(scene)
        if cur_src != i:
            _, mf = source_raw(s["task"], s["demo"])
            scene.use_demo_fixtures(mf)
            cur_src = i
        flats = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")["flats"]
        g = dual["demos"][key]
        T = int(g.attrs["T"])
        P, Q = g2o_read_all(aug, flats)
        deq = bool(len(flats) == T + 1 and T == s["T"] and p4b_same(P[:T], g["obj_pos"][()]) and p4b_same(Q[:T], g["obj_quat"][()])
                   and p4b_same(P[T:], g["final/obj_pos"][()]) and p4b_same(Q[T:], g["final/obj_quat"][()]))
        disp = {o: g2o_disp(P, o) for o in nt[s["text"]]}
        per[key] = {"i": i, "j": j, "text": s["text"], "T": T, "boundary": key in bset, "dual_equal": deq, "goal_ok": bool(aug.goal_ok(flats, 0, T, goal_of[s["text"]])),
                    "disp": {o: {"max": v[0], "first_1cm": v[1], "first_1mm": v[2]} for o, v in disp.items()}}
    if scene is not None:
        scene.close()
    dual.close()
    nb = [v for v in per.values() if not v["boundary"]]
    omoved = [{"key": k, "object": o, "max": x["max"], "first_step": x["first_1cm"]} for k, v in per.items() if not v["boundary"]
              for o, x in v["disp"].items() if x["max"] >= 0.01]
    slots = {SHORT[t]: sum(2 * sum(x["max"] < 0.01 for x in v["disp"].values()) for v in nb if v["text"] == t) for t in (I1, I7, I2)}
    disp_tab = {}
    for t in (I1, I7, I2):
        for o in nt[t]:
            for scope, rows in (("non_boundary", nb), ("all_1122", list(per.values()))):
                xs = [v["disp"][o]["max"] for v in rows if v["text"] == t]
                disp_tab[f"{SHORT[t]}|{o}|{scope}"] = {"n": len(xs), "max_mm": 1000 * max(xs), "ge_1mm": sum(x >= 1e-3 for x in xs), "ge_1cm": sum(x >= 0.01 for x in xs)}
    near9 = sorted(([k, o, 1000 * x["max"]] for k, v in per.items() for o, x in v["disp"].items() if x["max"] >= 0.008), key=lambda r: -r[2])
    win = {k: v["T"] - 7 for k, v in per.items()}
    res = {"non_target": nt, "non_target_equal": nt == old["non_target"], "drop_lo": drop_lo, "drop_hi": drop_hi, "drop_equal": drop_equal,
           "sources": {o: len(v) for o, v in sources.items()}, "source_skipped": sk, "source_skipped_equal": sk == old["source_skipped"],
           "sources_equal_old_counts": {o: len(v) for o, v in sources.items()} == old["sources"], "source_order_equal_legacy": src_json == leg["sources"]
           and sk == leg["skipped"], "n_demos": len(per), "n_targets": len(targets), "dual_equal": sum(v["dual_equal"] for v in nb),
           "goal_false": sorted(k for k, v in per.items() if not v["goal_ok"]), "o_moved": omoved, "slots": slots, "slots_total": sum(slots.values()),
           "boundary": sorted(bset), "boundary_windows": sum(win[k] for k in bset), "all_windows": sum(win.values()), "disp": disp_tab, "near_9mm": near9,
           "seconds": time.time() - t0}
    exp = {"non_target_equal": True, "drop_equal": True, "sources": {"akita_black_bowl_1": 153, "cream_cheese_1": 48, "wine_bottle_1": 99, "plate_1": 49},
           "source_skipped_equal": True, "source_order_equal_legacy": True, "dual_equal": 1119, "goal_false": sorted(bset), "o_moved": 0,
           "slots": {"#1": 1504, "#7": 1416, "#2": 2334}, "slots_total": 5254, "boundary_windows": 325, "all_windows": 108356,
           "nt3": {I1: ["wine_bottle_1", "plate_1"], I7: ["wine_bottle_1", "plate_1"], I2: ["akita_black_bowl_1", "cream_cheese_1", "plate_1"]}}
    got = {k: res[k] for k in exp if k not in ("o_moved", "nt3")} | {"o_moved": len(omoved), "nt3": {t: nt[t] for t in (I1, I7, I2)}}
    res["expect"], res["ok"] = exp, got == exp
    res["per_demo"] = per
    with open(path, "x") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_demo", "disp", "near_9mm")}, ensure_ascii=False, default=float))
    if not res["ok"]:
        raise SystemExit(f"结构预期不符（{ {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]} }），停下")


def g2o_demo(aug, key, i, j, s, flats, nontarget, sources, args, goal, dg, only=None):
    """生成模式的一条示教：与 g2_dual 的一致性 → 原片段起止谓词 → 非目标物体在 O 上没动过 → 每个（物体, 名额）按名额的随机数跑 g2o_slot
    （热启动每次放稳前置 0）。only = {(物体, 名额)} 时只跑这些名额（与历史无关的检查用）。→ (记录, {变体名: (obj_pos, obj_quat)})。"""
    from cerebel.demogen.objaug import tilt_deg
    from cerebel.envs.libero.specs import OBJECTS
    T = dg["T"]
    rec = {"key": key, "i": i, "j": j, "task": s["task"], "demo": s["demo"], "text": s["text"], "T": T}
    P, Q = g2o_read_all(aug, flats)
    rec["dual_equal"] = bool(len(flats) == T + 1 and T == s["T"] and p4b_same(P[:T], dg["obj_pos"]) and p4b_same(Q[:T], dg["obj_quat"])
                             and p4b_same(P[T:], dg["final_obj_pos"]) and p4b_same(Q[T:], dg["final_obj_quat"]))
    rec["goal_ok"] = bool(aug.goal_ok(flats, 0, T, goal))
    elig, omoved = [], []
    for o in nontarget:
        mx, f1, _ = g2o_disp(P, o)
        if f1 is not None:
            omoved.append({"object": o, "max": mx, "first_step": f1})
        else:
            elig.append(o)
    rec.update(non_target=list(nontarget), eligible=elig, o_moved=omoved, slots=[])
    var = {}
    if not rec["goal_ok"]:
        return rec, var
    for o in elig:
        m = OBJECTS.index(o)
        cand = [x for x in sources.get(o, []) if x["instruction"] != s["text"]]
        for sl in range(args.per_object):
            if only is not None and (o, sl) not in only:
                continue
            seed = [2026, G2O_TAG, int(i), int(j), m, sl]
            res = g2o_slot(aug, flats, 0, T, T, o, cand, np.random.default_rng(seed), goal, args, reset_warm=True)
            r = {"object": o, "object_index": m, "slot": sl, "seed": seed, "sampler": res["sampler"], "tries": res["tries"], "accepted": res["accepted"] is not None}
            a = res["accepted"]
            if a is not None:
                r.update(support=a["support"], source=a["source"], settled_pose=a["settled"].tolist(), height=float(a["obj_pos"][0, m, 2]),
                         tilt_deg=tilt_deg(a["obj_quat"][0, m]))
                var[f"{o}__s{sl}"] = (a["obj_pos"], a["obj_quat"])
            rec["slots"].append(r)
    return rec, var


def g2o_ctx():
    """生成模式共用的输入：结构核对过的 struct.json（投放区、非目标清单）与 sources.json（S2 终态池）。"""
    st = json.load(open(G2O_DIR / "struct.json"))
    if not st["ok"]:
        raise SystemExit("结构预期（步 3）没有通过，不跑生成模式")
    src = json.load(open(G2O_DIR / "sources.json"))["sources"]
    return st, src, g2o_ns(st["drop_lo"], st["drop_hi"])


class G2OScenes:
    """按任务建场景、按来源恢复设施摆放（与 g2f_part 相同）；fresh=True 时每次都新建场景（与历史无关的检查用）。"""

    def __init__(self):
        self.scene, self.task, self.src = None, None, None

    def get(self, s, i, fresh=False):
        from cerebel.demogen.objaug import ObjectAugmenter
        from cerebel.envs.libero import LiberoGoalScene, task_id_by_name
        if fresh or s["task"] != self.task:
            self.close()
            self.scene, self.task, self.src = LiberoGoalScene(task_id_by_name(s["task"])), s["task"], None
            self.aug = ObjectAugmenter(self.scene)
        if self.src != i:
            _, mf = source_raw(s["task"], s["demo"])
            self.scene.use_demo_fixtures(mf)
            self.src = i
        return self.aug

    def close(self):
        if self.scene is not None:
            self.scene.close()
        self.scene, self.task, self.src = None, None, None


def g2o_dual(dual, key):
    g = dual["demos"][key]
    return {"T": int(g.attrs["T"]), "obj_pos": g["obj_pos"][()], "obj_quat": g["obj_quat"][()], "final_obj_pos": g["final/obj_pos"][()],
            "final_obj_quat": g["final/obj_quat"][()], "eef_pos": g["eef_pos"][()]}


def g2o_same(a, b):
    """两次运行的结果逐位相同：记录（JSON 往返后）与变体数组。a、b = (记录, 变体)。"""
    ra, rb = json.loads(json.dumps(a[0], default=float)), json.loads(json.dumps(b[0], default=float))
    return ra == rb and set(a[1]) == set(b[1]) and all(p4b_same(a[1][k][0], b[1][k][0]) and p4b_same(a[1][k][1], b[1][k][1]) for k in a[1])


def g2o_part(cli):
    """生成模式（步 4 的小样本用 --sample，步 5 的全量按来源分份）：结果写到 runs/demogen/g2_obj/{sample,parts}/，被接收的变体存成 npz。"""
    import time
    import h5py
    from cerebel.envs.libero import instruction_specs
    st, sources, args = g2o_ctx()
    sub = "sample" if cli.sample else "parts"
    root = G2O_DIR / sub
    path = root / (f"part{cli.part}of{cli.nparts}.json" if not cli.sample else "sample.json")
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    (root / "variants").mkdir(parents=True, exist_ok=True)
    srcs = g1_sources()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    targets, bnd = g2f_targets()
    if cli.sample:                                                  # 与 F 相同的 6 条：三条指令各取前 2 条（按来源序号、尝试号）
        mine = []
        for t in (I1, I7, I2):
            mine += [x for x in targets if srcs[x[0]]["text"] == t][:2]
    else:
        idx = sorted({i for i, _, _ in targets})
        part_src = {i for k_, i in enumerate(idx) if k_ * cli.nparts // len(idx) == cli.part}
        mine = [x for x in targets if x[0] in part_src]
    dual = h5py.File(G2D_H5, "r")
    sc = G2OScenes()
    out, t0, runs = {"demos": [], "seconds_per_demo": {}}, time.perf_counter(), {}
    for i, j, key in mine:
        s = srcs[i]
        aug = sc.get(s, i)
        flats = np.load(G1_DIR / "npz" / "common" / f"{key}.npz")["flats"]
        t1 = time.perf_counter()
        rec, var = g2o_demo(aug, key, i, j, s, flats, st["non_target"][s["text"]], sources, args, goal_of[s["text"]], g2o_dual(dual, key))
        out["seconds_per_demo"][key] = time.perf_counter() - t1
        runs[key] = (rec, var)
        for name, (a_, b_) in var.items():
            np.savez_compressed(root / "variants" / f"{key}__{name}.npz", obj_pos=a_, obj_quat=b_)
        out["demos"].append(rec)
        if not rec["dual_equal"] or not rec["goal_ok"] or rec["o_moved"]:
            path.write_text(json.dumps({**out, "stopped": True}, ensure_ascii=False, default=float))
            raise SystemExit(f"{key}：与 g2_dual 不一致、原片段起止谓词异常，或非目标物体在 O 上动了（{rec['dual_equal']}、{rec['goal_ok']}、{rec['o_moved']}），停下")
        print(f"  [B {key}] 名额 {len(rec['slots'])}，填入 {sum(x['accepted'] for x in rec['slots'])}，尝试 {sum(len(x['tries']) for x in rec['slots'])}，"
              f"{out['seconds_per_demo'][key]:.0f} 秒", flush=True)
    sc.close()
    if cli.sample:
        out["extra"] = g2o_sample_extra(mine, runs, bnd, srcs, goal_of, st, sources, args, dual)
    dual.close()
    out["seconds"] = time.perf_counter() - t0
    path.write_text(json.dumps(out, ensure_ascii=False, default=float))
    print(f"写入 {path}（{len(out['demos'])} 条，{out['seconds']:.0f} 秒）")
    if cli.sample and not out["extra"]["history"]["ok"]:
        raise SystemExit(f"与历史无关的检查不通过（{out['extra']['history']}），停下")


def g2o_sample_extra(mine, runs, bnd, srcs, goal_of, st, sources, args, dual):
    """步 4 的附加检查：与历史无关（倒序重跑、每条新建场景单独跑、前一个名额换种子使尝试次数不同）；边界示教；拒绝路径（自然出现的计数 + 构造）。"""
    load = lambda key: np.load(G1_DIR / "npz" / "common" / f"{key}.npz")["flats"]
    run = lambda aug, i, j, key, only=None: g2o_demo(aug, key, i, j, srcs[i], load(key), st["non_target"][srcs[i]["text"]], sources, args,
                                                    goal_of[srcs[i]["text"]], g2o_dual(dual, key), only=only)
    hist = {"reverse": {}, "solo": {}}
    sc = G2OScenes()
    for i, j, key in mine[::-1]:                                    # (a1) 倒序：每条的前序换成别的示教
        hist["reverse"][key] = g2o_same(run(sc.get(srcs[i], i), i, j, key), runs[key])
    for i, j, key in mine:                                          # (a2) 每条新建场景单独跑
        hist["solo"][key] = g2o_same(run(sc.get(srcs[i], i, fresh=True), i, j, key), runs[key])
    # (b) 前一个名额的尝试次数不同：找第一个有第二个名额的（示教, 物体），名额 0 换种子重抽，直到尝试次数与原来不同
    slot_b = None
    for i, j, key in mine:
        rec = runs[key][0]
        for r0 in rec["slots"]:
            if r0["slot"] != 0 or not any(r1["object"] == r0["object"] and r1["slot"] == 1 for r1 in rec["slots"]):
                continue
            o, m = r0["object"], r0["object_index"]
            s = srcs[i]
            flats, T, goal = load(key), rec["T"], goal_of[s["text"]]
            cand = [x for x in sources.get(o, []) if x["instruction"] != s["text"]]
            alone = run(sc.get(s, i, fresh=True), i, j, key, only={(o, 1)})
            aug = sc.get(s, i, fresh=True)
            for k in range(1, 50):
                alt = g2o_slot(aug, flats, 0, T, T, o, cand, np.random.default_rng([2026, G2O_TAG, int(i), int(j), m, 0, k]), goal, args, reset_warm=True)
                if len(alt["tries"]) != len(r0["tries"]):
                    break
            after = run(aug, i, j, key, only={(o, 1)})
            full = ([x for x in rec["slots"] if x["object"] == o and x["slot"] == 1], {n: v for n, v in runs[key][1].items() if n == f"{o}__s1"})
            pick = lambda x: ([y for y in x[0]["slots"] if y["object"] == o and y["slot"] == 1], {n: v for n, v in x[1].items() if n == f"{o}__s1"})
            slot_b = {"key": key, "object": o, "slot0_tries": len(r0["tries"]), "alt_seed_extra": k, "alt_tries": len(alt["tries"]),
                      "alone_vs_full": g2o_same(pick(alone), full), "after_alt_vs_full": g2o_same(pick(after), full)}
            break
        if slot_b:
            break
    sc.close()
    hist["slot"] = slot_b
    hist["ok"] = all(hist["reverse"].values()) and all(hist["solo"].values()) and slot_b is not None and slot_b["alt_tries"] != slot_b["slot0_tries"] \
        and slot_b["alone_vs_full"] and slot_b["after_alt_vs_full"]
    print(json.dumps({"history": hist}, ensure_ascii=False), flush=True)
    # 边界示教：原片段起止谓词不成立 → 跳过
    i, j, key = bnd[0]
    rec_b, var_b = run(sc.get(srcs[i], i, fresh=True), i, j, key)
    sc.close()
    boundary = {"key": key, "goal_ok": rec_b["goal_ok"], "slots": len(rec_b["slots"]), "variants": len(var_b), "expect": "goal_ok 为假、没有名额"}
    # 自然出现的拒绝路径
    nat = {}
    for rec, _ in runs.values():
        for r in rec["slots"]:
            for t in r["tries"]:
                if t["reason"] is not None:
                    nat[t["reason"]] = nat.get(t["reason"], 0) + 1
                for f_, hit in t.get("flags", {}).items():
                    if hit:
                        nat[f"flag:{f_}"] = nat.get(f"flag:{f_}", 0) + 1
    cons = g2o_construct(mine, srcs, goal_of, st, sources, args, dual, load)
    return {"history": hist, "boundary": boundary, "natural": nat, "constructed": cons}


def g2o_construct(mine, srcs, goal_of, st, sources, args, dual, load):
    """在生成示教上构造拒绝路径（放稳阶段的失败走 sample_s1 / settle / g2o_slot，逐帧检查的五种主原因走 check）。每项记预期与实际。"""
    from argparse import Namespace
    from cerebel.demogen.objaug import xyzw_to_wxyz
    from cerebel.envs.libero.specs import OBJECTS
    out = []
    sc = G2OScenes()
    iA, jA, kA = next(x for x in mine if srcs[x[0]]["text"] == I1)
    iB, jB, kB = next(x for x in mine if srcs[x[0]]["text"] == I2)
    sA, sB = srcs[iA], srcs[iB]
    fA, fB = load(kA), load(kB)
    dA, dB = g2o_dual(dual, kA), g2o_dual(dual, kB)
    TA, TB = dA["T"], dB["T"]
    gA, gB = goal_of[sA["text"]], goal_of[sB["text"]]
    a2 = lambda **kw: Namespace(**{**vars(args), **kw})
    orig = lambda d, t, o: np.concatenate([d["obj_pos"][t, OBJECTS.index(o)], xyzw_to_wxyz(d["obj_quat"][t, OBJECTS.index(o)])])
    rec = lambda case, key, o, expect, got, extra=None: out.append({"case": case, "key": key, "object": o, "expect": expect, "got": got,
                                                                     "ok": got == expect if not isinstance(expect, list) else got in expect, **(extra or {})})
    aug = sc.get(sA, iA, fresh=True)
    W = aug.scene.physics.mj_data
    o = "wine_bottle_1"
    # 无可用终态：来源列表为空、强制 S2
    r = g2o_slot(aug, fA, 0, TA, TA, o, [], np.random.default_rng(0), gA, a2(s2_frac=1.0), reset_warm=True)
    rec("无可用终态（来源列表为空）", kA, o, "no_source", r["tries"][0]["reason"], {"tries": len(r["tries"]), "accepted": r["accepted"] is not None})
    # 设施附近抽不到投放区内的点：设施附近、σ = 100 米
    _, why = aug.sample_s1(np.random.default_rng(0), fA[0], o, a2(fixture_bias=1.0, fixture_sigma=100.0))
    rec("设施附近抽不到投放区内的点（σ 100 米）", kA, o, "out_of_region", why)
    # 射线未命中：投放区移到场景外
    _, why = aug.sample_s1(np.random.default_rng(0), fA[0], o, a2(fixture_bias=0.0, drop_lo=[50.0, 50.0], drop_hi=[50.0, 50.0]))
    rec("射线未命中（投放点 (50, 50) 米）", kA, o, "ray_miss", why)
    # 射线落在机械臂上：投放点取第 0 帧的末端正下方
    e0 = dA["eef_pos"][0]
    _, why = aug.sample_s1(np.random.default_rng(0), fA[0], o, a2(fixture_bias=0.0, drop_lo=e0[:2].tolist(), drop_hi=e0[:2].tolist()))
    rec("射线落在机械臂上（投放点 = 第 0 帧末端的 xy）", kA, o, "ray_robot", why)
    # 一个正常的 S1 姿态（供下面几项）
    pose = None
    for k in range(50):
        pose, _ = aug.sample_s1(np.random.default_rng([11, k]), fA[0], o, args)
        if pose is not None:
            break
    # 放不稳：放稳步数上限 100（至少 100 步才能判静止）
    W.qacc_warmstart[:] = 0.0
    _, why, _ = aug.settle(fA[0], o, pose, 100)
    rec("放不稳（settle_max = 100）", kA, o, "not_settled", why)
    # 放稳时发散：深埋进设施 / 桌面，找第一个发散的
    got, where = None, None
    cands = [(name, np.concatenate([np.array(aug.sim.data.body_xpos[r_]), pose[3:]])) for name, r_ in aug.fixture_root.items()]
    cands += [(f"原位下沉 {dz} 米", orig(dA, 0, o) - np.array([0, 0, dz, 0, 0, 0, 0])) for dz in (0.05, 0.1, 0.2)]
    for name, p in cands:
        aug._set(fA[0])
        W.qacc_warmstart[:] = 0.0
        _, why, _ = aug.settle(fA[0], o, p, args.settle_max)
        if why == "unstable":
            got, where = why, name
            break
    rec("放稳时发散（姿态深埋进设施或桌面）", kA, o, "unstable", got, {"where": where})
    # 掉下桌面：投放在桌子外面
    W.qacc_warmstart[:] = 0.0
    _, why, _ = aug.settle(fA[0], o, np.concatenate([[0.0, 1.5, 1.0], pose[3:]]), args.settle_max)
    rec("掉下桌面（xy = (0, 1.5) 米，高 1 米）", kA, o, ["fell_off"], why)
    # 无支撑：暂时关掉重力，姿态抬高 30 厘米
    grav = aug.scene.physics.mj_model.opt.gravity.copy()
    aug.scene.physics.mj_model.opt.gravity[:] = 0.0
    W.qacc_warmstart[:] = 0.0
    _, why, _ = aug.settle(fA[0], o, pose + np.array([0, 0, 0.3, 0, 0, 0, 0]), args.settle_max)
    aug.scene.physics.mj_model.opt.gravity[:] = grav
    rec("无支撑（暂时关掉重力，抬高 30 厘米）", kA, o, "no_support", why)
    # 放稳后碰机械臂：放在机械臂上方，找第一个停在机械臂上的
    got, where = None, None
    robot_bodies = sorted(aug.robot)
    for ob in ("cream_cheese_1", "plate_1", "akita_black_bowl_1", "wine_bottle_1"):
        for b in robot_bodies:
            for dz in (0.08, 0.15):
                aug._set(fA[0])
                p = np.concatenate([np.array(aug.sim.data.body_xpos[b]) + [0, 0, dz], orig(dA, 0, ob)[3:]])
                W.qacc_warmstart[:] = 0.0
                _, why, _ = aug.settle(fA[0], ob, p, args.settle_max)
                if why == "settle_robot":
                    got, where = why, f"{ob} 放在 {aug.model.body_id2name(b)} 上方 {dz} 米"
                    break
            if got:
                break
        if got:
            break
    rec("放稳后碰机械臂（放在机械臂某个刚体上方）", kA, "（见 where）", "settle_robot", got, {"where": where})
    # 逐帧检查：机械臂接触（放在片段中途的末端位置）
    t = TA // 2
    r = aug.check(fA, 0, TA, TA, o, np.concatenate([dA["eef_pos"][t], orig(dA, 0, o)[3:]]), gA)
    rec("机械臂接触（放在片段中途的末端位置）", kA, o, "robot_contact", primary_of(r), {"flags": r["flags"], "partners": r["partners"]})
    # 目标谓词：不换物体，目标改成中层抽屉打开（O 里没有打开）
    r = aug.check(fA, 0, TA, TA, "plate_1", None, [["open", "wooden_cabinet_1_middle_region"]])
    rec("目标谓词（不换物体，目标改成中层抽屉打开）", kA, "plate_1", "goal_predicate", primary_of(r), {"flags": r["flags"]})
    # #2 的示教：放稳后碰物体（奶酪放在盘子上方）、物体接触（奶酪与盘子重叠）、设施部件接触与支撑件移动（抽屉在 O 的帧上逐步拉开）
    aug = sc.get(sB, iB, fresh=True)
    W = aug.scene.physics.mj_data
    o = "cream_cheese_1"
    W.qacc_warmstart[:] = 0.0
    _, why, _ = aug.settle(fB[0], o, np.concatenate([orig(dB, 0, "plate_1")[:3] + [0, 0, 0.06], orig(dB, 0, o)[3:]]), args.settle_max)
    rec("放稳后碰物体（奶酪放在盘子上方 6 厘米）", kB, o, "settle_object", why)
    r = aug.check(fB, 0, TB, TB, o, np.concatenate([orig(dB, 0, "plate_1")[:3] + [0, 0, 0.01], orig(dB, 0, o)[3:]]), gB)
    rec("物体接触（奶酪与盘子重叠）", kB, o, "object_contact", primary_of(r), {"flags": r["flags"], "partners": r["partners"]})
    lo, hi, _ = g2f_range_train()
    from cerebel.envs.libero.specs import JOINTS
    m_ = aug.model

    def ramp(joint):                                                # O 的帧上让抽屉从原值线性拉到最开（A′ 范围的端点）
        fl = fB.copy()
        jid = m_.joint_name2id(joint)
        qa, va = 1 + int(m_.jnt_qposadr[jid]), 1 + m_.nq + int(m_.jnt_dofadr[jid])
        q0, q1 = fl[0, qa], float(lo[JOINTS.index(joint)])
        fl[:, qa] = q0 + (q1 - q0) * np.arange(len(fl)) / (len(fl) - 1)
        fl[:, va] = 0.0
        return fl
    # 设施部件接触：中层抽屉拉开后会占据、关着时空着的位置（与单元测试相同的找法）
    flm = ramp("wooden_cabinet_1_middle_level")
    aug._set(flm[TB])
    site_open = np.array(aug.sim.data.site_xpos[aug.model.site_name2id("wooden_cabinet_1_middle_region")])
    q = orig(dB, 0, o)[3:]
    p_fc = None
    for dz in np.arange(0.0, -0.15, -0.005):
        cand = np.concatenate([site_open + [0, 0, dz], q])
        aug._set(aug.placed(flm[0], o, cand))
        p0 = aug.partners(o)
        aug._set(aug.placed(flm[TB], o, cand))
        p1 = aug.partners(o)
        if not p0 and any(aug.label(b).startswith("wooden_cabinet_1") for b in p1):
            p_fc = cand
            break
    if p_fc is not None:
        r = aug.check(flm, 0, TB, TB, o, p_fc, gB)
        rec("设施部件接触（中层抽屉在 O 的帧上逐步拉开，撞上奶酪）", kB, o, ["fixture_contact", "robot_contact", "object_contact"], primary_of(r),
            {"flags": r["flags"], "partners": r["partners"], "fixture_contact_flag": r["flags"]["fixture_contact"]})
        out[-1]["ok"] = bool(r["flags"]["fixture_contact"])
    else:
        rec("设施部件接触", kB, o, "fixture_contact", None, {"note": "找不到只在抽屉拉开后才接触的位置"})
    # 支撑件移动：奶酪放在关着的上层抽屉里，上层抽屉在 O 的帧上逐步拉开
    flt = ramp("wooden_cabinet_1_top_level")
    aug._set(flt[0])
    site = np.array(aug.sim.data.site_xpos[aug.model.site_name2id("wooden_cabinet_1_top_region")])
    p_sm = None
    for dz in np.arange(0.0, -0.15, -0.002):
        cand = np.concatenate([site + [0, 0, dz], q])
        aug._set(aug.placed(flt[0], o, cand))
        pp = {aug.label(b) for b in aug.partners(o)}
        if pp and all(x.startswith("wooden_cabinet_1:wooden_cabinet_1_cabinet_top") for x in pp):
            p_sm = cand
            break
    if p_sm is not None:
        r = aug.check(flt, 0, TB, TB, o, p_sm, gB)
        rec("支撑件移动（奶酪放在关着的上层抽屉里，抽屉逐步拉开）", kB, o, ["support_moved", "fixture_contact", "robot_contact", "object_contact"], primary_of(r),
            {"flags": r["flags"], "support_move": r["support_move"], "support": r["support"]})
        out[-1]["ok"] = bool(r["flags"]["support_moved"])
    else:
        rec("支撑件移动", kB, o, "support_moved", None, {"note": "找不到只接触上层抽屉的高度"})
    sc.close()
    for x in out:
        print(f"  [构造] {x['case']}：预期 {x['expect']}，实际 {x['got']}，{'符合' if x['ok'] else '**不符**'}", flush=True)
    return out


def primary_of(r):
    from cerebel.demogen.objaug import primary
    return primary(r["flags"])


def g2o_write(cli):
    """步 5 的合并核对与步 6：小样本与全量里同一批键逐位相同；写出 data/cerebel/demogen/g2_obj.hdf5 与同名 _stats.json，回读逐位核对，记 SHA-256；报告。"""
    from collections import Counter, defaultdict
    import h5py
    from cerebel import provenance as Pv
    from cerebel.config import Config
    from cerebel.data.libero_goal import split_manifest
    from cerebel.demogen.objaug import REASONS, SAMPLE_FAIL, ZH
    d = G2O_DIR
    stats_path = Path(str(G2O_H5).replace(".hdf5", "_stats.json"))
    if G2O_H5.exists() or stats_path.exists() or (d / "report.md").exists():
        raise SystemExit("g2_obj.hdf5、_stats.json 或报告已存在，不覆盖")
    P = [json.load(open(f)) for f in sorted((d / "parts").glob("part*of*.json"))]
    if any(p.get("stopped") for p in P):
        raise SystemExit("有中途停下的份，停下")
    recs = sorted((x for p in P for x in p["demos"]), key=lambda x: (x["i"], x["j"]))
    targets, bnd = g2f_targets()
    if [x["key"] for x in recs] != [k for _, _, k in targets]:
        raise SystemExit(f"全量的键与 1119 条非边界生成示教不一致（{len(recs)}），停下")
    if not all(x["dual_equal"] and x["goal_ok"] and not x["o_moved"] for x in recs):
        raise SystemExit("有与 g2_dual 不一致、原片段起止谓词异常或非目标物体在 O 上动了的示教，停下")
    vdir = d / "parts" / "variants"
    # 小样本与全量逐位相同（记录与变体数组）
    S = json.load(open(d / "sample" / "sample.json"))
    by = {x["key"]: x for x in recs}
    cons = []
    for x in S["demos"]:
        y = by[x["key"]]
        names = sorted(f.name for f in (d / "sample" / "variants").glob(f"{x['key']}__*.npz"))
        names_full = sorted(f.name for f in vdir.glob(f"{x['key']}__*.npz"))
        same_arr = names == names_full and all(
            all(p4b_same(np.load(d / "sample" / "variants" / n)[k_], np.load(vdir / n)[k_]) for k_ in ("obj_pos", "obj_quat")) for n in names)
        cons.append({"key": x["key"], "record": x == y, "variants": same_arr, "n_variants": len(names)})
    if not all(c["record"] and c["variants"] for c in cons):
        raise SystemExit(f"小样本与全量不同（{cons}），停下")
    st_struct, sources, args = g2o_ctx()
    train, val, instructions, cfg = train_split()
    manifest = split_manifest(cfg, train, val, instructions)
    T_of = {x["key"]: x["T"] for x in recs}
    prov = json.dumps(Pv.collect(out_dir=d), ensure_ascii=False)
    written = {}
    with h5py.File(G2O_H5, "x") as f:
        f.attrs["description"] = ("G2 物体增强 B：只对 G1 共同合格的生成示教（g2_dual.hdf5 的 1122 条里非边界的 1119 条）做；规则沿用原物体增强（非目标物体、"
                                  "每个（示教, 非目标物体）2 个名额、S1 投放 / S2 其他技能终态、物理放稳、逐帧检查五项、只存 obj_pos 与 obj_quat 的前 T 帧，其余取 O）；"
                                  "范围与来源只由原始训练集决定；放稳从 O 的第 0 帧开始；不叠加设施增强 F；变体的键 = 生成示教的键 + 物体 + 名额；两种动作表示共享同一份变体，"
                                  "标签不变。3 条终态边界示教不产生变体。原始数据的物体变体继续用 libero_goal_states_objaug.hdf5。")
        f.attrs["generation_config"] = json.dumps({
            "args": vars(args), "rng": "每个名额 numpy.random.default_rng([2026, 3, i, j, m, s])：i = G1 来源序号，j = 尝试号，m = 物体在 OBJECTS 里的下标，s = 名额",
            "warmstart": "每次放稳前把 MuJoCo 的 qacc_warmstart 置 0（与历史无关）；原物体增强不复位", "objects": OBJECTS_LIST(),
            "non_target": {SHORT[t]: st_struct["non_target"][t] for t in (I1, I7, I2)}, "sources": st_struct["sources"],
            "source_skipped": st_struct["source_skipped"], "end_frame": "s_T（O 的第 T 帧）", "start_frame": "O 的第 0 帧（O 的设施状态）"}, ensure_ascii=False)
        f.attrs["g2_dual_sha256"] = Pv.sha256_file(G2D_H5)
        f.attrs["g1_common_sha256"] = Pv.sha256_file(DATA_OUT / "g1_common.hdf5")
        f.attrs["objaug_sha256"] = Pv.sha256_file(G2O_OLD)
        f.attrs["extracted_sha256"] = Pv.sha256_file(Config().states_path)
        f.attrs["split"] = json.dumps({"n_val_demos": 2, "split_seed": 42})
        f.attrs["split_manifest_sha256"] = Pv.sha256_bytes(manifest.encode("utf-8"))
        f.attrs["boundary_skipped"] = json.dumps([k for _, _, k in bnd])
        f.attrs["provenance"] = prov
        gd = f.create_group("demos")
        for x in recs:
            g = gd.create_group(x["key"])
            acc = [r for r in x["slots"] if r["accepted"]]
            g.attrs.update(instruction=x["text"], start=0, length=x["T"], end=x["T"], non_target=json.dumps(x["non_target"]), eligible=json.dumps(x["eligible"]),
                           n_variants=len(acc))
            for r in acc:
                z = np.load(vdir / f"{x['key']}__{r['object']}__s{r['slot']}.npz")
                v = g.require_group(r["object"]).create_group(f"s{r['slot']}")
                v.create_dataset("obj_pos", data=z["obj_pos"])
                v.create_dataset("obj_quat", data=z["obj_quat"])
                at = {"generated_key": x["key"], "object": r["object"], "object_index": r["object_index"], "slot": r["slot"], "sampler": r["sampler"],
                      "seed": json.dumps(r["seed"]), "support": json.dumps(r["support"]), "source": r["source"], "settled_pose": np.array(r["settled_pose"]),
                      "height": r["height"], "tilt_deg": r["tilt_deg"]}
                v.attrs.update(at)
                written[f"{x['key']}/{r['object']}/s{r['slot']}"] = (z["obj_pos"], z["obj_quat"], at)
    # 回读
    rb = {"variants": 0, "arrays_equal": 0, "attrs_equal": 0}
    eqa = lambda a, b: p4b_same(a, b) if isinstance(b, np.ndarray) else a == b
    with h5py.File(G2O_H5, "r") as f:
        rb["demo_keys_equal"] = set(f["demos"].keys()) == {x["key"] for x in recs}
        found = []
        f["demos"].visititems(lambda name, obj: found.append(name) if isinstance(obj, h5py.Group) and name.count("/") == 2 else None)
        rb["variant_keys_equal"] = set(found) == set(written)
        for name, (a_, b_, at) in written.items():
            v = f["demos"][name]
            rb["variants"] += 1
            rb["arrays_equal"] += int(p4b_same(v["obj_pos"][()], a_) and p4b_same(v["obj_quat"][()], b_))
            rb["attrs_equal"] += int(set(v.attrs) == set(at) and all(eqa(v.attrs[k_], at[k_]) for k_ in at))
        rb["T_frames"] = all(f["demos"][n]["obj_pos"].shape[0] == T_of[n.split("/")[0]] for n in written)
        rb["group_attrs"] = all(int(f["demos"][x["key"]].attrs["n_variants"]) == sum(r["accepted"] for r in x["slots"]) for x in recs)
    rb["ok"] = rb["demo_keys_equal"] and rb["variant_keys_equal"] and rb["arrays_equal"] == rb["attrs_equal"] == rb["variants"] == len(written) \
        and rb["T_frames"] and rb["group_attrs"]
    sha = Pv.sha256_file(G2O_H5)
    # 统计：指令 × 物体 × 采样方式（计数方式同旧脚本）
    texts = (I1, I7, I2)
    stats = defaultdict(g2o_new_stat)
    for x in recs:
        for r in x["slots"]:
            g2o_tally(stats[(x["text"], r["object"], r["sampler"])], r["tries"], r["support"] if r["accepted"] else None)
    _, per_instr = g2o_stats_json(stats)
    old_st = json.load(open(str(G2O_OLD).replace(".hdf5", "_stats.json")))
    # 越出范围：接收变体的放稳位姿 xy 在 [drop_lo, drop_hi] 之外；旧文件按同一口径重算
    lo_, hi_ = np.array(args.drop_lo), np.array(args.drop_hi)
    out_of = lambda p: bool(np.any(np.asarray(p[:2]) < lo_) or np.any(np.asarray(p[:2]) > hi_))
    oor = {"new": {}, "old": {}}
    for x in recs:
        for r in x["slots"]:
            if r["accepted"]:
                c = oor["new"].setdefault(f"{SHORT[x['text']]}|{r['object']}|{r['sampler']}", [0, 0])
                c[0] += out_of(r["settled_pose"])
                c[1] += 1
    with h5py.File(G2O_OLD, "r") as fo:
        oa = json.loads(fo.attrs["args"])
        olo, ohi = np.array(oa["drop_lo"]), np.array(oa["drop_hi"])
        for task in fo:
            for demo in fo[task]:
                for sg in fo[task][demo].values():
                    for v in sg.values():
                        p = np.array(v.attrs["settled_pose"])
                        c = oor["old"].setdefault(f"{sg.attrs['instruction']}|{v.attrs['object']}|{v.attrs['sampler']}", [0, 0])
                        c[0] += bool(np.any(p[:2] < olo) or np.any(p[:2] > ohi))
                        c[1] += 1
    oor_sum = {k: {smp: [sum(v[0] for kk, v in oor[k].items() if kk.endswith("|" + smp)), sum(v[1] for kk, v in oor[k].items() if kk.endswith("|" + smp))]
                   for smp in ("S1", "S2")} for k in oor}
    # 覆盖
    nt = {t: st_struct["non_target"][t] for t in texts}
    cov, wcov = {}, {}
    w_all = 108356
    for t in texts:
        X = [x for x in recs if x["text"] == t]
        has = lambda x, o=None: any(r["accepted"] and (o is None or r["object"] == o) for r in x["slots"])
        cov[SHORT[t]] = {"demos": len(X), "with_variant": sum(has(x) for x in X), **{o: sum(has(x, o) for x in X) for o in nt[t]}}
        wcov[SHORT[t]] = {"windows": sum(x["T"] - 7 for x in X), "with_variant": sum(x["T"] - 7 for x in X if has(x)),
                          **{o: sum(x["T"] - 7 for x in X if has(x, o)) for o in nt[t]}}
    w_bnd = st_struct["boundary_windows"]
    w_cov = sum(v["with_variant"] for v in wcov.values())
    by_obj = {}
    for o in OBJECTS_LIST():
        D_ = [x for x in recs if o in x["non_target"]]
        if D_:
            by_obj[o] = {"demos": len(D_), "with_variant": sum(any(r["accepted"] and r["object"] == o for r in x["slots"]) for x in D_),
                         "windows_with_variant": sum(x["T"] - 7 for x in D_ if any(r["accepted"] and r["object"] == o for r in x["slots"]))}
    slots_n = sum(len(x["slots"]) for x in recs)
    filled = sum(r["accepted"] for x in recs for r in x["slots"])
    attempts = sum(len(r["tries"]) for x in recs for r in x["slots"])
    st = {"slots": slots_n, "filled": filled, "attempts": attempts, "per_instruction": per_instr, "out_of_range": oor, "out_of_range_by_sampler": oor_sum,
          "coverage": cov, "window_coverage": wcov, "window_coverage_total": {"covered": w_cov, "all": w_all, "boundary": w_bnd}, "by_object": by_obj,
          "boundary_skipped": [k for _, _, k in bnd], "o_moved": [], "disp": st_struct["disp"], "sample_consistency": cons, "readback": rb, "sha256": sha,
          "seconds_parts": sum(p.get("seconds", 0) for p in P), "variants_per_demo": np.bincount([sum(r["accepted"] for r in x["slots"]) for x in recs]).tolist()}
    with open(stats_path, "x") as fp:
        json.dump(st, fp, ensure_ascii=False, indent=1, default=float)
    if not rb["ok"]:
        raise SystemExit(f"回读不符（{rb}），停下")
    # 报告
    zo = {"akita_black_bowl_1": "碗", "cream_cheese_1": "奶酪", "wine_bottle_1": "酒瓶", "plate_1": "盘子"}
    lg = json.load(open(d / "legacy" / "legacy.json"))
    sj = st_struct
    smp_l = json.load(open(d / "sample" / "sample.json"))
    ex = smp_l["extra"]
    L = ["# 示教生成 v2 · G2 物体增强 B\n",
         "设计见 docs/demogen/g2.md（开跑前提交）。只对生成示教做；原始数据的物体变体继续用 libero_goal_states_objaug.hdf5。只生成、核验、报告：不拟合归一化、"
         "不改采样器、不训练；G1、g2_dual、g2_fix 不变。只描述，不设新门；不进入 G3。\n",
         "## 1. 第一关、结构核对与与历史无关的检查\n"]
    sm = lg["summary"]
    L.append(f"- 第一关（旧模式全量等价，`legacy/`）：528 个原始训练片段，跳过 {len(sm['skipped'])} 段（" + "、".join(sm["skipped"]) + f"），{sm['groups']} 组，"
             f"{sm['variants']} 个变体；S1 填入 {sm['S1']['filled']}/{sm['S1']['slots']}、试 {sm['S1']['attempts']} 次，S2 填入 {sm['S2']['filled']}/{sm['S2']['slots']}、"
             f"试 {sm['S2']['attempts']} 次；与 libero_goal_states_objaug.hdf5 的键、形状、dtype、数组、业务属性逐位相同（{lg['compare']['n_items']} 项、"
             f"{lg['compare']['n_datasets']} 个数组）；统计与旧 _stats.json 相同：" + "、".join(f"{k} {v}" for k, v in lg["stats_equal_old"].items()) + "。")
    L.append(f"- 结构核对：非目标清单与旧文件相同 {sj['non_target_equal']}；投放区端点逐位相同 {sj['drop_equal']}（x {sj['drop_lo'][0]!r}~{sj['drop_hi'][0]!r}，"
             f"y {sj['drop_lo'][1]!r}~{sj['drop_hi'][1]!r}）；S2 终态池 " + "、".join(f"{zo[o]} {n}" for o, n in sj["sources"].items())
             + f"，跳过的终态与旧文件相同 {sj['source_skipped_equal']}，来源列表与旧模式相同 {sj['source_order_equal_legacy']}；1119 条与 g2_dual 逐位相同 {sj['dual_equal']}；"
             f"原片段起止谓词不成立的恰好是 3 条边界示教 {sj['goal_false'] == sj['boundary']}；非目标物体在 O 上动了 ≥ 1 厘米 {len(sj['o_moved'])} 条；名额 "
             + "、".join(f"{k} {v}" for k, v in sj["slots"].items()) + f"，合计 {sj['slots_total']}；边界示教 {sj['boundary_windows']} 个窗口；全体 {sj['all_windows']} 个窗口。")
    h = ex["history"]
    L.append(f"- 与历史无关：倒序重跑 {sum(h['reverse'].values())}/{len(h['reverse'])} 条、每条新建场景单独跑 {sum(h['solo'].values())}/{len(h['solo'])} 条与正序逐位相同；"
             f"{h['slot']['key']} 的{zo[h['slot']['object']]}：名额 0 原来试 {h['slot']['slot0_tries']} 次，换种子后试 {h['slot']['alt_tries']} 次，之后的名额 1 与全量里的"
             f"逐位相同 {h['slot']['after_alt_vs_full']}，单独跑名额 1 也相同 {h['slot']['alone_vs_full']}。热启动在生成模式里每次放稳前置 0。")
    L.append("\n## 2. 按指令 × 物体 × 采样方式\n")
    L.append("| 指令 | 物体 | 采样 | 填入 / 名额 | 接收 / 尝试 | 放稳阶段的原因 | 逐帧检查主原因 | 逐帧检查全部命中 | 接触对象 | 支撑集 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    fmtc = lambda c: "、".join(f"{ZH.get(k, k)} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]) if v) or "—"
    for t in texts:
        for o in nt[t]:
            for smp in ("S1", "S2"):
                v = per_instr.get(f"{t}|{o}|{smp}")
                if v is None:
                    continue
                ss = {k: c for k, c in v["reasons"].items() if k in SAMPLE_FAIL}
                pr = {k: c for k, c in v["reasons"].items() if k in REASONS}
                L.append(f"| {SHORT[t]} | {zo[o]} | {smp} | {v['filled']}/{v['slots']} | {v['accepted']}/{v['attempts']} = {100 * v['accepted'] / max(v['attempts'], 1):.0f}% | "
                         f"{fmtc(ss)} | {fmtc(pr)} | {fmtc(v['flags'])} | " + ("、".join(f"{k} {c}" for k, c in sorted(v["partners"].items(), key=lambda kv: -kv[1])) or "—")
                         + " | " + ("、".join(f"{k} {c}" for k, c in sorted(v["support"].items(), key=lambda kv: -kv[1])) or "—") + " |")
    L.append(f"\n- 合计：名额 {slots_n}，填入 {filled}（{100 * filled / slots_n:.1f}%），尝试 {attempts}，接收 / 尝试 {100 * filled / attempts:.1f}%。")
    L.append("\n**对照：原始数据的物体增强，同一指令 × 物体**（libero_goal_states_objaug_stats.json，只描述）\n")
    L.append("| 指令 | 物体 | 采样 | 填入 / 名额 | 接收 / 尝试 | 放稳阶段的原因 | 逐帧检查主原因 | 支撑集 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for t in texts:
        for o in nt[t]:
            for smp in ("S1", "S2"):
                v = old_st["per_instruction"].get(f"{t}|{o}|{smp}")
                if v is None:
                    continue
                ss = {k: c for k, c in v["reasons"].items() if k in SAMPLE_FAIL}
                pr = {k: c for k, c in v["reasons"].items() if k in REASONS}
                L.append(f"| {SHORT[t]} | {zo[o]} | {smp} | {v['filled']}/{v['slots']} | {v['accepted']}/{v['attempts']} | {fmtc(ss)} | {fmtc(pr)} | "
                         + ("、".join(f"{k} {c}" for k, c in sorted(v["support"].items(), key=lambda kv: -kv[1])) or "—") + " |")
    L.append("\n## 3. 越出范围\n")
    L.append(f"- 接收的变体里，放稳后 xy 越出投放区 [drop_lo, drop_hi]：S1 {oor_sum['new']['S1'][0]}/{oor_sum['new']['S1'][1]}，S2 {oor_sum['new']['S2'][0]}/{oor_sum['new']['S2'][1]}。"
             f"旧文件按同一口径（settled_pose 的 x 或 y 在范围外）重算：S1 {oor_sum['old']['S1'][0]}/{oor_sum['old']['S1'][1]}，S2 {oor_sum['old']['S2'][0]}/{oor_sum['old']['S2'][1]}"
             f"（objects.md 记的是 S1 193/1349、S2 79/1303）。")
    L.append("- 按指令 × 物体 × 采样（越出 / 接收）：" + "；".join(f"{k} {v[0]}/{v[1]}" for k, v in oor["new"].items()) + "。")
    oreg = {f"{SHORT[t]}|{o}": per_instr.get(f"{t}|{o}|S1", {"reasons": {}})["reasons"].get("out_of_region", 0) for t in texts for o in nt[t]}
    L.append(f"- S1 抽点失败（设施附近抽不到投放区内的点）：合计 {sum(oreg.values())} 次；" + "、".join(f"{k} {v}" for k, v in oreg.items()) + "。")
    L.append("\n## 4. 覆盖\n")
    L.append("| 指令 | 非边界生成示教 | 至少 1 个 B 变体 | 按物体（有该物体变体的示教） | 窗口（有变体的 / 该指令全部） |")
    L.append("|---|---|---|---|---|")
    for t in texts:
        c_, w_ = cov[SHORT[t]], wcov[SHORT[t]]
        L.append(f"| {SHORT[t]} | {c_['demos']} | {c_['with_variant']}（{100 * c_['with_variant'] / c_['demos']:.1f}%） | "
                 + "、".join(f"{zo[o]} {c_[o]}（{100 * c_[o] / c_['demos']:.1f}%）" for o in nt[t]) + f" | {w_['with_variant']} / {w_['windows']} |")
    L.append(f"\n- 按窗口加权（分母为全体共同合格 {w_all} 个窗口，按 T − 7）：有 B 变体的示教占 {w_cov} 个窗口 = {100 * w_cov / w_all:.1f}%；按物体："
             + "；".join(f"{zo[o]} {v['windows_with_variant']} = {100 * v['windows_with_variant'] / w_all:.1f}%（{v['with_variant']}/{v['demos']} 条示教）" for o, v in by_obj.items())
             + f"。3 条边界示教 {w_bnd} 个窗口（{100 * w_bnd / w_all:.2f}%）不产生变体：" + "、".join(k for _, _, k in bnd) + "。")
    L.append(f"- 变体合计 {filled} 个；每条示教的变体数分布 {st['variants_per_demo']}（下标 = 变体数）。")
    L.append("\n## 5. 非目标物体在 O 上的位移\n")
    L.append("| 指令 | 物体 | 示教数 | 最大（毫米） | ≥ 1 毫米 | ≥ 1 厘米 |")
    L.append("|---|---|---|---|---|---|")
    for t in texts:
        for o in nt[t]:
            v = sj["disp"][f"{SHORT[t]}|{o}|non_boundary"]
            L.append(f"| {SHORT[t]} | {zo[o]} | {v['n']} | {v['max_mm']:.2f} | {v['ge_1mm']} | {v['ge_1cm']} |")
    L.append("\n- 含 3 条边界示教（1122 条）时：" + "；".join(f"{SHORT[t]} {zo[o]} 最大 {sj['disp'][f'{SHORT[t]}|{o}|all_1122']['max_mm']:.2f} 毫米、≥ 1 毫米 "
                                                       f"{sj['disp'][f'{SHORT[t]}|{o}|all_1122']['ge_1mm']} 条" for t in texts for o in nt[t]) + "。")
    L.append("- ≥ 8 毫米的（接近 9 毫米，只列出）：" + ("；".join(f"{k} {zo[o]} {mm:.2f}" for k, o, mm in sj["near_9mm"]) or "无") + "。")
    L.append("\n## 6. 小样本、拒绝路径、一致性与成本\n")
    L.append("- 小样本（与 F 相同的 6 条）与全量里同一批键：" + "；".join(f"{c_['key'].split('__', 1)[1]} {'相同' if c_['record'] and c_['variants'] else '**不同**'}"
                                                              f"（{c_['n_variants']} 个变体）" for c_ in cons) + "。")
    L.append(f"- 边界示教 {ex['boundary']['key']}：原片段起止谓词成立 {ex['boundary']['goal_ok']}，名额 {ex['boundary']['slots']}、变体 {ex['boundary']['variants']}（按规则跳过）。")
    L.append("- 小样本里自然出现的拒绝路径：" + "、".join(f"{ZH.get(k, k)} {v}" for k, v in sorted(ex["natural"].items()) if not k.startswith("flag:")) + "。")
    L.append("- 构造的拒绝路径（生成示教上，同一套函数）：")
    for c_ in ex["constructed"]:
        L.append(f"  - {c_['case']}（{c_['key'].split('__', 1)[1]}）：预期 {c_['expect']}，实际 {c_['got']}，{'符合' if c_['ok'] else '**不符**'}"
                 + (f"；{c_['where']}" if c_.get("where") else "") + (f"；{c_['note']}" if c_.get("note") else ""))
    full_nat = Counter()
    for x in recs:
        for r in x["slots"]:
            for t_ in r["tries"]:
                if t_["reason"] is not None:
                    full_nat[t_["reason"]] += 1
    L.append("- 全量里出现的各种原因（次数）：" + "、".join(f"{ZH.get(k, k)} {v}" for k, v in full_nat.most_common()) + "。")
    L.append(f"- 回读：示教键 {rb['demo_keys_equal']}、变体键 {rb['variant_keys_equal']}，{rb['arrays_equal']}/{rb['variants']} 个变体的数组、{rb['attrs_equal']}/{rb['variants']} 的属性逐位相同；"
             f"都是前 T 帧 {rb['T_frames']}；示教组的变体数 {rb['group_attrs']}。`data/cerebel/demogen/g2_obj.hdf5` 的 SHA-256 `{sha}`。")
    L.append(f"- 成本：全量 {len(P)} 份的墙钟合计 {st['seconds_parts']:.0f} 秒（并行前）；第一关 {lg['seconds']:.0f} 秒；结构核对 {sj['seconds']:.0f} 秒；小样本 {smp_l['seconds']:.0f} 秒。")
    L.append("\n口径：只描述；不设新门；不进入 G3。")
    st["full_reasons"] = dict(full_nat)
    write(d, L, st)


def OBJECTS_LIST():
    from cerebel.envs.libero.specs import OBJECTS
    return list(OBJECTS)


def cmd_g2o(args):
    if args.legacy:
        return g2o_legacy(args)
    if args.struct:
        return g2o_struct(args)
    if args.write:
        return g2o_write(args)
    return g2o_part(args)


# ======================================================================
# G3a 量程与期望暴露审计（只读；设计见 docs/demogen/g3.md；期望暴露的计算在 cerebel.demogen.exposure）
# ======================================================================
G3A_DIR = OUT / "g3a"
G3A_REF = {"eef_delta": ROOT / "runs/libero/names/ep0100.pt", "eef_target": ROOT / "runs/libero/names_aug_objaug_eeft/ep0100.pt"}
G3A_FIX_ORIG = ROOT / "data/cerebel/libero_goal_states_aug.hdf5"
G3A_OBJ_ORIG = ROOT / "data/cerebel/libero_goal_states_objaug.hdf5"
G3A_CONFIGS = {"C1": ("eef_target", False, False), "C2": ("eef_target", False, True), "C3": ("eef_target", True, False),
               "C4": ("eef_target", True, True), "C5": ("eef_delta", False, True), "C6": ("eef_delta", True, True)}   # (动作表示, 扩展, B 开)
G3A_EXPO = {"C1": (False, False), "C2": (False, True), "C3": (True, False), "C4": (True, True)}   # 观测只取决于（扩展, B 开）：C5 同 C2、C6 同 C4
G3A_Q = 0.5
G3A_THR = (1.0, 1.0, 1.5, 2.0)            # 第 0 个：float32 仿射后 |z| > 1（训练时策略看到的值，含端点上的舍入）；其余：按拟合范围精确换算（float64）的 |z|
G3A_THR_LABEL = ("float32 仿射后 > 1（含舍入）", "> 1", "> 1.5", "> 2")
G3A_OBS = (("objects", 9, 4), ("sites", 3, 7), ("fixture", 4, 1), ("proprio", 11, 1))   # （键, 每个元素的维数, 元素个数）
G3A_PHASES = ("A·插值", "A·非插值", "B·插值", "B·非插值", "C·插值", "C·非插值", "无标注")
G3A_MEAS = ("全帧", "观测槽", "动作槽")
G3A_STEPS = ("start", "action", "obs", "exposure", "r2")


def time_now():
    import time
    return time.time()


def g3a_dataset(space, with_aug=True):
    """与 train_libero.py 相同的调用构造训练集（参数取自参照 checkpoint）→ (checkpoint, 超参数, cfg, 训练集, 指令表)。
    with_aug=False 时不读变体文件（stats()、动作、窗口与读不读变体无关，只为省时间）。"""
    import types
    import torch
    from cerebel.config import Config
    from cerebel.data.libero_goal import LiberoGoalTokenDataset, load_segments
    from cerebel.policies.loading import policy_action_spec
    ck = torch.load(G3A_REF[space], map_location="cpu", weights_only=False)
    a = types.SimpleNamespace(**ck["args"])
    sp = getattr(a, "action_space", None) or "eef_delta"            # 旧 checkpoint 没有 action_space，就是增量
    assert sp == space, (sp, space)
    cfg = Config(n_obs_steps=a.n_obs_steps, horizon=a.horizon, n_action_steps=a.n_action_steps, action_dim=policy_action_spec(a).dim)
    segments, instructions, _ = load_segments(cfg, sp)
    kw = dict(n_val_demos=a.n_val_demos, seed=a.split_seed, object_names=a.object_names, segments=segments, instructions=instructions)
    ds = LiberoGoalTokenDataset(cfg, train=True, state_noise=getattr(a, "state_noise", 0.0), aug_path=getattr(a, "aug", None) if with_aug else None, **kw)   # 旧 checkpoint 没有 aug
    return ck, a, cfg, ds, instructions


def g3a_ref_normalizer(ck):
    """参照 checkpoint 里的归一化器（ema 的缓冲区）。"""
    from cerebel.policies.normalizer import LinearNormalizer
    n = LinearNormalizer()
    n.load_state_dict({k[len("normalizer."):]: v for k, v in ck["ema"].items() if k.startswith("normalizer.")})
    return n


def g3a_open(step):
    """每一步的输出路径：第一步要求目录不存在，之后各步要求前面的步骤都已通过、自己的输出不存在。"""
    path = G3A_DIR / f"{step}.json"
    if step == "start":
        if G3A_DIR.exists():
            raise SystemExit(f"{G3A_DIR} 已存在，不覆盖")
        G3A_DIR.mkdir(parents=True)
        return path
    for s in G3A_STEPS[:G3A_STEPS.index(step)]:
        p = G3A_DIR / f"{s}.json"
        if not p.exists() or not json.load(open(p))["ok"]:
            raise SystemExit(f"前面的步骤 {s} 没有通过，停下")
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    return path


def g3a_finish(path, res, fail_msg, t0=None):
    if t0 is not None:
        res["seconds"] = time_now() - t0
    with open(path, "x") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (dict, list)) or k in ("ok", "check")}, ensure_ascii=False, default=float)[:3000])
    if not res["ok"]:
        raise SystemExit(fail_msg)


def g3a_gen_demos():
    """g2_dual 的 1122 条生成示教（按 G1 来源序号、尝试号排序）→ [{key, text, T, windows}]。"""
    import h5py
    targets, bnd = g2f_targets()
    srcs = g1_sources()
    out = []
    with h5py.File(G2D_H5, "r") as f:
        for i, j, key in sorted(targets + bnd):
            T = int(f["demos"][key].attrs["T"])
            out.append({"key": key, "i": i, "j": j, "text": srcs[i]["text"], "T": T, "boundary": key in G2D_BOUNDARY})
    return out


def g3a_start(cli):
    """步 1：起点核对——实际代码路径重新拟合两套归一化器，与参照 checkpoint 逐位比较；窗口数、每个 epoch 的步数。"""
    import torch
    from cerebel.data.libero_goal import window_indices
    from cerebel.policies.loading import build_policy
    path = g3a_open("start")
    t0 = time_now()
    res = {"normalizers": {}, "windows": {}}
    obs_bufs = {}
    for space in ("eef_delta", "eef_target"):
        ck, a, cfg, ds, instructions = g3a_dataset(space)
        policy = build_policy(a, cfg)
        policy.fit_normalizer({k: torch.from_numpy(v) for k, v in ds.stats().items()})
        sd = policy.normalizer.state_dict()
        cmp = {}
        for part in ("policy", "ema"):
            ref = {k[len("normalizer."):]: v for k, v in ck[part].items() if k.startswith("normalizer.")}
            cmp[f"{part}:keys"] = set(ref) == set(sd)
            for k, v in sd.items():
                r = ref.get(k)
                cmp[f"{part}:{k}"] = r is not None and v.dtype == r.dtype and tuple(v.shape) == tuple(r.shape) and v.numpy().tobytes() == r.numpy().tobytes()
        res["normalizers"][space] = {"equal": all(cmp.values()), "compared": len(cmp), "unequal": [k for k, v in cmp.items() if not v],
                                     "widened": dict(policy.normalizer.n_widened), "checkpoint": str(G3A_REF[space].relative_to(ROOT)),
                                     "aug": getattr(a, "aug", None), "object_names": a.object_names}
        obs_bufs[space] = {k: v for k, v in sd.items() if not k.startswith("action")}
        dl = torch.utils.data.DataLoader(ds, a.bs, shuffle=True, drop_last=True)
        lens = [len(s["obs"]) for s in ds.segments]
        res["windows"][space] = {"train": len(ds), "by_rule": int(sum(max(0, n - 7) for n in lens)), "segments": len(ds.segments), "batch": a.bs,
                                 "steps": len(dl), "used": len(dl) * a.bs, "dropped": len(ds) - len(dl) * a.bs}
    res["obs_buffers_same"] = set(obs_bufs["eef_delta"]) == set(obs_bufs["eef_target"]) and all(
        torch.equal(obs_bufs["eef_delta"][k], obs_bufs["eef_target"][k]) for k in obs_bufs["eef_delta"])
    gen = g3a_gen_demos()
    gw = {}
    for t in (I1, I7, I2):
        lens = [x["T"] for x in gen if x["text"] == t]
        _, _, seg = window_indices(lens, cfg)
        gw[SHORT[t]] = int(len(seg))
    res["windows"]["generated"] = {**gw, "total": sum(gw.values()), "demos": len(gen)}
    exp = {"normalizers": {"eef_delta": True, "eef_target": True}, "train": 57497, "steps": 898, "dropped": 25, "obs_buffers_same": True,
           "generated": {"#1": 35447, "#7": 33529, "#2": 39380, "total": 108356}}
    got = {"normalizers": {s: res["normalizers"][s]["equal"] for s in res["normalizers"]},
           "train": res["windows"]["eef_delta"]["train"] if res["windows"]["eef_delta"]["train"] == res["windows"]["eef_target"]["train"]
           == res["windows"]["eef_delta"]["by_rule"] else None,
           "steps": res["windows"]["eef_delta"]["steps"] if res["windows"]["eef_delta"]["steps"] == res["windows"]["eef_target"]["steps"] else None,
           "dropped": res["windows"]["eef_delta"]["dropped"], "obs_buffers_same": res["obs_buffers_same"],
           "generated": {k: res["windows"]["generated"][k] for k in ("#1", "#7", "#2", "total")}}
    res["check"] = {"expect": exp, "got": got}
    res["ok"] = got == exp
    g3a_finish(path, res, f"起点核对不符（{ {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]} }），停下", t0)


def g3a_dual_actions():
    """g2_dual 1122 条的两套标签（float64，全部 T 帧），顺序同 g3a_gen_demos。"""
    import h5py
    gen = g3a_gen_demos()
    with h5py.File(G2D_H5, "r") as f:
        dl = np.concatenate([f["demos"][x["key"]]["actions_delta"][()] for x in gen])
        et = np.concatenate([f["demos"][x["key"]]["actions_eef_target"][()] for x in gen])
    return dl, et, gen


def g3a_action(cli):
    """步 2：动作量程。增量：越界帧数（两种比法）、仿射往返误差、共同拟合的候选；EefTarget：float32 口径的越界、评估代理的余量。"""
    import torch
    from cerebel.policies.normalizer import LinearNormalizer
    path = g3a_open("action")
    t0 = time_now()
    gdl, get_, gen = g3a_dual_actions()
    res = {"n_generated_frames": int(len(gdl)), "n_generated_demos": len(gen)}
    # ---------------- 增量 ----------------
    ck, a, cfg, ds, instructions = g3a_dataset("eef_delta", with_aug=False)
    orig = ds.action
    assert orig.dtype == np.float32
    lo, hi = orig.min(0), orig.max(0)
    g32 = gdl.astype(np.float32)
    ex = lambda g, lo_, hi_: {"pos": (g > hi_).sum(0).tolist(), "neg": (g < lo_).sum(0).tolist(),
                             "per_dim": ((g > hi_) | (g < lo_)).sum(0).tolist(), "frames": int(((g > hi_) | (g < lo_)).any(1).sum())}
    nrm = g3a_ref_normalizer(ck)
    z_orig = nrm.normalize("action", torch.from_numpy(orig)).numpy()
    back = nrm.unnormalize("action", torch.from_numpy(z_orig)).numpy()
    z_gen = nrm.normalize("action", torch.from_numpy(g32)).numpy()
    cand = LinearNormalizer()
    both = np.concatenate([orig, g32])
    cand.fit({"action": torch.from_numpy(both)})
    sc, of = cand.action_scale.double().numpy(), cand.action_offset.double().numpy()
    res["delta"] = {
        "orig_frames": int(len(orig)), "orig_lo": lo.tolist(), "orig_hi": hi.tolist(),
        "gen_min": gdl.min(0).tolist(), "gen_max": gdl.max(0).tolist(), "gen_absmax": np.abs(gdl).max(0).tolist(),
        "exceed_float64": ex(gdl, lo.astype(np.float64), hi.astype(np.float64)), "exceed_float32": ex(g32, lo, hi),
        "z_gen_over1": {"per_dim": (np.abs(z_gen) > 1).sum(0).tolist(), "frames": int((np.abs(z_gen) > 1).any(1).sum()), "max_absz": np.abs(z_gen).max(0).tolist()},
        "roundoff_orig": {"max_absz_minus_1": float(np.abs(z_orig).max() - 1), "per_dim_max_absz": np.abs(z_orig).max(0).tolist(),
                          "roundtrip_max_err": float(np.abs(back.astype(np.float64) - orig.astype(np.float64)).max()),
                          "n_over1": int((np.abs(z_orig) > 1).sum())},
        "candidate": {"data_lo": both.min(0).tolist(), "data_hi": both.max(0).tolist(), "affine_lo": ((-1 - of) / sc).tolist(), "affine_hi": ((1 - of) / sc).tolist(),
                      "scale": cand.action_scale.tolist(), "offset": cand.action_offset.tolist(), "widened": cand.n_widened["action"],
                      "orig_ref_scale": nrm.action_scale.tolist(), "orig_ref_offset": nrm.action_offset.tolist()}}
    dd = res["delta"]
    res["delta"]["translation_within_1"] = bool(all(-1 <= dd["candidate"]["data_lo"][k] and dd["candidate"]["data_hi"][k] <= 1 for k in range(3)))
    # ---------------- EefTarget ----------------
    ck, a, cfg, ds, instructions = g3a_dataset("eef_target", with_aug=False)
    orig = ds.action
    assert orig.dtype == np.float32
    lo, hi = orig.min(0), orig.max(0)
    e32 = get_.astype(np.float32)
    nrm = g3a_ref_normalizer(ck)
    z_orig = nrm.normalize("action", torch.from_numpy(orig)).numpy()
    z_gen = nrm.normalize("action", torch.from_numpy(e32)).numpy()
    sc, of = nrm.action_scale.double().numpy(), nrm.action_offset.double().numpy()
    # 评估代理：#1、#7、#2 原始训练片段的末端目标位置，到 x、y 四条边的距离（毫米）
    idx = [k for k, s in enumerate(ds.segments) if instructions[s["instr"]] in (I1, I7, I2)]
    P = np.concatenate([ds.segments[k]["action"][:, :3] for k in idx]).astype(np.float64)
    L64, H64 = lo.astype(np.float64), hi.astype(np.float64)
    dist = {"x-": 1000 * (P[:, 0] - L64[0]), "x+": 1000 * (H64[0] - P[:, 0]), "y-": 1000 * (P[:, 1] - L64[1]), "y+": 1000 * (H64[1] - P[:, 1])}
    mins = {k: float(v.min()) for k, v in dist.items()}
    side = min(mins, key=mins.get)
    res["eef_target"] = {
        "orig_frames": int(len(orig)), "orig_lo": lo.tolist(), "orig_hi": hi.tolist(), "affine_lo": ((-1 - of) / sc).tolist(), "affine_hi": ((1 - of) / sc).tolist(),
        "gen_min": get_.min(0).tolist(), "gen_max": get_.max(0).tolist(), "gen_min32": e32.min(0).tolist(), "gen_max32": e32.max(0).tolist(),
        "exceed_float32": ex(e32, lo, hi), "exceed_float64": ex(get_, L64, H64),
        "z_gen_max_absz": np.abs(z_gen).max(0).tolist(), "z_orig_max_absz": np.abs(z_orig).max(0).tolist(),
        "z_hi_equal_float32": bool(e32[:, 2].max() == hi[2]), "z_hi_orig32": float(hi[2]), "z_hi_gen32": float(e32[:, 2].max()),
        "proxy": {"segments": len(idx), "frames": int(len(P)), "min_dist_mm": mins, "min_side": side, "min_mm": mins[side],
                  "after_5cm_mm": mins[side] - 50.0, "covered": bool(mins[side] >= 50.0)}}
    e = res["eef_target"]
    res["conclusion"] = {"eef_delta": "共同拟合（原始 + 生成训练标签）" if dd["exceed_float32"]["frames"] > 0 else "沿用",
                         "eef_target": "沿用" if e["exceed_float32"]["frames"] == 0 and e["proxy"]["covered"] else "需要共同拟合"}
    exp = {"delta_per_dim": [2489, 1102, 5523, 0, 64, 0, 0], "delta_frames": 8858, "gen_frames": 116210, "translation_within_1": True,
           "eef_exceed": 0, "proxy_covered": True, "proxy_side": "y+"}
    got = {"delta_per_dim": dd["exceed_float32"]["per_dim"], "delta_frames": dd["exceed_float32"]["frames"], "gen_frames": res["n_generated_frames"],
           "translation_within_1": dd["translation_within_1"], "eef_exceed": e["exceed_float32"]["frames"], "proxy_covered": e["proxy"]["covered"],
           "proxy_side": e["proxy"]["min_side"]}
    res["check"] = {"expect": exp, "got": got, "delta_float64_same_as_float32": dd["exceed_float64"] == dd["exceed_float32"]}
    res["ok"] = got == exp
    g3a_finish(path, res, f"动作量程与预期不符（{ {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]} }），停下", t0)


def g3a_phase_ids(seg_id, interp):
    """逐帧的运动阶段下标（G3A_PHASES）：segment_id A / B / C × 是否插值。"""
    base = {b"A": 0, b"B": 2, b"C": 4, "A": 0, "B": 2, "C": 4}
    return np.array([base[s] + (0 if bool(v) else 1) for s, v in zip(seg_id, interp)], dtype=np.int64)


def g3a_mult(n, cfg, phase=None):
    """长度 n 的片段：三种口径的逐帧重数，按运动阶段分开 → [3, 7, n]（全帧、观测槽、动作槽）。
    窗口与训练相同（window_indices）；重复填充的帧按真实窗口索引计；窗口的阶段 = 窗口起点 t（第一个实际执行的动作）所在帧的阶段。
    phase=None（原始片段）时全部记在"无标注"。"""
    from cerebel.data.libero_goal import window_indices
    obs_idx, act_idx, _ = window_indices([n], cfg)
    ph = np.full(n, len(G3A_PHASES) - 1, dtype=np.int64) if phase is None else phase
    M = np.zeros((3, len(G3A_PHASES), n))
    M[0, ph, np.arange(n)] = 1.0
    wph = ph[obs_idx[:, -1]]                                        # 窗口起点 t 的阶段
    for p in np.unique(wph):
        sel = wph == p
        M[1, p] = np.bincount(obs_idx[sel].ravel(), minlength=n)
        M[2, p] = np.bincount(act_idx[sel].ravel(), minlength=n)
    return M


class G3AObsAcc:
    """一个（来源, 类别）池的观测统计：逐维最大 |z|；按 4 种期望暴露、3 种口径、7 个阶段累加尾部的加权计数。"""

    def __init__(self):
        D = sum(d for _, d, _ in G3A_OBS)
        nc, nm, npz, nt = len(G3A_EXPO), 3, len(G3A_PHASES), len(G3A_THR)
        self.maxabs = np.zeros(D)                                  # 精确换算（float64）
        self.maxabs32 = np.zeros(D)                                # float32 仿射（策略实际看到的）
        self.num = np.zeros((nc, nm, npz, nt, D))
        self.den = np.zeros((nc, nm, npz, D))
        self.num_any = np.zeros((nc, nm, npz, nt, len(G3A_OBS)))
        self.den_any = np.zeros((nc, nm, npz))
        self.frames = 0
        self.units = 0

    def add(self, z, M, w):
        """z = ({键: [n, 元素, 维]} float32 仿射, 同样的 float64 精确换算)，M = g3a_mult 的 [3, 7, n]，w = [4] 每种期望暴露下这个单元每个窗口的期望暴露。"""
        z32, z64 = z
        cnt, anyk, nel, off = [], [], [], 0
        for k, dim, ne in G3A_OBS:
            a, a32 = np.abs(z64[k]), np.abs(z32[k])                # [n, 元素, 维]
            self.maxabs[off:off + dim] = np.maximum(self.maxabs[off:off + dim], a.reshape(-1, dim).max(0))
            self.maxabs32[off:off + dim] = np.maximum(self.maxabs32[off:off + dim], a32.reshape(-1, dim).max(0))
            off += dim
            ex = [a32 > G3A_THR[0]] + [a > t for t in G3A_THR[1:]]
            cnt.append(np.stack([e.sum(1) for e in ex]))           # [thr, n, 维]
            anyk.append(np.stack([e.reshape(len(a), -1).any(1) for e in ex]))   # [thr, n]
            nel += [ne] * dim
        cnt = np.concatenate(cnt, axis=-1).astype(np.float64)       # [thr, n, D]
        anyk = np.stack(anyk, axis=-1).astype(np.float64)           # [thr, n, 4]
        nel = np.array(nel, dtype=np.float64)
        num = np.einsum("mpn,tnd->mptd", M, cnt)
        nany = np.einsum("mpn,tnk->mptk", M, anyk)
        ms = M.sum(-1)                                              # [3, 7]
        for c, wc in enumerate(w):
            if wc:
                self.num[c] += wc * num
                self.num_any[c] += wc * nany
                self.den[c] += wc * ms[:, :, None] * nel[None, None, :]
                self.den_any[c] += wc * ms
        self.frames += len(M[0, 0])
        self.units += 1


def g3a_obs_range(ds, nrm):
    """观测归一化器的拟合范围 [lo, hi]（与 LinearNormalizer.fit 相同：训练集原片段逐维 min / max，float32；范围 < min_range 的维以中点为中心放宽到 min_range），
    并核对它换算出的 scale、offset 与参照 checkpoint 的缓冲区逐位相同。→ ({键: (lo, hi) float32}, 核对结果)。"""
    import torch
    from cerebel.obs.libero_goal import MIN_RANGE
    st = ds.stats()
    out, ok = {}, {}
    for k, dim, ne in G3A_OBS:
        v = torch.as_tensor(st[k], dtype=torch.float32).reshape(-1, dim)
        lo, hi = v.min(0).values, v.max(0).values
        small = (hi - lo) < MIN_RANGE
        mid = (lo + hi) / 2
        lo, hi = torch.where(small, mid - MIN_RANGE / 2, lo), torch.where(small, mid + MIN_RANGE / 2, hi)
        scale = 2.0 / (hi - lo)
        offset = -1.0 - lo * scale
        ok[k] = bool(torch.equal(scale, getattr(nrm, f"{k}_scale")) and torch.equal(offset, getattr(nrm, f"{k}_offset")))
        out[k] = (lo.numpy(), hi.numpy())
    return out, ok


def g3a_obs_z(nrm, rng, obs72, cfg):
    """[n, 72] → ({键: [n, 元素, 维]} 参照归一化器的 float32 仿射（策略看到的值）, 按拟合范围精确换算的 z = (2x − hi − lo) / (hi − lo)（float64））。"""
    import torch
    from cerebel.obs.libero_goal import split_obs
    src = split_obs(obs72, cfg)
    z32, z64 = {}, {}
    for k, dim, ne in G3A_OBS:
        x = np.ascontiguousarray(src[k])
        z32[k] = nrm.normalize(k, torch.from_numpy(x)).numpy().reshape(len(obs72), ne, dim)
        lo, hi = (a.astype(np.float64) for a in rng[k])
        z64[k] = ((2 * x.astype(np.float64) - hi - lo) / (hi - lo)).reshape(len(obs72), ne, dim)
    return z32, z64


def g3a_units(cfg, ds, instructions):
    """全部单元（原始 / 生成 × O / F / B，每个片段或变体一个）的元数据与观测：生成器，逐个产出
    (来源, 类别, 片段下标, obs72, 被换物体下标或 None)。另返回片段表（原始 528 段 + 生成 1122 条：指令、帧数、K_F、K_B、阶段）。"""
    import h5py
    from cerebel.data.libero_goal import load_variants, variant_obs
    from cerebel.obs.libero_goal import RAW_KEYS, build_obs
    segs = []
    for s in ds.segments:
        segs.append({"source": "orig", "text": instructions[s["instr"]], "n": len(s["obs"]), "KF": 0, "KB": 0, "phase": None,
                     "name": f"{s['task']}/{s['demo']}@{s['start']}"})
    key = {(s["task"], s["demo"], s["start"]): k for k, s in enumerate(ds.segments)}
    orig_var = {"F": [], "B": []}
    check_lv = {}
    with h5py.File(cfg.states_path, "r") as ext:
        for cls, p in (("F", G3A_FIX_ORIG), ("B", G3A_OBJ_ORIG)):
            chunks = []
            with h5py.File(p, "r") as f:
                for task in f:
                    for demo in f[task]:
                        for name, g in f[task][demo].items():
                            k = key[(task, demo, int(g.attrs["start"]))]
                            n = segs[k]["n"]
                            for v in sorted(g, key=lambda x: int(x[1:])):
                                o72 = variant_obs(ext[task][demo], ds.segments[k]["start"], n, **{kk: g[v][kk][()] for kk in g[v].keys()})
                                orig_var[cls].append((k, o72, int(g[v].attrs["object_index"]) if cls == "B" else None))
                                chunks.append(o72)
                                segs[k]["K" + cls] += 1
            ref, _ = load_variants(cfg, ds.segments, p, 2, 42)
            check_lv[cls] = bool(np.array_equal(np.concatenate(chunks), ref) and np.concatenate(chunks).tobytes() == ref.tobytes())
    gen = g3a_gen_demos()
    base = len(segs)
    fixf, objf, dual = h5py.File(G2F_H5, "r"), h5py.File(G2O_H5, "r"), h5py.File(G2D_H5, "r")
    for x in gen:
        g = dual["demos"][x["key"]]
        KF = sum(len(fixf["demos"][x["key"]][j_]) for j_ in fixf["demos"][x["key"]]) if x["key"] in fixf["demos"] else 0
        KB = sum(len(objf["demos"][x["key"]][o]) for o in objf["demos"][x["key"]]) if x["key"] in objf["demos"] else 0
        segs.append({"source": "gen", "text": x["text"], "n": x["T"], "KF": KF, "KB": KB, "phase": g3a_phase_ids(g["segment_id"][()], g["is_interpolated"][()]),
                     "name": x["key"], "boundary": x["boundary"]})

    def it():
        for k, s in enumerate(segs[:base]):
            yield "orig", "O", k, ds.obs72[ds.seg_start[k]:ds.seg_start[k] + s["n"]], None
        for cls in ("F", "B"):
            for k, o72, m in orig_var[cls]:
                yield "orig", cls, k, o72, m
        for gi, x in enumerate(gen):
            k = base + gi
            g = dual["demos"][x["key"]]
            raw = {kk: g[kk][()] for kk in RAW_KEYS}
            yield "gen", "O", k, build_obs(raw), None
            if x["key"] in fixf["demos"]:
                for j_ in fixf["demos"][x["key"]]:
                    for dn, v in fixf["demos"][x["key"]][j_].items():
                        yield "gen", "F", k, build_obs({**raw, "site_pos": v["site_pos"][()], "fixture_qpos": v["fixture_qpos"][()]}), None
            if x["key"] in objf["demos"]:
                for o in objf["demos"][x["key"]]:
                    for sn, v in objf["demos"][x["key"]][o].items():
                        yield "gen", "B", k, build_obs({**raw, "obj_pos": v["obj_pos"][()], "obj_quat": v["obj_quat"][()]}), int(v.attrs["object_index"])
    return segs, it, check_lv, (fixf, objf, dual)


def g3a_weights(segs, expanded, b_on):
    """每个片段每个窗口在某种期望暴露下的 (O, F 整类, B 整类)，生成侧不扩展时为 0。"""
    from cerebel.demogen.exposure import class_split, source_scale
    oi = [k for k, s in enumerate(segs) if s["source"] == "orig"]
    gi = [k for k, s in enumerate(segs) if s["source"] == "gen"]
    q = {t: G3A_Q for t in (I1, I7, I2)} if expanded else {}
    so, sg = source_scale([segs[k]["n"] - 7 for k in oi], [segs[k]["text"] for k in oi], [segs[k]["n"] - 7 for k in gi], [segs[k]["text"] for k in gi], q)
    s = np.zeros(len(segs))
    s[oi], s[gi] = so, sg
    KF = np.array([x["KF"] for x in segs])
    KB = np.array([x["KB"] for x in segs])
    return class_split(s, KF, KB, b_on), s


def g3a_obs(cli):
    """步 3：观测越界审计（现有观测归一化器，原值不截断）。"""
    path = g3a_open("obs")
    t0 = time_now()
    ck, a, cfg, ds, instructions = g3a_dataset("eef_delta", with_aug=False)
    nrm = g3a_ref_normalizer(ck)
    orng, range_ok = g3a_obs_range(ds, nrm)
    segs, it, check_lv, files = g3a_units(cfg, ds, instructions)
    W = {c: g3a_weights(segs, *v)[0] for c, v in G3A_EXPO.items()}
    accs, mcache, swapped = {}, {}, {"orig": [0.0, 0.0], "gen": [0.0, 0.0]}
    for src, cls, k, o72, m in it():
        s = segs[k]
        mk = (s["n"], None) if s["phase"] is None else (s["name"],)
        if mk not in mcache:
            mcache[mk] = g3a_mult(s["n"], cfg, s["phase"])
            if s["phase"] is not None and len(mcache) > 4000:
                mcache.clear()
        M = mcache[mk]
        z = g3a_obs_z(nrm, orng, o72, cfg)
        ci = {"O": 0, "F": 1, "B": 2}[cls]
        K = {"O": 1, "F": max(s["KF"], 1), "B": max(s["KB"], 1)}[cls]
        w = np.array([W[c][ci][k] / K for c in G3A_EXPO])
        accs.setdefault((src, cls), G3AObsAcc()).add(z, M, w)
        if m is not None:                                           # 被换物体的最大 |z|（精确换算；位置 3 维、全部 9 维）
            zz = np.abs(z[1]["objects"][:, m])
            swapped[src][0] = max(swapped[src][0], float(zz[:, :3].max()))
            swapped[src][1] = max(swapped[src][1], float(zz.max()))
    for f_ in files:
        f_.close()
    names = [f"{k}[{j}]" for k, dim, _ in G3A_OBS for j in range(dim)]
    res = {"dims": names, "thresholds": list(G3A_THR), "threshold_labels": list(G3A_THR_LABEL), "phases": list(G3A_PHASES), "measures": list(G3A_MEAS), "exposures": list(G3A_EXPO),
           "range": {k: [v[0].tolist(), v[1].tolist()] for k, v in orng.items()}, "range_reproduces_buffers": range_ok,
           "load_variants_equal": check_lv, "swapped_max_absz": {k: {"pos": v[0], "all9": v[1]} for k, v in swapped.items()}, "pools": {}}
    for (src, cls), A in sorted(accs.items()):
        with np.errstate(invalid="ignore", divide="ignore"):
            res["pools"][f"{src}|{cls}"] = {"units": A.units, "frames": A.frames, "maxabs": A.maxabs.tolist(), "maxabs32": A.maxabs32.tolist(),
                                            "num": A.num.tolist(), "den": A.den.tolist(), "num_any": A.num_any.tolist(), "den_any": A.den_any.tolist()}
    exp = {"range_reproduces_buffers": {k: True for k, _, _ in G3A_OBS}, "load_variants_equal": {"F": True, "B": True}, "swapped_old": 2.802, "swapped_new": 2.870}
    got = {"range_reproduces_buffers": range_ok, "load_variants_equal": check_lv, "swapped_old": round(swapped["orig"][1], 3), "swapped_new": round(swapped["gen"][1], 3)}   # 全部 9 维，保留 3 位小数
    res["check"] = {"expect": exp, "got": got}
    res["ok"] = got == exp
    g3a_finish(path, res, f"观测审计的交叉核对不符（{got} 对 {exp}），停下", t0)


def g3a_exposure(cli):
    """步 4：6 个配置的期望暴露（理论值）：按指令、来源、类别、运动阶段的原始帧数占比、有效窗口占比、期望训练占比；回退率；生成窗口的全局占比。"""
    import h5py
    from cerebel.demogen.exposure import missing_rate
    path = g3a_open("exposure")
    t0 = time_now()
    ck, a, cfg, ds, instructions = g3a_dataset("eef_delta", with_aug=False)
    segs = [{"source": "orig", "text": instructions[s["instr"]], "n": len(s["obs"]), "KF": 0, "KB": 0, "phase": None,
             "name": f"{s['task']}/{s['demo']}@{s['start']}"} for s in ds.segments]
    key = {(s["task"], s["demo"], s["start"]): k for k, s in enumerate(ds.segments)}
    for cls, p in (("F", G3A_FIX_ORIG), ("B", G3A_OBJ_ORIG)):
        with h5py.File(p, "r") as f:
            for task in f:
                for demo in f[task]:
                    for g in f[task][demo].values():
                        segs[key[(task, demo, int(g.attrs["start"]))]]["K" + cls] += len(g)
    gen = g3a_gen_demos()
    with h5py.File(G2F_H5, "r") as ff, h5py.File(G2O_H5, "r") as fo, h5py.File(G2D_H5, "r") as fd:
        for x in gen:
            KF = sum(len(ff["demos"][x["key"]][j_]) for j_ in ff["demos"][x["key"]]) if x["key"] in ff["demos"] else 0
            KB = sum(len(fo["demos"][x["key"]][o]) for o in fo["demos"][x["key"]]) if x["key"] in fo["demos"] else 0
            g = fd["demos"][x["key"]]
            segs.append({"source": "gen", "text": x["text"], "n": x["T"], "KF": KF, "KB": KB, "name": x["key"],
                         "phase": g3a_phase_ids(g["segment_id"][()], g["is_interpolated"][()])})
    win = np.array([s["n"] - 7 for s in segs], dtype=np.float64)
    draws = float(win[[k for k, s in enumerate(segs) if s["source"] == "orig"]].sum())
    orig_missing = [(s["name"], s["text"], int(s["n"] - 7)) for s in segs if s["source"] == "orig" and (s["KF"] == 0 or s["KB"] == 0)]
    gen_missing = [(s["name"], int(s["n"] - 7)) for s in segs if s["source"] == "gen" and (s["KF"] == 0 or s["KB"] == 0)]
    W_by = {t: float(sum(s["n"] - 7 for s in segs if s["source"] == "orig" and s["text"] == t)) for t in (I1, I7, I2)}
    G_by = {t: float(sum(s["n"] - 7 for s in segs if s["source"] == "gen" and s["text"] == t)) for t in (I1, I7, I2)}
    res = {"draws_per_epoch": draws, "orig_missing": orig_missing, "gen_missing": gen_missing, "W": {SHORT[t]: v for t, v in W_by.items()},
           "G": {SHORT[t]: v for t, v in G_by.items()}, "configs": {}}
    for c, (space, expanded, b_on) in G3A_CONFIGS.items():
        (o, f, b), s = g3a_weights(segs, expanded, b_on)
        en = {"O": True, "F": True, "B": b_on}
        rows, tot_f, tot_w = {}, 0.0, 0.0
        ph = {"frames": np.zeros(len(G3A_PHASES)), "windows": np.zeros(len(G3A_PHASES)), "expected": np.zeros(len(G3A_PHASES))}
        for k, sg in enumerate(segs):
            if sg["source"] == "gen" and not expanded:
                continue
            for cls, wv, K in (("O", o, 1), ("F", f, sg["KF"]), ("B", b, sg["KB"])):
                if not en[cls]:
                    continue
                nunits = 1 if cls == "O" else K
                fr, wi, ex = sg["n"] * nunits, win[k] * nunits, wv[k] * win[k]
                r = rows.setdefault(f"{SHORT.get(sg['text'], '#' + str(instructions.index(sg['text'])))}|{sg['source']}|{cls}", [0.0, 0.0, 0.0])
                r[0] += fr
                r[1] += wi
                r[2] += ex
                tot_f += fr
                tot_w += wi
                # 运动阶段：帧按自己的阶段；窗口与期望按窗口起点的阶段
                if sg["phase"] is None:
                    ph["frames"][-1] += fr
                    ph["windows"][-1] += wi
                    ph["expected"][-1] += ex
                else:
                    ph["frames"] += nunits * np.bincount(sg["phase"], minlength=len(G3A_PHASES))
                    wph = np.bincount(sg["phase"][:sg["n"] - 7], minlength=len(G3A_PHASES))
                    ph["windows"] += nunits * wph
                    ph["expected"] += wv[k] * wph
        tot_e = sum(r[2] for r in rows.values())
        cls_share = {cls: sum(r[2] for kk, r in rows.items() if kk.endswith("|" + cls)) / tot_e for cls in ("O", "F", "B")}
        req = {cls: float(sum(s[k] * win[k] * (segs[k]["K" + cls] == 0) for k in range(len(segs))) / draws) for cls in ("F", "B")}   # 不扩展时生成侧 s = 0
        res["configs"][c] = {"action": space, "expanded": expanded, "b_on": b_on,
                             "rows": {kk: {"frames": r[0] / tot_f, "windows": r[1] / tot_w, "expected": r[2] / tot_e, "n_frames": r[0], "n_windows": r[1],
                                           "expected_draws": r[2]} for kk, r in rows.items()},
                             "phase": {kk: (v / v.sum()).tolist() for kk, v in ph.items()}, "phase_counts": {kk: v.tolist() for kk, v in ph.items()},
                             "expected_total": tot_e, "class_share": cls_share, "missing_given_request": req,
                             "gen_share": sum(r[2] for kk, r in rows.items() if "|gen|" in kk) / tot_e,
                             "missing_rate_fn": missing_rate(s, win, [x["KF"] for x in segs], [x["KB"] for x in segs], draws, "F")}
    formula_exp = (94 * 0.5 + 82 + 4831 * 0.5 * 325 / 39380) / 57497
    formula_orig = (94 + 82) / 57497
    w3 = sum(W_by.values())
    res["formula"] = {"missing_expanded": formula_exp, "missing_orig": formula_orig, "orig_share_3instr": w3 / draws, "gen_share_expected": 0.5 * w3 / draws}
    cf = res["configs"]
    exp = {"orig_missing": [["put_the_wine_bottle_on_top_of_the_cabinet/demo_22@0", 94], ["put_the_bowl_on_the_plate/demo_49@0", 82]],
           "gen_missing_windows": 325, "gen_missing_n": 3, "W_#2": 4831.0, "G_#2": 39380.0, "draws": 57497.0,
           "missing_expanded": True, "missing_orig": True, "gen_share": True, "totals": True}
    got = {"orig_missing": sorted([[nm, w_] for nm, _, w_ in orig_missing], key=lambda r: -r[1]), "gen_missing_windows": sum(w_ for _, w_ in gen_missing),
           "gen_missing_n": len(gen_missing), "W_#2": W_by[I2], "G_#2": G_by[I2], "draws": draws,
           "missing_expanded": all(abs(cf[c]["missing_given_request"][cls] - formula_exp) < 1e-12 for c in ("C3", "C4", "C6") for cls in ("F",))
           and abs(cf["C4"]["missing_given_request"]["B"] - formula_exp) < 1e-12,
           "missing_orig": all(abs(cf[c]["missing_given_request"]["F"] - formula_orig) < 1e-12 for c in ("C1", "C2", "C5")),
           "gen_share": all(abs(cf[c]["gen_share"] - res["formula"]["gen_share_expected"]) < 1e-12 for c in ("C3", "C4", "C6")),
           "totals": all(abs(cf[c]["expected_total"] - draws) < 1e-6 for c in cf)}
    res["check"] = {"expect": exp, "got": got}
    res["ok"] = got == exp
    g3a_finish(path, res, f"期望暴露与预期不符（{ {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]} }），停下", t0)


def g3a_r2(cli):
    """步 5：R² 四层（G1 的定义），(d) 层用 exposure.py 的理论权重；与 G1 results.json 比较。"""
    from cerebel.demogen import stats as S
    from cerebel.demogen.exposure import source_scale
    from cerebel.demogen.sources import load_sources
    path = g3a_open("r2")
    t0 = time_now()
    g1 = json.load(open(G1_DIR / "results.json"))
    srcs = g1_sources()
    src_of = {(s["task"], s["demo"]): s for s in srcs}
    orig_all, _, _ = load_sources()
    com = [r for r in g1["rows"] if r["category"] == G1_COMMON]
    res = {"r2": {}}
    texts = (I1, I7, I2)
    for t in texts:
        oa = [x for x in orig_all if x["text"] == t]
        ob = [x for x in oa if (x["task"], x["demo"]) in src_of]
        ct = [r for r in com if r["text"] == t]
        xa, ea = 1000 * np.array([x["x0"] for x in oa]), 1000 * np.array([x["e_tc"] for x in oa])
        xb, eb = 1000 * np.array([x["x0"] for x in ob]), 1000 * np.array([x["e_tc"] for x in ob])
        xc, ec, wc = [], [], []
        for r in ct:
            z = np.load(G1_DIR / "npz" / "common" / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
            s = src_of[(r["task"], r["demo"])]
            xc.append(1000 * z["obj0_new"][:2])
            ec.append(1000 * z["eef_target"][s["t_c"], :2])
            wc.append(s["T"] - 7)
        xc, ec, wc = np.array(xc), np.array(ec), np.array(wc, dtype=np.float64)
        wa = np.array([x["T"] - 7 for x in oa], dtype=np.float64)
        so, sg = source_scale(wa, [t] * len(oa), wc, [t] * len(ct), {t: G3A_Q})   # 每个窗口的理论期望暴露（这条指令内；F、B 不改变 x 与 e）
        w_theory = np.r_[so * wa, sg * wc]
        rd = S.axis_regression_weighted(np.r_[xa, xc], np.r_[ea, ec], w_theory)
        w_g1 = np.r_[(1 - G3A_Q) * wa / wa.sum(), G3A_Q * wc / wc.sum()]
        rd_g1 = S.axis_regression_weighted(np.r_[xa, xc], np.r_[ea, ec], w_g1)
        ra, rb, rc = S.axis_regression(xa, ea), S.axis_regression(xb, eb), S.axis_regression(xc, ec)
        ref = g1["r2"][SHORT[t]]
        res["r2"][SHORT[t]] = {"n": [len(oa), len(ob), len(ct)], "a": ra["r2"].tolist(), "b": rb["r2"].tolist(), "c": rc["r2"].tolist(), "d": rd["r2"].tolist(),
                               "d_g1_formula": rd_g1["r2"].tolist(), "bitwise_d_g1_formula": rd_g1["r2"].tolist() == ref["d"],
                               "g1": {k: ref[k] for k in ("a", "b", "c", "d")},
                               "maxdiff_vs_g1": max(abs(u - v) for L_ in ("a", "b", "c", "d") for u, v in zip(
                                   {"a": ra, "b": rb, "c": rc, "d": rd}[L_]["r2"].tolist(), ref[L_])),
                               "bitwise_d": rd["r2"].tolist() == ref["d"], "bitwise_abc": [ra["r2"].tolist() == ref["a"], rb["r2"].tolist() == ref["b"],
                                                                                         rc["r2"].tolist() == ref["c"]],
                               "theory_side_share": [float((so * wa).sum() / w_theory.sum()), float((sg * wc).sum() / w_theory.sum())],
                               "gate": list(G1_R2_GATE[t]), "ok": [bool(rd["r2"][j] >= G1_R2_GATE[t][j]) for j in range(2)]}
    got = {k: v["maxdiff_vs_g1"] <= 1e-12 for k, v in res["r2"].items()}
    res["check"] = {"expect": {k: True for k in got}, "got": got, "d_rounded": {k: [round(x, 3) for x in v["d"]] for k, v in res["r2"].items()}}
    res["ok"] = all(got.values()) and res["check"]["d_rounded"] == {"#1": [0.539, 0.895], "#7": [0.73, 0.787], "#2": [0.62, 0.902]}
    g3a_finish(path, res, "R² 与 G1 不同，停下", t0)


def cmd_g3a(args):
    step = args.step
    fn = {"start": g3a_start, "action": g3a_action, "obs": g3a_obs, "exposure": g3a_exposure, "r2": g3a_r2, "report": g3a_report}.get(step)
    if fn is None:
        raise SystemExit("g3a 要给 --step start|action|obs|exposure|r2|report")
    return fn(args)


def g3a_report(cli):
    """报告：合并各步的 JSON → runs/demogen/g3a/report.md、results.json（只描述）。"""
    for s in G3A_STEPS:
        p = G3A_DIR / f"{s}.json"
        if not p.exists() or not json.load(open(p))["ok"]:
            raise SystemExit(f"步骤 {s} 没有通过，不出报告")
    if (G3A_DIR / "report.md").exists():
        raise SystemExit("报告已存在，不覆盖")
    J = {s: json.load(open(G3A_DIR / f"{s}.json")) for s in G3A_STEPS}
    st, ac, ob, ex, r2 = (J[s] for s in G3A_STEPS)
    pct = lambda v: f"{100 * v:.2f}%"
    L = ["# 示教生成 v2 · G3a 量程与期望暴露审计\n",
         "设计见 docs/demogen/g3.md（开跑前提交）。只计算、核对、报告：不改训练用的归一化器，不实现采样器，不改训练入口的默认行为，不训练。"
         "\"理论期望\"指按 plan.md 的采样规则算出的期望值；\"实抽\"（每轮洗牌、丢尾 25 个后的实际抽样）留给 G3b。\n",
         "## 1. 起点核对\n"]
    for sp in ("eef_delta", "eef_target"):
        n = st["normalizers"][sp]
        w = st["windows"][sp]
        L.append(f"- {sp}（{n['checkpoint']}，object_names {n['object_names']}，aug {n['aug']}）：按 train_libero.py 的调用重新拟合，10 个缓冲区与 checkpoint 的 policy、ema 两份"
                 f"逐位相同 {n['equal']}（比较 {n['compared']} 项）；放宽的维度 {n['widened']}；训练窗口 {w['train']}（按窗口规则 {w['by_rule']}，片段 {w['segments']}），"
                 f"每个 epoch {w['steps']} 步 × {w['batch']} = {w['used']}，丢尾 {w['dropped']}。")
    g = st["windows"]["generated"]
    L.append(f"- 两个 checkpoint 的观测缓冲区相同 {st['obs_buffers_same']}。生成窗口（{g['demos']} 条，T − 7）：#1 {g['#1']}、#7 {g['#7']}、#2 {g['#2']}，合计 {g['total']}。")
    L.append("\n## 2. 动作量程\n")
    d = ac["delta"]
    L.append(f"**增量（7 维）**：原始训练标签 {d['orig_frames']} 帧，生成训练标签 {ac['n_generated_frames']} 帧（g2_dual {ac['n_generated_demos']} 条的全部 T 帧）。\n")
    L.append("| 维 | 原始 min | 原始 max | 生成 min | 生成 max | 越界 + / −（float32） | 越界 + / −（float64） | 原归一化后 |z| > 1 | 候选 min | 候选 max |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    nm = ("x", "y", "z", "rx", "ry", "rz", "夹爪")
    for k in range(7):
        L.append(f"| {nm[k]} | {d['orig_lo'][k]:.5f} | {d['orig_hi'][k]:.5f} | {d['gen_min'][k]:.5f} | {d['gen_max'][k]:.5f} | "
                 f"{d['exceed_float32']['pos'][k]} / {d['exceed_float32']['neg'][k]} | {d['exceed_float64']['pos'][k]} / {d['exceed_float64']['neg'][k]} | "
                 f"{d['z_gen_over1']['per_dim'][k]} | {d['candidate']['data_lo'][k]:.5f} | {d['candidate']['data_hi'][k]:.5f} |")
    L.append(f"\n- 越界的不同帧：float32 口径 {d['exceed_float32']['frames']} / {ac['n_generated_frames']}，float64 口径 {d['exceed_float64']['frames']}（两种比法逐维相同 "
             f"{ac['check']['delta_float64_same_as_float32']}）；按原归一化器换算后 |z| > 1 的不同帧 {d['z_gen_over1']['frames']}。")
    L.append("- 平移 max|a|：" + " / ".join(f"{v:.4f}" for v in d["gen_absmax"][:3]) + f"；x 负端 {d['gen_min'][0]:.5f}；旋转第 2 维（ry）原上界 {d['orig_hi'][4]:.5f}，生成最大 {d['gen_max'][4]:.5f}。")
    ro = d["roundoff_orig"]
    L.append(f"- float32 仿射往返误差（与数值范围分开）：原始训练标签在自己的归一化器下 |z| 最大超出 1 的量 {ro['max_absz_minus_1']:.3g}（超出 1 的值 {ro['n_over1']} 个），"
             f"反归一化回来的最大误差 {ro['roundtrip_max_err']:.3g}。")
    c = d["candidate"]
    L.append("- 按规则出现越界 → 候选为原始 + 生成训练标签共同拟合（LinearNormalizer.fit，常数规则，放宽 " + str(c["widened"]) + " 维）；原始示教与扩展两组共用。"
             "候选的仿射端点 (±1 − offset) / scale：" + "；".join(f"{nm[k]} [{c['affine_lo'][k]:.6f}, {c['affine_hi'][k]:.6f}]" for k in range(7))
             + f"。平移维的数据端点都在 ±1 以内 {d['translation_within_1']}。只报告候选，不写进训练。")
    L.append("- 增量不另设独立于训练集的评估范围：整条轨迹平移不改变相邻位姿差，现有评估设计也没有另外规定单步幅度。但闭环纠偏可能需要更大的单步，"
             "这里的覆盖检查不能保证闭环时的需求全部覆盖。")
    e = ac["eef_target"]
    L.append(f"\n**EefTarget（10 维）**：原始训练标签 {e['orig_frames']} 帧。越界按训练实际用的 float32 口径（生成标签转成 float32 后对照原始训练标签的 min / max）。\n")
    L.append("| 维 | 原始 min | 原始 max | 生成 min（float32） | 生成 max（float32） | 越界 + / − | 原归一化后生成的最大 |z| | 原始自身的最大 |z| |")
    L.append("|---|---|---|---|---|---|---|---|")
    en = ("x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "夹爪")
    for k in range(10):
        L.append(f"| {en[k]} | {e['orig_lo'][k]:.8f} | {e['orig_hi'][k]:.8f} | {e['gen_min32'][k]:.8f} | {e['gen_max32'][k]:.8f} | "
                 f"{e['exceed_float32']['pos'][k]} / {e['exceed_float32']['neg'][k]} | {e['z_gen_max_absz'][k]:.6f} | {e['z_orig_max_absz'][k]:.6f} |")
    L.append(f"\n- 越界的不同帧 {e['exceed_float32']['frames']}（float64 口径 {e['exceed_float64']['frames']}）。z 上界：原始 {e['z_hi_orig32']!r}，生成 {e['z_hi_gen32']!r}，"
             f"float32 下相等 {e['z_hi_equal_float32']}。旋转 6D 与夹爪维度也在原范围内（见表）。")
    px = e["proxy"]
    L.append(f"- 评估代理：#1、#7、#2 原始训练片段 {px['segments']} 个、{px['frames']} 帧的末端目标位置到原始范围 x、y 四条边的最小距离："
             + "，".join(f"{k} {v:.2f}" for k, v in px["min_dist_mm"].items()) + f" 毫米；最小 {px['min_mm']:.2f} 毫米（{px['min_side']}），"
             f"水平任意方向平移 5 厘米后还剩 {px['after_5cm_mm']:.2f} 毫米 → 覆盖 {px['covered']}。z、旋转、夹爪不变，就是原始训练标签本身。")
    L.append(f"- 结论（按 plan.md 的预设规则）：增量 → {ac['conclusion']['eef_delta']}；EefTarget → {ac['conclusion']['eef_target']}。"
             "**增量共同拟合、EefTarget 沿用，这种不对称是 plan.md 预设规则在数据上的结果，不是选择。**")
    # ---------------- 观测 ----------------
    L.append("\n## 3. 观测越界（现有观测归一化器；原值不截断）\n")
    dims = ob["dims"]
    pools = ob["pools"]
    pname = {"orig|O": "原始 O", "orig|F": "原始 F", "orig|B": "原始 B", "gen|O": "生成 O", "gen|F": "生成 F", "gen|B": "生成 B"}
    order = ["orig|O", "orig|F", "orig|B", "gen|O", "gen|F", "gen|B"]
    L.append("**逐维最大 |z|**（不加权，全部帧；set 模态的元素摊平）。|z| 按拟合范围 [lo, hi] 精确换算（float64）：z = (2x − hi − lo) / (hi − lo)，"
             f"这个范围换算出的 scale、offset 与参照缓冲区逐位相同 {ob['range_reproduces_buffers']}。策略实际看到的是 float32 仿射的值，范围端点上会多出几个 ulp，单列。\n")
    L.append("| 来源 × 类别 | 单元数 | 帧数 | 越出拟合范围的维（最大 |z|） | 范围内、float32 仿射后 > 1 的维（float32 的最大 |z|） |")
    L.append("|---|---|---|---|---|")
    for pk in order:
        P_ = pools[pk]
        big = [f"{dims[i]} {v:.3f}" for i, v in enumerate(P_["maxabs"]) if v > 1]
        rnd = [f"{dims[i]} {P_['maxabs32'][i]:.7f}" for i, v in enumerate(P_["maxabs"]) if v <= 1 < P_["maxabs32"][i]]
        L.append(f"| {pname[pk]} | {P_['units']} | {P_['frames']} | " + ("；".join(big) or "—") + " | " + ("；".join(rnd) or "—") + " |")
    sw = ob["swapped_max_absz"]
    L.append(f"\n- 交叉核对：被换物体（B 变体里被换的那个）在现有归一化器下的最大 |z|：旧 B {sw['orig']['all9']:.4f}（位置 {sw['orig']['pos']:.4f}），"
             f"新 B {sw['gen']['all9']:.4f}（位置 {sw['gen']['pos']:.4f}）。原始 F、B 的观测与 load_variants 逐位相同 {ob['load_variants_equal']}。")
    L.append("- S1 投放框不是观测归一化器，这里没有拿它当范围。")
    ci = ob["exposures"].index("C4")
    mods = [k for k, _, _ in G3A_OBS]
    L.append("\n**按期望暴露加权的尾部比例**（C4 的期望暴露：扩展、F、B 都开；每个模态\"任一维、任一元素超出\"的样本槽占比；> 1 / > 1.5 / > 2，按拟合范围精确换算；"
             "括号里是 float32 仿射后 > 1，含端点上的舍入）\n")
    L.append("| 来源 × 类别 | 口径 | " + " | ".join(mods) + " |")
    L.append("|---|---|" + "---|" * len(mods))
    for pk in order:
        P_ = pools[pk]
        for mi, mname in enumerate(G3A_MEAS):
            num = np.array(P_["num_any"])[ci, mi].sum(0)            # [thr, 4]（各阶段合计）
            den = np.array(P_["den_any"])[ci, mi].sum()
            if den == 0:
                continue
            L.append(f"| {pname[pk]} | {mname} | " + " | ".join(" / ".join(pct(num[t, kk] / den) for t in (1, 2, 3)) + f"（{pct(num[0, kk] / den)}）"
                                                               for kk in range(len(mods))) + " |")
    L.append("\n**逐维**（C4 的期望暴露，观测槽口径，> 1 / > 1.5 / > 2；set 模态按元素计；只列有非零的维）\n")
    L.append("| 维 | " + " | ".join(pname[pk] for pk in order) + " |")
    L.append("|---|" + "---|" * len(order))
    for i, dn in enumerate(dims):
        cells, nz = [], False
        for pk in order:
            num = np.array(pools[pk]["num"])[ci, 1, :, :, i].sum(0)
            den = np.array(pools[pk]["den"])[ci, 1, :, i].sum()
            v = num / den if den else np.zeros(len(G3A_THR))
            nz = nz or bool(v[1] > 0)
            cells.append(" / ".join(pct(v[t]) for t in (1, 2, 3)))
        if nz:
            L.append(f"| {dn} | " + " | ".join(cells) + " |")
    L.append("\n- 维的名字：objects[0..2] 位置 x、y、z，objects[3..8] 6D 朝向；sites[0..2] 位置；fixture 上 / 中 / 下抽屉、旋钮；proprio[0..2] 末端位置，[3..8] 6D，[9..10] 夹爪。")
    L.append("\n**各配置合计**（全部来源 × 类别按期望暴露合在一起；观测槽口径；任一维超出 1 / 1.5 / 2 的比例；C5 同 C2、C6 同 C4）\n")
    L.append("| 期望暴露 | " + " | ".join(mods) + " |")
    L.append("|---|" + "---|" * len(mods))
    for c_ in ob["exposures"]:
        cj = ob["exposures"].index(c_)
        num = sum(np.array(pools[pk]["num_any"])[cj, 1].sum(0) for pk in order)
        den = sum(np.array(pools[pk]["den_any"])[cj, 1].sum() for pk in order)
        L.append(f"| {c_} | " + " | ".join(" / ".join(pct(num[t, kk] / den) for t in (1, 2, 3)) for kk in range(len(mods))) + " |")
    L.append("\n**运动阶段分层**（C4 的期望暴露，观测槽口径，生成 O / F / B 合在一起；原始片段没有阶段标注，单列；任一维超出 1 / 1.5 / 2）\n")
    L.append("| 阶段 | 期望占比（观测槽） | " + " | ".join(mods) + " |")
    L.append("|---|---|" + "---|" * len(mods))
    tot_den = sum(np.array(pools[pk]["den_any"])[ci, 1].sum() for pk in order)
    for p_i, p_n in enumerate(G3A_PHASES):
        sel = [pk for pk in order if (pk.startswith("gen") if p_i < 6 else pk.startswith("orig"))]
        num = sum(np.array(pools[pk]["num_any"])[ci, 1, p_i] for pk in sel)
        den = sum(np.array(pools[pk]["den_any"])[ci, 1, p_i] for pk in sel)
        if den == 0:
            continue
        L.append(f"| {p_n if p_i < 6 else '原始（无阶段标注）'} | {pct(den / tot_den)} | " + " | ".join(" / ".join(pct(num[t, kk] / den) for t in (1, 2, 3))
                                                                                                  for kk in range(len(mods))) + " |")
    L.append("\n- 逐维、逐阶段、三种口径、四种期望暴露的全部数字在 results.json（obs.pools 的 num / den，维度顺序见 dims）。")
    # ---------------- 期望暴露 ----------------
    L.append("\n## 4. 期望暴露（理论值）\n")
    fm = ex["formula"]
    L.append(f"- 每个 epoch 的抽取次数 {ex['draws_per_epoch']:.0f}。原始里缺 F、B 的片段：" + "、".join(f"{a_}（{w_} 个窗口）" for a_, _, w_ in ex["orig_missing"])
             + f"；生成里缺两类的：{len(ex['gen_missing'])} 条终态边界示教，{sum(w_ for _, w_ in ex['gen_missing'])} 个窗口。")
    L.append(f"- 请求某个启用类别时的理论缺失率：扩展 {pct(ex['configs']['C4']['missing_given_request']['F'])}（公式 {pct(fm['missing_expanded'])}），"
             f"不扩展 {pct(ex['configs']['C2']['missing_given_request']['F'])}（公式 {pct(fm['missing_orig'])}）。")
    L.append(f"- #1、#7、#2 占原始训练窗口 {pct(fm['orig_share_3instr'])}；扩展时生成窗口的理论全局占比 {pct(ex['configs']['C4']['gen_share'])}（{pct(fm['gen_share_expected'])}）。")
    L.append("\n| 配置 | 动作 | 扩展 | B | O / F / B 的理论期望占比 | 生成窗口占比 | 缺失率（请求 F 时） |")
    L.append("|---|---|---|---|---|---|---|")
    for c_, v in ex["configs"].items():
        L.append(f"| {c_} | {v['action']} | {'是' if v['expanded'] else '否'} | {'开' if v['b_on'] else '关'} | "
                 + " / ".join(pct(v["class_share"][k]) for k in ("O", "F", "B")) + f" | {pct(v['gen_share'])} | {pct(v['missing_given_request']['F'])} |")
    for c_ in ("C2", "C4"):
        v = ex["configs"][c_]
        L.append(f"\n**{c_}（{'扩展' if v['expanded'] else '原始示教'}，B {'开' if v['b_on'] else '关'}）按指令 × 来源 × 类别**：原始帧数占比 / 有效窗口占比 / 理论期望占比"
                 f"（{'C6 与之相同' if c_ == 'C4' else 'C5 与之相同'}；其余配置见 results.json）\n")
        L.append("| 指令 | 来源 | O | F | B |")
        L.append("|---|---|---|---|---|")
        keys = sorted({kk.rsplit("|", 1)[0] for kk in v["rows"]}, key=lambda s_: (int(s_.split("|")[0][1:]) if s_.split("|")[0][1:].isdigit() else 99, s_))
        for kk in keys:
            cells = []
            for cls in ("O", "F", "B"):
                r = v["rows"].get(f"{kk}|{cls}")
                cells.append("—" if r is None else f"{pct(r['frames'])} / {pct(r['windows'])} / {pct(r['expected'])}")
            a_, s_ = kk.split("|")
            L.append(f"| {a_} | {'原始' if s_ == 'orig' else '生成'} | " + " | ".join(cells) + " |")
    L.append("\n**运动阶段**（原始帧数占比 / 有效窗口占比 / 理论期望占比；窗口按起点帧的阶段）\n")
    L.append("| 配置 | " + " | ".join(G3A_PHASES[:6]) + " | 原始（无标注） |")
    L.append("|---|" + "---|" * 7)
    for c_, v in ex["configs"].items():
        L.append(f"| {c_} | " + " | ".join(" / ".join(pct(v["phase"][kk][p_]) for kk in ("frames", "windows", "expected")) for p_ in range(7)) + " |")
    # ---------------- R² ----------------
    L.append("\n## 5. R²（G1 的定义；(d) 层用理论期望暴露加权）\n")
    L.append("| 指令 | 轴 | (a) 原始训练示教 | (b) P3 筛选后的来源 | (c) G1 共同合格 | (d) 理论权重 | G1 报告的 (d) | 门槛 | 达到 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in (I1, I7, I2):
        v = r2["r2"][SHORT[t]]
        for j, ax in enumerate("XY"):
            L.append(f"| {SHORT[t]} | {ax} | {v['a'][j]:.3f}（n {v['n'][0]}） | {v['b'][j]:.3f}（n {v['n'][1]}） | {v['c'][j]:.3f}（n {v['n'][2]}） | {v['d'][j]:.3f} | "
                     f"{v['g1']['d'][j]:.3f} | {v['gate'][j]} | {'是' if v['ok'][j] else '**否**'} |")
    L.append("\n- 与 G1 results.json 的最大差：" + "，".join(f"{k} {v['maxdiff_vs_g1']:.1e}" for k, v in r2["r2"].items())
             + "；(d) 逐位相同：" + "，".join(f"{k} {v['bitwise_d']}" for k, v in r2["r2"].items())
             + "；(a)(b)(c) 逐位相同：" + "，".join(f"{k} {all(v['bitwise_abc'])}" for k, v in r2["r2"].items())
             + "；用 G1 自己的权重写法（两侧先各自归一化）时 (d) 逐位相同：" + "，".join(f"{k} {v['bitwise_d_g1_formula']}" for k, v in r2["r2"].items())
             + "。理论权重写法与 G1 写法只差浮点运算顺序。")
    L.append("- 理论权重下两侧的份额（原始 / 生成）：" + "，".join(f"{k} {v['theory_side_share'][0]:.4f} / {v['theory_side_share'][1]:.4f}" for k, v in r2["r2"].items())
             + "。F、B 不改变 x 与 e，按示教合计。")
    L.append("- #1 X 未达门槛（0.539 < 0.579），按 G1 的条件式预登记：#1 不触发\"已充分扩展仍不能稳定获得跟随\"的判据，不改 q。")
    L.append("\n## 6. 成本\n")
    L.append("- 墙钟：" + "，".join(f"{s} {J[s].get('seconds', 0):.0f} 秒" for s in G3A_STEPS) + "。")
    L.append("\n口径：只描述；不设新门；不改训练行为。")
    data = {s: J[s] for s in G3A_STEPS}
    write(G3A_DIR, L, data)


# ======================================================================
# G3b：采样器实现与验证（docs/demogen/g3.md"G3b 采样器实现与验证的设计"）
# ======================================================================
G3B_DIR = OUT / "g3b"
G3B_STEPS = ("synth", "index", "real", "smoke")
G3B_SEEDS = (0, 1, 2)
G3B_EPOCHS = 100
G3B_BS = 64
G3B_PAIRS_B = (("C1", "C2"), ("C3", "C4"))                          # (B 关, B 开)
G3B_PAIRS_X = (("C1", "C3"), ("C2", "C4"), ("C5", "C6"))            # (原始, 扩展)
G3B_SAME = (("C2", "C5"), ("C4", "C6"))                             # 样本键应逐位相同
G3B_EXPANDED = ("C3", "C4", "C6")
G3B_SMOKE = ("C4", "C6")
G3B_SMOKE_STEPS = 300
G3B_NPH = len(G3A_PHASES)                                           # 7：A、B、C × 插值与否，加"无标注"（原始片段）
G3B_M = 6 * len(G3B_SEEDS) * 11 * 2 * 3 * G3B_NPH                   # 联合格数 8316（含空格）
G3B_LR_SHOW = (0, 999, 1000, 44_900, 45_400, 89_799)                # 首步、warm-up 结束、衰减起点、总步数中点、衰减中点、末步
G3B_FALLBACK_ORIG = (("put_the_wine_bottle_on_top_of_the_cabinet", "demo_22"), ("put_the_bowl_on_the_plate", "demo_49"))


def g3b_rel(p):
    """仓库内的路径写成相对路径（输出目录在仓库外时原样）。"""
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def g3b_open(step):
    """每一步的输出路径：第一步建立 runs/demogen/g3b/（已存在就拒绝）；之后各步要求前面的步骤都已通过、自己的输出不存在。"""
    path = G3B_DIR / f"{step}.json"
    if step == G3B_STEPS[0]:
        if G3B_DIR.exists():
            raise SystemExit(f"{G3B_DIR} 已存在，不覆盖")
        G3B_DIR.mkdir(parents=True)
        return path
    for s in G3B_STEPS[:G3B_STEPS.index(step)]:
        p = G3B_DIR / f"{s}.json"
        if not p.exists() or not json.load(open(p))["ok"]:
            raise SystemExit(f"前面的步骤 {s} 没有通过，停下")
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    return path


def g3b_args(name):
    """与训练入口相同的参数核对：参照超参数 + --mix name，经 check_args 补上 action_space、lr_total_steps → 命名空间。"""
    import types
    from cerebel.data.demogen_mix import check_args
    from cerebel.demogen import sampler as MS
    a = types.SimpleNamespace(**MS.HPARAMS, aug=None, state_noise=0.0, action_space=None, mix=name, seed=0)
    check_args(a)
    return a


def g3b_bases():
    """两种动作表示的原始训练集与验证集，按训练入口的调用构造 → {动作表示: (cfg, 训练集, 验证集, 指令表)}。"""
    from cerebel.config import Config
    from cerebel.data.libero_goal import LiberoGoalTokenDataset, load_segments
    from cerebel.policies.loading import policy_action_spec
    out = {}
    for space, name in (("eef_target", "C4"), ("eef_delta", "C6")):
        a = g3b_args(name)
        cfg = Config(n_obs_steps=a.n_obs_steps, horizon=a.horizon, n_action_steps=a.n_action_steps, action_dim=policy_action_spec(a).dim)
        segments, instructions, _ = load_segments(cfg, a.action_space)
        kw = dict(n_val_demos=a.n_val_demos, seed=a.split_seed, object_names=a.object_names, segments=segments, instructions=instructions)
        tr = LiberoGoalTokenDataset(cfg, train=True, state_noise=a.state_noise, aug_path=a.aug, **kw)
        va = LiberoGoalTokenDataset(cfg, train=False, **kw)
        out[space] = (cfg, tr, va, instructions)
    return out


def g3b_sources(bases, load):
    """6 个配置的 MixSource（与训练入口相同的构造）。"""
    from cerebel.data.demogen_mix import MixSource
    from cerebel.demogen import sampler as MS
    out = {}
    for c, (space, _, _) in MS.CONFIGS.items():
        cfg, tr, _, instructions = bases[space]
        out[c] = MixSource(cfg, c, tr, instructions, 2, 42, load=load)
    return out


def g3b_indep(base, gen_keys):
    """独立于采样表的可用性与阶段（G3a 的计数写法，直接读文件）：
    原始片段的 [K_F, K_B]（按（任务, 示教, 起点）从 libero_goal_states_aug / objaug 数），
    生成示教的 [K_F, K_B]（按键从 g2_fix、g2_obj 数）、指令文本、长度 T 与逐帧阶段（g2_dual 的 segment_id、is_interpolated）。"""
    import h5py
    key = {(s["task"], s["demo"], s["start"]): k for k, s in enumerate(base.segments)}
    oK = np.zeros((len(base.segments), 2), np.int64)
    for c, p in enumerate((G3A_FIX_ORIG, G3A_OBJ_ORIG)):
        with h5py.File(p, "r") as f:
            for task in f:
                for demo in f[task]:
                    for g in f[task][demo].values():
                        oK[key[(task, demo, int(g.attrs["start"]))], c] += len(g)
    gK, gtext, gT, gph = np.zeros((len(gen_keys), 2), np.int64), [], [], []
    with h5py.File(G2F_H5, "r") as ff, h5py.File(G2O_H5, "r") as fo, h5py.File(G2D_H5, "r") as fd:
        for d, k in enumerate(gen_keys):
            gK[d, 0] = sum(len(ff["demos"][k][j]) for j in ff["demos"][k]) if k in ff["demos"] else 0
            gK[d, 1] = sum(len(fo["demos"][k][o]) for o in fo["demos"][k]) if k in fo["demos"] else 0
            g = fd["demos"][k]
            gtext.append(str(g.attrs["instruction"]))
            gT.append(int(g.attrs["T"]))
            gph.append(g3a_phase_ids(g["segment_id"][()], g["is_interpolated"][()]))
    return oK, gK, gtext, gT, gph


class G3BRef:
    """索引流核对用的独立参照：按设计重新写出的生成池、每个窗口的阶段、可用性与每次抽取命中各格的概率（不调用采样器代码）。"""

    def __init__(self, base, instructions, gen_keys):
        from cerebel.demogen.exposure import class_split
        self.W = len(base)
        self.instructions = list(instructions)
        self.oK, self.gK, gtext, self.gT, self.gph = g3b_indep(base, gen_keys)
        self.ginstr = np.array([self.instructions.index(t) for t in gtext])
        self.seg_instr = np.array([s["instr"] for s in base.segments])
        self.win_instr = np.asarray(base.window_instr)
        self.win_seg = np.asarray(base.window_seg)
        self.win_t = base.obs_idx[:, -1] - base.seg_start[base.window_seg]
        self.three = [self.instructions.index(t) for t in (I1, I7, I2)]
        nw = [T - 7 for T in self.gT]
        self.gfirst = np.cumsum([0] + nw)[:-1]
        self.G = int(sum(nw))
        self.gwin_unit = np.repeat(np.arange(len(nw)), nw)
        self.gwin_t = np.concatenate([np.arange(n) for n in nw])
        self.gwin_phase = np.concatenate([self.gph[d][:n] for d, n in enumerate(nw)])
        self.pool = {k: np.flatnonzero(self.ginstr[self.gwin_unit] == k) for k in self.three}   # 指令 k 的生成窗口（按示教顺序、t 递增）
        self.class_split = class_split

    def q(self, expanded):
        q = np.zeros(len(self.instructions))
        if expanded:
            q[self.three] = G3A_Q
        return q

    def probs(self, expanded, b_on):
        """每次抽取（位置上的原始窗口为 w）命中格 (指令, 来源, 实际类别, 阶段) 的概率的组成：
        原始分支 po[片段, 类别] = (1 − q_k) · P_类别(片段)（阶段 = 无标注）；生成分支 pg[指令, 类别, 阶段] = q_k · Σ_池 (1/G_k) · P_类别(示教) · [阶段]。"""
        q = self.q(expanded)
        o, f, b = self.class_split(np.ones(len(self.oK)), self.oK[:, 0], self.oK[:, 1], b_on)
        po = (1 - q[self.seg_instr])[:, None] * np.stack([o, f, b], 1)
        go, gf, gb = self.class_split(np.ones(len(self.gK)), self.gK[:, 0], self.gK[:, 1], b_on)
        Pg = np.stack([go, gf, gb], 1)                              # [示教, 类别]
        pg = np.zeros((len(self.instructions), 3, G3B_NPH))
        for k in self.three:
            if not q[k]:
                continue
            w = self.pool[k]
            for c in range(3):
                pg[k, c] = q[k] * np.bincount(self.gwin_phase[w], weights=Pg[self.gwin_unit[w], c], minlength=G3B_NPH) / len(w)
        return po, pg

    def regen(self, seed, epoch):
        """按键另行生成这一轮的 5 条随机向量（核对用，不调用采样器代码）。"""
        r = lambda p: np.random.default_rng([2026, 4, int(seed), p, int(epoch)])
        return (r(0).permutation(self.W), *(r(p).random(self.W) for p in (1, 2, 3, 4)))

    def rule(self, perm, u_src, u_gen, u_cls, u_in, expanded, b_on):
        """按设计独立写出的抽签规则 → (来源, 单元, t, 请求, 实际, 变体)，各 [W]。只用于逐次核对采样器的输出。"""
        q = self.q(expanded)
        k = self.win_instr[perm]
        src = (u_src < q[k]).astype(np.int64)
        unit, t = self.win_seg[perm].copy(), self.win_t[perm].copy()
        for kk in self.three:
            sel = (src == 1) & (k == kk)
            g = self.pool[kk][np.floor(u_gen[sel] * len(self.pool[kk])).astype(np.int64)]
            unit[sel], t[sel] = self.gwin_unit[g], self.gwin_t[g]
        req = np.where(u_cls < 1 / 3, 0, np.where(u_cls < 2 / 3, 1, 2 if b_on else 0))
        K = np.ones((len(perm), 3), np.int64)
        K[src == 0, 1:] = self.oK[unit[src == 0]]
        K[src == 1, 1:] = self.gK[unit[src == 1]]
        act = np.where(K[np.arange(len(perm)), req] > 0, req, 0)
        var = np.floor(u_in * K[np.arange(len(perm)), act]).astype(np.int64)
        return src, unit, t, req, act, var

    def instr_phase(self, keys):
        """消费的样本键 → (指令, 阶段)：指令取单元的指令，阶段取生成窗口 t 帧的阶段（原始为"无标注"）。"""
        src, unit, t = keys[:, 2], keys[:, 3], keys[:, 4]
        ins = np.where(src == 0, self.seg_instr[np.where(src == 0, unit, 0)], self.ginstr[np.where(src == 1, unit, 0)])
        gw = np.where(src == 1, self.gfirst[np.where(src == 1, unit, 0)] + t, 0)
        ph = np.where(src == 1, self.gwin_phase[gw], G3B_NPH - 1)
        return ins, ph, gw


def g3b_bernstein(N, mu, V, M):
    """排查线：|N − μ| > √(2VL) + 2L/3（L = ln(2M/0.01)）即越线；V = 0 的格必须 N = μ。→ (每格的阈值, 是否通过)。"""
    L = math.log(2 * M / 0.01)
    thr = np.sqrt(2 * V * L) + 2 * L / 3
    ok = np.where(V == 0, N == mu, np.abs(N - mu) <= thr)
    return thr, ok, L


def g3b_synth(cli):
    """第 1 关：合成小例（tests/test_mix_sampler.py 的逐例结果，另跑一遍 pytest）。"""
    import subprocess
    path = g3b_open("synth")
    t0 = time_now()
    out = G3B_DIR / "synth_cases.json"
    env = {**__import__("os").environ, "PYTHONNOUSERSITE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    r1 = subprocess.run([sys.executable, "tests/test_mix_sampler.py", "--json", str(out)], cwd=ROOT, capture_output=True, text=True, env=env)
    r2 = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_mix_sampler.py"], cwd=ROOT, capture_output=True, text=True, env=env)
    cases = json.load(open(out))
    res = {"cases_file": g3b_rel(out), "script_returncode": r1.returncode, "script_stdout": r1.stdout.strip().splitlines(),
           "pytest_returncode": r2.returncode, "pytest_tail": r2.stdout.strip().splitlines()[-1:],
           "per_case": {k: v["ok"] for k, v in cases["cases"].items()}}
    res["ok"] = r1.returncode == 0 and r2.returncode == 0 and cases["ok"] and all(res["per_case"].values())
    g3a_finish(path, res, f"合成小例有不同（{res['per_case']}），停下", t0)


def g3b_lr():
    """学习率：训练入口的同一套优化器（TransformerDiffusionPolicy.make_optimizer，作用在占位模块上）与调度（cerebel.policies.schedule），
    6 个配置各走完总步数，用 step 前钩子记下每步实际用的学习率，与 cosine_lr(s, 89800, 1000) × 1e-4 逐位比较；--max_steps 300 为前缀。"""
    import torch
    from cerebel.demogen import sampler as MS
    from cerebel.policies.diffusion import TransformerDiffusionPolicy
    from cerebel.policies.schedule import cosine_lr, lr_scheduler

    def inline(s, total, warm):                                     # 按设计另写的公式（不调用包里的 cosine_lr）
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))

    def run(a, n):
        ph = torch.nn.Module()
        ph.w, ph.b = torch.nn.Parameter(torch.zeros(2, 2)), torch.nn.Parameter(torch.zeros(2))
        opt = TransformerDiffusionPolicy.make_optimizer(ph, lr=a.lr)
        sched = lr_scheduler(opt, a.lr_total_steps, a.warmup)
        seen = []
        opt.register_step_pre_hook(lambda o, args, kwargs: seen.append([g["lr"] for g in o.param_groups]))
        for _ in range(n):
            ph.w.grad, ph.b.grad = torch.ones(2, 2), torch.ones(2)
            opt.step()
            sched.step()
        assert all(len(set(x)) == 1 for x in seen), "两个参数组的学习率不同"
        return [x[0] for x in seen], len(opt.param_groups)

    out = {}
    for c in MS.CONFIGS:
        a = g3b_args(c)
        total = a.lr_total_steps
        lr, ngroups = run(a, total)
        ref = [cosine_lr(s, MS.TOTAL_STEPS, 1000) * 1e-4 for s in range(MS.TOTAL_STEPS)]
        ref2 = [inline(s, 89_800, 1000) * 1e-4 for s in range(89_800)]
        pre, _ = run(a, G3B_SMOKE_STEPS)
        out[c] = {"total": total, "epochs_x_steps": a.epochs * (57497 // a.bs), "param_groups": ngroups, "n": len(lr),
                  "bitwise_cosine_lr": lr == ref, "bitwise_inline": lr == ref2, "prefix_300": pre == lr[:G3B_SMOKE_STEPS],
                  "show": {str(s): lr[s] for s in G3B_LR_SHOW}, "max_abs_diff": max(abs(x - y) for x, y in zip(lr, ref)),
                  "sha256": __import__("hashlib").sha256(np.array(lr, dtype="<f8").tobytes()).hexdigest()}
    same = len({v["sha256"] for v in out.values()}) == 1
    ok = same and all(v["total"] == 89_800 == v["epochs_x_steps"] and v["n"] == 89_800 and v["bitwise_cosine_lr"] and v["bitwise_inline"]
                      and v["prefix_300"] for v in out.values())
    return {"configs": out, "same_across_configs": same, "ok": ok}


def g3b_index(cli):
    """第 2 关：全预算索引流（3 个种子 × 6 个配置 × 100 个 epoch；与训练同一个采样器）。"""
    import torch
    from cerebel.demogen import sampler as MS
    path = g3b_open("index")
    t0 = time_now()
    bases = g3b_bases()
    srcs = g3b_sources(bases, load=False)
    instructions = bases["eef_target"][3]
    base = bases["eef_target"][1]
    W, m = len(base), MS.n_consumed(len(base), G3B_BS)
    gen_keys = [x["key"] for x in srcs["C4"].gen]
    ref = G3BRef(base, instructions, gen_keys)
    res = {"W": W, "consumed": m, "dropped": W - m, "M": G3B_M, "gen_units": len(gen_keys), "gen_windows": ref.G}
    # ---------- 采样表：两种动作表示相同；与独立计数相同 ----------
    tb = {c: srcs[c].tables for c in srcs}
    eq = lambda a, b: a is None and b is None or (a is not None and b is not None and np.array_equal(a, b))
    arr = ("orig_instr", "orig_unit", "orig_t", "orig_K")
    garr = ("gen_instr", "gen_unit", "gen_t", "gen_K")
    res["tables"] = {
        "C2_eq_C5": all(eq(getattr(tb["C2"], x), getattr(tb["C5"], x)) for x in arr),
        "C4_eq_C6": all(eq(getattr(tb["C4"], x), getattr(tb["C6"], x)) for x in arr + garr),
        "gen_keys_C6": [x["key"] for x in srcs["C6"].gen] == gen_keys and [x["key"] for x in srcs["C3"].gen] == gen_keys,
        "orig_K_vs_indep": bool(np.array_equal(tb["C2"].orig_K[:, 1:], ref.oK)),
        "orig_KF_C1_vs_indep": bool(np.array_equal(tb["C1"].orig_K[:, 1], ref.oK[:, 0])),
        "gen_K_vs_indep": bool(np.array_equal(tb["C4"].gen_K[:, 1:], ref.gK)),
        "gen_KF_C3_vs_indep": bool(np.array_equal(tb["C3"].gen_K[:, 1], ref.gK[:, 0])),
        "gen_windows_vs_indep": bool(np.array_equal(tb["C4"].gen_unit, ref.gwin_unit) and np.array_equal(tb["C4"].gen_t, ref.gwin_t)),
        "gen_instr_vs_indep": bool(np.array_equal(tb["C4"].gen_instr, ref.ginstr[ref.gwin_unit])),
        "orig_windows_vs_dataset": bool(np.array_equal(tb["C4"].orig_unit, ref.win_seg) and np.array_equal(tb["C4"].orig_t, ref.win_t)
                                        and np.array_equal(tb["C4"].orig_instr, ref.win_instr)),
        "pool_sizes": {SHORT[instructions[k]]: int(len(ref.pool[k])) for k in ref.three},
        "orig_missing_FB": [base.segments[u]["task"] + "/" + base.segments[u]["demo"] for u in np.flatnonzero((ref.oK == 0).any(1))],
        "gen_missing_FB": [gen_keys[d] for d in np.flatnonzero((ref.gK == 0).any(1))]}
    configs = list(MS.CONFIGS)
    S_ = len(G3B_SEEDS)
    ncell = 11 * 2 * 3 * G3B_NPH
    N = np.zeros((len(configs), S_, ncell), np.int64)                # [配置, 种子, (指令, 来源, 实际, 阶段)]
    RAF = np.zeros((len(configs), S_, 11, 2, 3, 3), np.int64)       # [配置, 种子, 指令, 来源, 请求, 实际]
    cw = np.zeros((len(configs), S_, W), np.int64)                  # 每个原始窗口被消费的次数
    u_orig = np.zeros((len(configs), S_, len(base.segments)), np.int64)   # 每个原始片段 / 生成示教被抽的次数（R²）
    u_gen = np.zeros((len(configs), S_, len(gen_keys)), np.int64)
    drawn = np.zeros((len(configs), S_, ref.G), bool)
    digests = {c: {s: [] for s in G3B_SEEDS} for c in configs}
    hard = {"perm_complete": True, "perm_matches_regen": True, "j_column": True, "b_off_zero_B": True, "instr_consistent": True}
    inv = {"same_keys": {f"{a}={b}": True for a, b in G3B_SAME}, "perm_same_all": True, "orig_configs_all_orig": True,
           "B_pairs": {f"{a}/{b}": True for a, b in G3B_PAIRS_B}, "X_pairs": {f"{a}/{b}": True for a, b in G3B_PAIRS_X},
           "gen_seq_C3_C4_C6": True, "rule_regen": {c: True for c in configs}}
    bpair_n = {f"{a}/{b}": 0 for a, b in G3B_PAIRS_B}
    xpair_n = {f"{a}/{b}": [0, 0] for a, b in G3B_PAIRS_X}          # 来源不同的抽取数，其中实际类别因回退而不同的数
    L5 = list(MS.LOAD_COLS)
    for si, s in enumerate(G3B_SEEDS):
        for e in range(G3B_EPOCHS):
            K = {c: MS.epoch_keys(tb[c], c, instructions, s, e) for c in configs}
            perm, us, ug, uc, ui = ref.regen(s, e)
            for ci, c in enumerate(configs):
                k = K[c]
                _, expanded, b_on = MS.CONFIGS[c]
                hard["perm_complete"] &= bool(np.array_equal(np.sort(k[:, 1]), np.arange(W)))
                hard["perm_matches_regen"] &= bool(np.array_equal(k[:, 1], perm))
                hard["j_column"] &= bool(np.array_equal(k[:, 0], np.arange(W)))
                rr = ref.rule(perm, us, ug, uc, ui, expanded, b_on)
                inv["rule_regen"][c] &= all(bool(np.array_equal(k[:, col], v)) for col, v in zip((2, 3, 4, 5, 6, 7), rr))
                kc = k[:m]
                if not b_on:
                    hard["b_off_zero_B"] &= bool((kc[:, 5] != 2).all() and (kc[:, 6] != 2).all())
                ins, ph, gw = ref.instr_phase(kc)
                hard["instr_consistent"] &= bool(np.array_equal(ins, ref.win_instr[kc[:, 1]]))
                src, act, req = kc[:, 2], kc[:, 6], kc[:, 5]
                N[ci, si] += np.bincount(((ins * 2 + src) * 3 + act) * G3B_NPH + ph, minlength=ncell)
                RAF[ci, si] += np.bincount((((ins * 2 + src) * 3 + req) * 3 + act), minlength=11 * 18).reshape(11, 2, 3, 3)
                cw[ci, si] += np.bincount(kc[:, 1], minlength=W)
                u_orig[ci, si] += np.bincount(kc[src == 0, 3], minlength=len(base.segments))
                u_gen[ci, si] += np.bincount(kc[src == 1, 3], minlength=len(gen_keys))
                drawn[ci, si, gw[src == 1]] = True
                digests[c][s].append(MS.keys_sha256(kc))
            # ---------- 配对不变量（全部位置） ----------
            for a_, b_ in G3B_SAME:
                inv["same_keys"][f"{a_}={b_}"] &= bool(np.array_equal(K[a_], K[b_]))
            inv["perm_same_all"] &= all(np.array_equal(K[c][:, 1], K[configs[0]][:, 1]) for c in configs)
            inv["orig_configs_all_orig"] &= all(bool((K[c][:, 2] == 0).all()) for c in ("C1", "C2", "C5"))
            for off, on in G3B_PAIRS_B:
                ko, kn = K[off], K[on]
                diff = (ko[:, L5] != kn[:, L5]).any(1)
                expect = (uc >= 2 / 3) & (kn[:, 6] == 2)
                ok_ = bool(np.array_equal(diff, expect)) and bool((ko[expect][:, [2, 3, 4]] == kn[expect][:, [2, 3, 4]]).all()) \
                    and bool((ko[expect, 6] == 0).all() and (ko[expect, 7] == 0).all()) \
                    and bool((ko[uc >= 2 / 3, 5] == 0).all() and np.array_equal(ko[uc < 2 / 3, 5], kn[uc < 2 / 3, 5])) \
                    and bool(np.array_equal(ko[~expect], np.where((uc >= 2 / 3)[~expect][:, None] & (np.arange(8) == 5), 0, kn[~expect])))
                inv["B_pairs"][f"{off}/{on}"] &= ok_
                bpair_n[f"{off}/{on}"] += int(expect[:m].sum())
            for orig, exp_ in G3B_PAIRS_X:
                ka, kb = K[orig], K[exp_]
                sd = ka[:, 2] != kb[:, 2]
                expect = np.isin(ref.win_instr[perm], ref.three) & (us < G3A_Q)
                ok_ = bool(np.array_equal(sd, expect)) and bool((kb[expect, 2] == 1).all()) and bool(np.array_equal(ka[~expect], kb[~expect])) \
                    and bool(np.array_equal(ka[expect, 5], kb[expect, 5]))
                inv["X_pairs"][f"{orig}/{exp_}"] &= ok_
                xpair_n[f"{orig}/{exp_}"][0] += int(expect[:m].sum())
                xpair_n[f"{orig}/{exp_}"][1] += int((expect & (ka[:, 6] != kb[:, 6]))[:m].sum())
            g = [K[c] for c in G3B_EXPANDED]
            inv["gen_seq_C3_C4_C6"] &= all(np.array_equal(x[:, 2], g[0][:, 2]) and np.array_equal(x[x[:, 2] == 1][:, [0, 3, 4]], g[0][g[0][:, 2] == 1][:, [0, 3, 4]]) for x in g)
    # 从未抽到的生成窗口：C3、C4、C6 的集合相同
    ex_idx = [configs.index(c) for c in G3B_EXPANDED]
    inv["never_drawn_same"] = all(bool(np.array_equal(drawn[ex_idx[0], si], drawn[i, si])) for i in ex_idx for si in range(S_))
    # ---------- 同一种子重跑；改变 torch 的全局种子 ----------
    rerun = all(MS.keys_sha256(MS.epoch_keys(tb[c], c, instructions, s, e)[:m]) == digests[c][s][e] for c in configs for s in G3B_SEEDS for e in range(G3B_EPOCHS))
    torch_same = True
    for c in configs:
        smp = srcs[c].sampler(0)
        for e in (0, 1):
            outs = []
            for ts in (1, 999):
                torch.manual_seed(ts)
                smp.set_epoch(e)
                smp._keys = None
                outs.append(np.array(list(iter(smp)), dtype=np.int64))
            torch_same &= bool(np.array_equal(outs[0], outs[1]) and np.array_equal(outs[0], MS.epoch_keys(tb[c], c, instructions, 0, e)))
    inv["rerun_same"] = bool(rerun)
    inv["torch_seed_independent"] = bool(torch_same)
    res["hard"] = {**hard, "consumed_per_config_seed": int(m * G3B_EPOCHS), "expect_5747200": m * G3B_EPOCHS == 5_747_200,
                   "dropped_per_epoch": W - m}
    res["invariants"] = inv
    res["pair_counts"] = {"B_pairs_differ": bpair_n, "X_pairs_source_differ_and_class_differ": xpair_n}
    # ---------- Bernstein 排查（条件于实际保留的原始窗口序列） ----------
    mu = np.zeros((len(configs), S_, 11, 2, 3, G3B_NPH))
    V = np.zeros_like(mu)
    for ci, c in enumerate(configs):
        _, expanded, b_on = MS.CONFIGS[c]
        po, pg = ref.probs(expanded, b_on)
        q = ref.q(expanded)
        for si in range(S_):
            cnt_seg = np.bincount(ref.win_seg, weights=cw[ci, si], minlength=len(base.segments))
            for u in range(len(base.segments)):
                kk = ref.seg_instr[u]
                mu[ci, si, kk, 0, :, G3B_NPH - 1] += cnt_seg[u] * po[u]
                V[ci, si, kk, 0, :, G3B_NPH - 1] += cnt_seg[u] * po[u] * (1 - po[u])
            cnt_k = np.bincount(ref.win_instr, weights=cw[ci, si], minlength=11)
            for kk in ref.three:
                if q[kk]:
                    mu[ci, si, kk, 1] += cnt_k[kk] * pg[kk]
                    V[ci, si, kk, 1] += cnt_k[kk] * pg[kk] * (1 - pg[kk])
    Nr = N.reshape(mu.shape).astype(np.float64)
    thr, okc, L = g3b_bernstein(Nr, mu, V, G3B_M)
    ratio = np.where(V > 0, np.abs(Nr - mu) / thr, 0.0)
    order = np.argsort(-ratio.ravel())[:10]
    names = lambda i: dict(zip(("config", "seed", "instr", "source", "class", "phase"), np.unravel_index(i, mu.shape)))
    res["bernstein"] = {"M": G3B_M, "L": L, "cells": int(mu.size), "V0_cells": int((V == 0).sum()), "V0_all_equal": bool(okc[V == 0].all()),
                        "over": int((~okc).sum()), "ok": bool(okc.all()),
                        "closest": [{**{k: (configs[int(v)] if k == "config" else G3B_SEEDS[int(v)] if k == "seed" else
                                            f"#{int(v)}" if k == "instr" else ("orig", "gen")[int(v)] if k == "source" else "OFB"[int(v)] if k == "class"
                                            else G3A_PHASES[int(v)]) for k, v in names(i).items()},
                                     "N": float(Nr.ravel()[i]), "mu": float(mu.ravel()[i]), "V": float(V.ravel()[i]), "thr": float(thr.ravel()[i]),
                                     "ratio": float(ratio.ravel()[i])} for i in order],
                        "arrays": {"N": Nr.tolist(), "mu": mu.tolist(), "V": V.tolist()}}
    # ---------- 只报告：占比、请求 / 采用 / 退回、阶段、覆盖、R² ----------
    g3a = json.load(open(G3A_DIR / "exposure.json"))
    tot = m * G3B_EPOCHS
    rep = {}
    for ci, c in enumerate(configs):
        Nc = N[ci].reshape(S_, 11, 2, 3, G3B_NPH)
        rep[c] = {"gen_share": [float(Nc[si, :, 1].sum() / tot) for si in range(S_)],
                  "class_share": [[float(Nc[si, :, :, j].sum() / tot) for j in range(3)] for si in range(S_)],
                  "phase_share": [[float(Nc[si, ..., p].sum() / tot) for p in range(G3B_NPH)] for si in range(S_)],
                  "theory_gen_share": g3a["configs"][c]["gen_share"], "theory_class_share": [g3a["configs"][c]["class_share"][x] for x in "OFB"],
                  "theory_phase_share": g3a["configs"][c]["phase"]["expected"],
                  "raf": RAF[ci].tolist()}
        if c in G3B_EXPANDED:
            rep[c]["never_drawn"] = [{SHORT[instructions[k]]: int((~drawn[ci, si, ref.pool[k]]).sum()) for k in ref.three} for si in range(S_)]
            rep[c]["never_drawn_total"] = [int((~drawn[ci, si]).sum()) for si in range(S_)]
    res["report"] = rep
    res["poisson_never_drawn"] = {SHORT[instructions[k]]: len(ref.pool[k]) * math.exp(-G3A_Q * sum(ref.win_instr == k) * tot / W / len(ref.pool[k])) for k in ref.three}
    res["r2"] = g3b_r2_draws(base, instructions, gen_keys, configs, u_orig, u_gen)
    res["lr"] = g3b_lr()
    res["digests"] = digests
    exp = {"tables": True, "hard": True, "invariants": True, "bernstein": True, "lr": True}
    got = {"tables": all(v for k, v in res["tables"].items() if isinstance(v, bool)),
           "hard": all(v for k, v in hard.items()) and res["hard"]["expect_5747200"] and res["hard"]["dropped_per_epoch"] == 25,
           "invariants": all(all(v.values()) if isinstance(v, dict) else v for v in inv.values()),
           "bernstein": res["bernstein"]["ok"], "lr": res["lr"]["ok"]}
    res["check"] = {"expect": exp, "got": got}
    res["ok"] = got == exp
    g3a_finish(path, res, f"索引流核对不符（{ {k: got[k] for k in exp if got[k] != exp[k]} }），停下", t0)


def g3b_r2_draws(base, instructions, gen_keys, configs, u_orig, u_gen):
    """逐种子的实抽 R²（G3a 步 5 的定义，理论权重换成该种子全预算的实抽次数，按示教合计）：扩展配置报 (d)，原始配置报 (a)。"""
    from cerebel.demogen import sampler as MS
    from cerebel.demogen import stats as ST
    from cerebel.demogen.sources import load_sources
    g1 = json.load(open(G1_DIR / "results.json"))
    g3 = json.load(open(G3A_DIR / "r2.json"))
    srcs = g1_sources()
    src_of = {(s["task"], s["demo"]): s for s in srcs}
    orig_all, _, _ = load_sources()
    com = [r for r in g1["rows"] if r["category"] == G1_COMMON]
    seg_of = {(s["task"], s["demo"]): u for u, s in enumerate(base.segments) if s["start"] == 0}
    unit_of = {k: d for d, k in enumerate(gen_keys)}
    out = {}
    for t in (I1, I7, I2):
        oa = [x for x in orig_all if x["text"] == t]
        ct = [r for r in com if r["text"] == t]
        xa, ea = 1000 * np.array([x["x0"] for x in oa]), 1000 * np.array([x["e_tc"] for x in oa])
        xc, ec = [], []
        for r in ct:
            z = np.load(G1_DIR / "npz" / "common" / f"{r['task']}__{r['demo']}__{r['attempt']:02d}.npz")
            xc.append(1000 * z["obj0_new"][:2])
            ec.append(1000 * z["eef_target"][src_of[(r["task"], r["demo"])]["t_c"], :2])
        xc, ec = np.array(xc), np.array(ec)
        ia = [seg_of[(x["task"], x["demo"])] for x in oa]
        ic = [unit_of[g2d_key(r["task"], r["demo"], r["attempt"])] for r in ct]
        wa_theory = np.array([x["T"] - 7 for x in oa], dtype=np.float64)
        row = {"theory_d": g3["r2"][SHORT[t]]["d"], "g1_a_unweighted": g3["r2"][SHORT[t]]["a"],
               "theory_a_windows": ST.axis_regression_weighted(xa, ea, wa_theory)["r2"].tolist(), "gate": list(G1_R2_GATE[t]), "configs": {}}
        for ci, c in enumerate(configs):
            _, expanded, _ = MS.CONFIGS[c]
            per = []
            for si in range(len(G3B_SEEDS)):
                wa = u_orig[ci, si, ia].astype(np.float64)
                if expanded:
                    wc = u_gen[ci, si, ic].astype(np.float64)
                    r2 = ST.axis_regression_weighted(np.r_[xa, xc], np.r_[ea, ec], np.r_[wa, wc])["r2"].tolist()
                    share = [float(wa.sum() / (wa.sum() + wc.sum())), float(wc.sum() / (wa.sum() + wc.sum()))]
                else:
                    r2 = ST.axis_regression_weighted(xa, ea, wa)["r2"].tolist()
                    share = [1.0, 0.0]
                per.append({"r2": r2, "side_share": share, "gate_ok": [bool(r2[j] >= G1_R2_GATE[t][j]) for j in range(2)]})
            row["configs"][c] = {"layer": "d" if expanded else "a", "seeds": per}
        row["C2_eq_C5"] = row["configs"]["C2"] == {**row["configs"]["C5"]}
        row["C4_eq_C6"] = row["configs"]["C4"] == row["configs"]["C6"]
        out[SHORT[t]] = row
    return out


def g3b_rebuild(key, ctx):
    """独立重建一个样本：键到文件位置的映射在这里另写（不复用新加载器），直接读提取文件、原始变体文件、g2_dual、g2_fix、g2_obj，
    经同一套表示转换（build_obs、token_obs、eef_target_labels）。窗口按设计：观测帧 t + (−(To−1) … 0)，动作槽 t − (To−1) … t + T − To，夹到段内。"""
    import torch
    from cerebel.actions import eef_target_labels
    from cerebel.envs.libero.specs import ROBOT_BASE_POS, ROBOT_BASE_QUAT
    from cerebel.obs.libero_goal import RAW_KEYS, build_obs, token_obs
    source, unit, t, act, var = (int(key[i]) for i in (2, 3, 4, 6, 7))
    cfg = ctx["cfg"]
    if source == 0:
        s = ctx["segments"][unit]
        task, demo, start, n, instr = s["task"], s["demo"], int(s["start"]), len(s["obs"]), int(s["instr"])
        d = ctx["ext"][task][demo]
        raw = {k: d[k][()][start:start + n] for k in RAW_KEYS}
        if act:
            grp = [g for g in ctx["orig_var"][act][task][demo].values() if int(g.attrs["start"]) == start]
            assert len(grp) == 1, (task, demo, start)
            v = grp[0][sorted(grp[0].keys(), key=lambda x: int(x[1:]))[var]]
            raw.update({k: v[k][()] for k in v.keys()})
        obs_all = build_obs(raw)
        if ctx["space"] == "eef_delta":
            a_all = d["actions"][()].astype(np.float32)[start:start + n]
        else:
            a_all = eef_target_labels(d["eef_pos"][()], d["eef_quat"][()], d["actions"][()], ROBOT_BASE_POS, ROBOT_BASE_QUAT)[0].astype(np.float32)[start:start + n]
    else:
        k = ctx["gen_keys"][unit]
        g = ctx["dual"]["demos"][k]
        n, instr = int(g.attrs["T"]), ctx["instructions"].index(str(g.attrs["instruction"]))
        raw = {kk: g[kk][()][:n] for kk in RAW_KEYS}
        if act:
            f = ctx["gen_var"][act]["demos"][k]
            a_, b_ = sorted(((a, b) for a in f for b in f[a]), key=lambda x: (x[0], int(x[1][1:])))[var]
            raw.update({kk: f[a_][b_][kk][()] for kk in f[a_][b_].keys()})
        obs_all = build_obs(raw)
        a_all = g[{"eef_delta": "actions_delta", "eef_target": "actions_eef_target"}[ctx["space"]]][()].astype(np.float32)[:n]
    To, T = cfg.n_obs_steps, cfg.horizon
    of = np.clip(t + np.arange(-(To - 1), 1), 0, n - 1)
    af = np.clip(t + np.arange(-(To - 1), T - To + 1), 0, n - 1)
    return {"obs": token_obs(obs_all[of], ctx["instr_emb"][instr], ctx["name_emb"], cfg), "action": torch.from_numpy(a_all[af])}


def g3b_same(a, b, keys=("obs", "action")):
    """两个样本的张量逐位相同（dtype、形状、字节）。"""
    def eqt(x, y):
        return x.dtype == y.dtype and tuple(x.shape) == tuple(y.shape) and x.contiguous().numpy().tobytes() == y.contiguous().numpy().tobytes()
    ok = True
    if "obs" in keys:
        ok &= set(a["obs"]) == set(b["obs"]) and all(eqt(a["obs"][k], b["obs"][k]) for k in a["obs"])
    if "action" in keys:
        ok &= eqt(a["action"], b["action"])
    return bool(ok)


def g3b_pick_keys(src, c, instructions, base, gen_keys):
    """小批逐位核对的键：每个（来源, 实际类别）在种子 0 第 0 轮里第一次出现的键、回退的键；回退片段（#2 demo_22、#9 demo_49）与
    3 条终态边界生成示教在流里的键；构造的首尾夹紧窗口（t = 0 与 t = n − 8，原始与生成、O / F / B，变体取最后一个）。"""
    from cerebel.demogen import sampler as MS
    _, expanded, b_on = MS.CONFIGS[c]
    m = MS.n_consumed(len(base), G3B_BS)
    picks = {}
    ks = MS.epoch_keys(src.tables, c, instructions, 0, 0)[:m]
    for sc in (0, 1):
        for ac in (0, 1, 2):
            sel = (ks[:, 2] == sc) & (ks[:, 6] == ac)
            if sel.any():
                picks[f"流·{('原始', '生成')[sc]}·{'OFB'[ac]}"] = ks[np.argmax(sel)]
        sel = (ks[:, 2] == sc) & (ks[:, 5] != ks[:, 6])
        if sel.any():
            picks[f"流·{('原始', '生成')[sc]}·回退"] = ks[np.argmax(sel)]
    fb_orig = [u for u, s in enumerate(base.segments) if (s["task"], s["demo"]) in G3B_FALLBACK_ORIG]
    fb_gen = [gen_keys.index(k) for k in G2D_BOUNDARY] if expanded else []
    for sc, units in ((0, fb_orig), (1, fb_gen)):
        for u in units:
            for e in range(40):
                kk = MS.epoch_keys(src.tables, c, instructions, 0, e)[:m]
                sel = (kk[:, 2] == sc) & (kk[:, 3] == u)
                if sel.any():
                    pref = sel & (kk[:, 5] != kk[:, 6])
                    picks[f"流·回退单元·{('原始', '生成')[sc]}{u}"] = kk[np.argmax(pref if pref.any() else sel)]
                    break
    K = src.tables.orig_K
    full = int(np.flatnonzero((K[:, 1] > 0) & (K[:, 2] > 0 if b_on else True))[0])
    cons = [(0, full, src.orig_n[full])] + [(0, u, src.orig_n[u]) for u in fb_orig]
    if expanded:
        GK = src.tables.gen_K
        gfull = int(np.flatnonzero((GK[:, 1] > 0) & (GK[:, 2] > 0 if b_on else True))[0])
        cons += [(1, gfull, src.gen_n[gfull])] + [(1, u, src.gen_n[u]) for u in fb_gen]
    for sc, u, n in cons:
        Ku = (src.tables.orig_K if sc == 0 else src.tables.gen_K)[u]
        for t in (0, int(n) - 8):
            for ac in (0, 1, 2):
                if Ku[ac] == 0 or (ac == 2 and not b_on):
                    continue
                var = 0 if ac == 0 else int(Ku[ac]) - 1
                picks[f"构造·{('原始', '生成')[sc]}{u}·t{t}·{'OFB'[ac]}"] = np.array([-1, -1, sc, u, t, ac, ac, var], np.int64)
    return {k: v.tolist() for k, v in picks.items()}


def g3b_batch_digest(batch):
    """一个 batch 的张量摘要：观测（按键排序）、动作、样本键的 dtype、形状、字节。"""
    import hashlib
    h = hashlib.sha256()
    for name, t in sorted(batch["obs"].items()) + [("action", batch["action"]), ("key", batch["key"])]:
        t = t.contiguous()
        h.update(f"{name}{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def g3b_stdcheck(path):
    """默认路径回归：解析 stdcheck 的输出（golden 组数、训练冒烟、pytest、自检、脚本导入、ruff）。"""
    if not path.exists():
        return {"present": False, "ok": False}
    txt = path.read_text()
    lines = txt.splitlines()
    pick = lambda pre: [x for x in lines if pre in x]
    golden = [int(x.split("：")[-1]) for x in pick("golden 相同的组数")]
    train = [x.strip() for x in lines if x.strip().startswith(("通过", "不通过"))]
    pytest_ = [x.strip() for x in lines if __import__("re").match(r"\d+ (passed|failed)", x.strip())]   # pytest 的汇总行（不要误取 ruff 的 "All checks passed!"）
    selft = pick("  cerebel.")
    imports = pick("导入 ")
    ruff = pick("All checks passed")
    res = {"present": True, "golden_equal_groups": golden[-1] if golden else None, "train": train, "pytest": pytest_[-1:] if pytest_ else [],
           "selftest": selft, "imports": imports, "ruff": bool(ruff)}
    res["ok"] = (res["golden_equal_groups"] == 10 and len(train) == 2 and all(x.startswith("通过") for x in train)
                 and bool(pytest_) and " failed" not in pytest_[-1] and all("通过" in x for x in selft) and bool(imports)
                 and imports[-1].rstrip().endswith("失败 0 []") and res["ruff"])
    return res


def g3b_real(cli):
    """第 3 关：真实数据——超参数与划分、归一化缓冲区、小批逐位、两种动作表示的观测相同、worker 0 与 4、默认路径回归。"""
    import h5py
    import torch
    from cerebel.data.demogen_mix import make_loader, normalizer_digest
    from cerebel.data.libero_goal import split_manifest
    from cerebel.demogen import sampler as MS
    from cerebel.policies.loading import build_policy
    from cerebel.policies.normalizer import LinearNormalizer
    from cerebel.provenance import sha256_bytes
    path = g3b_open("real")
    t0 = time_now()
    res = {}
    bases = g3b_bases()
    instructions = bases["eef_target"][3]
    configs = list(MS.CONFIGS)
    refs = {sp: torch.load(G3A_REF[sp], map_location="cpu", weights_only=False) for sp in G3A_REF}
    # ---------- 超参数、验证集划分 ----------
    res["hparams"] = {sp: {k: [ck["args"].get(k), v] for k, v in MS.HPARAMS.items()} for sp, ck in refs.items()}
    res["hparams_equal"] = all(a == b for d in res["hparams"].values() for a, b in d.values())
    man = {sp: split_manifest(cfg, tr.segments, va.segments, ins) for sp, (cfg, tr, va, ins) in bases.items()}
    res["split"] = {"sha256": {sp: sha256_bytes(t.encode()) for sp, t in man.items()}, "expect": G2F_SPLIT_SHA,
                    "val_windows": {sp: len(b[2]) for sp, b in bases.items()}, "val_has_variants": [b[2].var_obs72 is not None for b in bases.values()]}
    srcs0 = g3b_sources(bases, load=False)
    gen_keys = [x["key"] for x in srcs0["C4"].gen]
    train_demos = {(s["task"], s["demo"]) for s in bases["eef_target"][1].segments}
    val_demos = {(s["task"], s["demo"]) for s in bases["eef_target"][2].segments}
    with h5py.File(G2D_H5, "r") as fd:
        gsrc = {(str(fd["demos"][k].attrs["task"]), str(fd["demos"][k].attrs["source_demo"])) for k in gen_keys}
    res["split"]["gen_sources_in_train"] = gsrc <= train_demos and not (gsrc & val_demos)
    res["split_ok"] = (all(v == G2F_SPLIT_SHA for v in res["split"]["sha256"].values()) and res["split"]["gen_sources_in_train"]
                       and not any(res["split"]["val_has_variants"]))
    # ---------- 归一化缓冲区 ----------
    _, tr_d, _, _ = bases["eef_delta"]
    gdl, _, _ = g3a_dual_actions()
    cand = LinearNormalizer()
    cand.fit({"action": torch.from_numpy(np.concatenate([tr_d.action, gdl.astype(np.float32)]))})
    g3a_act = json.load(open(G3A_DIR / "action.json"))["delta"]["candidate"]
    cand_vs_json = (np.array(g3a_act["scale"], np.float32).tobytes() == cand.action_scale.numpy().tobytes()
                    and np.array(g3a_act["offset"], np.float32).tobytes() == cand.action_offset.numpy().tobytes())
    norm, policies = {}, {}
    eqb = lambda x, y: x.dtype == y.dtype and tuple(x.shape) == tuple(y.shape) and x.numpy().tobytes() == y.numpy().tobytes()
    for c in configs:
        a = g3b_args(c)
        cfg = bases[a.action_space][0]
        pol = build_policy(a, cfg)
        pol.fit_normalizer({k: torch.from_numpy(v) for k, v in srcs0[c].stats().items()})
        sd = pol.normalizer.state_dict()
        cmp = {}
        for sp, ck in refs.items():
            for part in ("policy", "ema"):
                r = {k[len("normalizer."):]: v for k, v in ck[part].items() if k.startswith("normalizer.")}
                for k, v in sd.items():
                    if not k.startswith("action"):
                        cmp[f"obs:{sp}:{part}:{k}"] = eqb(v, r[k])
                    elif sp == a.action_space and sp == "eef_target":
                        cmp[f"action:{part}:{k}"] = eqb(v, r[k])
        if a.action_space == "eef_delta":
            cmp["action:candidate:scale"] = eqb(sd["action_scale"], cand.action_scale)
            cmp["action:candidate:offset"] = eqb(sd["action_offset"], cand.action_offset)
        norm[c] = {"equal": all(cmp.values()), "compared": len(cmp), "unequal": [k for k, v in cmp.items() if not v], "keys": list(sd),
                   "widened": dict(pol.normalizer.n_widened), **normalizer_digest(pol.normalizer)}
        policies[c] = pol
    res["normalizers"] = norm
    res["candidate_vs_g3a_json"] = bool(cand_vs_json)
    res["normalizers_ok"] = all(v["equal"] for v in norm.values()) and cand_vs_json and \
        len({norm[c]["sha256"] for c in ("C1", "C2", "C3", "C4")}) == 1 and norm["C5"]["sha256"] == norm["C6"]["sha256"]
    del srcs0
    # ---------- 小批逐位：新加载器与独立重建 ----------
    ext = h5py.File(bases["eef_target"][0].states_path, "r")
    files = {"orig_var": {1: h5py.File(G3A_FIX_ORIG, "r"), 2: h5py.File(G3A_OBJ_ORIG, "r")}, "dual": h5py.File(G2D_H5, "r"),
             "gen_var": {1: h5py.File(G2F_H5, "r"), 2: h5py.File(G2O_H5, "r")}}
    from cerebel.data.demogen_mix import MixSource
    mb, srcs, keysets = {}, {}, {}
    for c in configs:
        a = g3b_args(c)
        cfg, tr, _, _ = bases[a.action_space]
        src = srcs[c] = MixSource(cfg, c, tr, instructions, 2, 42, load=True)
        ds = src.dataset()
        picks = keysets[c] = g3b_pick_keys(src, c, instructions, tr, gen_keys)
        ctx = {"cfg": cfg, "space": a.action_space, "segments": tr.segments, "gen_keys": gen_keys, "instructions": instructions, "ext": ext,
               "instr_emb": tr.instr_emb, "name_emb": tr.name_emb, **files}
        pol = policies[c]
        nrm = lambda x: {"obs": pol._norm_obs({k: v[None] for k, v in x["obs"].items()}), "action": pol.normalizer.normalize("action", x["action"][None].float())}
        rows = {}
        for name, key in picks.items():
            x, y = ds[tuple(key)], g3b_rebuild(key, ctx)
            rows[name] = {"key": key, "raw_equal": g3b_same(x, y), "normalized_equal": g3b_same(nrm(x), nrm(y)), "key_tensor": x["key"].tolist() == list(key)}
        cover = sorted({(k[2], k[6]) for k in picks.values()})
        # 对照（只报告）：把键的 t 或变体序号改一下再独立重建，应与原键的样本不同——说明逐位比较不是空的
        ctrl = []
        for name, key in picks.items():
            K_ = (src.tables.orig_K if key[2] == 0 else src.tables.gen_K)[key[3]]
            alt = list(key)
            if key[6] and K_[key[6]] > 1:
                alt[7] = (key[7] + 1) % int(K_[key[6]])
            else:
                alt[4] = key[4] + 1 if key[4] == 0 else key[4] - 1
            ctrl.append(not g3b_same(ds[tuple(key)], g3b_rebuild(alt, ctx)))
        mb[c] = {"n": len(rows), "all_equal": all(r["raw_equal"] and r["normalized_equal"] and r["key_tensor"] for r in rows.values()),
                 "source_class_covered": [f"{('原始', '生成')[s_]}·{'OFB'[a_]}" for s_, a_ in cover], "rows": rows,
                 "controls_differ": [int(sum(ctrl)), len(ctrl)]}
    # 同一个键在两种动作表示的数据集里观测相同（C2 与 C5、C4 与 C6 的键相同）
    cross = {}
    for a_, b_ in G3B_SAME:
        da, db = srcs[a_].dataset(), srcs[b_].dataset()
        keys = list(keysets[a_].values()) + list(keysets[b_].values())
        cross[f"{a_}/{b_}"] = {"n": len(keys), "obs_equal": all(g3b_same(da[tuple(k)], db[tuple(k)], keys=("obs",)) for k in keys)}
    res["minibatch"] = mb
    res["cross_space_obs"] = cross
    must = {"C1": ["原始·O", "原始·F"], "C2": ["原始·O", "原始·F", "原始·B"], "C3": ["原始·O", "原始·F", "生成·O", "生成·F"],
            "C4": ["原始·O", "原始·F", "原始·B", "生成·O", "生成·F", "生成·B"]}
    must["C5"], must["C6"] = must["C2"], must["C4"]
    res["minibatch_ok"] = all(v["all_equal"] and set(must[c]) <= set(v["source_class_covered"]) for c, v in mb.items()) and \
        all(v["obs_equal"] for v in cross.values())
    for f in [ext, files["dual"], *files["orig_var"].values(), *files["gen_var"].values()]:
        f.close()
    # ---------- worker 0 与 4：训练入口的同一个 DataLoader 构造，epoch 0 全部批次 + epoch 1 前 20 批 ----------
    wk = {}
    for c in G3B_SMOKE:
        src = srcs[c]
        ds = src.dataset()
        out = {}
        for w in (0, 4):
            smp = src.sampler(0)
            dl = make_loader(ds, smp, G3B_BS, w)
            dig, keys0 = [], []
            for e, nb in ((0, None), (1, 20)):
                smp.set_epoch(e)
                for i, batch in enumerate(dl):
                    if nb is not None and i >= nb:
                        break
                    dig.append(g3b_batch_digest(batch))
                    if e == 0:
                        keys0.append(batch["key"].numpy().copy())
            del dl
            out[w] = (dig, np.concatenate(keys0))
        stream0 = MS.epoch_keys(src.tables, c, instructions, 0, 0)
        m = MS.n_consumed(len(stream0), G3B_BS)
        k0 = out[0][1]
        wk[c] = {"batches": [len(out[w][0]) for w in (0, 4)], "digests_equal": out[0][0] == out[4][0],
                 "epoch0_consumed": int(len(k0)), "positions_0_to_m": bool(np.array_equal(k0[:, 0], np.arange(m))),
                 "epoch0_keys_eq_stream": bool(np.array_equal(k0, stream0[:m]) and np.array_equal(out[4][1], stream0[:m])),
                 "dropped_positions": stream0[m:, 0].tolist(), "dropped_not_consumed": not (set(stream0[m:, 1].tolist()) & set(k0[:, 1].tolist())),
                 "epoch0_sha256": MS.keys_sha256(k0)}
    res["workers"] = wk
    res["workers_ok"] = all(v["digests_equal"] and v["batches"] == [918, 918] and v["epoch0_consumed"] == 57472 and v["positions_0_to_m"]
                            and v["epoch0_keys_eq_stream"] and v["dropped_not_consumed"] and len(v["dropped_positions"]) == 25 for v in wk.values())
    # ---------- 默认路径回归（stdcheck 的输出） ----------
    res["default_regression"] = g3b_stdcheck(G3B_DIR / "stdcheck.log")
    exp = {k: True for k in ("hparams_equal", "split_ok", "normalizers_ok", "minibatch_ok", "workers_ok", "default_regression")}
    got = {k: (res[k]["ok"] if k == "default_regression" else res[k]) for k in exp}
    res["check"] = {"expect": exp, "got": got}
    res["ok"] = got == exp
    g3a_finish(path, res, f"真实数据核对不符（{ {k: got[k] for k in exp if got[k] != exp[k]} }），停下", t0)


G3B_RECORD = ("config", "action_space", "expanded", "fixture_aug", "object_aug", "q", "class_probs", "normalizer", "lr_total_steps", "stream_key",
              "purposes", "key_fields", "windows", "units", "variants", "seed", "data_files", "split_manifest_sha256", "epochs")
G3B_ROLES = {"C4": ["states", "aug", "objaug", "g2_dual", "g2_fix", "g2_obj", "embeddings"],
             "C6": ["states", "aug", "objaug", "g2_dual", "g2_fix", "g2_obj", "embeddings"]}


def g3b_smoke(cli):
    """新路径短冒烟：C4、C6 各一次（种子 0，--max_steps 300）→ runs/demogen/g3b/smoke_C4、smoke_C6。
    只查能跑、loss 有限、学习率为 89,800 总步的前缀、实际消费的键序列等于索引流前缀（逐批、整轮）、checkpoint 的记录项齐全。"""
    import hashlib
    import os
    import subprocess
    import torch
    from cerebel.data.demogen_mix import normalizer_digest
    from cerebel.demogen import sampler as MS
    from cerebel.policies.normalizer import LinearNormalizer
    from cerebel.policies.schedule import cosine_lr
    path = g3b_open("smoke")
    t0 = time_now()
    real = json.load(open(G3B_DIR / "real.json"))
    bases = g3b_bases()
    instructions = bases["eef_target"][3]
    srcs = g3b_sources(bases, load=False)
    n = G3B_SMOKE_STEPS * G3B_BS
    lr_ref = [cosine_lr(s, MS.TOTAL_STEPS, 1000) * 1e-4 for s in range(G3B_SMOKE_STEPS)]

    def sha_file(p):
        h = hashlib.sha256()
        with open(p, "rb") as fp:
            for b in iter(lambda: fp.read(1 << 22), b""):
                h.update(b)
        return h.hexdigest()

    res = {"runs": {}}
    for c in G3B_SMOKE:
        out, log = G3B_DIR / f"smoke_{c}", G3B_DIR / f"smoke_{c}.log"
        cmd = [sys.executable, "-u", "scripts/train_libero.py", "--mix", c, "--object_names", "--seed", "0", "--max_steps", str(G3B_SMOKE_STEPS),
               "--out", g3b_rel(out), "--loss_trace", g3b_rel(out / "trace.jsonl")]
        t1 = time_now()
        with open(log, "x") as fp:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONNOUSERSITE": "1"})
        run = {"command": cmd[1:], "returncode": r.returncode, "seconds": time_now() - t1}
        if r.returncode != 0:
            res["runs"][c] = {**run, "ok": False}
            continue
        lines = [json.loads(x) for x in open(out / "trace.jsonl")]
        steps = [x for x in lines if "step" in x]
        stream = MS.epoch_keys(srcs[c].tables, c, instructions, 0, 0)
        tally = MS.ConsumedTally()
        tally.update(stream[:n])
        ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
        mix = ck.get("mix", {})
        nd = LinearNormalizer()
        nd.load_state_dict({k[len("normalizer."):]: v for k, v in ck["policy"].items() if k.startswith("normalizer.")})
        files = mix.get("data_files", [])
        run.update({
            "steps": len(steps), "step_numbers": [x["step"] for x in steps] == list(range(1, G3B_SMOKE_STEPS + 1)),
            "loss_finite": all(math.isfinite(x["loss"]) for x in steps), "loss_first_last": [steps[0]["loss"], steps[-1]["loss"]],
            "lr_prefix": [x["lr"] for x in steps] == lr_ref, "lr_show": {"1": steps[0]["lr"], "300": steps[-1]["lr"]},
            "batch_keys_eq_stream": all(x["keys"] == MS.keys_sha256(stream[i * G3B_BS:(i + 1) * G3B_BS]) for i, x in enumerate(steps)),
            "epoch_record": mix.get("epochs"),
            "epoch_sha_eq_stream_prefix": len(mix.get("epochs", [])) == 1 and mix["epochs"][0]["n"] == n and mix["epochs"][0]["sha256"] == MS.keys_sha256(stream[:n]),
            "counts_eq_stream": bool(mix.get("epochs")) and mix["epochs"][0]["counts_src_req_act"] == tally.summary()["counts_src_req_act"],
            "record_missing": [k for k in G3B_RECORD if k not in mix],
            "args": {k: ck["args"].get(k) for k in ("mix", "action_space", "lr_total_steps", "seed", "max_steps", "epochs", "object_names", "aug", "state_noise")},
            "normalizer_ckpt_eq_record": normalizer_digest(nd)["sha256"] == mix.get("normalizer", {}).get("sha256"),
            "normalizer_eq_real": mix.get("normalizer", {}).get("sha256") == real["normalizers"][c]["sha256"],
            "data_files_roles": [x["role"] for x in files], "data_files_sha_ok": all(sha_file(x["path"]) == x["sha256"] for x in files),
            "split_sha": mix.get("split_manifest_sha256") == G2F_SPLIT_SHA and ck["provenance"]["data"]["split_manifest_sha256"] == G2F_SPLIT_SHA,
            "val_loss": ck["val_loss"], "final": lines[-1].get("final"), "log_has_mix_line": "mix ep 0" in log.read_text()})
        run["ok"] = (run["steps"] == G3B_SMOKE_STEPS and run["step_numbers"] and run["loss_finite"] and run["lr_prefix"] and run["batch_keys_eq_stream"]
                     and run["epoch_sha_eq_stream_prefix"] and run["counts_eq_stream"] and not run["record_missing"]
                     and run["args"]["mix"] == c and run["args"]["lr_total_steps"] == MS.TOTAL_STEPS and run["args"]["action_space"] == MS.CONFIGS[c][0]
                     and run["normalizer_ckpt_eq_record"] and run["normalizer_eq_real"] and run["data_files_roles"] == G3B_ROLES[c]
                     and run["data_files_sha_ok"] and run["split_sha"] and math.isfinite(run["val_loss"]) and run["log_has_mix_line"])
        res["runs"][c] = run
    res["ok"] = all(res["runs"].get(c, {}).get("ok") for c in G3B_SMOKE)
    g3a_finish(path, res, f"冒烟不符（{ {c: v.get('ok') for c, v in res['runs'].items()} }），停下", t0)


def g3b_report(cli):
    """报告：合并各步的 JSON → runs/demogen/g3b/report.md、results.json（只描述）。"""
    from cerebel.demogen import sampler as MS
    R = {s: json.load(open(G3B_DIR / f"{s}.json")) for s in G3B_STEPS}
    out_md, out_js = G3B_DIR / "report.md", G3B_DIR / "results.json"
    if out_md.exists() or out_js.exists():
        raise SystemExit("报告已存在，不覆盖")
    sy, ix, rl, sm = (R[s] for s in G3B_STEPS)
    cases = json.load(open(G3B_DIR / "synth_cases.json"))["cases"]
    sc = g3b_stdcheck(G3B_DIR / "stdcheck.log")                     # 默认路径回归：按修正后的解析器重新读原文
    pct = lambda x: f"{100 * x:.2f}%"
    L = ["# G3b 采样器实现与验证", "", "设计见 docs/demogen/g3.md“G3b 采样器实现与验证的设计”。只描述，不设新门。", ""]
    L += ["## 1. 实现概要", "",
          "- 选项：`scripts/train_libero.py --mix C1|…|C6`；不给时旧路径逐位不变。",
          "- 模块：`cerebel.demogen.sampler`（只依赖 numpy：配置表、随机流、抽签规则、样本键）、`cerebel.data.demogen_mix`（读采样表与观测、"
          "MixTrainDataset、MixSampler、DataLoader 构造、归一化统计量）、`cerebel.policies.schedule`（cosine_lr 与调度器）。",
          f"- 随机流键：`default_rng([2026, {MS.STAGE}, 种子, 用途, epoch])`，用途 0 = 排列，1～4 = u_src、u_gen、u_cls、u_in；阶段号 {MS.STAGE}。",
          f"- 样本键 8 个 int64：{', '.join(MS.KEY_FIELDS)}；取数键 = 来源、单元、t、实际类别、变体序号。",
          f"- 联合格数 M = {G3B_M}（6 个配置 × 3 个种子 × 11 条指令 × 2 种来源 × 3 个类别 × 7 种阶段，含空格），L = {ix['bernstein']['L']:.4f}。", ""]
    L += ["## 2. 合成小例（第 1 关）", "", "| 情形 | 结果 |", "|---|---|"]
    for k, v in cases.items():
        L.append(f"| {k} | {'相同' if v['ok'] else '**不同**'} |")
    a = cases["①② 回退不对称与 B 关"]
    L += ["", f"- 注入向量后的样本键：{a['keys_equal']}；配对位置：原始 / 扩展 {a['pairs']['orig_vs_expanded_positions']}，"
          f"B 开 / 关（扩展）{a['pairs']['b_on_off_expanded']}、（原始）{a['pairs']['b_on_off_orig']}。",
          "- 闭式公式与 exposure.py：" + "；".join(f"{k} 最大差 {v['max_diff']:.1e}（逐位 {v['bitwise']}）" for k, v in a["expected_vs_exposure"].items()) + "。"]
    for k, v in cases.items():
        s = v["simulation"]
        L.append(f"- {k} 的大样本模拟：M = {s['M']}，抽取 {s['draws']}，越线 {len(s['over'])} 格；离线最近 {s['closest'][0]['ratio']:.3f}。")
    c = cases["③ 丢尾跨 epoch"]
    L += [f"- 丢尾：三轮被丢 {[x['dropped'] for x in c['per_epoch']]}，累计消费 {c['counts']}（手算 {c['counts_expect']}）；真实随机流 200 轮每轮丢 {c['real_streams']['dropped_each']}。",
          f"- pytest：{sy['pytest_tail']}。", ""]
    L += ["## 3. 全预算索引流（第 2 关）", "",
          f"- 每轮 {ix['W']} 个原始窗口，消费 {ix['consumed']}，丢尾 {ix['dropped']}；每配置每种子 {ix['hard']['consumed_per_config_seed']} 个样本。",
          "- 采样表：" + "，".join(f"{k} {v}" for k, v in ix["tables"].items() if isinstance(v, bool)) + "。",
          f"  生成池 {ix['tables']['pool_sizes']}；缺 F、B 的原始片段 {ix['tables']['orig_missing_FB']}，生成示教 {len(ix['tables']['gen_missing_FB'])} 条。",
          "- 硬约束：" + "，".join(f"{k} {v}" for k, v in ix["hard"].items()) + "。",
          "- 配对不变量：" + json.dumps(ix["invariants"], ensure_ascii=False) + "。",
          f"- 配对的差异次数（全预算、消费部分、3 个种子合计）：B 开 / 关 {ix['pair_counts']['B_pairs_differ']}；"
          f"原始 / 扩展的来源不同、其中实际类别因回退而不同 {ix['pair_counts']['X_pairs_source_differ_and_class_differ']}。",
          f"- Bernstein 排查：{ix['bernstein']['cells']} 格，V = 0 的 {ix['bernstein']['V0_cells']} 格全部 N = μ：{ix['bernstein']['V0_all_equal']}；"
          f"越线 {ix['bernstein']['over']} 格。离线最近的几格：", "",
          "| 配置 | 种子 | 指令 | 来源 | 类别 | 阶段 | N | μ | V | 阈值 | |N−μ|/阈值 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in ix["bernstein"]["closest"]:
        L.append(f"| {x['config']} | {x['seed']} | {x['instr']} | {x['source']} | {x['class']} | {x['phase']} | {x['N']:.0f} | {x['mu']:.1f} | {x['V']:.1f} | {x['thr']:.1f} | {x['ratio']:.3f} |")
    lr = ix["lr"]["configs"]["C1"]
    L += ["", f"- 学习率：6 个配置的序列相同 {ix['lr']['same_across_configs']}；与 cosine_lr(s, 89800, 1000) × 1e-4 逐位相同 "
          f"{all(v['bitwise_cosine_lr'] and v['bitwise_inline'] for v in ix['lr']['configs'].values())}；300 步前缀 {all(v['prefix_300'] for v in ix['lr']['configs'].values())}。",
          "  " + "，".join(f"第 {s} 步 {v:.6e}" for s, v in lr["show"].items()) + "。", ""]
    L += ["## 4. 只报告的项目", "", "| 配置 | 生成占比（种子 0 / 1 / 2） | 理论 | O / F / B（种子 0） | 理论 O / F / B |", "|---|---|---|---|---|"]
    for cc, v in ix["report"].items():
        L.append(f"| {cc} | {' / '.join(pct(x) for x in v['gen_share'])} | {pct(v['theory_gen_share'])} | {' / '.join(pct(x) for x in v['class_share'][0])} | "
                 f"{' / '.join(pct(x) for x in v['theory_class_share'])} |")
    L += ["", "运动阶段（实抽，种子 0；理论）：", "", "| 配置 | " + " | ".join(G3A_PHASES) + " |", "|---|" + "---|" * len(G3A_PHASES)]
    for cc, v in ix["report"].items():
        L.append(f"| {cc} | " + " | ".join(f"{pct(x)}（{pct(y)}）" for x, y in zip(v["phase_share"][0], v["theory_phase_share"])) + " |")
    L += ["", f"生成窗口从未抽到（泊松参照 {ix['poisson_never_drawn']}）：", ""]
    for cc in G3B_EXPANDED:
        v = ix["report"][cc]
        L.append(f"- {cc}：合计 {v['never_drawn_total']}，按指令 {v['never_drawn']}")
    L += ["", "请求 / 采用 / 退回（3 个种子合计；每格“请求 / 采用 / 退回”，采用 O 含退回来的）：", "",
          "| 配置 | 原始 O | 原始 F | 原始 B | 生成 O | 生成 F | 生成 B |", "|---|---|---|---|---|---|---|"]
    fbrows = []
    for cc, v in ix["report"].items():
        raf = np.array(v["raf"]).sum(0)                              # [指令, 来源, 请求, 实际]
        cells = []
        for s_ in range(2):
            for cl in range(3):
                rq, ad, keep = int(raf[:, s_, cl].sum()), int(raf[:, s_, :, cl].sum()), int(raf[:, s_, cl, cl].sum())
                cells.append(f"{rq} / {ad} / {rq - keep}" if rq or ad else "—")
                for k in range(11):
                    fb = int(raf[k, s_, cl].sum() - raf[k, s_, cl, cl])
                    if fb:
                        fbrows.append(f"| {cc} | #{k} | {('原始', '生成')[s_]} | {'OFB'[cl]} | {int(raf[k, s_, cl].sum())} | {fb} |")
        L.append(f"| {cc} | " + " | ".join(cells) + " |")
    L += ["", "有退回的（指令 × 来源 × 请求类别）：", "", "| 配置 | 指令 | 来源 | 请求 | 请求次数 | 退回 |", "|---|---|---|---|---|---|"] + fbrows
    L += ["", "按指令的全表见 results.json 的 index.report.<配置>.raf（[种子, 指令, 来源, 请求, 实际]）。"]
    L += ["", "逐种子的实抽 R²（扩展配置 (d)、原始配置 (a)；X / Y）：", "", "| 指令 | 配置 | 层 | 种子 0 | 种子 1 | 种子 2 | 理论 |", "|---|---|---|---|---|---|---|"]
    for t, row in ix["r2"].items():
        for cc, v in row["configs"].items():
            th = row["theory_d"] if v["layer"] == "d" else row["theory_a_windows"]
            L.append(f"| {t} | {cc} | {v['layer']} | " + " | ".join(f"{x['r2'][0]:.3f} / {x['r2'][1]:.3f}" for x in v["seeds"]) + f" | {th[0]:.3f} / {th[1]:.3f} |")
        L.append(f"| {t} | 门槛 | | | | | {row['gate'][0]} / {row['gate'][1]} |")
    L += ["", "（原始配置的理论值是按窗口数加权的 (a)；G1 的不加权 (a) 见 results.json。C2 与 C5、C4 与 C6 逐位相同："
          + "，".join(f"{t} {row['C2_eq_C5']} / {row['C4_eq_C6']}" for t, row in ix["r2"].items()) + "。）", ""]
    L += ["## 5. 真实数据（第 3 关）", "",
          f"- 超参数与两个参照 checkpoint 相同：{rl['hparams_equal']}；验证集划分清单 SHA-256 = {G2F_SPLIT_SHA[:16]}…：{rl['split_ok']}"
          f"（验证窗口 {rl['split']['val_windows']}，生成示教的来源都是训练示教 {rl['split']['gen_sources_in_train']}）。",
          "- 归一化缓冲区：" + "，".join(f"{cc} {v['equal']}（{v['compared']} 项）" for cc, v in rl["normalizers"].items())
          + f"；增量候选与 G3a action.json 相同 {rl['candidate_vs_g3a_json']}。",
          "- 小批逐位：" + "，".join(f"{cc} {v['n']} 个键 {v['all_equal']}（改动键的对照 {v['controls_differ'][0]}/{v['controls_differ'][1]} 不同）" for cc, v in rl["minibatch"].items())
          + "；两种动作表示的观测：" + "，".join(f"{k} {v['obs_equal']}（{v['n']} 个键）" for k, v in rl["cross_space_obs"].items()) + "。",
          "- worker 0 与 4：" + "；".join(f"{cc} 批次 {v['batches']}，摘要相同 {v['digests_equal']}，epoch 0 消费 {v['epoch0_consumed']}，"
                                         f"与索引流相同 {v['epoch0_keys_eq_stream']}，丢尾 {len(v['dropped_positions'])} 个未消费 {v['dropped_not_consumed']}"
                                         for cc, v in rl["workers"].items()) + "。",
          f"- 默认路径回归（报告时重新解析 stdcheck.log；real.json 里的 pytest 字段误取了 ruff 的那一行，见 g3.md）：golden {sc['golden_equal_groups']}/10，"
          f"训练冒烟 {sc['train']}，pytest {sc['pytest']}，自检 {len(sc['selftest'])} 个通过，{sc['imports'][-1].strip() if sc['imports'] else ''}，ruff {sc['ruff']}；判定 {sc['ok']}。"]
    for cc, v in sm["runs"].items():
        L.append(f"- 短冒烟 {cc}：{v['steps']} 步，loss {v['loss_first_last'][0]:.4f} → {v['loss_first_last'][1]:.4f}（有限 {v['loss_finite']}），"
                 f"验证 loss {v['val_loss']:.4f}；学习率前缀 {v['lr_prefix']}；逐批键 = 索引流 {v['batch_keys_eq_stream']}，整轮 {v['epoch_sha_eq_stream_prefix']}；"
                 f"记录项缺 {v['record_missing']}；{v['seconds']:.0f} 秒。")
    L += ["", "## 6. 记录项（供 T 核对）", "",
          "- checkpoint 的 `args`：mix、action_space、lr_total_steps；`mix`：" + "、".join(G3B_RECORD) + "。",
          "- `mix.epochs[e]`：实际消费的个数、键序列 SHA-256、来源 × 请求 × 实际类别的次数；`--loss_trace` 每步另记学习率与这一批键的 SHA-256。",
          "- 全预算索引流的逐轮摘要：`runs/demogen/g3b/index.json` 的 digests（配置 → 种子 → 100 个 SHA-256）。T 的 checkpoint 里每轮的 sha256 应与它相同。",
          "- 归一化摘要：" + "，".join(f"{cc} {v['sha256'][:16]}" for cc, v in rl["normalizers"].items()) + "。", ""]
    L += ["## 7. 成本", "", "，".join(f"{s} {R[s]['seconds']:.0f} 秒" for s in G3B_STEPS) + "。", ""]
    out_md.write_text("\n".join(L))
    with open(out_js, "x") as fp:
        json.dump({**{s: R[s] for s in G3B_STEPS}, "stdcheck_reparsed": sc}, fp, ensure_ascii=False, default=float)
    print(f"写出 {out_md}、{out_js}")


def cmd_g3b(args):
    fn = {"synth": g3b_synth, "index": g3b_index, "real": g3b_real, "smoke": g3b_smoke, "report": g3b_report}.get(args.step)
    if fn is None:
        raise SystemExit("g3b 要给 --step synth|index|real|smoke|report")
    return fn(args)


# ======================================================================
# T：正式训练（docs/demogen/t.md"T 正式训练的设计"）
# ======================================================================
T_DIR = OUT / "t"
T_ORDER = [("C4", 0)] + [(c, 0) for c in ("C1", "C2", "C3", "C5", "C6")] + [(c, s) for s in (1, 2) for c in ("C1", "C2", "C3", "C4", "C5", "C6")]
T_STEPS_EPOCH, T_CONSUMED = 898, 57472                              # 每轮步数、每轮消费的样本数（丢尾 25）
T_ALLOWED_IGNORE = ("Agents/", ".claude/")                          # 工作区允许的 diff：.gitignore 里本地的两条忽略
T_ROLES = {"C1": ["states", "aug", "embeddings"], "C2": ["states", "aug", "objaug", "embeddings"],
           "C3": ["states", "aug", "g2_dual", "g2_fix", "embeddings"],
           "C4": ["states", "aug", "objaug", "g2_dual", "g2_fix", "g2_obj", "embeddings"],
           "C5": ["states", "aug", "objaug", "g2_dual", "embeddings"],
           "C6": ["states", "aug", "objaug", "g2_dual", "g2_fix", "g2_obj", "embeddings"]}   # 每个配置实际读取的文件（MixSource 的规则）
T_NEG = G3B_DIR / "smoke_C4"                                        # 反例：第 0 轮只消费了 19200
T_POLL, T_RES_EVERY = 2.0, 10.0                                     # 轮询间隔、资源采样间隔（秒）
T_LOAD_TRIES, T_LOAD_WAIT = 10, 2.0                                 # 读 checkpoint：最多 10 次，间隔 2 秒
T_SECOND_AFTER = 2                                                  # 第二组等第一组完成第 2 轮再派发（单跑基线用第 1、2 轮）
T_CONC_AT = 2                                                       # 第二组完成第 2 轮时做第一次并发的核对
T_CONC_RULE = {"gpu_peak_mib": 20 * 1024, "mem_avail_min_mib": 12 * 1024, "throughput_ratio_min": 1.1}
TD = T_DIR                                                          # 本次用的目录（--outdir 只用于暂存目录里的试运行）
T_LR = []                                                           # 89,800 步的学习率参照（按需算一次）


def t_git(*a):
    import subprocess
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout


def t_sha_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for b in iter(lambda: fp.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def t_workspace():
    """工作区（按 cerebel.provenance 的算法）：HEAD、diff 的 SHA-256、未跟踪的文件；ok = diff 只是 .gitignore 新增的两条忽略、没有未跟踪的文件。"""
    import hashlib
    head = t_git("rev-parse", "--verify", "HEAD").decode().strip()
    diff = t_git("diff", "HEAD", "--binary", "--no-color", "--no-ext-diff")
    files = t_git("diff", "HEAD", "--name-only").decode().split()
    untracked = [p for p in t_git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0") if p]
    lines = diff.decode(errors="replace").splitlines()
    added = [x[1:] for x in lines if x.startswith("+") and not x.startswith("+++")]
    removed = [x[1:] for x in lines if x.startswith("-") and not x.startswith("---")]
    ok = files == [".gitignore"] and sorted(added) == sorted(T_ALLOWED_IGNORE) and not removed and not untracked
    return {"head": head, "diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None, "diff_files": files, "added": added,
            "removed": removed, "untracked": untracked, "ok": ok}


def t_lr_ref():
    if not T_LR:
        from cerebel.demogen import sampler as MS
        from cerebel.policies.schedule import cosine_lr
        T_LR.extend(cosine_lr(s, MS.TOTAL_STEPS, 1000) * 1e-4 for s in range(MS.TOTAL_STEPS))
    return T_LR


def t_plan_load():
    p = TD / "plan.json"
    if not p.exists():
        raise SystemExit(f"{p} 不存在，先跑 --step plan")
    return json.load(open(p))


def t_groups(plan, st):
    """排队顺序里每个位置实际用的组：有重跑时换成同配置、同种子的 <组名>_retry1（新目录）。"""
    out = []
    for g in plan["groups"]:
        if g["name"] in st["retries"]:
            r = t_group_entry(g["config"], g["seed"], TD, plan["max_steps"], plan["save_every"] if plan["dry"] else None, name=g["name"] + "_retry1")
            out.append({**r, "retry_of": g["name"]})
        else:
            out.append(g)
    return out


def t_group_entry(c, s, d, max_steps=0, save_every=None, name=None):
    """一组的命令：与 G3b 冒烟相同，只是不给 --max_steps（试运行才给）。"""
    name = name or f"{c}_s{s}"
    out, log = d / name, d / f"{name}.log"
    rel = g3b_rel
    argv = [sys.executable, "-u", "scripts/train_libero.py", "--mix", c, "--object_names", "--seed", str(s), "--out", rel(out),
            "--loss_trace", rel(out / "trace.jsonl")]
    if max_steps:
        argv += ["--max_steps", str(max_steps)]
    if save_every:
        argv += ["--save_every", str(save_every)]
    return {"name": name, "config": c, "seed": s, "out": rel(out), "trace": rel(out / "trace.jsonl"), "log": rel(log), "argv": argv,
            "provenance_command": [argv[0], *argv[2:]], "shell": " ".join(["python", *argv[1:]]) + f" > {rel(log)} 2>&1"}


def t_plan(cli):
    """plan：建立 runs/demogen/t/（已存在就拒绝），写下 18 条命令、排队顺序、参照摘要（重算）、运行版本与实际 diff、资源。"""
    import re
    import shutil
    from cerebel.demogen import sampler as MS
    dry = bool(cli.dry_steps)
    if dry and (TD == T_DIR or not cli.dry_groups):
        raise SystemExit("试运行（--dry_steps）只能写到 --outdir 给的暂存目录，并要给 --dry_groups")
    if TD.exists():
        raise SystemExit(f"{TD} 已存在，不覆盖")
    ws = t_workspace()
    head_files = t_git("show", "--name-only", "--format=", "HEAD").decode().split()
    prev_files = t_git("show", "--name-only", "--format=", "HEAD^").decode().split()
    version_ok = "scripts/demogen.py" in head_files and "docs/demogen/t.md" in prev_files
    if not dry and not (ws["ok"] and version_ok):
        raise SystemExit(f"工作区或运行版本不符：{ws}，HEAD 改动 {head_files}，HEAD^ 改动 {prev_files}")
    # ---- 参照摘要 ----
    log = (G3B_DIR / "smoke_C4.log").read_text()
    pat = re.compile(r"^数据：(\S+) (.+)（(\d+) 字节）SHA-256 ([0-9a-f]{64})$", re.M)
    refs = {m[1]: {"path": m[2], "bytes": int(m[3]), "sha256": m[4]} for m in pat.finditer(log)}
    for role, r in refs.items():
        r["recomputed"] = t_sha_file(r["path"])
        r["bytes_now"] = Path(r["path"]).stat().st_size
        r["equal"] = r["recomputed"] == r["sha256"] and r["bytes_now"] == r["bytes"]
    split_log = re.search(r"训练 / 验证划分清单的 SHA-256 ([0-9a-f]{64})", log)[1]
    real = json.load(open(G3B_DIR / "real.json"))
    norm = {c: real["normalizers"][c]["sha256"] for c in MS.CONFIGS}
    index_path = G3B_DIR / "index.json"
    index = json.load(open(index_path))
    digests = index["digests"]
    shape_ok = (sorted(digests) == sorted(MS.CONFIGS) and all(sorted(digests[c]) == ["0", "1", "2"] for c in digests)
                and all(len(digests[c][s]) == 100 and all(len(x) == 64 for x in digests[c][s]) for c in digests for s in digests[c]))
    ref_ok = (sorted(refs) == sorted(T_ROLES["C4"]) and all(r["equal"] for r in refs.values()) and split_log == G2F_SPLIT_SHA
              and len({norm[c] for c in ("C1", "C2", "C3", "C4")}) == 1 and len({norm[c] for c in ("C5", "C6")}) == 1
              and norm["C1"] != norm["C5"] and real["ok"] and index["ok"] and shape_ok)
    if not ref_ok:
        raise SystemExit(f"参照摘要不符：{ {k: v['equal'] for k, v in refs.items()} }，划分 {split_log}，归一化 {norm}，index 形状 {shape_ok}")
    # ---- 命令与资源 ----
    order = T_ORDER if not dry else [tuple(x.split("_s")) for x in cli.dry_groups.split(",")]
    order = [(c, int(s)) for c, s in order]
    epochs = math.ceil(cli.dry_steps / T_STEPS_EPOCH) if dry else MS.HPARAMS["epochs"]
    save_every = 1 if dry else 10
    TD.mkdir(parents=True)
    groups = [t_group_entry(c, s, TD, cli.dry_steps if dry else 0, save_every if dry else None) for c, s in order]
    du = shutil.disk_usage(ROOT)
    plan = {"dir": g3b_rel(TD), "dry": dry, "epochs": epochs, "steps": epochs * T_STEPS_EPOCH, "max_steps": cli.dry_steps if dry else 0,
            "save_every": save_every, "workers": 8, "run_version": ws["head"], "run_version_check": {"head_files": head_files, "prev_files": prev_files,
                                                                                                     "ok": version_ok},
            "workspace": ws, "environment_yml_sha256": t_sha_file(ROOT / "environment.yml"),
            "references": {"data_files": refs, "split_manifest_sha256": G2F_SPLIT_SHA, "split_in_smoke_log": split_log, "normalizer": norm,
                           "index_json_sha256": t_sha_file(index_path), "roles": T_ROLES},
            "digests": digests, "order": [g["name"] for g in groups], "groups": groups, "jobs_max": 2,
            "rules": {"second_after_epoch": T_SECOND_AFTER, "concurrency_check_at_epoch": T_CONC_AT, "concurrency": T_CONC_RULE,
                      "load_tries": T_LOAD_TRIES, "load_wait_s": T_LOAD_WAIT},
            "resources": {"disk_free_gib": du.free / 2 ** 30, "nproc": os.cpu_count(), **t_resources()},
            "created_at": time_now()}
    with open(TD / "plan.json", "x") as fp:
        json.dump(plan, fp, ensure_ascii=False, indent=1)
    print(f"plan：{len(groups)} 组，运行版本 {ws['head'][:12]}，diff {ws['diff_files']} {ws['diff_sha256'] and ws['diff_sha256'][:16]}，"
          f"参照 {len(refs)} 个文件相同，index {plan['references']['index_json_sha256'][:16]}")
    for g in groups:
        print("  " + g["shell"])


def t_resources():
    """资源采样：整卡与逐进程显存（MiB）、利用率、MemAvailable（MiB）、负载、盘。"""
    import shutil
    import subprocess
    r = {"t": time_now()}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20, check=True).stdout.strip().split(",")
        r.update(gpu_used_mib=float(q[0]), gpu_total_mib=float(q[1]), gpu_util=float(q[2]), gpu_temp=float(q[3]))
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        r["gpu_apps"] = {x.split(",")[0].strip(): float(x.split(",")[1]) for x in a.splitlines() if x.strip()}
    except Exception as e:                                          # 掉卡等：记下原因
        r["gpu_error"] = repr(e)
    mem = dict(x.split(":", 1) for x in open("/proc/meminfo").read().splitlines())
    r["mem_avail_mib"] = int(mem["MemAvailable"].split()[0]) / 1024
    r["mem_total_mib"] = int(mem["MemTotal"].split()[0]) / 1024
    r["load1"] = os.getloadavg()[0]
    r["disk_free_gib"] = shutil.disk_usage(ROOT).free / 2 ** 30
    return r


def t_load_ckpt(path):
    """读已写完的 checkpoint：等大小与修改时间稳定，读后再核一次没被改写；半写或读失败就重试（最多 T_LOAD_TRIES 次）。"""
    import time
    import torch
    last = None
    for i in range(T_LOAD_TRIES):
        try:
            s1 = path.stat()
            time.sleep(0.5)
            s2 = path.stat()
            if (s1.st_size, s1.st_mtime_ns) != (s2.st_size, s2.st_mtime_ns):
                raise OSError("文件还在写")
            ck = torch.load(path, map_location="cpu", weights_only=False)
            s3 = path.stat()
            if (s3.st_size, s3.st_mtime_ns) != (s2.st_size, s2.st_mtime_ns):
                raise OSError("读取期间文件被改写")
            return ck, {"tries": i + 1, "mtime": s2.st_mtime, "mtime_ns": s2.st_mtime_ns, "size": s2.st_size}
        except Exception as e:
            last = repr(e)
            time.sleep(T_LOAD_WAIT)
    return None, {"tries": T_LOAD_TRIES, "error": last}


class TTrace:
    """增量读 trace.jsonl（只读完整的行）：buffers 头、逐步 (step, loss, lr)、末行汇总。"""

    def __init__(self, path):
        self.path, self.pos, self.head, self.steps, self.final, self.bad = Path(path), 0, None, [], None, []

    def poll(self):
        if not self.path.exists():
            return
        with open(self.path, "rb") as fp:
            fp.seek(self.pos)
            data = fp.read()
        end = data.rfind(b"\n")
        if end < 0:
            return
        self.pos += end + 1
        for line in data[:end + 1].decode().splitlines():
            try:
                x = json.loads(line)
            except ValueError:
                self.bad.append(line[:200])
                continue
            if "buffers" in x:
                self.head = True
            elif "final" in x:
                self.final = x["final"]
            elif "step" in x:
                self.steps.append((x["step"], x["loss"], x.get("lr")))
            else:
                self.bad.append(line[:200])


def t_epoch_items(e, ck, tr, digests):
    """第 e 轮的核对：mix.epochs[e]（epoch、消费、全长摘要）与 trace 里这一轮的 898 步（连续、loss 有限、学习率逐位）。"""
    eps = (ck.get("mix") or {}).get("epochs") or []
    rec = eps[e] if len(eps) > e else None
    lo, hi = e * T_STEPS_EPOCH, (e + 1) * T_STEPS_EPOCH
    st = tr.steps[lo:hi]
    lr = t_lr_ref()
    items = {"record": rec is not None, "epoch_field": rec is not None and rec.get("epoch") == e,
             "consumed": rec is not None and rec.get("n") == T_CONSUMED,
             "digest": rec is not None and e < len(digests) and rec.get("sha256") == digests[e],
             "trace_steps": len(st) == T_STEPS_EPOCH and [x[0] for x in st] == list(range(lo + 1, hi + 1)),
             "loss_finite": len(st) > 0 and all(isinstance(x[1], float) and math.isfinite(x[1]) for x in st),
             "lr": len(st) == T_STEPS_EPOCH and all(x[2] == lr[x[0] - 1] for x in st if 0 < x[0] <= len(lr)),
             "trace_clean": not tr.bad}
    info = {"n": rec and rec.get("n"), "sha256": rec and rec.get("sha256"), "steps": len(st),
            "loss_mean": float(np.mean([x[1] for x in st])) if st else None, "lr_first_last": [st[0][2], st[-1][2]] if st else None}
    return {"epoch": e, "items": items, "info": info, "ok": all(items.values())}


def t_norm_sha(sd):
    """checkpoint 里 policy 或 EMA 的归一化缓冲区 → normalizer_digest 的总摘要。"""
    from cerebel.data.demogen_mix import normalizer_digest
    from cerebel.policies.normalizer import LinearNormalizer
    nd = LinearNormalizer()
    nd.load_state_dict({k[len("normalizer."):]: v for k, v in sd.items() if k.startswith("normalizer.")})
    return normalizer_digest(nd)["sha256"]


def t_const_items(ck, g, plan):
    """常量项：args、mix 记录（文件、划分、归一化）、provenance（提交号、diff、未跟踪、环境、命令行）。"""
    from cerebel.demogen import sampler as MS
    a, mix, prov = ck.get("args") or {}, ck.get("mix") or {}, ck.get("provenance") or {}
    c, s = g["config"], g["seed"]
    refs = plan["references"]["data_files"]
    files = mix.get("data_files") or []
    nref = plan["references"]["normalizer"][c]
    return {"args_mix": a.get("mix") == c and a.get("seed") == s and a.get("action_space") == MS.CONFIGS[c][0],
            "args_lr_total": a.get("lr_total_steps") == MS.TOTAL_STEPS,
            "args_max_steps": a.get("max_steps") == plan["max_steps"],
            "args_no_aug_noise": a.get("aug") is None and a.get("state_noise") == 0.0,
            "args_hparams": all(k in a and a[k] == v and type(a[k]) is type(v) for k, v in MS.HPARAMS.items()),
            "args_defaults": a.get("workers") == plan["workers"] and a.get("save_every") == plan["save_every"],
            "args_paths": a.get("out") == g["out"] and a.get("loss_trace") == g["trace"],
            "mix_record_complete": bool(mix) and not [k for k in G3B_RECORD if k not in mix],
            "mix_config_seed": mix.get("config") == c and mix.get("seed") == s and mix.get("lr_total_steps") == MS.TOTAL_STEPS,
            "data_roles": [x.get("role") for x in files] == T_ROLES[c],
            "data_sha": bool(files) and all(x.get("sha256") == refs.get(x.get("role"), {}).get("sha256") for x in files),
            "data_prov_same": (prov.get("data") or {}).get("files") == files,
            "split": mix.get("split_manifest_sha256") == G2F_SPLIT_SHA and (prov.get("data") or {}).get("split_manifest_sha256") == G2F_SPLIT_SHA,
            "normalizer_record": (mix.get("normalizer") or {}).get("sha256") == nref,
            "normalizer_buffers": "policy" in ck and "ema" in ck and t_norm_sha(ck["policy"]) == nref and t_norm_sha(ck["ema"]) == nref,
            "prov_commit": prov.get("git_commit") == plan["run_version"],
            "prov_diff": prov.get("git_dirty") == bool(plan["workspace"]["diff_sha256"]) and prov.get("git_diff_sha256") == plan["workspace"]["diff_sha256"],
            "prov_untracked": prov.get("git_untracked") == plan["workspace"]["untracked"],
            "prov_env": prov.get("environment_yml_sha256") == plan["environment_yml_sha256"],
            "prov_command": prov.get("command") == g["provenance_command"] and prov.get("cwd") == str(ROOT)}


def t_gate_eval(run_dir, g, plan):
    """首轮放行：读已写完的 checkpoint（半写就重试；可用后面的 checkpoint 里累计的 mix.epochs 回查第 0 轮）。"""
    ck, ld = t_load_ckpt(Path(run_dir) / "latest.pt")
    res = {"run": g3b_rel(Path(run_dir)), "group": g["name"], "load": ld}
    if ck is None:
        return {**res, "ok": False, "failed": ["load"]}
    tr = TTrace(Path(run_dir) / "trace.jsonl")
    tr.poll()
    ep = t_epoch_items(0, ck, tr, plan["digests"][g["config"]][str(g["seed"])])
    const = t_const_items(ck, g, plan)
    failed = [k for k, v in {**ep["items"], **const}.items() if not v]
    return {**res, "ckpt_epoch": ck.get("epoch"), "epochs_in_ckpt": len((ck.get("mix") or {}).get("epochs") or []), "epoch0": ep, "const": const,
            "trace_steps_total": len(tr.steps), "failed": failed, "ok": not failed}


def t_gate(cli):
    """gate：不给 --run 时核 C4 s0（写 gate.json）；给了 --run 时核那个目录（写 gate_<目录名>.json；反例测试用）。"""
    import torch
    plan = t_plan_load()
    if cli.run:
        rd = Path(cli.run) if Path(cli.run).is_absolute() else ROOT / cli.run
        a = torch.load(rd / "latest.pt", map_location="cpu", weights_only=False)["args"]   # 按那个目录的配置与种子，期望 T 的命令
        g = t_group_entry(a["mix"], a["seed"], rd.parent, name=rd.name)
        path = TD / f"gate_{rd.name}.json"
    else:
        g = t_groups(plan, t_state_load())[0]
        rd, path = t_abs(g["out"]), TD / "gate.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    res = t_gate_eval(rd, g, plan)
    with open(path, "x") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1, default=float)
    print(f"gate {g['name']}：{'通过' if res['ok'] else '不通过'}，不符的项 {res['failed']}；第 0 轮 {res.get('epoch0', {}).get('info')}")
    if not res["ok"]:
        raise SystemExit(1)


def t_state_load():
    p = TD / "queue_state.json"
    return json.load(open(p)) if p.exists() else {"groups": {}, "jobs": 2, "gate": None, "concurrency": None, "retries": {}, "stop": None}


def t_state_save(st):
    p = TD / "queue_state.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1, default=float))
    os.replace(tmp, p)


def t_abs(p):
    return Path(p) if Path(p).is_absolute() else ROOT / p


def t_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                                            # 僵尸进程不算活着
        return open(f"/proc/{pid}/stat").read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


class TRun:
    """一组训练的进程与逐轮核对。"""

    def __init__(self, g, plan, st, ev):
        self.g, self.plan, self.st, self.ev = g, plan, st, ev
        self.out = t_abs(g["out"])
        self.tr = TTrace(t_abs(g["trace"]))
        self.digests = plan["digests"][g["config"]][str(g["seed"])]
        self.rec = st["groups"].setdefault(g["name"], {"status": "pending", "checked": 0, "epoch_end": {}, "failed": None})
        self.proc, self.last_ns, self.load_fail = None, None, 0
        self.checks = None

    def launch(self):
        import subprocess
        if self.out.exists() or t_abs(self.g["log"]).exists():
            raise SystemExit(f"{self.g['name']} 的目录或日志已存在，不覆盖")
        self.checks = open(TD / "checks" / f"{self.g['name']}.jsonl", "x", buffering=1)
        log = open(t_abs(self.g["log"]), "x")
        self.proc = subprocess.Popen(self.g["argv"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTHONNOUSERSITE": "1"}, start_new_session=True)
        log.close()
        self.rec.update(status="running", pid=self.proc.pid, start=time_now())
        self.ev("launch", name=self.g["name"], pid=self.proc.pid)

    def attach(self):                                               # 重启 run 时：进程仍在的组接着核对
        self.checks = open(TD / "checks" / f"{self.g['name']}.jsonl", "a", buffering=1)
        self.tr.poll()
        self.rec["attached"] = True
        self.ev("attach", name=self.g["name"], pid=self.rec["pid"], checked=self.rec["checked"])

    def alive(self):
        if self.proc is not None:
            return self.proc.poll() is None
        return t_alive(self.rec["pid"])

    def kill(self, why):
        import signal
        try:
            os.killpg(self.rec["pid"], signal.SIGTERM)
        except OSError as e:
            why += f"（SIGTERM 失败：{e!r}）"
        self.ev("kill", name=self.g["name"], why=why)

    def poll(self):
        """新写完的轮次逐轮核对；返回这次新核的轮次结果。"""
        lp = self.out / "latest.pt"
        if not lp.exists() or lp.stat().st_mtime_ns == self.last_ns:
            return []
        ck, ld = t_load_ckpt(lp)
        if ck is None:
            self.load_fail += 1
            self.ev("load_retry", name=self.g["name"], info=ld, count=self.load_fail)
            return []
        self.load_fail, self.last_ns = 0, ld["mtime_ns"]
        self.tr.poll()
        n = len((ck.get("mix") or {}).get("epochs") or [])
        const = t_const_items(ck, self.g, self.plan)
        out = []
        for e in range(self.rec["checked"], n):
            r = t_epoch_items(e, ck, self.tr, self.digests)
            r["const_ok"], r["const_failed"] = all(const.values()), [k for k, v in const.items() if not v]
            r["ok"] = r["ok"] and r["const_ok"]
            r["t_seen"], r["ckpt_epoch"] = time_now(), ck.get("epoch")
            if e == n - 1:
                self.rec["epoch_end"][str(e)] = ld["mtime"]
            self.checks.write(json.dumps(r, default=float) + "\n")
            out.append(r)
            if not r["ok"] and not self.rec["failed"]:
                self.rec["failed"] = {"kind": "check", "epoch": e, "items": [k for k, v in r["items"].items() if not v] + r["const_failed"]}
        self.rec["checked"] = n
        return out


def t_run(cli):
    """run：按 plan 的顺序派发、逐轮核对、C4 s0 第 0 轮后 gate、第一次并发的核对、资源采样；遇到停止条件就停止派发。"""
    import time
    plan = t_plan_load()
    neg = TD / f"gate_{T_NEG.name}.json"
    if not neg.exists() or json.load(open(neg))["ok"]:
        raise SystemExit(f"反例测试 {neg} 不存在或判为通过，不开跑")
    ws = t_workspace()
    if ws["head"] != plan["run_version"] or ws["diff_sha256"] != plan["workspace"]["diff_sha256"] or ws["untracked"] != plan["workspace"]["untracked"]:
        raise SystemExit(f"工作区与 plan 不同：{ws}")
    (TD / "checks").mkdir(exist_ok=True)
    st = t_state_load()
    if st["stop"]:
        if not cli.retry:
            raise SystemExit(f"上次停下：{st['stop']}；处理后用 --retry 或停下汇报")
    evf = open(TD / "queue.jsonl", "a", buffering=1)

    def ev(kind, **kw):
        x = {"t": time_now(), "event": kind, **kw}
        evf.write(json.dumps(x, ensure_ascii=False, default=float) + "\n")
        print(time.strftime("%H:%M:%S"), kind, json.dumps(kw, ensure_ascii=False, default=float)[:400], flush=True)

    if cli.retry:                                                   # 基础设施故障、原因已排除：同配置同种子新目录从头重跑一次
        rec = st["groups"].get(cli.retry)
        if cli.retry in st["retries"] or not rec or rec["status"] != "failed" or (rec.get("failed") or {}).get("kind") != "infra":
            raise SystemExit(f"{cli.retry} 不能重跑：{rec}（只有基础设施故障、且只重跑一次）")
        st["retries"][cli.retry] = {"t": time_now(), "why": cli.why}
        st["stop"] = None
        ev("retry", name=cli.retry, why=cli.why)
    groups = t_groups(plan, st)
    res_fp = open(TD / "resources.jsonl", "a", buffering=1)
    runs, pending = {}, []
    for g in groups:
        rec = st["groups"].get(g["name"])
        if rec is None or rec["status"] == "pending":
            pending.append(g)
        elif rec["status"] == "running":
            r = TRun(g, plan, st, ev)
            if r.alive():
                r.attach()
                runs[g["name"]] = r
            else:
                rec.update(status="failed", failed={"kind": "unknown", "why": "重启 run 时进程已不在"})
                st["stop"] = f"{g['name']} 在 run 停止期间结束，状态未知"
        elif rec["status"] == "failed":
            st["stop"] = st["stop"] or f"{g['name']} 失败"
    first = groups[0]["name"]
    last_res, launched_second = 0.0, any(st["groups"].get(g["name"], {}).get("status") not in (None, "pending") for g in groups[1:])
    t_save = 0.0
    while True:
        now = time_now()
        if now - last_res >= T_RES_EVERY:                           # 资源采样
            r = t_resources()
            r["running"] = {}
            for name, run in runs.items():
                try:
                    import psutil
                    p = psutil.Process(run.rec["pid"])
                    kids = p.children(recursive=True)
                    r["running"][name] = {"pid": run.rec["pid"], "rss_mib": p.memory_info().rss / 2 ** 20,
                                          "rss_children_mib": sum(k.memory_info().rss for k in kids) / 2 ** 20, "children": len(kids)}
                except Exception as e:
                    r["running"][name] = {"error": repr(e)}
            res_fp.write(json.dumps(r, default=float) + "\n")
            last_res = now
        for name, run in list(runs.items()):                        # 逐轮核对
            for x in run.poll():
                if not x["ok"]:
                    ev("check_failed", name=name, epoch=x["epoch"], items=run.rec["failed"])
            if run.rec["failed"] and run.rec["status"] == "running" and run.alive():
                run.kill(f"第 {run.rec['failed']['epoch']} 轮核对不符")
                st["stop"] = st["stop"] or f"{name} 第 {run.rec['failed']['epoch']} 轮核对不符：{run.rec['failed']['items']}"
            if name == first and st["gate"] is None and run.rec["checked"] >= 1:   # 首轮放行
                gp = TD / "gate.json"
                res = t_gate_eval(run.out, run.g, plan)
                with open(gp, "x") as fp:
                    json.dump(res, fp, ensure_ascii=False, indent=1, default=float)
                st["gate"] = res["ok"]
                ev("gate", ok=res["ok"], failed=res["failed"], info=res.get("epoch0", {}).get("info"))
                if not res["ok"]:
                    run.kill("首轮放行不通过")
                    run.rec["failed"] = run.rec["failed"] or {"kind": "gate", "items": res["failed"]}
                    st["stop"] = "首轮放行不通过"
            if not run.alive():                                     # 进程结束
                time.sleep(1.0)
                run.last_ns = None if run.rec["checked"] < plan["epochs"] else run.last_ns
                for x in run.poll():
                    if not x["ok"]:
                        ev("check_failed", name=name, epoch=x["epoch"], items=run.rec["failed"])
                run.tr.poll()
                rc = run.proc.wait() if run.proc is not None else None
                tb = "Traceback" in t_abs(run.g["log"]).read_text(errors="replace")
                run.rec.update(end=time_now(), returncode=rc, final_trace=run.tr.final is not None, trace_steps=len(run.tr.steps), traceback=tb)
                complete = (run.rec["checked"] == plan["epochs"] and run.tr.final is not None and run.tr.final.get("steps") == plan["steps"]
                            and (rc == 0 or (rc is None and not tb)) and not run.rec["failed"])
                if complete:
                    run.rec["status"] = "done"
                else:
                    run.rec["status"] = "failed"
                    if not run.rec["failed"]:
                        tail = t_abs(run.g["log"]).read_text(errors="replace").splitlines()[-30:]
                        run.rec["failed"] = {"kind": "infra", "returncode": rc, "checked": run.rec["checked"], "log_tail": tail,
                                             "resources": t_resources()}
                    st["stop"] = st["stop"] or f"{name} 失败：{run.rec['failed'].get('kind')}"
                run.checks.close()
                ev("exit", name=name, returncode=rc, status=run.rec["status"], checked=run.rec["checked"],
                   minutes=(run.rec["end"] - run.rec["start"]) / 60)
                del runs[name]
        # 第一次并发的核对
        if st["concurrency"] is None and launched_second and len(groups) > 1:
            g1, g2 = st["groups"].get(groups[0]["name"]), st["groups"].get(groups[1]["name"])
            if g2 and g2.get("checked", 0) > T_CONC_AT and g2.get("status") != "pending":
                st["concurrency"] = t_concurrency(g1, g2)
                st["jobs"] = st["concurrency"]["jobs"]
                with open(TD / "concurrency.json", "x") as fp:
                    json.dump(st["concurrency"], fp, ensure_ascii=False, indent=1, default=float)
                ev("concurrency", **{k: v for k, v in st["concurrency"].items() if k != "samples"})
        # 派发
        while pending and not st["stop"]:
            if runs and st["gate"] is not True:
                break
            if len(runs) >= min(st["jobs"], plan["jobs_max"]):
                break
            if launched_second and st["concurrency"] is None and runs:   # 第一次并发的核对做完之前不派第三组
                break
            if pending[0]["name"] != first and first in runs and runs[first].rec["checked"] <= T_SECOND_AFTER:
                break
            w = t_workspace()
            if w["head"] != plan["run_version"] or w["diff_sha256"] != plan["workspace"]["diff_sha256"] or w["untracked"] != plan["workspace"]["untracked"]:
                st["stop"] = f"派发 {pending[0]['name']} 前发现工作区与 plan 不同"
                ev("workspace_changed", ws=w)
                break
            g = pending.pop(0)
            r = TRun(g, plan, st, ev)
            r.launch()
            runs[g["name"]] = r
            if g["name"] != first and len(runs) > 1 and not launched_second:
                launched_second = True
                st["groups"][g["name"]]["first_concurrent"] = True
        if now - t_save >= 5 or not runs:
            t_state_save(st)
            t_save = now
        if not runs and (not pending or st["stop"]):
            break
        time.sleep(T_POLL)
    t_state_save(st)
    ev("queue_end", stop=st["stop"], done=[n for n, r in st["groups"].items() if r["status"] == "done"],
       pending=[g["name"] for g in pending])
    if st["stop"]:
        raise SystemExit(f"停下：{st['stop']}")


def t_concurrency(r1, r2):
    """第一次并发：显存峰值、MemAvailable 最低值（第二组派发之后的采样），以及合计吞吐 / 单跑吞吐（每轮秒数 = 相邻两次 latest.pt 写完的时间差）。"""
    t2 = r2["start"]
    samples = [json.loads(x) for x in open(TD / "resources.jsonl")]
    over = [x for x in samples if x["t"] >= t2]
    e1 = {int(k): v for k, v in r1["epoch_end"].items()}
    e2 = {int(k): v for k, v in r2["epoch_end"].items()}

    def durs(ends, keep):
        return [ends[e] - ends[e - 1] for e in sorted(ends) if e - 1 in ends and keep(e, ends)]
    solo = durs(e1, lambda e, en: en[e] <= t2)
    c2 = durs(e2, lambda e, en: e >= 1)
    c1 = durs(e1, lambda e, en: 0 in e2 and en[e - 1] >= e2[0])
    gpu_peak = max((x.get("gpu_used_mib", float("nan")) for x in over), default=float("nan"))
    mem_min = min((x["mem_avail_mib"] for x in over), default=float("nan"))
    med = lambda v: float(np.median(v)) if v else float("nan")
    ratio = (1 / med(c1) + 1 / med(c2)) / (1 / med(solo)) if solo and c1 and c2 else float("nan")
    rule = T_CONC_RULE
    keep = gpu_peak <= rule["gpu_peak_mib"] and mem_min >= rule["mem_avail_min_mib"] and ratio >= rule["throughput_ratio_min"]
    per_proc = {}
    for x in over:
        for pid, mib in (x.get("gpu_apps") or {}).items():
            per_proc[pid] = max(per_proc.get(pid, 0.0), mib)
    return {"t": time_now(), "solo_epoch_s": solo, "first_concurrent_epoch_s": c1, "second_concurrent_epoch_s": c2,
            "solo_median_s": med(solo), "first_median_s": med(c1), "second_median_s": med(c2), "throughput_ratio": ratio,
            "gpu_peak_mib": gpu_peak, "gpu_per_process_peak_mib": per_proc, "mem_avail_min_mib": mem_min, "n_samples": len(over),
            "rule": rule, "keep_two": bool(keep), "jobs": 2 if keep else 1}


def t_check(cli):
    """check：对一组已有的轮次做一次同样的核对（只打印，不写文件）。"""
    plan = t_plan_load()
    g = next((x for x in t_groups(plan, t_state_load()) + plan["groups"] if x["name"] == cli.run), None)
    if g is None:
        raise SystemExit(f"plan 里没有 {cli.run}")
    ck, ld = t_load_ckpt(t_abs(g["out"]) / "latest.pt")
    if ck is None:
        raise SystemExit(f"读不了 checkpoint：{ld}")
    tr = TTrace(t_abs(g["trace"]))
    tr.poll()
    n = len(ck["mix"]["epochs"])
    rs = [t_epoch_items(e, ck, tr, plan["digests"][g["config"]][str(g["seed"])]) for e in range(n)]
    const = t_const_items(ck, g, plan)
    bad = [r["epoch"] for r in rs if not r["ok"]]
    print(f"{g['name']}：{n} 轮，不符的轮次 {bad}，常量项不符 {[k for k, v in const.items() if not v]}，trace {len(tr.steps)} 步，末行 {tr.final is not None}")


def t_weights_digest(sd):
    """权重摘要（按 train_libero.py 的 weights_digest 另写）：按名字排序，dtype、形状、字节都算进去，取前 16 位。"""
    import hashlib
    import torch
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(f"{k}{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:16]


def t_deep_diff(a, b, path=""):
    """两份 checkpoint 按内容比较：张量与数组按 dtype、形状、字节；浮点数按值（NaN 视为相同）；其余按 ==。返回不同的位置。"""
    import torch
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: 键不同 {sorted(map(str, set(a) ^ set(b)))[:5]}"] if set(a) != set(b) else []
        for k in sorted(set(a) & set(b), key=str):
            out += t_deep_diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        x, y = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
        if x.dtype != y.dtype or x.shape != y.shape:
            return [path]
        if x.dtype == torch.bfloat16:
            x, y = x.view(torch.int16), y.view(torch.int16)
        return [] if x.numpy().tobytes() == y.numpy().tobytes() else [path]
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return [] if a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes() else [path]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return [path]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += t_deep_diff(x, y, f"{path}[{i}]")
        return out
    if isinstance(a, float) and isinstance(b, float):
        return [] if a == b or (math.isnan(a) and math.isnan(b)) else [path]
    return [] if type(a) is type(b) and a == b else [path]


def t_accept(cli):
    """accept：逐组验收（t.md 第 4 节），写 accept.json。前向在 CPU 上做（T 期间卡上不跑别的）。"""
    import torch
    from cerebel.policies.loading import load_policy
    plan = t_plan_load()
    path = TD / "accept.json"
    if path.exists():
        raise SystemExit(f"{path} 已存在，不覆盖")
    st = t_state_load()
    groups = t_groups(plan, st)
    notdone = [g["name"] for g in groups if st["groups"].get(g["name"], {}).get("status") != "done"]
    if notdone:
        raise SystemExit(f"还有没完成的组：{notdone}")
    t0 = time_now()
    bases = g3b_bases()
    batch = {}
    for space, (cfg, _, va, _) in bases.items():
        b = next(iter(torch.utils.data.DataLoader(va, 64, shuffle=False, num_workers=0)))
        batch[space] = (b, cfg.action_dim)
    refs = plan["references"]["data_files"]
    files_now = {role: t_sha_file(r["path"]) == r["sha256"] for role, r in refs.items()}
    lr = t_lr_ref()
    E, S = plan["epochs"], plan["steps"]
    want = [f"ep{e:04d}.pt" for e in range(plan["save_every"], E + 1, plan["save_every"])] + ["latest.pt"]
    last_name = f"ep{E:04d}.pt"
    out = {"groups": {}, "files_now": files_now}
    for g in groups:
        name, c = g["name"], g["config"]
        rd = t_abs(g["out"])
        rec = st["groups"][name]
        present = sorted(p.name for p in rd.glob("*.pt"))
        ck = torch.load(rd / last_name, map_location="cpu", weights_only=False)
        cl = torch.load(rd / "latest.pt", map_location="cpu", weights_only=False)
        tr = TTrace(rd / "trace.jsonl")
        tr.poll()
        dg = plan["digests"][c][str(g["seed"])]
        eps = [t_epoch_items(e, ck, tr, dg) for e in range(E)]
        mixe = ck["mix"]["epochs"]
        steps = tr.steps
        fin = tr.final or {}
        const = t_const_items(ck, g, plan)
        finite = all(bool(torch.isfinite(v).all()) for sd in (ck["policy"], ck["ema"]) for v in sd.values() if torch.is_floating_point(v))
        policy, a, cfg, _ = load_policy(rd / last_name, torch.device("cpu"))
        b, adim = batch[a.action_space]
        torch.manual_seed(0)
        pred = policy.predict_action(b["obs"])["action_pred"]
        diff = t_deep_diff(ck, cl)
        checks = {}                                                 # 每轮取最后一条（run 重启后可能重核过同一轮）
        for x in open(TD / "checks" / f"{name}.jsonl"):
            x = json.loads(x)
            checks[x["epoch"]] = x
        items = {
            "epochs_100": len(mixe) == E and all(r["items"]["record"] and r["items"]["epoch_field"] and r["items"]["consumed"]
                                                 and r["items"]["digest"] for r in eps),
            "last_step": len(steps) == S and [x[0] for x in steps] == list(range(1, S + 1)),
            "loss_finite": all(isinstance(x[1], float) and math.isfinite(x[1]) for x in steps),
            "lr_all": len(steps) == S and all(x[2] == lr[x[0] - 1] for x in steps),
            "trace_clean": not tr.bad and tr.head is True,
            "final_line": (fin.get("steps") == S and fin.get("val") == ck["val_loss"] and fin.get("val_per_instr") == ck["val_loss_per_instr"]
                           and fin.get("policy") == t_weights_digest(ck["policy"]) and fin.get("ema") == t_weights_digest(ck["ema"])),
            "ckpt_epoch": ck["epoch"] == E - 1,
            **{f"const_{k}": v for k, v in const.items()},
            "data_files_now": all(files_now.get(x["role"]) for x in ck["mix"]["data_files"]),
            "weights_finite": finite,
            "forward_finite": tuple(pred.shape) == (64, a.horizon, adim) and bool(torch.isfinite(pred).all()),
            "last_eq_latest": not diff,
            "checkpoints": sorted(want) == present,
            "checks_all_ok": sorted(checks) == list(range(E)) and all(x["ok"] for x in checks.values()),
            "process_ok": rec.get("returncode") == 0 or (rec.get("returncode") is None and rec.get("attached") and not rec.get("traceback"))}
        losses = [x[1] for x in steps[-T_STEPS_EPOCH:]]
        out["groups"][name] = {
            "config": c, "seed": g["seed"], "items": items, "failed": [k for k, v in items.items() if not v], "ok": all(items.values()),
            "diff_last_latest": diff[:10], "present": present, "forward_shape": list(pred.shape),
            "sha256_last": t_sha_file(rd / last_name), "sha256_latest": t_sha_file(rd / "latest.pt"),
            "final_train_loss": float(np.mean(losses)) if losses else None, "val_loss": ck["val_loss"],
            "val_loss_per_instr": ck["val_loss_per_instr"], "weights": {"policy": fin.get("policy"), "ema": fin.get("ema")},
            "minutes": (rec["end"] - rec["start"]) / 60, "start": rec["start"], "end": rec["end"], "retry_of": g.get("retry_of")}
        print(f"  {name}：{'通过' if out['groups'][name]['ok'] else '不通过 ' + str(out['groups'][name]['failed'])}  "
              f"train {out['groups'][name]['final_train_loss']:.4f}  val {ck['val_loss']:.4f}", flush=True)
    out["ok"] = all(v["ok"] for v in out["groups"].values()) and len(out["groups"]) == len(plan["groups"])
    out["seconds"] = time_now() - t0
    with open(path, "x") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1, default=float)
    print(f"accept：{'全部通过' if out['ok'] else '有不通过的组'}（{len(out['groups'])} 组，{out['seconds']:.0f} 秒）")
    if not out["ok"]:
        raise SystemExit(1)


def t_report(cli):
    """report：合并 plan、gate、反例、并发核对、accept、事件与资源 → report.md、results.json（只描述）。"""
    import subprocess
    import time
    plan = t_plan_load()
    out_md, out_js = TD / "report.md", TD / "results.json"
    if out_md.exists() or out_js.exists():
        raise SystemExit("报告已存在，不覆盖")
    st = t_state_load()
    gate = json.load(open(TD / "gate.json"))
    neg = json.load(open(TD / f"gate_{T_NEG.name}.json"))
    conc = json.load(open(TD / "concurrency.json")) if (TD / "concurrency.json").exists() else None
    acc = json.load(open(TD / "accept.json"))
    events = [json.loads(x) for x in open(TD / "queue.jsonl")]
    res = [json.loads(x) for x in open(TD / "resources.jsonl")]
    groups = t_groups(plan, st)
    ws, refs = plan["workspace"], plan["references"]
    G = acc["groups"]
    spans = {g["name"]: (G[g["name"]]["start"], G[g["name"]]["end"]) for g in groups}

    def overlap(n):
        s, e = spans[n]
        return {m: (min(e, e2) - max(s, s2)) / 60 for m, (s2, e2) in spans.items() if m != n and min(e, e2) > max(s, s2)}
    du = subprocess.run(["du", "-sb", str(TD)], capture_output=True, text=True).stdout.split()[0]
    hm = lambda t: time.strftime("%m-%d %H:%M", time.localtime(t))
    L = ["# T 正式训练", "", "设计见 docs/demogen/t.md“T 正式训练的设计”。只描述，不设新门，不跑评估。", ""]
    L += ["## 1. 运行版本、实际 diff、参照摘要", "",
          f"- 运行版本：{plan['run_version']}（HEAD 改动 {plan['run_version_check']['head_files']}，上一个提交改动 {plan['run_version_check']['prev_files']}）。",
          f"- 实际 diff：{ws['diff_files']}，新增 {ws['added']}，删除 {ws['removed']}，SHA-256 {ws['diff_sha256']}；未跟踪的文件 {len(ws['untracked'])} 个。",
          f"- environment.yml：{plan['environment_yml_sha256']}", "",
          "| 项 | SHA-256（前 16 位） | 重算相同 |", "|---|---|---|"]
    L += [f"| {k} | {v['sha256'][:16]} | {'是' if v['equal'] else '否'} |" for k, v in refs["data_files"].items()]
    L += [f"| 划分清单 | {refs['split_manifest_sha256'][:16]} | 冒烟日志 {'相同' if refs['split_in_smoke_log'] == refs['split_manifest_sha256'] else '不同'} |",
          f"| 归一化 C1～C4 | {refs['normalizer']['C1'][:16]} | — |", f"| 归一化 C5、C6 | {refs['normalizer']['C5'][:16]} | — |",
          f"| index.json | {refs['index_json_sha256'][:16]} | — |", ""]
    L += ["## 2. 首轮放行与反例", "",
          f"- C4 s0 第 0 轮：{'通过' if gate['ok'] else '不通过'}；读 checkpoint {gate['load'].get('tries')} 次；"
          f"消费 {gate['epoch0']['info']['n']}，摘要 {str(gate['epoch0']['info']['sha256'])[:16]}；trace {gate['epoch0']['info']['steps']} 步；不符的项 {gate['failed']}。",
          f"- 反例（G3b 的 smoke_C4）：{'判为不通过（符合预期）' if not neg['ok'] else '判为通过（gate 失效）'}；"
          f"消费 {neg.get('epoch0', {}).get('info', {}).get('n')}；不符的项 {neg['failed']}。", ""]
    L += ["## 3. 18 组的验收", "", "| 组 | 验收 | 不符的项 | 开始 | 耗时（分钟） | 并发（同时在跑的组：重叠分钟） |", "|---|---|---|---|---|---|"]
    for g in groups:
        v = G[g["name"]]
        L.append(f"| {g['name']} | {'通过' if v['ok'] else '不通过'} | {', '.join(v['failed']) or '—'} | {hm(v['start'])} | {v['minutes']:.1f} | "
                 + ("，".join(f"{m} {x:.0f}" for m, x in overlap(g["name"]).items()) or "单跑") + " |")
    L += ["", f"- 验收项（每组 {len(next(iter(G.values()))['items'])} 项）：" + "、".join(next(iter(G.values()))["items"]), ""]
    L += ["## 4. 最终的训练 loss 与验证 loss（只记录，不排名，不用于挑选）", "", "| 配置 | 种子 0 | 种子 1 | 种子 2 |", "|---|---|---|---|"]
    by = {(v["config"], v["seed"]): v for v in G.values()}
    for c in ("C1", "C2", "C3", "C4", "C5", "C6"):
        L.append(f"| {c} | " + " | ".join(f"{by[(c, s)]['final_train_loss']:.4f} / {by[(c, s)]['val_loss']:.4f}" if (c, s) in by else "—" for s in (0, 1, 2)) + " |")
    L += ["", "- 训练 loss 为第 99 轮 898 步的平均，验证 loss 为 ep0100.pt 记录的 EMA 验证 loss。", ""]
    bad = [x for x in events if x["event"] in ("kill", "check_failed", "retry", "load_retry", "workspace_changed")]
    fails = {n: {k: v for k, v in r["failed"].items() if k not in ("log_tail", "resources")} | {"log_last": (r["failed"].get("log_tail") or [""])[-1][:200]}
             for n, r in st["groups"].items() if r.get("failed")}
    L += ["## 5. 中断与重跑", "", f"- 事件：{len(bad)} 条（kill、check_failed、retry、load_retry、workspace_changed）。" + ("" if not bad else "")]
    L += [f"  - {x['event']} {json.dumps({k: v for k, v in x.items() if k not in ('t', 'event')}, ensure_ascii=False)[:300]}" for x in bad]
    L += [f"- 失败的组：{fails or '无'}；重跑：{st['retries'] or '无'}。", ""]
    gpu = [x["gpu_used_mib"] for x in res if "gpu_used_mib" in x]
    util = [x["gpu_util"] for x in res if "gpu_util" in x]
    mem = [x["mem_avail_mib"] for x in res]
    per = {}
    for x in res:
        for name, v in (x.get("running") or {}).items():
            pid = str(v.get("pid"))
            if pid in (x.get("gpu_apps") or {}):
                per[name] = max(per.get(name, 0.0), x["gpu_apps"][pid])
    first, last = min(v["start"] for v in G.values()), max(v["end"] for v in G.values())
    L += ["## 6. 资源与成本", "",
          f"- 显存（整卡，含桌面约 0.4 GiB）：峰值 {max(gpu):.0f} MiB / {res[0].get('gpu_total_mib', float('nan')):.0f} MiB；"
          f"单组进程峰值 {min(per.values()):.0f}～{max(per.values()):.0f} MiB。" if gpu and per else "- 显存：无采样。",
          f"- GPU 利用率：平均 {np.mean(util):.0f}%。" if util else "",
          f"- 内存：MemAvailable 最低 {min(mem) / 1024:.1f} GiB（共 {res[0]['mem_total_mib'] / 1024:.1f} GiB）。",
          f"- 磁盘：runs/demogen/t/ 共 {int(du) / 2 ** 30:.2f} GiB；结束时盘上剩 {res[-1]['disk_free_gib']:.0f} GiB。",
          (f"- 第一次并发的核对：单跑每轮 {conc['solo_median_s']:.1f} 秒；并发时两组每轮 {conc['first_median_s']:.1f} / {conc['second_median_s']:.1f} 秒，"
           f"合计吞吐为单跑的 {conc['throughput_ratio']:.2f} 倍；显存峰值 {conc['gpu_peak_mib']:.0f} MiB，MemAvailable 最低 {conc['mem_avail_min_mib'] / 1024:.1f} GiB；"
           f"判定：{'保持两组并发' if conc['keep_two'] else '改为串行'}。") if conc else "- 第一次并发的核对：没有做（没有并发）。",
          f"- 总耗时：{(last - first) / 3600:.2f} 小时（{hm(first)} 到 {hm(last)}）；18 组单组耗时合计 {sum(v['minutes'] for v in G.values()) / 60:.2f} 小时；"
          f"accept {acc['seconds']:.0f} 秒。", "", "口径：只描述；不设新门；不跑评估。"]
    data = {"plan": {k: v for k, v in plan.items() if k != "digests"}, "gate": gate, "negative": neg, "concurrency": conc,
            "accept": acc, "state": st, "disk_bytes": int(du), "events_bad": bad,
            "resources": {"gpu_peak_mib": max(gpu) if gpu else None, "gpu_per_group_peak_mib": per, "gpu_util_mean": float(np.mean(util)) if util else None,
                          "mem_avail_min_mib": min(mem) if mem else None, "samples": len(res)},
            "hours": (last - first) / 3600}
    out_md.write_text("\n".join(x for x in L if x is not None) + "\n")
    with open(out_js, "x") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=1, default=float)
    print("\n".join(L))


def cmd_t(args):
    global TD
    TD = Path(args.outdir) if args.outdir else T_DIR
    fn = {"plan": t_plan, "gate": t_gate, "run": t_run, "check": t_check, "accept": t_accept, "report": t_report}.get(args.step)
    if fn is None:
        raise SystemExit("t 要给 --step plan|gate|run|check|accept|report")
    return fn(args)


# ======================================================================
# E：评估（docs/demogen/eval.md）。E1 清单（只读元数据）、评估队列（沿用 T 的 run / check 框架）、E0 用旧模型验证管线
# ======================================================================
E1_DIR = OUT / "e1"
E0_DIR = OUT / "e0"
E_D5 = (1, 7, 2)                                                    # 被操作物体的三条指令
E_TARGET = {1: "akita_black_bowl_1", 7: "cream_cheese_1", 2: "wine_bottle_1"}
E_IRR = {1: ("wine_bottle_1", "plate_1"), 7: ("wine_bottle_1", "plate_1"), 2: ("akita_black_bowl_1", "cream_cheese_1", "plate_1")}
E_PLANNED = 102600                                                  # E1 计划回合上限
E_REF_SCALE = 0.0005                                                # 0.5 毫米参照
E_CODE = ("src", "scripts", "tests", "environment.yml")             # 运行版本：这些路径相对 plan 的提交不变（文档可以改）
E_POLL, E_RES_EVERY = 2.0, 10.0
E_CTRL = (("queue.jsonl", "jsonl"), ("resources.jsonl", "jsonl"), ("recovery.jsonl", "jsonl"), ("queue_state.json", "json"))
E_REF_WHY = ("main_skipped", "main_zero_offset")                    # obs_ref 合法的缺失原因（main_missing 说明主测不全，不算合法）
E_EP_KEYS = ("success", "steps", "achieved", "unavailable", "goal_true_at_start", "seed", "start", "fixtures")   # eval_libero.py 的 EPISODE_KEYS
E_NO_SKIP = ("insitu", "repeat", "obsdemo")                         # 这些条件不会跳过回合：回合数必须等于计划
rel = g3b_rel                                                       # 仓库内的路径写成相对路径


def e_job(model, k, cond, episodes, root, obj=None, tag=None, events=None, trace=False, extra=()):
    """一个作业 = 模型 × 指令 × 条件（一次 eval_libero.py，只评一条指令）。
    cond：insitu / repeat（原位）、real5（真实挪动 5 厘米）、obsdemo（G_rel 主测）、obs5（目标物体 obs 5 厘米）、irr5（无关物体 obs 5 厘米）、
          ref_obsdemo / ref_obs5 / ref_irr5（对应条件的 0.5 毫米参照，依赖主测作业）。
    events：None = #1、#7、#2 记事件（--record_events 被操作物体），其余不记；也可以显式给 True / False。"""
    tgt = E_TARGET.get(k)
    tag = tag or (f"{cond}_i{k}" + (f"_{obj}" if cond in ("irr5", "ref_irr5") else ""))
    ev = (k in E_D5) if events is None else events
    a = ["--instr", str(k), "--episodes", str(episodes), "--seed", "0", "--videos", "0", "--control", "absolute"]
    disp, dobj, scale, full, dep = None, None, None, False, None
    if cond == "real5":
        disp, dobj, scale, full = "real", tgt, 0.05, True
    elif cond == "obsdemo":
        disp, dobj, full = "obs_demo", tgt, True
    elif cond == "obs5":
        disp, dobj, scale, full = "obs", tgt, 0.05, True
    elif cond == "irr5":
        disp, dobj, scale, full = "obs", obj, 0.05, True
    elif cond.startswith("ref_"):
        main = cond[4:]
        disp, dobj, scale = "obs_ref", (obj if main == "irr5" else tgt), E_REF_SCALE
        dep = f"{model['id']}/{main}_i{k}" + (f"_{obj}" if main == "irr5" else "")
    if disp:
        a += ["--displace", disp, "--displace_object", dobj]
        if scale is not None:
            a += ["--displace_scale", repr(scale)]
    if ev:
        a += ["--record_events", tgt]
    if full:
        a.append("--record_full")
    a += list(extra)
    return {"name": f"{model['id']}/{tag}", "model": model["id"], "config": model.get("config"), "seed": model.get("seed"), "k": k,
            "cond": cond, "object": dobj, "displace": disp, "scale": scale, "events": tgt if ev else None, "full": full,
            "episodes": episodes, "seeds": [1000 * k, 1000 * k + episodes - 1], "ckpt": model["ckpt"], "sha256": model["sha256"],
            "ema": model["ema"], "rep": model["rep"], "out": rel(root / "jobs" / model["id"] / tag), "trace": bool(trace),
            "args": a, "depends": dep}


def e1_model_jobs(m, root):
    """一个模型在 E1 里的 43 个作业（5700 回合）：原位 11 × 200（#1、#7、#2 记事件、开逐步摘要）、真实挪动 3 × 200、obs_demo 3 × 100、
    目标物体 obs 3 × 100、无关物体 obs 7 × 100、零扰动复跑 3 × 100（开逐步摘要）、0.5 毫米参照 13 × 100。"""
    jobs = [e_job(m, k, "insitu", 200, root, trace=k in E_D5) for k in range(11)]
    jobs += [e_job(m, k, "real5", 200, root) for k in E_D5]
    jobs += [e_job(m, k, "obsdemo", 100, root) for k in E_D5]
    jobs += [e_job(m, k, "obs5", 100, root) for k in E_D5]
    jobs += [e_job(m, k, "irr5", 100, root, obj=o) for k in E_D5 for o in E_IRR[k]]
    jobs += [e_job(m, k, "repeat", 100, root, trace=True) for k in E_D5]
    for k in E_D5:
        jobs += [e_job(m, k, "ref_obsdemo", 100, root), e_job(m, k, "ref_obs5", 100, root)]
        jobs += [e_job(m, k, "ref_irr5", 100, root, obj=o) for o in E_IRR[k]]
    return jobs


def e_workspace(plan):
    """运行版本：E_CODE 路径相对 plan 的 run_version 没有改动（含未提交的、未跟踪的）；文档可以改。"""
    rv = plan["run_version"]
    head = t_git("rev-parse", "HEAD").decode().strip()
    changed = t_git("diff", "--name-only", rv, "--", *E_CODE).decode().split()
    untracked = [p for p in t_git("ls-files", "--others", "--exclude-standard", "-z", "--", *E_CODE).decode().split("\0") if p]
    return {"head": head, "run_version": rv, "changed": changed, "untracked": untracked, "ok": not changed and not untracked}


def e_plan_write(d, plan):
    d.mkdir(parents=True, exist_ok=True)
    p = d / "plan.json"
    with open(p, "x") as fp:                                       # 已有就拒绝
        json.dump(plan, fp, ensure_ascii=False, indent=1)
    return p


def e_dry(d):
    """作业目录在仓库外（暂存目录）= 试运行：运行版本照记，不强制。"""
    return not Path(d).resolve().is_relative_to(ROOT)


def e_plan_new(d, jobs, models, jobs_max, note):
    head = t_git("rev-parse", "HEAD").decode().strip()
    ws = e_workspace({"run_version": head})
    if not ws["ok"] and not e_dry(d):
        raise SystemExit(f"代码路径有未提交的改动或未跟踪的文件，不写 plan：{ws}")
    names = [j["name"] for j in jobs]
    assert len(set(names)) == len(names), "作业名重复"
    assert all(j["depends"] is None or j["depends"] in names for j in jobs), "依赖的作业不在清单里"
    counts = {}
    for j in jobs:
        c = counts.setdefault(j["cond"], {"jobs": 0, "episodes": 0})
        c["jobs"] += 1
        c["episodes"] += j["episodes"]
    return {"created": time_now(), "run_version": head, "note": note, "jobs_max": jobs_max, "models": models, "jobs": jobs,
            "n_jobs": len(jobs), "episodes_total": sum(j["episodes"] for j in jobs), "counts": counts}


def e1_models():
    """accept.json → 18 个模型（只读元数据：路径、文件哈希、EMA 摘要；不载入、不读权重）。"""
    acc = json.load(open(T_DIR / "accept.json"))
    if not acc["ok"]:
        raise SystemExit("accept.json 不是全部通过")
    models, seen = [], set()
    for name, g in acc["groups"].items():
        key = (g["config"], g["seed"])
        assert g["ok"] and key not in seen, (name, key)
        seen.add(key)
        path = T_DIR / name / "ep0100.pt"
        models.append({"id": f"{g['config']}_s{g['seed']}", "config": g["config"], "seed": g["seed"], "t_dir": name,
                       "ckpt": rel(path), "sha256": g["sha256_last"], "ema": g["weights"]["ema"],
                       "rep": "delta_abs" if g["config"] in ("C5", "C6") else "target",
                       "exists": path.is_file(), "bytes": path.stat().st_size if path.is_file() else None})
    assert len(models) == 18 and seen == {(c, s) for c in ("C1", "C2", "C3", "C4", "C5", "C6") for s in (0, 1, 2)}
    return sorted(models, key=lambda m: (m["seed"], m["config"]))


def e1_plan(cli):
    """E1 的作业清单（E0 步 1）：只从 accept.json 读路径与哈希，不载入任何 T 权重。→ runs/demogen/e1/plan.json
    --outdir：写到这个目录（如新版清单 runs/demogen/e1_v2/；作业的输出也在它下面）；不给时与以前相同。已有 plan.json 就拒绝。"""
    d = Path(cli.outdir) if getattr(cli, "outdir", None) else E1_DIR
    models = e1_models()
    jobs = [j for m in models for j in e1_model_jobs(m, d)]
    plan = e_plan_new(d, jobs, models, jobs_max=None,
                      note="E1 的作业清单（E0 写）：只有元数据；jobs_max 由 E0 的并发核对定下后在 E1 开跑时给 --jobs")
    if plan["episodes_total"] != E_PLANNED or plan["n_jobs"] != 18 * 43:
        raise SystemExit(f"清单回合数 {plan['episodes_total']}（应为 {E_PLANNED}）、作业数 {plan['n_jobs']}（应为 774）")
    p = e_plan_write(d, plan)
    print(f"E1 清单：{plan['n_jobs']} 个作业、{plan['episodes_total']} 回合 → {p}")
    for c, v in plan["counts"].items():
        print(f"  {c:12s} {v['jobs']:4d} 个作业 {v['episodes']:6d} 回合")


# ---------------- 控制文件 ----------------
def e_ctrl_check(path, kind):
    """控制文件的完整性：没有 NUL；jsonl 每行都以换行结尾、都能解析；json 能解析。不存在算完整。→ (ok, 说明)"""
    if not path.exists():
        return True, "不存在"
    raw = path.read_bytes()
    nul = raw.count(b"\0")
    if nul:
        return False, f"有 NUL（{nul} 字节）"
    if kind == "json":
        try:
            json.loads(raw)
        except ValueError as e:
            return False, f"不能解析：{e}"
        return True, "完整"
    if raw and not raw.endswith(b"\n"):
        return False, "最后一行没有换行（半行）"
    for i, line in enumerate(raw.split(b"\n")[:-1]):
        try:
            json.loads(line)
        except ValueError:
            return False, f"第 {i + 1} 行不能解析"
    n = raw.count(b"\n")
    return True, f"{n} 行"


def e_fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def e_atomic_write(path, text):
    """原子写：写临时文件 → fsync → rename → fsync 目录。"""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fp:
        fp.write(text)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)
    e_fsync_dir(path.parent)


def e_append(path, obj):
    """追加一行 JSON 并 fsync。"""
    with open(path, "a") as fp:
        fp.write(json.dumps(obj, ensure_ascii=False, default=float) + "\n")
        fp.flush()
        os.fsync(fp.fileno())


def e_state_load(d, plan):
    p = d / "queue_state.json"
    st = json.load(open(p)) if p.exists() else {"jobs": {}, "stop": None, "retries": {}, "infra": {}}
    for j in plan["jobs"]:
        st["jobs"].setdefault(j["name"], {"status": "pending", "attempt": 0})
    return st


def e_out(job, rec):
    return job["out"] + ("_retry1" if rec.get("attempt", 0) else "")


def e_pstart(pid):
    """/proc/<pid>/stat 的 starttime（开机后的时钟滴答）：防 PID 被别的进程重用。"""
    try:
        return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def e_alive(rec):
    return rec.get("pid") is not None and t_alive(rec["pid"]) and e_pstart(rec["pid"]) == rec.get("pstart")


def e_argv(job, st, jobs):
    out = e_out(job, st["jobs"][job["name"]])
    argv = [sys.executable, "-u", "scripts/eval_libero.py", "--ckpt", job["ckpt"], *job["args"]]
    if job["depends"]:
        main = jobs[job["depends"]]
        argv += ["--displace_from", str(Path(e_out(main, st["jobs"][main["name"]])) / "results.json")]
    return argv + ["--expect_sha256", job["sha256"], "--expect_ema", job["ema"], "--out", out]


# ---------------- 作业的产物核对 ----------------
E_TRACE_RESET = r"^reset seed=(-?\d+) fixtures=[01] [0-9a-f]{16}$"
E_TRACE_STEP = r"^step [0-9a-f]{16} [0-9a-f]{16}$"


def e_job_check(job, rec, jobs, st):
    """一个作业的产物：日志与 results.json 没有 NUL、能解析、回合种子恰为计划的范围（不重、不缺）、命令参数与身份核对相符、
    事件 / 全精度记录 / 参照方向 / target_check / 逐步摘要齐全。→ {"items", "ok", "complete", "summary"}；
    complete = results.json 存在且能解析（区分"没跑完"与"跑完但不符"）。"""
    out = ROOT / e_out(job, rec)
    log = Path(str(out) + ".log")
    it = {}
    raw_log = log.read_bytes() if log.exists() else b""
    it["log_exists"] = log.exists()
    it["log_no_nul"] = b"\0" not in raw_log
    it["log_no_traceback"] = b"Traceback" not in raw_log
    rp = out / "results.json"
    it["results_exists"] = rp.exists()
    rep = None
    if rp.exists():
        raw = rp.read_bytes()
        it["results_no_nul"] = b"\0" not in raw
        try:
            rep = json.loads(raw)
        except ValueError:
            rep = None
        it["results_parse"] = rep is not None
    summary = {}
    if rep is not None:
        pis = rep["per_instruction"]
        it["one_instruction"] = len(pis) == 1 and pis[0]["index"] == job["k"]
        res = pis[0]
        eps, sk = res["episodes"], res.get("skipped_episodes", [])
        seeds = [e["seed"] for e in eps] + [e["seed"] for e in sk]
        it["seeds_exact"] = sorted(seeds) == list(range(job["seeds"][0], job["seeds"][1] + 1))
        it["episode_order"] = [e["seed"] for e in eps] == sorted(e["seed"] for e in eps)
        it["counts"] = res["n"] == len(eps) and res["successes"] == sum(bool(e["success"]) for e in eps)
        it["rates"] = (res["success_rate"] is None and res["stderr"] is None) if not eps else isinstance(res["success_rate"], float)
        if job["cond"] in E_NO_SKIP:                               # 原位、零扰动复跑、obs_demo：回合数等于计划，不许跳过
            it["no_skip"] = len(eps) == job["episodes"] and not sk
        if not eps:                                                 # n = 0 只在每个计划种子都有合法跳过原因时才算完成
            it["n0_legal"] = job["displace"] in ("real", "obs", "obs_ref") and len(sk) == job["episodes"]
        ea = rep["eval_args"]
        want_from = None
        if job["depends"]:
            main = jobs[job["depends"]]
            want_from = str(Path(e_out(main, st["jobs"][main["name"]])) / "results.json")
        got = {k: ea.get(k) for k in ("instr", "episodes", "seed", "videos", "control", "displace", "displace_object", "record_events",
                                      "record_full", "displace_from", "expect_sha256", "expect_ema")}
        want = {"instr": str(job["k"]), "episodes": job["episodes"], "seed": 0, "videos": 0, "control": "absolute", "displace": job["displace"],
                "displace_object": job["object"], "record_events": job["events"], "record_full": True if job["full"] else None,
                "displace_from": want_from, "expect_sha256": job["sha256"], "expect_ema": job["ema"]}
        it["args"] = got == want and (job["scale"] is None or ea["displace_scale"] == job["scale"])
        it["ckpt"] = rep["ckpt"] == str(ROOT / job["ckpt"])
        it["identity"] = rep.get("identity") == {"sha256": job["sha256"], "ema": job["ema"]}
        if job["events"]:
            it["events"] = all((e.get("events") or {}).get("object") == job["events"] for e in eps)
        if job["displace"] in ("obs", "obs_demo") and job["full"]:
            it["offset_full"] = all("offset_full" in e["displace"] for e in eps)
        if job["displace"] == "real":
            it["settled_full"] = all("settled_pos_full" in e["displace"] and "start_pos_full" in e["displace"] for e in eps)
        if job["displace"] in ("real", "obs"):                      # 每个跳过都有原因：几次尝试都无效，逐次记了原因
            it["skipped_invalid"] = all(s["displace"]["ok"] is False and s["displace"]["tries"] >= 1
                                        and len(s["displace"]["attempts"]) == s["displace"]["tries"]
                                        and all(a.get("invalid") for a in s["displace"]["attempts"]) for s in sk)
        if job["displace"] == "obs_ref":
            it["ref_fields"] = all(e["displace"].get("mode") == "obs_ref" and "unit" in e["displace"] for e in eps)
            it["ref_missing_reason"] = all(s["displace"].get("why") in E_REF_WHY for s in sk)
        if job["rep"] == "delta_abs":
            it["target_check"] = all("target_check" in e for e in eps)
        if job["trace"]:
            it.update(e_trace_check(Path(str(out) + ".trace"), eps, in_situ=job["displace"] is None))
        steps = [e["steps"] for e in eps]
        summary = {"n": len(eps), "skipped": len(sk), "successes": res["successes"], "steps_total": int(sum(steps))}
    ok = all(it.values()) and rep is not None
    return {"items": it, "failed": [k for k, v in it.items() if not v], "ok": ok, "complete": rep is not None, "summary": summary}


# ---------------- 队列 ----------------
def e_resources(procs, st):
    r = t_resources()
    try:
        import psutil
        r["cpu_percent"] = psutil.cpu_percent(interval=None)
        r["running"] = {}
        for name in procs:
            pid = st["jobs"][name]["pid"]
            try:
                p = psutil.Process(pid)
                r["running"][name] = {"pid": pid, "rss_mib": p.memory_info().rss / 2 ** 20, "cpu": p.cpu_percent(interval=None)}
            except Exception as e:
                r["running"][name] = {"error": repr(e)}
    except ImportError:
        pass
    return r


def e_run(cli):
    """run：按 plan 的顺序派发（依赖的主测完成后才派参照），最多 --jobs 个并发；每个作业结束后核产物；遇到失败就停止派发，
    等在跑的结束后停下。重启时：进程仍在（PID 与启动时刻都相符）的作业接着等；进程不在而产物完整、核对通过的记为完成；
    产物不完整的记为状态未知，要用户确认原因后用 --mark_infra 记为 infra，再 --retry（可以一次给多个）在 <目录>_retry1 整作业重跑一次。
    --only：只派发这些作业（逗号分隔；分批跑、故障注入用），其余待派发的作业留着不动。"""
    import subprocess
    import time
    d = Path(cli.dir)
    plan = json.load(open(d / "plan.json"))
    for name, kind in E_CTRL:
        ok, info = e_ctrl_check(d / name, kind)
        if not ok:
            raise SystemExit(f"控制文件 {name} 破损（{info}）：先用 --step repair --file {name} --why ... 处理（保留原件、记录恢复）")
    ws = e_workspace(plan)
    if not ws["ok"] and not e_dry(d):
        raise SystemExit(f"代码与 plan 的运行版本不同：{ws}")
    st = e_state_load(d, plan)
    jobs = {j["name"]: j for j in plan["jobs"]}
    qpath, rpath = d / "queue.jsonl", d / "resources.jsonl"

    def ev(kind, **kw):
        x = {"t": time_now(), "event": kind, **kw}
        e_append(qpath, x)
        print(time.strftime("%H:%M:%S"), kind, json.dumps(kw, ensure_ascii=False, default=float)[:300], flush=True)

    jobs_max = cli.jobs or plan["jobs_max"]
    if not jobs_max:
        raise SystemExit("要给 --jobs（并发数）")
    ev("queue_start", jobs=jobs_max, argv=sys.argv[1:], head=ws["head"])
    split = lambda s: [x for x in (s or "").split(",") if x]
    only = set(split(cli.only)) or None
    if only and not only <= set(jobs):
        raise SystemExit(f"--only 里有不在清单里的作业：{sorted(only - set(jobs))}")
    for name in split(cli.mark_infra):                              # 用户确认：进程不在的作业记为基础设施故障
        rec = st["jobs"].get(name)
        if not rec or rec["status"] != "unknown" or not cli.why:
            raise SystemExit(f"{name} 不能记为 infra：{rec}（只用于状态未知的作业，要给 --why）")
        rec.update(status="failed", failed={"kind": "infra", "why": cli.why, "confirmed": True, "was": rec.get("failed")})
        st["infra"][name] = {"t": time_now(), "why": cli.why}
        ev("mark_infra", name=name, why=cli.why)
    for name in split(cli.retry):                                   # 基础设施故障：新目录整作业重跑一次
        rec = st["jobs"].get(name)
        if not rec or rec["status"] != "failed" or (rec.get("failed") or {}).get("kind") != "infra" or rec.get("attempt", 0) or not cli.why:
            raise SystemExit(f"{name} 不能重跑：{rec}（只重跑基础设施故障、只重跑一次，要给 --why）")
        st["retries"][name] = {"t": time_now(), "why": cli.why, "prev": rec}
        st["jobs"][name] = {"status": "pending", "attempt": 1}
        ev("retry", name=name, why=cli.why, out=e_out(jobs[name], st["jobs"][name]))
    procs = {}
    for name, rec in st["jobs"].items():
        if rec["status"] != "running":
            continue
        if e_alive(rec):
            procs[name] = None
            rec["attached"] = True
            ev("attach", name=name, pid=rec["pid"])
            continue
        chk = e_job_check(jobs[name], rec, jobs, st)
        if chk["ok"]:
            rec.update(status="done", end=None, returncode=None, check=chk, unattended=True)
            ev("exit_unattended", name=name, status="done")
        else:
            rec.update(status="unknown", failed={"kind": "unknown", "why": "重启时进程已不在，产物不完整或不符", "check": chk})
            ev("unknown", name=name, failed=chk["failed"])
    blockers = [n for n, r in st["jobs"].items() if r["status"] in ("failed", "unknown")]
    st["stop"] = f"有失败或状态未知的作业：{blockers}" if blockers else None
    e_atomic_write(d / "queue_state.json", json.dumps(st, ensure_ascii=False, indent=1, default=float))
    sha_cache, last_res, t_save, dirty = {}, 0.0, 0.0, False
    while True:
        now = time_now()
        if now - last_res >= E_RES_EVERY:
            r = e_resources(procs, st)
            with open(rpath, "a") as fp:
                fp.write(json.dumps(r, default=float) + "\n")
            last_res = now
        for name in list(procs):
            rec, p = st["jobs"][name], procs[name]
            if (p.poll() is None) if p is not None else e_alive(rec):
                continue
            rc = p.wait() if p is not None else None
            chk = e_job_check(jobs[name], rec, jobs, st)
            rec.update(end=time_now(), returncode=rc, check=chk)
            if chk["ok"] and rc in (0, None):
                rec["status"] = "done"
            else:
                kind = ("infra" if (rc is not None and rc < 0) or (rc is None and not chk["complete"]) else
                        "check" if rc == 0 else "error")
                rec["status"] = "failed"
                tail = Path(str(ROOT / e_out(jobs[name], rec)) + ".log").read_text(errors="replace").splitlines()[-8:]
                rec["failed"] = {"kind": kind, "returncode": rc, "items": chk["failed"], "log_last": tail}
                st["stop"] = st["stop"] or f"{name} 失败（{kind}）"
            ev("exit", name=name, returncode=rc, status=rec["status"], failed=chk["failed"], minutes=(rec["end"] - rec["start"]) / 60,
               **chk["summary"])
            del procs[name]
            dirty = True
        while not st["stop"] and len(procs) < jobs_max:
            j = next((jobs[n] for n, r in st["jobs"].items() if r["status"] == "pending" and n in jobs and (only is None or n in only)
                      and (jobs[n]["depends"] is None or st["jobs"][jobs[n]["depends"]]["status"] == "done")), None)
            if j is None:
                break
            ck = ROOT / j["ckpt"]
            key = (str(ck), ck.stat().st_size, ck.stat().st_mtime_ns)
            if key not in sha_cache:
                sha_cache[key] = t_sha_file(ck)
            rec = st["jobs"][j["name"]]
            if sha_cache[key] != j["sha256"]:
                rec.update(status="failed", failed={"kind": "identity", "sha256": sha_cache[key]})
                st["stop"] = f"{j['name']} 的 checkpoint 文件哈希不符"
                ev("identity_failed", name=j["name"], sha256=sha_cache[key])
                break
            out = ROOT / e_out(j, rec)
            log, tr = Path(str(out) + ".log"), Path(str(out) + ".trace")
            if out.exists() or log.exists() or tr.exists():
                rec.update(status="failed", failed={"kind": "exists", "out": str(out)})
                st["stop"] = f"{j['name']} 的输出已存在，不覆盖"
                ev("exists", name=j["name"], out=str(out))
                break
            out.parent.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "PYTHONNOUSERSITE": "1"}
            env.pop("CEREBEL_TRACE", None)
            if j["trace"]:
                env["CEREBEL_TRACE"] = str(tr)
            argv = e_argv(j, st, jobs)
            fp = open(log, "x")
            p = subprocess.Popen(argv, cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            fp.close()
            rec.update(status="running", pid=p.pid, pstart=e_pstart(p.pid), start=time_now(), argv=argv[1:])
            procs[j["name"]] = p
            ev("launch", name=j["name"], pid=p.pid, out=e_out(j, rec))
            dirty = True
        if dirty or now - t_save >= 30:
            e_atomic_write(d / "queue_state.json", json.dumps(st, ensure_ascii=False, indent=1, default=float))
            t_save, dirty = now, False
        pending = [n for n, r in st["jobs"].items() if r["status"] == "pending" and (only is None or n in only)]
        if not procs and (st["stop"] or not pending or not any(
                jobs[n]["depends"] is None or st["jobs"][jobs[n]["depends"]]["status"] == "done" for n in pending)):
            break
        time.sleep(E_POLL)
    e_atomic_write(d / "queue_state.json", json.dumps(st, ensure_ascii=False, indent=1, default=float))
    done = sum(r["status"] == "done" for r in st["jobs"].values())
    ev("queue_end", stop=st["stop"], done=done, pending=sum(r["status"] == "pending" for r in st["jobs"].values()))
    if st["stop"]:
        raise SystemExit(f"停下：{st['stop']}")


def e_check(cli):
    """check：重新核对全部已完成作业的产物（不改状态），写 <目录>/checks/<时刻>.json。"""
    import time
    d = Path(cli.dir)
    plan = json.load(open(d / "plan.json"))
    st = e_state_load(d, plan)
    jobs = {j["name"]: j for j in plan["jobs"]}
    out = {}
    for name, j in jobs.items():
        rec = st["jobs"][name]
        out[name] = {"status": rec["status"], **(e_job_check(j, rec, jobs, st) if rec["status"] == "done" else {})}
    bad = [n for n, v in out.items() if v["status"] == "done" and not v["ok"]]
    (d / "checks").mkdir(exist_ok=True)
    p = d / "checks" / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(p, "x") as fp:
        json.dump({"jobs": out, "bad": bad, "done": sum(v["status"] == "done" for v in out.values())}, fp, ensure_ascii=False, indent=1)
    print(f"check：完成 {sum(v['status'] == 'done' for v in out.values())}/{len(out)}，核对不符 {bad} → {p}")
    return out


def e_repair(cli):
    """repair：控制文件（jsonl）末尾破损时，保留原件（recovery/ 下，记 SHA-256），只去掉末尾的 NUL 与半行，核对之前的完整行逐字节不变，
    在 recovery.jsonl 与 queue.jsonl 里记下恢复。中间有破损（坏行之后还有完整行）就拒绝；queue_state.json 不在这里修。"""
    import hashlib
    import time
    d = Path(cli.dir)
    if cli.file not in ("queue.jsonl", "resources.jsonl", "recovery.jsonl") or not cli.why:
        raise SystemExit("repair 只处理 queue.jsonl / resources.jsonl / recovery.jsonl，要给 --why")
    p = d / cli.file
    raw = p.read_bytes()
    keep, pos = 0, 0
    for line in raw.split(b"\n")[:-1]:
        try:
            if b"\0" in line:
                raise ValueError
            json.loads(line)
        except ValueError:
            break
        pos += len(line) + 1
        keep += 1
    rest = raw[pos:]
    if not rest:
        raise SystemExit(f"{cli.file} 没有破损")
    if b"\n" in rest.rstrip(b"\0"):
        raise SystemExit(f"{cli.file} 的破损不只在末尾（第 {keep + 1} 行之后还有完整行），不自动修，停下汇报")
    (d / "recovery").mkdir(exist_ok=True)
    bak = d / "recovery" / f"{cli.file}.{time.strftime('%Y%m%d_%H%M%S')}.orig"
    with open(bak, "xb") as fp:
        fp.write(raw)
    e_atomic_write(p, raw[:pos].decode())
    new = p.read_bytes()
    assert new == raw[:pos] and bak.read_bytes() == raw
    rec = {"t": time_now(), "file": cli.file, "why": cli.why, "orig_sha256": hashlib.sha256(raw).hexdigest(), "orig_bytes": len(raw),
           "backup": rel(bak), "kept_lines": keep, "kept_bytes": pos, "kept_sha256": hashlib.sha256(new).hexdigest(),
           "removed_bytes": len(rest), "removed_nul": rest.count(b"\0"), "removed_partial": rest.rstrip(b"\0").decode(errors="replace")[:200]}
    e_append(d / "recovery.jsonl", rec)
    e_append(d / "queue.jsonl", {"t": time_now(), "event": "repair", **{k: rec[k] for k in ("file", "why", "kept_lines", "removed_bytes")}})
    print(f"repair：{cli.file} 保留 {keep} 行（{pos} 字节），去掉末尾 {len(rest)} 字节（NUL {rec['removed_nul']}）；原件 {rel(bak)}")


# ---------------- 逐步摘要：按块读、前缀比较（E1 的零扰动复跑） ----------------
def e_trace_read(path):
    """读逐步摘要 → {"exists", "no_nul", "newline", "format", "blocks": [(种子, [行…]), …]}。每块从一行 reset 开始；
    最后不以换行结尾的半行不算进块（newline = False）；reset 之前的 step 行与认不出的行都记为格式不符。"""
    import re
    if not path.exists():
        return {"exists": False, "no_nul": False, "newline": False, "format": False, "blocks": []}
    raw = path.read_bytes()
    out = {"exists": True, "no_nul": b"\0" not in raw, "newline": raw.endswith(b"\n"), "format": True, "blocks": []}
    rr, rs = re.compile(E_TRACE_RESET), re.compile(E_TRACE_STEP)
    for x in raw.decode(errors="replace").split("\n")[:-1]:
        m = rr.match(x)
        if m:
            out["blocks"].append((int(m.group(1)), [x]))
        elif rs.match(x) and out["blocks"]:
            out["blocks"][-1][1].append(x)
        else:
            out["format"] = False
    return out


def e_trace_check(path, eps, in_situ):
    """逐步摘要的完整性：没有 NUL、以换行结尾、每行格式正确；原位作业另核：每个回合恰好一块（reset 的种子与回合相同、顺序相同），
    块里的 step 行数等于该回合的步数（缺行就不符）。"""
    t = e_trace_read(path)
    if not t["exists"]:
        return {"trace_exists": False}
    it = {"trace_exists": True, "trace_no_nul": t["no_nul"], "trace_newline": t["newline"], "trace_format": t["format"]}
    if in_situ:
        b = t["blocks"]
        it["trace_episodes"] = [s for s, _ in b] == [e["seed"] for e in eps] and [len(x) - 1 for _, x in b] == [e["steps"] for e in eps]
    return it


def e_eps_differ(a, b, seeds):
    """逐回合对照（同回合种子）：EPISODE_KEYS 或事件不同的种子。a、b = {种子: 回合}；a 里没有的种子也算不同。"""
    return [s for s in seeds if s not in a or s not in b or any(a[s].get(k) != b[s].get(k) for k in E_EP_KEYS)
            or a[s].get("events") != b[s].get("events")]


def e_trace_prefix(a_path, a_eps, b_path, b_eps, n):
    """零扰动复跑的前缀比较（eval.md 2.2）：a = 原位（如 200 回合），b = 复跑（n 回合）。
    先逐份核完整（e_trace_check 的原位规则：块的种子与计划顺序相符、step 行数等于步数、没有 NUL、以换行结尾、没有半行），
    再核 b 的回合种子恰为 a 的前 n 个，最后按回合种子比较这 n 个：EPISODE_KEYS、事件，以及摘要的整块逐行。
    不整份比，也不只比交集。a_eps、b_eps 是 results.json 里的回合列表（计划顺序）。"""
    ca, cb = e_trace_check(a_path, a_eps, True), e_trace_check(b_path, b_eps, True)
    seeds = [e["seed"] for e in b_eps]
    prefix = [e["seed"] for e in a_eps][:n]
    ga, gb = dict(e_trace_read(a_path)["blocks"]), dict(e_trace_read(b_path)["blocks"])
    ea, eb = {e["seed"]: e for e in a_eps}, {e["seed"]: e for e in b_eps}
    blocks = [s for s in seeds if s not in ga or ga[s] != gb.get(s)]
    epis = e_eps_differ(ea, eb, seeds)
    r = {"a_complete": all(ca.values()), "b_complete": all(cb.values()), "a_failed": [k for k, v in ca.items() if not v],
         "b_failed": [k for k, v in cb.items() if not v], "seeds_prefix": seeds == prefix and len(seeds) == n, "n": len(seeds),
         "blocks_differ": blocks[:20], "episodes_differ": epis[:20], "steps": sum(len(gb.get(s, [])) - 1 for s in seeds)}
    r["ok"] = r["a_complete"] and r["b_complete"] and r["seeds_prefix"] and not blocks and not epis
    return r


# ---------------- E1 的分析器（e --step analyze；只读产物，不跑仿真） ----------------
E1_REF_PLAN = E1_DIR / "plan.json"                                  # 原 E1 清单（只读）：新版清单规范化后要与它相同
E1_MAIN_OF = {"ref_obsdemo": "obsdemo", "ref_obs5": "obs5", "ref_irr5": "irr5"}
E1_EXT = {"C3": "C1", "C4": "C2", "C6": "C5"}
E1_CONFIGS = ("C1", "C2", "C3", "C4", "C5", "C6")
E1_SEEDS = (0, 1, 2)
E1_DSUP_BINS = ("0~1", "1~2", "2~3", "≥3")                         # d_sup 分层（厘米）
E1_DEMO_KEYS = ("demo_point", "offset", "offset_full", "dist", "in_range", "n_in_range")   # obs_demo 跨模型只比所选示教点、偏移、回退字段
E1_REAL_KEYS = ("ok", "offset", "tries", "attempts", "actual", "start_pos_full", "settled_pos_full")


def e_plan_root(plan):
    roots = {j["out"].split("/jobs/")[0] for j in plan["jobs"]}
    assert len(roots) == 1, roots
    return roots.pop()


def e_plan_norm(plan):
    """清单规范化（2.4）：去掉运行提交、生成时间，输出根目录换成占位符；其余逐字段保留。"""
    p = json.loads(json.dumps(plan))
    root = e_plan_root(p) + "/jobs/"
    p.pop("run_version", None)
    p.pop("created", None)
    for j in p["jobs"]:
        j["out"] = "<root>/jobs/" + j["out"][len(root):]
    return p


def e_plan_diff(a, b, path=""):
    """两份规范化清单的不同之处（路径列表，最多 20 个）。"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}" for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            out += e_plan_diff(a[k], b[k], f"{path}/{k}")
        return out[:20]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: 长度 {len(a)} / {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += e_plan_diff(x, y, f"{path}[{i}]")
        return out[:20]
    return [] if a == b else [path]


def e1_load(plan, st):
    """全部作业的产物：{作业名: {"job", "out", "rep", "res", "list"（回合列表）, "eps"（{种子: 回合}）, "skipped"（{种子: 记录}）}}。"""
    L = {}
    for j in plan["jobs"]:
        out = e_out(j, st["jobs"][j["name"]])
        rep = json.load(open(ROOT / out / "results.json"))
        res = rep["per_instruction"][0]
        L[j["name"]] = {"job": j, "out": out, "rep": rep, "res": res, "list": res["episodes"],
                        "eps": {e["seed"]: e for e in res["episodes"]}, "skipped": {e["seed"]: e for e in res.get("skipped_episodes", [])}}
    return L


def e1_ref_check(m, x):
    """参照作业 x ↔ 主测 m（两者都是 e1_load 的一项）：同模型、指令、物体、种子段；单位方向逐位相同（follow.ref_direction）；
    参照缺失的回合恰为主测跳过的回合（main_skipped）或主测偏移为零的回合（main_zero_offset）。→ 不符的说明（空 = 相符）。"""
    from cerebel.evaluation.follow import ref_direction
    j, mj = x["job"], m["job"]
    why = []
    if (mj["model"], mj["k"], mj["object"], mj["seeds"], mj["cond"]) != (j["model"], j["k"], j["object"], j["seeds"], E1_MAIN_OF[j["cond"]]):
        why.append("依赖的主测不是同模型、指令、物体、种子段")
    rd = ref_direction(m["eps"], x["eps"])
    zero = sorted(s for s, r in x["skipped"].items() if r["displace"].get("why") == "main_zero_offset")   # 主测有、参照没跑的只能是零偏移
    if rd["same"] != rd["n"] or rd["missing_main"] or rd["extra"] != zero:
        why.append(f"方向不一致或缺配：{ {k: v for k, v in rd.items() if k != 'n'} }")
    for s, r in x["skipped"].items():
        w = r["displace"].get("why")
        zero = s in m["eps"] and not any(m["eps"][s]["displace"]["offset_full"][:2])
        if not ((w == "main_skipped" and s in m["skipped"]) or (w == "main_zero_offset" and zero)):
            why.append(f"回合 {s} 的缺失原因 {w} 与主测不符")
    return why[:5]


def e1_cross_check(ref, x, keys):
    """跨模型的一致性：同一作业（指令、条件）在两个模型上，有效 / 跳过的回合相同，跳过记录相同，有效回合的 keys 逐位相同。→ 不符的说明。"""
    if sorted(x["eps"]) != sorted(ref["eps"]) or sorted(x["skipped"]) != sorted(ref["skipped"]):
        return ["有效 / 跳过的回合不同"]
    out = []
    if any(x["skipped"][s]["displace"] != ref["skipped"][s]["displace"] for s in ref["skipped"]):
        out.append("跳过记录不同")
    d1 = [s for s in ref["eps"] if any(x["eps"][s]["displace"].get(k) != ref["eps"][s]["displace"].get(k) for k in keys)]
    if d1:
        out.append(f"回合 {d1[:5]} 的挪动记录不同")
    return out


def e1_geo(real_eps, U, O):
    """真实挪动的几何（与模型无关）：每个有效回合的扇区（落稳后相对挪动前的实际位移方向，G1 的定义）、d_sup（落稳 xy 到最近支撑点）。"""
    from cerebel.evaluation import d5 as D
    geo = {}
    for s, e in real_eps.items():
        dp = e["displace"]
        a = np.array(dp["settled_pos_full"]) - np.array(dp["start_pos_full"])
        geo[s] = {"sector": D.sector(a[:2]), "d_sup_union": D.d_sup(dp["settled_pos_full"][:2], U),
                  "d_sup_original": D.d_sup(dp["settled_pos_full"][:2], O)}
    return geo


def e1_strata(base_eps, real_eps, geo):
    """R_paired 的分层（只描述）：基线成功的回合里，按扇区、按 d_sup 档（厘米）计 [扰动也成功, 基线成功]。"""
    bins = lambda v: E1_DSUP_BINS[min(int(v * 100), 3)]
    t = {"sector": {}, "d_sup_union": {}, "d_sup_original": {}}
    for s in real_eps:
        if not base_eps[s]["success"]:
            continue
        for key, lab in (("sector", geo[s]["sector"]), ("d_sup_union", bins(geo[s]["d_sup_union"])), ("d_sup_original", bins(geo[s]["d_sup_original"]))):
            c = t[key].setdefault(str(lab), [0, 0])
            c[1] += 1
            c[0] += bool(real_eps[s]["success"])
    return t


def e1_checks(d, plan, ref_plan, st):
    """齐全与对齐（2.3）：任何一条不过就不出判定。→ (C, L)；C["ok"] 为总判；L 是 e1_load 的产物（齐全不过时为 None）。"""
    jobs = {j["name"]: j for j in plan["jobs"]}
    C = {}
    na, nb = e_plan_norm(plan), e_plan_norm(ref_plan)
    C["manifest"] = {"same_as_ref": na == nb, "diff": e_plan_diff(na, nb)}
    outs = [e_out(j, st["jobs"][j["name"]]) for j in plan["jobs"]]
    C["jobs"] = {"n": len(jobs), "episodes_total": plan["episodes_total"], "unique_out": len(set(outs)) == len(outs),
                 "retry1": sorted(n for n in jobs if st["jobs"][n].get("attempt"))}
    C["not_done"] = sorted(n for n in jobs if st["jobs"][n]["status"] != "done")
    bad = {}
    for n, j in jobs.items():
        if st["jobs"][n]["status"] == "done":
            c = e_job_check(j, st["jobs"][n], jobs, st)
            if not c["ok"]:
                bad[n] = c["failed"]
    C["job_checks_failed"] = bad
    C["ok_complete"] = (C["manifest"]["same_as_ref"] and len(jobs) == 774 and plan["episodes_total"] == E_PLANNED and C["jobs"]["unique_out"]
                        and not C["not_done"] and not bad)
    if not C["ok_complete"]:
        C["ok"] = False
        return C, None
    L = e1_load(plan, st)
    # 每个计划种子恰好一条记录
    seedbad = []
    for n, x in L.items():
        j = x["job"]
        want = list(range(j["seeds"][0], j["seeds"][1] + 1))
        if (len(x["list"]) != len(x["eps"]) or set(x["eps"]) & set(x["skipped"]) or sorted(list(x["eps"]) + list(x["skipped"])) != want):
            seedbad.append(n)
    C["seeds_exact_failed"] = seedbad
    # 参照 ↔ 主测
    refbad = {}
    for n, x in L.items():
        if x["job"]["cond"].startswith("ref_"):
            why = e1_ref_check(L[x["job"]["depends"]], x)
            if why:
                refbad[n] = why
    C["ref_alignment_failed"] = refbad
    # 挪动类与参照 ↔ 同模型同种子的原位回合（起点与设施相同）
    basebad = {}
    for n, x in L.items():
        j = x["job"]
        if j["cond"] in ("insitu", "repeat"):
            continue
        b = L[f"{j['model']}/insitu_i{j['k']}"]["eps"]
        miss = [s for s, e in list(x["eps"].items()) + list(x["skipped"].items())
                if s not in b or b[s]["start"] != e["start"] or (s in x["eps"] and b[s]["fixtures"] != e["fixtures"])]
        if miss:
            basebad[n] = miss[:10]
    C["base_alignment_failed"] = basebad
    # 零扰动复跑 ↔ 原位前 100 回合
    zero = {}
    for n, x in L.items():
        j = x["job"]
        if j["cond"] != "repeat":
            continue
        a = L[f"{j['model']}/insitu_i{j['k']}"]
        zero[n] = e_trace_prefix(ROOT / (a["out"] + ".trace"), a["list"], ROOT / (x["out"] + ".trace"), x["list"], j["episodes"])
    C["zero_perturbation"] = {n: {k: v for k, v in r.items()} for n, r in zero.items()}
    C["zero_failed"] = sorted(n for n, r in zero.items() if not r["ok"])
    # 跨模型的一致性
    models = [m["id"] for m in plan["models"]]
    cross = {}
    for j in plan["jobs"]:
        if j["model"] != models[0] or j["cond"] not in ("real5", "obs5", "irr5", "obsdemo"):
            continue
        tag = j["name"].split("/", 1)[1]
        ref = L[j["name"]]
        keys = E1_REAL_KEYS if j["cond"] == "real5" else E1_DEMO_KEYS if j["cond"] == "obsdemo" else ("offset", "offset_full")
        diff = [f"{mid}：{w}" for mid in models[1:] for w in e1_cross_check(ref, L[f"{mid}/{tag}"], keys)]
        if diff:
            cross[tag] = diff[:5]
    C["cross_model_failed"] = cross
    C["ok"] = not (seedbad or refbad or basebad or C["zero_failed"] or cross)
    return C, L


def e1_mean(rows, key):
    v = [r[key] for r in rows]
    return float(np.mean(v)) if v else None


def e1_missing_count(diag, skipped):
    """缺配原因按回合去重计数：同一回合有几种原因时合成一个标签（如 unclosed_base+unclosed_pert）；挪动无效的跳过另记。"""
    by = {}
    for why, seeds in diag["missing"].items():
        for s in seeds:
            by.setdefault(s, set()).add(why)
    out = {}
    for s, w in by.items():
        lab = "+".join(sorted(w))
        out[lab] = out.get(lab, 0) + 1
    if skipped:
        out["skipped"] = len(skipped)
    return out


def e1_pair(L, model, rep, k, name):
    """一个模型、一条指令、一个条件：与同种子原位回合配对 → (rows, diag)。"""
    from cerebel.evaluation.follow import pair_rows
    x = L[f"{model}/{name}"]
    return pair_rows(L[f"{model}/insitu_i{k}"]["eps"], x["eps"], k, x["res"]["goal"], rep=rep)


def e1_tc(eps):
    """target_check 的每回合最大目标误差：位置（毫米）与朝向（度）的中位、95 分位、最大。"""
    p = np.array([e["target_check"]["max_pos"] for e in eps]) * 1000
    o = np.degrees(np.array([e["target_check"]["max_ori"] for e in eps]))
    f = lambda a: {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())} if len(a) else None
    return {"episodes": len(eps), "pos_mm": f(p), "ori_deg": f(o)}


def e1_frac(x):
    from fractions import Fraction
    return None if x is None else {"num": x.numerator, "den": x.denominator, "value": float(x)} if isinstance(x, Fraction) else x


def e1_compute(plan, L):
    """按"E1 正式评估的设计"原样计算（d5 与 follow）。"""
    from cerebel.evaluation import d5 as D
    from cerebel.evaluation.follow import response_summary
    mods = {m["id"]: m for m in plan["models"]}
    mid = lambda c, s: f"{c}_s{s}"
    R = {}
    # 原位成功率（只描述）
    R["insitu"] = {m: {k: {"successes": L[f"{m}/insitu_i{k}"]["res"]["successes"], "n": L[f"{m}/insitu_i{k}"]["res"]["n"]} for k in range(11)} for m in mods}
    # D5
    tables = {m: {k: D.cluster_table(L[f"{m}/insitu_i{k}"]["eps"]) for k in range(11)} for m in mods}
    univ = D.universe([tables[m] for m in mods])
    draws = D.boot_draws(univ)
    cells = {}
    for m in mods:
        for k in E_D5:
            x = L[f"{m}/real5_i{k}"]
            c = D.r_paired_cell(L[f"{m}/insitu_i{k}"]["eps"], x["eps"])
            c.update(skipped=len(x["skipped"]), retried=sum(e["displace"]["tries"] > 1 for e in x["eps"].values()))
            cells[(m, k)] = c
    R["r_paired"] = {f"{m}|{k}": {kk: e1_frac(v) for kk, v in c.items()} for (m, k), c in cells.items()}
    R["d5"] = {}
    for ext, orig in E1_EXT.items():
        ni = D.noninferiority({s: tables[mid(ext, s)] for s in E1_SEEDS}, {s: tables[mid(orig, s)] for s in E1_SEEDS}, univ, draws)
        rc = {(k, s): cells[(mid(ext, s), k)] for k in E_D5 for s in E1_SEEDS}
        v = D.d5_verdict(rc, ni)
        R["d5"][ext] = {"orig": orig, "verdict": v,
                        "r_cells": {f"{k}|{s}": {kk: e1_frac(vv) for kk, vv in c.items()} for (k, s), c in rc.items()},
                        "noninferiority": {str(it): {"per_seed": {s: e1_frac(x) for s, x in v2["per_seed"].items()}, "pooled": e1_frac(v2["pooled"]),
                                                     "lb": e1_frac(v2["lb"]), "lb_float": v2["lb_float"], "bound": e1_frac(v2["bound"]),
                                                     "seed_ok": v2["seed_ok"], "lb_ok": v2["lb_ok"]} for it, v2 in ni.items()}}
    R["bootstrap"] = {"key": list(D.BOOT_KEY), "B": D.BOOT_B, "clusters": {k: len(v) for k, v in univ.items()}}
    # G_rel 诊断
    G = {}
    for m, md in mods.items():
        rep = md["rep"]
        for k in E_D5:
            g = {}
            rows, dg = e1_pair(L, m, rep, k, f"obsdemo_i{k}")
            rr = [r for r in rows if r["kind"] == "rel"]
            pe = L[f"{m}/obsdemo_i{k}"]["eps"]
            unc = sum(1 for s in pe if L[f"{m}/insitu_i{k}"]["eps"][s]["events"]["t_c"] is None or pe[s]["events"]["t_c"] is None)
            g["obsdemo"] = {"G_rel": e1_mean(rr, "G_cmd"), "n": len(rr), "decidable": len(rr) >= D.G_MIN_PAIRS, "unclosed": unc,
                            "unclosed_rate": unc / len(pe), "fallback": sum(not e["displace"]["in_range"] for e in pe.values()),
                            "missing": e1_missing_count(dg, {}), "E_follow_median": float(np.median([r["E_cmd"] for r in rr])) if rr else None}
            if rep == "delta_abs":
                g["obsdemo"]["G_inc"] = e1_mean(rr, "G_inc")
            rows, dg = e1_pair(L, m, rep, k, f"obs5_i{k}")
            rr = [r for r in rows if r["kind"] == "rel"]
            g["obs5"] = {"G_rel": e1_mean(rr, "G_cmd"), "n": len(rr), "E_follow_mean": e1_mean(rr, "E_cmd"),
                         "E_follow_median": float(np.median([r["E_cmd"] for r in rr])) if rr else None,
                         "missing": e1_missing_count(dg, L[f"{m}/obs5_i{k}"]["skipped"])}
            g["irr"] = {}
            for o in E_IRR[k]:
                rows, dg = e1_pair(L, m, rep, k, f"irr5_i{k}_{o}")
                rr = [r for r in rows if r["kind"] == "irr"]
                g["irr"][o] = {"G_irr": e1_mean(rr, "G_cmd"), "S_irr": e1_mean(rr, "S_cmd"), "n": len(rr),
                               "missing": e1_missing_count(dg, L[f"{m}/irr5_i{k}_{o}"]["skipped"])}
            g["ref"] = {}
            for cond, tag in [("ref_obsdemo", f"ref_obsdemo_i{k}"), ("ref_obs5", f"ref_obs5_i{k}")] + [("ref_irr5", f"ref_irr5_i{k}_{o}") for o in E_IRR[k]]:
                rows, dg = e1_pair(L, m, rep, k, tag)
                q = response_summary(rows)
                q["G_mean"] = e1_mean(rows, "G_cmd")
                q["missing"] = e1_missing_count(dg, L[f"{m}/{tag}"]["skipped"])
                g["ref"][tag] = q
            G[f"{m}|{k}"] = g
    R["g"] = G
    # S_irr 汇总（模型 × 指令 × 物体的均值 → 物体间等权平均 → 三种子中位数）
    R["s_irr"] = {}
    for c in E1_CONFIGS:
        for k in E_D5:
            cellv = {(s, o): G[f"{mid(c, s)}|{k}"]["irr"][o]["S_irr"] for s in E1_SEEDS for o in E_IRR[k]}
            R["s_irr"][f"{c}|{k}"] = D.s_irr_summary(cellv, list(E_IRR[k]))
    # 两个 2×2（G_rel：有效配对 < 80 的格不进；S_irr：物体间平均）
    R["two_by_two"] = {}
    for k in E_D5:
        gm = {(c, s): (lambda x: x["G_rel"] if x["decidable"] else None)(G[f"{mid(c, s)}|{k}"]["obsdemo"]) for c in E1_CONFIGS for s in E1_SEEDS}
        sm = {(c, s): R["s_irr"][f"{c}|{k}"]["per_seed"][s] for c in E1_CONFIGS for s in E1_SEEDS}
        R["two_by_two"][k] = {f"{metric}|{grid}": D.effects_2x2(mv, gd) for metric, mv in (("G_rel", gm), ("S_irr", sm))
                              for grid, gd in (("obj", D.GRID_OBJ), ("rep", D.GRID_REP))}
    # 暂停扩量规则的表
    grel = {(c, k, s): {"G": G[f"{mid(c, s)}|{k}"]["obsdemo"]["G_rel"], "n": G[f"{mid(c, s)}|{k}"]["obsdemo"]["n"]}
            for c in ("C3", "C4", "C6") for k in E_D5 for s in E1_SEEDS if G[f"{mid(c, s)}|{k}"]["obsdemo"]["G_rel"] is not None}
    R["pause_rule"] = D.pause_rule(grel)
    # 零扰动核对（齐全核对里已逐块比较）
    # R_paired 的扇区与 d_sup 分层（只描述）
    sup = json.load(open(OUT / "g1" / "support.json"))
    R["strata"] = {}
    for k in E_D5:
        U, O = D.support_points(sup, k, "union"), D.support_points(sup, k, "original")
        geo = e1_geo(L[f"{list(mods)[0]}/real5_i{k}"]["eps"], U, O)       # 挪动与模型无关（齐全核对里已逐位核过）
        per = {m: e1_strata(L[f"{m}/insitu_i{k}"]["eps"], L[f"{m}/real5_i{k}"]["eps"], geo) for m in mods}
        du, do = [v["d_sup_union"] for v in geo.values()], [v["d_sup_original"] for v in geo.values()]
        if not geo:                                                 # 这条指令的真实挪动全部无效（合法的 n = 0）：分层为空
            R["strata"][k] = {"per_model": per, "n_valid": 0, "sector_count": {}, "d_sup_union_mm": None, "d_sup_original_mm": None}
            continue
        R["strata"][k] = {"per_model": per, "n_valid": len(geo),
                          "sector_count": {str(i): sum(v["sector"] == i for v in geo.values()) for i in range(8)},
                          "d_sup_union_mm": {"median": 1000 * float(np.median(du)), "p95": 1000 * float(np.percentile(du, 95)), "max": 1000 * max(du)},
                          "d_sup_original_mm": {"median": 1000 * float(np.median(do)), "p95": 1000 * float(np.percentile(do, 95)), "max": 1000 * max(do)}}
    # C5、C6 的 target_check
    R["target_check"] = {}
    for m, md in mods.items():
        if md["rep"] != "delta_abs":
            continue
        allep = [e for n, x in L.items() if x["job"]["model"] == m for e in x["list"]]
        R["target_check"][m] = {"all": e1_tc(allep),
                                "by_cond": {c: e1_tc([e for n, x in L.items() if x["job"]["model"] == m and x["job"]["cond"] == c for e in x["list"]])
                                            for c in ("insitu", "real5", "obsdemo", "obs5", "irr5", "repeat", "ref_obsdemo", "ref_obs5", "ref_irr5")}}
    R["predictions"] = e1_predictions(R)
    return R


def e1_judge(results):
    """合取判定：results 是 [(说明, True / False / None)]；有已知不符 → 不符；否则有不可判定 → 不可判定；否则符合。"""
    v = [r for _, r in results]
    return "不符" if False in v else ("不可判定" if None in v else "符合")


def e1_predictions(R):
    """预测对照（eval.md 写定的原文；判法见"E1 的分析口径"）。"""
    from fractions import Fraction
    G = R["g"]

    def gdiff(a, b, k):                                             # 三种子差值的中位数；有种子的 G_rel 不可判定（有效配对 < 80）就记 None
        d = []
        for s in E1_SEEDS:
            ga, gb = G[f"{a}_s{s}|{k}"]["obsdemo"], G[f"{b}_s{s}|{k}"]["obsdemo"]
            if not (ga["decidable"] and gb["decidable"]):
                return None
            d.append(ga["G_rel"] - gb["G_rel"])
        return float(np.median(d))

    def cmp(v, f):
        return None if v is None else bool(f(v))

    pos = [(f"#{k} {a}−{b}", cmp(gdiff(a, b, k), lambda v: v > 0), gdiff(a, b, k)) for k in (7, 2) for a, b in (("C3", "C1"), ("C4", "C2"))]
    r7 = [R["r_paired"][f"C4_s{s}|7"] for s in E1_SEEDS]
    below = [None if c["R_paired"] is None else Fraction(c["R_paired"]["num"], c["R_paired"]["den"]) < Fraction(4, 5) for c in r7]
    any_below = True if True in below else (None if None in below else False)
    c43 = [(f"#{k} C4−C3", cmp(gdiff("C4", "C3", k), lambda v: v > -0.1), gdiff("C4", "C3", k)) for k in (7, 2)]
    sirr = []
    for k in E_D5:
        a, b = R["s_irr"][f"C4|{k}"]["median"], R["s_irr"][f"C3|{k}"]["median"]
        lab = f"#{k} C4 {'—' if a is None else f'{a:.3f}'} 对 C3 {'—' if b is None else f'{b:.3f}'}"
        sirr.append((lab, None if a is None or b is None else a < b, None if a is None or b is None else a - b))
    P = {
        "Astra": [
            {"text": "#7、#2 上，C3−C1、C4−C2 的 G_rel 三种子差值中位数为正", "cells": pos, "verdict": e1_judge([(x[0], x[1]) for x in pos])},
            {"text": "C4 的 #7 至少一个种子 R_paired < 0.8", "cells": [(f"种子 {s}", b) for s, b in zip(E1_SEEDS, below)],
             "verdict": {True: "符合", False: "不符", None: "不可判定"}[any_below]},
            {"text": "#1 全报", "verdict": "不判（报告口径，不是预测；#1 已全部报告）"},
            {"text": "C6 与 C4 谁更好不押方向", "verdict": "不判（没有押方向）"}],
        "Claude": [
            {"text": "#7、#2 上，C3−C1、C4−C2 的 G_rel 三种子差值中位数 > 0", "cells": pos, "verdict": e1_judge([(x[0], x[1]) for x in pos])},
            {"text": "C4−C3 的 G_rel 三种子差值中位数 > −0.1（#7、#2）", "cells": c43, "verdict": e1_judge([(x[0], x[1]) for x in c43])},
            {"text": "C4 的 S_irr（按上面的口径）低于 C3（#1、#7、#2 各自比，合取）", "cells": sirr, "verdict": e1_judge([(x[0], x[1]) for x in sirr])},
            {"text": "C4 的 #7 至少一个种子 R_paired < 0.8", "cells": [(f"种子 {s}", b) for s, b in zip(E1_SEEDS, below)],
             "verdict": {True: "符合", False: "不符", None: "不可判定"}[any_below]}]}
    return P


def e1_overview(d, plan, st, L):
    """运行概况与成本：运行版本、并发、墙钟、有效回合数、各类跳过及原因、失败与重跑、资源峰值。"""
    import subprocess
    ev = [json.loads(x) for x in open(d / "queue.jsonl")] if (d / "queue.jsonl").exists() else []
    res = [json.loads(x) for x in open(d / "resources.jsonl")] if (d / "resources.jsonl").exists() else []
    launch = [e["t"] for e in ev if e["event"] == "launch"]
    exits = [e for e in ev if e["event"] == "exit"]
    valid = sum(len(x["eps"]) for x in L.values())
    skip = {}
    for x in L.values():
        for s in x["skipped"].values():
            dsp = s["displace"]
            if dsp.get("mode") == "obs_ref":
                lab = f"参照：{dsp['why']}"
            else:
                kinds = sorted({a["invalid"].split(":")[0].split("=")[0] for a in dsp["attempts"]})
                lab = f"{x['job']['cond']}：{dsp['tries']} 次都无效（{'、'.join(kinds)}）"
            skip[lab] = skip.get(lab, 0) + 1
    steps = sum(e["steps"] for x in L.values() for e in x["list"])
    du = subprocess.run(["du", "-sb", str(d)], capture_output=True, text=True).stdout.split()
    return {"run_version": plan["run_version"], "jobs_used": sorted({e["jobs"] for e in ev if e["event"] == "queue_start"}),
            "queue_sessions": sum(e["event"] == "queue_start" for e in ev),
            "wall_h": (max(e["t"] for e in exits) - min(launch)) / 3600 if exits else None,
            "process_h": sum(e["minutes"] for e in exits) / 60, "episodes_planned": plan["episodes_total"], "episodes_valid": valid,
            "episodes_skipped": sum(len(x["skipped"]) for x in L.values()), "skipped_by_reason": skip, "steps_total": steps,
            "failed_events": [{k: e.get(k) for k in ("name", "status", "returncode", "failed")} for e in exits if e["status"] != "done"],
            "retries": st.get("retries", {}), "infra": st.get("infra", {}),
            "gpu_peak_mib": max((x.get("gpu_used_mib", 0) for x in res), default=None),
            "gpu_temp_max": max((x.get("gpu_temp", 0) for x in res), default=None),
            "mem_avail_min_mib": min((x["mem_avail_mib"] for x in res), default=None),
            "load1_max": max((x["load1"] for x in res), default=None), "cpu_percent_max": max((x.get("cpu_percent", 0) for x in res), default=None),
            "disk_bytes": int(du[0]) if du else None}


def e_analyze(cli):
    """analyze（丙段）：先核齐全与对齐（不过就停，不出判定，核对结果写 <目录>/analysis_checks_<时刻>.json），
    再按设计计算，写 <目录>/analysis/results.json 与 report.md（已有就拒绝）。--ref_plan：原 E1 清单（默认 runs/demogen/e1/plan.json）。"""
    import time
    d = Path(cli.dir)
    plan = json.load(open(d / "plan.json"))
    ref_path = Path(cli.ref_plan) if cli.ref_plan else E1_REF_PLAN
    ref_plan = json.load(open(ref_path))
    st = e_state_load(d, plan)
    t0 = time_now()
    C, L = e1_checks(d, plan, ref_plan, st)
    C["ref_plan"] = str(ref_path)
    C["workspace"] = e_workspace(plan)
    if not C["ok"]:
        p = d / f"analysis_checks_{time.strftime('%Y%m%d_%H%M%S')}.json"
        with open(p, "x") as fp:
            json.dump(C, fp, ensure_ascii=False, indent=1, default=str)
        keys = ("manifest", "not_done", "job_checks_failed", "seeds_exact_failed", "ref_alignment_failed", "base_alignment_failed",
                "zero_failed", "cross_model_failed")
        print(json.dumps({k: C.get(k) for k in keys}, ensure_ascii=False, default=str)[:3000])
        raise SystemExit(f"齐全与对齐核对不过，不出判定；见 {rel(p)}")
    R = {"checks": C, **e1_compute(plan, L), "overview": e1_overview(d, plan, st, L), "seconds": None}
    R["seconds"] = time_now() - t0
    out = d / "analysis"
    out.mkdir(exist_ok=False)
    with open(out / "results.json", "x") as fp:
        json.dump(R, fp, ensure_ascii=False, indent=1, default=str)
    (out / "report.md").write_text("\n".join(e1_report(R)) + "\n")
    print("analyze：齐全与对齐核对通过；D5 " + "，".join(f"{c} {v['verdict']['name']}" for c, v in R["d5"].items()) + f" → {rel(out)}")


def e1_f(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, dict) and "value" in x:
        x = x["value"]
    return f"{x:.{nd}f}"


def e1_report(R):
    """E1 的报告（markdown 行）：九节，只描述；D5 按开跑前写定的规则判。"""
    L, o = [], R["overview"]
    p = L.append
    mods = list(R["insitu"])
    p("# E1 正式评估的报告（只描述；D5 按开跑前写定的规则判，合取直接判，不做多重比较校正）\n")
    p("## 1. 运行概况\n")
    p(f"- 运行版本 {o['run_version'][:7]}；并发 {o['jobs_used']}；队列启动 {o['queue_sessions']} 次；墙钟 {e1_f(o['wall_h'], 2)} 小时，作业合计 {e1_f(o['process_h'], 1)} 进程·小时。")
    p(f"- 有效回合 {o['episodes_valid']:,}，跳过 {o['episodes_skipped']:,}，合计 {o['episodes_valid'] + o['episodes_skipped']:,}（上限 {o['episodes_planned']:,}）；总步数 {o['steps_total']:,}。")
    p("- 跳过及原因：" + ("；".join(f"{k} {v}" for k, v in sorted(o["skipped_by_reason"].items())) or "无"))
    p(f"- 失败 {len(o['failed_events'])} 次，重跑 {len(o['retries'])} 个作业：{list(o['retries']) or '无'}；经确认的 infra：{list(o['infra']) or '无'}。")
    p(f"- 资源峰值：整卡显存 {e1_f(o['gpu_peak_mib'] / 1024 if o['gpu_peak_mib'] else None, 1)} GiB，GPU 最高 {o['gpu_temp_max']}°C，"
      f"MemAvailable 最低 {e1_f(o['mem_avail_min_mib'] / 1024 if o['mem_avail_min_mib'] else None, 1)} GiB，load1 最高 {e1_f(o['load1_max'], 1)}，CPU 最高 {e1_f(o['cpu_percent_max'], 0)}%。")
    C = R["checks"]
    p("\n## 2. 齐全与对齐核对\n")
    p(f"- 清单与原 E1 清单规范化后相同：{C['manifest']['same_as_ref']}；774 个作业、输出路径唯一：{C['jobs']['unique_out']}；全部完成：{not C['not_done']}；"
      f"重跑产物核对失败 {len(C['job_checks_failed'])}；用 retry1 的作业 {C['jobs']['retry1'] or '无'}。")
    p(f"- 每个计划种子恰好一条记录：不符 {len(C['seeds_exact_failed'])}；参照 ↔ 主测（同模型、指令、物体、种子段，方向逐位相同）：不符 {len(C['ref_alignment_failed'])}；"
      f"挪动类与参照 ↔ 同种子原位回合（起点、设施）：不符 {len(C['base_alignment_failed'])}。")
    zs = list(C["zero_perturbation"].values())
    p(f"- 零扰动复跑 ↔ 原位前 100 回合：{sum(z['ok'] for z in zs)}/{len(zs)} 份相同（逐块 {sum(z['steps'] for z in zs):,} 步，结局、步数、事件与摘要）。")
    p(f"- 跨模型的一致性（真实挪动的全部挪动记录、obs 与无关物体的观测偏移、obs_demo 的示教点与回退）：不符 {len(C['cross_model_failed'])}。")
    p("\n## 3. D5 工程验收（每个扩展配置单独判；同一训练种子配对）\n")
    for ext, v in R["d5"].items():
        vd = v["verdict"]
        p(f"### {ext} 对 {v['orig']}：**{vd['level']} {vd['name']}**\n")
        p("| 指令 | 种子 | N | 跳过 | 重抽方向 | 四格表 [[11, 10], [01, 00]] | N_b | R_paired | R_rel | S_pert | ≥ 0.8 |")
        p("|---|---|---|---|---|---|---|---|---|---|---|")
        for key, c in v["r_cells"].items():
            k, s = key.split("|")
            rp = c["R_paired"]
            rs = f"{rp['num']}/{rp['den']} = {rp['value']:.3f}" if rp else "不可估"
            p(f"| #{k} | {s} | {c['N']} | {c['skipped']} | {c['retried']} | {c['table']} | {c['N_b']} | {rs} | {e1_f(c['R_rel'])} | {e1_f(c['S_pert'])} | {c['ok']} |")
        p("\n| 非劣项 | 界限 | 种子 0 Δ | 种子 1 Δ | 种子 2 Δ | 每种子达标 | 合并 Δ | 自助法下界（分数精确） | lb_float | 下界严格 > −界限 |")
        p("|---|---|---|---|---|---|---|---|---|---|")
        for it, x in v["noninferiority"].items():
            ps = x["per_seed"]
            p(f"| {'11 条平均' if it == 'mean11' else '#' + it} | −{e1_f(x['bound'], 2)} | " + " | ".join(f"{e1_f(ps[s] if s in ps else ps[str(s)], 4)}" for s in E1_SEEDS)
              + f" | {all(x['seed_ok'].values())} | {e1_f(x['pooled'], 4)} | {e1_f(x['lb'], 4)} | {x['lb_float']:.4f} | {x['lb_ok']} |")
        p("")
        for lab, items in (("明确未达", vd["fails"]), ("不可估", vd["undecidable"]), ("合并下界没过", vd["lb_fail"])):
            p(f"- {lab}：" + ("；".join(items) if items else "无"))
        p("")
    p(f"自助法：键 {R['bootstrap']['key']}，{R['bootstrap']['B']:,} 次，按指令分层的起点簇数 {R['bootstrap']['clusters']}。"
      "不声称“总体 R_paired > 0.8”，不在扩展配置中挑赢家。\n")
    p("## 4. 原位成功率（只描述；每格成功 / 200）\n")
    p("| 模型 | " + " | ".join(f"#{k}" for k in range(11)) + " | 11 条平均 |")
    p("|---|" + "---|" * 12)
    for m in mods:
        row = R["insitu"][m]
        avg = np.mean([row[k]["successes"] / row[k]["n"] for k in range(11)])
        p(f"| {m} | " + " | ".join(str(row[k]["successes"]) for k in range(11)) + f" | {avg:.3f} |")
    p("\n按配置（三个种子的成功率，逗号分隔；只描述）：\n")
    for c in E1_CONFIGS:
        p(f"- {c}：" + "；".join(f"#{k} " + ", ".join(f"{R['insitu'][f'{c}_s{s}'][k]['successes'] / 200:.3f}" for s in E1_SEEDS) for k in range(11)))
    p("\n## 5. G_rel 诊断（只作诊断，不替代工程验收）\n")
    p("**obs_demo 主测**（G_rel = 有效配对的均值；有效配对 < 80 → 该格不可判定）\n")
    p("| 模型 | 指令 | G_rel | 有效配对 | 可判定 | 未闭合率 | 回退 | 缺配（按回合去重） | G_inc（只增量） |")
    p("|---|---|---|---|---|---|---|---|---|")
    for m in mods:
        for k in E_D5:
            g = R["g"][f"{m}|{k}"]["obsdemo"]
            p(f"| {m} | #{k} | {e1_f(g['G_rel'])} | {g['n']} | {g['decidable']} | {g['unclosed_rate']:.2f} | {g['fallback']} | {g['missing'] or '无'} | "
              f"{e1_f(g['G_inc']) if 'G_inc' in g else '（不适用）'} |")
    p("\n**目标物体 obs 5 厘米与 7 对无关物体**（G_irr、S_irr 为有效配对均值）\n")
    p("| 模型 | 指令 | G_rel | E_follow 中位 | 有效配对 | 缺配 | 无关物体：G_irr / S_irr / 有效配对 |")
    p("|---|---|---|---|---|---|---|")
    for m in mods:
        for k in E_D5:
            g = R["g"][f"{m}|{k}"]
            irr = "；".join(f"{o} {e1_f(v['G_irr'])} / {e1_f(v['S_irr'])} / {v['n']}" for o, v in g["irr"].items())
            p(f"| {m} | #{k} | {e1_f(g['obs5']['G_rel'])} | {e1_f(g['obs5']['E_follow_median'])} | {g['obs5']['n']} | {g['obs5']['missing'] or '无'} | {irr} |")
    p("\n**S_irr 汇总**（模型 × 指令 × 物体的均值 → 物体间等权平均 → 三种子中位数；缺格标明）\n")
    p("| 配置 | #1 | #7 | #2 |")
    p("|---|---|---|---|")
    for c in E1_CONFIGS:
        p(f"| {c} | " + " | ".join(f"{e1_f(R['s_irr'][f'{c}|{k}']['median'])}" + (f"（缺 {R['s_irr'][f'{c}|{k}']['missing']}）" if R['s_irr'][f'{c}|{k}']['missing'] else "")
                                  for k in E_D5) + " |")
    p("\n**13 个条件的 0.5 毫米参照**（只并列报告，不相减；‖δp_cmd‖、e_⊥ 为中位 / 95 分位，毫米）\n")
    p("| 模型 | 参照 | 配对 | ‖δp_cmd‖ | e_⊥ | G 均值 |")
    p("|---|---|---|---|---|---|")
    for m in mods:
        for k in E_D5:
            for tag, q in R["g"][f"{m}|{k}"]["ref"].items():
                if q["n"]:
                    p(f"| {m} | {tag} | {q['n']} | {q['dp_cmd_mm_median']:.4f} / {q['dp_cmd_mm_p95']:.4f} | {q['e_perp_mm_median']:.4f} / {q['e_perp_mm_p95']:.4f} | {e1_f(q['G_mean'])} |")
                else:
                    p(f"| {m} | {tag} | 0 | — | — | — |")
    p(f"\n**零扰动核对**：{sum(z['ok'] for z in zs)}/{len(zs)} 份与原位前 100 回合相同（见第 2 节）。\n")
    p("**两个 2×2**（之一：示教扩展 × 物体增强，EefTarget；之二：示教扩展 × 动作表示，物体增强开，“增量”一臂经适配器在绝对模式下跑）\n")
    names = {"a_at_b0": "扩展（b = 0）", "a_at_b1": "扩展（b = 1）", "b_at_a0": "b 的效应（原始示教）", "b_at_a1": "b 的效应（扩展示教）", "interaction": "交互"}
    for k in E_D5:
        for key, e in R["two_by_two"][k].items():
            metric, grid = key.split("|")
            p(f"- #{k} {metric}，{'b = 物体增强' if grid == 'obj' else 'b = 表示（0 增量 / 1 EefTarget）'}：中位 "
              + ("—" if e["median"] is None else "，".join(f"{names[n]} {v:+.3f}" for n, v in e["median"].items()))
              + "；逐种子 " + "；".join(f"{s}: " + ("—" if v is None else ", ".join(f"{v[n]:+.3f}" for n in names)) for s, v in e["per_seed"].items()))
    p("\n**暂停扩量规则**（主对照 C3、C4；#1 的 R² 没达门槛，不能触发；C6 同表显示，作为动作表示的对照）\n")
    p("| 配置 | 指令 | 角色 | G_rel 种子 0 / 1 / 2 | 有效配对 | 三种子都 < 0.3 | 不可判定的种子 | R² 达门槛 | 触发 |")
    p("|---|---|---|---|---|---|---|---|---|")
    for r in R["pause_rule"]:
        p(f"| {r['config']} | #{r['k']} | {r['role']} | " + " / ".join(e1_f(r["G"][s]) for s in E1_SEEDS) + " | " + " / ".join(str(r["n"][s]) for s in E1_SEEDS)
          + f" | {r['all_below']} | {r['undecidable'] or '无'} | {r['r2_met']} | {r['triggered']} |")
    p("\n前提：G1 通过物理重放与空间覆盖检查；R² 门槛见 design.md（#1 X 0.539 < 0.579）。\n")
    p("## 6. R_paired 的扇区与 d_sup 分层（只描述；每格 基线成功里扰动也成功 / 基线成功，三种子合计）\n")
    for k in E_D5:
        st_ = R["strata"][k]
        if not st_["n_valid"]:
            p(f"**#{k}**：真实挪动没有有效回合，分层为空。\n")
            continue
        p(f"**#{k}**（有效 {st_['n_valid']}；扇区计数 {st_['sector_count']}；d_sup 原始 ∪ 共同合格 中位 {st_['d_sup_union_mm']['median']:.1f}、"
          f"95 分位 {st_['d_sup_union_mm']['p95']:.1f}、最大 {st_['d_sup_union_mm']['max']:.1f} 毫米；只对原始 中位 {st_['d_sup_original_mm']['median']:.1f}、最大 {st_['d_sup_original_mm']['max']:.1f}）\n")
        p("| 配置 | " + " | ".join(f"扇区 {i}" for i in range(8)) + " | " + " | ".join(f"d_sup∪ {b}" for b in E1_DSUP_BINS) + " | " + " | ".join(f"d_sup原 {b}" for b in E1_DSUP_BINS) + " |")
        p("|---|" + "---|" * 16)
        for c in E1_CONFIGS:
            agg = {"sector": {}, "d_sup_union": {}, "d_sup_original": {}}
            for s in E1_SEEDS:
                for key, t in st_["per_model"][f"{c}_s{s}"].items():
                    for lab, (a, b) in t.items():
                        x = agg[key].setdefault(lab, [0, 0])
                        x[0] += a
                        x[1] += b
            cell = lambda key, lab: "{}/{}".format(*agg[key][lab]) if lab in agg[key] else "—"
            p(f"| {c} | " + " | ".join(cell("sector", str(i)) for i in range(8)) + " | " + " | ".join(cell("d_sup_union", b) for b in E1_DSUP_BINS)
              + " | " + " | ".join(cell("d_sup_original", b) for b in E1_DSUP_BINS) + " |")
        p("")
    p("## 7. C5、C6 的 target_check（适配器的每回合最大目标误差；绝对目标的模型没有这一项）\n")
    p("| 模型 | 回合 | 位置 中位 / 95 分位 / 最大（毫米） | 朝向 中位 / 95 分位 / 最大（度） |")
    p("|---|---|---|---|")
    for m, t in R["target_check"].items():
        a = t["all"]
        p(f"| {m} | {a['episodes']} | {a['pos_mm']['median']:.3f} / {a['pos_mm']['p95']:.3f} / {a['pos_mm']['max']:.3f} | "
          f"{a['ori_deg']['median']:.4f} / {a['ori_deg']['p95']:.4f} / {a['ori_deg']['max']:.4f} |")
    p("\n## 8. 预测对照（原文不改；判法见 eval.md“E1 的分析口径”）\n")
    for who, items in R["predictions"].items():
        for it in items:
            cells = it.get("cells")
            det = "" if not cells else "（" + "；".join(f"{c[0]}：{'—' if c[1] is None else c[1]}" + (f"，{c[2]:+.3f}" if len(c) > 2 and c[2] is not None else "") for c in cells) + "）"
            p(f"- {who}：{it['text']} → **{it['verdict']}**{det}")
    p("\n## 9. 成本\n")
    p(f"- 墙钟 {e1_f(o['wall_h'], 2)} 小时；作业合计 {e1_f(o['process_h'], 1)} 进程·小时；{o['episodes_valid']:,} 个有效回合、{o['steps_total']:,} 步；"
      f"磁盘 {o['disk_bytes'] / 2 ** 30:.2f} GiB；分析 {R['seconds']:.0f} 秒。")
    return L


def cmd_e(args):
    if not args.dir and args.step in ("run", "check", "repair", "analyze"):
        raise SystemExit("e 的 run / check / repair / analyze 要给 --dir（作业目录，里面有 plan.json）")
    fn = {"plan": e1_plan, "run": e_run, "check": e_check, "repair": e_repair, "analyze": e_analyze}.get(args.step)
    if fn is None:
        raise SystemExit("e 要给 --step plan|run|check|repair|analyze")
    return fn(args)


# ---------------- E0：用旧模型、旧记录验证评估管线 ----------------
E0_MODELS = {"eeft": ("runs/libero/names_aug_objaug_eeft/ep0100.pt", "target"),
             "eeft_s1": ("runs/libero/names_aug_objaug_eeft_s1/ep0100.pt", "target"),
             "names": ("runs/libero/names/ep0100.pt", "delta_abs")}
E0D, E0_DRY = E0_DIR, False                                         # --outdir（暂存目录）时是试运行：回合数缩小
E0_CONC = (1, 2, 4, 8, 16)                                          # 并发核对的档位（16 个作业正好分成整批；资源不够或增益不足时提前停）
E0_CONC_RULE = {"gpu_peak_mib": 20 * 1024, "mem_avail_min_mib": 12 * 1024, "gain_min": 1.1}


def e0_model(mid):
    """旧模型（不是 T 的权重）：路径、文件哈希、EMA 摘要（读 checkpoint 的 ema 算，与 eval_libero.py --expect_ema 同一算法）。"""
    import torch
    path, rep = E0_MODELS[mid]
    ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    return {"id": mid, "config": None, "seed": None, "ckpt": path, "sha256": t_sha_file(ROOT / path), "ema": t_weights_digest(ck["ema"]), "rep": rep}


def e0_conc_jobs(models, root):
    """并发核对的 16 个作业（每个 20 回合）：两个旧模型各 8 个，指令与条件仿照 E1 的组成。试运行：2 个作业、每个 3 回合。"""
    if E0_DRY:
        return [e_job(models["eeft"], 7, "insitu", 3, root), e_job(models["names"], 1, "real5", 3, root)]
    jobs = []
    for mid in ("eeft", "names"):
        m = models[mid]
        jobs += [e_job(m, k, "insitu", 20, root) for k in (0, 3, 6, 10, 1, 7, 2)]
        jobs.append(e_job(m, 1, "real5", 20, root))
    return jobs


def e0_plan(cli):
    """E0 的作业目录（都在 runs/demogen/e0/ 下，旧模型）：q（步 3 的 ①～⑤⑦）、conc_<n>（⑧）、fault（⑨）。"""
    models = {mid: e0_model(mid) for mid in ("eeft", "names")}
    q = E0D / "q"
    ee, nm = models["eeft"], models["names"]
    old = "runs/libero/names_aug_objaug_eeft/exp3c_i7_base/results.json"
    jq = [e_job(ee, 7, "insitu", 100, q, tag="insitu_i7_ev", extra=("--compare_to", old)),          # ① ②
          e_job(ee, 7, "insitu", 100, q, tag="insitu_i7_noev", events=False),                       # ②
          e_job(ee, 7, "insitu", 100, q, tag="insitu_i7_ev_trace", trace=True),                     # ② ⑦
          e_job(ee, 7, "insitu", 100, q, tag="insitu_i7_ev_trace_rep", trace=True),                 # ⑦
          e_job(nm, 7, "insitu", 100, q, tag="insitu_i7_ev"),                                       # ③
          e_job(ee, 7, "obs5", 100, q), e_job(ee, 7, "ref_obs5", 100, q),                           # ④
          e_job(ee, 7, "obsdemo", 20, q), e_job(ee, 7, "ref_obsdemo", 20, q),                       # ④ 的 obs_demo 路径
          e_job(ee, 2, "insitu", 20, q, tag="insitu_i2_ev"),
          e_job(ee, 2, "irr5", 20, q, obj="akita_black_bowl_1"), e_job(ee, 2, "ref_irr5", 20, q, obj="akita_black_bowl_1"),   # ④ 的无关物体路径
          e_job(nm, 1, "real5", 100, q), e_job(ee, 1, "real5", 100, q),                             # ⑤
          e_job(ee, 1, "insitu", 100, q, tag="insitu_i1_ev")]                                       # ⑤ 的 R_paired 与分层（只描述）
    if E0_DRY:                                                      # 试运行：每个作业 3 回合
        for j in jq:
            j.update(episodes=3, seeds=[j["seeds"][0], j["seeds"][0] + 2])
            j["args"][j["args"].index("--episodes") + 1] = "3"
    for j in jq:                                                    # q 里的参照依赖同目录的主测（作业名与 E1 相同的写法）
        assert j["depends"] is None or j["depends"] in {x["name"] for x in jq}, j["name"]
    plans = {"q": e_plan_new(q, jq, list(models.values()), 4, "E0 步 3 的 ①～⑤⑦（旧模型）")}
    for n in (E0_CONC[:2] if E0_DRY else E0_CONC):
        root = E0D / f"conc_{n}"
        plans[f"conc_{n}"] = e_plan_new(root, e0_conc_jobs(models, root), list(models.values()), n, f"E0 ⑧：{n} 个进程并发")
    fr = E0D / "fault"
    jf = [e_job(ee, 7, "insitu", 30, fr, tag=f"{t}_i7") for t in ("ref", "f1", "f3", "f4")] + \
         [e_job(nm, 1, "insitu", 30, fr, tag=f"{t}_i1") for t in ("ref", "f2")]
    plans["fault"] = e_plan_new(fr, jf, list(models.values()), 2, "E0 ⑨：故障注入（自建的测试作业）")
    for name, plan in plans.items():
        p = e_plan_write(E0D / name, plan)
        print(f"{name}：{plan['n_jobs']} 个作业、{plan['episodes_total']} 回合 → {rel(p)}")


def e0_lists(cli):
    """⑥ 无关物体清单：原训练集的 unmoved_objects(cfg, 2, 42) 去掉目标谓词里的物体，与 E1 的 7 对相同。→ e0/lists.json"""
    from cerebel.config import Config
    from cerebel.evaluation.diagnostics import unmoved_objects
    from cerebel.evaluation.follow import goal_objects
    from cerebel.envs.libero import instruction_specs
    specs = instruction_specs()
    table = unmoved_objects(Config(), 2, 42)
    out = {"pairs": {}, "unmoved": {}, "goal_objects": {}}
    for k in E_D5:
        text = specs[k]["text"]
        um = sorted(v["object"] for v in table[text].values())
        go = sorted(goal_objects(specs[k]["goal"]))
        irr = [o for o in um if o not in go]
        out["unmoved"][k] = {v["object"]: v["max_disp"] for v in table[text].values()}
        out["goal_objects"][k] = go
        out["pairs"][k] = irr
    out["e1_pairs"] = {k: list(v) for k, v in E_IRR.items()}
    out["n_pairs"] = sum(len(v) for v in out["pairs"].values())
    out["ok"] = out["n_pairs"] == 7 and all(sorted(out["pairs"][k]) == sorted(E_IRR[k]) for k in E_D5)
    with open(E0D / "lists.json", "x") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not out["ok"]:
        raise SystemExit("无关物体清单与 E1 的 7 对不同")


def e0_neg(cli):
    """反例：身份核对不符（文件哈希、EMA 摘要）与 0.5 毫米参照的主测不配，eval_libero.py 都要拒绝运行。→ e0/neg.json"""
    import subprocess
    ee, nm = e0_model("eeft"), e0_model("names")
    d = E0D / "neg"
    d.mkdir(exist_ok=False)
    main = E0D / "q" / "jobs" / "eeft" / "obs5_i7" / "results.json"
    base = [sys.executable, "-u", "scripts/eval_libero.py", "--instr", "7", "--episodes", "2", "--videos", "0", "--control", "absolute"]
    cases = {
        "sha256": base + ["--ckpt", ee["ckpt"], "--expect_sha256", "0" * 64, "--out", rel(d / "sha256")],
        "ema": base + ["--ckpt", ee["ckpt"], "--expect_sha256", ee["sha256"], "--expect_ema", "0" * 16, "--out", rel(d / "ema")],
        "ref_other_model": base + ["--ckpt", nm["ckpt"], "--displace", "obs_ref", "--displace_object", "cream_cheese_1", "--displace_scale",
                                   "0.0005", "--displace_from", rel(main), "--out", rel(d / "ref_other_model")],
        "ref_other_object": base + ["--ckpt", ee["ckpt"], "--displace", "obs_ref", "--displace_object", "plate_1", "--displace_scale",
                                    "0.0005", "--displace_from", rel(main), "--out", rel(d / "ref_other_object")],
        "ref_no_full": base + ["--ckpt", ee["ckpt"], "--displace", "obs_ref", "--displace_object", "cream_cheese_1", "--displace_scale",
                               "0.0005", "--displace_from", "runs/libero/names_aug_objaug_eeft/exp3c_i7_obsdemo/results.json",
                               "--out", rel(d / "ref_no_full")]}
    out = {}
    for name, argv in cases.items():
        r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONNOUSERSITE": "1"})
        last = (r.stdout + r.stderr).strip().splitlines()[-1:]
        out[name] = {"returncode": r.returncode, "refused": r.returncode != 0 and not (d / name / "results.json").exists(), "last": last}
        print(name, out[name])
    out["ok"] = all(v["refused"] for v in out.values())
    with open(E0D / "neg.json", "x") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    if not out["ok"]:
        raise SystemExit("有反例没有被拒绝")


def e0_queue(d, *extra, check=True):
    """在子进程里跑一次队列（输出追加到 <目录>/queue_run.out）。"""
    import subprocess
    with open(d / "queue_run.out", "a") as fp:
        r = subprocess.run([sys.executable, "-u", "scripts/demogen.py", "e", "--step", "run", "--dir", rel(d), *extra], cwd=ROOT,
                           stdout=fp, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONNOUSERSITE": "1"})
    if check and r.returncode:
        raise SystemExit(f"{rel(d)} 的队列退出码 {r.returncode}")
    return r.returncode


def e0_conc(cli):
    """⑧ 并发与吞吐：conc_1、conc_2、conc_4、… 依次跑同样的 16 个作业；下一档的资源（显存、MemAvailable）超限、
    或合计吞吐不到上一档的 1.1 倍时不再加。结局逐回合的对照在 analyze 里做。"""
    done = []
    for n in (E0_CONC[:2] if E0_DRY else E0_CONC):
        d = E0D / f"conc_{n}"
        t0 = time_now()
        e0_queue(d, "--jobs", str(n))
        res = [json.loads(x) for x in open(d / "resources.jsonl")]
        r = {"n": n, "seconds": time_now() - t0, "gpu_peak_mib": max(x.get("gpu_used_mib", 0) for x in res),
             "mem_avail_min_mib": min(x["mem_avail_mib"] for x in res)}
        done.append(r)
        print(f"conc_{n}：{r['seconds']:.0f} 秒，显存峰值 {r['gpu_peak_mib']:.0f} MiB，MemAvailable 最低 {r['mem_avail_min_mib']:.0f} MiB", flush=True)
        if r["gpu_peak_mib"] > E0_CONC_RULE["gpu_peak_mib"] or r["mem_avail_min_mib"] < E0_CONC_RULE["mem_avail_min_mib"]:
            print("资源超限，不再加并发")
            break
        if len(done) >= 3 and done[-2]["seconds"] / r["seconds"] < E0_CONC_RULE["gain_min"]:
            print("吞吐增益不到 1.1 倍，不再加并发")
            break


def e0_wait(pred, timeout, every=1.0):
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(every)
    return None


def e0_fault(cli):
    """⑨ 中断（只对 fault/ 里自建的测试作业做故障注入）：
    A 先跑完参照作业 ref_i7、ref_i1（不中断）；
    B 队列在跑时杀掉 f1、f2 的进程组 → 队列记为 infra 并停下；不处理就重启 → 拒绝；--retry f1,f2（多组重跑）在 _retry1 整作业重跑；
    C 杀掉队列、再杀掉 f3 的进程组（队列停止期间作业消失）→ 重启时 f3 记为状态未知、拒绝继续；不确认就 --retry → 拒绝；
      --mark_infra f3（用户确认的原因）再 --retry f3；
    D 杀掉队列、f4 的进程仍在 → 重启后接着等（attach），跑完照常核对；
    E 给 queue.jsonl 末尾写半行与 NUL → run 拒绝；repair 保留原件、只去掉末尾、记录恢复 → run 能继续；
    F 有 NUL、截断、缺行的产物不能算通过（在 q 的产物的副本上核，不动原件）。
    结局的逐回合对照（重跑对参照）在 analyze 里做。→ e0/fault.json"""
    import shutil
    import signal
    import subprocess
    d = E0D / "fault"
    state = lambda: json.load(open(d / "queue_state.json"))
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    log = {}

    def start(*extra):
        fp = open(d / "queue_run.out", "a")
        return subprocess.Popen([sys.executable, "-u", "scripts/demogen.py", "e", "--step", "run", "--dir", rel(d), *extra], cwd=ROOT,
                                stdout=fp, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def running_for(name, sec):                                     # 作业已在跑 sec 秒（只看状态文件）
        try:
            r = state()["jobs"][name]
        except (OSError, ValueError, KeyError):
            return None
        return r if r["status"] == "running" and time_now() - r["start"] > sec else None

    st_of = lambda names: {n: {k: state()["jobs"][n].get(k) for k in ("status", "attempt")} | {"kind": (state()["jobs"][n].get("failed") or {}).get("kind")}
                           for n in names}
    # A：参照
    log["A"] = {"rc": e0_queue(d, "--only", "eeft/ref_i7,names/ref_i1", check=False)}
    log["A"].update(st_of(["eeft/ref_i7", "names/ref_i1"]))
    # B：杀掉两个在跑的作业
    two = ["eeft/f1_i7", "names/f2_i1"]
    q = start("--only", ",".join(two))
    rs = e0_wait(lambda: all(running_for(n, 40) for n in two) and [running_for(n, 40) for n in two], 300)
    for r in rs:
        os.killpg(r["pid"], signal.SIGKILL)
    q.wait(timeout=300)
    log["B_kill"] = {"queue_rc": q.returncode, "pids": [r["pid"] for r in rs], "after": st_of(two), "stop": state()["stop"]}
    log["B_restart_without_retry_rc"] = e0_queue(d, "--only", ",".join(two), check=False)
    log["B_retry_rc"] = e0_queue(d, "--only", ",".join(two), "--retry", ",".join(two), "--why",
                                 "E0 故障注入：两个测试作业的进程组被 SIGKILL", check=False)
    log["B_after_retry"] = st_of(two)
    # C：队列停止期间作业消失
    f3 = "eeft/f3_i7"
    q = start("--only", f3)
    r = e0_wait(lambda: running_for(f3, 40), 300)
    os.killpg(q.pid, signal.SIGKILL)
    q.wait()
    os.killpg(r["pid"], signal.SIGKILL)
    e0_wait(lambda: not t_alive(r["pid"]), 30)
    log["C_restart_rc"] = e0_queue(d, "--only", f3, check=False)
    log["C_after_restart"] = st_of([f3])
    log["C_retry_without_mark_rc"] = e0_queue(d, "--only", f3, "--retry", f3, "--why", "未经确认的重跑（应被拒绝）", check=False)
    log["C_mark_and_retry_rc"] = e0_queue(d, "--only", f3, "--mark_infra", f3, "--retry", f3, "--why",
                                          "E0 故障注入：队列被杀后测试作业的进程组也被 SIGKILL（用户确认的原因）", check=False)
    log["C_after"] = st_of([f3])
    # D：队列被杀、作业仍在 → 接着等
    f4 = "eeft/f4_i7"
    q = start("--only", f4)
    r = e0_wait(lambda: running_for(f4, 5), 120)
    os.killpg(q.pid, signal.SIGKILL)
    q.wait()
    log["D_alive_before_restart"] = t_alive(r["pid"])
    log["D_rc"] = e0_queue(d, "--only", f4, check=False)
    ev = [json.loads(x) for x in open(d / "queue.jsonl")]
    log["D_attached"] = any(e["event"] == "attach" and e.get("name") == f4 for e in ev)
    log["D_after"] = st_of([f4])
    # E：控制文件末尾破损
    good = (d / "queue.jsonl").read_bytes()
    with open(d / "queue.jsonl", "ab") as fp:
        fp.write(b'{"t": 1, "event": "half' + b"\0" * 300)
    broken = (d / "queue.jsonl").read_bytes()
    log["E_run_with_broken_rc"] = e0_queue(d, check=False)
    r = subprocess.run([sys.executable, "-u", "scripts/demogen.py", "e", "--step", "repair", "--dir", rel(d), "--file", "queue.jsonl",
                        "--why", "E0 故障注入：末尾写入半行与 300 字节 NUL"], cwd=ROOT, capture_output=True, text=True, env=env)
    rec = [json.loads(x) for x in open(d / "recovery.jsonl")][-1]
    repaired = (d / "queue.jsonl").read_bytes()
    log["E_repair"] = {"rc": r.returncode, "out": r.stdout.strip()[-300:], "record": rec,
                       "prefix_bytewise": repaired[:len(good)] == good, "backup_is_broken_original": (ROOT / rec["backup"]).read_bytes() == broken,
                       "only_repair_event_added": repaired[len(good):].count(b"\n") == 1 and b'"repair"' in repaired[len(good):]}
    log["E_run_after_repair_rc"] = e0_queue(d, check=False)
    # F：产物的副本：有 NUL、截断、缺行都不能算通过
    qd = E0D / "q"
    qplan = json.load(open(qd / "plan.json"))
    qjobs = {j["name"]: j for j in qplan["jobs"]}
    qst = e_state_load(qd, qplan)
    src_job = qjobs["eeft/insitu_i7_ev_trace"]
    src = ROOT / e_out(src_job, qst["jobs"][src_job["name"]])
    cdir = E0D / "fault_copies"
    cdir.mkdir(exist_ok=False)
    cases = {}
    for case in ("clean", "results_nul", "results_truncated", "log_nul", "trace_nul", "trace_missing_line", "trace_half_line"):
        cd = cdir / case
        shutil.copytree(src, cd)
        for suf in (".log", ".trace"):
            shutil.copy(str(src) + suf, str(cd) + suf)
        rp, lp, tp = cd / "results.json", Path(str(cd) + ".log"), Path(str(cd) + ".trace")
        if case == "results_nul":
            rp.write_bytes(rp.read_bytes() + b"\0" * 64)
        elif case == "results_truncated":
            rp.write_bytes(rp.read_bytes()[:-200])
        elif case == "log_nul":
            lp.write_bytes(lp.read_bytes() + b"\0" * 64)
        elif case == "trace_nul":
            tp.write_bytes(tp.read_bytes() + b"\0" * 64)
        elif case == "trace_missing_line":
            lines = tp.read_bytes().split(b"\n")
            mid = len(lines) // 2                                   # 删掉中间的一行
            tp.write_bytes(b"\n".join(lines[:mid] + lines[mid + 1:]))
        elif case == "trace_half_line":
            tp.write_bytes(tp.read_bytes()[:-10])
        c = e_job_check(dict(src_job, out=rel(cd)), {"attempt": 0}, qjobs, qst)
        cases[case] = {"ok": c["ok"], "failed": c["failed"]}
    log["F"] = cases
    with open(E0D / "fault.json", "x") as fp:
        json.dump(log, fp, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(log, ensure_ascii=False, indent=1, default=float)[:6000])


E0_EP_KEYS = ("success", "steps", "achieved", "unavailable", "goal_true_at_start", "seed", "start", "fixtures")   # eval_libero.py 的 EPISODE_KEYS


def e0_load(d, name):
    """E0 某个作业目录里的作业 → (job, results.json, {回合种子: 回合}, 跳过的回合 {种子: 记录})。"""
    from cerebel.evaluation.follow import load_run
    plan = json.load(open(d / "plan.json"))
    jobs = {j["name"]: j for j in plan["jobs"]}
    st = e_state_load(d, plan)
    j = jobs[name]
    rec = st["jobs"][name]
    assert rec["status"] == "done", (name, rec["status"])
    path = ROOT / e_out(j, rec) / "results.json"
    rep = json.load(open(path))
    res, eps = load_run(path)
    return j, rep, eps, {e["seed"]: e for e in res.get("skipped_episodes", [])}


def e0_old(path):
    from cerebel.evaluation.follow import load_run
    rep = json.load(open(ROOT / path))
    res, eps = load_run(ROOT / path)
    return rep, eps, {e["seed"]: e for e in res.get("skipped_episodes", [])}


def e0_same(a, b, events=True, seeds=None):
    """逐回合对照（同回合种子）：EPISODE_KEYS 都相同；events=True 时事件记录也逐位相同。"""
    seeds = sorted(set(a) & set(b)) if seeds is None else seeds
    diff = [s for s in seeds if any(a[s].get(k) != b[s].get(k) for k in E0_EP_KEYS) or (events and a[s].get("events") != b[s].get("events"))]
    return {"n": len(seeds), "same": len(seeds) - len(diff), "differ": diff[:20], "only_a": sorted(set(a) - set(b))[:20],
            "only_b": sorted(set(b) - set(a))[:20], "ok": not diff and set(a) == set(b)}


def e0_analyze(cli):
    """E0 的报告：步 1 清单摘要、默认路径回归、步 3 的 ①～⑨ → e0/results.json、report.md（只描述；停下点逐项标出）。"""
    import subprocess
    from cerebel.evaluation import d5 as D
    from cerebel.evaluation import follow as F
    q = E0D / "q"
    R, stops = {}, []
    # 步 1：E1 清单（试运行不核）
    p1 = json.load(open(E1_DIR / "plan.json")) if not E0_DRY else {"n_jobs": 0, "episodes_total": 0, "counts": {}, "run_version": None, "models": []}
    R["manifest"] = {"n_jobs": p1["n_jobs"], "episodes_total": p1["episodes_total"], "counts": p1["counts"], "run_version": p1["run_version"],
                     "models": [{k: m[k] for k in ("id", "t_dir", "ckpt", "sha256", "ema", "rep", "exists", "bytes")} for m in p1["models"]],
                     "ok": p1["episodes_total"] == E_PLANNED and p1["n_jobs"] == 774 and all(m["exists"] for m in p1["models"])}
    # 默认路径回归：改代码前后同样的命令（pre / post），results.json 去掉输出路径后逐字节相同、逐步摘要逐步相同
    reg = {"exp3c_report_same": None}
    pre, post = E0D / "pre", E0D / "post"
    for t in (sorted(pre.glob("*.trace")) if not E0_DRY else []):
        name = t.stem
        a, b = json.load(open(pre / name / "results.json")), json.load(open(post / name / "results.json"))
        for x in (a, b):
            x["eval_args"].pop("out")
        same_json = json.dumps(a, ensure_ascii=False, indent=1) == json.dumps(b, ensure_ascii=False, indent=1)
        r = subprocess.run([sys.executable, "scripts/refactor/trace_diff.py", str(t), str(post / t.name)], cwd=ROOT, capture_output=True, text=True)
        reg[name] = {"results_same": same_json, "trace_same": r.returncode == 0, "trace_msg": r.stdout.strip().splitlines()[-1]}
    if not E0_DRY:
        reg["exp3c_report_same"] = (pre / "exp3c_report.txt").read_bytes() == (post / "exp3c_report.txt").read_bytes()
    R["regression"] = reg
    if not E0_DRY and (not all(v["results_same"] and v["trace_same"] for k, v in reg.items() if isinstance(v, dict)) or not reg["exp3c_report_same"]):
        stops.append("默认路径回归不逐位相同")
    # ① 旧 3c 复跑
    _, rep1, r1, _ = e0_load(q, "eeft/insitu_i7_ev")
    _, old1, _ = e0_old("runs/libero/names_aug_objaug_eeft/exp3c_i7_base/results.json")
    R["1_rerun_3c"] = {"compare_to": rep1["compare"], "with_events": e0_same(r1, old1)}
    if not (R["1_rerun_3c"]["with_events"]["ok"] and rep1["compare"]["same"] == rep1["compare"]["n"] == 100):
        stops.append("① 旧 3c 复跑不逐回合相同")
    # ② 开关不影响结局
    _, _, r2, _ = e0_load(q, "eeft/insitu_i7_noev")
    _, _, r3, _ = e0_load(q, "eeft/insitu_i7_ev_trace")
    R["2_switches"] = {"events_off_vs_on": e0_same(r1, r2, events=False), "trace_on_vs_off": e0_same(r1, r3)}
    if not all(v["ok"] for v in R["2_switches"].values()):
        stops.append("② 开关改变了结局")
    # ③ 适配器（只报告）
    _, _, ra, _ = e0_load(q, "names/insitu_i7_ev")
    _, od, _ = e0_old("runs/libero/names/exp3c_i7_base/results.json")
    seeds = sorted(ra)
    both = [s for s in seeds if ra[s]["success"] and od[s]["success"]]
    tc = np.array([ra[s]["target_check"]["max_pos"] for s in seeds]) * 1000
    to = np.degrees(np.array([ra[s]["target_check"]["max_ori"] for s in seeds]))
    dsteps = np.array([ra[s]["steps"] - od[s]["steps"] for s in both])
    R["3_adapter"] = {"n": len(seeds), "success_abs": sum(ra[s]["success"] for s in seeds), "success_delta": sum(od[s]["success"] for s in seeds),
                      "agree": sum(ra[s]["success"] == od[s]["success"] for s in seeds), "both_success": len(both),
                      "only_abs": sum(ra[s]["success"] and not od[s]["success"] for s in seeds),
                      "only_delta": sum(od[s]["success"] and not ra[s]["success"] for s in seeds),
                      "same_steps": int((dsteps == 0).sum()), "steps_diff_both_success": {"median": float(np.median(dsteps)), "mean_abs": float(np.abs(dsteps).mean()),
                                                                                         "max_abs": int(np.abs(dsteps).max())},
                      "target_check_pos_mm": {"median": float(np.median(tc)), "p95": float(np.percentile(tc, 95)), "max": float(tc.max())},
                      "target_check_ori_deg": {"median": float(np.median(to)), "p95": float(np.percentile(to, 95)), "max": float(to.max())}}
    R["3_adapter"]["p_mcnemar"] = F.mcnemar_exact(R["3_adapter"]["only_abs"], R["3_adapter"]["only_delta"])
    # ④ 同方向 0.5 毫米
    four = {}
    for main, ref, base_name in (("eeft/obs5_i7", "eeft/ref_obs5_i7", "eeft/insitu_i7_ev"), ("eeft/obsdemo_i7", "eeft/ref_obsdemo_i7", "eeft/insitu_i7_ev"),
                                 ("eeft/irr5_i2_akita_black_bowl_1", "eeft/ref_irr5_i2_akita_black_bowl_1", "eeft/insitu_i2_ev")):
        jm, repm, m, msk = e0_load(q, main)
        jr, repr_, r, rsk = e0_load(q, ref)
        dirc = F.ref_direction(m, r)
        missing_ok = sorted(rsk) == sorted(msk) and all(rsk[s]["displace"]["why"] == "main_skipped" for s in rsk)
        _, _, base, _ = e0_load(q, base_name)
        rows_m, dm = F.pair_rows(base, m, jm["k"], repm["per_instruction"][0]["goal"], rep="target")
        rows_r, dr = F.pair_rows(base, r, jr["k"], repr_["per_instruction"][0]["goal"], rep="target")
        four[main] = {"direction": dirc, "main_skipped": sorted(msk), "ref_missing": sorted(rsk), "missing_consistent": missing_ok,
                      "ok": dirc["same"] == dirc["n"] == len(m) and not dirc["missing_main"] and not dirc["extra"] and missing_ok,
                      "main": F.response_summary(rows_m), "ref": F.response_summary(rows_r),
                      "main_missing": dm["missing"], "ref_missing_pairs": dr["missing"],
                      "main_G_mean": float(np.mean([x["G_cmd"] for x in rows_m])) if rows_m else None,
                      "main_S_mean": float(np.mean([x["S_cmd"] for x in rows_m])) if rows_m else None,
                      "fallback": sum(not e["displace"].get("in_range", True) for e in m.values()) if jm["displace"] == "obs_demo" else None}
    R["4_ref_direction"] = four
    if not all(v["ok"] for v in four.values()):
        stops.append("④ 0.5 毫米参照的方向不一致")
    # ⑤ 真实挪动
    _, _, xn, xns = e0_load(q, "names/real5_i1")
    _, _, xe, xes = e0_load(q, "eeft/real5_i1")
    keys = ("ok", "offset", "tries", "attempts", "actual", "start_pos_full", "settled_pos_full")
    diff = [s for s in sorted(set(xn) | set(xe)) if s not in xn or s not in xe or any(xn[s]["displace"].get(k) != xe[s]["displace"].get(k) for k in keys)]
    skip_same = sorted(xns) == sorted(xes) and all(xns[s]["displace"] == xes[s]["displace"] for s in xns)
    _, oldr, oldsk = e0_old("runs/libero/names/exp3_i1_real/results.json")
    vs_old = {"skipped_same": sorted(oldsk) == sorted(xns), "offset_same": sum(s in oldr and oldr[s]["displace"]["offset"] == xn[s]["displace"]["offset"] for s in xn),
              "tries_same": sum(s in oldr and oldr[s]["displace"]["tries"] == xn[s]["displace"]["tries"] for s in xn), "n": len(xn),
              "old_retried": sum(e["displace"]["tries"] > 1 for e in oldr.values()), "old_valid": len(oldr), "old_skipped": len(oldsk)}
    sup = json.load(open(OUT / "g1" / "support.json"))
    U, O = D.support_points(sup, 1, "union"), D.support_points(sup, 1, "original")
    strat = []
    for s, e in sorted(xe.items()):
        dsp = e["displace"]
        a = np.array(dsp["settled_pos_full"]) - np.array(dsp["start_pos_full"])
        strat.append({"seed": s, "sector": D.sector(a[:2]), "d_sup_union": D.d_sup(dsp["settled_pos_full"][:2], U),
                      "d_sup_original": D.d_sup(dsp["settled_pos_full"][:2], O), "actual_mm": float(1000 * np.hypot(a[0], a[1]))})
    _, _, b1, _ = e0_load(q, "eeft/insitu_i1_ev")
    cell = D.r_paired_cell(b1, xe)
    by_sector, by_dsup = {}, {}
    for row in strat:
        s = row["seed"]
        for key, tab in ((row["sector"], by_sector), (min(int(row["d_sup_union"] * 100), 3), by_dsup)):
            t = tab.setdefault(key, [0, 0])
            if b1[s]["success"]:
                t[1] += 1
                t[0] += bool(xe[s]["success"])
    R["5_real"] = {"n_valid": len(xe), "n_skipped": len(xes), "retried": sum(e["displace"]["tries"] > 1 for e in xe.values()),
                   "cross_model_differ": diff[:20], "cross_model_skipped_same": skip_same, "ok": not diff and skip_same, "vs_old_delta_env": vs_old,
                   "r_paired_eeft": {k: (float(v) if isinstance(v, D.Fraction) else v) for k, v in cell.items()},
                   "by_sector": {k: by_sector[k] for k in sorted(by_sector)}, "by_d_sup_cm": {k: by_dsup[k] for k in sorted(by_dsup)},
                   "d_sup_union_mm": {"median": float(1000 * np.median([x["d_sup_union"] for x in strat])), "max": float(1000 * max(x["d_sup_union"] for x in strat))},
                   "d_sup_original_mm": {"median": float(1000 * np.median([x["d_sup_original"] for x in strat])), "max": float(1000 * max(x["d_sup_original"] for x in strat))},
                   "actual_mm": {"min": min(x["actual_mm"] for x in strat), "max": max(x["actual_mm"] for x in strat)}}
    if not R["5_real"]["ok"]:
        stops.append("⑤ 挪动向量跨模型不同")
    # ⑥ 无关物体清单
    R["6_lists"] = json.load(open(E0D / "lists.json"))
    # ⑦ 零扰动
    _, _, r4, _ = e0_load(q, "eeft/insitu_i7_ev_trace_rep")
    t3, t4 = (ROOT / (e0_load(q, n)[0]["out"] + ".trace") for n in ("eeft/insitu_i7_ev_trace", "eeft/insitu_i7_ev_trace_rep"))
    r = subprocess.run([sys.executable, "scripts/refactor/trace_diff.py", str(t3), str(t4)], cwd=ROOT, capture_output=True, text=True)
    R["7_zero"] = {"episodes": e0_same(r3, r4), "trace_diff_rc": r.returncode, "trace_diff": r.stdout.strip().splitlines()[-1],
                   "determinism": {k: v for k, v in F.determinism(r3, r4).items() if k != "differing"}}
    if not (R["7_zero"]["episodes"]["ok"] and r.returncode == 0):
        stops.append("⑦ 零扰动摘要不同")
    # ⑧ 并发与吞吐
    conc, ref_eps = {}, {}
    for n in E0_CONC:
        d = E0D / f"conc_{n}"
        if not (d / "queue_state.json").exists():
            continue
        plan = json.load(open(d / "plan.json"))
        evs = [json.loads(x) for x in open(d / "queue.jsonl")]
        res = [json.loads(x) for x in open(d / "resources.jsonl")]
        t0 = min(e["t"] for e in evs if e["event"] == "launch")
        t1 = max(e["t"] for e in evs if e["event"] == "exit")
        same, eps_tot, steps_tot = [], 0, 0
        for j in plan["jobs"]:
            _, _, eps, _ = e0_load(d, j["name"])
            eps_tot += len(eps)
            steps_tot += sum(e["steps"] for e in eps.values())
            if n == E0_CONC[0]:
                ref_eps[j["name"]] = eps
            same.append(e0_same(ref_eps[j["name"]], eps)["ok"])
        during = [x for x in res if t0 <= x["t"] <= t1]
        apps = [sum(v for v in x.get("gpu_apps", {}).values()) for x in during]
        conc[n] = {"jobs": len(plan["jobs"]), "episodes": eps_tot, "steps": steps_tot, "wall_s": t1 - t0, "episodes_per_h": eps_tot / (t1 - t0) * 3600,
                   "steps_per_s": steps_tot / (t1 - t0), "outcomes_same_as_conc1": all(same),
                   "gpu_peak_mib": max((x.get("gpu_used_mib", 0) for x in during), default=None), "gpu_apps_peak_mib": max(apps, default=None),
                   "gpu_util_mean": float(np.mean([x["gpu_util"] for x in during if "gpu_util" in x])) if during else None,
                   "mem_avail_min_mib": min((x["mem_avail_mib"] for x in during), default=None),
                   "cpu_percent_mean": float(np.mean([x["cpu_percent"] for x in during if "cpu_percent" in x])) if during else None,
                   "cpu_percent_max": max((x.get("cpu_percent", 0) for x in during), default=None),
                   "load1_max": max((x["load1"] for x in during), default=None), "samples": len(during)}
    base = conc[E0_CONC[0]]["steps_per_s"]
    for v in conc.values():
        v["speedup"] = v["steps_per_s"] / base
    R["8_concurrency"] = conc
    if not all(v["outcomes_same_as_conc1"] for v in conc.values()):
        stops.append("⑧ 结局随并发改变")
    # ⑨ 中断
    fr = E0D / "fault"
    fj = json.load(open(E0D / "fault.json"))
    pairs = {"eeft/f1_i7": "eeft/ref_i7", "names/f2_i1": "names/ref_i1", "eeft/f3_i7": "eeft/ref_i7", "eeft/f4_i7": "eeft/ref_i7"}
    rer = {}
    for a, b in pairs.items():
        ja, _, ea, _ = e0_load(fr, a)
        _, _, eb, _ = e0_load(fr, b)
        rer[a] = dict(e0_same(eb, ea, events=False), out=e_out(ja, e_state_load(fr, json.load(open(fr / "plan.json")))["jobs"][a]))
    R["9_fault"] = {"steps": fj, "reruns_vs_reference": rer}
    flow_ok = (fj["B_kill"]["after"]["eeft/f1_i7"]["kind"] == "infra" and fj["B_restart_without_retry_rc"] != 0 and fj["B_retry_rc"] == 0
               and fj["C_after_restart"]["eeft/f3_i7"]["status"] == "unknown" and fj["C_retry_without_mark_rc"] != 0 and fj["C_mark_and_retry_rc"] == 0
               and fj["D_attached"] and fj["D_rc"] == 0 and fj["E_run_with_broken_rc"] != 0 and fj["E_repair"]["rc"] == 0
               and fj["E_repair"]["prefix_bytewise"] and fj["E_repair"]["backup_is_broken_original"] and fj["E_run_after_repair_rc"] == 0
               and fj["F"]["clean"]["ok"] and not any(v["ok"] for k, v in fj["F"].items() if k != "clean"))
    R["9_fault"]["flow_ok"] = flow_ok
    if not all(v["ok"] for v in rer.values()):
        stops.append("⑨ 重跑结局不同")
    if not flow_ok:
        stops.append("⑨ 队列的故障处理与预期不同")
    R["neg"] = json.load(open(E0D / "neg.json"))
    if not R["neg"]["ok"]:
        stops.append("反例没有被拒绝")
    R["stops"] = stops
    with open(E0D / "results.json", "x") as fp:
        json.dump(R, fp, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: (v if k in ("stops",) else "…") for k, v in R.items()}, ensure_ascii=False))
    print("停下点：", stops or "无")


def cmd_e0(args):
    global E0D, E0_DRY
    if args.outdir:
        E0D, E0_DRY = Path(args.outdir).resolve(), True
        assert e_dry(E0D), "--outdir 只用于仓库外的暂存目录（试运行）"
    fn = {"manifest": lambda a: e1_plan(argparse.Namespace(outdir=None)), "lists": e0_lists, "plan": e0_plan, "neg": e0_neg, "conc": e0_conc, "fault": e0_fault,
          "analyze": e0_analyze}.get(args.step)
    if fn is None:
        raise SystemExit("e0 要给 --step manifest|lists|plan|neg|conc|fault|analyze")
    return fn(args)


def cmd_g1(args):
    step = args.step
    if step == "requests":
        return g1_requests(args)
    if step == "regression":
        return g1_regression(args)
    if step == "regression_merge":
        return g1_regression_merge(args)
    if step == "run":
        return g1_run(args)
    if step == "check16":
        return g1_check16(args)
    if step == "case_demo10":
        return g1_case_demo10(args)
    if step == "recheck":
        return g1_recheck(args)
    if step == "recheck_merge":
        return g1_recheck_merge(args)
    if step == "resume_check":
        return g1_resume_check(args)
    if step == "report":
        return g1_report(args)
    raise SystemExit("g1 要给 --step requests|regression|regression_merge|run|check16|case_demo10|recheck|recheck_merge|resume_check|report")


def cmd_p4(args):
    if args.report:
        return p4_report(args)
    return p4_part(args)


def cmd_p4b(args):
    if args.report:
        return p4b_report(args)
    return p4b_part(args)


def cmd_p25(args):
    if args.report:
        return p25_report(args)
    assert args.group in GROUPS, "p25 要给 --group A|B|C|D 或 --report"
    return p25_group(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("p1", "p3", "p2", "p25", "p26", "p26b", "p26c", "p4", "p4b", "g1", "g2a", "g2b", "g0c", "g2d", "g2f", "g2o", "g3a", "g3b", "t", "e", "e0"))
    ap.add_argument("--force", action="store_true")                 # 覆盖已有报告（只在核对代码时用）
    ap.add_argument("--group", default=None)                        # p25：A / B / C / D
    ap.add_argument("--report", action="store_true")                # p25 / p26：合并、出报告
    ap.add_argument("--h1", action="store_true")                    # p26：版本与模型参数
    ap.add_argument("--h2", action="store_true")                    # p26：微扰敏感性
    ap.add_argument("--part", type=int, default=0)                  # p26 --h2：第几份（0 起）
    ap.add_argument("--nparts", type=int, default=1)                # p26 --h2：分成几份并行
    ap.add_argument("--sim", default="current", choices=("current", "nativeccd_off"))   # p26b：仿真设置的候选
    ap.add_argument("--onestep", default=None)                      # p26b：单步检验（orig / self:<轨迹目录>）
    ap.add_argument("--seg", action="store_true")                   # p26c：截段重放
    ap.add_argument("--warm", action="store_true")                  # p26c：热启动的单因素对照
    ap.add_argument("--phase", default=None, choices=("equiv", "rescue"))   # p4b：等价性（69 条）/ 补救（44 条）
    ap.add_argument("--step", default=None)                         # g1：requests / regression / regression_merge / run / report；g3a：start / action / obs / exposure / r2 / report；g3b：synth / index / real / smoke / report；t：plan / gate / run / check / accept / report
    ap.add_argument("--outdir", default=None)                       # g1 --step run：输出目录（默认 runs/demogen/g1；续跑一致性核对用）；t：暂存目录里的试运行
    ap.add_argument("--sources", default=None)                      # g1 --step run：只跑这些来源序号（逗号分隔）
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--build", action="store_true")                 # g2d：合成 HDF5、出报告
    ap.add_argument("--check4", action="store_true")                # g2d：核验 4（7 维）对已核的 1064 条重算
    ap.add_argument("--ledger", action="store_true")                # g2d：第 12 份重跑的对照、去重、核验 4 与 5 的台账
    ap.add_argument("--boundary", action="store_true")              # g2d：锁定 3 条的同因确认
    ap.add_argument("--legacy", action="store_true")                # g2f：旧模式全量等价
    ap.add_argument("--struct", action="store_true")                # g2f：结构预期
    ap.add_argument("--sample", action="store_true")                # g2f：小样本
    ap.add_argument("--write", action="store_true")                 # g2f / g2o：写出变体文件、回读、报告                  # g2a：建立输出目录（已存在时拒绝）
    ap.add_argument("--tasks", default=None)                        # g2o --legacy：只处理这些任务（逗号分隔；暂存目录里的冒烟用）
    ap.add_argument("--run", default=None)                          # t --step gate：核这个目录（反例测试）；t --step check：组名
    ap.add_argument("--retry", default=None)                        # t / e --step run：基础设施故障的组（e：作业，逗号分隔）在 <名>_retry1 从头重跑一次
    ap.add_argument("--why", default="")                            # t --step run --retry：故障原因与排除办法
    ap.add_argument("--dry_steps", type=int, default=0)             # t --step plan：试运行（只用于 --outdir 暂存目录）的 --max_steps
    ap.add_argument("--dry_groups", default=None)                   # t --step plan：试运行的组（逗号分隔，如 C4_s0,C1_s0）
    ap.add_argument("--tag", default="")                            # g1 --step regression / regression_merge：输出文件名的后缀（默认无）
    ap.add_argument("--dir", default=None)                          # e --step run / check / repair：作业目录（里面有 plan.json）
    ap.add_argument("--jobs", type=int, default=0)                  # e --step run：并发数（默认用 plan 的 jobs_max）
    ap.add_argument("--only", default=None)                         # e --step run：只派发这些作业（逗号分隔）
    ap.add_argument("--mark_infra", default=None)                   # e --step run：状态未知的作业按用户确认的原因（--why）记为 infra（逗号分隔）
    ap.add_argument("--file", default=None)                         # e --step repair：控制文件名
    ap.add_argument("--ref_plan", default=None)                     # e --step analyze：原 E1 清单（默认 runs/demogen/e1/plan.json）
    args = ap.parse_args()
    {"p1": cmd_p1, "p3": cmd_p3, "p2": cmd_p2, "p25": cmd_p25, "p26": cmd_p26, "p26b": cmd_p26b, "p26c": cmd_p26c, "p4": cmd_p4,
     "p4b": cmd_p4b, "g1": cmd_g1, "g2a": cmd_g2a, "g2b": cmd_g2b, "g0c": cmd_g0c, "g2d": cmd_g2d, "g2f": cmd_g2f, "g2o": cmd_g2o, "g3a": cmd_g3a, "g3b": cmd_g3b, "t": cmd_t, "e": cmd_e, "e0": cmd_e0}.get(args.stage, lambda a: sys.exit(f"{a.stage} 还没实现"))(args)


if __name__ == "__main__":
    main()
