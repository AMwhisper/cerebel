"""示教生成 v2 的各阶段（设计见 CLAUDE.md"示教生成 v2"；实现在 cerebel.demogen）。每个阶段的报告写到 runs/demogen/<阶段>/，
已有 report.md 时拒绝覆盖。

    python -u scripts/demogen.py p1     # 独立复算（只读）：β、逐轴回归、生成后的理论预测、ICC、设施增强范围
    python -u scripts/demogen.py p3     # 来源与过渡窗口（只读；目标谓词要用 LIBERO 逐帧设状态）
    python -u scripts/demogen.py p2     # 零偏移闭环重放（P3 的候选来源）：成功率、穿透、抓取稳定性阈值、接触规则自洽
    python -u scripts/demogen.py p25 --group A|B|C|D   # P2.5：零偏移重放的忠实度对照，四组各一个进程（可以并行）
    python -u scripts/demogen.py p25 --report          # 合并四组：B 组与 P2 的重复性核对、忠实度、配对检验、分支
    python -u scripts/demogen.py p4     # 小规模试生成（180 次，只作诊断）→ data/cerebel/demogen/pilot_p4.hdf5
"""
import argparse
import json
import sys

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


def setup_source(rp, s, goal, offset_xy, seed=0, sync=False):
    """一个来源、一个请求的偏移：设第 0 帧 + 示教的设施摆放 → 平移被操作物体 →（完全同步）→ 保持落稳 → 有效性（Replayer.setup）。"""
    states, mf = source_raw(s["task"], s["demo"])
    return rp.setup(states[0], rp.scene.demo_fixture_placement(mf), s["obj"], offset_xy, goal, seed=seed, sync=sync)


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
GROUPS = {"A": ("delta", False), "B": ("absolute", False), "C": ("delta", True), "D": ("absolute", True)}


def p25_group(args):
    from cerebel.actions import quat_to_mat
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.design import window2_max_len
    from cerebel.demogen.labels import commands_from_labels
    from cerebel.demogen.replay import (Replayer, finger_penetration, grasp_frames, stability_curve, step_rows,
                                        support_classes)
    from cerebel.envs.libero import instruction_specs, task_id_by_name
    from cerebel.envs.libero.specs import OBJECTS, TCP_OFFSET_QUAT

    g = args.group
    control, sync = GROUPS[g]
    d = OUT / "p25"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"group_{g}.json"
    if path.exists() and not args.force:
        raise SystemExit(f"{path} 已存在，不覆盖")
    srcs, _ = load_candidates()
    goal_of = {x["text"]: x["goal"] for x in instruction_specs()}
    C = quat_to_mat(TCP_OFFSET_QUAT)
    per, rp, cur = [], None, None
    for n, s in enumerate(srcs):
        if s["task"] != cur:
            if rp:
                rp.close()
            rp, cur = Replayer(task_id_by_name(s["task"]), control=control), s["task"]
            rp.scene.substeps.forces = True
        goal = goal_of[s["text"]]
        st = setup_source(rp, s, goal, (0.0, 0.0), seed=0, sync=sync)
        T = s["T"]
        cmds = source_actions(s["task"], s["demo"])[:T] if control == "delta" else commands_from_labels(s["labels"], np.zeros((T, 2)))[0]
        run = rp.run(cmds)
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
               "poses": st["poses"],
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
        per.append(row)
        print(f"[{g} {n + 1}/{len(srcs)}] {SHORT[s['text']]} {s['demo']}：成功 {success}，第 0 步偏差 {1000 * err[0]:.2f} 毫米，"
              f"D_p(15) {1000 * D[15][0]:.2f}（原始 {1000 * Do[15][0]:.2f}）毫米，D_R(15) {np.degrees(D[15][1]):.2f}（{np.degrees(Do[15][1]):.2f}）度",
              flush=True)
    rp.close()
    path.write_text(json.dumps({"group": g, "control": control, "sync": sync, "sources": per}, ensure_ascii=False, default=float))
    print(f"写入 {path}")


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


def cmd_p25(args):
    if args.report:
        return p25_report(args)
    assert args.group in GROUPS, "p25 要给 --group A|B|C|D 或 --report"
    return p25_group(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("p1", "p3", "p2", "p25", "p4"))
    ap.add_argument("--force", action="store_true")                 # 覆盖已有报告（只在核对代码时用）
    ap.add_argument("--group", default=None)                        # p25：A / B / C / D
    ap.add_argument("--report", action="store_true")                # p25：合并四组、出报告
    args = ap.parse_args()
    {"p1": cmd_p1, "p3": cmd_p3, "p2": cmd_p2, "p25": cmd_p25}.get(args.stage, lambda a: sys.exit(f"{a.stage} 还没实现"))(args)


if __name__ == "__main__":
    main()
