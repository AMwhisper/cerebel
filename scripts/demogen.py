"""示教生成 v2 的各阶段（设计见 CLAUDE.md"示教生成 v2"；实现在 cerebel.demogen）。每个阶段的报告写到 runs/demogen/<阶段>/，
已有 report.md 时拒绝覆盖。

    python -u scripts/demogen.py p1     # 独立复算（只读）：β、逐轴回归、生成后的理论预测、ICC、设施增强范围
    python -u scripts/demogen.py p3     # 来源与过渡窗口（只读；目标谓词要用 LIBERO 逐帧设状态）
    python -u scripts/demogen.py p2     # 零偏移闭环重放（P3 的候选来源）：成功率、穿透、抓取稳定性阈值、接触规则自洽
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("p1", "p3", "p2", "p4"))
    ap.add_argument("--force", action="store_true")                 # 覆盖已有报告（只在核对代码时用）
    args = ap.parse_args()
    {"p1": cmd_p1, "p3": cmd_p3}.get(args.stage, lambda a: sys.exit(f"{a.stage} 还没实现"))(args)


if __name__ == "__main__":
    main()
