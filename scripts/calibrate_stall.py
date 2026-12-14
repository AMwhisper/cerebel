"""校准停滞检测（cerebel.runtime.StallDetector）：在 550 段示教片段上逐帧运行停滞规则。

    python -u scripts/calibrate_stall.py

示教都是成功的，任何触发都是误报。每个片段从第一帧开始喂给检测器（与运行时一致：指令开始时 reset），
报告 W ∈ {20, 40, 60} 步、D ∈ {0.5, 1, 2} 厘米下有误报的片段数，以及误报发生在哪些指令、片段的什么位置。
物体与设施关节的"没有明显变化"阈值固定（STALL_OBJ_TOL、STALL_JOINT_TOL），不参与网格搜索；
另外列出只看末端（去掉物体与关节条件）时的误报数，说明这两个条件起了多大作用。

选择规则：误报为 0 的组合里最灵敏的——先取 W 最小（发现得最早），再取 D 最大（最容易触发）。
"""
import argparse

import h5py
import numpy as np

from cerebel.config import Config
from cerebel.data.libero_goal import load_segments
from cerebel.runtime import STALL_JOINT_TOL, STALL_OBJ_TOL, StallDetector

KEYS = ("eef_pos", "obj_pos", "fixture_qpos")         # 停滞检测用到的原始状态


def segment_states(f, seg):
    """片段的逐帧原始状态（与运行时 read_state() 的键相同）。"""
    d = f[seg["task"]][seg["demo"]]
    s, n = seg["start"], len(seg["action"])
    arr = {k: d[k][s:s + n] for k in KEYS}
    return [{k: arr[k][t] for k in KEYS} for t in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default="20,40,60")
    ap.add_argument("--dists_cm", default="0.5,1,2")
    args = ap.parse_args()
    Ws = [int(x) for x in args.windows.split(",")]
    Ds = [float(x) / 100 for x in args.dists_cm.split(",")]

    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    print(f"{len(segments)} 个片段，{sum(len(s['action']) for s in segments)} 帧；"
          f"物体阈值 {STALL_OBJ_TOL * 100:.0f} 厘米，关节阈值 {STALL_JOINT_TOL}（米 / 弧度）")
    with h5py.File(cfg.states_path, "r") as f:
        states = [segment_states(f, s) for s in segments]

    fa = {}                                          # (W, D) → [(片段号, 首次触发的帧)]
    fa_eef_only = {}
    margin = {}                                      # W → 物体与关节都静止的窗口里，末端移动范围的最小值
    for W in Ws:
        # 每个片段逐帧计算窗口内的移动范围（与 StallDetector.push 用的是同一个 ranges()）
        rng = []
        for st in states:
            det = StallDetector(window=W, dist=np.inf)
            det.reset(st[0])
            r = []
            for t, s in enumerate(st[1:], start=1):
                det.push(s)
                if len(det.buf) > W:
                    r.append((t, det.ranges()))
            rng.append(r)
        still = [[(t, x["eef"]) for t, x in r if x["obj"] < STALL_OBJ_TOL and x["joint"] < STALL_JOINT_TOL] for r in rng]
        margin[W] = min((e for s in still for _, e in s), default=np.inf)
        for D in Ds:
            fa[W, D] = [(i, next(t for t, e in s if e < D)) for i, s in enumerate(still) if any(e < D for _, e in s)]
            fa_eef_only[W, D] = [i for i, r in enumerate(rng) if any(x["eef"] < D for _, x in r)]

    print("\n有误报的片段数（共 %d 段）；括号里是只看末端、去掉物体与关节条件时的误报数" % len(segments))
    print("  W \\ D  " + "".join(f"{D * 100:>12.1f} 厘米" for D in Ds) + "   零误报的最大 D")
    for W in Ws:
        cells = "".join(f"{len(fa[W, D]):>9d} ({len(fa_eef_only[W, D]):>3d})" for D in Ds)
        print(f"  {W:>3d} 步 {cells}   {margin[W] * 100:8.2f} 厘米")

    zero = [(W, D) for W in Ws for D in Ds if not fa[W, D]]
    if not zero:
        print("\n没有零误报的组合")
        return
    W, D = min(zero, key=lambda wd: (wd[0], -wd[1]))
    print(f"\n零误报的组合：{[(w, d * 100) for w, d in zero]}；最灵敏的（W 最小，再取 D 最大）：W = {W} 步，D = {D * 100:g} 厘米")

    # 用运行时的 push() 原样再跑一遍选中的组合，确认误报为 0
    n_trig = 0
    for st in states:
        det = StallDetector(window=W, dist=D)
        det.reset(st[0])
        n_trig += any(det.push(s) for s in st[1:])
    print(f"复核（StallDetector.push 逐帧）：W = {W}，D = {D * 100:g} 厘米，触发的片段数 {n_trig}")

    # 误报发生在哪里（各组合）
    for (w, d), lst in fa.items():
        if not lst:
            continue
        by_instr = {}
        for i, t in lst:
            by_instr.setdefault(instructions[segments[i]["instr"]], []).append(t / len(segments[i]["action"]))
        desc = "；".join(f"{k}: {len(v)} 段（触发位置 {', '.join(f'{x:.0%}' for x in sorted(v)[:4])}{' …' if len(v) > 4 else ''}）"
                        for k, v in sorted(by_instr.items(), key=lambda kv: -len(kv[1])))
        print(f"  W={w}, D={d * 100:g} 厘米：{desc}")


if __name__ == "__main__":
    main()
