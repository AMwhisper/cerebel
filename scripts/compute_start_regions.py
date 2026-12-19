"""每条指令的起始区域：训练片段第一帧的末端位置（均值、各维标准差）与末端朝向（均值），存成 json。

    python -u scripts/compute_start_regions.py            # → data/cerebel/start_regions.json

只用训练集的片段（与 train_libero.py 相同的划分：每个来源任务留 2 条示教做验证，种子 42）。
任务 3 的第二段"把碗放进上层抽屉"从 split_frame 开始，所以它的第一帧是切分时刻（手在抽屉把手处）；其余指令的第一帧是回合开头。
朝向均值用四元数的特征向量平均（Markley 方法：Σ q qᵀ 最大特征值对应的特征向量，不受 ±q 符号影响），
四元数为 xyzw 顺序（与 robosuite 的 robot0_eef_quat、数据文件的 eef_quat 相同）。
另外记录：rms_radius = √(σx² + σy² + σz²)（第一帧到均值距离的均方根），各帧朝向与均值的夹角（均方根、最大值）。
cerebel.runtime 用它判断"切换到下一条指令时末端是否在起始区域内"（距离阈值 max(3 × rms_radius, 3 厘米)）。
"""
import argparse
import json

import h5py
import numpy as np

from cerebel.config import REGIONS_PATH, Config
from cerebel.data.libero_goal import load_segments, split_by_demo

OUT = REGIONS_PATH                                                  # data/cerebel/start_regions.json


def mean_quat(q):
    """[N, 4] 单位四元数 → 平均四元数（Σ q qᵀ 最大特征值的特征向量），并让它与多数样本同号。"""
    w, v = np.linalg.eigh(q.T @ q)
    m = v[:, np.argmax(w)]
    return m if np.sum(q @ m) >= 0 else -m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_val_demos", type=int, default=2)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, args.n_val_demos, args.split_seed)
    regions = {}
    with h5py.File(cfg.states_path, "r") as f:
        for k, text in enumerate(instructions):
            segs = [s for s in train if s["instr"] == k]
            pos = np.stack([f[s["task"]][s["demo"]]["eef_pos"][s["start"]] for s in segs])
            quat = np.stack([f[s["task"]][s["demo"]]["eef_quat"][s["start"]] for s in segs])
            quat /= np.linalg.norm(quat, axis=1, keepdims=True)
            qm = mean_quat(quat)
            ang = np.degrees(2 * np.arccos(np.clip(np.abs(quat @ qm), 0, 1)))
            std = pos.std(axis=0)
            regions[text] = {"n": len(segs), "pos_mean": pos.mean(axis=0).tolist(), "pos_std": std.tolist(),
                             "rms_radius": float(np.sqrt(np.sum(std ** 2))),
                             "max_dist": float(np.linalg.norm(pos - pos.mean(axis=0), axis=1).max()),
                             "quat_mean_xyzw": qm.tolist(), "ang_rms_deg": float(np.sqrt(np.mean(ang ** 2))),
                             "ang_max_deg": float(ang.max())}
            r = regions[text]
            print(f"#{k:<2d} n={r['n']:3d}  位置均值 {np.round(r['pos_mean'], 3)}  标准差 {np.round(std * 100, 2)} 厘米  "
                  f"rms 半径 {r['rms_radius'] * 100:.2f} 厘米（最远 {r['max_dist'] * 100:.2f}）  "
                  f"朝向离散 {r['ang_rms_deg']:.1f}°（最大 {r['ang_max_deg']:.1f}°）  {text}")
    out = {"source": cfg.states_path, "split": {"n_val_demos": args.n_val_demos, "split_seed": args.split_seed,
                                                "used": "train"},
           "frame": "每个训练片段的第一帧（任务 3 第二段为 split_frame）", "quat_order": "xyzw", "instructions": regions}
    with open(args.out, "w") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(f"已保存 {args.out}")


if __name__ == "__main__":
    main()
