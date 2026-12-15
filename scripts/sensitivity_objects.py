"""敏感性分析（只做前向计算，不跑仿真）：在"打开中层抽屉"的示教观测里只平移一个无关物体，看预测的动作变了多少。

    python -u scripts/sensitivity_objects.py                         # 默认 runs/libero/{names,names_aug}/ep0100.pt
    python -u scripts/sensitivity_objects.py --ckpts a.pt b.pt --objects wine_bottle_1,cream_cheese_1,plate_1

检验的猜想："A′ 比基线更依赖酒瓶的位置来定位柜子"（C3 里酒瓶放上酒架后，A′ 选中坏路线的概率高很多）。
  窗口  LiberoGoalTokenDataset 里指令"open the middle drawer of the cabinet"的全部窗口，训练示教与验证示教分开；
        观测与训练时完全相同（token_obs，含名字向量）。
  平移  只改 objects 里该物体元素的位置 3 维（两帧观测都改）；朝向、名字向量、其他 token 都不动。
        平移量：z +5 / +10 / +20 厘米，x ±10 厘米，y ±10 厘米（世界坐标）。
  预测  DDIM 采样；每个批次用同一个随机种子，平移前后的扩散噪声逐位相同。取要执行的前 Ta = 8 步动作。
  指标  前 8 步动作的位置分量之和 × OSC 尺度 0.05 米（LIBERO OSC_POSE：动作 1.0 = 5 厘米）= 末端目标的累计位移（厘米）。
        Δ = 平移后 − 平移前：报告 |Δ|，以及 Δ 在平移方向上的投影（正 = 动作"跟着物体走"）。
  参照  不平移、只换一组扩散噪声（另一个种子）时的 |Δ|：采样本身的随机性有多大。
对照物体：奶酪、盘子（与酒瓶一样和"打开中层抽屉"无关），区分"A′ 对所有无关物体都更敏感"和"只对酒瓶更敏感"。
另外两项（原计划之外，单独列出）：
  "到酒架"平移：训练示教"put the wine bottle on the rack"里酒瓶的平均位移（片段末帧 − 第一帧），即 C3 里酒瓶的真实变化
  （只平移位置；酒瓶放上酒架后的朝向变化不改）。三个物体都用同一个向量。
  起步窗口：只看片段开头 START 步以内的窗口（C3 的坏路线在策略开始后约 30 步就碰到柜子，路线在起步时就定了）。
输出每个模型 × 示教划分 × 物体 × 平移的中位数与四分位数，存到 --out（只存统计量，不存逐窗口的数值）。
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import default_collate

from eval_libero import load_policy                                 # 同目录：按 checkpoint 重建策略、载入 EMA 权重
from cerebel.data.libero_goal import LiberoGoalTokenDataset, load_segments, split_by_demo
from cerebel.envs.libero_goal import OBJECTS

INSTRUCTION = "open the middle drawer of the cabinet"
SHIFTS = {"z+5": (0, 0, 0.05), "z+10": (0, 0, 0.10), "z+20": (0, 0, 0.20),
          "x+10": (0.10, 0, 0), "x-10": (-0.10, 0, 0), "y+10": (0, 0.10, 0), "y-10": (0, -0.10, 0)}
POS_SCALE = 0.05                                                    # OSC 动作 1.0 对应的位移（米），见 CLAUDE.md"移位"
START = 30                                                          # 起步窗口：片段开头 30 步以内


def rack_shift(instructions, train):
    """训练示教"把酒瓶放到酒架上"里酒瓶的平均位移（米）：片段末帧 − 第一帧。"""
    k, oi = instructions.index("put the wine bottle on the rack"), OBJECTS.index("wine_bottle_1")
    d = [s["obs"][-1, oi * 9: oi * 9 + 3] - s["obs"][0, oi * 9: oi * 9 + 3] for s in train if s["instr"] == k]
    return np.mean(d, axis=0)


@torch.no_grad()
def cum_disp(policy, obs, seed, dev):
    """一批观测 → 前 Ta 步动作的末端目标累计位移（厘米），[B, 3]。扩散噪声由 seed 决定。"""
    gen = torch.Generator(device=dev).manual_seed(seed)
    a = policy.predict_action(obs, generator=gen)["action"]         # (B, Ta, 7)，原始单位
    return (a[:, :, :3].sum(1) * POS_SCALE * 100).cpu().numpy()


def stats(x):
    q = np.percentile(x, [25, 50, 75])
    return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=["runs/libero/names/ep0100.pt", "runs/libero/names_aug/ep0100.pt"])
    ap.add_argument("--objects", default="wine_bottle_1,cream_cheese_1,plate_1")
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)                  # 扩散噪声的种子（参照用 seed + 1）
    ap.add_argument("--out", default="runs/libero/sensitivity_objects.json")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    objects = args.objects.split(",")

    results, cache = {}, {}
    for path in args.ckpts:
        policy, a, cfg, ck = load_policy(path, dev)
        key = (a.n_val_demos, a.split_seed, bool(a.object_names))
        if key not in cache:                                        # 数据集与划分只建一次（与训练时相同）
            segments, instructions, _ = load_segments(cfg)
            kw = dict(segments=segments, instructions=instructions, n_val_demos=a.n_val_demos, seed=a.split_seed,
                      object_names=a.object_names)
            cache[key] = (instructions, {"train": LiberoGoalTokenDataset(cfg, train=True, **kw),
                                         "val": LiberoGoalTokenDataset(cfg, train=False, **kw)})
        instructions, splits = cache[key]
        if "到酒架" not in SHIFTS:                                  # C3 里酒瓶的真实位移（72 维布局：物体 i 的位置在 [9i, 9i+3)）
            train_segs, _ = split_by_demo(load_segments(cfg)[0], a.n_val_demos, a.split_seed)
            SHIFTS["到酒架"] = tuple(rack_shift(instructions, train_segs).tolist())
            print(f"到酒架的平均位移（米）：{np.round(SHIFTS['到酒架'], 3).tolist()}，长度 {np.linalg.norm(SHIFTS['到酒架']) * 100:.1f} 厘米", flush=True)
        k = instructions.index(INSTRUCTION)
        if a.object_names:                                          # 名字向量与 checkpoint 里存的一致
            assert all(torch.equal(splits["train"].name_emb[m].float(), ck["name_embeddings"][m].float()) for m in ("objects", "sites"))
        name = path.split("/")[-2]
        results[name] = {}
        for split, ds in splits.items():
            idx = np.flatnonzero(ds.window_instr == k)
            local = ds.obs_idx[idx, -1] - ds.seg_start[ds.window_seg[idx]]   # 窗口当前帧在片段内的位置
            res = {"noise_ref": [], **{f"{o}|{s}": {"abs": [], "proj": []} for o in objects for s in SHIFTS}}
            for b0 in range(0, len(idx), args.bs):
                obs = default_collate([ds[int(i)]["obs"] for i in idx[b0:b0 + args.bs]])
                obs = {m: v.to(dev) for m, v in obs.items()}
                base = cum_disp(policy, obs, args.seed, dev)
                res["noise_ref"] += np.linalg.norm(cum_disp(policy, obs, args.seed + 1, dev) - base, axis=1).tolist()
                for o in objects:
                    oi = OBJECTS.index(o)
                    for s, v in SHIFTS.items():
                        shifted = dict(obs)
                        shifted["objects"] = obs["objects"].clone()
                        shifted["objects"][:, :, oi, :3] += torch.tensor(v, device=dev, dtype=obs["objects"].dtype)
                        d = cum_disp(policy, shifted, args.seed, dev) - base
                        u = np.array(v) / np.linalg.norm(v)
                        res[f"{o}|{s}"]["abs"] += np.linalg.norm(d, axis=1).tolist()
                        res[f"{o}|{s}"]["proj"] += (d @ u).tolist()
            early = local < START
            results[name][split] = {"n_windows": int(len(idx)), "noise_ref": stats(res["noise_ref"]),
                                    **{kk: {"abs": stats(vv["abs"]), "proj": stats(vv["proj"])}
                                       for kk, vv in res.items() if kk != "noise_ref"}}
            results[name][split + "_start"] = {"n_windows": int(early.sum()),
                                               "noise_ref": stats(np.array(res["noise_ref"])[early]),
                                               **{kk: {"abs": stats(np.array(vv["abs"])[early]), "proj": stats(np.array(vv["proj"])[early])}
                                                  for kk, vv in res.items() if kk != "noise_ref"}}
            print(f"{name} / {split}：{len(idx)} 个窗口，换一组扩散噪声时 |Δ| 中位数 {results[name][split]['noise_ref']['median']:.2f} 厘米", flush=True)

    # ---------------- 表格 ----------------
    fmt = lambda st: f"{st['median']:5.2f}（{st['q25']:.2f}~{st['q75']:.2f}）"
    for split in ("train", "val", "train_start", "val_start"):
        title = {"train": "训练示教", "val": "验证示教", "train_start": f"训练示教，只看片段开头 {START} 步",
                 "val_start": f"验证示教，只看片段开头 {START} 步"}[split]
        n = {m: results[m][split]["n_windows"] for m in results}
        print(f"\n### {title}（{n} 个窗口）：|Δ| 与平移方向投影（厘米，中位数（四分位数））")
        print("| 物体 | 平移 | " + " | ".join(f"{m} |Δ| | {m} 投影" for m in results) + " |")
        print("|---|---|" + "---|---|" * len(results))
        print("| 参照 | 换一组噪声 | " + " | ".join(f"{fmt(results[m][split]['noise_ref'])} | " for m in results) + "|")
        for o in objects:
            for s in SHIFTS:
                print(f"| {o} | {s} | " + " | ".join(f"{fmt(results[m][split][f'{o}|{s}']['abs'])} | "
                                                       f"{fmt(results[m][split][f'{o}|{s}']['proj'])}" for m in results) + " |")
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "shifts": SHIFTS, "pos_scale": POS_SCALE, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"\n已保存 {args.out}")


if __name__ == "__main__":
    main()
