"""敏感性分析（只做前向计算，不跑仿真）：在"打开中层抽屉"的示教观测里只改一个无关物体，看预测的动作变了多少。

    python -u scripts/sensitivity_objects.py                         # 默认 runs/libero/{names,names_aug}/ep0100.pt
    python -u scripts/sensitivity_objects.py --ckpts a.pt b.pt --objects wine_bottle_1,cream_cheese_1,plate_1
    python -u scripts/sensitivity_objects.py --summary_only          # 不重算，从已存的逐窗口数值（.npz）重新出表

检验的猜想："A′ 比基线更依赖酒瓶的位置来定位柜子"（C3 里酒瓶放上酒架后，A′ 选中坏路线的概率高很多）。
  窗口  LiberoGoalTokenDataset 里指令"open the middle drawer of the cabinet"的全部窗口，训练示教与验证示教分开；
        观测与训练时完全相同（token_obs，含名字向量）。另外单独统计"起步窗口"：片段开头 START 步以内
        （C3 的坏路线在策略开始后约 30 步就碰到柜子，路线在起步时就定了）。
  改动  只改 objects 里该物体元素（两帧观测都改）；名字向量、其他 token 都不动。
        平移（所有被测物体）：z +5 / +10 / +20 厘米，x ±10，y ±10，以及"到酒架"——训练示教"put the wine bottle on the rack"
        里酒瓶的平均位移（片段末帧 − 第一帧），即 C3 里酒瓶的真实变化；平移只改位置，朝向不变。
        酒架姿态（只对酒瓶）：位置换成那些示教末帧的平均位置，朝向换成一个代表帧的朝向——先求末帧朝向的平均四元数
        （Markley：Σ q qᵀ 最大特征值的特征向量），再取离平均最近的那条示教的末帧朝向（用真实出现过的朝向，不用平均值本身）。
        酒架朝向（只对酒瓶）：只换朝向，位置不变。
  预测  DDIM 采样；每个批次用同一个随机种子，改动前后的扩散噪声逐位相同（已核对：不改动时两次预测完全相同）。
        取要执行的前 Ta = 8 步动作。
  指标  前 8 步动作的位置分量之和 × OSC 尺度 0.05 米（LIBERO OSC_POSE：动作 1.0 = 5 厘米）= 末端目标的累计位移（厘米）。
        Δ = 改动后 − 改动前：|Δ| 的中位数、四分位数、第 90 / 95 百分位数、|Δ| > TAIL 厘米的窗口比例（看"少数窗口换了路线"）；
        Δ 在物体位移方向上的投影（正 = 动作"跟着物体走"；只换朝向时没有方向，不算）。
  参照  不改动、只换一组扩散噪声（另一个种子）时的 |Δ|：采样本身的随机性。
对照物体：奶酪、盘子（与酒瓶一样和"打开中层抽屉"无关），区分"A′ 对所有无关物体都更敏感"和"只对酒瓶更敏感"。
统计量存到 --out（json），逐窗口的 |Δ| 与投影存到同名的 .npz。
"""
import argparse
import json
import os

import h5py
import numpy as np
import torch
from torch.utils.data import default_collate

from compute_start_regions import mean_quat                         # 同目录：四元数平均（Markley）
from eval_libero import load_policy                                 # 同目录：按 checkpoint 重建策略、载入 EMA 权重
from cerebel.data.libero_goal import LiberoGoalTokenDataset, load_segments, split_by_demo
from cerebel.obs.libero_goal import quat_to_rot6d
from cerebel.envs.libero_goal import OBJECTS

INSTRUCTION = "open the middle drawer of the cabinet"
RACK_INSTRUCTION = "put the wine bottle on the rack"
SHIFTS = {"z+5": (0, 0, 0.05), "z+10": (0, 0, 0.10), "z+20": (0, 0, 0.20),
          "x+10": (0.10, 0, 0), "x-10": (-0.10, 0, 0), "y+10": (0, 0.10, 0), "y-10": (0, -0.10, 0)}
POS_SCALE = 0.05                                                    # OSC 动作 1.0 对应的位移（米），见 CLAUDE.md"移位"
START = 30                                                          # 起步窗口：片段开头 30 步以内
TAIL = 5.6                                                          # |Δ| 超过它（厘米，换一组噪声时的中位数）算"大改变"


def rack_pose(cfg, instructions, train):
    """训练示教"把酒瓶放到酒架上"里酒瓶的平均位移、末帧平均位置、代表朝向（xyzw）及其说明。"""
    k, oi = instructions.index(RACK_INSTRUCTION), OBJECTS.index("wine_bottle_1")
    segs = [s for s in train if s["instr"] == k]
    shift = np.mean([s["obs"][-1, oi * 9: oi * 9 + 3] - s["obs"][0, oi * 9: oi * 9 + 3] for s in segs], axis=0)  # 72 维布局
    with h5py.File(cfg.states_path, "r") as f:
        end = [f[s["task"]][s["demo"]] for s in segs]
        last = [s["start"] + len(s["action"]) - 1 for s in segs]
        pos = np.stack([g["obj_pos"][t, oi] for g, t in zip(end, last)])
        quat = np.stack([g["obj_quat"][t, oi] for g, t in zip(end, last)])
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    qm = mean_quat(quat)
    ang = np.degrees(2 * np.arccos(np.clip(np.abs(quat @ qm), 0, 1)))
    j = int(np.argmin(ang))
    note = (f"代表朝向取自 {segs[j]['demo']} 的末帧，离平均朝向 {ang[j]:.1f}°；{len(segs)} 条示教末帧朝向离平均 "
            f"中位数 {np.median(ang):.1f}°、最大 {ang.max():.1f}°；末帧平均位置 {np.round(pos.mean(0), 3).tolist()}")
    return shift, pos.mean(0), quat[j], note


@torch.no_grad()
def cum_disp(policy, obs, seed, dev):
    """一批观测 → 前 Ta 步动作的末端目标累计位移（厘米），[B, 3]。扩散噪声由 seed 决定。"""
    gen = torch.Generator(device=dev).manual_seed(seed)
    a = policy.predict_action(obs, generator=gen)["action"]         # (B, Ta, 7)，原始单位
    return (a[:, :, :3].sum(1) * POS_SCALE * 100).cpu().numpy()


def stats(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    q = np.percentile(x, [25, 50, 75, 90, 95])
    return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2]), "p90": float(q[3]), "p95": float(q[4]),
            "frac_gt_tail": float(np.mean(x > TAIL))}


def conditions(objects, rack_pos, rack_6d):
    """[(名字, 物体, 改法)]：改法 ("shift", 向量) 或 ("pose", 位置或 None, 6D 或 None)。"""
    out = [(f"{o}|{s}", o, ("shift", np.array(v))) for o in objects for s, v in SHIFTS.items()]
    if "wine_bottle_1" in objects:
        out += [("wine_bottle_1|酒架姿态", "wine_bottle_1", ("pose", rack_pos, rack_6d)),
                ("wine_bottle_1|酒架朝向", "wine_bottle_1", ("pose", None, rack_6d))]
    return out


def apply(obs, oi, how, dev):
    """改一个物体元素：返回新的观测字典与每个窗口的位移方向（米，[B, 3]；只换朝向时为 None）。"""
    x = obs["objects"].clone()
    cur = x[:, -1, oi, :3].cpu().numpy()                            # 当前帧的位置
    if how[0] == "shift":
        x[:, :, oi, :3] += torch.tensor(how[1], device=dev, dtype=x.dtype)
        move = np.broadcast_to(how[1], cur.shape)
    else:
        _, pos, r6 = how
        move = None
        if pos is not None:
            x[:, :, oi, :3] = torch.tensor(pos, device=dev, dtype=x.dtype)
            move = pos - cur
        if r6 is not None:
            x[:, :, oi, 3:9] = torch.tensor(r6, device=dev, dtype=x.dtype)
    out = dict(obs)
    out["objects"] = x
    return out, move


def summarize(raw, conds, model_names):
    """逐窗口数值 → 统计量；打印表格。raw[模型][划分] = {"local", "noise_ref", 条件名: {"abs", "proj"}}。"""
    results = {}
    for m in model_names:
        results[m] = {}
        for split, r in raw[m].items():
            for sub, mask in (("", np.ones(len(r["local"]), bool)), ("_start", np.asarray(r["local"]) < START)):
                results[m][split + sub] = {"n_windows": int(mask.sum()), "noise_ref": stats(np.asarray(r["noise_ref"])[mask]),
                                           **{c: {"abs": stats(np.asarray(r[c]["abs"])[mask]),
                                                  "proj": stats(np.asarray(r[c]["proj"])[mask])} for c in conds}}
    cell = lambda st: "—" if st is None else f"{st['median']:.2f} / {st['p90']:.2f} / {st['p95']:.2f} / {st['frac_gt_tail']:.0%}"
    proj = lambda st: "—" if st is None else f"{st['median']:+.2f}"
    for split in ("train", "val", "train_start", "val_start"):
        title = {"train": "训练示教", "val": "验证示教", "train_start": f"训练示教，只看片段开头 {START} 步",
                 "val_start": f"验证示教，只看片段开头 {START} 步"}[split]
        n = results[model_names[0]][split]["n_windows"]
        print(f"\n### {title}（{n} 个窗口）：|Δ| 的 中位数 / p90 / p95 / 超过 {TAIL} 厘米的比例（厘米），投影中位数")
        print("| 物体 | 改法 | " + " | ".join(f"{m} |Δ| | {m} 投影" for m in model_names) + " |")
        print("|---|---|" + "---|---|" * len(model_names))
        print("| 参照 | 换一组噪声 | " + " | ".join(f"{cell(results[m][split]['noise_ref'])} | " for m in model_names) + "|")
        for c in conds:
            o, s = c.split("|")
            print(f"| {o} | {s} | " + " | ".join(f"{cell(results[m][split][c]['abs'])} | {proj(results[m][split][c]['proj'])}"
                                                   for m in model_names) + " |")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=["runs/libero/names/ep0100.pt", "runs/libero/names_aug/ep0100.pt"])
    ap.add_argument("--objects", default="wine_bottle_1,cream_cheese_1,plate_1")
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)                  # 扩散噪声的种子（参照用 seed + 1）
    ap.add_argument("--out", default="runs/libero/sensitivity_objects.json")
    ap.add_argument("--summary_only", action="store_true")          # 不重算，从 .npz 重新出表
    args = ap.parse_args()
    npz = os.path.splitext(args.out)[0] + ".npz"

    if args.summary_only:                                           # 从已存的逐窗口数值重新出表
        meta = json.load(open(args.out))
        flat = np.load(npz)
        raw = {}
        for key in flat.files:                                      # 模型 / 划分 / 条件 / 量
            m, split, c, q = key.split("/")
            r = raw.setdefault(m, {}).setdefault(split, {})
            if c in ("local", "noise_ref"):
                r[c] = flat[key]
            else:
                r.setdefault(c, {})[q] = flat[key]
        results = summarize(raw, meta["conditions"], meta["models"])
        print(meta.get("rack_note", ""))
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    objects = args.objects.split(",")
    raw, cache, conds, note, model_names = {}, {}, None, "", []
    for path in args.ckpts:
        policy, a, cfg, ck = load_policy(path, dev)
        key = (a.n_val_demos, a.split_seed, bool(a.object_names))
        if key not in cache:                                        # 数据集与划分只建一次（与训练时相同）
            segments, instructions, _ = load_segments(cfg)
            kw = dict(segments=segments, instructions=instructions, n_val_demos=a.n_val_demos, seed=a.split_seed,
                      object_names=a.object_names)
            cache[key] = (instructions, {"train": LiberoGoalTokenDataset(cfg, train=True, **kw),
                                         "val": LiberoGoalTokenDataset(cfg, train=False, **kw)})
            if conds is None:                                       # C3 里酒瓶的真实位移与酒架上的姿态
                train_segs, _ = split_by_demo(segments, a.n_val_demos, a.split_seed)
                shift, rpos, rquat, note = rack_pose(cfg, instructions, train_segs)
                SHIFTS["到酒架"] = tuple(shift.tolist())
                conds = conditions(objects, rpos, quat_to_rot6d(rquat[None])[0])
                print(f"到酒架的平均位移（米）：{np.round(shift, 3).tolist()}，长度 {np.linalg.norm(shift) * 100:.1f} 厘米；{note}", flush=True)
        instructions, splits = cache[key]
        k = instructions.index(INSTRUCTION)
        if a.object_names:                                          # 名字向量与 checkpoint 里存的一致
            assert all(torch.equal(splits["train"].name_emb[m].float(), ck["name_embeddings"][m].float()) for m in ("objects", "sites"))
        name = path.split("/")[-2]
        model_names.append(name)
        raw[name] = {}
        for split, ds in splits.items():
            idx = np.flatnonzero(ds.window_instr == k)
            r = {"local": ds.obs_idx[idx, -1] - ds.seg_start[ds.window_seg[idx]], "noise_ref": [],   # 窗口当前帧在片段内的位置
                 **{c: {"abs": [], "proj": []} for c, _, _ in conds}}
            for b0 in range(0, len(idx), args.bs):
                obs = default_collate([ds[int(i)]["obs"] for i in idx[b0:b0 + args.bs]])
                obs = {m: v.to(dev) for m, v in obs.items()}
                base = cum_disp(policy, obs, args.seed, dev)
                r["noise_ref"] += np.linalg.norm(cum_disp(policy, obs, args.seed + 1, dev) - base, axis=1).tolist()
                for c, o, how in conds:
                    new, move = apply(obs, OBJECTS.index(o), how, dev)
                    d = cum_disp(policy, new, args.seed, dev) - base
                    r[c]["abs"] += np.linalg.norm(d, axis=1).tolist()
                    if move is None:
                        r[c]["proj"] += [np.nan] * len(d)
                    else:
                        u = move / np.linalg.norm(move, axis=1, keepdims=True)
                        r[c]["proj"] += np.sum(d * u, axis=1).tolist()
            raw[name][split] = r
            print(f"{name} / {split}：{len(idx)} 个窗口，换一组扩散噪声时 |Δ| 中位数 {np.median(r['noise_ref']):.2f} 厘米", flush=True)

    names = [c for c, _, _ in conds]
    results = summarize(raw, names, model_names)
    print(note)
    flat = {}
    for m, sp in raw.items():
        for split, r in sp.items():
            flat[f"{m}/{split}/local/-"] = np.asarray(r["local"])
            flat[f"{m}/{split}/noise_ref/-"] = np.asarray(r["noise_ref"])
            for c in names:
                for q in ("abs", "proj"):
                    flat[f"{m}/{split}/{c}/{q}"] = np.asarray(r[c][q])
    np.savez_compressed(npz, **flat)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "models": model_names, "conditions": names, "shifts": SHIFTS, "pos_scale": POS_SCALE,
                   "tail_cm": TAIL, "rack_note": note, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"\n已保存 {args.out} 和 {npz}")


if __name__ == "__main__":
    main()
