"""C3 第二步回合的轨迹归类（只读）：回放里有没有一段轨迹像某条训练指令的示教。

    python -u scripts/traj_classify.py --selftest            # 子序列 DTW 与逐格实现对照、重采样
    python -u scripts/traj_classify.py --validate_only       # 数据检查 + V1~V4（先做；不过就停）
    python -u scripts/traj_classify.py                       # 全部：数据检查、V1~V4、正式分析、敏感性

检验的假设：C3（"put the wine bottle on the rack" → "open the middle drawer of the cabinet"）第二步里，A′ 在酒瓶仍在
酒架上时失败多是"去错位置"，是不是被场景带进了别的训练指令的动作模式。

数据
  回放  run_chain.py 的 C3 hold 1 结果（需要 world 记录），默认 runs/libero/{names,names_aug,names_s1,names_aug_s1}/
        chain_C3_ep0100_n50_s0_report_repo_world/。只取阶段 1 完成、进入阶段 2 的回合，从阶段 2 的策略开始（移位结束的那一步，
        policy2_start）到回合结束（移位是固定动作，不是策略的行为）。末端位置取 traj，两指间距取 world（两指关节位置之差）。
        V4b 另取这些回合的第一步（"把酒瓶放到酒架上"，从第 1 步到完成谓词第一次成立的那一步）。
  示教  训练这 4 个模型所用的示教：load_segments 的 11 条指令片段，按训练时的划分（每个来源任务留 2 条验证示教，种子 42）
        只取训练片段。末端位置、两指位置取 72 维观测的 61–63、70–71。
  柜体坐标系  柜子的根刚体 wooden_cabinet_1_main 每次 reset 都在 x、y 各约 ±1 厘米内随机放置，朝向不变（500 条示教的
        model_file 里四元数全相同），所以末端位置一律减去柜子根刚体的位置。示教：从该示教的 model_file 读。
        回放：用回合的种子与起始状态重建 reset（设施摆放只由种子决定），读 model.body_pos；用 run_chain 记录的中层把手位置
        （route_geom）核对重建是否正确。
特征  每条轨迹是 4 维路径 [x, y, z, w·g]（米；g = 两指间距）。w 让夹爪全开到全合（G_FULL = 0.08 米）相当于 10 厘米的
      位置变化：w = 0.10 / 0.08。按这条路径的累计长度每 STEP（1 厘米）取一个点（含终点）：去掉原地停顿，保留原地合爪。
匹配  子序列 DTW：示教（查询）必须完整匹配，回放（参考）一侧开头和结尾都自由。代价 = 两点的欧氏距离；
      以回放第 j 个点结束的最优对齐的距离 = 路径上代价之和 / 示教的点数（每个对齐点的平均距离，长示教不吃亏）。
      某条指令在回放第 j 个点结束的得分 = 该指令全部示教在 j 结束的距离中最小的 k 个的平均；
      对应的回放区间 = [这 k 条对齐起点的中位数, j]。
接受  每条指令的阈值：示教留一法（每条示教当作回放，与同指令其余示教做同样的子序列匹配，取得分对 j 的最小值），
      取 PCTL（95）分位数。得分低于阈值的 j 连成段，每段取得分最低的 j 作为一个"被接受的匹配"（指令、距离、步数区间）；
      同一条指令的多个匹配只保留互不重叠的（按距离从小到大取）。最近 / 第二近的指令 = 得分对 j 的最小值最小 / 第二小的。
验证（标准事先定好）
  V1 示教留一法：最近指令应接近全对。
  V2 第二步成功的回合：最近指令是"开中抽屉"、且该指令有被接受的匹配，比例 ≥ 90%。
  V3 种子 0 的 A′ 里把上层抽屉拉开 ≥ 12 厘米的回合：被接受的匹配里应有"开上抽屉"，且匹配区间覆盖抽屉第一次拉到
     12 厘米的那一步（这些回合也在待分析的集合里，只作合理性检查，不据此调参）。
  V4 特异性：a. 成功回合里对"开中抽屉"以外的指令有被接受匹配的回合数，逐指令；
             b. 成功完成的第一步（酒瓶放酒架）应只匹配"酒瓶→酒架"，其他指令的误匹配率逐条；
             c. 某条指令的误匹配率 > 10% 就停下，不做正式分析。
正式分析  失败回合逐回合列出全部被接受的匹配；汇总表每格 = 该模型的失败回合中对该指令有被接受匹配的回合数（一个回合可计入多格），
          另有"无任何被接受匹配"。
解读    只有被接受的匹配算证据；"最近但未接受"一律记为证据不足。结论写成下限："至少 X 个回合有可靠证据像某条指令"。
敏感性  阈值分位数 ∈ {95, 99, 留一法最大值}；w ∈ {0, 2×默认} × k ∈ {1, 5}，默认 w 下 k = 1；取点间隔 ∈ {0.5, 2} 厘米
        （其余为默认；每组重新标定阈值）。每组报告 V1~V4 的计数（含 V4 的误匹配数，看灵敏度与特异性的此消彼长）
        与失败回合"被接受的指令集合"变了多少；只报告，不据此改主结果的参数。
输出  --out（默认 runs/libero/traj_classify_C3/）：cabinet_rollouts.json（回放的柜子位置，缓存）、validation.json、
      results.json、report_validation.md、report.md。
"""
import argparse
import collections
import json
import os
import re

import h5py
import numpy as np
import torch

from cerebel.evaluation.failures import episode as c3_episode    # C3 第二步的失败分类（c3_world.py 也用它）
from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import load_segments, split_by_demo
from cerebel.envs.libero import fixture_placement_from_xml

STEP = 0.01                                                         # 取点间隔（米，4 维路径的长度）
K = 5                                                               # 每条指令取最近的 k 条示教
G_FULL = 0.08                                                       # 夹爪全开时的两指间距（米）：两指关节各 0~0.04
W_DEFAULT = 0.10 / G_FULL                                           # 全开到全合 ≈ 10 厘米的位置变化
PCTL = 95                                                           # 接受阈值：示教留一法得分的分位数
CABINET = "wooden_cabinet_1_main"
TARGET = "open the middle drawer of the cabinet"
TOP = "open the top drawer of the cabinet"
FIRST = "put the wine bottle on the rack"
TOP_PULLED = 12.0                                                   # V3：上层抽屉拉开 ≥ 12 厘米的回合（厘米）
FALSE_RATE = 0.10                                                   # V4c：误匹配率上限
V2_RATE = 0.90                                                      # V2：通过的比例下限
RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"
RUNS = ["names", "names_aug", "names_s1", "names_aug_s1"]
RUN_DIR = "runs/libero/{}/chain_C3_ep0100_n50_s0_report_repo_world"
MEM = 4e9                                                           # 每批 GPU 张量（代价、累计、起点）的字节上限
SHORT = {                                                           # 表格里的简称
    "open the middle drawer of the cabinet": "开中抽屉", "put the bowl on the stove": "碗→炉灶",
    "put the wine bottle on top of the cabinet": "酒瓶→柜顶", "open the top drawer of the cabinet": "开上抽屉",
    "put the bowl in the top drawer of the cabinet": "碗→上抽屉", "put the bowl on top of the cabinet": "碗→柜顶",
    "push the plate to the front of the stove": "推盘子", "put the cream cheese in the bowl": "奶酪→碗",
    "turn on the stove": "开炉灶", "put the bowl on the plate": "碗→盘子", "put the wine bottle on the rack": "酒瓶→酒架",
}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------- 特征与匹配
def features(eef, width, cab, w):
    """[T,3] 末端位置、[T] 两指间距、[3] 柜子位置 → [T,4] 路径（柜体坐标系，米）。"""
    return np.concatenate([eef - cab, w * width[:, None]], axis=1)


def resample(X, step):
    """按路径累计长度每 step 取一个点（含终点）→ (点 [n,F], 每个点对应的原始帧号 [n])。

    先去掉长度为 0 的段（原地不动）；原始帧号 = 累计长度第一次达到该点的那一帧。"""
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    kept = np.concatenate([[0], np.where(seg > 1e-12)[0] + 1])
    Xk = X[kept]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Xk, axis=0), axis=1))])
    if s[-1] <= 1e-12:
        return Xk[:1], kept[:1]
    t = np.arange(0.0, s[-1], step)
    if s[-1] - t[-1] > 1e-9:
        t = np.append(t, s[-1])
    Y = np.stack([np.interp(t, s, Xk[:, d]) for d in range(X.shape[1])], axis=1)
    return Y, kept[np.minimum(np.searchsorted(s, t - 1e-12, side="left"), len(s) - 1)]


def subseq_dtw(Q, nq, R, mr):
    """子序列 DTW（GPU，按反对角线向量化）。

    Q [P,n,F] 示教（查询，必须完整匹配，长度 nq [P]）；R [B,m,F] 回放（参考，两端自由，长度 mr [B]）。
    D[i,j] = c(q_i, r_j) + min(D[i-1,j], D[i,j-1], D[i-1,j-1])，第 0 行 D[0,j] = c(q_0, r_j)（可从任意 j 开始）。
    返回 dist [B,P,m] = D[nq-1, j] / nq（以 r_j 结束的最优对齐，每个查询点的平均代价；j ≥ mr 为 inf）、
         start [B,P,m]（该对齐在参考上的起点）。
    """
    B, m = R.shape[0], R.shape[1]
    P, n = Q.shape[0], Q.shape[1]
    F = Q.shape[2]
    C = torch.cdist(Q[None].expand(B, P, n, F).reshape(B * P, n, F), R[:, None].expand(B, P, m, F).reshape(B * P, m, F),
                    compute_mode="donot_use_mm_for_euclid_dist").view(B, P, n, m)
    D = torch.full_like(C, float("inf"))
    S = torch.zeros(B, P, n, m, dtype=torch.int32, device=C.device)
    D[:, :, 0, :] = C[:, :, 0, :]
    S[:, :, 0, :] = torch.arange(m, dtype=torch.int32, device=C.device)
    inf = torch.tensor(float("inf"), device=C.device)
    for s in range(1, n + m - 1):
        i = torch.arange(max(1, s - m + 1), min(n - 1, s) + 1, device=C.device)
        if len(i) == 0:
            continue
        j = s - i
        jl = (j - 1).clamp(min=0)
        ok = (j >= 1)
        up, up_s = D[:, :, i - 1, j], S[:, :, i - 1, j]
        left = torch.where(ok, D[:, :, i, jl], inf)
        diag = torch.where(ok, D[:, :, i - 1, jl], inf)
        v, a = torch.stack([up, left, diag]).min(0)
        st = torch.stack([up_s, S[:, :, i, jl], S[:, :, i - 1, jl]])
        D[:, :, i, j] = C[:, :, i, j] + v
        S[:, :, i, j] = st.gather(0, a[None]).squeeze(0)
    last = (nq - 1).long().view(1, P, 1, 1).expand(B, P, 1, m)
    dist = D.gather(2, last).squeeze(2) / nq.view(1, P, 1).float()
    start = S.gather(2, last).squeeze(2)
    dist = torch.where(torch.arange(m, device=C.device).view(1, 1, m) < mr.view(B, 1, 1), dist, inf)
    return dist, start


def subseq_reference(q, r):
    """逐格实现（只用于自检）→ (dist [m], start [m])。"""
    n, m = len(q), len(r)
    D = np.full((n, m), np.inf)
    S = np.zeros((n, m), int)
    for j in range(m):
        D[0, j], S[0, j] = np.linalg.norm(q[0] - r[j]), j
    for i in range(1, n):
        for j in range(m):
            cands = [(D[i - 1, j], S[i - 1, j])]
            if j >= 1:
                cands += [(D[i, j - 1], S[i, j - 1]), (D[i - 1, j - 1], S[i - 1, j - 1])]
            v, st = min(cands, key=lambda c: c[0])
            D[i, j], S[i, j] = np.linalg.norm(q[i] - r[j]) + v, st
    return D[n - 1] / n, S[n - 1]


def pack(paths):
    """变长路径 → (张量 [P,n_max,F]（末尾重复最后一点）、长度 [P])。"""
    n = max(len(p) for p in paths)
    X = np.stack([np.concatenate([p, np.repeat(p[-1:], n - len(p), axis=0)]) for p in paths])
    return torch.tensor(X, dtype=torch.float32, device=DEV), torch.tensor([len(p) for p in paths], device=DEV)


def profiles(refs, demo_paths, labels, n_instr, ks, self_index=None):
    """每条参考（回放或示教）、每条指令、每个结束点 j 的得分与区间起点。

    refs：参考路径列表；self_index[b] = 参考 b 在示教中的下标（留一法时不计入自己），否则 None。
    返回 {k: [(score [n_instr, m_b], start [n_instr, m_b]) for b]}。"""
    Q, nq = pack(demo_paths)
    lab = torch.tensor(labels, device=DEV)
    out = {k: [None] * len(refs) for k in ks}
    order = np.argsort([len(r) for r in refs])
    b0 = 0
    while b0 < len(order):
        B = 1
        while b0 + B < len(order) and (B + 1) * Q.shape[0] * Q.shape[1] * len(refs[order[b0 + B]]) * 4 * 6 < MEM:
            B += 1
        idx = order[b0:b0 + B]
        R, mr = pack([refs[i] for i in idx])
        dist, start = subseq_dtw(Q, nq, R, mr)                      # [B,P,m]
        if self_index is not None:
            for bb, i in enumerate(idx):
                dist[bb, self_index[i]] = float("inf")
        for k in ks:
            for c in range(n_instr):
                sel = (lab == c).nonzero().squeeze(1)
                v, a = dist[:, sel].topk(k, dim=1, largest=False)   # [B,k,m]
                st = start[:, sel].gather(1, a)
                sc = v.mean(1).cpu().numpy()
                md = st.float().median(1).values.round().long().cpu().numpy()
                for bb, i in enumerate(idx):
                    if out[k][i] is None:
                        out[k][i] = (np.full((n_instr, len(refs[i])), np.inf), np.zeros((n_instr, len(refs[i])), int))
                    out[k][i][0][c] = sc[bb, :len(refs[i])]
                    out[k][i][1][c] = md[bb, :len(refs[i])]
        b0 += B
    return out


def matches(score, start, thr, frames):
    """一条参考的全部被接受的匹配：[(指令, 距离, 起点帧, 终点帧)]；frames = 每个取样点对应的原始帧号。"""
    found = []
    for c in range(score.shape[0]):
        below = score[c] < thr[c]
        runs, j = [], 0
        while j < len(below):
            if below[j]:
                j1 = j
                while j1 + 1 < len(below) and below[j1 + 1]:
                    j1 += 1
                jb = j + int(np.argmin(score[c, j:j1 + 1]))
                runs.append((float(score[c, jb]), int(start[c, jb]), jb))
                j = j1 + 1
            else:
                j += 1
        kept = []
        for d, a, b in sorted(runs):
            if all(b < a2 or a > b2 for _, a2, b2 in kept):
                kept.append((d, a, b))
        found += [(c, d, int(frames[a]), int(frames[b])) for d, a, b in sorted(kept, key=lambda x: x[1])]
    return found


def nearest_two(score):
    best = score.min(axis=1)
    o = np.argsort(best)
    return int(o[0]), float(best[o[0]]), int(o[1]), float(best[o[1]])


# ---------------------------------------------------------------------- 数据
def load_demos():
    """训练片段：[(末端 [T,3], 两指间距 [T], 柜子位置 [3], 指令编号, 来源)]、指令表。"""
    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, 2, 42)                       # 与训练相同的划分（train_libero.py 的默认值）
    cab = {}
    for task in sorted({s["task"] for s in train}):
        with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
            for d in raw["data"]:
                cab[(task, d)] = fixture_placement_from_xml(raw["data"][d].attrs["model_file"], [CABINET])[CABINET][0]
    demos = [(s["obs"][:, 61:64].astype(np.float64), (s["obs"][:, 70] - s["obs"][:, 71]).astype(np.float64),
              cab[(s["task"], s["demo"])], s["instr"], f"{s['task']}/{s['demo']}@{s['start']}") for s in train]
    return demos, instructions


def training_seed(ckpt):
    a = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    return int((a if isinstance(a, dict) else vars(a))["seed"])


def rollout_cabinets(results, cache_path):
    """每个回合（种子, 起始状态）的柜子位置：重建 reset 后读 model.body_pos，并给出此时的中层把手位置（核对用）。"""
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    need = sorted({(e["seed"], e["start"]) for r in results for e in r["episodes"]} - {tuple(json.loads(k)) for k in cache})
    if need:
        from cerebel.envs.libero import LiberoGoalScene, task_id_by_name
        from cerebel.envs.libero.probes import route_geometry
        scene = LiberoGoalScene(task_id_by_name(results[0]["scene_task"]))
        for seed, start in need:
            init = scene.init_states[int(re.fullmatch(r"init_states\[(\d+)\]", start).group(1))]
            scene.reset(init, seed=seed)
            cab = scene.fixture_placement()[CABINET][0]
            handle = route_geometry(scene, "wooden_cabinet_1_middle_level")["handle"]
            cache[json.dumps([seed, start])] = {"cabinet": np.asarray(cab).tolist(), "handle": np.asarray(handle).tolist()}
        scene.close()
        json.dump(cache, open(cache_path, "w"), indent=1)
    return {tuple(json.loads(k)): v for k, v in cache.items()}


def load_rollouts(run_dirs, out):
    """阶段 1 完成的回合：阶段 2（策略开始起）与阶段 1（第 1 步到完成）的末端、两指间距，柜子位置，成败、现有失败类型等。"""
    results = [json.load(open(os.path.join(d, "results.json"))) for d in run_dirs]
    cabs = rollout_cabinets(results, os.path.join(out, "cabinet_rollouts.json"))
    rolls, check = [], []
    for d, r in zip(run_dirs, results):
        assert r["plan"][0][0] == FIRST and r["plan"][1][0] == TARGET, f"{d} 不是 C3"
        model = os.path.basename(os.path.dirname(d.rstrip("/")))
        seed = training_seed(r["ckpt"])
        for e in r["episodes"]:
            x = c3_episode(e)
            if x is None:
                continue
            p0, done1 = e["policy2_start"], e["stages"][0]["steps"]
            traj = {t[0]: t for t in e["traj"]}
            world = {w[0]: w for w in e["world"]}
            s2 = [s for s in sorted(world) if s >= p0]
            s1 = [s for s in sorted(world) if s <= done1]
            c = cabs[(e["seed"], e["start"])]
            check.append(np.linalg.norm(np.array(e["route_geom"]["handle"]) - np.array(c["handle"])))
            top = np.array([-100 * world[s][1] for s in s2])
            rolls.append(dict(model=model, train_seed=seed, ep=e["episode"], success=bool(x["success"]), kind=x["kind"],
                              high=bool(x["high"]), top_max=x["top_max"], cab=np.array(c["cabinet"]),
                              eef=np.array([traj[s][3:6] for s in s2]), width=np.array([world[s][5] - world[s][6] for s in s2]),
                              steps=np.array(s2) - p0, top_cross=int(np.argmax(top >= TOP_PULLED)) if (top >= TOP_PULLED).any() else None,
                              eef1=np.array([traj[s][3:6] for s in s1]), width1=np.array([world[s][5] - world[s][6] for s in s1]),
                              steps1=np.array(s1)))
    cab_all = np.array([v["cabinet"] for v in cabs.values()])
    info = dict(handle_check_max_mm=float(np.max(check) * 1000), n_rollouts=len(rolls),
                cabinet_range_mm=((cab_all.max(0) - cab_all.min(0)) * 1000).round(1).tolist())
    return rolls, info


# ---------------------------------------------------------------------- 一组参数下的全部计算
def run_setting(demos, rolls, n_instr, w, step, ks):
    """一组 (w, 取点间隔) 下的匹配得分：{k: dict(conf, own, lens, roll=[(score, start, 步数)], roll1=...)}。

    own[c] = 指令 c 的每条示教留一法时对本指令的得分（对 j 取最小），阈值由它的分位数给出（thresholds）。"""
    labels = np.array([d[3] for d in demos])
    dp = [resample(features(e, g, c, w), step)[0] for e, g, c, _, _ in demos]
    prof_d = profiles(dp, dp, labels, n_instr, ks, self_index=list(range(len(dp))))
    rs = [resample(features(r["eef"], r["width"], r["cab"], w), step) for r in rolls]
    prof_r = profiles([p for p, _ in rs], dp, labels, n_instr, ks)
    rs1 = [resample(features(r["eef1"], r["width1"], r["cab"], w), step) for r in rolls]
    prof_r1 = profiles([p for p, _ in rs1], dp, labels, n_instr, ks)
    out = {}
    for k in ks:
        conf = np.zeros((n_instr, n_instr), int)
        own = collections.defaultdict(list)
        for i, (sc, _) in enumerate(prof_d[k]):
            best = sc.min(axis=1)
            conf[labels[i], int(np.argmin(best))] += 1
            own[labels[i]].append(best[labels[i]])
        out[k] = dict(conf=conf, own=own, lens=[len(p) for p in dp],
                      roll=[(sc, st, rolls[i]["steps"][fr]) for i, ((sc, st), (_, fr)) in enumerate(zip(prof_r[k], rs))],
                      roll1=[(sc, st, rolls[i]["steps1"][fr]) for i, ((sc, st), (_, fr)) in enumerate(zip(prof_r1[k], rs1))])
    return out


def thresholds(own, pct, n_instr):
    """每条指令的接受阈值：示教留一法得分的 pct 分位数；pct = "max" 时取最大值。"""
    return np.array([max(own[c]) if pct == "max" else np.percentile(own[c], pct) for c in range(n_instr)])


def summarize(prof, thr):
    """每条参考：最近、第二近、全部被接受的匹配。"""
    out = []
    for sc, st, frames in prof:
        c1, d1, c2, d2 = nearest_two(sc)
        out.append(dict(nearest=c1, d1=d1, second=c2, d2=d2, accepted=matches(sc, st, thr, frames)))
    return out


def accepted_set(s):
    return {c for c, *_ in s["accepted"]}


def checks(rolls, S, S1, i_target, i_top, i_first):
    """V2、V3、V4 的计数（主结果与敏感性共用）。"""
    succ = [s for r, s in zip(rolls, S) if r["success"]]
    v3 = [(r, s) for r, s in zip(rolls, S) if r["model"] == "names_aug" and r["top_max"] >= TOP_PULLED]
    return dict(
        v2=sum(s["nearest"] == i_target and i_target in accepted_set(s) for s in succ), n_succ=len(succ),
        v3_nearest=sum(s["nearest"] == i_top for r, s in v3), v3_accepted=sum(i_top in accepted_set(s) for r, s in v3),
        v3_cover=sum(any(c == i_top and a <= r["steps"][r["top_cross"]] <= b for c, d, a, b in s["accepted"]) for r, s in v3),
        n_v3=len(v3),
        v4a=sum(bool(accepted_set(s) - {i_target}) for s in succ),                    # 对其他指令有被接受匹配的成功回合
        v4a_matches=sum(len(accepted_set(s) - {i_target}) for s in succ),             # （回合 × 指令）误匹配数
        v4b=sum(bool(accepted_set(s) - {i_first}) for s in S1), n_s1=len(S1),
        v4b_matches=sum(len(accepted_set(s) - {i_first}) for s in S1))


# ---------------------------------------------------------------------- 汇报
def md_confusion(conf, instructions):
    lines = ["| 示教 \\ 归到 | " + " | ".join(f"#{c}" for c in range(len(instructions))) + " | 正确 |",
             "|---|" + "---|" * (len(instructions) + 1)]
    for a in range(len(instructions)):
        lines.append(f"| #{a} {SHORT[instructions[a]]} | " + " | ".join(str(v) if v else "·" for v in conf[a])
                     + f" | {conf[a, a]}/{conf[a].sum()} |")
    return "\n".join(lines)


def fmt_matches(acc, instructions):
    return "；".join(f"#{c} {SHORT[instructions[c]]} {d * 100:.2f} [{a}–{b}]" for c, d, a, b in acc) or "—"


def selftest():
    rng = np.random.default_rng(0)
    for _ in range(20):
        P, B, n, m = 3, 2, rng.integers(2, 7), rng.integers(3, 10)
        q = rng.normal(size=(P, n, 4))
        r = rng.normal(size=(B, m, 4))
        nq = rng.integers(1, n + 1, size=P)
        mr = np.array([m, rng.integers(1, m + 1)])
        dist, start = subseq_dtw(torch.tensor(q, dtype=torch.float32, device=DEV), torch.tensor(nq, device=DEV),
                                 torch.tensor(r, dtype=torch.float32, device=DEV), torch.tensor(mr, device=DEV))
        for b in range(B):
            for p in range(P):
                d_ref, s_ref = subseq_reference(q[p, :nq[p]], r[b, :mr[b]])
                assert np.allclose(dist[b, p, :mr[b]].cpu().numpy(), d_ref, atol=1e-4), (dist[b, p], d_ref)
                fin = np.isfinite(d_ref)
                assert (start[b, p, :mr[b]].cpu().numpy()[fin] == s_ref[fin]).all()
                assert torch.isinf(dist[b, p, mr[b]:]).all()
    q = rng.normal(size=(6, 4))
    r = np.concatenate([rng.normal(size=(5, 4)) + 9, q, rng.normal(size=(4, 4)) - 9])   # 无关前缀 + 查询 + 无关后缀
    dist, start = subseq_dtw(torch.tensor(q[None], dtype=torch.float32, device=DEV), torch.tensor([6], device=DEV),
                             torch.tensor(r[None], dtype=torch.float32, device=DEV), torch.tensor([15], device=DEV))
    j = int(dist[0, 0].argmin())
    assert dist[0, 0, j] < 1e-5 and j == 10 and int(start[0, 0, j]) == 5      # 两端自由：找到第 5~10 个点
    X = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0.025, 0, 0, 0], [0.025, 0, 0, 0], [0.025, 0, 0, 0.01]])
    Y, fr = resample(X, 0.01)                                       # 停顿去掉，原地合爪保留；路径长 3.5 厘米
    assert np.allclose(Y[:, 0], [0, 0.01, 0.02, 0.025, 0.025]) and np.allclose(Y[:, 3], [0, 0, 0, 0.005, 0.01])
    assert list(fr) == [0, 2, 2, 4, 4], fr
    print("自检通过：GPU 子序列 DTW 与逐格实现一致（距离、起点、长度掩码），两端自由；按弧长取点去停顿、保留原地合爪、对应原始帧")


def v3_status(ck):
    if ck["v3_cover"] == ck["n_v3"]:
        return "通过"
    return (f"部分通过（最近 {ck['v3_nearest']}/{ck['n_v3']}，被接受 {ck['v3_accepted']}/{ck['n_v3']}，"
            f"区间覆盖拉到 {TOP_PULLED:.0f} 厘米那一步 {ck['v3_cover']}/{ck['n_v3']}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[RUN_DIR.format(m) for m in RUNS])
    ap.add_argument("--out", default="runs/libero/traj_classify_C3")
    ap.add_argument("--validate_only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    os.makedirs(args.out, exist_ok=True)
    rep = []
    say = lambda s="": (print(s, flush=True), rep.append(s))
    name = lambda c: f"#{c} {SHORT[instructions[c]]}"

    demos, instructions = load_demos()
    n_instr = len(instructions)
    labels = np.array([d[3] for d in demos])
    i_target, i_top, i_first = instructions.index(TARGET), instructions.index(TOP), instructions.index(FIRST)
    rolls, info = load_rollouts(args.runs, args.out)
    say("## 数据检查")
    say(f"- 示教：训练片段 {len(demos)} 个，每条指令 {sorted(collections.Counter(labels.tolist()).values())[0]} 个")
    say(f"- 回放：{info['n_rollouts']} 个进入阶段 2 的回合；柜子根刚体位置的极差（毫米）{info['cabinet_range_mm']}；"
        f"重建 reset 得到的中层把手与 run_chain 记录的相差最多 {info['handle_check_max_mm']:.3f} 毫米")
    say(f"- 参数：取点间隔 {STEP * 100:.1f} 厘米，w = {W_DEFAULT:.3f}，k = {K}，接受阈值 = 示教留一法的 {PCTL} 分位数")

    base = run_setting(demos, rolls, n_instr, W_DEFAULT, STEP, (1, K))
    res = base[K]
    thr = thresholds(res["own"], PCTL, n_instr)
    S, S1 = summarize(res["roll"], thr), summarize(res["roll1"], thr)
    ck = checks(rolls, S, S1, i_target, i_top, i_first)
    lens = np.array(res["lens"])
    say(f"- 示教取点后长度 {lens.min()}~{lens.max()}（中位 {int(np.median(lens))}）")

    # ---- V1
    conf = res["conf"]
    say("\n## V1 示教留一法（子序列匹配；行 = 示教的指令，列 = 最近的指令）")
    for c, t in enumerate(instructions):
        say(f"- {name(c)}：{t}；阈值 {thr[c] * 100:.2f} 厘米")
    say(md_confusion(conf, instructions))
    say(f"总正确 {np.trace(conf)}/{conf.sum()}")

    # ---- V2
    succ = [(r, s) for r, s in zip(rolls, S) if r["success"]]
    ok = lambda s: s["nearest"] == i_target and i_target in accepted_set(s)
    v2_pass = ck["v2"] >= V2_RATE * ck["n_succ"]
    say(f"\n## V2 第二步成功的回合：最近是 #{i_target} 且有被接受的 #{i_target} 匹配 {ck['v2']}/{ck['n_succ']} = "
        f"{ck['v2'] / ck['n_succ']:.1%}（标准 ≥ {V2_RATE:.0%}：{'通过' if v2_pass else '不通过'}）")
    for m in RUNS:
        g = [s for r, s in succ if r["model"] == m]
        say(f"- {m}：{sum(ok(s) for s in g)}/{len(g)}")
    for r, s in succ:
        if not ok(s):
            say(f"  例外 {r['model']} ep {r['ep']}：最近 #{s['nearest']} {s['d1'] * 100:.2f}（阈值 {thr[s['nearest']] * 100:.2f}），"
                f"第二近 #{s['second']} {s['d2'] * 100:.2f}；被接受 {fmt_matches(s['accepted'], instructions)}")

    # ---- V3
    say(f"\n## V3 种子 0 的 A′ 里上层抽屉拉开 ≥ {TOP_PULLED:.0f} 厘米的回合：{v3_status(ck)}；只作合理性检查")
    for r, s in zip(rolls, S):
        if r["model"] == "names_aug" and r["top_max"] >= TOP_PULLED:
            say(f"- ep {r['ep']}（第 {r['steps'][r['top_cross']]} 步拉到 {TOP_PULLED:.0f} 厘米，最大 {r['top_max']:.1f}）：最近 #{s['nearest']} "
                f"{s['d1'] * 100:.2f}，第二近 #{s['second']} {s['d2'] * 100:.2f}；被接受 {fmt_matches(s['accepted'], instructions)}")

    # ---- V4
    say(f"\n## V4a 成功回合（{ck['n_succ']} 个）里对其他指令有被接受匹配的回合数")
    cnt = collections.Counter(c for r, s in succ for c in accepted_set(s))
    worst = []
    for c in range(n_instr):
        if c != i_target:
            say(f"- {name(c)}：{cnt[c]}/{ck['n_succ']} = {cnt[c] / ck['n_succ']:.1%}")
            worst.append((cnt[c] / ck["n_succ"], f"V4a #{c}"))
    say(f"\n## V4b 成功完成的第一步（酒瓶放酒架，{ck['n_s1']} 个，4 个模型）")
    say(f"- 最近是 #{i_first}：{sum(s['nearest'] == i_first for s in S1)}/{ck['n_s1']}；有被接受的 #{i_first} 匹配："
        f"{sum(i_first in accepted_set(s) for s in S1)}/{ck['n_s1']}")
    cnt1 = collections.Counter(c for s in S1 for c in accepted_set(s))
    for c in range(n_instr):
        if c != i_first:
            say(f"- {name(c)}：{cnt1[c]}/{ck['n_s1']} = {cnt1[c] / ck['n_s1']:.1%}")
            worst.append((cnt1[c] / ck["n_s1"], f"V4b #{c}"))
    bad = [t for v, t in worst if v > FALSE_RATE]
    say(f"\n## V4c 误匹配率 > {FALSE_RATE:.0%} 的：{bad or '无'}")
    passed = v2_pass and not bad
    json.dump(dict(params=dict(step=STEP, w=W_DEFAULT, k=K, pctl=PCTL), info=info, instructions=instructions,
                   confusion=conf.tolist(), thresholds=thr.tolist(), checks=ck, v3_status=v3_status(ck),
                   v4a={instructions[c]: cnt[c] for c in range(n_instr)}, v4b={instructions[c]: cnt1[c] for c in range(n_instr)},
                   v4c_bad=bad, passed=passed),
              open(os.path.join(args.out, "validation.json"), "w"), indent=1)
    open(os.path.join(args.out, "report_validation.md"), "w").write("\n".join(rep) + "\n")
    if args.validate_only or not passed:
        if not passed:
            say("\n验证没有通过，停在这里，不做正式分析。")
        return

    # ---- 正式分析
    fails = [(r, s) for r, s in zip(rolls, S) if not r["success"]]
    say("\n## 失败回合（逐回合；被接受的匹配：指令 距离（厘米）[阶段 2 的步数区间]；只有被接受的匹配算证据）")
    say("| 模型 | 种子 | 回合 | 现有失败类型 | 酒瓶 | 最近 | 距离 | 第二近 | 距离 | 被接受的匹配 |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for r, s in fails:
        say(f"| {r['model']} | {r['train_seed']} | {r['ep']} | {r['kind']} | {'架上' if r['high'] else '桌上'} "
            f"| {name(s['nearest'])} | {s['d1'] * 100:.2f} | {name(s['second'])} | {s['d2'] * 100:.2f} "
            f"| {fmt_matches(s['accepted'], instructions)} |")
    say("\n## 汇总：失败回合中对该指令有被接受匹配的回合数（一个回合可计入多格）")
    say("| 模型 | 失败 | " + " | ".join(name(c) for c in range(n_instr)) + " | 无被接受匹配 |")
    say("|---|---|" + "---|" * (n_instr + 1))
    for m in RUNS:
        g = [s for r, s in fails if r["model"] == m]
        cm = collections.Counter(c for s in g for c in accepted_set(s))
        say(f"| {m} | {len(g)} | " + " | ".join(str(cm[c]) if cm[c] else "·" for c in range(n_instr))
            + f" | {sum(not s['accepted'] for s in g)} |")
    say("\n## 下限（只数被接受的匹配）")
    for m in RUNS:
        g = [s for r, s in fails if r["model"] == m]
        other = [s for s in g if accepted_set(s) - {i_target}]
        by = collections.Counter(c for s in other for c in accepted_set(s) - {i_target})
        say(f"- {m}：{len(g)} 个失败回合中，至少 {len(other)} 个有可靠证据像另一条指令"
            + (f"（{'，'.join(f'{name(c)} {v}' for c, v in sorted(by.items()))}）" if by else "")
            + f"；{sum(i_target in accepted_set(s) for s in g)} 个有被接受的 #{i_target} 匹配；{sum(not s['accepted'] for s in g)} 个证据不足")

    # ---- 敏感性
    say("\n## 敏感性（只报告，主结果仍用 w = 1.250、k = 5、取点 1 厘米、95 分位）")
    say("V2 = 成功回合通过数；V3 = 被接受 / 区间覆盖；V4a = 成功回合里对其他指令有被接受匹配的回合数（回合 × 指令数）；"
        "V4b = 第一步对酒瓶→酒架以外的指令有被接受匹配的回合数（回合 × 指令数）；变 = 失败回合中被接受的指令集合与主结果不同的回合数")
    main_sets = [accepted_set(s) for r, s in fails]
    sens = {}

    def report(tag, r_k, thr_x):
        Sx, S1x = summarize(r_k["roll"], thr_x), summarize(r_k["roll1"], thr_x)
        cx = checks(rolls, Sx, S1x, i_target, i_top, i_first)
        sets = [accepted_set(s) for r, s in zip(rolls, Sx) if not r["success"]]
        changed = [(r["model"], r["ep"], sorted(a), sorted(b)) for (r, _), a, b in zip(fails, main_sets, sets) if a != b]
        n_other = sum(bool(b - {i_target}) for b in sets)
        sens[tag] = dict(v1=int(np.trace(r_k["conf"])), checks=cx, changed=len(changed), fails_other=n_other,
                         detail=[[m, ep, a, b] for m, ep, a, b in changed])
        say(f"- {tag}：V1 {np.trace(r_k['conf'])}/{r_k['conf'].sum()}，V2 {cx['v2']}/{cx['n_succ']}，"
            f"V3 {cx['v3_accepted']}/{cx['v3_cover']}，V4a {cx['v4a']}（{cx['v4a_matches']}），V4b {cx['v4b']}（{cx['v4b_matches']}），"
            f"失败回合里有其他指令被接受匹配的 {n_other}/{len(fails)}，变 {len(changed)}")
        for m, ep, a, b in changed:
            say(f"    {m} ep {ep}：{[SHORT[instructions[c]] for c in a]} → {[SHORT[instructions[c]] for c in b]}")

    for pct in (PCTL, 99, "max"):
        report(f"阈值 = {pct}{' 分位' if pct != 'max' else '（留一法最大值）'}", res, thresholds(res["own"], pct, n_instr))
    report("k = 1", base[1], thresholds(base[1]["own"], PCTL, n_instr))
    for w in (0.0, 2 * W_DEFAULT):
        rw = run_setting(demos, rolls, n_instr, w, STEP, (1, K))
        for k in (1, K):
            report(f"w = {w:.3f}，k = {k}", rw[k], thresholds(rw[k]["own"], PCTL, n_instr))
    for step in (0.005, 0.02):
        rs_ = run_setting(demos, rolls, n_instr, W_DEFAULT, step, (K,))[K]
        report(f"取点 {step * 100:.1f} 厘米", rs_, thresholds(rs_["own"], PCTL, n_instr))

    json.dump(dict(params=dict(step=STEP, w=W_DEFAULT, k=K, pctl=PCTL), instructions=instructions, thresholds=thr.tolist(),
                   checks=ck, rollouts=[dict(model=r["model"], train_seed=r["train_seed"], ep=r["ep"], success=r["success"],
                                             kind=r["kind"], high=r["high"], **s) for r, s in zip(rolls, S)],
                   stage1=[dict(model=r["model"], ep=r["ep"], **s) for r, s in zip(rolls, S1)], sensitivity=sens),
              open(os.path.join(args.out, "results.json"), "w"), indent=1)
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
