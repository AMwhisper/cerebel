"""示教生成 v2 · E1 的判定与汇总：D5 工程验收（保持率、原位非劣、四级判定）、配对聚类自助法、S_irr 汇总、两个 2×2、
暂停扩量规则的表、按扇区与 d_sup 的分层。只用 numpy 与标准库，不读文件（输入是 results.json 里的回合字典）。

    python -m cerebel.evaluation.d5          # 自检（合成数据）

定义见 docs/demogen/eval.md"E1 正式评估的设计"。要点：
  R_paired = N11 / N_b（真实挪动 5 厘米的有效配对，基线 = 同回合种子的原位回合）；每条指令（#1、#7、#2）× 每个种子 ≥ 0.8；
           N_b = 0 记为不可估。用分数精确比较（恰在 0.8 上算达标）。
  原位非劣 Δ = 扩展配置的成功率 − 原始配置的成功率（C3−C1、C4−C2、C6−C5，同一训练种子配对）。四项：11 条等权平均（界限 4 个百分点）、
           #1、#7、#2 各自（界限 10 个百分点）。每个种子的点估计 ≥ −界限算达标（分数精确比较，恰在边界上也算）。
           合并 = 三个种子 Δ 的等权平均；配对聚类自助法 10,000 次的 2.5% 分位（numpy.percentile 的默认线性插值，用分数精确算）
           必须严格 > −界限。
  自助法：按指令分层，每条指令内对起点簇（follow.cluster_key：官方初始状态的编号，#4 是 demo@split_frame 起点的原文）有放回重抽，
           簇内保留全部回合；所有模型、种子、配置共用同一套重抽索引。随机流 numpy.random.default_rng([2026, 5, 100, 1])，
           每次重抽按指令编号从小到大、对每条指令排好序的簇全集调用一次 integers(0, n, n)。
  四级判定：① 不通过（有明确未达，并列出缺失项）> ② 不可判定（没有已知未达，但有 N_b = 0 的格）> ③ 未证实（点估计全部满足，
           但有非劣合并下界没过）> ④ 通过。合取直接判，不做多重比较校正。
  S_irr 汇总：模型 × 指令 × 无关物体的有效配对均值 → 物体之间等权平均（物体集合固定，有一格缺就整格缺）→ 三个种子的中位数
           （有一个种子缺就记为缺）。
"""
import math
from fractions import Fraction

import numpy as np

from cerebel.evaluation.follow import cluster_key

BOOT_KEY = (2026, 5, 100, 1)                                        # D5 非劣的自助法随机流（阶段号 5，见 eval.md）
BOOT_KEY_DESC = (2026, 5, 100, 2)                                   # 其他描述性区间
BOOT_B = 10000
Q_LOW = Fraction(25, 1000)                                          # 2.5% 分位
R_MIN = Fraction(4, 5)                                              # R_paired 的门槛
INSTR_ALL = tuple(range(11))
INSTR_D5 = (1, 7, 2)
BOUNDS = {"mean11": Fraction(4, 100), 1: Fraction(10, 100), 7: Fraction(10, 100), 2: Fraction(10, 100)}   # 非劣界限
EXT_PAIRS = {"C3": "C1", "C4": "C2", "C6": "C5"}                    # 扩展配置 → 原始配置
G_SWITCH = 0.3                                                      # 暂停扩量规则的 G_rel 阈值
G_MIN_PAIRS = 80                                                    # G_rel 有效配对 < 80 → 该格不可判定
R2_MET = {1: False, 7: True, 2: True}                               # 最终训练分布的逐轴 R² 是否达到门槛（#1 的 X 没达到）
GRID_OBJ = {"C1": (0, 0), "C3": (1, 0), "C2": (0, 1), "C4": (1, 1)}   # 2×2 之一：(示教扩展, 物体增强)，EefTarget
GRID_REP = {"C5": (0, 0), "C6": (1, 0), "C2": (0, 1), "C4": (1, 1)}   # 2×2 之二：(示教扩展, 表示 0 增量 / 1 EefTarget)，物体增强开


# ======================================================================
# 簇与配对聚类自助法
# ======================================================================
def cluster_table(eps):
    """一个模型、一条指令的回合 {回合种子: 回合} → {簇: [成功数, 回合数]}。"""
    t = {}
    for e in eps.values():
        c = t.setdefault(cluster_key(e), [0, 0])
        c[0] += bool(e["success"])
        c[1] += 1
    return t


def sort_clusters(keys):
    return sorted(keys, key=lambda c: (isinstance(c, str), c))


def universe(tables):
    """多个模型的 {k: {簇: [成功, 回合数]}} → {k: 排好序的簇列表}。所有模型的簇集合与每簇的回合数必须相同（同一批回合种子）。"""
    out = {}
    for k in sorted({k for t in tables for k in t}):
        ref = tables[0].get(k)
        if ref is None:
            raise ValueError(f"指令 #{k}：有模型缺这条指令")
        shape = {c: v[1] for c, v in ref.items()}
        for t in tables[1:]:
            if k not in t or {c: v[1] for c, v in t[k].items()} != shape:
                raise ValueError(f"指令 #{k}：各模型的起点簇或每簇回合数不同")
        out[k] = sort_clusters(shape)
    return out


def boot_draws(univ, b=BOOT_B, key=BOOT_KEY):
    """配对聚类自助法的重抽索引：{k: (b, n_k) 的整数数组}。随机流见模块说明；所有模型共用这一份。"""
    rng = np.random.default_rng(list(key))
    ks = sorted(univ)
    out = {k: np.empty((b, len(univ[k])), dtype=np.int64) for k in ks}
    for i in range(b):
        for k in ks:
            n = len(univ[k])
            out[k][i] = rng.integers(0, n, n)
    return out


def boot_counts(table, clusters, idx):
    """一个模型、一条指令：每次重抽的 (成功数之和, 回合数之和)，两个整数数组。"""
    s = np.array([table[c][0] for c in clusters], dtype=np.int64)
    n = np.array([table[c][1] for c in clusters], dtype=np.int64)
    return s[idx].sum(1), n[idx].sum(1)


def percentile_exact(vals, q):
    """numpy.percentile 默认（线性插值）在分数上的精确版：vals 是 Fraction 列表，q 是 Fraction（0~1）。"""
    v = sorted(vals)
    h = (len(v) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


# ======================================================================
# D5：保持率、原位非劣、四级判定
# ======================================================================
def r_paired_cell(base, pert):
    """一格（一个模型、一条指令）的保持率：base = 原位回合，pert = 真实挪动的回合（{回合种子: 回合}，pert 只含有效回合）。
    真实成功率不按闭合事件筛选。→ {N, N_b, N_p, N_11, 四格表, R_paired（Fraction 或 None = 不可估）, R_rel, S_pert, ok}。"""
    seeds = sorted(pert)
    lost = [s for s in seeds if s not in base]
    if lost:
        raise ValueError(f"真实挪动的回合种子不在原位回合里（漏配）：{lost[:10]}")
    n11 = sum(bool(base[s]["success"]) and bool(pert[s]["success"]) for s in seeds)
    n10 = sum(bool(base[s]["success"]) and not pert[s]["success"] for s in seeds)
    n01 = sum(not base[s]["success"] and bool(pert[s]["success"]) for s in seeds)
    n00 = len(seeds) - n11 - n10 - n01
    nb, np_ = n11 + n10, n11 + n01
    r = Fraction(n11, nb) if nb else None
    return {"N": len(seeds), "N_b": nb, "N_p": np_, "N_11": n11, "table": [[n11, n10], [n01, n00]],
            "R_paired": r, "R_rel": Fraction(np_, nb) if nb else None, "S_pert": Fraction(np_, len(seeds)) if seeds else None,
            "ok": None if r is None else r >= R_MIN}


def rate(table):
    """{簇: [成功, 回合数]} → 成功率（Fraction）。"""
    return Fraction(sum(v[0] for v in table.values()), sum(v[1] for v in table.values()))


def noninferiority(ext, orig, univ, draws, seeds=(0, 1, 2)):
    """一个扩展配置对它的原始配置：ext / orig = {种子: {k: 簇表}}（11 条指令的原位回合）。
    → {项: {"per_seed": {种子: Δ}, "pooled": Δ, "lb": 下界, "lb_float": numpy.percentile 的浮点下界, "bound", "seed_ok", "lb_ok"}}，
    Δ、下界都是 Fraction；四项 = mean11、1、7、2。"""
    items = ("mean11",) + INSTR_D5
    point = {it: {} for it in items}
    for s in seeds:
        d = {k: rate(ext[s][k]) - rate(orig[s][k]) for k in INSTR_ALL}
        point["mean11"][s] = sum(d.values()) / len(INSTR_ALL)
        for k in INSTR_D5:
            point[k][s] = d[k]
    b = len(next(iter(draws.values())))
    boot = {it: [Fraction(0)] * b for it in items}
    for s in seeds:
        dk = {}
        for k in INSTR_ALL:
            se, ne = boot_counts(ext[s][k], univ[k], draws[k])
            so, no = boot_counts(orig[s][k], univ[k], draws[k])
            dk[k] = [Fraction(int(a), int(c)) - Fraction(int(x), int(y)) for a, c, x, y in zip(se, ne, so, no)]
        for i in range(b):
            boot["mean11"][i] += sum(dk[k][i] for k in INSTR_ALL) / len(INSTR_ALL) / len(seeds)
            for k in INSTR_D5:
                boot[k][i] += dk[k][i] / len(seeds)
    out = {}
    for it in items:
        bound = BOUNDS[it]
        pooled = sum(point[it].values()) / len(seeds)
        lb = percentile_exact(boot[it], Q_LOW)
        out[it] = {"per_seed": point[it], "pooled": pooled, "lb": lb,
                   "lb_float": float(np.percentile(np.array([float(x) for x in boot[it]]), 2.5)), "bound": bound,
                   "seed_ok": {s: v >= -bound for s, v in point[it].items()}, "lb_ok": lb > -bound}
    return out


def d5_verdict(rcells, noninf):
    """四级判定。rcells = {(k, 种子): r_paired_cell 的结果}，noninf = noninferiority 的结果。
    → {"level": 1~4, "name", "fails", "undecidable", "lb_fail"}（逐项列出）。"""
    fails, undecidable, lb_fail = [], [], []
    for (k, s), c in sorted(rcells.items()):
        if c["R_paired"] is None:
            undecidable.append(f"R_paired #{k} 种子 {s}：N_b = 0，不可估")
        elif not c["ok"]:
            fails.append(f"R_paired #{k} 种子 {s} = {c['N_11']}/{c['N_b']} < 0.8")
    for it, v in noninf.items():
        for s, ok in v["seed_ok"].items():
            if not ok:
                fails.append(f"非劣 {it} 种子 {s}：Δ = {float(v['per_seed'][s]):+.4f} < −{float(v['bound']):.2f}")
        if not v["lb_ok"]:
            lb_fail.append(f"非劣 {it} 合并下界 {float(v['lb']):+.4f} 不严格大于 −{float(v['bound']):.2f}")
    if fails:
        level, name = 1, "不通过"
    elif undecidable:
        level, name = 2, "不可判定"
    elif lb_fail:
        level, name = 3, "未证实"
    else:
        level, name = 4, "通过"
    return {"level": level, "name": name, "fails": fails, "undecidable": undecidable, "lb_fail": lb_fail}


# ======================================================================
# G_rel 诊断：S_irr 汇总、2×2、暂停扩量规则
# ======================================================================
def s_irr_summary(cells, objects, seeds=(0, 1, 2)):
    """cells = {(种子, 物体): 有效配对均值或 None（缺）}，objects = 这条指令的无关物体（固定集合）。
    → {"per_seed": {种子: 物体间等权平均或 None}, "median": 三种子中位数或 None, "missing": [说明]}。"""
    per_seed, missing = {}, []
    for s in seeds:
        v = [cells.get((s, o)) for o in objects]
        gone = [o for o, x in zip(objects, v) if x is None]
        if gone:
            missing.append(f"种子 {s} 缺 {gone}")
            per_seed[s] = None
        else:
            per_seed[s] = float(np.mean(v))
    have = [per_seed[s] for s in seeds]
    return {"per_seed": per_seed, "median": None if any(x is None for x in have) else float(np.median(have)), "missing": missing}


def effects_2x2(metric, grid, seeds=(0, 1, 2)):
    """metric = {(配置, 种子): 值或 None}，grid = {配置: (a, b)}。逐种子的简单效应与交互，再取三种子中位数（有缺就不取）。
    简单效应：a_at_b0 = m10 − m00、a_at_b1 = m11 − m01、b_at_a0 = m01 − m00、b_at_a1 = m11 − m10；交互 = m11 − m10 − m01 + m00。"""
    cfg = {v: c for c, v in grid.items()}
    names = ("a_at_b0", "a_at_b1", "b_at_a0", "b_at_a1", "interaction")
    per_seed = {}
    for s in seeds:
        m = {ab: metric.get((cfg[ab], s)) for ab in cfg}
        if any(v is None for v in m.values()):
            per_seed[s] = None
            continue
        per_seed[s] = dict(zip(names, (m[1, 0] - m[0, 0], m[1, 1] - m[0, 1], m[0, 1] - m[0, 0], m[1, 1] - m[1, 0],
                                       m[1, 1] - m[1, 0] - m[0, 1] + m[0, 0])))
    med = None if any(v is None for v in per_seed.values()) else {n: float(np.median([per_seed[s][n] for s in seeds])) for n in names}
    return {"per_seed": per_seed, "median": med}


def pause_rule(grel, seeds=(0, 1, 2), configs=("C3", "C4", "C6"), instrs=(7, 2, 1)):
    """暂停扩量规则的表。grel = {(配置, k, 种子): {"G": 均值, "n": 有效配对数}}（缺 = 不在字典里）。
    主对照 C3、C4 按指令判；#1 的 R² 没达门槛，不能触发；C6 只显示"三个种子是否都 < 0.3"与前提，作为动作表示的对照。
    → [{config, k, G（逐种子）, all_below, undecidable, r2_met, role, triggered}]。triggered 只对 C3、C4 有意义（C6 为 None）。"""
    rows = []
    for c in configs:
        for k in instrs:
            g = {s: grel.get((c, k, s)) for s in seeds}
            und = [s for s, v in g.items() if v is None or v["n"] < G_MIN_PAIRS]
            vals = {s: (None if v is None else v["G"]) for s, v in g.items()}
            below = None if und else all(vals[s] < G_SWITCH for s in seeds)
            main = c in ("C3", "C4")
            trig = None if not main else (False if not R2_MET[k] else (None if und else below))
            rows.append({"config": c, "k": k, "G": vals, "n": {s: (None if v is None else v["n"]) for s, v in g.items()},
                         "all_below": below, "undecidable": und, "r2_met": R2_MET[k], "role": "主对照" if main else "动作表示的对照",
                         "triggered": trig})
    return rows


# ======================================================================
# 分层（只描述）
# ======================================================================
def sector(d):
    """方向扇区（G1 的定义）：θ = atan2(dy, dx)（度），第 k 个扇区 = ⌊((θ + 22.5°) mod 360°) / 45°⌋，以 +x 为中心逆时针编号。"""
    th = np.degrees(np.arctan2(d[1], d[0]))
    return int(((th + 22.5) % 360) // 45)


def d_sup(xy, points):
    """落稳 xy 到最近支撑点的水平距离（米）。points：[[x, y], ...]。"""
    p = np.asarray(points, dtype=np.float64)
    return float(np.min(np.hypot(p[:, 0] - xy[0], p[:, 1] - xy[1])))


def support_points(support, k, which="union"):
    """G1 support.json → 指令 #k 的支撑点 [[x, y], ...]。which：union = 原始 ∪ 共同合格（主用），original = 只对原始。"""
    s = support["points"][f"#{k}"]
    pts = [p["xy"] for p in s["a_original"]]
    if which == "union":
        pts += [p["xy"] for p in s["b_generated"]]
    return pts


# ======================================================================
# 自检
# ======================================================================
def _selftest():
    ep = lambda seed, init, ok: {"seed": seed, "start": f"init_states[{init}]", "success": ok}
    base = {s: ep(s, s % 5, True) for s in range(10)}
    pert = {s: ep(s, s % 5, s < 8) for s in range(10)}
    c = r_paired_cell(base, pert)
    assert c["R_paired"] == Fraction(4, 5) and c["ok"] is True            # 恰在 0.8 上算达标
    t = {k: cluster_table(base) for k in INSTR_ALL}
    u = universe([t])
    d = boot_draws(u, b=50)
    assert all(d[k].shape == (50, 5) for k in INSTR_ALL)
    ni = noninferiority({s: t for s in (0, 1, 2)}, {s: t for s in (0, 1, 2)}, u, d)
    assert all(v["pooled"] == 0 and v["lb"] == 0 and v["lb_ok"] for v in ni.values())
    v = d5_verdict({(k, s): c for k in INSTR_D5 for s in (0, 1, 2)}, ni)
    assert v["level"] == 4, v
    assert sector((1, 0)) == 0 and sector((0, 1)) == 2 and sector((-1, -1e-9)) == 4
    print("d5 自检通过：R_paired 边界、簇表、重抽、非劣、四级判定、扇区")


if __name__ == "__main__":
    _selftest()
