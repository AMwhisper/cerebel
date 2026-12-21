"""G3b 第 1 关：采样器的合成小例（docs/demogen/g3.md"G3b 采样器实现与验证的设计"）。

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_mix_sampler.py
    python tests/test_mix_sampler.py [--json 输出文件]      # g3b synth 用：逐例结果写成 JSON

四种情形，每例两种核法：
  ① 注入手写的随机向量，逐次核采样器输出的样本键（手算，精确相等）；
  ② 期望计数用手写的闭式公式算（不调用采样器代码），与 cerebel.demogen.exposure 的结果逐项相等（差 ≤ 1e-12，另记是否逐位相同）；
     再用真实随机流做大样本模拟，按 Bernstein 线核对：格 = (来源, 单元, 实际类别)，μ = Σp_i、V = Σp_i(1 − p_i) 按每次抽取的
     原始窗口条件计算（p_i 用手写公式），越线 = |N − μ| > √(2VL) + 2L/3，L = ln(2M / 0.01)，M = 该例的格数；V = 0 的格须 N = μ。
"""
import json
import math
import sys

import numpy as np

from cerebel.demogen import exposure as E
from cerebel.demogen.sampler import B, F, GEN, O, ORIG, Tables, draw, n_consumed, streams

THIRD = 1 / 3


def hand_class_probs(KF, KB, b_on):
    """手写：一个单元的 (P_O, P_F, P_B)。请求 O / F / B 的概率 (1/3, 1/3, 1/3) 或 B 关时 (2/3, 1/3, 0)；整类为空的请求退回 O。"""
    pO, pF, pB = (THIRD, THIRD, THIRD) if b_on else (2 * THIRD, THIRD, 0.0)
    return (pO + (pF if KF == 0 else 0.0) + (pB if KB == 0 else 0.0), pF if KF > 0 else 0.0, pB if KB > 0 else 0.0)


class Case:
    """一个合成例：原始片段与生成示教的描述（指令、窗口数、K_F、K_B）→ 采样表与手写的期望。"""

    def __init__(self, orig, gen=()):
        self.orig, self.gen = list(orig), list(gen)              # [(指令, 窗口数, K_F, K_B)]
        oi, ou, ot = [], [], []
        for u, (k, n, _, _) in enumerate(self.orig):
            oi += [k] * n
            ou += [u] * n
            ot += list(range(n))
        kw = {}
        if self.gen:
            gi, gu, gt = [], [], []
            for d, (k, n, _, _) in enumerate(self.gen):
                gi += [k] * n
                gu += [d] * n
                gt += list(range(n))
            kw = dict(gen_instr=gi, gen_unit=gu, gen_t=gt, gen_KF=[x[2] for x in self.gen], gen_KB=[x[3] for x in self.gen])
        self.tables = Tables(oi, ou, ot, [x[2] for x in self.orig], [x[3] for x in self.orig], **kw)
        self.W = len(oi)

    def W_k(self, k):
        return sum(n for kk, n, _, _ in self.orig if kk == k)

    def G_k(self, k):
        return sum(n for kk, n, _, _ in self.gen if kk == k)

    def hand_expected(self, q, b_on):
        """手写闭式公式：每个 epoch 每个（来源, 单元, 类别）的期望抽取次数（不计丢尾）。"""
        out = {}
        for u, (k, n, KF, KB) in enumerate(self.orig):
            P = hand_class_probs(KF, KB, b_on)
            for c in (O, F, B):
                out[(ORIG, u, c)] = n * (1 - q.get(k, 0.0)) * P[c]
        for d, (k, n, KF, KB) in enumerate(self.gen):
            P = hand_class_probs(KF, KB, b_on)
            for c in (O, F, B):
                out[(GEN, d, c)] = (self.W_k(k) * q[k] * n / self.G_k(k) if q.get(k, 0.0) else 0.0) * P[c]
        return out

    def exposure_expected(self, q, b_on):
        """同样的量用 cerebel.demogen.exposure 算：每个窗口的期望暴露 × 窗口数。"""
        ow, oi = [x[1] for x in self.orig], [x[0] for x in self.orig]
        gw, gi = [x[1] for x in self.gen], [x[0] for x in self.gen]
        so, sg = E.source_scale(ow, oi, gw, gi, q) if self.gen else (np.array([1.0 - q.get(k, 0.0) for k in oi]), np.zeros(0))
        out = {}
        for src, s, units in ((ORIG, so, self.orig), (GEN, sg, self.gen)):
            if not units:
                continue
            o, f, b = E.class_split(s, [x[2] for x in units], [x[3] for x in units], b_on)
            for u, (_, n, _, _) in enumerate(units):
                for c, v in ((O, o), (F, f), (B, b)):
                    out[(src, u, c)] = float(v[u] * n)
        return out

    def hand_p(self, w, q, b_on):
        """手写：原始窗口 w 被抽到时，命中各格（来源, 单元, 类别）的概率。"""
        k = int(self.tables.orig_instr[w])
        u = int(self.tables.orig_unit[w])
        p = {}
        qk = q.get(k, 0.0)
        P = hand_class_probs(self.orig[u][2], self.orig[u][3], b_on)
        for c in (O, F, B):
            p[(ORIG, u, c)] = (1 - qk) * P[c]
        if qk:
            for d, (kk, n, KF, KB) in enumerate(self.gen):
                if kk == k:
                    Pd = hand_class_probs(KF, KB, b_on)
                    for c in (O, F, B):
                        p[(GEN, d, c)] = qk * n / self.G_k(k) * Pd[c]
        return p

    def cells(self):
        return [(ORIG, u, c) for u in range(len(self.orig)) for c in (O, F, B)] + [(GEN, d, c) for d in range(len(self.gen)) for c in (O, F, B)]


def compare_expected(case, q, b_on):
    """手写闭式公式与 exposure.py 逐项比较 → {格数, 最大差, 是否逐位相同, 合计}。"""
    h, e = case.hand_expected(q, b_on), case.exposure_expected(q, b_on)
    assert set(h) == set(e), (set(h) ^ set(e))
    diff = max(abs(h[c] - e[c]) for c in h)
    return {"cells": len(h), "max_diff": diff, "bitwise": all(h[c] == e[c] for c in h), "ok": diff <= 1e-12,
            "total_hand": sum(h.values()), "total_exposure": sum(e.values())}


def bernstein(case, configs, seed, epochs, bs):
    """大样本模拟：真实随机流，每轮按 bs 消费（丢尾），按格计数 N，与按抽取条件计算的 μ、V 比较。configs = {名字: (q, b_on)}。"""
    cells = [(name, *c) for name in configs for c in case.cells()]
    M = len(cells)
    L = math.log(2 * M / 0.01)
    N = dict.fromkeys(cells, 0)
    mu = dict.fromkeys(cells, 0.0)
    V = dict.fromkeys(cells, 0.0)
    m = n_consumed(case.W, bs)
    pc = {name: [case.hand_p(w, q, b_on) for w in range(case.W)] for name, (q, b_on) in configs.items()}
    for e in range(epochs):
        st = streams(seed, e, case.W)
        for name, (q, b_on) in configs.items():
            keys = draw(case.tables, *st, q, b_on)[:m]
            for src, unit, act in keys[:, [2, 3, 6]].tolist():
                N[(name, src, unit, act)] += 1
            for w in keys[:, 1].tolist():
                for c, p in pc[name][w].items():
                    mu[(name, *c)] += p
                    V[(name, *c)] += p * (1 - p)
    worst, bad = [], []
    for c in cells:
        thr = math.sqrt(2 * V[c] * L) + 2 * L / 3
        dev = abs(N[c] - mu[c])
        if V[c] == 0:
            ok = N[c] == mu[c]
        else:
            ok = dev <= thr
        worst.append((dev / thr, c, N[c], mu[c], V[c], thr))
        if not ok:
            bad.append(c)
    worst.sort(reverse=True)
    return {"M": M, "L": L, "draws": epochs * m * len(configs), "over": [list(map(int, c[1:])) + [c[0]] for c in bad],
            "closest": [{"cell": [x[1][0], *map(int, x[1][1:])], "ratio": x[0], "N": x[2], "mu": x[3], "V": x[4], "thr": x[5]} for x in worst[:3]],
            "ok": not bad}


# ----------------------------------------------------------------------
# 情形 ① 与 ②：扩展配对的回退不对称；B 关时 B 区间映射为 O
# ----------------------------------------------------------------------
CASE_A = Case(orig=[(0, 4, 0, 2),                                 # u0：缺 F
                    (0, 3, 1, 1),                                 # u1：F、B 都有
                    (1, 2, 1, 0)],                                # u2：指令 1（没有生成池），缺 B
              gen=[(0, 3, 2, 1),                                  # g0：F、B 都有（u0 缺的 F 它有）
                   (0, 2, 1, 0)])                                 # g1：缺 B（u1 有的 B 它没有）
# 原始窗口 w0..w3 = u0 的 t0..3，w4..w6 = u1 的 t0..2，w7、w8 = u2 的 t0、t1；生成池（指令 0）G0..G2 = g0 的 t0..2，G3、G4 = g1 的 t0、t1
VEC_A = dict(perm=[0, 4, 7, 1, 5, 8, 2, 6, 3],
             u_src=[0.1, 0.2, 0.3, 0.9, 0.4, 0.1, 0.45, 0.6, 0.05],
             u_gen=[0.0, 0.7, 0.5, 0.3, 0.95, 0.2, 0.25, 0.1, 0.65],
             u_cls=[0.5, 0.8, 0.9, 0.4, 0.1, 0.5, 0.7, 0.2, 0.34],
             u_in=[0.6, 0.6, 0.3, 0.5, 0.9, 0.2, 0.75, 0.4, 0.99])
Q0 = {0: 0.5}
# 手算的样本键 (j, 原始窗口, 来源, 单元, t, 请求, 实际, 变体)
KEYS_A = {
    "原始·B 开": [[0, 0, 0, 0, 0, 1, 0, 0],                     # 请求 F，u0 没有 F → O
                 [1, 4, 0, 1, 0, 2, 2, 0],                        # 请求 B，u1 有 1 个 → ⌊0.6·1⌋ = 0
                 [2, 7, 0, 2, 0, 2, 0, 0],                        # 指令 1，请求 B，u2 没有 B → O
                 [3, 1, 0, 0, 1, 1, 0, 0],
                 [4, 5, 0, 1, 1, 0, 0, 0],
                 [5, 8, 0, 2, 1, 1, 1, 0],
                 [6, 2, 0, 0, 2, 2, 2, 1],                        # u0 的 B 有 2 个 → ⌊0.75·2⌋ = 1
                 [7, 6, 0, 1, 2, 0, 0, 0],
                 [8, 3, 0, 0, 3, 1, 0, 0]],                       # 0.34 ≥ 1/3 → F，u0 没有 → O
    "扩展·B 开": [[0, 0, 1, 0, 0, 1, 1, 1],                     # 0.1 < 0.5 → G0 = g0 t0；g0 有 F（2 个）→ ⌊0.6·2⌋ = 1：与原始的回退不对称
                 [1, 4, 1, 1, 0, 2, 0, 0],                        # 0.2 < 0.5 → ⌊0.7·5⌋ = 3 → g1 t0；g1 没有 B → O：反过来的不对称
                 [2, 7, 0, 2, 0, 2, 0, 0],                        # 指令 1 的 q = 0：与原始相同
                 [3, 1, 0, 0, 1, 1, 0, 0],                        # 0.9 ≥ 0.5 → 保留原始
                 [4, 5, 1, 1, 1, 0, 0, 0],                        # ⌊0.95·5⌋ = 4 → g1 t1
                 [5, 8, 0, 2, 1, 1, 1, 0],
                 [6, 2, 1, 0, 1, 2, 2, 0],                        # ⌊0.25·5⌋ = 1 → g0 t1；g0 的 B 1 个
                 [7, 6, 0, 1, 2, 0, 0, 0],                        # 0.6 ≥ 0.5 → 保留原始
                 [8, 3, 1, 1, 0, 1, 1, 0]],                       # ⌊0.65·5⌋ = 3 → g1 t0；g1 的 F 1 个
    "原始·B 关": [[0, 0, 0, 0, 0, 1, 0, 0],
                 [1, 4, 0, 1, 0, 0, 0, 0],                        # B 区间 → 请求 O
                 [2, 7, 0, 2, 0, 0, 0, 0],
                 [3, 1, 0, 0, 1, 1, 0, 0],
                 [4, 5, 0, 1, 1, 0, 0, 0],
                 [5, 8, 0, 2, 1, 1, 1, 0],
                 [6, 2, 0, 0, 2, 0, 0, 0],
                 [7, 6, 0, 1, 2, 0, 0, 0],
                 [8, 3, 0, 0, 3, 1, 0, 0]],
    "扩展·B 关": [[0, 0, 1, 0, 0, 1, 1, 1],
                 [1, 4, 1, 1, 0, 0, 0, 0],
                 [2, 7, 0, 2, 0, 0, 0, 0],
                 [3, 1, 0, 0, 1, 1, 0, 0],
                 [4, 5, 1, 1, 1, 0, 0, 0],
                 [5, 8, 0, 2, 1, 1, 1, 0],
                 [6, 2, 1, 0, 1, 0, 0, 0],                        # B 区间 → O（B 开时这里取 g0 的 B）
                 [7, 6, 0, 1, 2, 0, 0, 0],
                 [8, 3, 1, 1, 0, 1, 1, 0]]}
CONF_A = {"原始·B 开": ({}, True), "扩展·B 开": (Q0, True), "原始·B 关": ({}, False), "扩展·B 关": (Q0, False)}
LOAD = [2, 3, 4, 6, 7]


def run_case_a():
    """情形 ①（扩展配对的回退不对称）与 ②（B 关时 B 区间映射为 O）。"""
    got = {name: draw(CASE_A.tables, *VEC_A.values(), q, b_on).tolist() for name, (q, b_on) in CONF_A.items()}
    keys_ok = {name: got[name] == KEYS_A[name] for name in CONF_A}
    a = {n: np.array(KEYS_A[n]) for n in KEYS_A}
    # 配对关系（手写的键上）：原始 / 扩展只在 指令 0 且 u_src < 0.5 的位置来源不同；B 开 / 关只在 B 区间且 B 可用的位置取数键不同
    diff_src = sorted(np.flatnonzero((a["原始·B 开"][:, LOAD] != a["扩展·B 开"][:, LOAD]).any(1)).tolist())
    diff_b = sorted(np.flatnonzero((a["扩展·B 开"][:, LOAD] != a["扩展·B 关"][:, LOAD]).any(1)).tolist())
    diff_b_orig = sorted(np.flatnonzero((a["原始·B 开"][:, LOAD] != a["原始·B 关"][:, LOAD]).any(1)).tolist())
    pair = {"orig_vs_expanded_positions": diff_src, "orig_vs_expanded_expect": [0, 1, 4, 6, 8],
            "b_on_off_expanded": diff_b, "b_on_off_expanded_expect": [6], "b_on_off_orig": diff_b_orig, "b_on_off_orig_expect": [1, 6],
            "asym_orig_lacks_F_gen_has": [KEYS_A["原始·B 开"][0][6], KEYS_A["扩展·B 开"][0][6]] == [O, F],
            "asym_orig_has_B_gen_lacks": [KEYS_A["原始·B 开"][1][6], KEYS_A["扩展·B 开"][1][6]] == [B, O]}
    pair_ok = (diff_src == [0, 1, 4, 6, 8] and diff_b == [6] and diff_b_orig == [1, 6]
               and pair["asym_orig_lacks_F_gen_has"] and pair["asym_orig_has_B_gen_lacks"])
    expected = {name: compare_expected(CASE_A, q, b_on) for name, (q, b_on) in CONF_A.items()}
    # 闭式公式的几个手算值（每个 epoch）：扩展·B 开时 g0 = 7·0.5·3/5 = 2.1 次，三类各 0.7；u0 = 4·0.5 = 2 次，O 4/3、B 2/3
    h = CASE_A.hand_expected(Q0, True)
    spot = {"g0": [h[(GEN, 0, c)] for c in (O, F, B)], "u0": [h[(ORIG, 0, c)] for c in (O, F, B)]}
    spot_ok = np.allclose(spot["g0"], [0.7, 0.7, 0.7], rtol=0, atol=1e-15) and np.allclose(spot["u0"], [4 / 3, 0, 2 / 3], rtol=0, atol=1e-15)
    sim = bernstein(CASE_A, CONF_A, seed=11, epochs=6000, bs=4)
    ok = all(keys_ok.values()) and pair_ok and all(v["ok"] for v in expected.values()) and spot_ok and sim["ok"]
    return {"keys_equal": keys_ok, "pairs": pair, "expected_vs_exposure": expected, "spot": spot, "simulation": sim, "ok": bool(ok)}


# ----------------------------------------------------------------------
# 情形 ③：丢尾跨 epoch
# ----------------------------------------------------------------------
CASE_C = Case(orig=[(0, 5, 1, 1), (0, 5, 1, 1)])                  # 10 个窗口，batch 4 → 每轮消费 8、丢尾 2
PERMS_C = [[3, 1, 4, 0, 9, 2, 6, 5, 8, 7],                        # 丢 8、7
           [7, 8, 0, 2, 5, 9, 1, 3, 6, 4],                        # 丢 6、4
           [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]                        # 丢 1、0
DROPPED_C = [[7, 8], [4, 6], [0, 1]]
COUNT_C = [2, 2, 3, 3, 2, 3, 2, 2, 2, 3]                          # 三轮里每个原始窗口被消费的次数（手算：3 − 被丢的轮数）


def run_case_c():
    bs, m = 4, n_consumed(10, 4)
    per_epoch, count = [], np.zeros(10, np.int64)
    for e, perm in enumerate(PERMS_C):
        z = [0.99] * 10                                            # 来源、类别都不重要：q = 0，u_cls = 0.99 → B（K_B = 1）
        keys = draw(CASE_C.tables, perm, z, z, z, [0.0] * 10, {}, True)
        used, dropped = keys[:m], keys[m:]
        batches = [used[i:i + bs, 1].tolist() for i in range(0, m, bs)]
        count[used[:, 1]] += 1
        per_epoch.append({"consumed": sorted(used[:, 1].tolist()), "dropped": sorted(dropped[:, 1].tolist()), "batches": batches,
                          "ok": sorted(dropped[:, 1].tolist()) == DROPPED_C[e] and len(batches) == 2
                          and sorted(used[:, 1].tolist()) == sorted(set(range(10)) - set(DROPPED_C[e]))
                          and (used[:, 6] == B).all() and (used[:, 0] == np.arange(m)).all()})
    # 真实随机流 200 轮：每轮排列完整，消费 8、丢 2，不重复；累计次数 = 200 − 被丢的轮数
    real = {"epochs": 200, "perm_complete": True, "consumed_distinct": True, "dropped_each": set()}
    cnt = np.zeros(10, np.int64)
    drop_cnt = np.zeros(10, np.int64)
    for e in range(200):
        perm = streams(5, e, 10)[0]
        real["perm_complete"] &= sorted(perm.tolist()) == list(range(10))
        keys = draw(CASE_C.tables, *streams(5, e, 10), {}, True)
        real["consumed_distinct"] &= len(set(keys[:m, 1].tolist())) == m
        real["dropped_each"].add(len(keys[m:]))
        cnt[keys[:m, 1]] += 1
        drop_cnt[keys[m:, 1]] += 1
    real["dropped_each"] = sorted(real["dropped_each"])
    real["count_identity"] = bool((cnt + drop_cnt == 200).all())
    real["drop_counts"] = drop_cnt.tolist()
    expected = {"B 开": compare_expected(CASE_C, {}, True), "B 关": compare_expected(CASE_C, {}, False)}
    sim = bernstein(CASE_C, {"B 开": ({}, True), "B 关": ({}, False)}, seed=12, epochs=3000, bs=bs)
    ok = (all(x["ok"] for x in per_epoch) and count.tolist() == COUNT_C and real["perm_complete"] and real["consumed_distinct"]
          and real["dropped_each"] == [2] and real["count_identity"] and all(v["ok"] for v in expected.values()) and sim["ok"])
    return {"per_epoch": per_epoch, "counts": count.tolist(), "counts_expect": COUNT_C, "real_streams": real,
            "expected_vs_exposure": expected, "simulation": sim, "ok": bool(ok)}


# ----------------------------------------------------------------------
# 情形 ④：同一指令内示教长度与变体数都不等
# ----------------------------------------------------------------------
CASE_D = Case(orig=[(0, 5, 1, 1)],
              gen=[(0, 1, 1, 3),                                  # g0：1 个窗口，F 1 个，B 3 个
                   (0, 3, 2, 1),                                  # g1：3 个窗口，F 2 个，B 1 个
                   (0, 6, 0, 2)])                                 # g2：6 个窗口，没有 F，B 2 个
# 生成池 G0 = g0 t0，G1..G3 = g1 t0..2，G4..G9 = g2 t0..5
VEC_D = dict(perm=[0, 1, 2, 3, 4], u_src=[0.1, 0.2, 0.3, 0.4, 0.6], u_gen=[0.05, 0.15, 0.39, 0.4, 0.99],
             u_cls=[0.9, 0.5, 0.95, 0.5, 0.5], u_in=[0.7, 0.5, 0.49, 0.1, 0.5])
KEYS_D = [[0, 0, 1, 0, 0, 2, 2, 2],                               # ⌊0.05·10⌋ = 0 → g0；B 3 个 → ⌊0.7·3⌋ = 2
          [1, 1, 1, 1, 0, 1, 1, 1],                               # ⌊0.15·10⌋ = 1 → g1 t0；F 2 个 → ⌊0.5·2⌋ = 1
          [2, 2, 1, 1, 2, 2, 2, 0],                               # ⌊0.39·10⌋ = 3 → g1 t2；B 1 个
          [3, 3, 1, 2, 0, 1, 0, 0],                               # ⌊0.4·10⌋ = 4 → g2 t0；没有 F → O
          [4, 4, 0, 0, 4, 1, 1, 0]]                               # 0.6 ≥ 0.5 → 原始 u0 t4；F 1 个


def run_case_d():
    got = draw(CASE_D.tables, *VEC_D.values(), Q0, True).tolist()
    expected = compare_expected(CASE_D, Q0, True)
    h = CASE_D.hand_expected(Q0, True)
    # 手算：每个 epoch 换成生成的期望 5·0.5 = 2.5 次，按窗口数 1 : 3 : 6 分给 g0、g1、g2 → 0.25、0.75、1.5；g2 没有 F → O 1.0、B 0.5
    by_demo = [sum(h[(GEN, d, c)] for c in (O, F, B)) for d in range(3)]
    spot_ok = np.allclose(by_demo, [0.25, 0.75, 1.5], rtol=0, atol=1e-15) and np.allclose([h[(GEN, 2, c)] for c in (O, F, B)], [1.0, 0, 0.5], rtol=0, atol=1e-15)
    sim = bernstein(CASE_D, {"扩展·B 开": (Q0, True)}, seed=13, epochs=20000, bs=2)
    # 类内均匀：模拟里每条生成示教每个类别下各变体的次数（只报告；变体序号 = ⌊u_in·K⌋ 已在 ① 核过）
    var_counts = {}
    m = n_consumed(CASE_D.W, 2)
    for e in range(4000):
        keys = draw(CASE_D.tables, *streams(14, e, CASE_D.W), Q0, True)[:m]
        for src, unit, act, var in keys[:, [2, 3, 6, 7]].tolist():
            if src == GEN and act != O:
                var_counts.setdefault(f"g{unit}:{'OFB'[act]}", [0] * CASE_D.gen[unit][1 + act])[var] += 1
    ok = got == KEYS_D and expected["ok"] and spot_ok and sim["ok"]
    return {"keys_equal": got == KEYS_D, "expected_vs_exposure": expected, "by_demo_per_epoch": by_demo, "simulation": sim,
            "variant_counts_report": var_counts, "ok": bool(ok)}


def run_all():
    return {"①② 回退不对称与 B 关": run_case_a(), "③ 丢尾跨 epoch": run_case_c(), "④ 长度与变体数不等": run_case_d()}


def test_case_a():
    r = run_case_a()
    assert r["ok"], r


def test_case_c():
    r = run_case_c()
    assert r["ok"], r


def test_case_d():
    r = run_case_d()
    assert r["ok"], r


if __name__ == "__main__":
    res = run_all()
    ok = all(v["ok"] for v in res.values())
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "x") as fp:
            json.dump({"cases": res, "ok": ok}, fp, ensure_ascii=False, indent=1, default=float)
    for k, v in res.items():
        print(k, "通过" if v["ok"] else "不同")
    sys.exit(0 if ok else 1)
