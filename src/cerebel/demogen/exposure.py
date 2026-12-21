"""理论采样下的期望暴露（docs/demogen/plan.md 的采样器；G3a 审计与 G3b 的采样器验证共用）。只依赖 numpy。

采样规则（每个 epoch 对原始训练窗口无放回打乱；每抽到一个原始窗口）：
  1. 选来源：以逐指令概率 q_k 换成同指令生成池中的一个窗口（池内按窗口数加权），否则保留原始窗口；
  2. 选版本：按 (p_O, p_F, p_B) 抽类别；该片段 / 示教的这一类整类为空时退回 O（不重新归一化）；类内均匀。

期望暴露 = 每个 epoch 里一个窗口的期望被抽次数（理论值；丢尾与洗牌只影响实抽）：
  来源权重 s：原始片段（指令 k）的窗口 s = 1 − q_k；生成示教（指令 k）的窗口 s = q_k · W_k / G_k
            （W_k = 指令 k 的原始训练窗口数，G_k = 指令 k 生成池的窗口数）。
  类别：O = s · (p_O + p_F·[K_F = 0] + p_B·[K_B = 0])，F = s · p_F·[K_F > 0]，B = s · p_B·[K_B > 0]；
        F、B 是整类的份额，类内每个变体再除以 K_F、K_B。
  全部窗口、全部类别的期望暴露之和 = 每个 epoch 的抽取次数 Σ_k W_k。
"""
import numpy as np

CLASS_PROBS = {False: (2 / 3, 1 / 3, 0.0), True: (1 / 3, 1 / 3, 1 / 3)}   # 物体增强关 / 开时的 (p_O, p_F, p_B)


def class_probs(b_on):
    """(p_O, p_F, p_B)：物体增强 B 开时三等分，关时 (2/3, 1/3, 0)。"""
    return CLASS_PROBS[bool(b_on)]


def source_scale(orig_windows, orig_instr, gen_windows, gen_instr, q):
    """每个原始片段、每条生成示教的来源权重（每个窗口每个 epoch 的期望被抽次数，未分类别）。

    orig_windows / gen_windows：每段的窗口数；orig_instr / gen_instr：每段的指令；q：{指令: q_k}（没有的指令为 0）。
    → (原始每段的 s [n_o]，生成每段的 s [n_g])。有 q_k > 0 却没有生成窗口时报错（不能静默回退）。
    """
    ow, gw = np.asarray(orig_windows, dtype=np.float64), np.asarray(gen_windows, dtype=np.float64)
    W = {k: float(ow[[i for i, x in enumerate(orig_instr) if x == k]].sum()) for k in set(orig_instr)}
    G = {k: float(gw[[i for i, x in enumerate(gen_instr) if x == k]].sum()) for k in set(gen_instr)}
    for k, v in q.items():
        assert v == 0 or G.get(k, 0) > 0, f"指令 {k} 的 q = {v}，但生成池没有窗口"
    so = np.array([1.0 - q.get(k, 0.0) for k in orig_instr])
    sg = np.array([q.get(k, 0.0) * W.get(k, 0.0) / G[k] if q.get(k, 0.0) else 0.0 for k in gen_instr])
    return so, sg


def class_split(scale, KF, KB, b_on):
    """来源权重 [n] 与每段的变体数 K_F、K_B [n] → 每个窗口的 (O, F 整类, B 整类) 期望暴露，各 [n]。"""
    pO, pF, pB = class_probs(b_on)
    s = np.asarray(scale, dtype=np.float64)
    KF, KB = np.asarray(KF), np.asarray(KB)
    o = s * (pO + pF * (KF == 0) + pB * (KB == 0))
    f = s * pF * (KF > 0)
    b = s * pB * (KB > 0)
    return o, f, b


def missing_rate(scale, windows, KF, KB, draws, cls="F"):
    """请求某个启用类别（F 或 B）时退回 O 的理论比例：Σ 窗口 · s · [该类为空] / 每个 epoch 的抽取次数。"""
    K = np.asarray(KF if cls == "F" else KB)
    return float(np.sum(np.asarray(scale, dtype=np.float64) * np.asarray(windows, dtype=np.float64) * (K == 0)) / draws)


if __name__ == "__main__":                                          # 自检：python -m cerebel.demogen.exposure
    # plan.md 的数：只用原始数据时缺 F、B 的窗口 176 / 57497，三等分的实际期望 33.54% / 33.23% / 33.23%
    W = np.array([176.0, 57497 - 176.0])
    K0, K1 = np.array([0, 3]), np.array([0, 2])
    s = np.ones(2)
    o, f, b = class_split(s, K0, K1, True)
    tot = (o * W).sum() + (f * W).sum() + (b * W).sum()
    assert abs(tot - 57497) < 1e-6
    shares = [100 * (x * W).sum() / 57497 for x in (o, f, b)]
    assert [round(v, 2) for v in shares] == [33.54, 33.23, 33.23], shares
    o, f, b = class_split(s, K0, K1, False)
    assert [round(100 * (x * W).sum() / 57497, 2) for x in (o, f, b)] == [66.77, 33.23, 0.0]
    assert abs(missing_rate(s, W, K0, K1, 57497) - 176 / 57497) < 1e-15
    # 来源：指令 a 有生成池，q = 0.5；生成侧合计 = q · W_a
    so, sg = source_scale([10, 20, 30], ["a", "a", "b"], [5, 15], ["a", "a"], {"a": 0.5})
    assert np.allclose(so, [0.5, 0.5, 1.0]) and abs((sg * [5, 15]).sum() - 0.5 * 30) < 1e-12
    assert abs((so * [10, 20, 30]).sum() + (sg * [5, 15]).sum() - 60) < 1e-12
    print("demogen.exposure 自检通过")
