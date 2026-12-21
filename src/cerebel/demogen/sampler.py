"""G3b 的训练采样器：按共同随机数产出样本键（设计见 docs/demogen/g3.md"G3b 采样器实现与验证的设计"）。只依赖 numpy。

训练入口（scripts/train_libero.py --mix）与 g3b 核对（scripts/demogen.py g3b）用这同一份代码；读文件、取观测在
cerebel.data.demogen_mix。

每个 epoch（W = 原始训练窗口数）：
  1. 原始窗口排列 perm（W 个），前 ⌊W / bs⌋·bs 个按 bs 一批消费，其余丢尾；位置 j 上的原始窗口 perm[j]（指令 k、片段 u）：
  2. 来源：q_k > 0 且 u_src[j] < q_k → 换成指令 k 生成池里下标 ⌊u_gen[j] · G_k⌋ 的窗口（在生成窗口上均匀），否则保留原始窗口；
  3. 请求类别：u_cls[j] < 1/3 → O，< 2/3 → F，否则 B；B 关时 B 区间就是请求 O（不另抽）；
  4. 实际类别：所选单元的请求类别整类为空（K = 0）→ 退回 O；变体序号 = ⌊u_in[j] · K_实际⌋（O 的 K 记为 1，序号恒为 0）。
随机向量：default_rng([2026, STAGE, 种子, 用途, epoch])，用途 0 = 排列 permutation(W)，1～4 = u_src、u_gen、u_cls、u_in 的 random(W)；
按位置 j 取值，不为每次抽取单独建 RNG，也不用 torch 的随机数。
样本键 = KEY_FIELDS 的 8 个 int64；数据集只用其中的取数键 LOAD_COLS（来源, 单元, t, 实际类别, 变体序号）。
"""
import hashlib

import numpy as np

from cerebel.demogen.exposure import class_probs

STAGE = 4                                                           # 随机流键的阶段号（F 用 2，B 用 3）
PURPOSES = ("perm", "src", "gen", "cls", "in")                      # 用途编号 = 下标
TOTAL_STEPS = 89_800                                                # 余弦调度的总步数（= 100 epoch × 898 步）
Q = 0.5                                                             # 扩展时 #1、#7、#2 的 q
EXPANDED_TEXTS = ("put the bowl on the stove", "put the cream cheese in the bowl", "put the wine bottle on top of the cabinet")
CONFIGS = {                                                         # 配置名 → (动作表示, 扩展, B 开)；F 全开
    "C1": ("eef_target", False, False), "C2": ("eef_target", False, True), "C3": ("eef_target", True, False),
    "C4": ("eef_target", True, True), "C5": ("eef_delta", False, True), "C6": ("eef_delta", True, True)}
HPARAMS = {"epochs": 100, "bs": 64, "lr": 1e-4, "warmup": 1000, "d": 256, "n_dec": 6, "n_enc": 2, "p_drop": 0.1, "horizon": 16,
           "n_obs_steps": 2, "n_action_steps": 8, "infer_steps": 10, "object_names": True, "n_val_demos": 2, "split_seed": 42,
           "amp": False}                                            # 与两个参照 checkpoint 的 args 相同（g3b 第 3 关核对）
O, F, B = 0, 1, 2                                                   # 类别
ORIG, GEN = 0, 1                                                    # 来源
KEY_FIELDS = ("j", "orig_window", "source", "unit", "t", "req_cls", "act_cls", "variant")
LOAD_COLS = (2, 3, 4, 6, 7)                                         # 取数键：来源, 单元, t, 实际类别, 变体序号


def stream_key(seed, purpose, epoch):
    """随机流的键 [2026, STAGE, 种子, 用途编号, epoch]。"""
    return [2026, STAGE, int(seed), PURPOSES.index(purpose), int(epoch)]


def streams(seed, epoch, n):
    """一个种子、一个 epoch 的 5 条定长随机向量 → (perm, u_src, u_gen, u_cls, u_in)，长度都是 n。"""
    perm = np.random.default_rng(stream_key(seed, "perm", epoch)).permutation(n)
    return (perm, *(np.random.default_rng(stream_key(seed, p, epoch)).random(n) for p in PURPOSES[1:]))


class Tables:
    """采样表（纯数组，与观测无关）。

    原始：每个窗口的指令 orig_instr [W]、片段 orig_unit [W]、窗口起点在片段内的帧号 orig_t [W]；每个片段的 F、B 变体数 orig_KF / orig_KB。
    生成：每个窗口的指令 gen_instr [G]、示教 gen_unit [G]、起点 gen_t [G]；每条示教的变体数 gen_KF / gen_KB。没有生成数据时全为 None。
    指令 k 的生成池 = gen_instr == k 的窗口按下标顺序排列（pools[k]）。
    """

    def __init__(self, orig_instr, orig_unit, orig_t, orig_KF, orig_KB, gen_instr=None, gen_unit=None, gen_t=None, gen_KF=None, gen_KB=None):
        a = lambda x: None if x is None else np.asarray(x, dtype=np.int64)
        self.orig_instr, self.orig_unit, self.orig_t = a(orig_instr), a(orig_unit), a(orig_t)
        self.orig_K = np.stack([np.ones(len(orig_KF), np.int64), a(orig_KF), a(orig_KB)], 1)   # [片段, O/F/B]
        self.has_gen = gen_instr is not None
        if self.has_gen:
            self.gen_instr, self.gen_unit, self.gen_t = a(gen_instr), a(gen_unit), a(gen_t)
            self.gen_K = np.stack([np.ones(len(gen_KF), np.int64), a(gen_KF), a(gen_KB)], 1)
            self.pools = {int(k): np.flatnonzero(self.gen_instr == k) for k in np.unique(self.gen_instr)}
        assert len(self.orig_instr) == len(self.orig_unit) == len(self.orig_t)
        assert (self.orig_K >= 0).all() and (not self.has_gen or (self.gen_K >= 0).all())

    @property
    def n_windows(self):
        return len(self.orig_instr)


def draw(tables, perm, u_src, u_gen, u_cls, u_in, q, b_on):
    """注入的随机向量 → 全部 n = len(perm) 个位置的样本键 [n, 8]（int64，列见 KEY_FIELDS）。哪些位置被消费由调用方按 batch 截取。

    q：{指令编号: q_k}，没有的指令为 0；q_k > 0 的指令必须有生成池。b_on：物体增强 B 是否开启。
    """
    perm = np.asarray(perm, dtype=np.int64)
    n = len(perm)
    u_src, u_gen, u_cls, u_in = (np.asarray(u, dtype=np.float64) for u in (u_src, u_gen, u_cls, u_in))
    assert all(len(u) == n for u in (u_src, u_gen, u_cls, u_in))
    keys = np.zeros((n, len(KEY_FIELDS)), np.int64)
    keys[:, 0] = np.arange(n)
    keys[:, 1] = perm
    k = tables.orig_instr[perm]
    unit, t = tables.orig_unit[perm].copy(), tables.orig_t[perm].copy()
    src = np.zeros(n, np.int64)
    for kk, qk in sorted(q.items()):                                # 1. 来源
        if not qk:
            continue
        assert tables.has_gen and kk in tables.pools, f"指令 {kk} 的 q = {qk}，但没有生成池"
        sel = (k == kk) & (u_src < qk)
        pool = tables.pools[kk]
        idx = np.floor(u_gen[sel] * len(pool)).astype(np.int64)    # 生成窗口上均匀
        assert (idx >= 0).all() and (idx < len(pool)).all()
        g = pool[idx]
        src[sel], unit[sel], t[sel] = GEN, tables.gen_unit[g], tables.gen_t[g]
    req = (u_cls >= 1 / 3).astype(np.int64) + (u_cls >= 2 / 3)    # 2. 请求类别：[0, 1/3) O，[1/3, 2/3) F，[2/3, 1) B
    if not class_probs(b_on)[B]:
        req[req == B] = O                                           # B 关：B 区间就是请求 O
    K = np.zeros((n, 3), np.int64)                                  # 所选单元的 [O, F, B] 变体数
    o = src == ORIG
    K[o] = tables.orig_K[unit[o]]
    if (~o).any():
        K[~o] = tables.gen_K[unit[~o]]
    rows = np.arange(n)
    act = np.where(K[rows, req] > 0, req, O)                        # 3. 整类为空 → 退回 O
    var = np.floor(u_in * K[rows, act]).astype(np.int64)           # 4. 类内均匀（O 的 K = 1 → 0）
    assert (var >= 0).all() and (var < K[rows, act]).all()
    keys[:, 2], keys[:, 3], keys[:, 4], keys[:, 5], keys[:, 6], keys[:, 7] = src, unit, t, req, act, var
    return keys


def config_q(name, instructions):
    """配置 → q：{指令编号: Q}（扩展时 EXPANDED_TEXTS 三条指令，否则空）。instructions 是全局指令表（编号 → 文本）。"""
    _, expanded, _ = CONFIGS[name]
    return {list(instructions).index(t): Q for t in EXPANDED_TEXTS} if expanded else {}


def epoch_keys(tables, name, instructions, seed, epoch):
    """配置 name、训练种子 seed 的第 epoch 轮：全部位置的样本键 [W, 8]（随机流见 streams）。"""
    _, _, b_on = CONFIGS[name]
    return draw(tables, *streams(seed, epoch, tables.n_windows), config_q(name, instructions), b_on)


def n_consumed(n, bs):
    """每轮实际消费的个数（DataLoader 的 drop_last）：⌊n / bs⌋·bs。"""
    return n // bs * bs


def keys_sha256(keys):
    """样本键序列 [m, 8] 的 SHA-256（按 int64 小端的字节）。"""
    return hashlib.sha256(np.ascontiguousarray(keys, dtype="<i8").tobytes()).hexdigest()


class ConsumedTally:
    """一个 epoch 实际消费的样本键：按 batch 依次 update，SHA-256 与整段一次算的 keys_sha256 相同；另计来源 × 请求 × 实际类别的次数。"""

    def __init__(self):
        self.h, self.n = hashlib.sha256(), 0
        self.counts = np.zeros((2, 3, 3), np.int64)                 # [来源, 请求类别, 实际类别]

    def update(self, keys):
        keys = np.ascontiguousarray(keys, dtype="<i8")
        self.h.update(keys.tobytes())
        self.n += len(keys)
        np.add.at(self.counts, (keys[:, 2], keys[:, 5], keys[:, 6]), 1)

    def summary(self):
        c = self.counts
        return {"n": int(self.n), "sha256": self.h.hexdigest(), "counts_src_req_act": c.tolist(),
                "requested": c.sum(2).tolist(), "adopted": c.sum(1).tolist(),          # [来源, 类别]
                "fallback": [[int(c[s, r].sum() - c[s, r, r]) for r in range(3)] for s in range(2)]}   # 请求 r 而没有采用 r 的次数

    def describe(self):
        c = self.counts
        gen = int(c[GEN].sum())
        return (f"生成 {gen}（{100 * gen / max(1, self.n):.2f}%），实际 O/F/B {c.sum((0, 1)).tolist()}，"
                f"退回 F→O {int(c[:, F, O].sum())}、B→O {int(c[:, B, O].sum())}")


if __name__ == "__main__":                                          # 自检：python -m cerebel.demogen.sampler
    # 两条指令：0 有生成池（2 条示教，3 + 1 个窗口），1 没有；片段 1 缺 F
    tb = Tables([0, 0, 1], [0, 0, 1], [0, 1, 0], [2, 0], [1, 1], [0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 2, 0], [0, 3], [2, 0])
    keys = draw(tb, [2, 0, 1], [0.9, 0.2, 0.7], [0.0, 0.8, 0.0], [0.5, 0.5, 0.9], [0.99, 0.5, 0.5], {0: 0.5}, True)
    exp = [[0, 2, ORIG, 1, 0, F, O, 0],                             # 指令 1（q = 0）；请求 F，片段 1 没有 F → 退回 O
           [1, 0, GEN, 1, 0, F, F, 1],                              # u_src 0.2 < 0.5 → 生成池第 ⌊0.8·4⌋ = 3 个（示教 1，t = 0），F 有 3 个 → ⌊0.5·3⌋ = 1
           [2, 1, ORIG, 0, 1, B, B, 0]]                             # 0.7 ≥ 0.5 → 原始；B 有 1 个
    assert keys.tolist() == exp, keys.tolist()
    keys = draw(tb, [2, 0, 1], [0.9, 0.2, 0.7], [0.0, 0.8, 0.0], [0.5, 0.5, 0.9], [0.99, 0.5, 0.5], {0: 0.5}, False)
    assert keys[2, 5] == O and keys[2, 6] == O and keys[2, 7] == 0  # B 关：B 区间 → O
    a, b = streams(0, 3, 10), streams(0, 3, 10)
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and sorted(a[0]) == list(range(10))
    assert n_consumed(57497, 64) == 57472 and TOTAL_STEPS == HPARAMS["epochs"] * (57497 // 64)
    ty = ConsumedTally()                                            # 按 batch 累加的摘要 = 整段一次算的摘要
    for i in range(0, 3, 2):
        ty.update(keys[i:i + 2])
    assert ty.summary()["sha256"] == keys_sha256(keys) and ty.n == 3 and ty.summary()["fallback"][ORIG][F] == 1   # 第 0 个：请求 F 退回 O
    print("demogen.sampler 自检通过")
