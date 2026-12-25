"""放稳确认：只用可观测量的三条规则（二代 V2.1，定义见 docs/gen2/confirm_freeze.md 第 2 节；参数写死，不再试新的）。

规则只收 Observables 一个参数：State 里的位置和开度、下发的夹爪命令、目标名字。目标区域的尺寸是写死的常量。
评估用的数组（pred、pred_site_mat、接触）没有地方可以传进来；本模块也不导入标签模块。两个查谓词的对照是特权量，在 confirm_score.py。

时间：s_j = 第 j 步执行后的 State，s_0 = 起点；g_j = 第 j 步下发的夹爪命令（< 0 为开），j 从 1 数。d_j = 碗 − 目标标记点，都取自 s_j。
  I(j)      在目标区域内：d_j 三个轴都严格落在 REGION 里。只看几何，不查接触
  规则乙    j ≥ 4 时 C(j) = "I(j−4) … I(j) 至少 3 帧成立" 并且 g_j < 0；j < 4 时 C 不成立。r = 第一个使 C(r−11) … C(r) 全成立的步。
            逐步判断再累计：中途一步不成立就从头数。不是"在 r 查一次多数、另查 12 步全开"
  几何首次 + 20 步   第一个 I(j) 成立的 j ≥ 1，r = j + 20
  规则甲    第一个 r ≥ 5，使 I(r)、g_r < 0、w_r > 0.01，并且 ‖d_i − d_r‖ < 0.001（i = r−5 … r）
都从起点查起，不用 τ；查到记录结束（失败回合就是超时）还没有就返回 None。
"""
from dataclasses import dataclass

import numpy as np

WINDOW, MAJORITY, HOLD_STEPS = 5, 3, 12                             # 规则乙：5 帧里至少 3 帧，连续 12 步
GEOM_WAIT = 20                                                      # 几何首次之后等几步
A_BACK, A_WIDTH, A_STILL = 5, 0.01, 0.001                           # 规则甲：往回看 5 步，开度（米），位移（米）
# 目标标记点 → d 的（下界，上界），米，世界系。由 XML 的区域尺寸和设施的固定朝向算出，作仿真参照
REGION = {"wooden_cabinet_1_top_region": ((-0.10224, -0.07561, -0.03993), (0.10224, 0.07561, 0.02993)),      # #4 上层抽屉
          "flat_stove_1_cook_region": ((-0.075, -0.075, -0.0025), (0.075, 0.075, 0.1025))}                   # #1 炉子


@dataclass(frozen=True)
class Observables:
    """一个回合里规则能看到的全部东西（T = 步数）。长度和类型不对就报错：逐步的评估数组长 T 或是布尔，放不进来。"""
    site: str                                                       # 目标标记点的名字（REGION 的键）
    bowl: np.ndarray                                                # [T+1, 3] 碗的位置，State
    target: np.ndarray                                              # [T+1, 3] 目标标记点的位置，State
    width: np.ndarray                                               # [T+1] 两指开度，State
    grip: np.ndarray                                                # [T] 下发的夹爪命令

    def __post_init__(self):
        if self.site not in REGION:
            raise ValueError(f"没有这个目标的区域常量：{self.site}")
        T = len(self.grip)
        for name, shape in (("bowl", (T + 1, 3)), ("target", (T + 1, 3)), ("width", (T + 1,)), ("grip", (T,))):
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.dtype.kind != "f" or a.shape != shape:
                raise TypeError(f"{name} 应为浮点数组 {shape}，实际 {getattr(a, 'dtype', type(a))} {np.shape(a)}")

    @property
    def d(self):
        return self.bowl - self.target


def _need(obs):
    if type(obs) is not Observables:
        raise TypeError("规则只收 Observables（位置、开度、夹爪命令），不收记录或评估用的数组")


def inside(obs):
    """I(j)，j = 0 … T（下标就是 j）。"""
    _need(obs)
    lo, hi = REGION[obs.site]
    return np.all((obs.d > lo) & (obs.d < hi), axis=1)


def first_run(ok, n):
    """ok[0] 是第 1 步；第一个使第 r−n+1 … r 步都成立的 r（从 1 数），没有为 None。"""
    c = 0
    for r, x in enumerate(ok, 1):
        c = c + 1 if x else 0
        if c == n:
            return r
    return None


def rule_b(obs):
    """规则乙（主）。最早可能的首报是 r = 15：C 从 j = 4 起才可能成立，再连续 12 步。"""
    I, T = inside(obs), len(obs.grip)
    return first_run([j >= WINDOW - 1 and int(I[j - WINDOW + 1:j + 1].sum()) >= MAJORITY and obs.grip[j - 1] < 0 for j in range(1, T + 1)], HOLD_STEPS)


def geometry_wait(obs):
    """几何首次 + 20 步。超出记录就当没报。"""
    hit = np.flatnonzero(inside(obs)[1:])
    r = int(hit[0]) + 1 + GEOM_WAIT if len(hit) else None
    return r if r is not None and r <= len(obs.grip) else None


def rule_a(obs):
    """规则甲（无噪声参照）。"""
    I, d = inside(obs), obs.d
    for r in range(A_BACK, len(obs.grip) + 1):
        if I[r] and obs.grip[r - 1] < 0 and obs.width[r] > A_WIDTH and np.linalg.norm(d[r - A_BACK:r + 1] - d[r], axis=1).max() < A_STILL:
            return r
    return None


if __name__ == "__main__":
    T = 30
    o = Observables("flat_stove_1_cook_region", np.full((T + 1, 3), 0.01), np.zeros((T + 1, 3)), np.full(T + 1, 0.05), -np.ones(T))
    assert (rule_b(o), geometry_wait(o), rule_a(o)) == (15, 21, 5)
    print("放稳确认的规则自检通过（边界例子见 tests/test_confirm.py）")
