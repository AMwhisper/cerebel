"""规则乙的在线写法（二代小闭环，定义见 docs/gen2/confirm_freeze.md 第 2 节；常量都从 confirm_rules 取，这里不写数字）。

    rule = RuleBOnline(site, 碗的位置 s_0, 目标标记点的位置 s_0)      # 回合起点
    ok = rule.push(碗的位置 s_j, 目标标记点的位置 s_j, g_j)            # 第 j 步执行后调用一次，返回 C(j)

它能看到的只有四样：目标名字、State 里碗和目标标记点的位置、本步实际下发的夹爪命令。谓词、接触、谓词读到的几何都没有地方可以传进来，
类型或形状不对就报错；本模块也不导入标签和评分。
"C(j) 连续 HOLD_STEPS 步"不在这里数：由中间层的消抖计数（done_hold = HOLD_STEPS）来数，中途一步不成立就从头数。
与离线写法 confirm_rules.rule_b 逐回合相同，合成核对见 handoff_synth.py。
"""
import collections
import numbers

import numpy as np

from cerebel.evaluation.confirm_rules import MAJORITY, REGION, WINDOW


class RuleBOnline:
    def __init__(self, site, bowl, target):
        if site not in REGION:
            raise ValueError(f"没有这个目标的区域常量：{site}")
        self.site = site
        self.lo, self.hi = REGION[site]
        self.frames = collections.deque([self._inside(bowl, target)], maxlen=WINDOW)      # 最近 WINDOW 帧的 I，开头只有 s_0
        self.j, self.ok = 0, False                                  # 已经走到第几步；最近一次的 C(j)

    def _inside(self, bowl, target):
        for name, a in (("碗的位置", bowl), ("目标标记点的位置", target)):
            if not isinstance(a, np.ndarray) or a.dtype.kind != "f" or a.shape != (3,):
                raise TypeError(f"{name}应为 3 维浮点数组，实际 {getattr(a, 'dtype', type(a))} {np.shape(a)}")
        d = bowl - target
        return bool(np.all((d > self.lo) & (d < self.hi)))

    def push(self, bowl, target, grip):
        """第 j 步执行后的位置和这一步下发的夹爪命令（< 0 为开）→ C(j)。"""
        if isinstance(grip, (bool, np.bool_)) or not isinstance(grip, (numbers.Real, np.floating)):
            raise TypeError(f"夹爪命令应为一个实数，实际 {type(grip)}")
        self.frames.append(self._inside(bowl, target))               # 输入不对就在这里报错，不计步
        self.j += 1
        self.ok = self.j >= WINDOW - 1 and sum(self.frames) >= MAJORITY and bool(grip < 0)
        return self.ok


if __name__ == "__main__":
    z = np.zeros(3)
    r = RuleBOnline("flat_stove_1_cook_region", z + 0.01, z)
    assert [r.push(z + 0.01, z, -1.0) for _ in range(6)] == [False] * 3 + [True] * 3
    print("规则乙的在线写法自检通过：C(j) 最早在第 4 步成立（与离线写法的逐回合核对见 handoff_synth.py）")
