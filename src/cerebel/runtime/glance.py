"""看一眼肘（设计见 docs/gen2/elbow.md 第 3 节和登记）：放完先退开（runtime/leave.py）的规矩一条不改，只在直着往上的那一段里多看一眼。默认不装，没有入口用它。

    rep = GlanceFirst(Away(...), Look(...))                         # 移位器，代替 LeaveFirst
    mid = GlanceMiddle(..., repositioner=rep, ...)                  # 中间层，代替 LeaveMiddle；只收 GlanceFirst

为什么：手臂快伸直的时候再往上抬，肘会翻过最直的那一点，手就回不来了。抬到一半先看还剩多少余量，够就不抬了，马上走。

余量由机器人那边报，状态里多两个数；这里只拿它和自己的线比，不知道是哪台臂、哪个关节
  arm_slack     手臂离伸直还差多少（弧度，带符号：正的还没到，负的已经翻过去）
  arm_slack_ok  读得到没有（真假）
那一眼
  什么时候看  往上那一段里，走完一步、升了多少（从 from_z 量）第一次不小于 at 的那一步。一次离开只看一次；重新开始移位（start）才算新的一次；停、继续不动它
  看了怎样    need 给了：两个数都在、标着读得到、是有限的数、不小于 need，才算够。need 空着：不看那两个数，一律算够
              够    这一段到此为止，算走过了，当步从此刻的位姿起老四段（到了的段照旧跳过，比起始区域低的照旧先抬）
              不够  照原样接着往上，这次离开里不再看
              这一段本来就在这一步走完的，照原样；那一眼看出什么照记
  at、need 都空着：和 LeaveFirst 完全一样。away.up = 0：和老移位器完全一样
记两样，每次开始移位时清掉
  glance  那一眼：第几步的状态（step）、升了多少（rise）、余量（slack）、读得到没有（ok）、选了走没有（go）。没有看过是空。不看余量的那种，slack、ok 是空；余量不是有限的数、缺哪个键，哪一项写空
  why     往上那一段为什么走完：WHY 里的一种。没有走完是空
移完了的，报的事和 start_checks 多一项 glance；没有看过的，一个字段都不多。why 不写进报的事
"""
import math
from dataclasses import dataclass

import numpy as np

from cerebel.runtime.leave import RISE, LeaveFirst, LeaveMiddle

WHY = SPARE, RISEN, NEAR, FULL, STUCK = "spare", "risen", "near", "steps", "stuck"      # 看了够；升够就走；差 near 以内；满步数；没退开


@dataclass(frozen=True)
class Look:
    """那一眼用的数。没有默认值：都由流程配置写明。"""
    at: float | None                                                # 第一次升到多少时看（米）。空 = 不看
    need: float | None                                              # 余量不小于多少才算够（弧度）。空 = 不管余量，升够就走

    def __post_init__(self):
        if self.at is None and self.need is not None:
            raise ValueError(f"不看，却给了线：{self}")
        if not all(v is None or math.isfinite(v) for v in (self.at, self.need)):
            raise ValueError(f"要有限的数：{self}")


def number(v):
    """是有限的实数 → 它；别的（缺的、空值、无穷、不是数的）→ None。"""
    return float(v) if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(v) else None


class GlanceFirst(LeaveFirst):
    def __init__(self, away, look, **kw):
        super().__init__(away, **kw)
        if look.at is not None and not away.least <= look.at <= away.to:
            raise ValueError(f"看的高度要在 least 和 to 之间：{look}，{away}")
        self.look, self.glance, self.why = look, None, None

    def start(self, state, target_pos, target_quat):
        self.glance = self.why = None
        return super().start(state, target_pos, target_quat)

    def update(self, state):
        if self.stage != RISE:
            return super().update(state)
        up, over = self._risen(state)
        if self.look.at is not None and self.glance is None and up >= self.look.at:
            self.glance = self._see(state, up)
            if self.glance["go"] and not over:
                self.why = RISEN if self.look.need is None else SPARE
                self.took[RISE] += 1
                self.rise = up
                self.passed()
                return not self._four(state)
        if over:
            self.why = NEAR if up >= self.away.to - self.away.near else FULL
        return super().update(state)

    def _see(self, state, up):
        """看这一眼。只看，不改 state；step 由中间层填。"""
        if self.look.need is None:
            return {"step": None, "rise": up, "slack": None, "ok": None, "go": True}
        slack, ok = number(state.get("arm_slack")), state.get("arm_slack_ok")
        ok = bool(ok) if isinstance(ok, (bool, np.bool_)) else None
        return {"step": None, "rise": up, "slack": slack, "ok": ok, "go": bool(ok and slack is not None and slack >= self.look.need)}

    def give_up(self, state):
        super().give_up(state)
        self.why = STUCK


class GlanceMiddle(LeaveMiddle):
    """LeaveMiddle 的规矩一条不改，只多记：那一眼看的是第几步的状态；移完了的那次，报的事和 start_checks 多一项 glance。"""

    def __init__(self, *args, repositioner, **kw):
        if not isinstance(repositioner, GlanceFirst):
            raise TypeError(f"要配 GlanceFirst 用，收到 {type(repositioner).__name__}")
        super().__init__(*args, repositioner=repositioner, **kw)

    def observe(self, state):
        ev, g = super().observe(state), self.repositioner.glance
        if g is not None and g["step"] is None:
            g["step"] = self.step
        if ev is not None and ev.kind == "reposition" and g is not None:
            self.start_checks[-1]["glance"], ev.info["glance"] = dict(g), dict(g)
        return ev


if __name__ == "__main__":
    from cerebel.evaluation import elbow_synth
    elbow_synth.main()
