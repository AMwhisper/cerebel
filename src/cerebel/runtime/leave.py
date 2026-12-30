"""放完先退开（设计见 docs/gen2/leave.md 第 3 节和登记）：移位的四段前面加两段，横着走以前先松手，再从放下的地方直着往上离开。默认不装，没有入口用它。

    rep = LeaveFirst(Away(...))                                     # 移位器，代替 Repositioner
    mid = LeaveMiddle(..., repositioner=rep, ...)                   # 中间层，代替 HoldMiddle；只收 LeaveFirst

为什么：老四段的抬升只升到"现在的高度"和"起始区域的高度"里高的那个。东西放得高，手已经比起始区域高，抬升一步都不走，爪子还没张开就横着走了。

移位器只多记两样，都从高度来，不认物体、不认句子
  from_z  策略动完以后，第一次开始移位时手有多高；没有就是空
  past    竖直那段走过了没有。记成真只有三处：这里离开了；老四段的抬升那一相结束了（一开始就跳过的也算）；中间层自己放完抬手、升够了（passed）
  策略要发第一步的那一刻、新的一轮，两样都清掉（forget）；取消、停、继续、换，都不动它们
开始移位（start，查过在起始区域外才会叫到）
  抬高是 0，或者走过了          照老四段
  from_z 空着                   记成此刻的高
  from_z + up ≤ 起始区域的高    原来的抬升就够，照老四段。用双精度直接比，正好相等也算够
  已经升到差 near 以内          上回正好抬完就被取消：算走过了，照老四段
  不然                          先离开；松手、离开的步数从 0 数，水平位置、朝向锁在这一刻
离开
  open    停在这一刻的位姿，张爪，走 open_steps 步；开口已经有 wide 的跳过
  leave   直着升到 from_z + to，爪张着；每走完一步看升了多少（从 from_z 量），差 near 以内，或者满 steps 步，就走完了
          升够 least：走过了，当步从此刻的位姿起老四段（到了的段照旧跳过）。升不到：没退开（blocked），后面四段一步都不走，由中间层停住、交还、锁住
to = 0 的只松手：松完当步起老四段，不抬、不量、不会交还；开口够的，和没有这一条完全一样
每步的增量照 Repositioner.action，只换目标
"""
from dataclasses import dataclass

import numpy as np

from cerebel.runtime.pickwait import OPEN, HoldMiddle
from cerebel.runtime.reposition import Repositioner

LET, RISE = "open", "leave"                                         # 新加的两段，名字也写在移位那件事的 phase_steps 里


@dataclass(frozen=True)
class Away:
    """离开用的数。没有默认值：都由流程配置写明。"""
    up: float                                                       # 开始时的高度加上这么多还没超过起始区域的高度，就照旧（米）。0 = 整个关掉
    to: float                                                       # 真的离开时，升到开始时的高度以上多少（米）。0 = 只松手
    least: float                                                    # 至少真升多少才算退开（米）
    near: float                                                     # 离要升到的高度差多少以内算到了（米）
    wide: float                                                     # 两指开口有多大就不用松手（米）
    open_steps: int                                                 # 松手走几步
    steps: int                                                      # 离开最多走几步

    def __post_init__(self):
        if min(self.up, self.to) < 0 or min(self.near, self.wide) <= 0 or min(self.open_steps, self.steps) < 1:
            raise ValueError(f"要 up、to ≥ 0，near、wide > 0，步数 ≥ 1：{self}")
        if self.to and not 0 < self.least <= self.to:
            raise ValueError(f"要 0 < least ≤ to：{self}")


class LeaveFirst(Repositioner):
    def __init__(self, away, **kw):
        super().__init__(**kw)
        self.away = away
        self.stage, self.took = None, {}                            # 正在走新加的哪一段；这次两段各走了几步，没有离开的是空的
        self.forget()

    def forget(self):
        self.from_z, self.past = None, False

    def passed(self):
        """竖直那段走过了。抬高是 0 的什么都不记。"""
        self.past = self.away.up > 0

    # ---------------- 开始 ----------------
    def start(self, state, target_pos, target_quat):
        self.goal, self.stage, self.took, self.rise = (target_pos, target_quat), None, {}, None
        x, z = self.away, state["eef_pos"][2]
        if x.up > 0 and not self.past:
            if self.from_z is None:
                self.from_z = float(z)
            if self.from_z + x.up > target_pos[2]:
                shut = state["gripper_qpos"][0] - state["gripper_qpos"][1] < x.wide
                if x.to and z - self.from_z >= x.to - x.near:
                    self.passed()
                elif shut or x.to:
                    self.still = state["eef_pos"].copy(), state["eef_quat"].copy()
                    self.stage, self.took = LET if shut else RISE, {LET: 0, RISE: 0}
                    return True
        return self._four(state)

    def _four(self, state):
        """从此刻的位姿起老四段 → 要不要走。"""
        self.stage = None
        go = super().start(state, *self.goal)
        self.steps = {**self.took, **self.steps}                    # 离开过的那次才多两项
        return go

    # ---------------- 走 ----------------
    @property
    def phase_name(self):
        return self.stage or super().phase_name

    def _goal(self):
        if self.stage is None:
            return super()._goal()
        p, q = self.still
        return np.r_[p[:2], self.from_z + self.away.to if self.stage == RISE else p[2]], q

    def _advance(self, state):
        over = super()._advance(state)
        if self.phase > 0:
            self.passed()
        return over

    def _risen(self, state):
        """这一步走完 → (升了多少, 离开那段走完了没有)。"""
        up = float(state["eef_pos"][2]) - self.from_z
        return up, up >= self.away.to - self.away.near or self.took[RISE] + 1 >= self.away.steps

    def blocked(self, state):
        """这一步走完，离开那段到头了，可是没升够 → 升了多少；不是 → None。只看，不改。"""
        if self.stage != RISE:
            return None
        up, over = self._risen(state)
        return up if over and up < self.away.least else None

    def update(self, state):
        if self.stage is None:
            return super().update(state)
        if self.stage == LET:
            self.took[LET] += 1
            if self.took[LET] < self.away.open_steps:
                return False
            if self.away.to:
                self.stage = RISE
                return False
            return not self._four(state)
        up, over = self._risen(state)
        self.took[RISE] += 1
        if not over:
            return False
        self.rise = up
        if up < self.away.least:
            raise RuntimeError("没退开的要由中间层先截住")
        self.passed()
        return not self._four(state)

    def give_up(self, state):
        """没退开，停在这里：把最后这一步也数上。"""
        self.rise, _ = self._risen(state)
        self.took[RISE] += 1
        self.stage = None


class LeaveMiddle(HoldMiddle):
    """HoldMiddle 的规矩一条不改，只管三件事：告诉移位器什么时候算走过了、什么时候清掉；没退开的当步停住、交还、锁住（原因用现成的 not_clear）。
    离开过的那次移位，报的事和 start_checks 里 phase_steps 多两项，另加真升了多少（rise，只松手的是空）；没有离开的，和 HoldMiddle 报的一样。"""

    def __init__(self, *args, repositioner, **kw):
        if not isinstance(repositioner, LeaveFirst):
            raise TypeError(f"要配 LeaveFirst 用，收到 {type(repositioner).__name__}")
        super().__init__(*args, repositioner=repositioner, **kw)

    def reset(self, state, seed):
        super().reset(state, seed)
        self.repositioner.forget()

    def act(self):
        if self.hold is None:
            if not self.repositioning:
                self.repositioner.forget()                          # 策略要发这一步
            elif self.repositioner.stage is not None:
                return self.repositioner.action(self.state)
        return super().act()

    def _lifted(self):
        """放完抬手的最后一步：升够了就算走过了，要赶在接下一句以前。"""
        x = self.lift_off
        if self.lifting + 1 >= x.steps and float(self.state["eef_pos"][2]) - self.lifts[-1]["z"] >= x.least:
            self.repositioner.passed()
        return super()._lifted()

    def observe(self, state):
        rep = self.repositioner
        rise = rep.blocked(state) if self.hold is None and self.repositioning else None
        if rise is None:
            ev = super().observe(state)
            if ev is not None and ev.kind == "reposition" and rep.took:
                self.start_checks[-1]["rise"] = ev.info["rise"] = rep.rise
            return ev
        self.hist.push(state)                                       # 不经过 Cerebel.observe：它会先记成移位做完了
        self.state = state
        self.step += 1
        rep.give_up(state)
        self.repositioning = self.picking = False
        self._stop(OPEN)
        self.locked, self.lock = True, {"why": "not_clear", "rise": rise}
        return self._event("handback", **self.lock)


if __name__ == "__main__":
    from cerebel.evaluation import leave_synth
    leave_synth.main()
