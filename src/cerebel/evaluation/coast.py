"""顺着停（L）的接线：只管"滑、锁"的一个部件，套在现有的两种停法外面（设计见 docs/gen2/coast.md 第 3 节和登记）。runtime/、F、I、J、K 的文件和现在的入口、流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

Coast       部件，放在 Pausable（或它的子类）前面。喊停以后先滑，停稳了再锁：
              每次发命令以前看最近两帧真的状态，手这一步走不到 SLOW 米、而且转不到 TURN 度，就锁住此刻实测的位姿；已经滑了 SLIDE 步也锁。不然这一步平移 0，转动绕 z 轴 TINY 弧度，爪子 0
              喊停那一刻就够慢的，当场锁，滑 0 步；开局的第一次停，两帧是同一个状态，自然是 0 步。锁住以后和原来的一样
              coasts  每次停一行：s 喊停，q 锁住，r 继续，n 滑了几步，slow 锁的那一刻够不够慢（滑满 SLIDE 步才锁的可能不够）
              on = False 就是原来的停法，逐位相同；只在实验里核对用，不是产品开关
CoastPause  甲：Coast + Pausable
CoastBlur   乙：Coast + K 的 Blur。想挪多少、目的地的偏差只在 q 量，喊停那一刻不量；实际挪了多少 = 手在 r 的位置 − 在 q 的位置，滑走的不记账；锁住以后先发一次命令再查到位没有，40 步从锁住那一刻数
              moves 每行另加 s、q、r、n、slow；step 还是喊停的 s，held 还是一共停了几步，before 是 q 那一刻的位置
取消、换没有核过，开着的时候不支持。
"""
import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.evaluation import blur as bl
from cerebel.evaluation.align_design import ALIGN, GOAL, MOST, NEAR
from cerebel.evaluation.align_design import SLOW as SETTLED
from cerebel.evaluation.coast_design import SLIDE, SLOW, TINY, TURN
from cerebel.evaluation.stopgo import run_basic
from cerebel.protocols import EefDelta
from cerebel.runtime.pause import PAUSED, Pausable


class Coast:
    on = True

    def reset(self, state, seed):
        self.coasts = []
        super().reset(state, seed)

    def _leave(self):
        super()._leave()
        self.slid, self.free = 0, False                             # 这次停滑了几步；这一步是不是还在滑

    def still(self):
        """手上一步走得、转得都够慢了。"""
        a, b = list(self.core.hist.frames)[-2:]
        turn = np.degrees((Rotation.from_quat(b["eef_quat"]) * Rotation.from_quat(a["eef_quat"]).inv()).magnitude())
        return bool(np.linalg.norm(b["eef_pos"] - a["eef_pos"]) < SLOW and turn < TURN)

    # ---------------- 停 ----------------
    def _pause(self, voided):
        if self.mode != PAUSED:
            self.coasts.append({"s": self.step, "q": None, "r": None, "n": None, "slow": None})
        self.halt(voided)

    def halt(self, voided):
        super()._pause(voided)

    def _lock_pose(self):
        """停着的时候每步都会叫到；还没锁的，这时决定这一步滑不滑。"""
        if self.pose is not None:
            return
        slow = self.still()
        self.free = self.on and self.mode == PAUSED and self.slid < SLIDE and not slow
        super()._lock_pose()                                        # 还在滑的也先填上：act 接着就要用，用完再拿掉
        if not self.free and self.mode == PAUSED:
            self.coasts[-1].update(q=self.step, n=self.slid, slow=slow)
            self.locked()

    def locked(self):
        """刚锁住。"""

    def act(self):
        cmd = super().act()
        if not (self.own and self.free):
            return cmd
        self.pose, self.slid = None, self.slid + 1
        return EefDelta(dpos=np.zeros(3), drot=np.array([0.0, 0.0, TINY]), gripper=0.0)

    def _go(self, doing, switched, voided):
        self.coasts[-1]["r"] = self.step
        super()._go(doing, switched, voided)

    # ---------------- 没有核过的 ----------------
    def _cancel(self, voided):
        self._only_off("取消")
        super()._cancel(voided)

    def _switch(self, text, voided):
        self._only_off("换")
        super()._switch(text, voided)

    def _only_off(self, what):
        if self.on:
            raise RuntimeError(f"顺着停没有核过{what}")


class CoastPause(Coast, Pausable):
    """甲。"""


class CoastPauseOff(CoastPause):
    on = False


class CoastBlur(Coast, bl.Blur):
    """乙。"""

    def halt(self, voided):
        if not self.on or self.mode == PAUSED:
            super().halt(voided)                                    # J 原来的：一喊停就量
        else:
            Pausable._pause(self, voided)                           # 只停，不量；锁住的时候 locked 再量

    def locked(self):
        """锁住的那一刻：量目的地的偏差、想挪多少，照 J 在喊停那一刻做的那几样，一样不多。"""
        if not self.on:
            return
        which, (p, q), want, s = self.left[0], self.pose, np.zeros(2), self.coasts[-1]["s"]
        if which == GOAL:
            self.off[GOAL] = self.measure(GOAL, self.core.state)
        if self.way == ALIGN:
            want = self.off[which] - self.shift
            self.pose = np.r_[p[:2] + want, p[2]], q
        self.last, self.near = p.copy(), False
        self.moves.append({"which": which, "step": s, "lift": self.lift, "queue": len(self.core.queue), "before": p.tolist(), "want": want.tolist(), "held": None, "after": None, "got": None, "near": None})

    def _unpause(self):
        super()._unpause()
        self.moves[-1].update(self.coasts[-1])

    def settle(self, state):
        if self.pose is None:                                       # 还在滑
            return
        if self.slid == 0:
            return super().settle(state)
        p = state["eef_pos"]
        self.near = bool(np.linalg.norm(p[:2] - self.pose[0][:2]) < NEAR and np.linalg.norm(p - self.last) < SETTLED)
        self.last = p.copy()
        if self.held - self.slid >= MOST or self.held >= self.least and self.near:
            self.unpause()


class CoastBlurOff(CoastBlur):
    on = False


def run_one(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=CoastPause):
    """甲的一局，照 run_basic 的"停后重算"（支 C）；结果另加 coast。"""
    made = []

    def make(*a, **kw):
        made.append(cls(*a, **kw))
        return made[-1]
    r = run_basic(scene, kit, task, text, goals, init, fixtures, log, make)
    return dict(r, coast=made[0].coasts)


def run_two(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=CoastBlur):
    """乙的一局，照 K 的 blur.run → (结果, 每次采样喂的三样)。"""
    return bl.run(scene, kit, task, text, goals, init, fixtures, log, cls)


if __name__ == "__main__":
    from cerebel.evaluation import coast_synth
    coast_synth.main()
