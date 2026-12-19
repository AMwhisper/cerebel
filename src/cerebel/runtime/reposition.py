"""移到起始区域：固定的末端动作序列（抬升 → 水平移动 → 下降 → 调整朝向），不学习。"""
import numpy as np
from scipy.spatial.transform import Rotation


def angle_between(q1, q2):
    """两个 xyzw 四元数之间的夹角（弧度）。"""
    return float((Rotation.from_quat(q1) * Rotation.from_quat(q2).inv()).magnitude())


class Repositioner:
    """把末端移到一条指令的起始区域：固定的 OSC 增量动作，不学习。夹爪始终张开。

      lift     末端升到 max(当前高度, 目标高度)，水平位置不动
      move_xy  水平移到目标的 xy，高度不变
      lower    降到目标高度（开始时比目标高才有动作）
      rotate   转到目标朝向，位置保持在目标
    前三相保持开始时的朝向。每一相在误差 < pos_tol（rotate：夹角 < ang_tol）或满 max_phase_steps 步后进入下一相。
    已知局限：OSC 只控制末端、不控制关节构型。从手伸得很远的姿态（如"打开中层抽屉"结束时）往回收，
    可能把肘关节拉直到限位（奇异位形）而卡住，到不了起始区域；结果里记录移位后的距离（见 CLAUDE.md）。
    每步的位置增量 = 误差（模长最多 max_speed 米），旋转增量 = 轴角误差（最多 max_rot 弧度，世界坐标系左乘，
    与 robosuite OSC 的 set_goal_orientation 一致），再按 OSC 的动作尺度换算：动作 1.0 对应 pos_scale 米 / rot_scale 弧度。
    状态里的 eef_quat 与目标朝向来自同一个量（robot0_eef_quat），它与 OSC 控制的坐标系之间的固定偏差在相对旋转里抵消。
    """
    PHASES = ("lift", "move_xy", "lower", "rotate")

    def __init__(self, pos_scale, rot_scale, max_speed=0.05, max_rot=0.5, pos_tol=0.005,
                 ang_tol=np.radians(2.0), max_phase_steps=60):
        self.pos_scale, self.rot_scale = pos_scale, rot_scale
        self.max_speed, self.max_rot, self.pos_tol, self.ang_tol = max_speed, max_rot, pos_tol, ang_tol
        self.max_phase_steps = max_phase_steps

    def params(self):
        return {k: float(getattr(self, k)) for k in
                ("pos_scale", "rot_scale", "max_speed", "max_rot", "pos_tol", "ang_tol", "max_phase_steps")}

    def start(self, state, target_pos, target_quat):
        """开始移位。返回 False 表示已经在目标处（不需要动作）。"""
        self.target_pos, self.target_quat = np.asarray(target_pos, float), np.asarray(target_quat, float)
        p = state["eef_pos"]
        self.hold_xy, self.hold_z = p[:2].copy(), max(p[2], self.target_pos[2])
        self.hold_quat = state["eef_quat"].copy()
        self.phase, self.phase_steps, self.steps = 0, 0, {k: 0 for k in self.PHASES}
        return not self._advance(state)

    @property
    def phase_name(self):
        return self.PHASES[self.phase] if self.phase < len(self.PHASES) else "finished"

    def _goal(self):
        """当前相的目标位置与目标朝向。"""
        t = self.target_pos
        return {"lift": (np.r_[self.hold_xy, self.hold_z], self.hold_quat),
                "move_xy": (np.r_[t[:2], self.hold_z], self.hold_quat),
                "lower": (t, self.hold_quat),
                "rotate": (t, self.target_quat)}[self.phase_name]

    def _reached(self, state):
        p, (g, gq) = state["eef_pos"], self._goal()
        name = self.phase_name
        if name in ("lift", "lower"):
            return abs(p[2] - g[2]) < self.pos_tol
        if name == "move_xy":
            return np.linalg.norm(p[:2] - g[:2]) < self.pos_tol
        return angle_between(gq, state["eef_quat"]) < self.ang_tol

    def _advance(self, state):
        """跳过已经达到的相（或步数用完的相）；全部完成时返回 True。"""
        while self.phase < len(self.PHASES) and (self._reached(state) or self.phase_steps >= self.max_phase_steps):
            self.phase, self.phase_steps = self.phase + 1, 0
        return self.phase >= len(self.PHASES)

    def action(self, state):
        """当前相的 7 维 OSC 动作：[Δ位置 3, Δ朝向（轴角）3, 夹爪 -1（张开）]。"""
        g, gq = self._goal()
        dp = g - state["eef_pos"]
        n = np.linalg.norm(dp)
        dp = dp if n <= self.max_speed else dp * self.max_speed / n
        dr = (Rotation.from_quat(gq) * Rotation.from_quat(state["eef_quat"]).inv()).as_rotvec()
        a = np.linalg.norm(dr)
        dr = dr if a <= self.max_rot else dr * self.max_rot / a
        return np.r_[dp / self.pos_scale, dr / self.rot_scale, -1.0]

    def update(self, state):
        """执行一步之后调用：计数，必要时进入下一相；全部完成时返回 True。"""
        self.steps[self.phase_name] += 1
        self.phase_steps += 1
        return self._advance(state)
