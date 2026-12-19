"""控制适配层：中间层输出的动作命令 → 环境的控制命令（只依赖 numpy）。

    adapter = ControlAdapter(policy_spec, scene.control_spec)
    command = adapter(mid.act(), state)          # state：运行循环持有的、环境最新返回的状态
    state = scene.step(command)
    adapter.pop_stats()                          # 每个回合结束时取走统计（命令数、超出范围的命令数、最大绝对值）

中间层输出三种命令（cerebel.protocols）：
  PolicyAction  策略输出的一步动作，处在策略的动作空间（policy_spec 描述）里
  EefDelta      末端增量，米 / 轴角弧度，夹爪 [-1 张开, +1 闭合]（如 Repositioner 的固定动作）
  EefTarget     末端目标位姿，基座系（frame 必须是 "base"），位置米、朝向 xyzw、夹爪 [-1, +1]
环境的控制空间（env_spec.kind）：
  eef_delta     归一化的末端增量（LIBERO 增量模式）
  eef_target    末端目标位姿 [位置 3, 朝向轴角 3, 夹爪 1]，在 env_spec.rot_frame（LIBERO 绝对模式是基座系）里；
                末端的约定与 State 相同（eef_pos 的点、eef_quat 的刚体），环境自己换到它的控制器跟踪的那个点 / 刚体
换算规则：
  PolicyAction：两个规格完全相同 → 原样返回同一个数组（不做任何运算，逐位不变）；
                控制频率不同 → 报错（动作的含义与频率有关，不是缩放能解决的）；
                eef_delta → eef_delta（坐标系相同）：位置、朝向按尺度换算，夹爪按约定线性映射；
                eef_delta → eef_target：用当前状态（state 的 eef_pos、eef_quat）换算成目标，规则同 cerebel.actions.delta_target：
                  先截断到 [-limit, limit]，p* = p + pos_scale·a_pos，R* = Exp(rot_scale·a_rot)·R（世界系左乘）；
                  旋转三维恰好全为 0 时 R* 沿用这个适配层上一次给出的目标朝向（与 robosuite 增量模式相同；没有上一次时用当前朝向）；
                eef_target（策略输出 6D 朝向的目标位姿，rot6d）→ eef_target：解码成目标位姿，换到环境的坐标系；
                其他组合还没有实现，报错。
  EefDelta：    环境是归一化的末端增量 → [dpos / pos_scale, drot / rot_scale, 夹爪]，夹爪从 [-1, +1] 线性映射到环境的约定；
                环境是 eef_target → 用当前状态换算成目标（同上，旋转全零时沿用上一次的目标朝向）；
                增量的坐标系必须与环境（eef_delta）或状态（eef_target，世界系）相同，否则报错。
  EefTarget：   frame 必须是 "base"；环境是 eef_target → 换到环境的坐标系直接给；环境是 eef_delta → 还没有实现，报错。
坐标系：基座系 ↔ 世界系用 state_spec 的 base_pos / base_quat（一般的齐次变换，cerebel.actions.to_base / to_world）。
有状态：适配层记住上一次给出的目标朝向（旋转全零的例外要用）；每个回合开始前调用 reset()（或者每个回合新建一个适配层）。
夹爪：ControlSpec.gripper =（张开，闭合）对应的命令值；约定相同时不做运算，不同时线性映射（张开对张开、闭合对闭合）。
超出范围：适配层不截断命令（透传必须逐位不变），只统计——每条命令里有任何一维超出 [-limit, limit] 就记一次，
          连同最大绝对值一起由 pop_stats() 交给运行入口写进记录；超出的部分由环境自己截断（robosuite 的 OSC 就是这样）。
"""
import numpy as np

from cerebel.actions import delta_target, exp_so3, log_so3, quat_to_mat, rot6d_to_mat, to_base, to_world
from cerebel.protocols import BASE, WORLD, ControlSpec, EefDelta, EefTarget, PolicyAction, StateSpec

# LIBERO-Goal 示教数据的动作空间（robosuite OSC_POSE 的默认配置：动作 1.0 = 5 厘米 / 0.5 弧度，20 Hz，取值范围 ±1）。
# 现有的 checkpoint 没有记录动作空间，用它；以后训练时把动作空间存进 checkpoint。
LIBERO_OSC_ACTIONS = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5, hz=20.0)
# 末端目标位姿的动作空间（train_libero.py --action_space eef_target）：基座系 [位置 3（米）, 朝向 6D 6, 夹爪 1]。
EEF_TARGET_ACTIONS = ControlSpec(kind="eef_target", dim=10, pos_scale=1.0, rot_scale=1.0, rot_frame=BASE, hz=20.0,
                                 limit=float("inf"), rot_repr="rot6d")
CANONICAL_GRIPPER = (-1.0, 1.0)   # EefDelta / EefTarget 的夹爪约定：-1 张开，+1 闭合


def map_gripper(g, src, dst):
    """夹爪命令从约定 src =（张开, 闭合）线性映射到 dst；约定相同时原样返回。"""
    if tuple(src) == tuple(dst):
        return g
    (s0, s1), (d0, d1) = src, dst
    return d0 + (g - s0) * (d1 - d0) / (s1 - s0)


class ControlAdapter:
    def __init__(self, policy_spec: ControlSpec, env_spec: ControlSpec, state_spec: StateSpec | None = None):
        """state_spec：环境的状态规格（基座位姿）；换算到 / 从基座系时必须给。"""
        self.policy_spec, self.env_spec, self.state_spec = policy_spec, env_spec, state_spec
        self._prev_R = None                             # 上一次给出的目标朝向（世界系，State 的 eef 约定）
        self.pop_stats()

    def reset(self):
        """回合开始：忘掉上一次的目标朝向。"""
        self._prev_R = None

    def __call__(self, cmd, state=None):
        """动作命令 → 环境的控制命令（np.ndarray，env_spec 描述的空间）。state 是环境最新的状态（目标位姿换算时要用）。"""
        if isinstance(cmd, PolicyAction):
            out = self._from_policy(cmd.vec, state)
        elif isinstance(cmd, EefDelta):
            out = self._from_eef_delta(cmd, state)
        elif isinstance(cmd, EefTarget):
            out = self._from_eef_target(cmd)
        else:
            raise TypeError(f"不认识的动作命令：{type(cmd).__name__}")
        self._count(out)
        return out

    def pop_stats(self):
        """取走并清零统计：{"commands": 命令数, "out_of_range": 有维度超出 [-limit, limit] 的命令数, "max_abs": 最大绝对值}。"""
        s = getattr(self, "_stats", None)
        self._stats = {"commands": 0, "out_of_range": 0, "max_abs": 0.0}
        return s

    def _count(self, out):
        m = float(np.max(np.abs(out)))                  # 只读，不改命令
        self._stats["commands"] += 1
        self._stats["out_of_range"] += m > self.env_spec.limit
        self._stats["max_abs"] = max(self._stats["max_abs"], m)

    def _from_policy(self, vec, state):
        p, e = self.policy_spec, self.env_spec
        if p == e:
            return vec                                  # 同一个数组，不做任何运算
        if p.hz != e.hz:
            raise NotImplementedError(f"控制频率不同（策略 {p.hz} Hz，环境 {e.hz} Hz）：不是缩放能解决的")
        v = np.asarray(vec, dtype=np.float64)
        if (p.kind, e.kind) == ("eef_delta", "eef_delta") and (p.dim, p.rot_frame) == (e.dim, e.rot_frame):
            return np.r_[v[:3] * (p.pos_scale / e.pos_scale), v[3:6] * (p.rot_scale / e.rot_scale),
                         map_gripper(v[6], p.gripper, e.gripper)]
        if (p.kind, e.kind) == ("eef_delta", "eef_target") and p.dim == 7 and p.rot_frame == WORLD:
            a = np.clip(v[:6], -p.limit, p.limit) / p.limit   # delta_target 按 [-1, 1] 截断与缩放
            pos, R = self._current(state)
            pt, Rt, _ = delta_target(pos, R, a, self._prev_R, p.pos_scale * p.limit, p.rot_scale * p.limit)
            return self._emit_world(pt, Rt, map_gripper(v[6], p.gripper, CANONICAL_GRIPPER))
        if (p.kind, e.kind) == ("eef_target", "eef_target") and p.rot_repr == "rot6d" and p.dim == 10:
            R = rot6d_to_mat(v[3:9])
            pw, Rw = self._frame_to_world(v[:3], R, p.rot_frame)
            return self._emit_world(pw, Rw, map_gripper(v[9], p.gripper, CANONICAL_GRIPPER))
        raise NotImplementedError(f"策略的动作空间 {p} 到环境的控制空间 {e} 的换算还没有实现")

    def _from_eef_delta(self, cmd, state):
        e = self.env_spec
        if e.kind == "eef_target":
            if cmd.frame != WORLD:
                raise NotImplementedError(f"坐标系换算还没有实现：增量在 {cmd.frame}，状态在 {WORLD}")
            pos, R = self._current(state)
            drot = np.asarray(cmd.drot, dtype=np.float64)
            Rt = (np.array(self._prev_R if self._prev_R is not None else R) if np.all(drot == 0.0)
                  else exp_so3(drot) @ R)
            return self._emit_world(pos + np.asarray(cmd.dpos, dtype=np.float64), Rt, cmd.gripper)
        if e.kind != "eef_delta":
            raise NotImplementedError(f"末端增量到 {e.kind} 的换算还没有实现")
        if cmd.frame != e.rot_frame:
            raise NotImplementedError(f"坐标系换算还没有实现：命令在 {cmd.frame}，环境在 {e.rot_frame}")
        return np.r_[cmd.dpos / e.pos_scale, cmd.drot / e.rot_scale, map_gripper(cmd.gripper, CANONICAL_GRIPPER, e.gripper)]

    def _from_eef_target(self, cmd):
        if cmd.frame != BASE:
            raise NotImplementedError(f"EefTarget 必须在基座系（frame=\"{BASE}\"），收到 {cmd.frame}")
        if self.env_spec.kind != "eef_target":
            raise NotImplementedError(f"末端目标位姿到 {self.env_spec.kind} 的换算还没有实现")
        pw, Rw = self._frame_to_world(cmd.pos, quat_to_mat(cmd.quat), BASE)
        return self._emit_world(pw, Rw, cmd.gripper)

    # ---------------- 目标位姿 ----------------
    def _current(self, state):
        if state is None:
            raise ValueError("换算成目标位姿要用当前状态（eef_pos、eef_quat），state 不能是 None")
        return np.asarray(state["eef_pos"], dtype=np.float64), quat_to_mat(state["eef_quat"])

    def _base(self):
        s = self.state_spec
        if s is None or s.base_pos is None or s.base_quat is None:
            raise ValueError("换算到 / 从基座系要用基座位姿：ControlAdapter(..., state_spec=环境的 state_spec)")
        if s.frame != WORLD:
            raise NotImplementedError(f"状态在 {s.frame} 里，还没有实现")
        return s.base_pos, s.base_quat

    def _frame_to_world(self, pos, R, frame):
        if frame == WORLD:
            return np.asarray(pos, dtype=np.float64), np.asarray(R, dtype=np.float64)
        if frame == BASE:
            return to_world(pos, R, *self._base())
        raise NotImplementedError(f"坐标系 {frame} 还没有实现")

    def _emit_world(self, pw, Rw, gripper):
        """世界系目标 (pw, Rw)、夹爪（-1 张开 / +1 闭合）→ 环境的命令 [位置, 轴角, 夹爪]（在 env_spec.rot_frame 里）。"""
        e = self.env_spec
        self._prev_R = np.array(Rw)
        if e.rot_frame == BASE:
            p, R = to_base(pw, Rw, *self._base())
        elif e.rot_frame == WORLD:
            p, R = pw, Rw
        else:
            raise NotImplementedError(f"环境的坐标系 {e.rot_frame} 还没有实现")
        return np.r_[p, log_so3(R), map_gripper(gripper, CANONICAL_GRIPPER, e.gripper)]
