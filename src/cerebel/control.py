"""控制适配层：中间层输出的动作命令 → 环境的控制命令（只依赖 numpy）。

    adapter = ControlAdapter(policy_spec, scene.control_spec)
    command = adapter(mid.act(), state)          # state：运行循环持有的、环境最新返回的状态
    state = scene.step(command)
    adapter.pop_stats()                          # 每个回合结束时取走统计（命令数、超出范围的命令数、最大绝对值）

中间层输出三种命令（cerebel.protocols）：
  PolicyAction  策略输出的一步动作，处在策略的动作空间（policy_spec 描述）里
  EefDelta      末端增量，米 / 轴角弧度，夹爪 [-1 张开, +1 闭合]（如 Repositioner 的固定动作）
  EefTarget     末端目标位姿（以后用）
换算规则：
  PolicyAction：两个规格完全相同 → 原样返回同一个数组（不做任何运算，逐位不变）；
                都是归一化的末端增量、控制频率与坐标系相同 → 位置、朝向按尺度换算，夹爪按约定线性映射；
                控制频率不同 → 报错（动作的含义与频率有关，不是缩放能解决的）；其他组合还没有实现，报错。
  EefDelta：    环境是归一化的末端增量 → [dpos / pos_scale, drot / rot_scale, 夹爪]，夹爪从 [-1, +1] 线性映射到环境的约定；
                坐标系必须与环境相同（现在都是世界系，不做坐标系换算），否则报错。
  EefTarget：   还没有实现，报错（以后：增量控制的环境用当前末端位姿换算成增量，接受目标位姿的环境直接给）。
夹爪：ControlSpec.gripper =（张开，闭合）对应的命令值；约定相同时不做运算，不同时线性映射（张开对张开、闭合对闭合）。
超出范围：适配层不截断命令（透传必须逐位不变），只统计——每条命令里有任何一维超出 [-limit, limit] 就记一次，
          连同最大绝对值一起由 pop_stats() 交给运行入口写进记录；超出的部分由环境自己截断（robosuite 的 OSC 就是这样）。
"""
import numpy as np

from cerebel.protocols import ControlSpec, EefDelta, EefTarget, PolicyAction

# LIBERO-Goal 示教数据的动作空间（robosuite OSC_POSE 的默认配置：动作 1.0 = 5 厘米 / 0.5 弧度，20 Hz，取值范围 ±1）。
# 现有的 checkpoint 没有记录动作空间，用它；以后训练时把动作空间存进 checkpoint。
LIBERO_OSC_ACTIONS = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5, hz=20.0)
CANONICAL_GRIPPER = (-1.0, 1.0)   # EefDelta / EefTarget 的夹爪约定：-1 张开，+1 闭合


def map_gripper(g, src, dst):
    """夹爪命令从约定 src =（张开, 闭合）线性映射到 dst；约定相同时原样返回。"""
    if tuple(src) == tuple(dst):
        return g
    (s0, s1), (d0, d1) = src, dst
    return d0 + (g - s0) * (d1 - d0) / (s1 - s0)


class ControlAdapter:
    def __init__(self, policy_spec: ControlSpec, env_spec: ControlSpec):
        self.policy_spec, self.env_spec = policy_spec, env_spec
        self.pop_stats()

    def __call__(self, cmd, state=None):
        """动作命令 → 环境的控制命令（np.ndarray，env_spec 描述的空间）。state 是环境最新的状态（目标位姿换算时要用）。"""
        if isinstance(cmd, PolicyAction):
            out = self._from_policy(cmd.vec)
        elif isinstance(cmd, EefDelta):
            out = self._from_eef_delta(cmd)
        elif isinstance(cmd, EefTarget):
            raise NotImplementedError("末端目标位姿（EefTarget）的换算还没有实现")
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

    def _from_policy(self, vec):
        p, e = self.policy_spec, self.env_spec
        if p == e:
            return vec                                  # 同一个数组，不做任何运算
        if p.hz != e.hz:
            raise NotImplementedError(f"控制频率不同（策略 {p.hz} Hz，环境 {e.hz} Hz）：不是缩放能解决的")
        if (p.kind, e.kind) == ("eef_delta", "eef_delta") and (p.dim, p.rot_frame) == (e.dim, e.rot_frame):
            v = np.asarray(vec, dtype=np.float64)
            return np.r_[v[:3] * (p.pos_scale / e.pos_scale), v[3:6] * (p.rot_scale / e.rot_scale),
                         map_gripper(v[6], p.gripper, e.gripper)]
        raise NotImplementedError(f"策略的动作空间 {p} 到环境的控制空间 {e} 的换算还没有实现")

    def _from_eef_delta(self, cmd):
        e = self.env_spec
        if e.kind != "eef_delta":
            raise NotImplementedError(f"末端增量到 {e.kind} 的换算还没有实现")
        if cmd.frame != e.rot_frame:
            raise NotImplementedError(f"坐标系换算还没有实现：命令在 {cmd.frame}，环境在 {e.rot_frame}")
        return np.r_[cmd.dpos / e.pos_scale, cmd.drot / e.rot_scale, map_gripper(cmd.gripper, CANONICAL_GRIPPER, e.gripper)]
