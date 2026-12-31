"""Cerebel 的接口：上层、中间层、环境之间传递的数据类型与协议。

只依赖 numpy 与 typing：不 import torch、LIBERO、MuJoCo、h5py、rclpy。上层、中间层、环境、以后的传输层（如 ROS2 桥）
都按这里的定义对接；满足协议就能替换（typing.Protocol 是结构化类型，不需要继承）。

    上层 Planner ── Command ──▶ 中间层 MiddleLayer ── 动作命令 ──▶ 控制适配层 ──▶ 环境 Scene
         ▲                          │    ▲                                           │
         └────────── Event ─────────┘    └─────────── State（数值状态）◀────────────┘

坐标系：现在一律是世界坐标系（LIBERO 的 MuJoCo 世界系），四元数 xyzw。StateSpec 记下机器人基座的位姿，
EefDelta / EefTarget 带 frame 字段——为以后换成基座坐标系、跨机械臂留出位置；现在不做任何换算。
"""
from dataclasses import dataclass
from typing import Any, Protocol, TypedDict

import numpy as np

WORLD = "world"            # 世界坐标系
BASE = "base"              # 机器人基座坐标系（EefTarget 用它）


# ======================================================================
# 状态与控制规格
# ======================================================================
class State(TypedDict):
    """环境 → 中间层的数值状态（快感知 + 本体）。键名与形状是固定约定；元素的顺序和名字由 StateSpec 给出。

    下面这些键每个环境都要有；还可以有额外的键（以后的力、触觉等接触类传感器）。
    中间层用哪些键由策略的 ModalitySpec（cerebel.interface）决定，用不到的键忽略。
    状态只有一个来源，就是环境：运行循环持有环境最新返回的这一份，中间层不对外提供状态。
    """
    obj_pos: np.ndarray       # (N_obj, 3)   物体位置，米
    obj_quat: np.ndarray      # (N_obj, 4)   物体朝向，xyzw
    site_pos: np.ndarray      # (N_site, 3)  标记点位置，米（设施上的语义位置，随活动部件移动）
    fixture_qpos: np.ndarray  # (N_joint,)   设施关节，米（滑动）/ 弧度（转动）
    eef_pos: np.ndarray       # (3,)         末端位置，米
    eef_quat: np.ndarray      # (4,)         末端朝向，xyzw
    gripper_qpos: np.ndarray  # (2,)         夹爪两指位置，米
    # 可以有的键：arm_slack     手臂离伸直还差多少，弧度，带符号：正的还没到，负的已经翻过去。由机器人那边报（envs/libero/slack.py）
    # 可以有的键：arm_slack_ok  上面那个数读得到没有（真假）；没有这两个键，或者读不到，都不影响别的（runtime/glance.py）


@dataclass(frozen=True)
class StateSpec:
    """状态里各元素的名字、顺序与坐标约定。"""
    objects: tuple            # 物体名，顺序同 obj_pos
    sites: tuple              # 标记点名，顺序同 site_pos
    joints: tuple             # 设施关节名，顺序同 fixture_qpos
    joint_kinds: tuple        # 每个关节 "slide" / "hinge"
    frame: str = WORLD        # 状态里位置、朝向所在的坐标系
    quat_order: str = "xyzw"
    base_pos: tuple | None = None    # 机器人基座在 frame 里的位置（米）；末端目标位姿（EefTarget，基座系）换算时用
    base_quat: tuple | None = None   # 机器人基座在 frame 里的朝向（xyzw）
    # TCP 偏移（xyzw）：控制器跟踪的工具中心点（TCP）的朝向相对于 eef_quat 所描述的那个刚体（法兰 / 手部）的固定旋转，
    # R_tcp = R_eef · R(tcp_offset)。eef_pos 已经是 TCP 的位置，所以只有旋转。对应真实机械臂控制器里配置的 TCP 偏移（工具坐标系）。
    # LIBERO 的 Panda：eef_quat 是 robot0_right_hand 的朝向，控制器跟踪 gripper0_grip_site，绕 z 转 −90°（specs.TCP_OFFSET_QUAT）。
    tcp_offset: tuple | None = None


@dataclass(frozen=True)
class ControlSpec:
    """控制规格：环境接受什么命令。策略输出的动作空间也用它描述，控制适配层在两者之间换算。"""
    kind: str                 # "eef_delta"：归一化的末端增量（LIBERO 的 OSC_POSE 增量模式）；
                              # "eef_target"：末端目标位姿（位置米、朝向、夹爪；绝对模式，或策略输出的目标位姿）
    dim: int                  # 命令维数（7：位置 3 + 朝向 3 + 夹爪 1；策略输出 6D 朝向的目标位姿是 10）
    pos_scale: float          # 命令 1.0 对应多少米（eef_target 是 1.0：直接是米）
    rot_scale: float          # 命令 1.0 对应多少弧度（轴角；eef_target 是 1.0）
    rot_frame: str = WORLD    # eef_delta：朝向增量所在的坐标系（在该坐标系里左乘）；eef_target：目标位姿所在的坐标系
    gripper: tuple = (-1.0, 1.0)   # （张开，闭合）对应的命令值
    hz: float = 20.0          # 控制频率
    limit: float = 1.0        # 命令每一维的取值范围 [-limit, limit]；超出的部分由环境截断（robosuite 的 OSC 就是这样）
    rot_repr: str = "axis_angle"   # 朝向的表示："axis_angle"（3 维）或 "rot6d"（旋转矩阵前两列，6 维）


# ======================================================================
# 中间层输出的动作命令（控制适配层换成环境的控制命令；C4 起使用）
# ======================================================================
@dataclass
class PolicyAction:
    """策略输出的一步动作，处在策略的动作空间（由一个 ControlSpec 描述）里。"""
    vec: np.ndarray


@dataclass
class EefDelta:
    """末端增量：位置米、朝向轴角弧度（在 frame 里左乘）、夹爪 [-1 张开, +1 闭合]。"""
    dpos: np.ndarray
    drot: np.ndarray
    gripper: float
    frame: str = WORLD


@dataclass
class EefTarget:
    """末端目标位姿：位置米、朝向 xyzw、夹爪 [-1 张开, +1 闭合]。

    坐标系一律是机器人基座系（frame = "base"，2026-12-19 定：对接真实机械臂与 ROS2 时的通行约定）；其他坐标系由控制适配层报错。
    末端的约定与 State 相同（位置 = eef_pos 的那个点，朝向 = eef_quat 的那个刚体）。
    """
    pos: np.ndarray
    quat: np.ndarray
    gripper: float
    frame: str = BASE


MotionCommand = PolicyAction | EefDelta | EefTarget


# ======================================================================
# 上层 ↔ 中间层的消息
# ======================================================================
@dataclass
class Event:
    """中间层 → 上层。"""
    kind: str              # "done"：完成谓词成立；"stalled"：停滞；"timeout"：超过步数上限；"reposition"：移到起始区域完成
                           # 拿起、停住的中间层（runtime/pickwait.py）另有 "picked"、"ready"、"handback"，打开"一律退开"时还有 "clear"：放完已经退开了
                           # 套了 runtime/pause.py 才有："paused" 停下了；"unpaused" 接着做了，或者换过去了；"cancelled" 取消了。带什么见那个模块
    instruction: str       # 当前指令
    step: int              # 回合总步数（事件发生在第几步之后）
    instr_step: int        # 这条指令已执行的步数（含重新下达、被打断前的步数）
    retries: int           # 这条指令已经重新下达过几次
    info: dict = None      # 附加信息（reposition：移位前后的距离、朝向误差、各相步数）


@dataclass
class Command:
    """上层 → 中间层。"""
    kind: str              # "instruct"：执行 instruction；"continue"：不采取行动；"finish"：结束回合
                           # 套了 runtime/pause.py 才能用（没套就报错）："pause" 停；"unpause" 继续；"switch" 换成 instruction；"cancel" 取消。
                           # 不要和这两个混："continue" 是不采取行动，mode 的 "resume" 是回到被打断的指令，都不是"继续"
    instruction: str = None
    mode: str = "new"      # instruct 的方式：new 新指令（步数从 0 计）/ retry 重新下达当前指令（清空动作队列、重新采样）
                           #               / resume 回到被插入指令打断的指令（步数接着被打断前的计数）
    reason: str = ""       # finish 的原因（plan_complete / stalled / timeout / max_total_steps），或 instruct 的原因


CONTINUE = Command("continue")
STOP_KINDS = ("pause", "unpause", "switch", "cancel")


@dataclass
class MiddleStatus:
    """中间层此刻的状态快照，给运行入口记录和显示用。拿到的是副本，之后中间层的变化不影响它。"""
    step: int                     # 回合总步数
    instruction: str | None       # 当前指令
    instr_step: int               # 这条指令已执行的步数
    retries: int                  # 这条指令重新下达过几次
    repositioning: bool           # 是否正在移到起始区域
    reposition_phase: str | None  # 移位的当前相（lift / move_xy / lower / rotate），不在移位时为 None
    start_checks: list            # 每次切换指令时的起始区域检查（字典的副本）


# ======================================================================
# 协议
# ======================================================================
class Scene(Protocol):
    """环境：仿真或真机。LIBERO-Goal 的实现是 cerebel.envs.libero.LiberoGoalScene。

    步数上限：由环境实现自己管理（如构造参数；LIBERO 是 robosuite 的 horizon，默认 1000 步，含 reset 后落稳的步数），
    reset 时清零。超过上限后 step 抛出异常，不静默地继续执行（LIBERO：robosuite 抛 ValueError）；各实现都这样。
    运行循环要在上限之前自己结束回合（run_episode 的 max_total_steps）。
    """
    name: str
    state_spec: StateSpec
    control_spec: ControlSpec
    cameras: tuple
    capabilities: dict            # 可选的能力报告（工作空间、夹爪类型等）；现在可以为空

    def reset(self, init=None, seed: int | None = None, **options) -> State:
        """开始一个回合。init 的格式由环境定（LIBERO：79 维扁平仿真状态）。"""

    def step(self, command: np.ndarray) -> State:
        """执行一步控制命令（按 control_spec），返回之后的状态。"""

    def state(self) -> State:
        """读当前状态，不执行动作（与上一次 reset / step 返回的相同）。"""

    def skill_goals(self) -> dict:
        """技能文本 → 完成目标（格式由环境定，LIBERO：BDDL 谓词列表）。"""

    def check(self, goal) -> bool:
        """评估用的真值判断；真实环境可以没有（任务完成的最终判断在上层）。"""

    def render(self, camera: str, size: int) -> np.ndarray:
        """当前画面：(size, size, 3) uint8，已翻正。"""

    def close(self) -> None:
        ...


class Planner(Protocol):
    """上层：ScriptedPlanner（写死的计划）、LLMPlanner（大模型）。只看到事件和自己的感知，回复命令。"""
    trace: list                   # 每个决定的记录

    def start(self, task: str) -> Command: ...
    def on_event(self, ev: Event) -> Command: ...
    def on_tick(self, step: int) -> Command: ...


class MiddleLayer(Protocol):
    """中间层：Cerebel。只对当前原子指令负责；整个任务是否完成由上层判断。
    不对外提供环境状态：运行循环把环境返回的状态交给 observe，自己持有最新的那一份（状态只有一个来源）。"""
    step: int                     # 回合总步数（运行循环每一步都要用）

    def reset(self, state: State, seed: int) -> None: ...
    def set_instruction(self, text: str, mode: str = "new") -> None: ...
    def act(self) -> Any:
        """下一步动作。C4 起返回 MotionCommand；之前返回环境的动作数组。"""
    def observe(self, state: State) -> Event | None: ...
    def status(self) -> MiddleStatus: ...
