"""LIBERO-Goal 场景适配：在实时运行的环境里，构建和训练数据完全相同的状态，并判断原子指令是否完成。

两件事必须和训练数据严格一致，否则评估结果没有意义（参考 Push-T 关键点检查的教训）：
  1. read_state() 读出的状态，与 scripts/extract_states.py 回放提取的数据逐项相同
  2. 物体、标记点、关节的顺序与 obs/libero_goal.py 的 72 维布局一致

完成判断直接调用 LIBERO 自己的 BDDL 谓词（open、on、in、turnon ...），
不手写阈值。所以"是否成功"的定义和官方基准完全一致。
在 v0 里，这些谓词同时扮演两个角色：
  - 评估的裁判（仿真真值）
  - 运行时的完成判断（暂时代替以后的视觉判断，对应对照实验里的"真值"那一档）
"""
import hashlib
import os

import numpy as np
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

from cerebel.envs.libero.fixtures import apply_fixture_placement, demo_fixture_placement, fixture_root_bodies
from cerebel.envs.libero.physics import LiberoPhysics
from cerebel.envs.libero.specs import JOINTS, OBJECTS, SITES, bddl_path, instruction_specs
from cerebel.envs.libero.substeps import SUBSTEP_ENV, SubstepRecorder
from cerebel.actions import exp_so3, log_so3, mat_to_quat, quat_to_mat, to_world
from cerebel.protocols import BASE, ControlSpec, StateSpec

NOOP = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float64)   # 不动、夹爪张开：重置后让物体落稳用
TRACE_ENV = "CEREBEL_TRACE"   # 设了这个环境变量（文件路径）时，reset / step 逐步追加动作与状态的摘要（核对重构用，默认关）


def digest(*arrays):
    """若干数组 → 16 位十六进制摘要（sha256 的前 16 位；dtype、形状和字节都算进去）。"""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def state_digest(state):
    """状态字典的摘要：按键名排序后拼接各数组（与字典里键的先后顺序无关）。"""
    return digest(*(state[k] for k in sorted(state)))


def read_state(env, obs):
    """从当前仿真读出中间层需要的原始状态。scripts/extract_states.py 提取训练数据也用它（经 LiberoGoalScene.set_state）。"""
    sim = env.env.sim
    return {
        "obj_pos": np.stack([obs[f"{o}_pos"] for o in OBJECTS]),
        "obj_quat": np.stack([obs[f"{o}_quat"] for o in OBJECTS]),
        "site_pos": np.stack([sim.data.get_site_xpos(s).copy() for s in SITES]),
        "fixture_qpos": np.array([float(sim.data.get_joint_qpos(j)) for j in JOINTS]),
        "eef_pos": obs["robot0_eef_pos"].copy(),
        "eef_quat": obs["robot0_eef_quat"].copy(),
        "gripper_qpos": obs["robot0_gripper_qpos"].copy(),
    }


class LiberoGoalScene:
    """一个 LIBERO-Goal 任务的场景。所有任务共用同一个场景布局，区别只在 BDDL 里的目标。

    满足 cerebel.protocols.Scene：reset / step / state / skill_goals / check / render / close，
    以及 name、state_spec、control_spec、cameras、capabilities。
    LIBERO 专用的部分：设施摆放（use_demo_fixtures 等）、set_state（回放示教）、goal_predicates、try_check，
    以及离线工具用的 physics（见 physics.py）。
    horizon：步数上限（默认 None = LIBERO 自己的 1000 步，含 reset 后落稳的步数）；给定时每次 reset 都设上。
    超过上限后 step 抛 ValueError（robosuite）。交互模式（scripts/chat_upper.py）调大它，只用于演示。
    control：控制模式。"delta"（默认）= robosuite OSC_POSE 的增量模式，命令是归一化的末端增量，行为与以前完全相同；
      "absolute" = OSC_POSE 的绝对模式（control_delta=False），命令是基座系的末端目标位姿 [位置 3, 朝向轴角 3, 夹爪 1]，
      末端的约定与 State 相同（eef_pos 的 grip site、eef_quat 的手部刚体）。环境自己换成 robosuite 要的世界系 grip site 目标：
      基座系 → 世界系用 state_spec 的基座位姿；手部刚体 → grip site（TCP）右乘 state_spec.tcp_offset。
      reset 后落稳的步：增量模式发 NOOP；绝对模式发等价的目标（见 _hold），两种模式的落稳只差 robosuite 的 float32 换算。
    settle_steps：reset 后"保持"落稳的步数（默认 10，两种模式相同；reset(settle=...) 可以单次改）。挪动物体之后的落稳用 hold(n)。
    substeps：子步接触记录器（默认关；或设环境变量 CEREBEL_SUBSTEPS）。开了之后 scene.substeps 是 SubstepRecorder，
      每次 reset 清空并挂到新的仿真上（见 substeps.py）；只读 sim.data，不改变轨迹。
    draw_every_step：环境每走一步要不要自动画 image_size 的相机图（默认要，和以前完全一样）。给 False 就不画，image() 用不了；
      离屏画图的本事留着，render() 照常。只有 scripts/gen2_upper.py 的跑批关掉它。
    """
    CAMERAS = ("agentview", "robot0_eye_in_hand")

    def __init__(self, task_id, image_size=128, settle_steps=10, horizon=None, control="delta", substeps=False, draw_every_step=True):
        assert control in ("delta", "absolute"), control
        self.control = control
        suite = benchmark.get_benchmark_dict()["libero_goal"]()
        self.task = suite.get_task(task_id)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl_path(self.task), camera_heights=image_size, camera_widths=image_size, **({} if draw_every_step else {"use_camera_obs": False}))
        self.env.seed(0)
        self.env.reset()
        if control == "absolute":                               # hard reset 时按 robot_configs 重建机械臂与控制器
            self.physics.set_control_delta(False)
            self.env.reset()
            assert not self.physics.arm_controller().use_delta, "没有切到绝对模式"
        self.init_states = suite.get_task_init_states(task_id)   # 官方基准的 50 个初始状态
        self.settle_steps = settle_steps
        self._obs = None
        path = os.environ.get(TRACE_ENV)                        # 核对用的逐步摘要（只读，不影响仿真）
        self._trace = open(path, "a", buffering=1) if path else None
        self._horizon = horizon
        self._apply_horizon()
        self._skill_goals = None
        self.name = f"libero_goal/{self.task.name}"
        self.cameras = self.CAMERAS
        self.capabilities = {}                                  # 能力报告（工作空间、夹爪类型等），以后填
        self.state_spec = self._make_state_spec()
        self.control_spec = self._make_control_spec()
        self._C = quat_to_mat(self.state_spec.tcp_offset) if control == "absolute" else None   # TCP 偏移：手部刚体 → grip site
        self.substeps = None                                    # 子步接触记录器（默认关）
        if substeps or os.environ.get(SUBSTEP_ENV):
            ph = self.physics
            self.substeps = SubstepRecorder({o: ph.object_root_body(o) for o in OBJECTS}, ph.fixture_roots(),
                                            ph.arm_controller().eef_name)

    def _apply_horizon(self):
        if self._horizon is not None:
            assert hasattr(self.env.env, "horizon"), "robosuite 环境没有 horizon 属性"
            self.env.env.horizon = self._horizon                # reset 不会改回 horizon，但每次都设一遍

    def _make_state_spec(self):
        """物体、标记点、设施关节的名字与顺序；关节类型从 MuJoCo 模型读；机器人基座的位姿（世界系）；
        TCP 偏移（eef_quat 的手部刚体 → 控制器跟踪的 grip site，从模型读，保留 12 位小数，去掉 1e-16 的浮点噪声）。"""
        ph = self.physics
        m, d = ph.model, ph.data
        kinds = {2: "slide", 3: "hinge"}                        # mjJNT_SLIDE、mjJNT_HINGE
        base = m.body_name2id(ph.robot_root_body())
        w, x, y, z = (float(v) for v in d.body_xquat[base])     # MuJoCo 是 wxyz
        return StateSpec(objects=tuple(OBJECTS), sites=tuple(SITES), joints=tuple(JOINTS),
                         joint_kinds=tuple(kinds[int(m.jnt_type[m.joint_name2id(j)])] for j in JOINTS),
                         base_pos=tuple(float(v) for v in d.body_xpos[base]), base_quat=(x, y, z, w),
                         tcp_offset=tuple(round(float(v), 12) for v in mat_to_quat(ph.eef_rot_offset())))

    def _make_control_spec(self):
        """控制规格，从 robosuite 的 OSC 控制器读：动作 1.0 对应 output_max（位置米、朝向弧度）；绝对模式是基座系的目标位姿。"""
        e = self.env.env
        ctrl = e.robots[0].controller
        if self.control == "absolute":
            assert not ctrl.use_delta
            return ControlSpec(kind="eef_target", dim=int(e.action_dim), pos_scale=1.0, rot_scale=1.0, rot_frame=BASE,
                               hz=float(e.control_freq), limit=float("inf"))
        assert np.allclose(ctrl.input_max, 1) and np.allclose(ctrl.input_min, -1) and np.allclose(ctrl.output_min, -ctrl.output_max)
        assert np.allclose(ctrl.output_max[:3], ctrl.output_max[0]) and np.allclose(ctrl.output_max[3:6], ctrl.output_max[3])
        return ControlSpec(kind="eef_delta", dim=int(e.action_dim), pos_scale=float(ctrl.output_max[0]),
                           rot_scale=float(ctrl.output_max[3]), hz=float(e.control_freq), limit=float(ctrl.input_max[0]))

    @property
    def physics(self):
        """LIBERO / MuJoCo 专用工具的入口（离线工具、评估方记录用），见 physics.py。"""
        return LiberoPhysics(self)

    # ---------------- 状态 ----------------
    def set_state(self, flat_state):
        """直接设置仿真状态并读取，不推进物理。用于回放示教、检查一致性。"""
        self._obs = self.env.set_init_state(flat_state)
        return read_state(self.env, self._obs)

    def reset(self, init=None, seed=None, fixtures=None, settle=None):
        """开始一个回合：env.seed → env.reset() → [恢复设施位姿] → 设置状态 → 若干步"不动"让物体落稳，返回此时的状态。
        settle：落稳的步数（"保持"，见 hold），None = 构造时的 settle_steps（默认 10）。

        init：79 维扁平仿真状态（如官方初始状态 init_states[i]、示教的某一帧）；None = init_states[0]。

        必须先 env.reset()，与 LIBERO 官方评估一致：
          - ControlEnv 的 horizon=1000、ignore_done=False，只有 reset 才把步数清零，否则累计 1000 步后 step 会报错；
          - hard_reset=True 会重建仿真，清掉上一回合留下的求解器、控制器等内部状态。
            重建后 env.env.sim 是新对象，不要在外面长期持有旧的 sim。
        seed：reset 会用全局 numpy 随机数重新放置设施（柜子、炉灶、酒架，约 ±1 厘米），而 init 不含设施位置。
              给定 seed 时设施位置只由它决定，回合结果才不依赖之前跑过什么。
        fixtures：{根刚体名: (pos, quat)}，用示教录制时的设施位姿（见 fixture_placement_from_xml）代替随机放置，
              用于从示教中间的状态开始（否则手指和把手等的相对位置会错开约 1 厘米）。
        """
        if init is None:
            init = self.init_states[0]
        if seed is not None:
            self.env.seed(seed)                                 # LIBERO 的 seed 就是 np.random.seed
        self.env.reset()
        self._apply_horizon()
        if self.substeps is not None:                           # hard reset 重建了仿真：重新挂上记录器
            self.substeps.attach(self.env.env.sim)
        if fixtures:
            self.set_fixture_placement(fixtures)
        self.set_state(init)
        hold_R = np.array(self.physics.arm_controller().goal_ori) if self.control == "absolute" else None
        for _ in range(self.settle_steps if settle is None else settle):
            self._env_step(NOOP if hold_R is None else self._hold(hold_R), "reset")
        state = read_state(self.env, self._obs)
        if self._trace:
            self._trace.write(f"reset seed={seed} fixtures={int(bool(fixtures))} {state_digest(state)}\n")
        return state

    def hold(self, n):
        """n 步"保持"（不动、夹爪张开），返回之后的状态。挪动物体之后的落稳用它（evaluation.diagnostics.choose_displacement）。
        按控制模式执行：
          增量模式：发 NOOP——与以前的 scene.step(NOOP) 是同样的 env.step 调用与逐步摘要，逐位相同；
          绝对模式：发 _hold 的保持目标（朝向 = 此刻控制器的目标朝向，增量模式的 NOOP 也不更新它）。_hold 给的已经是
            robosuite 的世界系 grip site 命令，直接交给 env.step，不再经 step 做一次基座 → 世界的变换；逐步摘要也记为 step 行。
            （以前用 scene.step(NOOP)：绝对模式下 NOOP 会被当成"基座原点、零朝向、夹爪张开"的目标位姿。）"""
        if self.control == "delta":
            state = self.state()
            for _ in range(n):                                  # 与 step(NOOP) 相同的调用与逐步摘要，记录器里记为 hold
                a = np.asarray(NOOP, dtype=np.float64)
                self._env_step(a, "hold")
                state = read_state(self.env, self._obs)
                if self._trace:
                    self._trace.write(f"step {digest(a)} {state_digest(state)}\n")
            return state
        hold_R = np.array(self.physics.arm_controller().goal_ori)
        for _ in range(n):
            cmd = self._hold(hold_R)
            self._env_step(cmd, "hold")
            if self._trace:
                self._trace.write(f"step {digest(cmd)} {state_digest(read_state(self.env, self._obs))}\n")
        return read_state(self.env, self._obs)

    def _env_step(self, cmd, kind):
        """robosuite 的 env.step（所有推进物理的地方都经过这里）；开了子步记录器时先标记这一步的种类。"""
        if self.substeps is not None:
            self.substeps.begin_step(kind)
        self._obs, _, _, _ = self.env.step(cmd)

    # ---------------- 绝对模式 ----------------
    def _hold(self, goal_R_site):
        """绝对模式下"不动"的 robosuite 命令，与增量模式的 NOOP 等价：夹爪张开；朝向目标 = goal_R_site（控制器重建时的朝向，
        NOOP 的旋转为 0，增量模式不更新目标朝向）；位置目标 = 增量模式下控制器 set_goal 时读到的末端位置 + 0。
        后者有一个 robosuite 的细节：set_state 之后控制器缓存的末端位姿不会更新（只有 run_controller 之后才重新读），
        所以落稳的第一步增量模式的目标是控制器重建时的位置（不是 set_state 之后的实际位置），之后每步才是当前位置。这里照样复现。"""
        ph = self.physics
        ctrl = ph.arm_controller()
        p = np.array(ph.data.site_xpos[ph.model.site_name2id(ctrl.eef_name)]) if ctrl.new_update else np.array(ctrl.ee_pos)
        return np.r_[p, log_so3(goal_R_site), NOOP[6]]

    def target_to_world(self, command):
        """绝对模式的命令（基座系，State 的末端约定）→ (世界系位置, 世界系 grip site 朝向矩阵)：控制器实际跟踪的目标。"""
        c = np.asarray(command, dtype=np.float64)
        p_w, R_w = to_world(c[:3], exp_so3(c[3:6]), self.state_spec.base_pos, self.state_spec.base_quat)
        return p_w, R_w @ self._C

    def _to_robosuite(self, command):
        p_w, R_site = self.target_to_world(command)
        return np.r_[p_w, log_so3(R_site), np.asarray(command, dtype=np.float64)[6]]

    def fixture_root_bodies(self):
        """设施的根刚体名（reset 时 LIBERO 改的就是它们的 model.body_pos / body_quat）。"""
        return fixture_root_bodies(self.env)

    def demo_fixture_placement(self, model_file):
        """一条示教录制时的设施位姿（从它的 model_file 读出），不改当前场景。"""
        return demo_fixture_placement(self.env, model_file)

    def use_demo_fixtures(self, model_file):
        """把设施放回一条示教录制时的位置。回放示教（set_state）之前必须调用，否则标记点位置会差约 1 厘米。"""
        fixtures = demo_fixture_placement(self.env, model_file)
        apply_fixture_placement(self.env, fixtures)
        return fixtures

    def fixture_placement(self):
        """当前设施位姿 → {根刚体名: (pos, quat wxyz)}。"""
        m = self.env.env.sim.model
        return {b: (m.body_pos[m.body_name2id(b)].copy(), m.body_quat[m.body_name2id(b)].copy())
                for b in self.fixture_root_bodies()}

    def set_fixture_placement(self, fixtures):
        """把设施放到给定位姿，见 apply_fixture_placement。"""
        apply_fixture_placement(self.env, fixtures)

    def step(self, action):
        """执行一步 7 维动作，返回新的状态。

        步数上限（horizon，含 reset 后落稳的步数）用完之后再调用会抛 ValueError（沿用 robosuite 的
        "executing action in terminated episode"），不静默继续——与 cerebel.protocols.Scene 的约定一致。
        """
        a = np.asarray(action, dtype=np.float64)
        self._env_step(a if self.control == "delta" else self._to_robosuite(a), "step")
        state = read_state(self.env, self._obs)
        if self._trace:
            self._trace.write(f"step {digest(a)} {state_digest(state)}\n")
        return state

    def state(self):
        """当前状态，不执行动作（与上一次 reset / step / set_state 返回的相同）。"""
        return read_state(self.env, self._obs)

    def render(self, camera, size):
        """当前画面 (size, size, 3) uint8，已翻正（MuJoCo 离屏渲染的图上下颠倒）。只读仿真，不影响物理。"""
        img = self.env.env.sim.render(camera_name=camera, width=size, height=size)   # 每次重新取 sim：reset 会重建仿真
        return np.ascontiguousarray(img[::-1])

    def image(self, camera="agentview"):
        """环境观测里的相机画面（image_size 大小，未翻正）。v0 不用，留给以后的视觉完成判断。"""
        return self._obs[f"{camera}_image"]

    # ---------------- 完成判断 ----------------
    def skill_goals(self):
        """11 条原子指令 → 完成谓词（BDDL，可在任何任务的场景里检查，见 instruction_specs）。"""
        if self._skill_goals is None:
            self._skill_goals = {s["text"]: s["goal"] for s in instruction_specs()}
        return dict(self._skill_goals)

    @property
    def goal_predicates(self):
        """该任务 BDDL 里的目标谓词，如 [['open', 'wooden_cabinet_1_top_region'], ['in', ...]]。"""
        return [list(p) for p in self.env.env.parsed_problem["goal_state"]]

    def predicates_for(self, spec):
        """一条原子指令的完成谓词：显式给出的优先，否则用本任务 BDDL 的全部目标谓词。"""
        return spec["predicates"] if spec.get("predicates") else self.goal_predicates

    def check(self, predicates):
        """用 LIBERO 自己的谓词实现判断：所有谓词都成立才算完成。

        空列表必须报错：Python 的 all([]) 恒为 True，会让"什么都没检查"被误判成"已经完成"。
        """
        assert len(predicates) > 0, "完成谓词为空：all([]) 恒为真，会把任何状态都判成完成"
        return all(bool(self.env.env._eval_predicate(p)) for p in predicates)

    def try_check(self, predicates):
        """同 check()，但谓词引用了本任务 BDDL 里没有定义的物体或区域时返回 None（不可用），而不是报错。

        用于混淆矩阵：在一个任务的场景里检查其他指令的完成谓词。
        LIBERO 用 object_states_dict[名字] 查找物体/区域，找不到时抛 KeyError。
        """
        try:
            return self.check(predicates)
        except KeyError:
            return None

    def close(self):
        if self._trace:
            self._trace.close()
            self._trace = None
        self.env.close()
