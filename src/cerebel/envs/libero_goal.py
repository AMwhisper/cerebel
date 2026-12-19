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
import re

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.bddl_utils import robosuite_parse_problem

from cerebel.data.libero_goal import COMPOSITE_TASK, SPLIT_INSTRUCTIONS
from cerebel.obs.libero_goal import ObsHistory  # noqa: F401（ObsHistory 在 cerebel.obs 里定义，这里保留旧的导入路径）

# 顺序必须与 extract_states.py 和 data/libero_goal.py 完全一致
OBJECTS = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]
SITES = [
    "wooden_cabinet_1_top_side",        # 柜子顶部
    "wooden_cabinet_1_top_region",      # 上层抽屉内部（随抽屉移动）
    "wooden_cabinet_1_middle_region",   # 中层抽屉内部
    "wooden_cabinet_1_bottom_region",   # 下层抽屉内部
    "flat_stove_1_cook_region",         # 炉灶加热区
    "flat_stove_1_default_site",        # 炉灶本体
    "wine_rack_1_top_region",           # 酒架
]
JOINTS = [
    "wooden_cabinet_1_top_level",       # 上层抽屉，[-0.16, 0.01] 米，负值为拉开
    "wooden_cabinet_1_middle_level",
    "wooden_cabinet_1_bottom_level",
    "flat_stove_1_button",              # 炉灶旋钮，弧度
]
NOOP = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float64)   # 不动、夹爪张开：重置后让物体落稳用
TRACE_ENV = "CEREBEL_TRACE"   # 设了这个环境变量（文件路径）时，reset / step 逐步追加动作与状态的摘要（核对重构用，默认关）

# 复合任务 3 的 BDDL 目标里只有 ['in', 碗, 上层抽屉区域]，没有 open 谓词。
# "打开上层抽屉"这条拆出来的指令，仿照任务 0 的写法 ['open', 'wooden_cabinet_1_middle_region']，
# 显式给出上层抽屉的 open 谓词。判断仍由 LIBERO 自己的 open 实现完成，不手写阈值。
OPEN_TOP_DRAWER = [["open", "wooden_cabinet_1_top_region"]]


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
    """从当前仿真读出中间层需要的原始状态。与 extract_states.py 的 read_frame 是同一套定义。"""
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


def fixture_placement_from_xml(model_xml, root_bodies):
    """从示教保存的 model_file（MuJoCo XML）里读出设施根刚体的位姿 → {根刚体名: (pos[3], quat[4] wxyz)}。

    LIBERO 每次 env.reset() 都会在 BDDL 给定的小区域内（约 ±1 厘米）重新随机放置柜子、炉灶、酒架，
    而 states（qpos/qvel）不包含设施位置；示教录制时的实际位置只记录在 model_file 里。
    """
    xml = model_xml.decode() if isinstance(model_xml, bytes) else model_xml
    out = {}
    for name in root_bodies:
        tag = re.search(rf'<body\b[^>]*\bname="{re.escape(name)}"[^>]*>', xml)
        if tag is None:
            continue
        attr = lambda a, default: np.array((re.search(rf'\b{a}="([^"]+)"', tag.group(0)) or [None, default])[1].split(), float)
        out[name] = (attr("pos", "0 0 0"), attr("quat", "1 0 0 0"))   # MuJoCo 省略单位四元数（1 0 0 0）
    return out


def fixture_root_bodies(env):
    """设施的根刚体名（LIBERO reset 时改的就是它们的 model.body_pos / body_quat）。env 是 OffScreenRenderEnv。"""
    return [f.root_body for f in env.env.fixtures_dict.values()]


def demo_fixture_placement(env, model_file):
    """一条示教录制时的设施位姿（从它的 model_file 读出），缺任何一个设施都报错。"""
    roots = fixture_root_bodies(env)
    fixtures = fixture_placement_from_xml(model_file, roots)
    missing = set(roots) - set(fixtures)
    assert not missing, f"model_file 里找不到这些设施：{missing}"
    return fixtures


def apply_fixture_placement(env, fixtures):
    """把设施放到给定位姿（与 LIBERO _reset_internal 放置设施的方式相同：直接改 model.body_pos / body_quat）。

    之后再 set_init_state 设置示教的 states，标记点位置、谓词判断就和录制时一致。
    """
    m = env.env.sim.model
    for body, (pos, quat) in fixtures.items():
        m.body_pos[m.body_name2id(body)] = pos
        m.body_quat[m.body_name2id(body)] = quat
    env.env.sim.forward()


def task_id_by_name(name):
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    for i in range(suite.n_tasks):
        if suite.get_task(i).name == name:
            return i
    raise KeyError(name)


def bddl_path(task):
    return os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)


def task_goal_predicates(task):
    """直接解析任务的 BDDL 文件得到目标谓词，不用创建环境（与环境里 parsed_problem 的 goal_state 相同）。"""
    return [list(p) for p in robosuite_parse_problem(bddl_path(task))["goal_state"]]


def instruction_specs():
    """11 条原子指令各自的来源任务，以及判断完成用的谓词。

    返回列表，每项 {"text", "task_id", "predicates", "goal"}：
      predicates = None   用来源任务 BDDL 里的全部目标谓词
      predicates = [...]  显式给出的谓词（只有复合任务拆出的"打开上层抽屉"需要）
      goal                解析好的完成谓词（上面两种情况统一成列表），可以拿到别的任务的场景里检查
    """
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    specs = []
    for i in range(suite.n_tasks):
        task = suite.get_task(i)
        if task.name == COMPOSITE_TASK:
            specs.append({"text": SPLIT_INSTRUCTIONS[0], "task_id": i, "predicates": OPEN_TOP_DRAWER})
            specs.append({"text": SPLIT_INSTRUCTIONS[1], "task_id": i, "predicates": None})
        else:
            specs.append({"text": task.language, "task_id": i, "predicates": None})
    for s in specs:
        s["goal"] = s["predicates"] or task_goal_predicates(suite.get_task(s["task_id"]))
    return specs


class LiberoGoalScene:
    """一个 LIBERO-Goal 任务的场景。所有任务共用同一个场景布局，区别只在 BDDL 里的目标。"""

    def __init__(self, task_id, image_size=128, settle_steps=10):
        suite = benchmark.get_benchmark_dict()["libero_goal"]()
        self.task = suite.get_task(task_id)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl_path(self.task), camera_heights=image_size, camera_widths=image_size)
        self.env.seed(0)
        self.env.reset()
        self.init_states = suite.get_task_init_states(task_id)   # 官方基准的 50 个初始状态
        self.settle_steps = settle_steps
        self._obs = None
        path = os.environ.get(TRACE_ENV)                        # 核对用的逐步摘要（只读，不影响仿真）
        self._trace = open(path, "a", buffering=1) if path else None

    # ---------------- 状态 ----------------
    def set_state(self, flat_state):
        """直接设置仿真状态并读取，不推进物理。用于回放示教、检查一致性。"""
        self._obs = self.env.set_init_state(flat_state)
        return read_state(self.env, self._obs)

    def reset(self, flat_state, seed=None, fixtures=None):
        """开始一个回合：env.seed → env.reset() → [恢复设施位姿] → 设置状态 → 若干步"不动"让物体落稳，返回此时的状态。

        必须先 env.reset()，与 LIBERO 官方评估一致：
          - ControlEnv 的 horizon=1000、ignore_done=False，只有 reset 才把步数清零，否则累计 1000 步后 step 会报错；
          - hard_reset=True 会重建仿真，清掉上一回合留下的求解器、控制器等内部状态。
            重建后 env.env.sim 是新对象，不要在外面长期持有旧的 sim。
        seed：reset 会用全局 numpy 随机数重新放置设施（柜子、炉灶、酒架，约 ±1 厘米），而 flat_state 不含设施位置。
              给定 seed 时设施位置只由它决定，回合结果才不依赖之前跑过什么。
        fixtures：{根刚体名: (pos, quat)}，用示教录制时的设施位姿（见 fixture_placement_from_xml）代替随机放置，
              用于从示教中间的状态开始（否则手指和把手等的相对位置会错开约 1 厘米）。
        """
        if seed is not None:
            self.env.seed(seed)                                 # LIBERO 的 seed 就是 np.random.seed
        self.env.reset()
        if fixtures:
            self.set_fixture_placement(fixtures)
        self.set_state(flat_state)
        for _ in range(self.settle_steps):
            self._obs, _, _, _ = self.env.step(NOOP)
        state = read_state(self.env, self._obs)
        if self._trace:
            self._trace.write(f"reset seed={seed} fixtures={int(bool(fixtures))} {state_digest(state)}\n")
        return state

    def fixture_root_bodies(self):
        """设施的根刚体名（reset 时 LIBERO 改的就是它们的 model.body_pos / body_quat）。"""
        return fixture_root_bodies(self.env)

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
        """执行一步 7 维动作，返回新的状态。"""
        a = np.asarray(action, dtype=np.float64)
        self._obs, _, _, _ = self.env.step(a)
        state = read_state(self.env, self._obs)
        if self._trace:
            self._trace.write(f"step {digest(a)} {state_digest(state)}\n")
        return state

    def image(self, camera="agentview"):
        """当前相机画面。v0 不用，留给以后的视觉完成判断。"""
        return self._obs[f"{camera}_image"]

    # ---------------- 完成判断 ----------------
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