"""LIBERO-Goal 场景适配：在实时运行的环境里，构建和训练数据完全相同的状态，并判断原子指令是否完成。

两件事必须和训练数据严格一致，否则评估结果没有意义（参考 Push-T 关键点检查的教训）：
  1. read_state() 读出的状态，与 scripts/extract_states.py 回放提取的数据逐项相同
  2. 物体、标记点、关节的顺序与 data/libero_goal.py 的 72 维布局一致

完成判断直接调用 LIBERO 自己的 BDDL 谓词（open、on、in、turnon ...），
不手写阈值。所以"是否成功"的定义和官方基准完全一致。
在 v0 里，这些谓词同时扮演两个角色：
  - 评估的裁判（仿真真值）
  - 运行时的完成判断（暂时代替以后的视觉判断，对应对照实验里的"真值"那一档）
"""
import os

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from cerebel.data.libero_goal import COMPOSITE_TASK, SPLIT_INSTRUCTIONS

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

# 复合任务 3 的 BDDL 目标里只有 ['in', 碗, 上层抽屉区域]，没有 open 谓词。
# "打开上层抽屉"这条拆出来的指令，仿照任务 0 的写法 ['open', 'wooden_cabinet_1_middle_region']，
# 显式给出上层抽屉的 open 谓词。判断仍由 LIBERO 自己的 open 实现完成，不手写阈值。
OPEN_TOP_DRAWER = [["open", "wooden_cabinet_1_top_region"]]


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


def task_id_by_name(name):
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    for i in range(suite.n_tasks):
        if suite.get_task(i).name == name:
            return i
    raise KeyError(name)


def instruction_specs():
    """11 条原子指令各自的来源任务，以及判断完成用的谓词。

    返回列表，每项 {"text", "task_id", "predicates"}：
      predicates = None   用来源任务 BDDL 里的全部目标谓词
      predicates = [...]  显式给出的谓词（只有复合任务拆出的"打开上层抽屉"需要）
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
    return specs


class LiberoGoalScene:
    """一个 LIBERO-Goal 任务的场景。所有任务共用同一个场景布局，区别只在 BDDL 里的目标。"""

    def __init__(self, task_id, image_size=128, settle_steps=10):
        suite = benchmark.get_benchmark_dict()["libero_goal"]()
        self.task = suite.get_task(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=image_size, camera_widths=image_size)
        self.env.seed(0)
        self.env.reset()
        self.init_states = suite.get_task_init_states(task_id)   # 官方基准的 50 个初始状态
        self.settle_steps = settle_steps
        self._obs = None

    # ---------------- 状态 ----------------
    def set_state(self, flat_state):
        """直接设置仿真状态并读取，不推进物理。用于回放示教、检查一致性。"""
        self._obs = self.env.set_init_state(flat_state)
        return read_state(self.env, self._obs)

    def reset(self, flat_state):
        """设置初始状态，再执行若干步"不动"让物体落稳（LIBERO 官方评估的惯例），返回此时的状态。"""
        self.set_state(flat_state)
        for _ in range(self.settle_steps):
            self._obs, _, _, _ = self.env.step(NOOP)
        return read_state(self.env, self._obs)

    def step(self, action):
        """执行一步 7 维动作，返回新的状态。"""
        self._obs, _, _, _ = self.env.step(np.asarray(action, dtype=np.float64))
        return read_state(self.env, self._obs)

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

    def close(self):
        self.env.close()