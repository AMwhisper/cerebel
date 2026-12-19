"""LIBERO-Goal 的对象表与指令表：物体、标记点、设施关节的名字与顺序，复合任务的切分，11 条原子指令的完成谓词。

导入这个模块不载入 LIBERO（训练数据 cerebel.data 也从这里取任务常量）：用到 LIBERO 的函数在调用时才导入它。
"""
import os

# 复合任务 3 "open the top drawer and put the bowl inside" 在上层抽屉 open 谓词第一次成立的帧切成两条原子指令
COMPOSITE_TASK = "open_the_top_drawer_and_put_the_bowl_inside"
SPLIT_INSTRUCTIONS = ("open the top drawer of the cabinet",
                      "put the bowl in the top drawer of the cabinet")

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
# 机器人基座 robot0_base 在世界系的位姿（米、xyzw）：每回合固定，与 LiberoGoalScene.state_spec 的 base_pos / base_quat 相同
# （2026-12-19 用 data.xpos、model.body_pos、示教 model_file 三个来源核对；tests/test_protocols.py 检查与 state_spec 一致）。
# 训练数据算基座系的动作标签时用它（训练数据不载入 LIBERO，拿不到 state_spec）。
ROBOT_BASE_POS = (-0.66, 0.0, 0.912)
ROBOT_BASE_QUAT = (0.0, 0.0, 0.0, 1.0)
# TCP 偏移（StateSpec.tcp_offset，xyzw）：State 的 eef_quat 是手部刚体 robot0_right_hand 的朝向，OSC 控制器跟踪的是夹爪中心
# gripper0_grip_site（TCP）；两者在同一个刚体链上，只差绕 z 轴 −90° 的固定旋转（2026-12-19 从 MuJoCo 模型读出，逐帧相差 1.6e-15；
# tests/test_protocols.py 检查与 state_spec 一致）。对应真实机械臂控制器里配置的 TCP 偏移。
TCP_OFFSET_QUAT = (0.0, 0.0, -0.7071067811865476, 0.7071067811865476)

# 复合任务 3 的 BDDL 目标里只有 ['in', 碗, 上层抽屉区域]，没有 open 谓词。
# "打开上层抽屉"这条拆出来的指令，仿照任务 0 的写法 ['open', 'wooden_cabinet_1_middle_region']，
# 显式给出上层抽屉的 open 谓词。判断仍由 LIBERO 自己的 open 实现完成，不手写阈值。
OPEN_TOP_DRAWER = [["open", "wooden_cabinet_1_top_region"]]


def _suite():
    from libero.libero import benchmark                 # 用到时才导入 LIBERO
    return benchmark.get_benchmark_dict()["libero_goal"]()


def suite_tasks():
    """LIBERO-Goal 的全部任务（按任务编号排列），每项有 name、language、problem_folder、bddl_file 等。"""
    suite = _suite()
    return [suite.get_task(i) for i in range(suite.n_tasks)]


def task_id_by_name(name):
    suite = _suite()
    for i in range(suite.n_tasks):
        if suite.get_task(i).name == name:
            return i
    raise KeyError(name)


def bddl_path(task):
    from libero.libero import get_libero_path
    return os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)


def task_goal_predicates(task):
    """直接解析任务的 BDDL 文件得到目标谓词，不用创建环境（与环境里 parsed_problem 的 goal_state 相同）。"""
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    return [list(p) for p in robosuite_parse_problem(bddl_path(task))["goal_state"]]


def instruction_specs():
    """11 条原子指令各自的来源任务，以及判断完成用的谓词。

    返回列表，每项 {"text", "task_id", "predicates", "goal"}：
      predicates = None   用来源任务 BDDL 里的全部目标谓词
      predicates = [...]  显式给出的谓词（只有复合任务拆出的"打开上层抽屉"需要）
      goal                解析好的完成谓词（上面两种情况统一成列表），可以拿到别的任务的场景里检查
    """
    suite = _suite()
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
