"""LIBERO-Goal 环境：Scene 协议的第一个实现（cerebel.protocols.Scene）。

    scene.py     LiberoGoalScene、read_state、逐步摘要（CEREBEL_TRACE）
    specs.py     物体 / 标记点 / 设施关节的名字与顺序，11 条原子指令的完成谓词（instruction_specs）
    fixtures.py  设施摆放：从示教的 model_file 读出、放回
    physics.py   LIBERO / MuJoCo 专用离线工具的入口（scene.physics）
    probes.py    评估方的只读记录：接触、把手、目标抽屉、路线几何、抓取判断
    substeps.py  子步接触记录器（默认关）：每个策略步的 25 个子步上的接触对、穿透深度、TCP 与物体位姿
    steplog.py   逐步记录器（默认关，eval_libero.py --record_steps）：State、三层命令、接触掩码、判谓词那一刻的几何，每回合一个 npz
这是仓库里唯一 import LIBERO / robosuite / MuJoCo 的地方（离线工具 augment_objects 另外直接用 mujoco 的函数）；
LIBERO 只在用到场景（scene.py）或指令表（specs 里的函数）时才载入。
"""
from cerebel.envs.libero.fixtures import (apply_fixture_placement, demo_fixture_placement,  # noqa: F401
                                          fixture_placement_from_xml, fixture_root_bodies)
from cerebel.envs.libero.physics import LiberoPhysics  # noqa: F401
from cerebel.envs.libero.specs import (COMPOSITE_TASK, JOINTS, OBJECTS, OPEN_TOP_DRAWER, SITES,  # noqa: F401
                                       SPLIT_INSTRUCTIONS, bddl_path, instruction_specs, suite_tasks,
                                       task_goal_predicates, task_id_by_name)

# scene.py 导入 LIBERO：用到这些名字时才加载（PEP 562），导入这个包（如训练数据取任务常量）不载入 LIBERO
_SCENE_NAMES = ("LiberoGoalScene", "NOOP", "TRACE_ENV", "digest", "read_state", "state_digest")


def __getattr__(name):
    if name in _SCENE_NAMES:
        from cerebel.envs.libero import scene
        return getattr(scene, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
