"""LIBERO-Goal 环境：Scene 协议的第一个实现（cerebel.protocols.Scene）。

    scene.py     LiberoGoalScene、read_state、逐步摘要（CEREBEL_TRACE）
    specs.py     物体 / 标记点 / 设施关节的名字与顺序，11 条原子指令的完成谓词（instruction_specs）
    fixtures.py  设施摆放：从示教的 model_file 读出、放回
    physics.py   LIBERO / MuJoCo 专用离线工具的入口（scene.physics）
    probes.py    评估方的只读记录：接触、把手、目标抽屉、路线几何、抓取判断
这是仓库里唯一 import LIBERO / robosuite / MuJoCo 的地方（离线工具 augment_objects 另外直接用 mujoco 的函数）。
"""
from cerebel.envs.libero.fixtures import (apply_fixture_placement, demo_fixture_placement,  # noqa: F401
                                          fixture_placement_from_xml, fixture_root_bodies)
from cerebel.envs.libero.physics import LiberoPhysics  # noqa: F401
from cerebel.envs.libero.scene import NOOP, TRACE_ENV, LiberoGoalScene, digest, read_state, state_digest  # noqa: F401
from cerebel.envs.libero.specs import (JOINTS, OBJECTS, OPEN_TOP_DRAWER, SITES, bddl_path,  # noqa: F401
                                       instruction_specs, suite_tasks, task_goal_predicates, task_id_by_name)
