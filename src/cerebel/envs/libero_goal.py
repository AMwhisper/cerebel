"""兼容层：旧的导入路径 cerebel.envs.libero_goal。实现已移到 cerebel.envs.libero（2026-12 结构重构）。

第 2 阶段删除；新代码请从 cerebel.envs.libero 导入。
"""
from cerebel.envs.libero.specs import COMPOSITE_TASK, SPLIT_INSTRUCTIONS  # noqa: F401
from cerebel.envs.libero import *  # noqa: F401,F403
from cerebel.envs.libero import (JOINTS, NOOP, OBJECTS, OPEN_TOP_DRAWER, SITES, TRACE_ENV, LiberoGoalScene,  # noqa: F401
                                 apply_fixture_placement, bddl_path, demo_fixture_placement, digest,
                                 fixture_placement_from_xml, fixture_root_bodies, instruction_specs, read_state,
                                 state_digest, task_goal_predicates, task_id_by_name)
from cerebel.obs.libero_goal import ObsHistory  # noqa: F401
