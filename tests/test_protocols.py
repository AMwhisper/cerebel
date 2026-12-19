"""接口检查（需要 LIBERO）：LiberoGoalScene 满足 cerebel.protocols.Scene。

    python tests/test_protocols.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_protocols.py

  1. 协议的成员都在；state_spec、control_spec 的数值（OSC：动作 1.0 = 5 厘米 / 0.5 弧度，20 Hz；关节类型；基座位姿）
  2. state() 与上一次 reset / step 返回的状态逐位相同，且不推进仿真
  3. render 与改动前的写法（直接 sim.render 再上下翻转）逐像素相同：两个相机、两种尺寸
  4. horizon：步数上限由场景管理（含 reset 后落稳的 10 步），超过后 step 抛 ValueError
  5. skill_goals 与 instruction_specs 一致（11 条）
"""
import functools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from cerebel.envs.libero import JOINTS, OBJECTS, SITES, LiberoGoalScene, instruction_specs, task_id_by_name  # noqa: E402
from cerebel.control import LIBERO_OSC_ACTIONS  # noqa: E402
from cerebel.protocols import ControlSpec, Scene, StateSpec  # noqa: E402

TASK = "open_the_middle_drawer_of_the_cabinet"


@functools.lru_cache(maxsize=None)
def scene():
    return LiberoGoalScene(task_id_by_name(TASK))


def teardown_module():
    """pytest 结束时关掉缓存的场景（否则解释器退出时回收渲染上下文会打印 EGL 错误）。"""
    if scene.cache_info().currsize:
        scene().close()
        scene.cache_clear()


def same_state(a, b):
    return sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a)


def test_members_and_specs():
    s = scene()
    for name in ("name", "state_spec", "control_spec", "cameras", "capabilities"):
        assert hasattr(s, name), name
    for name in ("reset", "step", "state", "skill_goals", "check", "render", "close"):
        assert callable(getattr(s, name)) and hasattr(Scene, name), name
    sp = s.state_spec
    assert isinstance(sp, StateSpec)
    assert (sp.objects, sp.sites, sp.joints) == (tuple(OBJECTS), tuple(SITES), tuple(JOINTS))
    assert sp.joint_kinds == ("slide", "slide", "slide", "hinge") and sp.frame == "world" and sp.quat_order == "xyzw"
    assert len(sp.base_pos) == 3 and abs(np.linalg.norm(sp.base_quat) - 1) < 1e-9
    cs = s.control_spec
    assert isinstance(cs, ControlSpec)
    assert (cs.kind, cs.dim, cs.pos_scale, cs.rot_scale, cs.hz, cs.limit) == ("eef_delta", 7, 0.05, 0.5, 20.0, 1.0), cs
    assert cs == LIBERO_OSC_ACTIONS                     # 与策略的动作空间完全相同：适配层走透传（同一个数组）
    assert s.cameras == ("agentview", "robot0_eye_in_hand") and isinstance(s.capabilities, dict)


def test_state_is_read_only():
    s = scene()
    st = s.reset(s.init_states[0], seed=0)
    assert same_state(st, s.state()) and same_state(s.state(), s.state())      # 读两次不推进仿真
    nxt = s.step(np.zeros(7))
    assert same_state(nxt, s.state()) and not same_state(nxt, st)


def test_render_matches_direct_path():
    s = scene()
    s.reset(s.init_states[3], seed=1)
    for _ in range(5):
        s.step(np.r_[0.3, 0, 0, 0, 0, 0, -1.0])
    for cam in s.cameras:
        for size in (256, 384):
            old = np.ascontiguousarray(s.physics.sim.render(camera_name=cam, width=size, height=size)[::-1])
            new = s.render(cam, size)
            assert new.shape == (size, size, 3) and new.dtype == np.uint8 and np.array_equal(old, new), (cam, size)


def test_horizon():
    h = LiberoGoalScene(task_id_by_name(TASK), horizon=25)
    try:
        h.reset(h.init_states[0], seed=0)                   # 落稳 10 步算在里面
        n = 0
        try:
            while n < 100:
                h.step(np.zeros(7))
                n += 1
        except ValueError:
            pass
        assert n == 25 - h.settle_steps, n
        h.reset(h.init_states[0], seed=0)                   # reset 清零，上限仍是 25
        for _ in range(25 - h.settle_steps):
            h.step(np.zeros(7))
    finally:
        h.close()


def test_skill_goals():
    goals = scene().skill_goals()
    assert len(goals) == 11 and goals == {s["text"]: s["goal"] for s in instruction_specs()}


if __name__ == "__main__":
    for t in (test_members_and_specs, test_state_is_read_only, test_render_matches_direct_path, test_horizon, test_skill_goals):
        t()
        print(f"通过：{t.__name__}")
    teardown_module()
