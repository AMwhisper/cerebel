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
    from cerebel.envs.libero.specs import ROBOT_BASE_POS, ROBOT_BASE_QUAT   # 训练数据算基座系标签用的常数
    assert np.allclose(sp.base_pos, ROBOT_BASE_POS, atol=1e-12) and np.allclose(sp.base_quat, ROBOT_BASE_QUAT, atol=1e-12)
    from cerebel.envs.libero.specs import TCP_OFFSET_QUAT                  # TCP 偏移：与从模型直接读的固定旋转一致
    from cerebel.actions import quat_to_mat
    assert np.allclose(sp.tcp_offset, TCP_OFFSET_QUAT, atol=1e-12)
    assert np.allclose(quat_to_mat(sp.tcp_offset), s.physics.eef_rot_offset(), atol=1e-12)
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


def test_absolute_mode():
    """绝对模式：规格如实（eef_target、基座系）、reset 后仍是绝对模式；给"当前位姿"作目标时不动；
    同一串增量动作在增量模式与绝对模式（经适配层换成目标）下轨迹接近（观测比控制器读的位姿晚约 2 个子步，不会逐位相同）。"""
    from cerebel.actions import mat_to_quat, quat_to_mat, rot_angle
    from cerebel.protocols import EefTarget, PolicyAction
    from cerebel.control import ControlAdapter
    from cerebel.actions import to_base
    ab = LiberoGoalScene(task_id_by_name(TASK), control="absolute")
    try:
        cs = ab.control_spec
        assert (cs.kind, cs.dim, cs.rot_frame, cs.rot_repr) == ("eef_target", 7, "base", "axis_angle"), cs
        assert ab.state_spec == scene().state_spec
        s2 = ab.reset(ab.init_states[0], seed=0)
        assert not ab.physics.arm_controller().use_delta
        s1 = scene().reset(scene().init_states[0], seed=0)
        assert np.abs(s1["eef_pos"] - s2["eef_pos"]).max() < 1e-3 and np.array_equal(s1["obj_pos"], s2["obj_pos"])
        ad = ControlAdapter(LIBERO_OSC_ACTIONS, cs, ab.state_spec)
        pb, Rb = to_base(s2["eef_pos"], quat_to_mat(s2["eef_quat"]), ab.state_spec.base_pos, ab.state_spec.base_quat)
        hold = ad(EefTarget(pos=pb, quat=mat_to_quat(Rb), gripper=-1.0))
        p0 = s2["eef_pos"]
        for _ in range(10):
            s2 = ab.step(hold)
        assert np.abs(s2["eef_pos"] - p0).max() < 2e-3
        s1, s2 = scene().reset(scene().init_states[0], seed=0), ab.reset(ab.init_states[0], seed=0)
        ad.reset()
        ad1 = ControlAdapter(LIBERO_OSC_ACTIONS, scene().control_spec)
        acts = np.random.default_rng(0).uniform(-0.5, 0.5, (20, 7))
        acts[:, 6] = -1
        for a in acts:
            s1 = scene().step(ad1(PolicyAction(a), s1))
            s2 = ab.step(ad(PolicyAction(a), s2))
        assert np.abs(s1["eef_pos"] - s2["eef_pos"]).max() < 5e-3
        assert rot_angle(quat_to_mat(s1["eef_quat"]), quat_to_mat(s2["eef_quat"])) < 2e-2
    finally:
        ab.close()


def test_skill_goals():
    goals = scene().skill_goals()
    assert len(goals) == 11 and goals == {s["text"]: s["goal"] for s in instruction_specs()}


if __name__ == "__main__":
    for t in (test_members_and_specs, test_state_is_read_only, test_render_matches_direct_path, test_horizon, test_absolute_mode,
              test_skill_goals):
        t()
        print(f"通过：{t.__name__}")
    teardown_module()
