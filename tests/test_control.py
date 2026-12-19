"""控制适配层（cerebel.control）的单元测试，不需要 LIBERO。

    python tests/test_control.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_control.py

  1. 策略动作：规格相同时原样返回同一个数组（不做任何运算）
  2. 末端增量：与改动前 Repositioner 里的算式 np.r_[dp / pos_scale, dr / rot_scale, -1.0] 逐位相同
  3. 只有尺度不同的末端增量空间之间按尺度换算
  4. 还没实现的换算（坐标系、目标位姿、其他控制方式）明确报错，不静默地给出错的命令
  5. 超出 [-limit, limit] 的命令：适配层不截断（透传仍是同一个数组），只统计次数和最大绝对值
  6. 夹爪约定不同：线性映射（张开对张开、闭合对闭合）；约定相同时不做运算
  7. 控制频率不同：报错（不是缩放能解决的）
"""
import numpy as np

from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
from cerebel.protocols import ControlSpec, EefDelta, EefTarget, PolicyAction


def test_policy_passthrough():
    a = ControlAdapter(LIBERO_OSC_ACTIONS, ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5, hz=20.0))
    v = np.random.default_rng(0).uniform(-1, 1, 7).astype(np.float32)
    assert a(PolicyAction(v)) is v


def test_eef_delta_matches_old_formula():
    a = ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS)
    rng = np.random.default_rng(1)
    pos_scale, rot_scale = float(np.float64(0.05)), float(np.float64(0.5))
    for _ in range(1000):
        dp, dr = rng.normal(0, 0.03, 3), rng.normal(0, 0.3, 3)
        old = np.r_[dp / pos_scale, dr / rot_scale, -1.0]
        new = a(EefDelta(dpos=dp, drot=dr, gripper=-1.0))
        assert new.dtype == old.dtype and np.array_equal(new, old)


def test_rescale_between_delta_spaces():
    env = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.1, rot_scale=1.0, hz=20.0)
    v = np.array([0.4, -0.2, 0.6, 0.1, 0.2, -0.3, 1.0])
    out = ControlAdapter(LIBERO_OSC_ACTIONS, env)(PolicyAction(v))
    assert np.allclose(out, [0.2, -0.1, 0.3, 0.05, 0.1, -0.15, 1.0])   # 同样的米数、弧度数，夹爪不变


def test_unsupported_conversions_raise():
    a = ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS)
    cases = [
        (a, EefDelta(dpos=np.zeros(3), drot=np.zeros(3), gripper=-1.0, frame="robot_base"), NotImplementedError),
        (a, EefTarget(pos=np.zeros(3), quat=np.r_[0, 0, 0, 1.0], gripper=-1.0), NotImplementedError),
        (ControlAdapter(LIBERO_OSC_ACTIONS, ControlSpec(kind="joint_position", dim=8, pos_scale=1, rot_scale=1)),
         PolicyAction(np.zeros(7)), NotImplementedError),
        (ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS.__class__(**{**LIBERO_OSC_ACTIONS.__dict__, "hz": 10.0})),
         PolicyAction(np.zeros(7)), NotImplementedError),
        (a, np.zeros(7), TypeError),
    ]
    for adapter, cmd, err in cases:
        try:
            adapter(cmd)
        except err:
            continue
        raise AssertionError(f"{cmd!r} 应该报 {err.__name__}")


def test_out_of_range_counted_not_clipped():
    a = ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS)
    a.pop_stats()
    v = np.array([1.2, 0, 0, 0, 0, -0.5, 1.0], np.float32)
    assert a(PolicyAction(v)) is v                                  # 不截断：透传仍是同一个数组
    a(PolicyAction(np.full(7, 0.3, np.float32)))
    a(EefDelta(dpos=np.r_[0.06, 0, 0], drot=np.zeros(3), gripper=-1.0))   # 6 厘米 = 1.2
    s = a.pop_stats()
    assert s["commands"] == 3 and s["out_of_range"] == 2 and abs(s["max_abs"] - 1.2) < 1e-6, s
    assert a.pop_stats() == {"commands": 0, "out_of_range": 0, "max_abs": 0.0}   # 取走后清零
    env = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.025, rot_scale=0.5, hz=20.0)   # 尺度换算后才超出
    b = ControlAdapter(LIBERO_OSC_ACTIONS, env)
    out = b(PolicyAction(np.array([0.8, 0, 0, 0, 0, 0, -1.0])))
    assert np.isclose(out[0], 1.6) and b.pop_stats()["out_of_range"] == 1


def test_gripper_mapping():
    env = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5, hz=20.0, gripper=(0.0, 1.0))
    a = ControlAdapter(LIBERO_OSC_ACTIONS, env)
    for g, want in ((-1.0, 0.0), (1.0, 1.0), (0.0, 0.5)):
        assert np.isclose(a(PolicyAction(np.r_[np.zeros(6), g]))[6], want)
        assert np.isclose(a(EefDelta(dpos=np.zeros(3), drot=np.zeros(3), gripper=g))[6], want)
    flipped = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5, hz=20.0, gripper=(1.0, -1.0))
    assert np.isclose(ControlAdapter(LIBERO_OSC_ACTIONS, flipped)(PolicyAction(np.r_[np.zeros(6), -1.0]))[6], 1.0)
    same = ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS)
    assert same(EefDelta(dpos=np.zeros(3), drot=np.zeros(3), gripper=-1.0))[6] == -1.0   # 约定相同：不做运算


def test_frequency_mismatch_raises():
    for hz in (10.0, 40.0):
        env = ControlSpec(kind="eef_delta", dim=7, pos_scale=0.05, rot_scale=0.5, hz=hz)
        try:
            ControlAdapter(LIBERO_OSC_ACTIONS, env)(PolicyAction(np.zeros(7)))
        except NotImplementedError as err:
            assert "频率" in str(err)
            continue
        raise AssertionError(f"控制频率 {hz} Hz 应该报错")


if __name__ == "__main__":
    for t in (test_policy_passthrough, test_eef_delta_matches_old_formula, test_rescale_between_delta_spaces,
              test_unsupported_conversions_raise, test_out_of_range_counted_not_clipped, test_gripper_mapping,
              test_frequency_mismatch_raises):
        t()
        print(f"通过：{t.__name__}")
