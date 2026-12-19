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
  8. 目标位姿环境（eef_target，基座系）：增量动作 / 末端增量用当前状态换算成目标（同 cerebel.actions.delta_target），
     旋转全零沿用上一次的目标；EefTarget 必须在基座系；10 维 6D 目标动作解码；基座有旋转时也对；缺状态或基座位姿时报错
"""
import numpy as np

from cerebel.actions import exp_so3, log_so3, mat_to_quat, mat_to_rot6d, quat_to_mat, to_base, to_world
from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
from cerebel.protocols import ControlSpec, EefDelta, EefTarget, PolicyAction, StateSpec

ABS = ControlSpec(kind="eef_target", dim=7, pos_scale=1.0, rot_scale=1.0, rot_frame="base", hz=20.0, limit=float("inf"))
TARGET10 = ControlSpec(kind="eef_target", dim=10, pos_scale=1.0, rot_scale=1.0, rot_frame="base", hz=20.0,
                       limit=float("inf"), rot_repr="rot6d")


def spec_with_base(R=np.eye(3), p=(-0.66, 0.0, 0.912)):
    return StateSpec(objects=(), sites=(), joints=(), joint_kinds=(), base_pos=tuple(p), base_quat=tuple(mat_to_quat(R)))


def state(p, R):
    return {"eef_pos": np.asarray(p, float), "eef_quat": mat_to_quat(R)}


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


def test_delta_to_target():
    """增量动作 → 基座系目标：p* = p + 0.05·clip(a)，R* = Exp(0.5·clip(a))·R；基座有旋转时按一般齐次变换换算。"""
    rng = np.random.default_rng(3)
    bR = exp_so3([0.2, -0.1, 0.7])
    ss = spec_with_base(bR, (0.3, -0.2, 0.9))
    ad = ControlAdapter(LIBERO_OSC_ACTIONS, ABS, ss)
    for _ in range(50):
        p, R = rng.normal(size=3), exp_so3(rng.normal(size=3))
        a = rng.uniform(-1.5, 1.5, 7)
        out = ad(PolicyAction(a), state(p, R))
        ac = np.clip(a, -1, 1)
        pw, Rw = to_world(out[:3], exp_so3(out[3:6]), ss.base_pos, ss.base_quat)
        assert np.allclose(pw, p + 0.05 * ac[:3], atol=1e-12)
        assert np.allclose(Rw, exp_so3(0.5 * ac[3:6]) @ R, atol=1e-9)
        assert out[6] == a[6]


def test_zero_rotation_keeps_previous_target():
    ad = ControlAdapter(LIBERO_OSC_ACTIONS, ABS, spec_with_base())
    R0, R1 = exp_so3([0.1, 0.2, 0.3]), exp_so3([-0.4, 0.0, 0.2])
    first = ad(PolicyAction(np.r_[0, 0, 0, 0.0, 0, 0, -1]), state([0, 0, 1], R0))     # 第一次：没有上一次，用当前朝向
    assert np.allclose(exp_so3(first[3:6]), R0, atol=1e-12)
    out1 = ad(PolicyAction(np.r_[0, 0, 0, 0.3, 0, 0, -1]), state([0, 0, 1], R0))
    out2 = ad(PolicyAction(np.r_[0.2, 0, 0, 0.0, 0, 0, -1]), state([0, 0, 1], R1))   # 旋转全零：沿用上一次，不是当前的 R1
    assert np.allclose(out2[3:6], out1[3:6], atol=1e-12) and np.allclose(out2[:3], to_base([0.01, 0, 1], np.eye(3), (-0.66, 0, 0.912), (0, 0, 0, 1))[0])
    ad.reset()
    out3 = ad(PolicyAction(np.r_[0, 0, 0, 0.0, 0, 0, -1]), state([0, 0, 1], R1))       # reset 之后又没有上一次
    assert np.allclose(exp_so3(out3[3:6]), R1, atol=1e-12)
    out4 = ad(EefDelta(dpos=np.zeros(3), drot=np.zeros(3), gripper=1.0), state([0, 0, 1], R0))   # 末端增量同样沿用
    assert np.allclose(out4[3:6], out3[3:6], atol=1e-12) and out4[6] == 1.0


def test_eef_target_frames():
    ss = spec_with_base(exp_so3([0, 0, 0.5]))
    ad = ControlAdapter(LIBERO_OSC_ACTIONS, ABS, ss)
    R = exp_so3([0.3, -0.2, 0.1])
    out = ad(EefTarget(pos=np.array([0.4, 0.1, 0.2]), quat=mat_to_quat(R), gripper=-1.0))       # 默认 frame = "base"
    assert np.allclose(out[:3], [0.4, 0.1, 0.2]) and np.allclose(exp_so3(out[3:6]), R, atol=1e-12)   # 环境也是基座系：不换
    for bad in ("world", "robot_base"):
        try:
            ad(EefTarget(pos=np.zeros(3), quat=np.r_[0, 0, 0, 1.0], gripper=-1.0, frame=bad))
        except NotImplementedError:
            continue
        raise AssertionError(f"frame={bad} 应该报错")


def test_rot6d_policy_decoded():
    ss = spec_with_base(exp_so3([0.1, 0, 0.3]))
    ad = ControlAdapter(TARGET10, ABS, ss)
    R = exp_so3([0.5, -0.3, 0.2])
    v = np.r_[0.4, 0.0, 0.3, mat_to_rot6d(R) * 1.01, 0.7]              # 6D 不必正好正交：Gram-Schmidt
    out = ad(PolicyAction(v), state([0, 0, 0], np.eye(3)))
    assert np.allclose(out[:3], [0.4, 0.0, 0.3], atol=1e-12) and np.allclose(exp_so3(out[3:6]), R, atol=1e-9) and out[6] == 0.7
    assert np.allclose(log_so3(quat_to_mat(mat_to_quat(R))), log_so3(R))


def test_target_needs_state_and_base():
    for ad, cmd, st in [(ControlAdapter(LIBERO_OSC_ACTIONS, ABS, spec_with_base()), PolicyAction(np.zeros(7)), None),
                        (ControlAdapter(LIBERO_OSC_ACTIONS, ABS), PolicyAction(np.zeros(7)), state([0, 0, 0], np.eye(3)))]:
        try:
            ad(cmd, st)
        except ValueError:
            continue
        raise AssertionError("缺状态或基座位姿时应该报 ValueError")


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
              test_frequency_mismatch_raises, test_delta_to_target, test_zero_rotation_keeps_previous_target,
              test_eef_target_frames, test_rot6d_policy_decoded, test_target_needs_state_and_base):
        t()
        print(f"通过：{t.__name__}")
