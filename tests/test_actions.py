"""动作表示的换算（cerebel.actions）：与 robosuite 的约定、旋转全零的例外、基座系的一般齐次变换、10 维标签。

    python tests/test_actions.py
    pytest tests/test_actions.py

与 robosuite 控制器逐步比较的核对（独立来源）在 scripts/verify_eef_targets.py，需要 LIBERO 和示教数据。
"""
import numpy as np

from cerebel.actions import (delta_target, delta_targets, eef_target_labels, exp_so3, log_so3, mat_to_quat,
                             mat_to_rot6d, quat_to_mat, rot6d_to_mat, rot_angle, to_base, to_world)

RNG = np.random.default_rng(0)


def rand_rot():
    return exp_so3(RNG.normal(size=3) * RNG.uniform(0.1, 3.0))


def test_representations():
    for _ in range(100):
        R = rand_rot()
        assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-10)
        assert np.allclose(quat_to_mat(mat_to_quat(R)), R, atol=1e-12)
        assert np.allclose(rot6d_to_mat(mat_to_rot6d(R)), R, atol=1e-12)
    for th in (1e-8, 1e-4, 1.0, 3.1):
        assert abs(rot_angle(np.eye(3), exp_so3([th, 0, 0])) - th) < 1e-12


def test_delta_target_formula():
    """p* = p + 0.05·clip(a_pos)；R* = Exp(0.5·clip(a_rot)) · R（世界系左乘）。"""
    p, R = RNG.normal(size=3), rand_rot()
    a = np.array([0.4, -1.7, 0.2, 0.3, -0.2, 2.5, 1.0])               # 超出 [-1, 1] 的分量先截断
    pt, Rt, zero = delta_target(p, R, a)
    ac = np.clip(a, -1, 1)
    assert not zero and np.allclose(pt, p + 0.05 * ac[:3], atol=1e-15)
    assert np.allclose(Rt, exp_so3(0.5 * ac[3:6]) @ R, atol=1e-15)
    assert not np.allclose(Rt, R @ exp_so3(0.5 * ac[3:6]))           # 不是右乘


def test_zero_rotation_keeps_previous_target():
    eef_R = np.stack([rand_rot() for _ in range(4)])
    eef_p = RNG.normal(size=(4, 3))
    acts = np.array([[0, 0, 0, 0.1, 0, 0, -1], [0.2, 0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0.3, 0, 1]], float)
    P, Rs, Z = delta_targets(eef_p, eef_R, acts)
    assert Z.tolist() == [False, True, True, False]
    assert np.array_equal(Rs[1], Rs[0]) and np.array_equal(Rs[2], Rs[0])   # 沿用上一步的目标，不是当前朝向
    assert np.allclose(P[1], eef_p[1] + 0.05 * acts[1, :3])               # 位置照常相对当前位置
    _, R0, z0 = delta_target(eef_p[0], eef_R[0], [0, 0, 0, 0, 0, 0])      # 第一步没有上一步：用当前朝向
    assert z0 and np.array_equal(R0, eef_R[0])


def test_base_frame_general_transform():
    """基座有旋转时也对：T_base^{-1}·T 与逐点算的结果一致，往返不变。"""
    bp, bR = RNG.normal(size=3), rand_rot()
    bq = mat_to_quat(bR)
    p, R = RNG.normal(size=(5, 3)), np.stack([rand_rot() for _ in range(5)])
    pb, Rb = to_base(p, R, bp, bq)
    for i in range(5):
        assert np.allclose(pb[i], bR.T @ (p[i] - bp), atol=1e-12) and np.allclose(Rb[i], bR.T @ R[i], atol=1e-12)
    pw, Rw = to_world(pb, Rb, bp, bq)
    assert np.allclose(pw, p, atol=1e-12) and np.allclose(Rw, R, atol=1e-12)


def test_labels_layout():
    T = 6
    eef_p, eef_q = RNG.normal(size=(T, 3)), np.stack([mat_to_quat(rand_rot()) for _ in range(T)])
    acts = RNG.uniform(-1, 1, size=(T, 7))
    lab, Z = eef_target_labels(eef_p, eef_q, acts, (-0.66, 0.0, 0.912), (0, 0, 0, 1))
    assert lab.shape == (T, 10) and not Z.any()
    P, Rs, _ = delta_targets(eef_p, quat_to_mat(eef_q), acts)
    assert np.allclose(lab[:, :3], P - np.array([-0.66, 0.0, 0.912]), atol=1e-12)   # 基座只有平移时 = 减去基座位置
    assert np.allclose(lab[:, 3:9], mat_to_rot6d(Rs), atol=1e-12)
    assert np.array_equal(lab[:, 9], acts[:, 6])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("actions 测试通过")
