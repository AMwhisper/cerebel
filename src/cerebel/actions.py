"""动作表示的换算（只依赖 numpy）：末端增量 ↔ 末端目标位姿，世界系 ↔ 机器人基座系，四元数 / 轴角 / 旋转矩阵 / 6D。

    p*, R*, zero = delta_targets(eef_pos, eef_R, actions)        # 示教的增量动作 → 每步控制器的目标位姿（世界系）
    labels = eef_target_labels(eef_pos, eef_quat, actions, base_pos, base_quat)   # 基座系的 10 维标签

**增量动作 → 控制器目标**（robosuite 1.4 OSC_POSE 增量模式，osc.py 的 set_goal、control_utils.py；LIBERO 用默认配置）：
  a ← clip(a, -1, 1)
  p* = p + pos_scale · a_pos                      （pos_scale = 0.05 米）
  R* = Exp(rot_scale · a_rot) · R                 （rot_scale = 0.5 弧度；世界系左乘，Exp 是轴角 → 旋转矩阵）
  a_rot 三个分量恰好全为 0 时，robosuite 不更新目标朝向：R* 沿用上一步的 R*（回合第一步没有上一步时用当前的 R，另行标记）。
  p、R 是这一步执行前的实际末端位姿，不是上一步的目标。

**末端的约定与 State 相同**：位置 = 夹爪的 grip site（eef_pos），朝向 = 手部刚体的朝向（eef_quat，xyzw）。
  robosuite 的控制器跟踪的是 grip site（TCP）的朝向，它与手部刚体只差一个固定的旋转 C = R(StateSpec.tcp_offset)
  （R_tcp = R_hand · C；LIBERO 的 Panda 是绕 z 转 −90°，对应真实机械臂的 TCP 偏移）。世界系左乘的增量与右乘的常数可以交换，
  所以 R* 直接用 eef_quat 的约定表示；需要给控制器绝对目标时，由环境自己乘上 C（envs/libero/scene.py 的绝对模式）。

**基座系**：T_base^{-1} · T（一般的齐次变换，不假定基座只有平移）；基座位姿取自 StateSpec（base_pos、base_quat xyzw）。
**10 维标签**：[基座系位置 3, 基座系朝向 R* 的 6D（前两列）6, 夹爪 1（原样，-1 张开 / +1 闭合）]。
"""
import numpy as np

POS_SCALE, ROT_SCALE = 0.05, 0.5                                    # OSC_POSE 默认配置：动作 1.0 = 5 厘米 / 0.5 弧度


# ======================================================================
# 旋转的表示
# ======================================================================
def quat_to_mat(q):
    """xyzw 四元数 [..., 4] → 旋转矩阵 [..., 3, 3]（先归一化）。"""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_to_quat(R):
    """旋转矩阵 [3, 3] → xyzw 四元数（w ≥ 0）。"""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i], q[j], q[k] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q if q[3] >= 0 else -q


def exp_so3(v):
    """轴角（旋转向量，弧度）[3] → 旋转矩阵（Rodrigues）。角度恰好为 0 时是单位矩阵。"""
    v = np.asarray(v, dtype=np.float64)
    th = float(np.linalg.norm(v))
    if th == 0.0:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def log_so3(R):
    """旋转矩阵 → 轴角 [3]（角度在 [0, π]）。"""
    q = mat_to_quat(R)
    s = float(np.linalg.norm(q[:3]))
    if s < 1e-12:
        return np.zeros(3)
    th = 2.0 * np.arctan2(s, q[3])
    return q[:3] / s * th


def rot_angle(Ra, Rb):
    """两个旋转之间的夹角（弧度）：A = Ra^T Rb，θ = atan2(|vee((A − A^T)/2)|, (tr A − 1)/2)。
    不用 arccos((tr A − 1)/2)：小角度时它对误差极敏感，矩阵有 1e-9 的不正交（如 robosuite 的 float32 quat2mat）就会算出 ~6e-5。"""
    A = np.asarray(Ra, dtype=np.float64).T @ np.asarray(Rb, dtype=np.float64)
    s = 0.5 * np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])
    return float(np.arctan2(np.linalg.norm(s), (np.trace(A) - 1.0) / 2.0))


def mat_to_rot6d(R):
    """旋转矩阵 [..., 3, 3] → 6D（前两列，先第一列再第二列）[..., 6]，与 obs.libero_goal.quat_to_rot6d 的排列相同。"""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_mat(r):
    """6D [6] → 旋转矩阵（Gram-Schmidt：第一列归一化，第二列去掉第一列的分量后归一化，第三列 = 叉积）。"""
    r = np.asarray(r, dtype=np.float64)
    a = r[:3] / np.linalg.norm(r[:3])
    b = r[3:6] - np.dot(a, r[3:6]) * a
    b = b / np.linalg.norm(b)
    return np.stack([a, b, np.cross(a, b)], axis=1)


# ======================================================================
# 坐标系
# ======================================================================
def to_base(p, R, base_pos, base_quat):
    """世界系位姿 (p, R) → 基座系：T_base^{-1} · T。p [..., 3]、R [..., 3, 3]。"""
    Rb = quat_to_mat(base_quat)
    pb = np.asarray(base_pos, dtype=np.float64)
    return (np.asarray(p, dtype=np.float64) - pb) @ Rb, np.einsum("ji,...jk->...ik", Rb, np.asarray(R, dtype=np.float64))


def to_world(p, R, base_pos, base_quat):
    """基座系位姿 → 世界系：T_base · T。"""
    Rb = quat_to_mat(base_quat)
    return np.asarray(p, dtype=np.float64) @ Rb.T + np.asarray(base_pos, dtype=np.float64), Rb @ np.asarray(R, dtype=np.float64)


# ======================================================================
# 增量动作 → 控制器目标
# ======================================================================
def delta_target(p, R, a, prev_R=None, pos_scale=POS_SCALE, rot_scale=ROT_SCALE):
    """一步：当前实际位姿 (p, R) 与增量动作 a（前 6 维）→ 目标 (p*, R*)，以及"旋转全为 0"的标记。
    旋转全为 0 时 R* = prev_R（没有上一步时用 R）。"""
    a = np.clip(np.asarray(a, dtype=np.float64)[:6], -1.0, 1.0)
    p_t = np.asarray(p, dtype=np.float64) + pos_scale * a[:3]
    zero = bool(np.all(a[3:6] == 0.0))
    if zero:
        R_t = np.array(prev_R if prev_R is not None else R, dtype=np.float64)
    else:
        R_t = exp_so3(rot_scale * a[3:6]) @ np.asarray(R, dtype=np.float64)
    return p_t, R_t, zero


def delta_targets(eef_pos, eef_R, actions, pos_scale=POS_SCALE, rot_scale=ROT_SCALE):
    """一条示教：[T, 3] 位置、[T, 3, 3] 朝向、[T, ≥6] 增量动作 → p* [T, 3]、R* [T, 3, 3]、旋转全零的标记 [T]。
    第 t 步用第 t 帧的实际位姿（states[t] ↔ actions[t]）。"""
    T = len(actions)
    P, Rs, Z = np.zeros((T, 3)), np.zeros((T, 3, 3)), np.zeros(T, bool)
    prev = None
    for t in range(T):
        P[t], Rs[t], Z[t] = delta_target(eef_pos[t], eef_R[t], actions[t], prev, pos_scale, rot_scale)
        prev = Rs[t]
    return P, Rs, Z


def eef_target_labels(eef_pos, eef_quat, actions, base_pos, base_quat):
    """一条示教的 10 维标签 [T, 10]：基座系位置 3 + 基座系 R* 的 6D 6 + 夹爪 1。
    另返回旋转全零的标记 [T]（第 0 步若为真，那一步沿用的是当前朝向，不是录制时控制器的旧目标）。"""
    actions = np.asarray(actions, dtype=np.float64)
    P, Rs, Z = delta_targets(eef_pos, quat_to_mat(eef_quat), actions)
    Pb, Rb = to_base(P, Rs, base_pos, base_quat)
    return np.concatenate([Pb, mat_to_rot6d(Rb), actions[:, 6:7]], axis=1), Z


if __name__ == "__main__":                                          # 自检：python -m cerebel.actions
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.normal(size=3) * rng.uniform(0, 3)
        R = exp_so3(v)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
        assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-10)
        assert np.allclose(quat_to_mat(mat_to_quat(R)), R, atol=1e-12)
        assert np.allclose(rot6d_to_mat(mat_to_rot6d(R)), R, atol=1e-12)
        bp, bq = rng.normal(size=3), mat_to_quat(exp_so3(rng.normal(size=3)))
        p = rng.normal(size=3)
        pb, Rb = to_base(p, R, bp, bq)
        p2, R2 = to_world(pb, Rb, bp, bq)
        assert np.allclose(p2, p, atol=1e-12) and np.allclose(R2, R, atol=1e-12)
    # 旋转全零：沿用上一步的目标
    R0 = exp_so3([0.1, 0.2, 0.3])
    _, R1, z1 = delta_target(np.zeros(3), R0, [0, 0, 0, 0.2, 0, 0])
    _, R2, z2 = delta_target(np.zeros(3), np.eye(3), [0.1, 0, 0, 0, 0, 0], prev_R=R1)
    assert not z1 and z2 and np.array_equal(R2, R1)
    for th in (1e-7, 1e-3, 0.5, 3.0):                               # 夹角：小角度也准
        assert abs(rot_angle(np.eye(3), exp_so3([0, 0, th])) - th) < 1e-12
    print("actions 自检通过：Exp / Log、四元数、6D、基座系往返；旋转全零时沿用上一步的目标")
