"""示教生成 v2 · 命令与两种标签（只用 numpy）。

命令：源示教的 EefTarget 标签（基座系 10 维：位置 3、6D 朝向 6、夹爪 1；末端约定同 State：位置 = grip site，朝向 = 手部刚体）
  → 生成命令 p̃(t) = p(t) + o(t)，R̃ = R，g̃ = g → 环境绝对模式的命令 [位置 3, 轴角 3, 夹爪 1]（基座系）。
  基座与世界平行（StateSpec），水平偏移 o 在两个坐标系里相同。
EefTarget 标签 = 下发的目标（就是生成命令换回 10 维）。
增量标签（OSC_POSE 增量模式的定义，见 cerebel.actions）：控制器在 set_goal 时读到的 grip site 位姿 (p_c, R_c)、
  读回的目标 (p*, R*)（世界系、grip site）：
    a_pos = (p* − p_c) / 0.05（不截断）
    a_rot = Log(R* · R_cᵀ) / 0.5（世界系左乘的增量；与右乘的 TCP 固定旋转可交换，所以手部刚体与 grip site 的增量相同）
  正向重建：p̂ = p_c + 0.05·a_pos；R̂ = Exp(0.5·a_rot)·R_c，a_rot 恰好全为 0 时 OSC 沿用上一次的目标朝向（R̂ = 上一步的 R*）。
增量分级（逐步，平移与旋转分开）：0 = 在原归一化器范围内；1 = 超出原归一化器、但 |a| ≤ 1（物理范围内，保留）；
  2 = |a| > 1（超出物理范围：这条示教不进入两种表示的共同集合，不静默截断）。
"""
import numpy as np

from cerebel.actions import POS_SCALE, ROT_SCALE, exp_so3, log_so3, mat_to_rot6d, rot6d_to_mat, rot_angle


def commands_from_labels(labels, offset):
    """labels [T, 10]、offset [T, 2]（水平偏移，米）→ (绝对模式的命令 [T, 7]，EefTarget 标签 [T, 10])。"""
    labels = np.asarray(labels, dtype=np.float64)
    T = len(labels)
    cmd, lab = np.zeros((T, 7)), labels.copy()
    lab[:, :2] += np.asarray(offset, dtype=np.float64)
    for t in range(T):
        cmd[t] = np.r_[lab[t, :3], log_so3(rot6d_to_mat(lab[t, 3:9])), lab[t, 9]]
    return cmd, lab


def command_at(label, offset):
    """单步版本的 commands_from_labels（P4b 逐步决定偏移时用，运算与之逐位相同）：label [10]、offset [2] → (命令 [7]，EefTarget 标签 [10])。"""
    lab = np.array(label, dtype=np.float64)
    lab[:2] += np.asarray(offset, dtype=np.float64)
    return np.r_[lab[:3], log_so3(rot6d_to_mat(lab[3:9])), lab[9]], lab


def delta_labels(p_c, R_c, p_goal, R_goal, gripper):
    """增量标签 [T, 7]：p_c [T, 3]、R_c [T, 3, 3]（控制器 set_goal 时读到的 grip site 位姿），p_goal、R_goal（读回的目标），夹爪 [T]。"""
    T = len(p_c)
    a = np.zeros((T, 7))
    a[:, :3] = (np.asarray(p_goal) - np.asarray(p_c)) / POS_SCALE
    for t in range(T):
        a[t, 3:6] = log_so3(np.asarray(R_goal[t]) @ np.asarray(R_c[t]).T) / ROT_SCALE
    a[:, 6] = gripper
    return a


def forward_reconstruct(p_c, R_c, a, R_prev0=None):
    """按 OSC 增量的定义（不截断）从 (p_c, R_c, a) 重建目标 → (p̂ [T, 3], R̂ [T, 3, 3], 旋转全零的步数)。
    R_prev0：第 0 步之前的目标朝向（旋转全零时用；None = 当前朝向）。"""
    T = len(a)
    P, R = np.zeros((T, 3)), np.zeros((T, 3, 3))
    prev, n_zero = R_prev0, 0
    for t in range(T):
        P[t] = np.asarray(p_c[t]) + POS_SCALE * a[t, :3]
        if np.all(a[t, 3:6] == 0.0):
            n_zero += 1
            R[t] = prev if prev is not None else R_c[t]
        else:
            R[t] = exp_so3(ROT_SCALE * a[t, 3:6]) @ np.asarray(R_c[t])
        prev = R[t]
    return P, R, n_zero


def reconstruction_error(P, R, p_goal, R_goal):
    """正向重建误差：位置（米，逐步的最大分量差的最大值）、朝向（弧度，逐步夹角的最大值）。"""
    pe = float(np.abs(P - np.asarray(p_goal)).max()) if len(P) else 0.0
    re = max((rot_angle(R[t], R_goal[t]) for t in range(len(R))), default=0.0)
    return pe, re


def grade(a, lo, hi):
    """逐步分级 → (平移 [T]，旋转 [T])，0 / 1 / 2 见模块说明。lo、hi：原归一化器 [-1, 1] 对应的动作范围（7 维）。"""
    a = np.asarray(a)

    def one(sl):
        x = a[:, sl]
        out = np.zeros(len(a), dtype=int)
        out[np.any((x < lo[sl]) | (x > hi[sl]), axis=1)] = 1
        out[np.any(np.abs(x) > 1.0, axis=1)] = 2
        return out
    return one(slice(0, 3)), one(slice(3, 6))


def eef_label(p_base, R_base, gripper):
    """基座系位姿 → 10 维 EefTarget 标签。"""
    return np.r_[p_base, mat_to_rot6d(R_base), gripper]


if __name__ == "__main__":                                          # 自检：反算 → 正向重建
    rng = np.random.default_rng(0)
    T = 50
    p_c = rng.normal(size=(T, 3)) * 0.1
    R_c = np.stack([exp_so3(rng.normal(size=3)) for _ in range(T)])
    a_true = rng.uniform(-0.9, 0.9, size=(T, 7))
    P_goal = p_c + POS_SCALE * a_true[:, :3]
    R_goal = np.stack([exp_so3(ROT_SCALE * a_true[t, 3:6]) @ R_c[t] for t in range(T)])
    a = delta_labels(p_c, R_c, P_goal, R_goal, a_true[:, 6])
    assert np.allclose(a, a_true, atol=1e-9)
    P, R, nz = forward_reconstruct(p_c, R_c, a)
    pe, re = reconstruction_error(P, R, P_goal, R_goal)
    assert pe < 1e-12 and re < 1e-9 and nz == 0
    lo, hi = -0.9375 * np.ones(7), 0.9375 * np.ones(7)
    g_t, g_r = grade(np.array([[0.5, 0, 0, 0, 0, 0, 1], [0.95, 0, 0, 0, 0, 0, 1], [1.2, 0, 0, 0, 0, 0, 1]]), lo, hi)
    assert g_t.tolist() == [0, 1, 2] and g_r.tolist() == [0, 0, 0]
    print("demogen.labels 自检通过")
