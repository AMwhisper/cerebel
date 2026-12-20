"""示教生成 v2 的冻结设计（只用 numpy）：事件、过渡窗口、偏移轨迹。设计原文见 CLAUDE.md"示教生成 v2"。

范围：#1、#7、#2；只做水平平移；只挪被操作物体，目标不动；单来源。
记号（源示教，帧 t = 0…T−1，第 t 帧的命令是第 t 个动作）：
  g(t)    夹爪命令（> 0 闭合）
  t_c     第一次闭合命令；t_r = t_c 之后第一次张开命令
  t_lift  t_c 之后被操作物体高度第一次 ≥ 初始高度 + LIFT（2 厘米）的帧
  z_e(t)  源示教 EefTarget 标签的 z（基座系）
生成命令：p̃(t) = p(t) + o(t)，R̃ = R，g̃ = g；
  o(t) = d_{j−1} + s(u)(d_j − d_{j−1})，u = clip((t − a_j) / L_j, 0, 1)，s(u) = 3u² − 2u³（d_0 = 0，d_1 = d_A，d_2 = 0）。
  窗口 1：0 → d_A，a_1 = 0；要求 L_1 < t_near，t_near = min{t | z_e(t) < z_e(t_c) + H1}。
  窗口 2：d_A → 0，a_2 = t_lift；t_peak = argmax_{t_lift ≤ t ≤ t_r} z_e(t)，t_far = min{t ≥ t_peak | z_e(t) < z_e(t_r) + H2}；
          要求 z_e(t_peak) ≥ z_e(t_r) + H2，且 t_lift + L_2 ≤ min(t_far, t_r − M)。
  窗口长度 L = ⌈1.5|d| / V⌉（s′ 的最大值是 1.5，所以 |o(t+1) − o(t)| ≤ V）。d_A 用落稳后的实测偏移。
  这种做法保留时间轴与阶段长度，速度会多出 ȯ(t)（每步不超过 V）。
段（segment_id）：A = [0, a_2)（相对被操作物体：接近与抓取，含窗口 1）、B = [a_2, a_2 + L_2)（窗口 2，过渡回原命令）、
  C = [a_2 + L_2, T)（相对目标：搬运与放置，o = 0）。is_interpolated = 这一帧在窗口内（0 < s < 1）。
"""
import math

import numpy as np

H1 = 0.050                  # 窗口 1：t_near 的高度余量（米）
H2 = 0.030                  # 窗口 2：t_peak、t_far 的高度余量（米）
M = 5                       # 窗口 2 必须在释放前 M 步结束
V = 0.005                   # 偏移的最大速度（米 / 步）
R_MAX = 0.070               # 抽样圆盘的半径（米）
LIFT = 0.020                # t_lift：物体抬高 2 厘米
S_SLOPE = 1.5               # s(u) = 3u² − 2u³ 的最大斜率


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return 3 * u * u - 2 * u * u * u


def window_len(d, v=V):
    """窗口长度 L = ⌈1.5|d| / v⌉（步）。d：偏移的长度（米）或向量。去掉 1e-9 以内的浮点误差（如 1.5 × 0.05 / 0.005）。"""
    n = float(np.linalg.norm(d))
    return int(math.ceil(S_SLOPE * n / v - 1e-9))


def gripper_events(g):
    """夹爪命令序列 → {"n_close", "n_open", "t_c", "t_r"}。闭合 = 从 ≤ 0 变成 > 0（第 0 帧就 > 0 也算一次），
    张开 = 从 > 0 变成 ≤ 0。t_c = 第一次闭合命令；t_r = t_c 之后第一次张开命令（没有时为 None）。"""
    c = np.asarray(g) > 0
    prev = np.r_[False, c[:-1]]
    closes = np.where(c & ~prev)[0]
    opens = np.where(~c & prev)[0]
    t_c = int(closes[0]) if len(closes) else None
    after = opens[opens > t_c] if t_c is not None else opens[:0]
    return {"n_close": len(closes), "n_open": len(opens), "t_c": t_c, "t_r": int(after[0]) if len(after) else None}


def lift_time(z_obj, t_c, lift=LIFT):
    """t_c 之后被操作物体高度第一次 ≥ 第 0 帧高度 + lift 的帧；没有时为 None。"""
    z = np.asarray(z_obj)
    idx = np.where(z[t_c + 1:] >= z[0] + lift)[0]
    return int(t_c + 1 + idx[0]) if len(idx) else None


def window_times(z_e, t_c, t_lift, t_r, h1=H1, h2=H2):
    """过渡窗口需要的时刻：{"t_near", "t_peak", "t_far", "peak_ok"}（t_lift、t_r 为 None 时窗口 2 的量为 None）。"""
    z = np.asarray(z_e)
    t_near = int(np.where(z < z[t_c] + h1)[0][0])                   # z_e(t_c) 自己满足，所以 t_near ≤ t_c
    out = {"t_near": t_near, "t_peak": None, "t_far": None, "peak_ok": False}
    if t_lift is None or t_r is None or not t_c < t_lift < t_r:
        return out
    t_peak = t_lift + int(np.argmax(z[t_lift:t_r + 1]))
    far = np.where(z[t_peak:] < z[t_r] + h2)[0]                     # z_e(t_r) 自己满足，所以一定存在且 ≤ t_r
    out.update(t_peak=t_peak, t_far=int(t_peak + far[0]), peak_ok=bool(z[t_peak] >= z[t_r] + h2))
    return out


def window1_fits(times, L1):
    return L1 < times["t_near"]


def window2_fits(times, t_lift, t_r, L2, m=M):
    """窗口 2 放得下：z_e(t_peak) ≥ z_e(t_r) + H2，且 t_lift + L2 ≤ min(t_far, t_r − M)。"""
    return bool(times["peak_ok"]) and t_lift + L2 <= min(times["t_far"], t_r - m)


def window2_max_len(times, t_lift, t_r, m=M):
    """窗口 2 能放下的最大长度（不满足 peak_ok 时为 0）。"""
    if not times["peak_ok"]:
        return 0
    return max(0, min(times["t_far"], t_r - m) - t_lift)


def offset_traj(T, d_A, a2, L1, L2):
    """偏移轨迹 o(t)，t = 0…T−1 → (o [T, len(d_A)], s1 [T], s2 [T])。窗口 1 = [0, L1)，窗口 2 = [a2, a2 + L2)。
    t < a2 时 o = s(t / L1)·d_A；t ≥ a2 时 o = d_A + s((t − a2) / L2)(0 − d_A)。L = 0 表示不需要窗口（d_A = 0）。"""
    d = np.asarray(d_A, dtype=np.float64)
    t = np.arange(T, dtype=np.float64)
    s1 = smoothstep(t / L1) if L1 > 0 else np.ones(T)
    s2 = smoothstep((t - a2) / L2) if L2 > 0 else (t >= a2).astype(np.float64)
    o = np.where((t < a2)[:, None], s1[:, None] * d, d + s2[:, None] * (0.0 - d))
    return o, s1, s2


def segment_ids(T, a2, L1, L2):
    """逐帧的段（"A" / "B" / "C"）与 is_interpolated（在窗口内，0 < s < 1）。"""
    t = np.arange(T)
    seg = np.where(t < a2, "A", np.where(t < a2 + L2, "B", "C"))
    _, s1, s2 = offset_traj(T, np.zeros(1), a2, L1, L2)
    interp = ((t < a2) & (s1 > 0) & (s1 < 1)) | ((t >= a2) & (s2 > 0) & (s2 < 1))
    return seg, interp


if __name__ == "__main__":                                          # 自检
    assert window_len(0.05) == 15 and window_len(0.07) == 21 and window_len(0.02) == 6 and window_len(0.0) == 0
    o, s1, s2 = offset_traj(100, [0.05, 0.0], a2=60, L1=15, L2=15)
    assert np.allclose(o[0], 0) and np.allclose(o[15:60], [0.05, 0]) and np.allclose(o[75:], 0)
    assert np.abs(np.diff(o, axis=0)).max() <= V + 1e-12
    ev = gripper_events([-1, -1, 1, 1, 1, -1, -1, 1, -1])
    assert ev == {"n_close": 2, "n_open": 2, "t_c": 2, "t_r": 5}
    seg, interp = segment_ids(100, 60, 15, 15)
    assert seg[59] == "A" and seg[60] == "B" and seg[75] == "C" and interp[1] and not interp[0] and not interp[30]
    print("demogen.design 自检通过")
