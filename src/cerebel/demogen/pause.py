"""示教生成 v2 · P4b 暂停式推进（只用 numpy）。设计见 CLAUDE.md"P4b"。

记号：t = 重放步 = 源帧号（第 t 步执行第 t 个命令）；d_A = 落稳后的实测偏移；L = window_len(d_A)（L1 = L2 = L）。
时限（最后允许的完成步）：D1 = t_near − 1，D2 = min(t_far, t_r − M)（与 window1_fits、window2_fits 相同）。
进度索引 n1(t)、n2(t) ∈ {0, …, L}；偏移与 design.offset_traj 同一表达式、同一运算顺序：
  t < t_lift 时 o(t) = s(n1(t) / L)·d_A；t ≥ t_lift 时 o(t) = d_A + s(n2(t) / L)·(0 − d_A)。
  P4 的原规则相当于 n1(t) = min(t, L)、n2(t) = min(t − t_lift, L)。
可调步：1 ≤ t < t_lift 且 n1(t−1) < L（窗口 1 未完成），或 t > t_lift 且 n2(t−1) < L（窗口 2 未完成）；其余是固定步（偏移不能变）。
每一步（合法 = 这一步命令的平移增量三个分量都满足 |a_pos| ≤ 1，由调用方按当前状态判断）：
  可调步：推进 n = n_prev + 1，合法就采用；否则暂停 n = n_prev，条件是保持合法、且暂停后仍能按时完成（t + (L − n_prev) ≤ D）；
    否则补救失败（保持也不合法 → "两种都不合法"；保持合法但会逾期 → "终点逾期"）。一步最多推进 1，禁止跳步追赶。
  固定步：不合法 → 补救失败，原因"固定步越界"。
  旋转越界（执行之后才知道，见 mark_rotation）→ 补救失败，原因"旋转越界"；同一步平移也失败时按平移的原因记。
  补救失败之后（诊断续跑）：从失败的这一步起不再暂停，可调步一律推进。
完成步：t1* = 第一个 n1 = L 的步，t2* = 第一个 n2 = L 的步；实际窗口长度 L1_act = t1*、L2_act = t2* − t_lift。
"""
import numpy as np

from cerebel.demogen.design import smoothstep

FAIL_BOTH = "两种都不合法"
FAIL_LATE = "终点逾期"
FAIL_FIXED = "固定步越界"
FAIL_ROT = "旋转越界"
FAIL_ORDER = (FAIL_BOTH, FAIL_LATE, FAIL_FIXED, FAIL_ROT)


def offset_at(t, n1, n2, L, t_lift, d_A):
    """第 t 步的偏移（与 design.offset_traj 逐位相同的运算）。L = 0 表示不需要窗口（s = 1）。"""
    d = np.asarray(d_A, dtype=np.float64)
    if t < t_lift:
        s = smoothstep(n1 / L) if L > 0 else 1.0
        return s * d
    s = smoothstep(n2 / L) if L > 0 else 1.0
    return d + s * (0.0 - d)


def step_kind(t, n1_prev, n2_prev, L, t_lift):
    """"w1" / "w2"（可调步）或 "fixed"。"""
    if 1 <= t < t_lift and n1_prev < L:
        return "w1"
    if t > t_lift and n2_prev < L:
        return "w2"
    return "fixed"


class PauseSchedule:
    """逐步的暂停式推进。用法：每一步 o = sched.step(t, legal)，legal(o) → (合法, max|a_pos|)；执行之后若旋转越界调用 mark_rotation(t)。
    记录逐步的 n1、n2、决定（"advance" / "pause" / "fixed"）、暂停标记，以及每次检查过的候选的 max|a_pos|。"""

    def __init__(self, T, d_A, L, t_lift, D1, D2):
        if not (L <= D1 < t_lift and t_lift + L <= D2):
            raise ValueError(f"窗口放不下：L {L}，D1 {D1}，t_lift {t_lift}，D2 {D2}")
        self.T, self.d_A, self.L, self.t_lift, self.D1, self.D2 = T, np.asarray(d_A, dtype=np.float64), L, t_lift, D1, D2
        self.n1 = np.zeros(T, dtype=int)
        self.n2 = np.zeros(T, dtype=int)
        self.kind = [""] * T
        self.decision = [""] * T
        self.paused = np.zeros(T, dtype=bool)
        self.cand = {}                                  # t → {"advance": max|a|, "hold": max|a|}（检查过的候选）
        self.failed = None                              # {"step", "reason", "kind"}
        self.n_out = 0                                  # 诊断续跑里不合法的步数（推进后照实执行）
        self._p1 = self._p2 = 0

    def _fail(self, t, reason, kind):
        if self.failed is None:
            self.failed = {"step": int(t), "reason": reason, "kind": kind}

    def step(self, t, legal):
        """第 t 步：决定进度，返回这一步的偏移 o（水平 2 维）。"""
        L, tl = self.L, self.t_lift
        k = step_kind(t, self._p1, self._p2, L, tl)
        self.kind[t] = k
        n1, n2 = self._p1, (0 if t <= tl else self._p2)
        if k == "fixed":
            o = offset_at(t, n1, n2, L, tl, self.d_A)
            ok, amax = legal(o)
            self.cand[t] = {"fixed": amax}
            if not ok:
                self.n_out += 1
                self._fail(t, FAIL_FIXED, k)
            dec = "fixed"
        else:
            n_prev, D = (self._p1, self.D1) if k == "w1" else (self._p2, self.D2)
            adv = (n_prev + 1, n2) if k == "w1" else (n1, n_prev + 1)
            o = offset_at(t, adv[0], adv[1], L, tl, self.d_A)
            ok, amax = legal(o)
            self.cand[t] = {"advance": amax}
            dec = "advance"
            if not ok and self.failed is not None:     # 诊断续跑：一律推进
                self.n_out += 1
            elif not ok:
                o_h = offset_at(t, n1, n2, L, tl, self.d_A)
                ok_h, amax_h = legal(o_h)
                self.cand[t]["hold"] = amax_h
                if ok_h and t + (L - n_prev) <= D:
                    o, dec = o_h, "pause"
                    self.paused[t] = True
                else:
                    self.n_out += 1
                    self._fail(t, FAIL_BOTH if not ok_h else FAIL_LATE, k)
            if dec == "advance":
                n1, n2 = adv
        self.n1[t], self.n2[t] = n1, n2
        self.decision[t] = dec
        self._p1, self._p2 = n1, n2
        return o

    def mark_rotation(self, t):
        """第 t 步执行之后发现旋转增量越界：补救失败（同一步平移已失败时保留平移的原因）；从下一步起不再暂停。"""
        self._fail(t, FAIL_ROT, self.kind[t])

    def completion(self):
        """(t1*, t2*, L1_act, L2_act)；窗口没有完成时对应的量为 None。"""
        tl = self.t_lift
        w1 = np.where((np.arange(self.T) < tl) & (self.n1 == self.L))[0]
        w2 = np.where((np.arange(self.T) >= tl) & (self.n2 == self.L))[0]
        t1 = int(w1[0]) if len(w1) else None
        t2 = int(w2[0]) if len(w2) else None
        return t1, t2, t1, (t2 - tl if t2 is not None else None)

    def summary(self):
        t1, t2, L1a, L2a = self.completion()
        return {"n_pause": int(self.paused.sum()), "n_pause_w1": int(self.paused[:self.t_lift].sum()),
                "n_pause_w2": int(self.paused[self.t_lift:].sum()), "failed": self.failed, "n_out": self.n_out,
                "t1": t1, "t2": t2, "L1_act": L1a, "L2_act": L2a}


def pause_segments(T, t_lift, n1, n2, L, L2_act):
    """逐帧的段与 is_interpolated（实际窗口）：A = [0, t_lift)，B = [t_lift, t_lift + L2_act)，C = 其余；
    is_interpolated：t < t_lift 且 0 < n1(t) < L，或 t ≥ t_lift 且 0 < n2(t) < L。"""
    t = np.arange(T)
    seg = np.where(t < t_lift, "A", np.where(t < t_lift + L2_act, "B", "C"))
    n1, n2 = np.asarray(n1), np.asarray(n2)
    interp = ((t < t_lift) & (n1 > 0) & (n1 < L)) | ((t >= t_lift) & (n2 > 0) & (n2 < L))
    return seg, interp


def simulate(T, d_A, L, t_lift, D1, D2, legal):
    """不接仿真的整条推进（测试用）：legal(t, o) → bool。→ (偏移 [T, 2], PauseSchedule)。"""
    sch = PauseSchedule(T, d_A, L, t_lift, D1, D2)
    o = np.array([sch.step(t, lambda x, t=t: (bool(legal(t, x)), 0.0)) for t in range(T)])
    return o, sch


if __name__ == "__main__":                                          # 自检：合法性恒为真时与 offset_traj 逐位相同
    from cerebel.demogen.design import offset_traj, segment_ids
    for T, d, L, tl in ((100, [0.05, 0.0], 15, 60), (80, [-0.013, 0.031], 11, 40), (120, [0.0, -0.07], 21, 70)):
        o, sch = simulate(T, d, L, tl, L + 3, tl + L + 2, lambda t, x: True)
        ref, _, _ = offset_traj(T, d, tl, L, L)
        assert np.array_equal(o, ref) and sch.summary()["n_pause"] == 0 and sch.completion()[2:] == (L, L)
        s1, i1 = pause_segments(T, tl, sch.n1, sch.n2, L, L)
        s0, i0 = segment_ids(T, tl, L, L)
        assert np.array_equal(s1, s0) and np.array_equal(i1, i0)
    print("demogen.pause 自检通过")
