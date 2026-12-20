"""示教生成 v2 的冻结设计与 P1 统计（cerebel.demogen.design、stats、sources）。

    python tests/test_demogen.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_demogen.py

合成数据：窗口长度、偏移轨迹（端点、连续、每步不超过 V）、段与插值标记、夹爪事件、t_lift、过渡窗口的时刻；
β、逐轴回归、理论预测在 D = 0 时退回原值、ICC；增量标签的反算与正向重建、分级；接触规则、手指穿透、抓取稳定性。真实数据（没有提取文件时跳过）：P1 的点估计与 P3 的计数。
"""
from pathlib import Path

import numpy as np
import pytest

from cerebel.demogen import design as Dg
from cerebel.demogen import stats as S


def test_window_len():
    assert [Dg.window_len(r / 100) for r in (2, 5, 7)] == [6, 15, 21]
    assert Dg.window_len([0.03, 0.04]) == 15 and Dg.window_len(0.0) == 0
    assert Dg.window_len(0.0501) == 16                              # 实测偏移比 5 厘米多一点 → 多一步


@pytest.mark.parametrize("d", [[0.05, 0.0], [-0.03, 0.06], [0.0, -0.02]])
def test_offset_traj(d):
    L = Dg.window_len(d)
    T, a2 = 120, 70
    o, s1, s2 = Dg.offset_traj(T, d, a2, L, L)
    assert np.allclose(o[0], 0) and np.allclose(o[L:a2], d) and np.allclose(o[a2], d) and np.allclose(o[a2 + L:], 0)
    assert np.linalg.norm(np.diff(o, axis=0), axis=1).max() <= Dg.V + 1e-12     # 每步不超过 V
    seg, interp = Dg.segment_ids(T, a2, L, L)
    assert (seg[:a2] == "A").all() and (seg[a2:a2 + L] == "B").all() and (seg[a2 + L:] == "C").all()
    assert interp.sum() == 2 * (L - 1)                              # 每个窗口里 0 < s < 1 的帧：t = 1 … L − 1


def test_events_and_windows():
    g = np.r_[-np.ones(10), np.ones(30), -np.ones(10)]
    ev = Dg.gripper_events(g)
    assert ev == {"n_close": 1, "n_open": 1, "t_c": 10, "t_r": 40}
    assert Dg.gripper_events(np.r_[np.ones(3), -np.ones(2)])["n_close"] == 1    # 第 0 帧就闭合也算一次
    assert Dg.gripper_events(np.r_[-np.ones(3), np.ones(2)])["t_r"] is None
    z_obj = np.r_[np.zeros(15), np.linspace(0, 0.1, 35)]            # 第 15 帧起抬高
    t_lift = Dg.lift_time(z_obj, 10)
    assert z_obj[t_lift] >= 0.02 > z_obj[t_lift - 1]
    z_e = np.r_[np.linspace(0.3, 0.0, 11), np.linspace(0.0, 0.2, 15), np.linspace(0.2, 0.05, 24)]   # 下降、抬起、放下
    tm = Dg.window_times(z_e, 10, t_lift, 40)
    assert z_e[tm["t_near"]] < z_e[10] + Dg.H1 <= z_e[tm["t_near"] - 1]
    assert tm["t_peak"] == 25 and tm["peak_ok"]
    assert z_e[tm["t_far"]] < z_e[40] + Dg.H2 <= z_e[tm["t_far"] - 1]
    n = Dg.window2_max_len(tm, t_lift, 40)
    assert n == min(tm["t_far"], 40 - Dg.M) - t_lift > 0
    assert Dg.window2_fits(tm, t_lift, 40, n) and not Dg.window2_fits(tm, t_lift, 40, n + 1)


def test_stats():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 10, (48, 2))
    e = x @ np.diag([1.2, 0.8]) + rng.normal(0, 2, (48, 2))
    reg = S.axis_regression(x, e)
    for j in range(2):
        b, a = np.polyfit(x[:, j], e[:, j], 1)
        assert reg["beta"][j] == pytest.approx(b) and reg["alpha"][j] == pytest.approx(a)
        assert reg["r2"][j] == pytest.approx(np.corrcoef(x[:, j], e[:, j])[0, 1] ** 2)
    r2, d0, d1 = S.theory(reg["V"][0], reg["C"][0], reg["Ve"][0], 0.0)    # D = 0：退回原始的 R² 与 ΔMSE
    assert r2 == pytest.approx(reg["r2"][0]) and d0 == pytest.approx(d1)
    assert S.disk_var(70.0) == 1225.0 and S.disk_var(70.0, 0.5) == 612.5
    b = S.scalar_beta(x, e)
    r = (e - e.mean(0)) - b * (x - x.mean(0))
    assert S.residual_std(x, e, b) == pytest.approx(r.std(0, ddof=1))
    bb = S.scalar_beta_boot(x, e, b=200, seed=42)
    assert np.array_equal(bb, S.scalar_beta_boot(x, e, b=200, seed=42)) and bb.min() < b < bb.max()
    # ICC：完全按簇 → 1；簇内正好一半 → 负
    assert S.icc_anova([[1, 1], [0, 0]] * 5) == 1.0 and S.icc_anova([[1, 0]] * 10) < 0
    g = [[1, 1], [1, 0], [0, 0], [1, 1], [0, 1], [0, 0]]
    y = np.array(g, float)
    msb = 2 * np.var(y.mean(1), ddof=1)
    msw = np.sum((y - y.mean(1, keepdims=True)) ** 2) / (6 * 1)
    assert S.icc_anova(g) == pytest.approx((msb - msw) / (msb + msw))


def test_real_sources():
    """真实数据（没有提取文件时跳过）：P1 的 β 与 P3 的计数（不含要用 LIBERO 的目标谓词）。"""
    from cerebel.config import Config
    if not Path(Config().states_path).is_file():
        pytest.skip("没有提取文件")
    from cerebel.demogen.sources import INSTRUCTIONS, lift_ok, load_sources, one_grasp
    src, _, _ = load_sources()
    by = {t: [s for s in src if s["text"] == t] for t in INSTRUCTIONS}
    assert [len(v) for v in by.values()] == [48, 48, 48]
    assert [sum(one_grasp(s) for s in v) for v in by.values()] == [48, 43, 46]
    assert [sum(one_grasp(s) and lift_ok(s) for s in v) for v in by.values()] == [48, 43, 46]
    betas = [S.scalar_beta(np.array([s["x0"] for s in v]), np.array([s["e_tc"] for s in v])) for v in by.values()]
    assert [f"{b:.3f}" for b in betas] == ["1.095", "0.997", "0.908"]


def test_labels_roundtrip():
    """增量标签：反算后按 OSC 增量的定义正向重建，与读回的目标一致；分级；命令只平移位置、朝向不变。"""
    from cerebel.actions import exp_so3
    from cerebel.demogen import labels as Lb
    rng = np.random.default_rng(1)
    T = 30
    p_c = rng.normal(size=(T, 3)) * 0.1
    R_c = np.stack([exp_so3(rng.normal(size=3)) for _ in range(T)])
    a = rng.uniform(-1.2, 1.2, size=(T, 7))
    P = p_c + 0.05 * a[:, :3]
    R = np.stack([exp_so3(0.5 * a[t, 3:6]) @ R_c[t] for t in range(T)])
    got = Lb.delta_labels(p_c, R_c, P, R, a[:, 6])
    assert np.allclose(got, a, atol=1e-9)                           # 不截断：|a| > 1 也原样反算出来
    Ph, Rh, nz = Lb.forward_reconstruct(p_c, R_c, got)
    pe, re = Lb.reconstruction_error(Ph, Rh, P, R)
    assert pe < 1e-12 and re < 1e-8 and nz == 0
    zero = got.copy()
    zero[3, 3:6] = 0.0                                              # 旋转全零：沿用上一步的目标朝向
    _, Rz, nz = Lb.forward_reconstruct(p_c, R_c, zero)
    assert nz == 1 and np.array_equal(Rz[3], Rz[2])
    lo, hi = -0.9375 * np.ones(7), 0.9375 * np.ones(7)
    gt, gr = Lb.grade(got, lo, hi)
    big = np.abs(a) > 1
    assert np.array_equal(gt == 2, big[:, :3].any(1)) and np.array_equal(gr == 2, big[:, 3:6].any(1))
    lab = np.zeros((T, 10))
    lab[:, :3], lab[:, 3:9], lab[:, 9] = p_c, np.tile([1, 0, 0, 0, 1, 0], (T, 1)), 1.0
    cmd, lab2 = Lb.commands_from_labels(lab, np.tile([0.03, -0.01], (T, 1)))
    assert np.allclose(lab2[:, :2], lab[:, :2] + [0.03, -0.01]) and np.array_equal(lab2[:, 2:], lab[:, 2:])
    assert np.allclose(cmd[:, 3:6], 0) and np.array_equal(cmd[:, 6], lab[:, 9])


def fake_rec(contacts, n_steps=6, classes=("arm", "palm", "finger_l", "finger_r", "akita_black_bowl_1", "cream_cheese_1",
                                          "wine_bottle_1", "plate_1", "wooden_cabinet_1", "table")):
    """记录器数组的最小替身：每步 1 个子步（第 0 个），contacts = [(子步, 类别 a, 类别 b, 深度)]。"""
    cid = {c: i for i, c in enumerate(classes)}
    n = n_steps
    return {"meta": np.stack([np.arange(n), np.zeros(n, int), np.ones(n, int)], 1), "classes": classes,
            "contact_sub": np.array([c[0] for c in contacts], dtype=np.int64),
            "contact_class": np.array([[cid[c[1]], cid[c[2]]] for c in contacts], dtype=np.int64).reshape(-1, 2),
            "contact_depth": np.array([c[3] for c in contacts], dtype=np.float64),
            "obj_pos": np.zeros((n, 4, 3))}


def test_contact_rules_and_penetration():
    from cerebel.demogen.replay import contact_violations, finger_penetration, support_classes
    obj = "akita_black_bowl_1"
    rec = fake_rec([(0, obj, "table", 0.002),                       # 初始支撑
                    (1, "finger_l", "table", 0.004),                # 窗口 1：机器人碰桌面 → 违规
                    (2, obj, "plate_1", 0.0),                       # 窗口 1：物体碰支撑以外的东西 → 违规
                    (3, "palm", obj, 0.0), (3, "finger_r", obj, 0.003),   # 窗口 2：夹爪 ↔ 物体 → 允许
                    (4, "arm", obj, 0.0),                           # 窗口 2：机械臂其他部位碰物体 → 违规
                    (4, "finger_l", "finger_r", 0.009),             # 机器人自身 → 不算（也不算穿透）
                    (5, obj, "table", 0.0)])                        # 窗口外 → 允许
    step = rec["meta"][:, 0]
    sup = support_classes(rec, 0, obj)
    assert sup == {"table"}
    v = contact_violations(rec, step, [(1, 0, 3), (2, 3, 2)], obj, sup)
    assert [(x[1], x[2]) for x in v] == [(1, 1), (2, 1), (4, 2)]
    assert "arm" in v[2][3]
    v2 = contact_violations(rec, step, [(2, 4, 2)], obj, sup)        # 窗口 2 覆盖第 5 步：物体碰桌面 → 违规
    assert [x[1] for x in v2] == [4, 5]
    depth, row = finger_penetration(rec)
    assert depth == 0.004 and row == 1


def test_stability():
    from cerebel.actions import exp_so3
    from cerebel.demogen.replay import stability, stability_curve
    T = 10
    p_eo = np.zeros((T, 3))
    p_eo[5:, 0] = 0.003                                             # 第 5 步起物体在夹爪里滑了 3 毫米
    R_eo = np.stack([exp_so3([0, 0, 0.01 * t]) for t in range(T)])  # 每步转 0.01 弧度
    dp, dr = stability(p_eo, R_eo, 2, 4)                            # W2 = [2, 6)
    assert dp == pytest.approx(0.003) and dr == pytest.approx(0.03)
    cp, cr = stability_curve(p_eo, R_eo, 2, 6)
    assert len(cp) == 6 and cp[2] == 0 and cp[3] == pytest.approx(0.003) and cr[3] == pytest.approx(0.03)
    assert np.all(np.diff(cp) >= 0) and np.all(np.diff(cr) >= 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
