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


def test_p4_helpers():
    """P4：有效抓取、违规的刚体对、按步分类的穿透、穿透 > 5 毫米的事件。"""
    from cerebel.demogen import fidelity as Fd
    from cerebel.demogen.replay import contact_violations, support_classes
    obj = "akita_black_bowl_1"                                      # OBJECTS 里的第 0 个
    rec = fake_rec([(0, obj, "table", 0.002),
                    (2, "finger_l", obj, 0.003), (2, "finger_r", obj, 0.003), (2, obj, "table", 0.001),   # 还在桌上 → 不算
                    (3, "finger_l", obj, 0.004), (3, "finger_r", obj, 0.006),                         # 两指、离开支撑、升高 → 算
                    (4, "finger_l", obj, 0.007), (5, "finger_l", "plate_1", 0.008)])
    rec["obj_pos"][:, 0, 2] = [0.90, 0.90, 0.905, 0.925, 0.93, 0.93]
    rec["contact_body"] = rec["contact_class"] + 100
    rec["contact_force"] = np.array([np.nan, 1, 1, np.nan, 2, 9, 12, 15.0])
    step = rec["meta"][:, 0].copy()
    sup = support_classes(rec, 0, obj)
    assert Fd.valid_grasp(rec, step, obj, sup) == (True, 3)
    rec["obj_pos"][3, 0, 2] = 0.915                                 # 升高不到 2 厘米
    assert Fd.valid_grasp(rec, step, obj, sup) == (False, None)
    v = contact_violations(rec, step, [(1, 0, 6)], obj, sup, bodies=True)
    assert all(len(x) == 5 for x in v) and v[0][4] == tuple(sorted(int(b) for b in rec["contact_body"][1]))
    assert [x[:4] for x in v] == contact_violations(rec, step, [(1, 0, 6)], obj, sup)
    classes = rec["classes"]
    cm = Fd.category_map(classes, obj, ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"), ("wooden_cabinet_1",), set())
    rec["meta"][1, 2] = 2                                           # 第 1 个子步当作落稳（没有接触）
    per, settle = Fd.step_category_max(rec, step, cm, 6)
    g, o = Fd.CATS.index("grasped"), Fd.CATS.index("other_obj")
    assert per[:, g].tolist() == [0, 0, 0.003, 0.006, 0.007, 0] and per[5, o] == 0.008 and not settle.any()
    deep = Fd.deep_penetrations(rec, step, cm, 0.005)
    assert deep["grasped"]["max_depth"] == 0.007 and deep["grasped"]["longest_ms"] == 4 and deep["grasped"]["first_step"] == 3
    assert deep["grasped"]["max_force"] == 12.0 and deep["other_obj"]["longest_ms"] == 2 and "table" not in deep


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


def test_fidelity_categories_and_penetration():
    from cerebel.demogen import fidelity as Fd
    classes = ("arm", "palm", "finger_l", "finger_r", "akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1",
               "wooden_cabinet_1", "flat_stove_1", "wine_rack_1", "table", "world")
    objs = ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1")
    fix = ("wooden_cabinet_1", "flat_stove_1", "wine_rack_1")
    assert Fd.target_classes([["on", "akita_black_bowl_1", "flat_stove_1_cook_region"]], "akita_black_bowl_1", classes) == {"flat_stove_1"}
    assert Fd.target_classes([["on", "cream_cheese_1", "akita_black_bowl_1"]], "cream_cheese_1", classes) == {"akita_black_bowl_1"}
    cm = Fd.category_map(classes, "cream_cheese_1", objs, fix, {"akita_black_bowl_1"})
    cat = lambda c: Fd.CATS[cm[classes.index(c)]] if cm[classes.index(c)] >= 0 else None
    assert [cat(c) for c in ("palm", "cream_cheese_1", "akita_black_bowl_1", "plate_1", "flat_stove_1", "table", "world")] == \
        [None, "grasped", "target", "other_obj", "fixture", "table", "table"]
    cid = {c: i for i, c in enumerate(classes)}
    # 两个策略步、每步 3 个子步：第 0 步保持（kind 2），第 1 步重放（kind 1）
    meta = np.array([[0, 0, 2], [0, 1, 2], [0, 2, 2], [1, 0, 1], [1, 1, 1], [1, 2, 1]])
    rec = {"meta": meta, "classes": classes,
           "contact_sub": np.array([1, 3, 4, 4, 5]),
           "contact_class": np.array([[cid["finger_l"], cid["table"]], [cid["finger_r"], cid["akita_black_bowl_1"]],
                                      [cid["akita_black_bowl_1"], cid["finger_l"]], [cid["palm"], cid["plate_1"]],
                                      [cid["finger_l"], cid["cream_cheese_1"]]]),
           "contact_depth": np.array([0.001, 0.004, 0.006, 0.009, 0.002])}
    step = np.array([-1, -1, -1, 0, 0, 0])
    pen = Fd.penetration_table(rec, cm, Fd.phase_masks(rec, step, 0, {"W2_1": (0, 1)}))
    assert pen["settle"]["table"]["500"] == 0.001 and pen["settle"]["table"]["20"] == 0.0     # 不在第 0 个子步
    assert pen["replay"]["target"]["500"] == 0.006 and pen["replay"]["target"]["20"] == 0.004
    assert pen["replay"]["other_obj"]["500"] == 0.0                                            # 手掌不算手指穿透
    assert pen["replay"]["grasped"]["500"] == 0.002 and pen["W2_1"]["target"]["500"] == 0.006
    assert Fd.faithful(True, 0.006, 0.01, 0.002, 0.01) and not Fd.faithful(True, 0.008, 0.01, 0.002, 0.01)
    assert not Fd.faithful(False, 0.0, 0.0, 0.0, 0.0) and Fd.faithful(True, 0.011, 0.0, 0.002, 0.0, delta_p=0.010)


def test_free_space_alpha():
    from cerebel.demogen import fidelity as Fd
    T, t_c = 40, 35
    a = np.tile([0.6, 0.0, 0.0, 0, 0, 0, -1.0], (T, 1))            # 水平运动，高 1.3 米
    a[10] = [0.0, 0.6, 0.0, 0, 0, 0, -1]                            # 第 10 步方向突变：第 9、10、11 步都不合格
    a[t_c] = [0.0, -0.6, 0.0, 0, 0, 0, 1]                           # t_c 的命令换方向：第 t_c − 1 步不合格
    pos = np.zeros((T + 1, 3))
    pos[0, 2] = 1.3
    for t in range(T):
        pos[t + 1] = pos[t] + 0.25 * 0.05 * a[t, :3]               # α = 0.25 的理想响应
    pos[t_c:, 2] = 1.2                                              # 抓取高度：比自由空间低 10 厘米
    contact = np.zeros(T, bool)
    contact[20] = True
    ts, an, ap = Fd.free_space_steps(pos, a, t_c, contact)
    assert 9 not in ts and 10 not in ts and 11 not in ts and 20 not in ts and 0 not in ts
    assert len(ts) > 5 and np.allclose(an, 0.25) and np.allclose(ap, 0.25)
    assert all(pos[t, 2] - pos[t_c, 2] >= 0.08 for t in ts)


def test_violation_durations():
    from cerebel.demogen import fidelity as Fd
    obj = "akita_black_bowl_1"
    rec = fake_rec([(0, obj, "table", 0.0), (1, "arm", obj, 0.0), (2, "arm", obj, 0.0), (4, "arm", obj, 0.0)], n_steps=6)
    out = Fd.violations_detail(rec, rec["meta"][:, 0], [(2, 1, 5)], obj, {"table"}, t_lift=1)
    assert out["n"] == 3 and out["first"]["rel_step"] == 0 and sorted(out["durations_ms"]) == [2, 4]


def test_onestep_gripper_and_valid_steps():
    from cerebel.demogen.onestep import gripper_accumulate, valid_steps
    T = 30
    a = np.zeros((T, 7))
    a[:, 6] = -1.0
    a[12:20, 6] = 1.0                                               # 第 12~19 步闭合
    a[5, 3] = 0.1                                                   # 第 5 步第一次有非零旋转
    a[15, 4] = -0.2
    # 与 robosuite PandaGripper.format_action 同一个运算，逐子步
    c = np.zeros(2)
    for k in range(14):
        for _ in range(25):
            c = np.clip(c + np.array([-1.0, 1.0]) * 0.01 * np.sign(a[k, 6]), -1.0, 1.0)
    assert np.array_equal(gripper_accumulate(a, 14, init=(0.0, 0.0)), c)
    # 前 8 步都是张开：t ≥ 8 时与初值无关
    for t in (8, 13, 25):
        assert np.array_equal(gripper_accumulate(a, t, init=(0.0, 0.0)), gripper_accumulate(a, t, init=(1.0, -1.0)))
        assert np.array_equal(gripper_accumulate(a, t, init=(-1.0, 1.0)), gripper_accumulate(a, t))
    assert np.array_equal(gripper_accumulate(a, 12), [1.0, -1.0])
    # 有效步：t ≥ 8、t ≤ T − 2；旋转为 0 而之前没有非零旋转的步排除（这里第 5 步已有旋转，所以 8 起都有效）
    assert valid_steps(a) == list(range(8, T - 1))
    b = a.copy()
    b[5, 3] = 0.0
    assert valid_steps(b) == [t for t in range(8, T - 1) if t >= 15]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
