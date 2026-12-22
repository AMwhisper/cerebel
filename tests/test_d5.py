"""E1 的判定与汇总（cerebel.evaluation.d5）：用合成回合核对 D5 四级判定、边界、配对聚类自助法、S_irr 汇总、2×2、暂停扩量规则与分层。

    python tests/test_d5.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_d5.py

合成回合只含 d5 用到的字段（seed、start、success，与 eval_libero.py 的 results.json 同名）。
"""
from fractions import Fraction

import numpy as np
import pytest

from cerebel.evaluation import d5 as D


def start(k, ep, n_starts=50):
    """回合的起点：#4 用 demo@split_frame 的原文，其他用官方初始状态的编号（与 eval_libero.py 相同的写法）。"""
    i = ep % n_starts
    return f"demo_{i}@split_frame={100 + i} (train)" if k == 4 else f"init_states[{i}]"


def model(succ, n=200):
    """succ(k, ep) → 是否成功；11 条指令各 n 回合 → {k: 簇表}，另返回回合字典。"""
    tables, eps = {}, {}
    for k in D.INSTR_ALL:
        e = {1000 * k + ep: {"seed": 1000 * k + ep, "start": start(k, ep), "success": bool(succ(k, ep))} for ep in range(n)}
        eps[k] = e
        tables[k] = D.cluster_table(e)
    return tables, eps


def test_r_paired_boundary_and_undecidable():
    base = {s: {"seed": s, "start": f"init_states[{s % 50}]", "success": True} for s in range(100)}
    pert = {s: dict(base[s], success=s >= 20) for s in range(100)}     # 保住 80/100 = 0.8：恰在门槛上算达标
    c = D.r_paired_cell(base, pert)
    assert c["R_paired"] == Fraction(4, 5) and c["ok"] is True and c["table"] == [[80, 20], [0, 0]]
    pert[20]["success"] = False                                         # 79/100 < 0.8
    assert D.r_paired_cell(base, pert)["ok"] is False
    fail_base = {s: dict(base[s], success=False) for s in base}         # N_b = 0：不可估
    c0 = D.r_paired_cell(fail_base, pert)
    assert c0["N_b"] == 0 and c0["R_paired"] is None and c0["ok"] is None
    with pytest.raises(ValueError, match="漏配"):                        # 真实挪动的种子不在原位回合里
        D.r_paired_cell({s: base[s] for s in range(50)}, pert)


def test_noninferiority_point_boundary_is_inclusive():
    """11 条等权平均的 Δ 恰为 −4 个百分点：每个种子的点估计算达标；再少一次成功就不达标。"""
    orig, _ = model(lambda k, ep: ep % 2 == 0)                          # 每条 100/200
    ext, _ = model(lambda k, ep: ep % 2 == 0 and ep >= 16)              # 每条少 8 次：11 条共少 88 次（88 / 2200 = 0.04）
    u = D.universe([orig, ext])
    d = D.boot_draws(u, b=200)
    ni = D.noninferiority({s: ext for s in (0, 1, 2)}, {s: orig for s in (0, 1, 2)}, u, d)
    assert ni["mean11"]["per_seed"][0] == Fraction(-4, 100) and all(ni["mean11"]["seed_ok"].values())
    assert ni[7]["per_seed"][0] == Fraction(-8, 200) and all(ni[7]["seed_ok"].values())
    ext2, _ = model(lambda k, ep: ep % 2 == 0 and ep >= 16 and not (k == 0 and ep == 16))
    ni2 = D.noninferiority({s: ext2 for s in (0, 1, 2)}, {s: orig for s in (0, 1, 2)}, u, d)
    assert ni2["mean11"]["per_seed"][0] == Fraction(-89, 2200) and not any(ni2["mean11"]["seed_ok"].values())


def test_noninferiority_lower_bound_is_strict():
    """每条指令只有一个起点簇时，每次重抽都抽到同一批回合，合并 Δ 恒等于点估计：恰为 −界限的下界不算通过 → 未证实。"""
    one = lambda succ: {k: {"c": [succ(k), 200]} for k in D.INSTR_ALL}
    orig = one(lambda k: 100)
    ext = one(lambda k: 80 if k in (1, 7, 2) else 100)                  # #1、#7、#2 各少 20 次：Δ_k = −0.10，恰在界限上
    u = {k: ["c"] for k in D.INSTR_ALL}
    d = D.boot_draws(u, b=100)
    ni = D.noninferiority({s: ext for s in (0, 1, 2)}, {s: orig for s in (0, 1, 2)}, u, d)
    assert ni[7]["pooled"] == Fraction(-1, 10) and ni[7]["lb"] == Fraction(-1, 10)
    assert all(ni[7]["seed_ok"].values()) and ni[7]["lb_ok"] is False
    good = {(k, s): {"R_paired": Fraction(9, 10), "ok": True, "N_11": 9, "N_b": 10} for k in D.INSTR_D5 for s in (0, 1, 2)}
    v = D.d5_verdict(good, ni)
    assert v["level"] == 3 and v["name"] == "未证实" and not v["fails"] and len(v["lb_fail"]) == 3


def test_verdict_levels_and_precedence():
    ok_ni = {it: {"per_seed": {s: Fraction(0) for s in (0, 1, 2)}, "pooled": Fraction(0), "lb": Fraction(0), "bound": b,
                  "seed_ok": {s: True for s in (0, 1, 2)}, "lb_ok": True} for it, b in D.BOUNDS.items()}
    cell = lambda r: {"R_paired": r, "ok": None if r is None else r >= D.R_MIN, "N_11": 0, "N_b": 0}
    cells = {(k, s): cell(Fraction(9, 10)) for k in D.INSTR_D5 for s in (0, 1, 2)}
    assert D.d5_verdict(cells, ok_ni)["level"] == 4
    und = {**cells, (7, 1): cell(None)}
    v = D.d5_verdict(und, ok_ni)
    assert v["level"] == 2 and v["undecidable"] and not v["fails"]
    bad = {**und, (2, 0): cell(Fraction(3, 4))}                    # 明确未达优先于不可判定，并列出缺失项
    v = D.d5_verdict(bad, ok_ni)
    assert v["level"] == 1 and len(v["fails"]) == 1 and len(v["undecidable"]) == 1
    ni_bad = {**ok_ni, 1: dict(ok_ni[1], seed_ok={0: True, 1: False, 2: True}, per_seed={0: 0, 1: Fraction(-11, 100), 2: 0})}
    assert D.d5_verdict(cells, ni_bad)["level"] == 1
    ni_lb = {**ok_ni, "mean11": dict(ok_ni["mean11"], lb_ok=False, lb=Fraction(-4, 100))}
    assert D.d5_verdict(cells, ni_lb)["level"] == 3
    assert D.d5_verdict(und, ni_lb)["level"] == 2                       # 不可判定优先于未证实


def test_bootstrap_shared_and_stratified():
    rng = np.random.default_rng(1)
    a, _ = model(lambda k, ep: rng.random() < 0.7)
    b, _ = model(lambda k, ep: rng.random() < 0.6)
    u = D.universe([a, b])
    assert u[4][0].startswith("demo_") and u[0] == list(range(50))      # #4 的簇是 demo@split_frame 起点
    d1, d2 = D.boot_draws(u, b=30), D.boot_draws(u, b=30)
    assert all((d1[k] == d2[k]).all() for k in u)                       # 固定键：可复现
    r0 = np.random.default_rng([2026, 5, 100, 1]).integers(0, 50, 50)
    assert (d1[0][0] == r0).all()                                       # 第一次重抽、#0 = 随机流的第一段
    # 同一份重抽在模型之间共用：同一模型对自己 Δ 恒为 0；两模型的 Δ 等于各自重抽成功率之差
    ni = D.noninferiority({s: a for s in (0, 1, 2)}, {s: a for s in (0, 1, 2)}, u, d1)
    assert all(v["lb"] == 0 for v in ni.values())
    sa, na = D.boot_counts(a[7], u[7], d1[7])
    sb, nb = D.boot_counts(b[7], u[7], d1[7])
    assert (na == 200).all() and (nb == 200).all()                      # 簇内保留全部回合（每簇 4 个）
    ni2 = D.noninferiority({s: a for s in (0, 1, 2)}, {s: b for s in (0, 1, 2)}, u, d1)
    want = np.percentile(sa / na - sb / nb, 2.5)
    assert abs(float(ni2[7]["lb"]) - want) < 1e-12 and abs(ni2[7]["lb_float"] - want) < 1e-12
    with pytest.raises(ValueError):                                     # 簇集合不同的模型不能共用重抽
        c, _ = model(lambda k, ep: True, n=150)
        D.universe([a, c])


def test_percentile_exact_matches_numpy():
    rng = np.random.default_rng(2)
    vals = [Fraction(int(x), 2200) for x in rng.integers(-300, 300, 1000)]
    for q in (Fraction(25, 1000), Fraction(1, 2), Fraction(975, 1000)):
        assert abs(float(D.percentile_exact(vals, q)) - np.percentile([float(v) for v in vals], float(q) * 100)) < 1e-15


def test_s_irr_summary_missing_keeps_object_set():
    objs = ["wine_bottle_1", "plate_1"]
    full = {(s, o): 0.1 * (s + 1) + (0.02 if o == "plate_1" else 0) for s in (0, 1, 2) for o in objs}
    r = D.s_irr_summary(full, objs)
    assert abs(r["per_seed"][0] - 0.11) < 1e-12 and abs(r["median"] - 0.21) < 1e-12 and not r["missing"]
    gap = dict(full)
    gap[(1, "plate_1")] = None                                          # 缺一格：不在剩下的物体上平均
    r = D.s_irr_summary(gap, objs)
    assert r["per_seed"][1] is None and r["median"] is None and r["missing"] == ["种子 1 缺 ['plate_1']"]


def test_effects_2x2():
    m = {}
    for s in (0, 1, 2):
        m.update({("C1", s): 0.1 + s, ("C3", s): 0.4 + s, ("C2", s): 0.0 + s, ("C4", s): 0.5 + 2 * s})
    e = D.effects_2x2(m, D.GRID_OBJ)
    p = e["per_seed"][0]
    assert abs(p["a_at_b0"] - 0.3) < 1e-12 and abs(p["a_at_b1"] - 0.5) < 1e-12 and abs(p["interaction"] - 0.2) < 1e-12
    assert abs(e["median"]["b_at_a0"] - (-0.1)) < 1e-12
    m[("C4", 2)] = None
    assert D.effects_2x2(m, D.GRID_OBJ)["median"] is None


def test_pause_rule():
    g = {}
    for c in ("C3", "C4", "C6"):
        for k in (1, 7, 2):
            for s in (0, 1, 2):
                g[(c, k, s)] = {"G": 0.1, "n": 100}
    g[("C4", 2, 1)] = {"G": 0.1, "n": 79}                              # 有效配对 < 80：不可判定
    g[("C3", 2, 0)] = {"G": 0.35, "n": 100}
    rows = {(r["config"], r["k"]): r for r in D.pause_rule(g)}
    assert rows["C3", 7]["triggered"] is True                           # 三个种子都 < 0.3
    assert rows["C3", 1]["triggered"] is False and rows["C3", 1]["all_below"] is True   # #1 不能触发
    assert rows["C4", 2]["triggered"] is None and rows["C4", 2]["undecidable"] == [1]
    assert rows["C3", 2]["triggered"] is False
    assert rows["C6", 7]["triggered"] is None and rows["C6", 7]["all_below"] is True    # C6 只显示


def test_sector_and_support():
    import math
    for k in range(8):
        th = math.radians(45 * k)
        assert D.sector((math.cos(th), math.sin(th))) == k
    assert D.sector((math.cos(math.radians(22.4)), math.sin(math.radians(22.4)))) == 0
    assert D.sector((math.cos(math.radians(22.6)), math.sin(math.radians(22.6)))) == 1
    sup = {"points": {"#1": {"a_original": [{"xy": [0.0, 0.0]}], "b_generated": [{"xy": [0.03, 0.04]}]}}}
    assert D.support_points(sup, 1, "original") == [[0.0, 0.0]]
    assert abs(D.d_sup([0.03, 0.05], D.support_points(sup, 1)) - 0.01) < 1e-12
    assert abs(D.d_sup([0.03, 0.05], D.support_points(sup, 1, "original")) - math.hypot(0.03, 0.05)) < 1e-12


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("test_d5 全部通过")
