"""位置扰动下的指标（cerebel.evaluation.follow）：用少量合成回合核对 G、S 等的计算、保持率、配对检验与配对聚类自助法。

    python tests/test_follow.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_follow.py

合成回合只含 follow 用到的字段（与 eval_libero.py --record_events 的记录同名）。最后一项读真实的实验 3c 结果
（没有时跳过），核对点估计与 CLAUDE.md 记录的相同。
"""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import follow as F

GOAL = [["on", "cream_cheese_1", "akita_black_bowl_1"]]           # "把奶酪放进碗里"：碗是任务依赖的物体


def ep(seed, init, success, goal_xy, ctrl_xy, act_xy=(0.0, 0.0), obs_xy=None, t_c=10, t_contact=None, displace=None, steps=60):
    """一个回合（events 的位置都是 [x, y, 0.9]）。"""
    z = lambda xy: [float(xy[0]), float(xy[1]), 0.9]
    e = {"seed": seed, "start": f"init_states[{init}]", "success": success, "steps": steps,
         "events": {"action": [act_xy[0], act_xy[1], -0.5, 0, 0, 0, 1], "eef_obs": z(obs_xy if obs_xy is not None else ctrl_xy),
                    "eef_ctrl": z(ctrl_xy), "goal_pos": z(goal_xy), "eef_ctrl_next": z(goal_xy), "eef_obs_next": z(goal_xy),
                    "t_c": t_c, "t_contact": t_contact, "object": "cream_cheese_1"}}
    if displace is not None:
        e["displace"] = displace
    return e


def demo_offset(dx, dy, obj="cream_cheese_1"):
    return {"kind": "demo_point", "objects": [obj], "offset": [dx, dy, 0.0]}


def test_response_metrics():
    """G_cmd / G_exec / G_inc / G_exec_obs / S_cmd / E / e_⊥ 的数值，与手算相同。"""
    base = {7000: ep(7000, 0, True, goal_xy=(0.10, 0.20), ctrl_xy=(0.10, 0.20), act_xy=(0.2, -0.4))}
    pert = {7000: ep(7000, 0, True, goal_xy=(0.11, 0.205), ctrl_xy=(0.104, 0.203), act_xy=(0.5, -0.3),
                     obs_xy=(0.105, 0.2), displace=demo_offset(0.02, 0.0))}
    rows, diag = F.pair_rows(base, pert, 7, GOAL)
    (r,) = rows
    do = np.array([0.02, 0.0])
    dg, dp, du = np.array([0.01, 0.005]), np.array([0.004, 0.003]), 0.05 * np.array([0.3, 0.1])
    assert r["kind"] == "rel" and r["cluster"] == (7, 0)
    assert r["G_cmd"] == pytest.approx(dg @ do / (do @ do)) == pytest.approx(0.5)
    assert r["G_exec"] == pytest.approx(0.2) and r["G_exec_obs"] == pytest.approx(0.25)
    assert r["G_inc"] == pytest.approx(du @ do / (do @ do)) == pytest.approx(0.75)
    assert r["S_cmd"] == pytest.approx(np.linalg.norm(dg) / 0.02) and r["dp_cmd"] == pytest.approx(np.linalg.norm(dg))
    assert r["E_cmd"] == pytest.approx(np.linalg.norm(dg - do) / 0.02) and r["E_exec"] == pytest.approx(np.linalg.norm(dp - do) / 0.02)
    assert r["e_perp"] == pytest.approx(0.003) and r["offset"] == pytest.approx(0.02)
    assert diag["n"] == 1 and diag["succ_b"] == diag["succ_p"] == 1


def test_ideal_and_null_policies():
    """理想的等变策略：命令正好跟着偏移走 → G = 1、E_follow = 0、S = 1；完全不看观测 → G = S = 0、E_follow = 1。"""
    for follow, g, e in ((1.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        base, pert = {}, {}
        for i, th in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
            off = 0.025 * np.array([np.cos(th), np.sin(th)])
            base[i] = ep(i, i, True, goal_xy=(0.1, 0.1), ctrl_xy=(0.1, 0.1))
            pert[i] = ep(i, i, True, goal_xy=(0.1 + follow * off[0], 0.1 + follow * off[1]), ctrl_xy=(0.1, 0.1),
                         displace=demo_offset(*off))
        rows, _ = F.pair_rows(base, pert, 7, GOAL)
        for r in rows:
            assert r["G_cmd"] == pytest.approx(g, abs=1e-9) and r["E_cmd"] == pytest.approx(e, abs=1e-9)
            assert r["S_cmd"] == pytest.approx(follow, abs=1e-9)


def test_irrelevant_object():
    """扰动无关物体（盘子）：记为 irr，G_irr 有符号（反向响应为负），S_irr 无方向；扰动任务依赖的物体（碗）报错。"""
    base = {1: ep(1, 0, True, goal_xy=(0.1, 0.1), ctrl_xy=(0.1, 0.1))}
    pert = {1: ep(1, 0, True, goal_xy=(0.098, 0.1), ctrl_xy=(0.1, 0.1), displace=demo_offset(0.01, 0.0, "plate_1"))}
    (r,), _ = F.pair_rows(base, pert, 7, GOAL)
    assert r["kind"] == "irr" and r["object"] == "plate_1"
    assert r["G_cmd"] == pytest.approx(-0.2) and r["S_cmd"] == pytest.approx(0.2)
    pert[1]["displace"] = demo_offset(0.01, 0.0, "akita_black_bowl_1")
    with pytest.raises(ValueError):
        F.pair_rows(base, pert, 7, GOAL)


def test_offset_formats_and_unclosed():
    """两种 displace 记法（obs_demo；obs / real）读出同样的偏移；任一边没闭合夹爪的配对不进 rows、记进诊断量；无效挪动不配对。"""
    e = ep(1, 0, True, goal_xy=(0, 0), ctrl_xy=(0, 0))
    for d in (demo_offset(0.01, -0.02),
              {"ok": True, "offset": [0.01, -0.02, 0.0], "object": "cream_cheese_1", "mode": "obs"},
              {"ok": True, "offset": [0.01, -0.02, 0.0], "object": "cream_cheese_1", "mode": "real"}):
        off, obj = F.displacement(dict(e, displace=d))
        assert off.tolist() == [0.01, -0.02] and obj == "cream_cheese_1"
    base = {s: ep(s, s, True, goal_xy=(0, 0), ctrl_xy=(0, 0)) for s in range(3)}
    pert = {s: ep(s, s, True, goal_xy=(0.01, 0), ctrl_xy=(0, 0), displace=demo_offset(0.02, 0)) for s in range(3)}
    pert[1]["events"]["t_c"] = None
    pert[2]["displace"] = {"ok": False, "offset": None, "object": "cream_cheese_1"}
    rows, diag = F.pair_rows(base, pert, 7, GOAL)
    assert [r["seed"] for r in rows] == [0] and diag["n"] == 2 and diag["unclosed_p"] == 1


def test_retention():
    """R_rel、R_paired、S_pert 与配对计数；扰动回合只取有效回合。"""
    outcomes = [(1, 1), (1, 1), (1, 0), (1, 0), (1, 0), (0, 1), (0, 0)]   # (基线, 扰动)
    base = {s: ep(s, s, bool(b), (0, 0), (0, 0)) for s, (b, _) in enumerate(outcomes)}
    pert = {s: ep(s, s, bool(p), (0, 0), (0, 0), displace={"ok": True, "offset": [0.05, 0, 0], "object": "cream_cheese_1"})
            for s, (_, p) in enumerate(outcomes)}
    pert[99] = ep(99, 0, True, (0, 0), (0, 0), displace={"ok": False, "offset": None, "object": "cream_cheese_1"})
    t = F.retention(base, pert)
    assert (t["N"], t["N_b"], t["N_p"], t["N_11"], t["lost"], t["gained"]) == (7, 5, 3, 2, 3, 1)
    assert t["R_rel"] == pytest.approx(3 / 5) and t["R_paired"] == pytest.approx(2 / 5) and t["S_pert"] == pytest.approx(3 / 7)
    assert t["p_mcnemar"] == pytest.approx(F.mcnemar_exact(3, 1)) == pytest.approx(0.625)


def test_mcnemar_and_signflip():
    """McNemar 精确检验的已知值；符号翻转检验与暴力枚举相同，每个簇只有一个回合时等于 McNemar。"""
    assert F.mcnemar_exact(13, 2) == pytest.approx(0.00738525390625, abs=1e-15)
    assert F.mcnemar_exact(0, 0) == 1.0 and F.mcnemar_exact(5, 5) == 1.0
    assert F.signflip_exact([1] * 13 + [-1] * 2) == pytest.approx(F.mcnemar_exact(13, 2), abs=1e-15)
    d = [2, 1, 1, -1, 2, 0, -2, 1]
    t = abs(sum(d))
    brute = np.mean([abs(sum(s * x for s, x in zip(signs, d))) >= t for signs in itertools.product((1, -1), repeat=len(d))])
    assert F.signflip_exact(d) == pytest.approx(brute, abs=1e-15)
    # 按初始状态聚类：两个回合同一个初始状态、方向相同 → 簇内差 2
    a = {s: {"start": f"init_states[{s % 2}]", "success": True} for s in range(4)}
    b = {s: {"start": f"init_states[{s % 2}]", "success": s >= 2 and s % 2 == 1} for s in range(4)}
    t = F.paired_binary(a, b, range(4))
    assert (t["only_a"], t["only_b"], t["n_clusters"]) == (3, 0, 2)
    assert t["p_cluster"] == pytest.approx(F.signflip_exact([2, 1]))


def make_rows(values_by_cluster, k=7):
    """{簇: [值, ...]} → stat 用的 {k: (rows, diag)}。"""
    rows = [{"cluster": (k, c), "G_cmd": v} for c, vs in values_by_cluster.items() for v in vs]
    return {k: (rows, {})}


def test_paired_cluster_bootstrap():
    """配对聚类自助法：同一份重抽在两个模型之间共用，簇内的回合一起进出。"""
    rng = np.random.default_rng(1)
    vals = {c: list(rng.normal(size=2)) for c in range(10)}            # 每个初始状态两个回合
    A = make_rows(vals)
    Bm = make_rows({c: [v + 0.3 for v in vs] for c, vs in vals.items()})
    uni = F.cluster_universe({7: [{c: {"start": f"init_states[{c}]"} for c in range(10)}]})
    assert uni == {7: list(range(10))}
    boots = F.boot_indices(uni, b=200, seed=0)
    ga = F.stat_boot(A, "G_cmd", boots, instrs=(7,))
    gb = F.stat_boot(Bm, "G_cmd", boots, instrs=(7,))
    assert np.allclose(gb - ga, 0.3, atol=1e-12)                       # 配对：每次重抽的差都正好是 0.3
    assert ga.std() > 0.05                                             # 而单个模型的自助分布确实在变
    idx = boots[0][7]
    manual = np.mean([v for c in idx for v in vals[c]])                # 抽到的簇的全部回合（重复抽到就重复计入）
    assert F.stat(A, "G_cmd", boots[0], instrs=(7,)) == pytest.approx(manual, abs=1e-12)
    assert all(F.stat(A, "G_cmd", bi, instrs=(7,)) == x for bi, x in zip(boots, ga))   # stat_boot 与逐次 stat 逐位相同
    # 与实验 3c 原先的分析脚本相同的随机数用法（簇全集 0~49、三条指令）
    rng0 = np.random.default_rng(0)
    old = [{k: rng0.integers(0, 50, 50) for k in (1, 7, 2)} for _ in range(5)]
    new = F.boot_indices({k: list(range(50)) for k in (1, 7, 2)}, b=5, seed=0)
    assert all(list(map(int, o[k])) == n[k] for o, n in zip(old, new) for k in (1, 7, 2))


def test_three_instructions_equal_weight():
    """三条指令等权平均：先每条指令内取均值，再对指令平均（回合多的指令不占更大权重）。"""
    rows = {1: ([{"cluster": (1, 0), "G_cmd": 1.0}] * 3, {}), 7: ([{"cluster": (7, 0), "G_cmd": 0.0}], {}),
            2: ([{"cluster": (2, 0), "G_cmd": 0.5}] * 10, {})}
    assert F.stat(rows, "G_cmd") == pytest.approx(0.5)


def test_determinism_and_summary():
    a = {s: ep(s, s, True, (0.1, 0.1), (0.1, 0.1)) for s in range(4)}
    b = {s: ep(s, s, True, (0.1, 0.1), (0.1, 0.1)) for s in range(4)}
    d = F.determinism(a, b)
    assert (d["n"], d["same_outcome_steps"], d["n_events"], d["same_events"], d["differing"]) == (4, 4, 4, 4, [])
    b[2]["events"]["goal_pos"][0] += 1e-12
    b[3]["steps"] += 1
    assert F.determinism(a, b)["differing"] == [2, 3]
    rows = [{"offset": 5e-4, "G_cmd": g, "S_cmd": abs(g), "E_cmd": 1 - g, "dp_cmd": 5e-4 * abs(g), "e_perp": 1e-4}
            for g in (0.0, 1.0, 2.0)]
    q = F.response_summary(rows)
    assert q["n"] == 3 and q["offset_mm"] == pytest.approx(0.5) and q["dp_cmd_mm_median"] == pytest.approx(0.5)
    assert q["e_perp_mm_median"] == pytest.approx(0.1) and F.response_summary([]) == {"n": 0}


def test_real_exp3c_point_estimates():
    """真实的实验 3c 结果（没有时跳过）：G_cmd 的点估计与 CLAUDE.md 记录的相同（names 种子 0 / 1）。"""
    root = Path(__file__).resolve().parents[1] / "runs/libero"
    if not (root / "names/exp3c_i1_base/results.json").is_file():
        pytest.skip("没有实验 3c 的结果")
    for model, want in (("names", "0.378"), ("names_s1", "0.031")):
        rows, _ = F.model_rows_3c(root, model)
        assert f"{F.stat(rows, 'G_cmd'):.3f}" == want
        assert all(len(rows[k][0]) == 100 for k in F.INSTR_3C)
    assert math.isclose(F.retention(*F.model_rows_3c(root, "names_s1")[1][7][:2])["p_mcnemar"], 0.0524, abs_tol=5e-4)



# ---------------- E1 起：按表示分流与合成反例（漏配、重号、零分母、未闭合、方向不一致） ----------------
def test_representation_routing():
    """绝对目标不算增量公式与 G_inc；增量经适配器报 target_check、不算公式；不给 rep 时与以前相同（公式照算）。"""
    rep = lambda space, control: F.representation({"train_args": ({"action_space": space} if space else {}),
                                                   "eval_args": {"control": control}})
    assert (rep("eef_target", "absolute"), rep("eef_delta", "absolute"), rep(None, "delta"), rep(None, "absolute")) == \
        ("target", "delta_abs", "delta", "delta_abs")
    with pytest.raises(AssertionError):
        rep("eef_target", "delta")
    # 绝对目标策略：动作的前 3 维是目标位置（这里 0.6 米），套增量公式会得到几十毫米的假残差
    base = {1: ep(1, 0, True, goal_xy=(0.1, 0.1), ctrl_xy=(0.03, 0.12), act_xy=(0.6, 0.1))}
    pert = {1: ep(1, 0, True, goal_xy=(0.11, 0.1), ctrl_xy=(0.03, 0.12), act_xy=(0.61, 0.1), displace=demo_offset(0.02, 0))}
    _, old = F.pair_rows(base, pert, 7, GOAL)
    assert old["formula"] > 0.01                                        # 以前的做法：假残差
    (r,), d = F.pair_rows(base, pert, 7, GOAL, rep="target")
    assert d["formula"] is None and math.isnan(r["G_inc"]) and r["G_cmd"] == pytest.approx(0.5)
    for e, mp in ((base[1], 0.002), (pert[1], 0.004)):
        e["target_check"] = {"max_pos": mp, "max_ori": mp / 10, "steps": 60}
    (r,), d = F.pair_rows(base, pert, 7, GOAL, rep="delta_abs")
    assert d["formula"] is None and d["target_check"] == {"max_pos": 0.004, "max_ori": 0.0004, "episodes": 2}
    assert not math.isnan(r["G_inc"])
    del pert[1]["target_check"]
    with pytest.raises(ValueError, match="target_check"):
        F.pair_rows(base, pert, 7, GOAL, rep="delta_abs")


def test_negative_missing_pair_and_duplicate_seed(tmp_path):
    """漏配（扰动回合的种子不在基线里）与重号（同一文件里回合种子重复）直接报错。"""
    base = {1: ep(1, 0, True, goal_xy=(0, 0), ctrl_xy=(0, 0))}
    pert = {2: ep(2, 1, True, goal_xy=(0, 0), ctrl_xy=(0, 0), displace=demo_offset(0.02, 0))}
    with pytest.raises(ValueError, match="漏配"):
        F.pair_rows(base, pert, 7, GOAL)
    with pytest.raises(ValueError, match="漏配"):
        F.retention(base, pert)
    import json
    rep = {"per_instruction": [{"index": 7, "episodes": [base[1], dict(base[1], success=False)]}]}
    path = tmp_path / "results.json"
    path.write_text(json.dumps(rep))
    with pytest.raises(ValueError, match="重号"):
        F.load_run(path)


def test_negative_zero_offset_and_unclosed_reasons():
    """零分母（观测偏移为 0）与未闭合的配对不进 rows，按原因逐种子记进 diag["missing"]。"""
    base = {s: ep(s, s, True, goal_xy=(0, 0), ctrl_xy=(0, 0)) for s in range(4)}
    pert = {s: ep(s, s, True, goal_xy=(0.01, 0), ctrl_xy=(0, 0), displace=demo_offset(0.02, 0)) for s in range(4)}
    pert[1]["displace"] = demo_offset(0.0, 0.0)
    base[2]["events"]["t_c"] = None
    pert[3]["events"]["t_c"] = None
    rows, d = F.pair_rows(base, pert, 7, GOAL)
    assert [r["seed"] for r in rows] == [0]
    assert d["missing"] == {"zero_offset": [1], "unclosed_base": [2], "unclosed_pert": [3]}
    pert[0]["displace"] = dict(demo_offset(0.02, 0), offset_full=[0.0200000001, 0.0, 0.0])   # 有全精度记录时用它
    assert F.displacement(pert[0])[0].tolist() == [0.0200000001, 0.0]


def test_negative_ref_direction():
    """0.5 毫米参照的方向：与主测同一回合全精度偏移的单位方向逐位相同才算一致；不一致、主测缺的回合分别列出。"""
    from cerebel.evaluation.diagnostics import ref_offset
    main = {}
    for s, th in enumerate((0.3, 1.7, 2.9, 4.4)):
        off = [0.05 * math.cos(th), 0.05 * math.sin(th), 0.0]
        main[s] = {"displace": {"offset_full": off}}
    ref = {}
    for s in (0, 1, 2):
        off, u = ref_offset(main[s]["displace"]["offset_full"], 0.0005)
        ref[s] = {"displace": {"offset_full": off, "unit": u, "main_offset_full": main[s]["displace"]["offset_full"], "scale": 0.0005}}
    r = F.ref_direction(main, ref)
    assert (r["n"], r["same"], r["differing"], r["missing_main"], r["extra"]) == (3, 3, [], [], [3])
    ref[1]["displace"]["unit"] = [ref[1]["displace"]["unit"][0] + 1e-16, ref[1]["displace"]["unit"][1]]   # 方向差一点
    ref[9] = ref[0]                                                     # 主测没有的回合
    r = F.ref_direction(main, ref)
    assert r["same"] == 2 and r["differing"] == [1] and r["missing_main"] == [9]
    assert ref_offset([0.0, 0.0, 0.0], 0.0005) == (None, None)        # 零偏移拿不到方向
    off, u = ref_offset([0.03, -0.04, 0.0], 0.0005)
    assert u == pytest.approx([0.6, -0.8], abs=1e-15) and off == [0.0005 * u[0], 0.0005 * u[1], 0.0]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
