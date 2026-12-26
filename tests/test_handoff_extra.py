"""小闭环在基线批之后补的报表和核对（handoff_extra、self_check 补上的一段）：每一类、每条核对都用合成记录试，包括故意改坏一处要能查出来。不需要 LIBERO。

    python tests/test_handoff_extra.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_handoff_extra.py
"""
import copy

import numpy as np

from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import handoff_extra as hx
from cerebel.evaluation import handoff_stats as hs

SITE = {"S": "flat_stove_1_cook_region", "D": "wooden_cabinet_1_top_region"}
BODIES = {"gripper0_leftfinger": "finger_l", "flat_stove_1_burner": "flat_stove_1", "wooden_cabinet_1_cabinet_top": "wooden_cabinet_1"}
STEP, STEP_LAST = np.uint32(0x1FFFFFF), np.uint32(1 << 24)           # 一步 25 个子步全碰着；只有最后一个子步
THRESHOLD = 0.043


def record(chain="S", arm="p10", ep=3, r=30, n=6, T2=20, r2=True, dist_after=0.01, seed=51000, offset=hd.SEED2, noise=0.0):
    """手工造的一条前后自洽的整链记录：第 r 步交接（谓词在最后几步成立），移位 n 步，第二段 T2 步，r2 = 真时最后 10 步谓词成立。
    r = None：走满 300 步没交接。noise：只加在第二段的策略动作上（换噪声）。"""
    hold = hd.HOLDS[arm]
    T = 300 if r is None else r + n + (T2 if r2 else 300)
    rng = np.random.default_rng(ep)
    pred = np.zeros(T, bool)
    if r is not None:
        pred[r - hold:] = True
    pred2 = np.zeros(T, bool)
    if r is not None and r2:
        pred2[-10:] = True
    act = np.zeros(T, np.int8)
    seg = np.zeros(T, np.int8)
    if r is not None:
        act[r:r + n], seg[r:] = 1, 1
    policy = rng.standard_normal((T, 7)).astype(np.float32)
    policy[act == 1] = np.nan
    if r is not None:
        policy[r + n:] += np.float32(noise)
    cmd = -np.ones((T, 7))
    mask = np.zeros((T, 3), np.uint32)
    mask[pred, 1 if chain == "S" else 2] = STEP
    bowl = np.where(np.r_[False, pred][:, None], [0.01, 0.0, 0.02], [0.5, 0.0, 0.02])
    rec = {"contact_mask": mask, "contact_bodies": np.array(list(BODIES)), "contact_class": np.array(list(BODIES.values())), "flat": np.zeros((T + 1, 79)) + ep,
           "state_obj_pos": bowl[:, None], "state_obj_quat": np.zeros((T + 1, 1, 4)), "state_site_pos": np.zeros((T + 1, 1, 3)), "state_fixture_qpos": np.zeros((T + 1, 4)),
           "state_eef_pos": np.zeros((T + 1, 3)), "state_eef_quat": np.zeros((T + 1, 4)), "state_gripper_qpos": np.tile([0.03, -0.03], (T + 1, 1)),
           "action_policy": policy, "action_cmd": cmd, "goal_pos": np.zeros((T, 3)), "goal_ori": np.zeros((T, 3, 3)), "gripper_action": np.zeros((T, 1)),
           "gripper_action_start": np.zeros(1), "pred": pred, "pred2": pred2, "pred_obj_pos": bowl[1:].copy(), "pred_site_pos": np.zeros((T, 3)),
           "pred_site_mat": np.tile(np.eye(3), (T, 1, 1)), "segment": seg, "actor": act, "phase": np.where(act == 1, 0, -1).astype(np.int8),
           "fixture_names": np.array(["stove"]), "fixture_pos": np.zeros((1, 3)), "fixture_quat": np.zeros((1, 4))}
    end = [bool(pred[-1]), bool(pred2[-1])]
    chk = {"dist": 0.2 if n else 0.02, "threshold": THRESHOLD, "outside": n > 0, "repositioned": n > 0}
    if n:
        chk.update(dist_after=dist_after, steps=n, phase_steps={p: n * (p == "lift") for p in hd.PHASES})
    s = seed + ep
    rec["meta"] = {"chain": chain, "arm": arm, "episode": ep, "start": ep % 50, "seed": s, "second": True, "offset": offset, "r": r, "r2": T if r is not None and r2 else None,
                   "steps": T, "finish": "plan_complete" if r is not None and r2 else "timeout", "success": all(end), "strict": all(end), "end_pred": end, "seconds": 1.0,
                   "holds": [hold] if r is None else [hold, 10], "seeds": [s] if r is None else [s, s + offset], "start_checks": [] if r is None else [chk], "missing": [],
                   "object": "bowl", "site": SITE[chain], "state_objects": ["bowl"], "state_sites": [SITE[chain]], "substeps": 25, "start_desc": f"init_states[{ep % 50}]", "ckpt_sha256": "x"}
    return rec


def changed(rec, meta=None, **arrays):
    """拷贝一份，改 meta 的几项或某个数组的一个位置：arrays = {键: (下标, 新值)}。"""
    out = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in rec.items()}
    out["meta"].update(meta or {})
    for k, (i, v) in arrays.items():
        out[k][i] = v
    return out


def off_support(rec, sub=STEP_LAST):
    """最后一步碗与支撑的接触只少最后一个子步，谓词随之为假（几何不变）。"""
    out = changed(rec, pred=(-1, False))
    out["contact_mask"][-1] &= ~sub
    end = [False, bool(rec["pred2"][-1])]
    out["meta"].update(end_pred=end, success=False, strict=False)
    return out


# ---------------------------------------------------------------- 自洽：没交接的回合也核终局
def test_self_check_covers_unreported():
    for chain in hd.CHAINS:
        for kw in ({}, {"r": None}, {"r2": False}, {"arm": "p20"}, {"n": 0}):
            assert hs.self_check(record(chain, **kw)) == [], (chain, kw, hs.self_check(record(chain, **kw)))
    z = record(r=None)
    assert hs.self_check(changed(z, {"end_pred": [False, True]})) == ["结束时的谓词"]
    assert hs.self_check(changed(z, {"success": True})) == ["成败的口径"] and hs.self_check(changed(z, {"strict": True})) == ["成败的口径"]
    assert hs.self_check(changed(z, pred2=(-1, True))) == ["结束时的谓词"] and hs.self_check(changed(z, {"r2": 250})) == ["没交接就不应有第二段"]
    assert hs.self_check(changed(z, {"second": False, "end_pred": [None, None], "success": None, "strict": None})) == []      # 核对批不产生成败，不核这两项
    assert hs.self_check(changed(record(), {"success": False})) == ["成败的口径"]


# ---------------------------------------------------------------- 失败的分类
def cases():
    ok = record()
    return {None: ok, 1: record(r=None), 2: record(r2=False, dist_after=0.25), 3: record(r2=False), "3 没移位": record(r2=False, n=0), 4: off_support(ok)}


def test_fail_classes():
    for k, z in cases().items():
        assert hs.self_check(z) == [] and hx.row_of(z)["fail"] == (3 if k == "3 没移位" else k), k
    assert hx.row_of(record(r2=False, dist_after=THRESHOLD))["fail"] == 3 and hx.row_of(record(r2=False, dist_after=np.nextafter(THRESHOLD, 1)))["fail"] == 2      # 恰好等于阈值算到位
    row = hx.row_of(record(dist_after=0.25))                       # 没到位但第二段照样完成：不算失败，只进"没到位"
    assert row["fail"] is None and row["arrived"] is False
    row = hx.row_of(off_support(record(dist_after=0.25)))          # 没到位、第二段报了完成、终局碗的谓词为假：归 ④，不归 ②
    assert row["fail"] == 4 and row["arrived"] is False
    row = hx.row_of(changed(record(), {"success": False, "end_pred": [True, False]}))
    assert row["fail"] == 5
    base = hs.row_of(record())
    assert {k: v for k, v in hx.row_of(record()).items() if k in base} == base      # 原有的键不动


def test_fail_table():
    C = cases()
    R = [hx.row_of(changed(z, {"episode": i, "seed": 51000 + i})) for i, z in enumerate(C.values())]
    R.append(hx.row_of(changed(record(), {"episode": 9, "seed": 51009, "success": False, "end_pred": [True, False]})))
    text = "\n".join(hx.report(R, {"steps": 7, "bad": {"十步 回合 2": [5, 6], "十步 回合 3": []}}))
    assert "| S · 十步 | 7 | 6 | 1 | 1 | 2 | 1 | 1 | 1 |" in text
    assert "S · 十步 失败的回合编号：① 1；② 2；③ 3、4；④ 5；⑤ 9。" in text and "⑤ 逐个列出：1 个；S 十步 回合 9（种子 51009" in text
    assert "| S · 十步 | 5 | 1 | 0 | 2 |" in text                   # 启动移位 5 个（没交接的、没启动的不算），没到位 1 个
    assert "| S · 十步 | 7 | 1 | 3 | 5、9 |" in text                 # 去掉接触多出回合 5；回合 9 是硬改的口径
    assert "逐步核了 7 步，不符 2 步；十步 回合 2：第 [5, 6] 步。" in text


# ---------------------------------------------------------------- 移位没到位的配对
def test_arrive_pairs():
    far = {"p10": {0, 1}, "p20": {1, 2}, "b": set()}
    R = [hx.row_of(record("D", a, ep, r=None if (a, ep) == ("b", 1) else 40, n=0 if (a, ep) == ("p20", 3) else 6, dist_after=0.25 if ep in far[a] else 0.01)) for a in hd.ARMS for ep in range(5)]
    P = {(p["a"], p["b"]): [p[k] for k in ("n", "both_ok", "only_a", "only_b", "neither")] for p in hx.arrive_pairs(R) if p["chain"] == "D"}
    assert P == {("b", "p10"): [4, 3, 0, 1, 0], ("b", "p20"): [3, 2, 0, 1, 0], ("p20", "p10"): [4, 1, 1, 1, 1]}
    assert all(p["n"] == 0 for p in hx.arrive_pairs(R) if p["chain"] == "S")


# ---------------------------------------------------------------- 同一时点几何
def test_geometry_bounds():
    z = record()
    put = lambda *d: bool(hx.same_time_geometry(changed(z, pred_obj_pos=(-1, d)))[-1])
    e = 1e-9
    assert put(0, 0, 0.02) and put(0.075 - e, -0.075 + e, 0.02) and not put(0.075, 0, 0.02) and not put(0, -0.075, 0.02)
    assert put(0, 0, -0.0025 + e) and not put(0, 0, -0.0025 - e) and put(0, 0, 0.1025 - e) and not put(0, 0, 0.1025 + e)
    a = np.pi / 4                                                   # 朝向矩阵真的用上了：转 45°，对角方向上的点从区域外转到区域内
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    y = changed(z, pred_obj_pos=(-1, [0.0, 0.09, 0.02]), pred_site_mat=(-1, turn))
    assert hx.same_time_geometry(y)[-1] and not put(0.0, 0.09, 0.02)
    y = changed(z, pred_obj_pos=(-1, [0.06, 0.06, 0.02]), pred_site_mat=(-1, turn))
    assert not hx.same_time_geometry(y)[-1] and put(0.06, 0.06, 0.02)


def test_same_time_is_geometry_without_contact():
    z = off_support(record())
    row = hx.row_of(z)
    assert row["same_time"] is True and row["success"] is False and hx.identity_breaks(z) == []      # 只差接触，恒等式照样成立
    assert hx.row_of(record(r2=False))["same_time"] is False        # 炉子没开
    assert hx.row_of(record("D"))["same_time"] is None              # D 链不加这一列
    z = record()
    assert hx.identity_breaks(z) == [] and hx.identity([z, record("D")]) == {"steps": z["meta"]["steps"], "bad": {}}
    y = changed(z, pred=(40, False))
    assert hx.identity_breaks(y) == [41] and hx.identity([y])["bad"] == {"十步 回合 3": [41]}
    y = changed(z)
    y["contact_mask"][44, 1] = STEP & ~STEP_LAST                    # 只有最后一个子步没碰：其他子步碰着不算
    assert hx.identity_breaks(y) == [45]
    y["contact_mask"][44, 2] = STEP                                 # 碰的是别的刚体，也不算
    assert hx.identity_breaks(y) == [45]


def test_same_time_pairs():
    R = [hx.row_of(record("S", a, ep, r2=not (a == "p10" and ep < 3) and not (a == "b" and ep == 4), r=40)) for a in hd.ARMS for ep in range(6)]
    assert [[p[k] for k in ("n", "win", "lose")] for p in hx.same_time_pairs(R)] == [[6, 3, 1], [6, 0, 1], [6, 3, 0]]


# ---------------------------------------------------------------- 核对
BREAK = {"action_cmd": ((60, 0), np.nextafter(-1, 0)), "action_policy": ((60, 1), 9.0), "state_eef_pos": ((61, 2), -0.0), "flat": ((61, 70), 1e-300), "pred": (60, False),
         "pred2": (60, True), "phase": (32, 1), "actor": (60, 1), "segment": (60, 0), "goal_pos": ((60, 0), 1e-15), "contact_mask": ((60, 0), 1)}


def test_same_step_whole_trajectory():
    r = 40
    A = [record("S", a, 3, r=r, T2=40) for a in hd.ARMS]
    for x, a in zip(A, hd.ARMS):                                    # 同一条轨迹，支的名字和 done_hold 不同：不比
        x.update({k: v.copy() for k, v in A[0].items() if k != "meta"})
        assert x["meta"]["arm"] == a and x["meta"]["holds"][0] == hd.HOLDS[a]
    T = A[0]["meta"]["steps"]
    assert hx.same_step(A) == (3, 3 * T, []) and T > 62
    for k, (i, v) in BREAK.items():
        name = "contact" if k == "contact_mask" else k
        assert hx.same_step([A[0], A[1], changed(A[2], **{k: (i, v)})]) == (3, 3 * T, [["S", 3, "p10", "b", r, [name]], ["S", 3, "p20", "b", r, [name]]]), k
    assert hx.same_step([A[0], record("S", "b", 3, r=r, T2=41)])[2] == [["S", 3, "p10", "b", r, ["总步数"]]]
    other = [record("S", "b", 3, r=r + 1), record("S", "b", 4, r=r), record("D", "b", 3, r=r), record("S", "b", 3, r=None)]
    assert all(hx.same_step([A[0], x]) == (0, 0, []) for x in other)     # 不同步、不同回合、不同链、没交接：不进这一条


def test_noise_prefix():
    r, n = 30, 6
    F = [record("D", "p10", 3, r=r, n=n, T2=60), record("D", "p10", 5, r=None), record("D", "b", 3, r=r)]
    N = [record("D", "p10", 3, r=r, n=n, T2=70, offset=hd.SEED2_NOISE, noise=0.5), record("D", "p10", 5, r=None, offset=hd.SEED2_NOISE)]
    assert hx.noise_prefix(F, N) == (2, r + n + 300, [], 1, 1)
    assert hx.noise_prefix(F, [changed(F[0])]) == (1, r + n, [], 1, 0)      # 换噪声没有起作用也看得出来
    bad = lambda x: hx.noise_prefix(F, [x])[2]
    assert bad(changed(N[0], action_cmd=((r + n - 1, 0), 0.0))) == [["D", 3, r, r + n, ["action_cmd"]]]      # 移位的最后一步
    assert bad(changed(N[0], state_eef_pos=((r + n, 0), 1e-9))) == [["D", 3, r, r + n, ["state_eef_pos"]]]   # 第二段第一次采样看到的状态
    assert bad(changed(N[0], action_cmd=((r + n, 0), 0.0))) == [] and bad(changed(N[0], state_eef_pos=((r + n + 1, 0), 1e-9))) == []      # 第一次采样之后可以不同
    assert bad(changed(N[0], phase=(r, 1))) == [["D", 3, r, r + n, ["phase"]]]
    assert bad(record("D", "p10", 3, r=r, n=n + 1, T2=60))[0][4][0] == "start_checks" and "r" in bad(record("D", "p10", 3, r=r + 1, T2=60))[0][4]
    assert bad(changed(N[1], flat=((300, 5), 1.0))) == [["D", 5, None, 300, ["flat"]]]      # 没交接的比到最后一个状态
    try:
        hx.noise_prefix(F[1:], N)
    except KeyError:
        return
    raise AssertionError("正式批里没有这个回合，应当报错")


def test_starts():
    old = lambda c, s: [hx.start_of(changed(record(c, "p10", s), {"start": f"init_states[{s}]", "start_desc": f"init_states[{s}]"})) for _ in range(4)]
    R = [record(c, "b", ep) for c in hd.CHAINS for ep in range(50)]
    assert hx.starts(R, old) == {"episodes": 100, "compared": 400, "starts": {"S": 50, "D": 50}, "bad": []}
    bad = lambda x: [b[5] for b in hx.starts([x], old)["bad"]]
    assert bad(changed(record("S", "b", 7), flat=((0, 3), np.nextafter(7, 8)))) == [["flat"]] * 4
    assert bad(changed(record("S", "b", 7), flat=((1, 3), 0.0))) == []      # 只看 s_0
    assert bad(changed(record("S", "b", 7), fixture_pos=((0, 0), 1e-9))) == [] and bad(changed(record("D", "b", 7), fixture_pos=((0, 0), 1e-9))) == [["fixture_pos"]] * 4
    assert bad(changed(record("S", "b", 7), {"start_desc": "init_states[8]"})) == [["desc"]] * 4
    one = lambda c, s: [old(c, s)[0], dict(old(c, s)[0], ckpt="y")]
    assert hx.starts([record("S", "b", 7)], one)["bad"] == [["S", "b", 7, 7, 1, ["ckpt"]]]      # 旧记录里有一个不同也查得出


# ---------------------------------------------------------------- 并排的表
def test_pair_report():
    R = [hx.row_of(record(c, a, ep, r=40, r2=not (a == "p10" and ep < 5))) for c in hd.CHAINS for a in hd.ARMS for ep in range(50)]
    N = [hx.row_of(record(c, "p10", ep, r=40, r2=ep >= 2)) for c in hd.CHAINS for ep in range(50)]
    comp = hs.comparisons(R)
    text = "\n".join(hx.pair_report(R, comp, hs.flips(R, N)))
    assert "| S | 3/50 = 6.0% | 10.0% | 0.0% | 10.0% |" in text and "| 乙 − 十步 | 50 | 5 | 0 |" in text and "| D | 乙 − 十步 | 50 | 50 | 0 | 0 | 0 |" in text
    row = next(x for x in hs.formal_report(R, N)[0] if x.startswith("| S | 乙 − 十步 | 主口径"))
    assert "+10.0 个百分点（" in row and "| 5 / 0 | 10.0% |" in row
    row = next(x for x in hs.formal_report(R, N)[0] if x.startswith("| S | 乙 − 二十步 | 主口径"))
    assert row.endswith("| 50 回合里没有不同 | 0 / 0 | 0.0% | — | — |")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("通过", name)
