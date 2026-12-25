"""放稳确认（二代 V2.1）：规则的边界、评分、配对统计、测试半边的封存。全部是合成数据，不读真实记录。

    python tests/test_confirm.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_confirm.py

步号从 1 数，s_0 是起点。合成的回合：默认碗一直在目标区域内不动、命令一直是开、开度 5 厘米。
"""
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cerebel.evaluation import confirm_rules as cr
from cerebel.evaluation import confirm_score as cs
from cerebel.evaluation import place_labels as pl
from cerebel.evaluation import seal

STOVE, DRAWER = "flat_stove_1_cook_region", "wooden_cabinet_1_top_region"
SITES = [DRAWER, STOVE]
FULL = 2 ** 25 - 1
OUTSIDE = 0.5                                                       # x 方向挪出区域（米）


def raises(kind, f, *a):
    try:
        f(*a)
    except kind as e:
        return str(e)
    raise AssertionError(f"应当报 {kind.__name__}")


def obs(I, grip=None, width=0.05, site=STOVE):
    """按"每一帧在不在区域内"造 Observables；I 的下标就是 j（含 s_0）。"""
    I = np.asarray(I, bool)
    bowl = np.zeros((len(I), 3))
    bowl[~I, 0] = OUTSIDE
    return cr.Observables(site, bowl, np.zeros((len(I), 3)), np.full(len(I), width), -np.ones(len(I) - 1) if grip is None else np.asarray(grip, float))


# ---------------------------------------------------------------- 规则
def test_rule_b_earliest_is_15():                                  # 满窗边界：C 从 j = 4 起（用到 s_0），连续 12 步 → r = 15
    assert cr.rule_b(obs(np.ones(41))) == 15
    assert cr.rule_b(obs(np.ones(16))) == 15 and cr.rule_b(obs(np.ones(15))) is None                         # 只有 14 步就不够
    I = np.ones(41)
    I[0] = I[1] = 0                                                 # j = 4 的五帧 s_0 … s_4 里还有 3 帧
    assert cr.rule_b(obs(I)) == 15
    I[2] = 0                                                        # 只剩 2 帧：C(4) 不成立，从 j = 5 起
    assert cr.rule_b(obs(I)) == 16


def test_rule_b_three_of_five():                                   # 窗口里 3 帧成立、2 帧不成立
    assert cr.rule_b(obs(np.resize([1, 1, 1, 0, 0], 61))) == 15    # 任何连续 5 帧都正好 3 帧
    assert cr.rule_b(obs(np.resize([1, 1, 0, 0, 0], 61))) is None  # 任何连续 5 帧都正好 2 帧


def test_rule_b_resets_when_not_open():                            # 中途一步不是开就从头数；零命令也不算开
    for v in (1.0, 0.0):
        g = -np.ones(60)
        g[10 - 1] = v
        assert cr.rule_b(obs(np.ones(61), g)) == 10 + 12
        g[21 - 1] = v                                               # 差一步就满 12 步时再断一次
        assert cr.rule_b(obs(np.ones(61), g)) == 21 + 12


def test_rule_b_judges_every_step():                               # 不是"在 r 查一次多数、另查 12 步全开"
    I = np.ones(61)
    I[8:11] = 0                                                     # 第 10～12 步的窗口里只有 2 帧，第 13 步起又够 3 帧
    r = cr.rule_b(obs(I))
    once = next(j for j in range(15, 61) if I[j - 4:j + 1].sum() >= 3)
    assert (once, r) == (15, 13 + 11)


def test_geometry_wait():
    I = np.zeros(61)
    I[0] = 1                                                        # s_0 不算：j 从 1 数
    I[7] = 1
    assert cr.geometry_wait(obs(I)) == 27
    I[7], I[50] = 0, 1
    assert cr.geometry_wait(obs(I)) is None                         # 50 + 20 超出记录
    assert cr.geometry_wait(obs(np.zeros(61))) is None


def test_rule_a():
    assert cr.rule_a(obs(np.ones(31))) == 5                         # r ≥ 5
    assert cr.rule_a(obs(np.ones(31), width=0.01)) is None          # 开度严格大于 1 厘米
    o = obs(np.ones(31))
    o.bowl[:9, 1] = np.arange(9, 0, -1) * 0.0011                    # s_8 之前每步挪 1.1 毫米，s_9 起不动：r−5 要从 9 起
    assert cr.rule_a(o) == 14
    g = -np.ones(30)
    g[:6] = 1
    assert cr.rule_a(obs(np.ones(31), g)) == 7                      # 只要求 g_r 是开，不要求前几步
    assert cr.rule_a(obs(np.zeros(31))) is None


def test_region_is_strict_and_per_target():
    for site, (lo, hi) in cr.REGION.items():
        for axis in range(3):
            for v, want in ((lo[axis], False), (hi[axis], False), (lo[axis] + 1e-9, True), (hi[axis] - 1e-9, True)):
                o = obs(np.ones(3), site=site)
                o.bowl[1, axis] = v
                assert bool(cr.inside(o)[1]) is want, (site, axis, v)
    raises(ValueError, obs, np.ones(3), None, 0.05, "wine_rack_1_top_region")


def test_rules_refuse_evaluation_arrays():                         # 评估用的数组放不进来
    e = episode(40, tau=5)
    for rule in (cr.rule_b, cr.geometry_wait, cr.rule_a, cr.inside):
        raises(TypeError, rule, e)                                  # 整个记录
        raises(TypeError, rule, e["pred"])
    o = cs.observe(e)
    raises(TypeError, cr.Observables, STOVE, o.bowl, o.target, o.width, e["pred"])                             # 布尔的谓词当命令
    raises(TypeError, cr.Observables, STOVE, o.bowl[1:], o.target, o.width, o.grip)                            # pred_obj_pos 这样长 T 的
    raises(TypeError, cr.Observables, STOVE, o.bowl, np.tile(np.eye(3), (41, 1, 1)), o.width, o.grip)          # 旋转矩阵
    assert set(cr.Observables.__dataclass_fields__) == {"site", "bowl", "target", "width", "grip"}
    before = cs.first_reports(e)
    e["pred"][:] = False                                            # 改评估用的数组：三条规则不变，两个特权对照变
    e["contact_mask"][:] = FULL
    after = cs.first_reports(e)
    assert all(before[m] == after[m] for m in (cs.B, cs.GEOM, cs.A)) and before[cs.P10] == 14 and after[cs.P10] is None


# ---------------------------------------------------------------- 评分
def episode(T, tau, site=STOVE):
    """碗从起点就放在目标上：有支撑、没有手、谓词从 τ 起为真。"""
    pred = np.zeros(T, bool)
    if tau:
        pred[tau - 1:] = True
    bodies = [("finger_l", "finger_l"), ("finger_r", "finger_r"), ("palm", "palm"), ("wooden_cabinet_1_cabinet_top", "wooden_cabinet_1"),
              ("flat_stove_1_burner", "flat_stove_1"), ("table", "table"), ("wine_bottle_1_main", "wine_bottle_1")]
    mask = np.zeros((T, len(bodies)), np.uint32)
    mask[:, 3 if site == DRAWER else 4] = FULL
    act = np.zeros((T, 7))
    act[:, -1] = -1
    return {"state_obj_pos": np.zeros((T + 1, 1, 3)), "state_site_pos": np.zeros((T + 1, 2, 3)), "state_eef_pos": np.zeros((T + 1, 3)),
            "state_gripper_qpos": np.tile([0.02, -0.02], (T + 1, 1)), "action_cmd": act, "pred": pred, "contact_mask": mask,
            "contact_bodies": np.array([b for b, _ in bodies]), "contact_class": np.array([c for _, c in bodies]),
            "meta": {"object": "bowl", "site": site, "state_objects": ["bowl"], "state_sites": SITES, "tau": tau}}


def at(e, r):
    return cs.score(e, {"x": r})["x"]


def test_predicate_run():
    e = episode(80, tau=5)
    assert (cs.predicate_run(e, 10), cs.predicate_run(e, 20)) == (14, 24)
    e["pred"][12 - 1] = False
    assert (cs.predicate_run(e, 10), cs.predicate_run(e, 20)) == (22, 32)


def test_late_and_missed_score_zero():                             # τ+50 按时，τ+51 晚报
    e = episode(120, tau=10)
    a, b, c = at(e, 60), at(e, 61), at(e, None)
    assert (a["on_time"], a["late"], a["stable"], a["settled"], a["rel"]) == (True, False, True, True, 50)
    assert (b["on_time"], b["late"], b["stable"], b["settled"], b["hand"], b["rel"]) == (False, True, False, False, False, 51)
    assert (c["on_time"], c["late"], c["stable"], c["r"]) == (False, False, False, None)
    s = cs.summary([{"scores": {"x": q}} for q in (a, b, c)], "x")
    assert (s["n"], s["on_time"], s["late"], s["missed"], s["stable"], s["median"]) == (3, 1, 1, 1, 1, 50)


def test_unstable_again_after_report():                            # 报出后又失稳：仍在稳定区间里，但放稳(r) 不成立
    e = episode(80, tau=5)
    e["contact_mask"][25 - 1, 0] = 1                                # 第 25 步手回来碰碗
    assert at(e, 14)["settled"] and at(e, 14)["stable"]            # 14 … 24 都好
    x = at(e, 20)
    assert x["stable"] and not x["settled"] and not x["hand"]      # t = 5 放稳，5 … 20 都好；但 20 … 30 里有第 25 步
    x = at(e, 25)
    assert not x["stable"] and x["hand"]                            # 报的那一步手正碰着
    assert not at(e, 24)["settled"] and at(e, 24)["stable"]
    assert at(e, 26)["stable"] and at(e, 26)["settled"]             # 手走开之后重新放稳


def test_unstable_between_settle_and_report():                     # 放稳之后、报之前失稳过，报时还没有重新放稳
    e = episode(80, tau=5)
    e["contact_mask"][[20 - 1, 27 - 1], 0] = 1
    assert not at(e, 23)["stable"]                                  # 第 20 步断了，21 … 26 不够 10 步放稳
    e = episode(80, tau=5)
    e["state_obj_pos"][18:, 0, 0] = np.arange(63) * 2e-4            # s_19 起每步漂 0.2 毫米：相对任何一步，10 步后都漂了 2 毫米
    assert at(e, 18)["stable"] and at(e, 22)["stable"] and not at(e, 24)["stable"]                             # 相对 s_8 … s_18，s_22 漂 0.8 毫米，s_24 漂 1.2 毫米


def test_failure_has_only_report():
    e = episode(60, tau=None)
    s = cs.score(e)
    assert s[cs.B] == {"r": 15} and s[cs.P10] == {"r": None}
    x = cs.report_detail(e, 15)
    assert x["inside_last5"] == [True] * 5 and x["support"] and not x["hand"] and not x["pred"] and x["grip_open"]


# ---------------------------------------------------------------- 统计
def test_paired_and_verdict():
    row = lambda k, s, a, b: {"k": k, "start": s, "scores": {n: {"stable": bool(v), "on_time": True, "r": r} for n, v, r in (("a", a, 20), ("b", b, 26))}}
    rows = [row(k, s, 1, s % 5 != 0) for k in (4, 1) for s in range(25, 50) for _ in range(4)]
    p = cs.paired(rows, "a", "b")
    assert (p["n"], p["win"], p["lose"], p["joint"], p["lag_median"]) == (200, 40, 0, 200, 6) and abs(p["diff"] - 0.2) < 1e-12
    assert p["ci"][0] < 0.2 < p["ci"][1] and p["ci"] == cs.paired(rows, "a", "b")["ci"]                        # 种子写死，重算相同
    sd = np.sqrt(0.2 * 0.8 / 50)                                    # 50 个簇，簇内全同：区间约 ±1.96 个标准误
    assert abs((p["ci"][1] - p["ci"][0]) - 2 * 1.96 * sd) < 0.03
    v = lambda lo, on: cs.verdict({"ci": [lo, 1]}, {"on_time": on, "n": 100})["passed"]
    assert v(0.11, 95) and not v(0.10, 95) and not v(0.11, 94)      # 下界要严格大于 10 个百分点；报出率可以等于 95%


# ---------------------------------------------------------------- 接触史
def test_touch_history():
    e = episode(60, tau=None, site=DRAWER)
    e["contact_mask"][:] = 0
    seg = {"t0": 10, "u": 30}
    h = lambda: pl.touch_history(e, seg)
    assert h() == {"before4": [], "whole": "没碰外物", "new_at_u": False, "first": None}
    e["contact_mask"][30 - 1, 5] = 1                                # 脱手步碰到桌面
    assert h() == {"before4": [], "whole": "脱手步才碰到", "new_at_u": False, "first": 0}
    e["contact_mask"][12 - 1, 3] = 1                                # 段内早先碰过抽屉，不在脱手前 4 步里
    assert h() == {"before4": [], "whole": "只碰目标支撑", "new_at_u": True, "first": 18}
    e["contact_mask"][26 - 1, 6] = 1                                # u−4 碰到酒瓶
    assert h() == {"before4": ["wine_bottle_1_main"], "whole": "混合", "new_at_u": True, "first": 18}
    e["contact_mask"][12 - 1, 3] = 0
    assert h()["whole"] == "只碰其他"
    e["contact_mask"][[26 - 1, 9 - 1], [6, 6]] = [0, 1]             # 拿起之前（第 9 步）的不算
    e["contact_mask"][20 - 1, 5] = 1
    assert h() == {"before4": [], "whole": "只碰桌面", "new_at_u": False, "first": 10}


# ---------------------------------------------------------------- 封存
def test_test_half_is_refused():                                   # 文件并不存在：报的是封存，说明没有去打开
    for ep in (25, 49, 75, 199):
        assert "测试半边" in raises(seal.Sealed, seal.load_record, f"没有/04_ep{ep:03d}.npz")
        raises(seal.Sealed, seal.load_record, f"没有/04_ep{ep:03d}.npz", {"sha256": "随便什么"})             # 不是 Opened 的凭证不算
    raises(FileNotFoundError, seal.load_record, "没有/04_ep024.npz")
    raises(ValueError, seal.load_record, "没有/labels.npz")
    raises(seal.Sealed, seal.Opened, object(), {})                  # 凭证不能自己造
    with tempfile.TemporaryDirectory() as d:                        # 测试半边的记录改个名字也不行
        np.savez(Path(d) / "04_ep003.npz", meta=json.dumps({"episode": 30}))
        raises(ValueError, seal.load_record, Path(d) / "04_ep003.npz")


def test_open_test_half():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "repo"
        root.mkdir()
        git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=root, check=True, capture_output=True)
        doc, code, out = root / "criteria.md", root / "code.py", root / "out" / "test"
        doc.write_text("判据：下界 > 10\n")
        code.write_text("x = 1\n")
        sha = hashlib.sha256(doc.read_bytes()).hexdigest()
        git("init", "-q")
        git("add", ".")
        git("commit", "-qm", "freeze")
        go = lambda c=doc, s=sha: seal.open_test_half(c, s, out, root)
        assert "判据文件" in raises(seal.Sealed, go, None)
        raises(seal.Sealed, go, root / "没有.md")
        doc.write_text("判据：下界 > 5\n")                           # 改了没提交
        assert "SHA-256" in raises(seal.Sealed, go)
        new = hashlib.sha256(doc.read_bytes()).hexdigest()
        assert "提交里的版本不同" in raises(seal.Sealed, go, doc, new)                                       # 连冻结值一起改，也与提交的不同
        git("commit", "-qam", "改判据")
        assert "SHA-256" in raises(seal.Sealed, go)                 # 改了又提交：不等于冻结值
        git("revert", "--no-edit", "HEAD")
        code.write_text("x = 2\n")
        assert "未提交" in raises(seal.Sealed, go)                  # 代码有改动
        git("checkout", "-q", "code.py")
        copy = Path(d) / "copy.md"
        copy.write_bytes(doc.read_bytes())
        raises(seal.Sealed, go, copy)                               # 仓库外的副本
        assert not out.exists()                                     # 每次拒绝都没有留下输出
        (root / "没跟踪的.pdf").write_text("x")                     # 没跟踪的文件不影响
        opened = go()
        info = json.loads((out / "opened.json").read_text())
        assert isinstance(opened, seal.Opened) and info["sha256"] == sha and len(info["commit"]) == 40
        np.savez(root / "04_ep030.npz", meta=json.dumps({"episode": 30}))
        assert seal.load_record(root / "04_ep030.npz", opened)      # 有凭证才读得到（合成的记录）
        assert "已存在" in raises(seal.Sealed, go)                  # 只能打开一次


def test_frozen_criteria_untouched():                              # 判据文件提交之后不许再动；脚本里写的就是它的哈希
    root = Path(__file__).resolve().parents[1]
    want = re.search(r'CRITERIA_SHA256 = "([0-9a-f]{64})"', (root / "scripts/gen2_confirm.py").read_text())[1]
    assert hashlib.sha256((root / "docs/gen2/confirm_freeze.md").read_bytes()).hexdigest() == want


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("通过", name)
