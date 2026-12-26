"""教一次，留得住（docs/gen2/skill_memory.md）：设计原文不变、第一关全过、独立推算、逐位比较查得出故意弄错的一处、评分口径、拒绝运行的条件。不需要 LIBERO。"""
import hashlib
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import memory_design as md
from cerebel.evaluation import memory_expect as me
from cerebel.evaluation import memory_stats as ms
from cerebel.evaluation import memory_synth as syn
from cerebel.evaluation.memory_design import BOWL, STOVE
from cerebel.runtime.cards import CardStore

ROOT = Path(__file__).resolve().parents[1]


def script_module():
    spec = importlib.util.spec_from_file_location("gen2_memory", ROOT / "scripts/gen2_memory.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_design_text_is_untouched():
    head = (ROOT / md.DESIGN).read_bytes()[:md.DESIGN_BYTES]
    assert hashlib.sha256(head).hexdigest() == md.DESIGN_SHA256


def test_task_lists():
    s, o, m = (md.tasks(b) for b in ("script", "old", "memory"))
    assert (len(s), len(o), len(m)) == (400, 1, 601)
    assert {t["seed"] for t in s} == set(range(81000, 81200)) and all(t["start"] == t["episode"] % 50 for t in s + m)
    n = lambda g: sum(t["group"] == g for t in m)
    assert (n("mem"), n("swap"), n("pre"), n("lost")) == (400, 100, 100, 1)
    assert all(t["episode"] < 50 for t in m if t["group"] in ("swap", "pre"))
    assert len({t["file"] for t in m}) == 601
    assert {(t["system"], t["against"]) for t in m if t["group"] == "swap"} == {("AB", "B"), ("BA", "A")}
    assert {(t["system"], t["say"][0][1], t["against"]) for t in m if t["group"] == "pre"} == {("A", STOVE, "B"), ("B", BOWL, "A")}


def test_gate1_all_pass(tmp_path):
    res = syn.items(tmp_path)
    assert [n for n, *_ in res] == [*range(1, 15), "另加"]
    assert not [(n, text) for n, _, ok, text in res if not ok]


def test_card_reads_like_the_design(tmp_path):
    """念出来的甲，与设计稿里的例子逐行相同（只不比空格的个数）。"""
    text = (ROOT / md.DESIGN).read_text()
    want = re.search(r"```\n(记下了：.*?)\n```", text, re.S).group(1)
    squash = lambda s: [" ".join(x.split()) for x in s.splitlines()]
    assert squash(CardStore(syn.teach(tmp_path, "A") / "cards").say(md.SKILL)) == squash(want)


def test_new_modules_are_not_exported():
    import cerebel.runtime
    import cerebel.upper
    assert not {"SkillMiddle", "CardStore", "run_skill_episode"} & set(vars(cerebel.runtime)) and "PhrasePlanner" not in vars(cerebel.upper)


# ======================================================================
# 独立推算的边界
# ======================================================================
def timeline(T=120, first=(5, None), second=(60, None), move=(15, 35)):
    """两个谓词从第几步起成立、到第几步为止（含；None = 一直），移位在第 move[0]+1 … move[1] 步。"""
    on = lambda a, b: np.array([a <= t <= (b or T) for t in range(1, T + 1)])
    moving = np.array([move[0] < t <= move[1] for t in range(1, T + 1)])
    return {"x": on(*first), "y": on(*second)}, moving


def derive(pred, moving, r=14, **kw):
    return me.derive(("x", "y"), pred, [[0, "x"], [r, "y"]], moving, **kw)


def test_expect_done_lost_not_true():
    pred, mv = timeline(move=(14, 35))
    e = derive(pred, mv)
    assert (e["stop"], e["why"], e["done"]) == (69, "done", {"x": 14, "y": 69})
    pred["x"][59:] = False                                          # 第 60 步起不成立：第 69 步同时满 10 步，丢了优先
    assert (derive(pred, mv)["stop"], derive(pred, mv)["why"], derive(pred, mv)["which"]) == (69, "lost", ["x"])
    pred["x"][59] = True                                            # 只差一步：做完了，但第一件不成立
    assert (derive(pred, mv)["stop"], derive(pred, mv)["why"], derive(pred, mv)["which"]) == (69, "not_true", ["x"])
    pred, mv = timeline(move=(14, 35))
    pred["x"][20:29] = False                                        # 移位途中假了 9 步又回来
    assert derive(pred, mv)["why"] == "done"
    pred["x"][29] = False
    assert (derive(pred, mv)["stop"], derive(pred, mv)["why"]) == (30, "lost")


def test_expect_moving_steps_do_not_count():
    pred, mv = timeline(second=(30, None), move=(14, 35))           # 第二件的谓词在移位途中就成立了：从移位之后数起
    assert derive(pred, mv)["stop"] == 45
    pred, mv = timeline(second=(200, None), move=(14, 35))
    e = derive(pred, mv, max_steps=50)
    assert (e["stop"], e["why"], e["which"]) == (85, "timeout", ["y"])
    pred, mv = timeline(first=(200, None), move=(200, 201))
    e = me.derive(("x", "y"), pred, [[0, "x"]], mv, max_steps=50)
    assert (e["stop"], e["why"], e["which"], me.with_first_done(e)["said"]) == (50, "timeout", ["x"], False)


def test_expect_refuses_an_inconsistent_script():
    pred, mv = timeline(move=(14, 35))
    with pytest.raises(ValueError):
        derive(pred, mv, r=15)                                      # 换指令的步与谓词对不上
    with pytest.raises(ValueError):
        derive({k: v[:60] for k, v in pred.items()}, mv[:60])       # 脚本没录到该停的地方


# ======================================================================
# 逐位比较和评分
# ======================================================================
def record(order="A", T=69, seed=0, report=None, **meta):
    """一份合成记录：第一件第 5～14 步成立、第 14 步报完成，移位到第 35 步，第二件第 60 步起成立。"""
    rng = np.random.default_rng(seed)
    pred, mv = timeline(T, move=(14, 35))
    first, second = md.ORDER[order]
    by = {first: pred["x"], second: pred["y"]}
    f = lambda *s: rng.normal(size=(T, *s))
    g = lambda *s: rng.normal(size=(T + 1, *s))
    policy = f(7).astype(np.float32)
    policy[mv] = np.nan
    phase = np.where(mv, 1, -1).astype(np.int8)
    instr = np.array([(BOWL, STOVE).index(first if t <= 14 else second) for t in range(1, T + 1)], np.int8)
    m = {"against": order, "group": "steps", "system": None, "episode": 0, "start": 0, "seed": 1, "steps": T, "finish": "plan_complete", "missing": [], "report": report,
         "atoms": [[0, first, "new"], [14, second, "new"]], "done": [[14, first], [69, second]], "end_pred": [bool(by[BOWL][-1]), bool(by[STOVE][-1])],
         "start_checks": [{"repositioned": True, "steps": 21}], **meta}
    return {"action_policy": policy, "action_cmd": f(7), "goal_pos": f(3), "goal_ori": f(3, 3), "gripper_action": f(2), "pred": by[BOWL], "pred_obj_pos": f(3), "pred_site_pos": f(3), "pred_site_mat": f(3, 3),
            "flat": g(79), "state_obj_pos": g(4, 3), "state_obj_quat": g(4, 4), "state_site_pos": g(7, 3), "state_fixture_qpos": g(4), "state_eef_pos": g(3), "state_eef_quat": g(4), "state_gripper_qpos": g(2),
            "gripper_action_start": np.zeros(2), "fixture_names": np.array(["a"]), "fixture_pos": np.zeros((1, 3)), "fixture_quat": np.zeros((1, 4)),
            "actor": mv.astype(np.int8), "phase": phase, "instr": instr, "pred_bowl": by[BOWL], "pred_stove": by[STOVE],
            "contact_bodies": np.array(["b"]), "contact_class": np.array(["finger_l"]), "contact_mask": rng.integers(0, 2 ** 25, (T, 1)).astype(np.uint32), "meta": m}


def test_compare_catches_each_single_fault():
    s = record()
    e = me.plain(me.from_record(s, md.ORDER["A"]))
    rep = {"kind": "done", "step": 69, "instruction": md.SKILL, "info": {"why": "complete", "skipped": []}}
    good = lambda: record(report=dict(rep, info=dict(rep["info"])))
    assert ms.self_check(s) == [] and ms.compare(good(), s, e) == (69, [])
    def fault(change):
        r = good()
        r["meta"] = {**r["meta"], "atoms": [list(x) for x in r["meta"]["atoms"]]}
        change(r)
        return ms.compare(r, s, e)[1]
    def flip(k, i):
        def f(r):
            r[k] = r[k].copy()
            r[k].flat[i] = np.nextafter(r[k].flat[i], 9) if r[k].dtype.kind == "f" else not r[k].flat[i]
        return f
    for k, i in (("state_obj_pos", 5), ("flat", -1), ("action_cmd", 0), ("pred_bowl", 3), ("pred_stove", -1), ("contact_mask", 7), ("actor", 20)):
        assert fault(flip(k, i)), k
    assert fault(lambda r: r["meta"]["atoms"][1].__setitem__(0, 13))
    assert fault(lambda r: r["meta"].update(steps=70)) and fault(lambda r: r["meta"].update(steps=68))
    assert fault(lambda r: r["meta"]["report"]["info"].update(why="lost"))
    assert fault(lambda r: r["meta"]["report"].update(kind="handback"))
    assert fault(lambda r: r["meta"]["report"]["info"].update(skipped=[BOWL]))
    assert fault(lambda r: r["meta"].update(report=None))
    short = {k: v for k, v in good().items()}
    assert ms.compare({**short, **{k: short[k][:-1] for k in (*hs.STEP_KEYS, *ms.EXTRA)}}, s, e)[1]      # 少录一步


def test_self_check_recomputes_the_report_step():
    r = record()
    assert ms.reported(r) == [[14, BOWL], [69, STOVE]]
    r["meta"]["done"] = [[14, BOWL], [68, STOVE]]
    assert ms.self_check(r)


def test_right_needs_all_three():
    assert ms.row_of(record())["right"] and ms.row_of(record("B"))["right"]
    r = record()
    r["meta"]["against"] = "B"                                      # 说的是乙，做成的先后却是甲
    row = ms.row_of(r)
    assert (row["both"], row["order"], row["unsure"], row["right"]) == (True, False, False, False)
    r = record()
    r["pred_stove"] = r["pred_bowl"]                                # 同一步到：先后未证实
    assert (ms.row_of(r)["order"], ms.row_of(r)["unsure"], ms.row_of(r)["right"]) == (False, True, False)
    r = record()
    r["meta"]["end_pred"] = [False, True]
    assert not ms.row_of(r)["right"]
    r = record()
    r["meta"]["done"] = r["meta"]["done"][:1]
    assert not ms.row_of(r)["right"]


def rows(a, b):
    return [{"against": o, "episode": e, "start": e % 50, "right": e < k} for o, k in (("A", a), ("B", b)) for e in range(200)]


def test_gate_and_predictions():
    assert [x["passed"] for x in ms.gate(rows(170, 169)).values()] == [True, False]
    p = {k: v for k, _, _, v in ms.predictions(rows(184, 176))}
    assert (p["Claude 1"], p["Claude 2"], p["Astra 2"], p["Claude 3"], p["Astra 1"]) == ("成立", "成立", "成立", "不可判", "不可判")
    p = {k: v for k, _, _, v in ms.predictions(rows(183, 150), [], 1, [])}
    assert set(p.values()) == {"不成立"}
    stove, bowl = {"why": "lost", "which": [STOVE]}, {"why": "lost", "which": [BOWL]}
    judge = lambda stops: {k: v for k, _, _, v in ms.predictions(rows(190, 190), [], 0, stops)}["Claude 3"]
    assert (judge([stove] * 6), judge([stove] * 7), judge([bowl]), judge([{"why": "timeout", "which": [BOWL]}] * 9)) == ("成立", "不成立", "不成立", "成立")
    assert ms.both_orders(rows(180, 160))["both"]["k"] == 160


# ======================================================================
# 该拒绝的
# ======================================================================
def test_refuses_out_of_order(tmp_path, monkeypatch):
    g = script_module()
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(g, "BASE", tmp_path)
    for name in ("script", "old", "memory"):
        with pytest.raises(SystemExit):
            g.run(name, 1)
    (tmp_path / "script").mkdir()
    (tmp_path / "script/report.json").write_text('{"gate_passed": true, "commit": "HEAD"}')
    with pytest.raises(SystemExit, match="没有推算好的停点"):
        g.run("memory", 1)
    (tmp_path / "expect").mkdir()
    (tmp_path / "expect/expect.json").write_text("{}")
    (tmp_path / "expect/expect.sha256").write_text("0  expect.json")
    with pytest.raises(SystemExit, match="校验值不同"):
        g.run("memory", 1)
    (tmp_path / "script/report.json").write_text('{"gate_passed": false, "commit": "HEAD"}')
    with pytest.raises(SystemExit, match="没有过"):
        g.run("memory", 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["expect", "script"]      # 什么都没开跑
