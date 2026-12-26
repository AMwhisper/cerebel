"""拿起、停住、等我说放哪儿（docs/gen2/pick_wait.md）：设计原文不变、清单、第一关的合成检查、卡片念出来和设计稿一样、评分的边界例子、门槛和预测的边界；
核对查得出故意弄错的一处，正式批的核对入口在假批次上走完、有一处不对就停而且不露成败。不需要 LIBERO。"""
import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_report as pr
from cerebel.evaluation import pickwait_stats as ps
from cerebel.evaluation import pickwait_synth as syn
from cerebel.evaluation.redirect_design import SOURCES, TEXT
from cerebel.evaluation.redirect_synth import COL, FULL
from cerebel.runtime import pickwait as rt
from cerebel.runtime.cards import CardStore

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gen2_pickwait", ROOT / "scripts/gen2_pickwait.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_design_text_is_untouched():
    assert hashlib.sha256((ROOT / pd.DESIGN).read_bytes()[:pd.DESIGN_BYTES]).hexdigest() == pd.DESIGN_SHA256


def test_task_lists():
    b2, wait, card, memory = (pd.tasks(b) for b in ("b2", "wait", "card", "memory"))
    assert [len(x) for x in (b2, wait, card, memory)] == [30, 2400, 150, 25]
    assert {t["seed"] for t in b2} == set(range(71000, 71010)) and {t["seed"] for t in wait} == set(range(96000, 96200)) and {t["seed"] for t in card} == set(range(96000, 96050))
    assert all(t["start"] == t["episode"] % 50 and t["scene"] == 1 for t in b2 + wait + card)
    assert {(t["carrier"], t["wait"]) for t in wait} == {("stove", 20), ("stove", 80), ("stove", 200), ("new", 80)} and len({t["file"] for t in wait}) == 2400
    assert all((t["then"], t["tail"]) == ((["turn on the stove"], 20) if t["wait"] == 80 else ([], 60)) for t in wait) and all((t["then"], t["tail"]) == ([], 20) for t in b2)
    files = {t["file"] for t in wait}
    assert all(t["file"].replace("card/", "steps/") in files and t["card"] for t in card)
    assert [(t["group"], t["system"], t["episode"]) for t in memory if t["group"] != "mem"] == [("lost", "B", 48), ("pre", "A", 0), ("pre", "B", 0)]
    assert {t["episode"] for t in memory if t["group"] == "mem" and t["system"] == "A"} == {*range(10), 157} and {t["episode"] for t in memory if t["group"] == "mem" and t["system"] == "B"} == {6, *range(10, 20)}


def test_two_copies_of_the_rule_agree():
    """离线推算不导入 runtime，常数各写一份。"""
    assert (rt.GRIP_MIN, rt.LIFT_MIN, rt.WINDOW, rt.REST) == (ps.GRIP_MIN, ps.LIFT_MIN, ps.WINDOW, ps.REST)
    assert rt.LIMITS == {"pick": ps.FIRST_MAX, "place": ps.BUDGET, "other": ps.STOVE_MAX} and rt.LIFT == 0.03


def test_gate1_all_pass(tmp_path):
    res = syn.items(tmp_path)
    assert len(res) == 23 and not [(n, t) for n, ok, t in res if not ok]


def test_card_reads_exactly_like_the_design(tmp_path):
    want = re.search(r"```\n(记下了：rule-2.*?)\n```", (ROOT / pd.DESIGN).read_text(), re.S).group(1)
    assert CardStore(syn.teach(tmp_path)[1]).say(pd.SKILL) == want


def fault(rec, change):
    r = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in rec.items()}
    change(r)
    return r


put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)
SC = lambda **kw: syn.Script(preds={5: lambda t: t >= 120, 8: lambda t: t >= 0}, **kw)


def good():
    """f = 20，等 80 步，第 120 步起碗在柜顶，r = 129 放手，第 189 步说开炉子。"""
    _, rec, _ = syn.play(SC())
    rec["contact_mask"][128:, :3] = 0
    rec["contact_mask"][128:, COL["wooden_cabinet_1_base"]] = 1
    return rec


def test_scores():
    rec, row = good(), lambda *c: ps.row_of(c[0] if len(c) == 1 else None)
    x = row(rec)
    assert (x["f"], x["said"], x["r"], x["second"]) == (20, 100, 129, 189) and all(x[k] is True for k in ("arrive", "go_on", "made", "stable", "stay", "stay_free", "stay_support", "hand_off_r", "whole")) and not x["reposition"]["stuck"]
    r = lambda change: row(fault(rec, change))
    move = lambda t, d: lambda q: q["state_obj_pos"].__setitem__((slice(t, None), 0, 0), q["state_obj_pos"][t:, 0, 0] + d)
    assert r(move(129 + 41, 0.002))["stay"] is True                 # 参照就是 r+41：在它那一步或之前动的不算
    assert r(move(129 + 42, 0.0011))["stay"] is False and r(move(129 + 60, 0.0011))["stay"] is False and r(move(129 + 61, 0.0011))["stay"] is True and r(move(129 + 50, 0.0009))["stay"] is True
    assert r(put("pred5", 129 + 60 - 1, False))["stay"] is False and r(put("pred5", 129 + 41 - 1, False))["stay"] is False and r(put("pred5", 129 + 40 - 1, False))["stay"] is True
    x = r(put("contact_mask", (129 + 50, 0), 1))
    assert x["stay"] is True and x["stay_free"] is False and r(put("contact_mask", (129 + 50, COL["wooden_cabinet_1_base"]), 0))["stay_support"] is False
    # 接续：等待里碰外物、说话那步手没碰着、触发那步没碰着；说完以后第一步才碰外物不算在等待里
    table = COL["table"]
    assert not r(put("contact_mask", (50, table), 1))["go_on"] and not r(put("contact_mask", (99, slice(0, 3)), 0))["go_on"] and not r(put("contact_mask", (19, slice(0, 3)), 0))["go_on"]
    assert r(put("contact_mask", (100, table), 1))["go_on"] and r(put("contact_mask", (60, slice(0, 3)), 0))["go_on"]
    def fell(q):
        q["contact_mask"][109:112, :3] = 0
        q["contact_mask"][110, table] = 1
    assert not r(fell)["go_on"]
    x = r(put("pred9", 128, True))
    assert not x["arrive"] and not x["made"] and r(put("pred9", 127, True))["arrive"]      # 只看 r 那一步
    assert r(put("pred_stove", -1, False))["whole"] is False and r(put("pred5", -1, False))["whole"] is False
    # 等待里的诊断
    x = r(put("contact_mask", (29, 1), 1))
    assert x["at10"] == {"hand": True, "both": False} and x["at_end"] == {"hand": True, "both": True} and not x["table"]
    assert r(put("contact_mask", (99, table), 1))["table"] and not r(put("contact_mask", (100, table), 1))["table"] and not r(put("contact_mask", (19, table), 1))["table"]


def test_blocked_and_missed_rows():
    low = lambda *bad: SC(up=lambda t: 0.0 if t < 20 else 0.01 if t - 20 in bad else 0.05)
    x = ps.row_of(syn.play(low(5))[1])
    assert (x["window"], x["block"]["k"], x["block"]["both"], x["block"]["touched"], x["at10"]["both"], x["at_end"], x["made"], x["whole"]) == ("first", 10, True, False, True, None, False, False)
    x = ps.row_of(syn.play(low(*range(30, 40)))[1])
    assert (x["window"], x["block"]["k"], x["wait_steps"], x["at_end"]) == ("middle", 39, 39, None)
    x = ps.row_of(syn.play(low(80))[1])
    assert (x["window"], x["block"]["k"], x["said"], x["at_end"]["both"]) == ("last", 80, None, True)
    x = ps.row_of(syn.play(syn.Script(grip=lambda t: -1.0))[1])
    assert (x["f"], x["steps"], x["finish"], x["made"], x["whole"]) == (None, 300, "handback:not_picked", False, False)


def test_self_check_catches_each_single_fault():
    rec = good()
    assert ps.self_check(rec) == []
    n = int((rec["phase"] >= 0).sum())
    meta = lambda **kw: lambda r: r["meta"].update(kw)
    faults = (put("count", 125, 0), put("sampled", 105, True), put("sampled", 100, False), put("sampled", 50, True), put("instr", 110, 0), put("instr", 50, 0), put("stage", 99, 1), put("hold", 99, 0), put("hold", 150, 1), put("hold", -1, 0), put("phase", 189 + n - 1, -1), put("phase", 110, 0),
              put("pred5", 125, False), put("pred5", 118, True), put("pred_stove", 189 + n + 3, False), put("state_obj_pos", (16, 0, 2), 2.0), put("state_obj_pos", (25, 0, 2), 0.9), put("state_gripper_qpos", (28, 0), -0.004), put("state_eef_pos", (40, 0), 0.7), put("action_cmd", (25, 6), -1.0),
              put("action_cmd", (140, 6), 1.0), put("action_cmd", (50, 0), 0.01), put("action_policy", (3, 0), np.nan), put("action_policy", (50, 0), 0.0), meta(f=21), meta(finish="handback:timeout"), meta(steps=len(rec["action_cmd"]) - 1), meta(start_checks=[]), meta(carrier_text="别的"), meta(wait=79),
              lambda r: r["meta"]["samples"][-1].update(hist="0"), lambda r: r["meta"]["samples"].pop(), lambda r: r["meta"]["marks"].pop(), lambda r: r["meta"]["marks"][0].update(step=31), lambda r: r["meta"]["start_checks"][0]["phase_steps"].update(lift=99))
    assert not [i for i, f in enumerate(faults) if not ps.self_check(fault(rec, f))]


def test_comparisons_catch_each_single_fault():
    _, a, _ = syn.play(SC(), seed=4)
    _, b, _ = syn.play(SC(), seed=4)
    n, d = ps.whole_diff(a, b)
    assert not d and n == a["meta"]["steps"]
    faults = (put("action_cmd", (-1, 0), 9.0), put("state_obj_pos", (-1, 0, 0), 9.0), put("contact_mask", (-1, 5), 1), put("hold", 40, 0), put("pred9", 7, True), lambda r: r["meta"]["samples"][-1].update(noise="0"), lambda r: r["meta"]["marks"][0].update(step=1), lambda r: r["meta"].update(finish="x"))
    assert not [i for i, f in enumerate(faults) if not ps.whole_diff(fault(a, f), b)[1]]
    # 与 B2 比：旧记录的段是 0 / 1 / 2，报完成以后不比
    _, a, _ = syn.play(SC(), wait=20, then=[], tail=20, seed=4)
    old = fault(a, lambda r: r.update(stage=np.where(r["hold"] == 1, 1, np.where(r["stage"] == 1, 2, 0)).astype(np.int8)))
    old["meta"].update(r=129)
    old["state_eef_pos"][131:] += 1
    assert ps.against_b2(a, old) == (129, [])
    faults = (put("state_eef_pos", (129, 0), 9.0), put("action_cmd", (128, 0), 9.0), put("stage", 30, 2), put("count", 125, 0), put("contact_mask", (20, 7), 1), lambda r: r["meta"].update(r=130), lambda r: r["meta"].update(f=19), lambda r: r["meta"]["samples"][3].update(noise="0"))
    assert not [i for i, f in enumerate(faults) if not ps.against_b2(a, fault(old, f))[1]]


def rows_with(made=lambda c, w, k, e: True, stay=lambda k, e: True, **kw):
    out = []
    for c, w, k in pd.CELLS:
        for e in range(200):
            ok = made(c, w, k, e)
            x = {"carrier": c, "wait": w, "target": k, "episode": e, "f": 50, "made": ok, "r": 100, "stay": stay(k, e), "whole": ok if w == 80 else None}
            out.append(x | {n: f(c, w, k, e) for n, f in kw.items()})
    return out


def test_gate_and_predictions_edges():
    g = pr.gate(rows_with(lambda c, w, k, e: e < 150 or k != 5))
    assert g["main"] == 150 and g["passed"] and not pr.gate(rows_with(lambda c, w, k, e: e < 149 or k != 5))["passed"]
    assert pr.gate(rows_with(stay=lambda k, e: e < 190))["passed"] and not pr.gate(rows_with(stay=lambda k, e: e < 189 or k != 9))["passed"]
    g = pr.gate(rows_with(r=lambda c, w, k, e: None if k == 1 else 100))
    assert not g["passed"] and not g["cells"]["1"]["judged"]
    P = lambda *a, **kw: {n: v for n, _, _, v in pr.predictions(rows_with(*a, **kw))}
    p = P()
    assert [p[k] for k in ("Claude 1", "Claude 2", "Claude 3", "Claude 4", "Claude 5", "Astra 1", "Astra 2", "Astra 3", "Astra 4")] == ["成立"] * 5 + ["不成立", "成立", "不成立", "成立"]      # 差恰好是 0：在 −6～0 里，但不是负的；主数 200 超过 180
    late = lambda n: P(lambda c, w, k, e: w != 200 or e >= n)
    assert late(12)["Claude 2"] == "成立" and late(13)["Claude 2"] == "不成立" and late(1)["Astra 3"] == "成立"
    assert P(lambda c, w, k, e: e < 180)["Astra 1"] == "成立" and P(lambda c, w, k, e: e < 181)["Astra 1"] == "不成立" and P(lambda c, w, k, e: e < 154)["Astra 1"] == "不成立"
    assert P(stay=lambda k, e: e < 194)["Claude 3"] == "成立" and P(stay=lambda k, e: e < 193)["Claude 3"] == "不成立" and P(stay=lambda k, e: e < 180)["Astra 2"] == "成立"
    p = P(r=lambda c, w, k, e: None if k == 9 else 100)
    assert (p["Claude 3"], p["Astra 2"]) == ("不可判", "不可判")
    n = lambda m: P(f=lambda c, w, k, e: 50 if c != "new" or e < m else None)
    assert n(180)["Claude 4"] == "成立" and n(179)["Claude 4"] == "不成立" and n(150)["Astra 4"] == "成立" and n(149)["Astra 4"] == "不成立"


@pytest.fixture
def fake(script, tmp_path, monkeypatch):
    """六个编号的假正式批，写在临时目录里。"""
    info = {"git_commit": "0" * 40, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "batch": "wait"}
    monkeypatch.setattr(pd, "N", 6)
    monkeypatch.setattr(script, "BASE", tmp_path)
    monkeypatch.setattr(script.batch, "need_clean", lambda: None)
    monkeypatch.setattr(script.batch, "head", lambda: "1" * 40)
    (tmp_path / "wait/steps").mkdir(parents=True)

    def write(rec):
        np.savez(tmp_path / "wait" / rec["meta"]["file"], **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **info), ensure_ascii=False)))
    recs = {t["file"]: syn.fake_record(t) for t in pd.tasks("wait")}
    for rec in recs.values():
        write(rec)
    (tmp_path / "wait/plan.json").write_text(json.dumps({"tasks": pd.tasks("wait"), "commit": info["git_commit"], "ckpt_sha256": "x", "ema": "y"}))
    (tmp_path / "wait/queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 8}))
    return recs, write


def test_formal_report_runs_on_a_fake_batch(script, fake, tmp_path):
    assert script.verify_wait(1)
    rep, text = json.loads((tmp_path / "wait/report.json").read_text()), (tmp_path / "wait/report.md").read_text()
    assert len(rep["rows"]) == 72 and len(rep["cells"]) == 12 and len(rep["opens"]) == 4 and len(rep["predictions"]) == 9 and rep["passed"] == rep["gate"]["passed"]
    order = [text.index(x) for x in ("## 主数和门槛", "## 三个去向全做成", "## 三个差值", "## 预测", "## 逐格", "## 拿起和等待", "## 整串")]
    assert order == sorted(order)
    with pytest.raises(SystemExit, match="不覆盖"):
        script.verify_wait(1)


def blur(rec, what):
    m = rec["meta"]
    a = next(c["step"] for c in m["commands"][1:] if c["kind"] == "instruct")
    if what == "前缀":
        rec["contact_mask"][3, 5] ^= 1
    elif what == "等待段":
        rec["contact_mask"][a - 1, 6] ^= 1
    elif what == "噪声":
        next(s for s in m["samples"] if s["step"] > a).update(noise="0")
    elif what == "停住":
        rec["action_cmd"][m["f"] + 2, 0] += 1e-6
    elif what == "初态":
        rec["fixture_pos"][0, 0] += 1


@pytest.mark.parametrize("what", ["前缀", "等待段", "噪声", "停住", "初态", "少一个"])
def test_formal_report_stops_before_showing_scores(script, fake, tmp_path, capsys, what):
    recs, write = fake
    rec = copy.deepcopy(next(r for r in recs.values() if r["meta"]["wait"] == 20 and r["meta"]["target"] == 5 and len([c for c in r["meta"]["commands"] if c["kind"] == "instruct"]) == 2))
    blur(rec, what)
    (tmp_path / "wait" / rec["meta"]["file"]).unlink()
    if what != "少一个":
        write(rec)
    assert not script.verify_wait(1)
    said = capsys.readouterr().out
    assert "没有写报表" in said and not any(x in said for x in ("主数", "做成", "Claude")) and not list((tmp_path / "wait").glob("report*"))


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "BASE", tmp_path)
    for name, what in (("b2", "第一关"), ("memory", "第一关"), ("wait", "与 B2 的核对"), ("card", "第二关")):
        with pytest.raises(SystemExit, match=what):
            script.run(name, 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    (tmp_path / "wait").mkdir()
    (tmp_path / "wait/report.json").write_text(json.dumps({"passed": False, "commit": "x"}))
    with pytest.raises(SystemExit, match="第二关还没有过"):            # 主数没过线，第三关不能跑
        script.run("card", 1)
    assert [p.name for p in tmp_path.iterdir()] == ["wait"]


def test_old_exports_are_unchanged():
    import cerebel.runtime
    assert not any(hasattr(cerebel.runtime, n) for n in ("HoldMiddle", "SlotMiddle")) and TEXT[1] == pd.CARRIERS["stove"] and FULL == 2 ** 25 - 1 and SOURCES == (1, 5, 9)
