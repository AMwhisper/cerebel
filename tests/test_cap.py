"""移位时给"保持朝向"的力气封顶（docs/gen2/reposition_cap.md）：设计原文不变、清单、合成检查；核对查得出故意弄错的一处；首批和正式批的核对入口在假批次上走完、
有一处不对就停而且不露成败；没过前一步、没选出候选、换了提交都拒绝。不需要 LIBERO。"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import cap_design as cd
from cerebel.evaluation import cap_stats as cs
from cerebel.evaluation import cap_synth as syn
from cerebel.evaluation import handoff_stats as hs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gen2_cap", ROOT / "scripts/gen2_cap.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_design_text_is_untouched():
    assert hashlib.sha256((ROOT / cd.DESIGN).read_bytes()[:cd.DESIGN_BYTES]).hexdigest() == cd.DESIGN_SHA256


def test_task_lists():
    from cerebel.evaluation.handoff_design import CHAINS
    f = cd.tasks("formal", chosen="cap3")
    assert [len(cd.tasks("same")), len(cd.tasks("probe")), len(cd.tasks("first", range(167))), len(f)] == [4, 18, 334, 1300]
    assert (cd.TEXTS[4], cd.TEXTS[8]) == CHAINS["D"] and {t["way"] for t in f} == {"as_is", "cap3"} and len({t["file"] for t in f}) == 1300
    seeds = {k: {t["seed"] for t in f if t["first"] == k} for k in (4, *cd.OTHERS)}
    assert seeds[4] == set(range(91000, 91200)) and all(seeds[k] == set(range(92000 + 100 * k, 92050 + 100 * k)) for k in cd.OTHERS) and all(t["start"] == t["episode"] % 50 for t in f)
    assert all(t["seed"] == 54000 + t["episode"] for t in cd.tasks("first", range(167)) + cd.tasks("same")) and all(t["seed"] < 11000 for t in cd.tasks("probe"))
    with pytest.raises(AssertionError):
        cd.tasks("formal", chosen=None)


def test_synthetic_checks():
    assert not [(n, t) for n, ok, t in syn.items() if not ok]


def fault(rec, change):
    r = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in rec.items()}
    change(r)
    return r


put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)
SC = syn.Script(one=30, two=200, bend=lambda t: 0.06 * (t > 39), drag=lambda t: 0.0)


def test_checks_catch_each_single_fault():
    R = {w: syn.play(SC, w, seed=5) for w in cd.WAYS}
    assert all(cs.self_check(r, syn.REGION) == [] for r in R.values())
    a, b = R["cap3"], R["as_is"]
    r = a["meta"]["r"]
    moving = np.flatnonzero(np.isin(a["phase"], cd.CAPPED_PHASES))
    late = int(np.flatnonzero(cs.replay(a, syn.REGION, "cap3")["changed"])[0]) + r
    meta = lambda **kw: lambda x: x["meta"].update(kw)
    faults = (put("action_cmd", (late, 4), a["action_cmd"][late, 4] + 1e-6), put("action_cmd", (moving[0], 0), 0.5), put("action_cmd", (r, 6), 1.0), put("phase", moving[-1], 3), put("actor", r, 0), put("segment", r - 1, 1), put("state_eef_pos", (late, 1), 0.5), put("state_eef_quat", (late, 1), 0.5), put("pred", r - 3, False),
              put("pred2", -2, False), put("action_policy", (3, 0), np.nan), meta(r=r + 1), meta(way="as_is"), meta(way="release"), meta(success=not a["meta"]["success"]), lambda x: x["meta"]["start_checks"][0].update(dist_after=0.1), lambda x: x["meta"]["start_checks"][0]["phase_steps"].update(lower=99))
    assert not [i for i, f in enumerate(faults) if not cs.self_check(fault(a, f), syn.REGION)]
    q = R["release"]
    t = int(np.flatnonzero(np.isin(q["phase"], cd.CAPPED_PHASES))[2])
    assert cs.self_check(fault(q, put("cap_goal_ori", t, np.eye(3))), syn.REGION)      # 松开时控制器的目标没有贴着手
    g = cs.against(a, b, syn.REGION)
    assert g == {"n": late, "whole": False, "diff": []}
    faults = (put("state_eef_pos", (late, 0), 9.0), put("action_cmd", (late - 1, 0), 9.0), put("contact_mask", (3, 0), 1), put("pred2", late - 1, True), meta(seed=1), put("action_cmd", late, b["action_cmd"][late]))
    assert not [i for i, f in enumerate(faults) if not cs.against(fault(a, f), b, syn.REGION)["diff"]]
    assert not cs.against(fault(a, put("state_eef_pos", (late + 1, 0), a["state_eef_pos"][late + 1, 0] + 1e-9)), b, syn.REGION)["diff"]      # 改动之后本来就不要求相同
    calm = syn.Script(one=30, two=200)
    x, y = (syn.play(calm, w, seed=5) for w in ("cap3", "as_is"))
    assert cs.against(x, y, syn.REGION) == {"n": y["meta"]["steps"], "whole": True, "diff": []} and cs.against(fault(x, put("state_eef_pos", (-1, 0), 9.0)), y, syn.REGION)["diff"] and cs.against(fault(x, meta(finish="x")), y, syn.REGION)["diff"]


def test_rows():
    a = cs.basic(syn.play(SC, "cap3", seed=5), syn.REGION)
    b = cs.basic(syn.play(SC, "as_is", seed=5), syn.REGION)
    assert a["handed"] and a["moved"] and a["changed"] > 0 and b["changed"] == 0 and b["over"] > 0 and not a["broke"]
    rec = syn.play(SC, "as_is", seed=5)
    r = rec["meta"]["r"]
    assert cs.basic(fault(rec, lambda x: x["pred"].__setitem__(slice(r, r + 200), False)), syn.REGION)["broke"]
    x = cs.basic(syn.play(syn.Script(one=30, two=None, drag=lambda t: 0.045 * (t > 39)), "as_is", seed=5), syn.REGION)
    assert x["stuck"] and not x["arrived"] and not x["success"] and x["n"] > 60
    x = cs.basic(syn.play(syn.Script(one=None), "as_is"), syn.REGION)
    assert (x["handed"], x["arrived"], x["stuck"], x["success"]) == (False, None, False, False)
    assert np.isclose(cs.turn_of(np.eye(3), np.diag([1.0, -1, -1])), np.pi)


def test_predictions():
    rows = [{"way": w, "episode": e, "arrived": True, "success": True, "turn_out": 0} for w in cd.CANDIDATES for e in range(167)]
    P = lambda saved, broken, turn=0: {n: v for n, _, _, v in cs.predictions([dict(r, turn_out=turn if r["episode"] == 0 else 0) for r in rows], {w: {"saved": list(range(saved)), "broken": list(range(broken))} for w in cd.CANDIDATES})}
    p = P(13, 1)
    assert list(p) == ["Claude 1", "Claude 2", "Claude 3", "Claude 4", "Claude 5", "Astra 1", "Astra 2", "Astra 3"] and [p[k] for k in ("Claude 1", "Claude 2", "Claude 3", "Astra 1", "Claude 4", "Astra 3")] == ["成立"] * 4 + ["不可判"] * 2
    assert P(12, 2)["Claude 1"] == P(12, 2)["Claude 2"] == "不成立" and P(12, 2)["Astra 1"] == "成立" and P(9, 0)["Astra 1"] == P(10, 4)["Astra 1"] == "不成立" and P(13, 0, turn=1)["Claude 3"] == "不成立"
    T = lambda d, o, dp=True, op=True: {"D": {"win": d, "lose": 0, "n": 200, "passed": dp}, "others": {"win": 0, "lose": o, "n": 450, "passed": op}}
    pick = {w: {"saved": [], "broken": []} for w in cd.CANDIDATES}
    jam = lambda two, rest: [{"way": "as_is", "first": 2, "stuck": True}] * two + [{"way": "as_is", "first": 0, "stuck": True}] * rest
    F = lambda t, j: {n: v for n, _, _, v in cs.predictions(rows, pick, j, t)}
    assert [F(T(n, 0), jam(1, 0))["Claude 4"] for n in (7, 8, 24, 25)] == ["不成立", "成立", "成立", "不成立"] and F(T(10, 0, dp=False), jam(1, 0))["Claude 4"] == "不成立"
    assert [F(T(8, 0), j)["Claude 5"] for j in (jam(2, 2), jam(1, 2), [])] == ["成立", "不成立", "不可判"] and F(T(8, 0, op=False), [])["Claude 5"] == "不成立"
    assert [F(T(1, n), [])["Astra 3"] for n in (13, 14)] == ["成立", "不成立"] and F(T(0, 0), [])["Astra 2"] == "不成立" and F(T(1, 0), [])["Astra 2"] == "成立"


@pytest.fixture
def fake(script, tmp_path, monkeypatch):
    """每条链 4 个编号的假正式批，写在临时目录里。"""
    info = {"git_commit": "0" * 40, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "batch": "formal"}
    monkeypatch.setattr(cd, "FORMAL_D", 100)
    monkeypatch.setattr(script, "BASE", tmp_path)
    monkeypatch.setattr(script, "region", lambda: syn.REGION)
    monkeypatch.setattr(script.batch, "need_clean", lambda: None)
    monkeypatch.setattr(script.batch, "head", lambda: "1" * 40)
    keep = [t for t in cd.tasks("formal", chosen="cap3") if t["episode"] % 50 < 3]
    monkeypatch.setattr(script, "tasks", lambda name: keep)
    (tmp_path / "formal/formal").mkdir(parents=True)
    (tmp_path / "first").mkdir()
    rows = [{"way": w, "episode": e, "arrived": True, "success": True, "turn_out": 0} for w in cd.CANDIDATES for e in range(3)]
    (tmp_path / "first/plan.json").write_text(json.dumps({"commit": info["git_commit"]}))
    (tmp_path / "first/report.json").write_text(json.dumps({"passed": True, "commit": info["git_commit"], "rows": rows, "pick": {"chosen": "cap3", **{w: {"saved": [0], "broken": []} for w in cd.CANDIDATES}}}))

    def write(rec):
        np.savez(tmp_path / "formal" / rec["meta"]["file"], **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **info), ensure_ascii=False)))
    recs = {}
    for t in keep:
        rec = recs[t["file"]] = syn.play(syn.chance(t["first"], t["episode"]), t["way"], task=t)
        rec["cap_limit"][:, 0, 1] = 5.0 * (t["episode"] == 1)
        write(rec)
    (tmp_path / "formal/plan.json").write_text(json.dumps({"tasks": keep, "commit": info["git_commit"], "ckpt_sha256": "x", "ema": "y"}))
    (tmp_path / "formal/queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 8}))
    return recs, write


def test_formal_report_runs_on_a_fake_batch(script, fake, tmp_path):
    assert script.verify_formal(1)
    rep, text = json.loads((tmp_path / "formal/report.json").read_text()), (tmp_path / "formal/report.md").read_text()
    assert rep["passed"] and len(rep["rows"]) == 66 and rep["tests"]["D"]["n"] == 6 and rep["tests"]["others"]["n"] == 27 and len(rep["predictions"]) == 8
    order = [text.index(x) for x in ("## 两条判据", "## 逐链", "## 预测")]
    assert order == sorted(order) and all(f"| #{k} " in text for k in (4, *cd.OTHERS))
    with pytest.raises(SystemExit, match="不覆盖"):
        script.verify_formal(1)


@pytest.mark.parametrize("what", ["前缀", "命令", "起点", "少一个"])
def test_formal_report_stops_before_showing_scores(script, fake, tmp_path, capsys, what):
    recs, write = fake
    rec = copy.deepcopy(next(r for r in recs.values() if r["meta"]["way"] == "cap3" and r["meta"]["r"] and r["meta"]["start_checks"][0]["repositioned"]))
    if what == "前缀":
        rec["contact_mask"][2, 0] ^= 1
    elif what == "命令":
        rec["action_cmd"][rec["meta"]["r"] + 1, 3] += 1e-6
    elif what == "起点":
        rec["meta"]["start_pred"] = [True, False]
    (tmp_path / "formal" / rec["meta"]["file"]).unlink()
    if what != "少一个":
        write(rec)
    assert not script.verify_formal(1)
    said = capsys.readouterr().out
    assert "没有写报表" in said and not any(x in said for x in ("判据", "做成", "Claude", "卡住")) and not list((tmp_path / "formal").glob("report*"))


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "BASE", tmp_path)
    for name in ("same", "probe", "first", "formal"):
        with pytest.raises(SystemExit, match="合成检查还没有过"):
            script.run(name, 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    monkeypatch.setattr(script.batch, "head", lambda: "b")
    for x in ("synth", "same", "probe", "first"):
        (tmp_path / x).mkdir()
        (tmp_path / x / "report.json").write_text(json.dumps({"passed": x != "first", "commit": "a", "pick": {"chosen": None}}))
    (tmp_path / "first/plan.json").write_text(json.dumps({"commit": "a"}))
    with pytest.raises(SystemExit, match="首批还没有过"):              # 两个都不合格：正式批不跑
        script.run("formal", 1)
    (tmp_path / "first/report.json").write_text(json.dumps({"passed": True, "commit": "a", "pick": {"chosen": "cap3"}}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("formal", 1)


def test_light_record_matches_step_keys():
    rec = syn.play(SC, "as_is")
    assert set(hs.STEP_KEYS) | set(hs.CHAIN_KEYS) | set(hs.STATE_KEYS) <= set(rec)
