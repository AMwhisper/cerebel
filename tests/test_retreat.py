"""放完先抬手，再移位（docs/gen2/retreat.md）：设计原文不变、清单、合成检查；核对查得出故意弄错的一处；丢在移位、没退开、判据、预测的边界；
正式批的核对入口在假批次上走完、有一处不对就停而且不露成败；没过前一步就拒绝。不需要 LIBERO。"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import retreat as rr
from cerebel.evaluation import retreat_design as rd
from cerebel.evaluation import retreat_report as rp
from cerebel.evaluation import retreat_stats as rt
from cerebel.evaluation import retreat_synth as syn
from cerebel.evaluation.redirect_synth import COL
from cerebel.runtime import Repositioner
from cerebel.runtime import middle as mid
from cerebel.runtime import pickwait as pw

ROOT = Path(__file__).resolve().parents[1]
S, FAR = syn.S, syn.far(1.3)                                        # 起始区域比手高：移位四相里抬升、平移、转向都有


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gen2_retreat", ROOT / "scripts/gen2_retreat.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_design_text_is_untouched():
    assert hashlib.sha256((ROOT / rd.DESIGN).read_bytes()[:rd.DESIGN_BYTES]).hexdigest() == rd.DESIGN_SHA256


def test_task_lists():
    old, main = rd.tasks("old"), rd.tasks("main")
    assert (len(old), len(main), len({t["file"] for t in main})) == (30, 1800, 1800)
    n = {(w, k): sorted(t["episode"] for t in main if (t["way"], t["target"]) == (w, k)) for w in rd.WAYS for k in (5, 1, 9)}
    assert n["as_is", 5] == n["retreat", 5] == list(range(400)) and n["wait", 5] == list(range(200)) and all(n[w, k] == list(range(200)) for w in ("as_is", "retreat") for k in (1, 9)) and not n["wait", 1] and not n["wait", 9]
    assert all(t["seed"] == 97000 + t["episode"] and t["start"] == t["episode"] % 50 and (t["carrier"], t["wait"], t["then"], t["tail"]) == ("stove", 80, ["turn on the stove"], 20) for t in main)
    assert {t["seed"] for t in old} == set(range(96000, 96010)) and {t["way"] for t in old} == {"as_is"}
    from cerebel.evaluation import pickwait_design as pd
    wait = {t["file"]: t for t in pd.tasks("wait")}                 # C 的清单里同样的回合：除了文件名和支，各项都一样
    assert all({k: v for k, v in t.items() if k not in ("file", "way")} == {k: v for k, v in wait[rd.old_file(t)].items() if k != "file"} for t in old)


def test_two_copies_of_the_rule_agree():
    """离线重算不导入 runtime，常数各写一份。"""
    p = Repositioner().params()
    assert (p["max_speed"], p["max_rot"], p["pos_tol"], p["ang_tol"], p["max_phase_steps"]) == (rt.SPEED, rt.TURN, rt.POS_TOL, rt.ANG_TOL, rt.PHASE_MAX)
    assert (mid.REGION_K, mid.REGION_MIN, pw.REST) == (rt.REGION_K, rt.REGION_MIN, 60) and (rd.INSERT, rd.RISE, rd.NEED) == (20, 0.06, 0.05)
    assert issubclass(rr.RetreatMiddle, pw.HoldMiddle) and not hasattr(pw, "RetreatMiddle")


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 11 and not [(n, t) for n, ok, t in res if not ok]


def fault(rec, change):
    r = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in rec.items()}
    change(r)
    return r


put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)


def good(way="retreat", **kw):
    """f = 20，第 100 步说去向，第 120 步起碗在柜顶，r = 129 放手，s = 189；插到 209，再移位。"""
    _, rec, _ = syn.play(base.Script(preds=syn.OK5), way, FAR, **kw)
    rec["contact_mask"][128:, :3] = 0
    rec["contact_mask"][128:, COL["wooden_cabinet_1_base"]] = 1
    return rec


def test_self_check_catches_each_single_fault():
    rec = good()
    assert rt.self_check(rec, FAR) == []
    n, x = S + 20, rt.replay(rec, FAR)
    m = lambda **kw: lambda r: r["meta"].update(kw)
    faults = (put("away", S, 0), put("away", S + 19, 19), put("away", n, 1), put("hold", S + 3, 0), put("stage", S, 1), put("instr", S + 2, 4), put("phase", S + 5, 1), put("phase", n, 1), put("phase", n + x["move"] - 1, 0), put("sampled", S + 4, True), put("sampled", n + x["move"], False),
              put("action_cmd", (S, 2), 0.9), put("action_cmd", (S + 10, 0), 1e-6), put("action_cmd", (S + 7, 6), 1.0), put("action_cmd", (n, 2), 0.0), put("action_cmd", (n + 4, 0), 0.3), put("action_cmd", (n + 2, 6), 1.0), put("action_cmd", (S - 5, 1), 1e-6),
              put("state_eef_pos", (S, 2), 1.5), put("state_eef_pos", (n, 2), 0.2), put("state_eef_pos", (n + 3, 1), 3.0), put("state_eef_quat", (S + 5,), [0, 0, 1.0, 0]), put("cap_q", (7, 3), 0.1), put("flat", (S, 4), 0.0), put("cap_limit", (3, 0, 0), np.nan),
              put("count", n + x["move"] + 5, 3), put("pred5", 125, False), put("pred_stove", S + 42, False), put("action_policy", (S + 1, 0), 0.0), put("action_policy", (3, 0), np.nan), m(f=21),
              m(inserts=[]), lambda r: r["meta"]["inserts"][0].update(rise=0.05), lambda r: r["meta"]["inserts"][0].update(step=S - 1), m(finish="handback:not_clear"), m(steps=len(rec["action_cmd"]) - 1), m(way="wait"), m(way="as_is"), m(start_checks=[]),
              lambda r: r["meta"]["start_checks"][0].update(step=S + 20), lambda r: r["meta"]["start_checks"][0].update(dist=0.5), lambda r: r["meta"]["start_checks"][0].update(steps=1), lambda r: r["meta"]["start_checks"].append(dict(r["meta"]["start_checks"][0])),
              lambda r: r["meta"]["samples"][-1].update(hist="0"), lambda r: r["meta"]["samples"].pop(), lambda r: r["meta"]["marks"].pop(), lambda r: r["meta"]["marks"][0].update(step=31))
    assert not [i for i, f in enumerate(faults) if not rt.self_check(fault(rec, f), FAR)]


def test_prefix_catches_each_single_fault():
    a, b = good(seed=3), good("as_is", seed=3)
    n, whole, d = rt.against(a, b, FAR)
    assert (n, whole, d) == (S, False, [])
    assert rt.late_noise(a, S)[0] == rt.late_noise(b, S)[0]
    faults = (put("action_cmd", (S - 1, 0), 9.0), put("state_obj_pos", (S, 0, 0), 9.0), put("contact_mask", (S - 1, 5), 1), put("pred9", 7, True), put("cap_q", (S - 1, 0), 1.0), put("cap_limit", (5, 0, 0), 1.0), put("cap_contact_force", 2, 7.0), lambda r: r["meta"].update(z0=0.0),
              lambda r: r["meta"]["samples"][0].update(noise="0"), lambda r: r["meta"]["marks"][0].update(step=31))
    assert not [i for i, f in enumerate(faults) if not rt.against(fault(a, f), b, FAR)[2]]
    late = (put("action_cmd", (S, 0), 9.0), put("state_obj_pos", (S + 1, 0, 0), 9.0), put("contact_mask", (S, 5), 1))      # 停满以后的不比
    assert not [i for i, f in enumerate(late) if rt.against(fault(a, f), b, FAR)[2]]
    never = base.Script(grip=lambda t: -1.0)                        # 没拿起来：整条都比
    a, b = (syn.play(never, w, FAR)[1] for w in ("retreat", "as_is"))
    assert rt.against(a, b, FAR) == (300, True, []) and rt.against(fault(a, put("action_cmd", (299, 0), 9.0)), b, FAR)[2]


def test_rows_edges():
    rec = good()
    x, row = rt.replay(rec, FAR), lambda c=lambda r: None: rt.row_of(fault(rec, c), FAR, syn.Q_STAR)
    n, e = x["move"], x["e"]
    r = row()
    assert (r["s"], r["insert"], r["a"], r["move"], r["e"]) == (S, 20, S + 20, n, S + 20 + n) and r["apply"] and r["here"] and r["lost"] is False and r["brief"] is False and r["whole"] and r["clear"] and not r["stuck"] and rt.why(r) == "做成"
    assert r["insert_info"]["still"] and abs(r["insert_info"]["up"][20] - 6) < 1e-9 and r["insert_info"]["touch"] == 0 and r["level_at"] is not None and r["hit_at"] is None
    down = lambda a, b=None: put("pred5", slice(a - 1, b), False)
    r = row(down(e))                                                # 移位最后一步起不在位：丢在移位
    assert r["lost"] and r["where"] == "rotate" and r["turn"] == e and not r["whole"] and r["stove_lost"] is False
    r = row(down(e + 1))                                            # 晚一步：算丢在开炉子
    assert r["lost"] is False and not r["brief"] and r["stove_lost"] and not r["whole"]
    r = row(down(S + 5, e - 1))                                     # 中间变假，终点又真：短暂变化
    assert r["lost"] is False and r["brief"] and r["whole"] and r["where"] == "插"
    assert row(down(S + 20))["where"] == "插" and row(down(S + 21))["where"] == "lift"
    r = row(down(S))                                                # 停满那一刻就不在位：不适用
    assert r["here"] is False and not r["apply"] and r["lost"] is None and "停满时碗已经不在位" in rt.why(r)
    r = row(put("contact_mask", (S + 19, 0), 1))
    assert (r["touch_insert"], r["touch_move"]) == (1, 0) and not r["insert_info"]["still"]
    level = r["level_at"]
    r = row(put("contact_mask", (level, 0), 1))
    assert (r["touch_insert"], r["touch_move"], r["touch_level"], r["hit_at"], r["who"]) == (0, 1, 1, level, ["finger_l"])
    assert row(put("contact_mask", (S + 9, 0), 1))["insert_info"]["still"] and row(put("pred5", S + 10, False))["insert_info"]["still"] is False and row(put("state_obj_pos", (slice(S + 15, None), 0, 0), 0.5))["insert_info"]["still"] is False
    r = row(lambda q: (put("flat", (slice(S + 25, S + 28), 4), -0.1)(q), put("cap_limit", (S + 26, 0, 1), 30.0)(q), put("cap_limit", (e, 1, 0), 5.0)(q)))
    assert (r["q4"]["went"], r["q4"]["back"], r["q4"]["out_end"], r["q4"]["max"]) == (1, 1, False, -0.1) and r["limits"]["4"]["high"] == [1, 30.0] and r["limits"]["6"]["low"] == [0, 0.0]
    # 没退开：终点是第 20 步；碗还在位就只算整串失败，不在位算丢在插的那段
    gave = syn.play(base.Script(preds={5: base.late(120), 8: base.late(0)}), "retreat", FAR, lid=(S, lambda t: 0.03))[1]
    r = rt.row_of(gave, FAR, syn.Q_STAR)
    assert r["finish"] == rt.GAVE_UP and r["goal_end"] and r["stove_end"] and not r["whole"] and r["apply"] and r["lost"] is False and r["end_seg"] == S + 20 and rt.why(r) == "没退开"
    r = rt.row_of(fault(gave, down(S + 20)), FAR, syn.Q_STAR)
    assert r["lost"] and r["where"] == "插" and "没退开" in rt.why(r)


def rows_with(whole=lambda w, k, e: True, lost=lambda w, k, e: False, gave=lambda k, e: False, apply=lambda k, e: True):
    out = []
    for w, k, n in rd.ARMS:
        for e in range(n):
            g = w == "retreat" and gave(k, e)
            out.append({"way": w, "target": k, "episode": e, "start": e % 50, "seed": 97000 + e, "whole": whole(w, k, e) and not g, "apply": apply(k, e), "lost": lost(w, k, e) if apply(k, e) else None, "finish": rt.GAVE_UP if g else "plan_complete"})
    return out


def test_criteria_and_predictions_edges():
    judge = lambda **kw: (lambda R: (T := rt.tests(R), {n: v for n, _, _, v in rt.predictions(R, T)}))(rows_with(**kw))
    T, p = judge()
    assert not T["one"]["passed"] and T["two"]["passed"] and T["one"]["ci"] == [0, 0] and T["one"]["p_flip"] is None      # 完全一样：第 1 条下界是 0，不过
    assert [p[k] for k in ("Claude 1", "Claude 2", "Claude 3", "Claude 4", "Claude 5", "Astra 1", "Astra 2", "Astra 3", "Astra 4")] == ["不成立", "不成立", "成立", "不成立", "不成立", "不成立", "不成立", "不成立", "成立"]
    base_ = lambda n, m=0: dict(whole=lambda w, k, e: k != 5 or w == "retreat" or e % 50 >= n and (w == "as_is" or e >= m), lost=lambda w, k, e: k == 5 and w != "retreat" and e % 50 < n)
    T, p = judge(**base_(3))                                        # 3 个起点每次都掉：24/400
    assert (T["one"]["win"], T["one"]["lose"], T["lost"]["b"], T["lost"]["a"]) == (24, 0, 24, 0) and T["one"]["passed"] == (T["one"]["ci"][0] > 0) and p["Claude 1"] == p["Astra 1"] == p["Astra 2"] == p["Astra 3"] == p["Claude 5"] == "成立"
    assert (p["Claude 2"] == "成立") == T["one"]["passed"]
    for n, want in ((11, "不成立"), (12, "成立"), (32, "成立"), (33, "不成立")):      # 差在 +3～+8 之间，含两端；12/400 = +3，32/400 = +8
        T, p = judge(whole=lambda w, k, e, n=n: not (k == 5 and w == "as_is" and e * 7 % 400 < n))
        assert (p["Claude 2"], T["one"]["passed"]) == (want, True), n
    assert judge(whole=lambda w, k, e: not (k == 5 and w == "as_is" and e < 8))[1]["Astra 1"] == "成立" and judge(whole=lambda w, k, e: not (k == 5 and w == "as_is" and e < 7))[1]["Astra 1"] == "不成立"
    worse = lambda n: judge(whole=lambda w, k, e: not (k == 9 and w == "retreat" and e < n))
    assert worse(6)[1]["Claude 3"] == "成立" and worse(7)[1]["Claude 3"] == "不成立" and worse(11)[1]["Astra 4"] == "成立" and worse(12)[1]["Astra 4"] == "不成立" and not worse(12)[0]["two"]["passed"]
    g = lambda f: judge(gave=f)[1]["Claude 4"]
    assert g(lambda k, e: k == 5 and e < 8) == g(lambda k, e: k == 5 and e < 1) == "成立" and g(lambda k, e: k == 5 and e < 9) == g(lambda k, e: e < 1) == "不成立"
    drop = lambda a, b: judge(lost=lambda w, k, e: k == 5 and e < {"as_is": a, "retreat": b, "wait": 0}[w])[1]
    assert [drop(*x)["Claude 1"] for x in ((10, 1), (9, 1), (10, 2))] == ["成立", "不成立", "不成立"] and [drop(*x)["Astra 2"] for x in ((4, 3), (3, 3), (9, 4))] == ["成立", "不成立", "不成立"]
    five = lambda n: judge(whole=lambda w, k, e: not (k == 5 and e < {"as_is": 10, "retreat": 0, "wait": 10 - n}[w]))[1]["Claude 5"]
    assert (five(2), five(3), five(-2), five(-3)) == ("成立", "不成立", "成立", "不成立")


def test_contrast_against_a_plain_calculation():
    rng = np.random.default_rng(5)
    W, L, A = rng.random((3, 10, 400)) < 0.8, rng.random((3, 10, 400)) < 0.2, rng.random((10, 400)) < 0.9
    i = {w: n for n, w in enumerate(rd.ORDER)}
    R = rows_with(lambda w, k, e: bool(W[i[w], k, e]), lambda w, k, e: bool(L[i[w], k, e]), apply=lambda k, e: bool(A[k, e]))
    pick = np.random.default_rng(20261231).integers(0, 50, (10_000, 50))
    d = [W[1, k, e] * 1 - W[0, k, e] * 1 for e in range(200) for k in (1, 9)]
    by = np.array(d).reshape(4, 50, 2).sum((0, 2))
    c = rt.contrast(R, "retreat", "as_is", (1, 9), 200, "whole")
    assert c["n"] == 400 and abs(c["diff"] - np.mean(d)) < 1e-12 and np.allclose(c["ci"], np.quantile([by[p].sum() / 400 for p in pick], [0.025, 0.975]))
    c = rt.contrast(R, "retreat", "wait", (5,), 200, "lost")
    keep = [e for e in range(200) if A[5, e]]
    v = {e: int(L[1, 5, e]) - int(L[2, 5, e]) for e in keep}
    tot, cnt = np.array([sum(v[e] for e in keep if e % 50 == s) for s in range(50)]), np.array([sum(e % 50 == s for e in keep) for s in range(50)])
    assert c["n"] == len(keep) and np.allclose(c["ci"], np.quantile([tot[p].sum() / cnt[p].sum() for p in pick], [0.025, 0.975])) and (c["win"], c["lose"]) == (sum(x > 0 for x in v.values()), sum(x < 0 for x in v.values()))


@pytest.fixture(scope="module")
def six():
    """六个编号的假记录，只生成一次。"""
    return {t["file"]: syn.fake_record(t) for t in rd.tasks("main") if t["episode"] < 6}


@pytest.fixture
def fake(script, six, tmp_path, monkeypatch):
    """六个编号的假正式批，写在临时目录里。"""
    info = {"git_commit": "0" * 40, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "batch": "main"}
    arms = tuple((w, k, 6) for w, k, _ in rd.ARMS)
    for m in (rd, rp):
        monkeypatch.setattr(m, "ARMS", arms)
    for m in (rt, rp):
        monkeypatch.setattr(m, "FULL_N", 6)
        monkeypatch.setattr(m, "HALF_N", 6)
    monkeypatch.setattr(rt, "STARTS", 6)
    monkeypatch.setattr(script, "BASE", tmp_path)
    monkeypatch.setattr(script, "region", lambda: base.FAR["turn on the stove"])
    monkeypatch.setattr(script, "clearance", lambda rows, n: [r.update(clear_level=r["level_at"] and (1.0, 2.0), clear_hit=r["hit_at"] and (-1.0, 0.5)) for r in rows])
    monkeypatch.setattr(script.batch, "need_clean", lambda: None)
    monkeypatch.setattr(script.batch, "head", lambda: "1" * 40)
    (tmp_path / "main/steps").mkdir(parents=True)

    def write(rec):
        np.savez(tmp_path / "main" / rec["meta"]["file"], **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **info), ensure_ascii=False)))
    for rec in six.values():
        write(rec)
    (tmp_path / "main/plan.json").write_text(json.dumps({"tasks": rd.tasks("main"), "commit": info["git_commit"], "ckpt_sha256": "x", "ema": "y"}))
    (tmp_path / "main/queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 8}))
    return six, write


def test_formal_report_runs_on_a_fake_batch(script, fake, tmp_path):
    assert script.verify_main(1)
    rep, text = json.loads((tmp_path / "main/report.json").read_text()), (tmp_path / "main/report.md").read_text()
    assert len(rep["rows"]) == 42 and len(rep["cells"]) == 7 and len(rep["predictions"]) == 9 and rep["passed"] == (rep["tests"]["one"]["passed"] and rep["tests"]["two"]["passed"])
    order = [text.index(x) for x in ("## 两条判据", "## 是不是抬手的功劳", "## 预测", "## 按设计第 8 节", "## 逐支", "## 插的 20 步", "## 开始平移之前", "## 关节", "## 结局不同的")]
    assert order == sorted(order)
    with pytest.raises(SystemExit, match="不覆盖"):
        script.verify_main(1)


def blur(rec, what):
    s = next(y["step"] for y in rec["meta"]["marks"] if y["kind"] == "ready")
    if what == "前缀":
        rec["contact_mask"][s - 1, 5] ^= 1
    elif what == "手臂前缀":
        rec["cap_limit"][3, 0, 0] = 1
    elif what == "插的命令":
        rec["action_cmd"][s + 4, 1] += 1e-6
    elif what == "移位的命令":
        rec["action_cmd"][s + 23, 1] += 1e-6
    elif what == "噪声":
        next(x for x in rec["meta"]["samples"] if x["step"] > s).update(noise="0")


@pytest.mark.parametrize("what", ["前缀", "手臂前缀", "插的命令", "移位的命令", "噪声", "少一个"])
def test_formal_report_stops_before_showing_scores(script, fake, tmp_path, capsys, what):
    recs, write = fake
    rec = copy.deepcopy(next(r for r in recs.values() if r["meta"]["way"] == "retreat" and r["meta"]["inserts"] and r["meta"]["finish"] == "plan_complete"))
    blur(rec, what)
    (tmp_path / "main" / rec["meta"]["file"]).unlink()
    if what != "少一个":
        write(rec)
    assert not script.verify_main(1)
    said = capsys.readouterr().out
    assert "没有写报表" in said and not any(x in said for x in ("判据", "做成", "Claude", "丢在")) and not list((tmp_path / "main").glob("report*"))


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "BASE", tmp_path)
    for name in ("old", "main"):
        with pytest.raises(SystemExit, match="合成检查还没有过"):
            script.run(name, 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: c == "x")
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    with pytest.raises(SystemExit, match="与 C 旧记录的核对还没有过"):
        script.run("main", 1)
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "y"}))
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("old", 1)
    assert [p.name for p in tmp_path.iterdir()] == ["synth"]
