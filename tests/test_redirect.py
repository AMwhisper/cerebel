"""提起碗后换去向（docs/gen2/redirect.md）：设计原文不变、清单、合成边界例子、记录自洽和前缀核对查得出故意弄错的一处、正式批默认拒绝；
正式批的核对入口在假批次上走完、有一处不对就停而且不露成败。不需要 LIBERO。"""
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import redirect_design as rd
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import redirect_synth as syn

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gen2_redirect", ROOT / "scripts/gen2_redirect.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_design_text_is_untouched():
    head = (ROOT / rd.DESIGN).read_bytes()[:rd.DESIGN_BYTES]
    assert hashlib.sha256(head).hexdigest() == rd.DESIGN_SHA256


def test_task_lists():
    b0, b1, b2 = (rd.tasks(b) for b in ("b0", "b1", "b2"))
    n = lambda g: sum(t["group"] == g for t in b0)
    assert (len(b0), n("old"), n("cut"), n("repeat"), n("off")) == (282, 60, 210, 6, 6)
    assert len(b1) == 150 and len(b2) == 4200 and len(b0) + len(b1) == 432
    assert {t["seed"] for t in b0 if t["group"] == "cut"} == set(range(60000, 60010)) and {t["seed"] for t in b1} == set(range(61000, 61050)) and {t["seed"] for t in b2} == set(range(71000, 71200))
    assert {(t["source"], t["seed"]) for t in b0 if t["group"] == "old"} == {(s, 1000 * s + i) for s in (1, 5, 9) for i in range(20)}
    assert all(t["scene"] == (t["source"] if t["group"] == "old" else 1) and t["start"] == t["episode"] % 50 for t in b0 + b1 + b2)
    assert {t["start"] for t in b1} == set(range(50)) and all(t["record"] == (t["group"] != "off") for t in b0)
    assert len({t["file"] for t in b0}) == 282 and len(rd.BRANCHES) == 7
    assert [rd.target(5, b) for b in rd.BRANCHES] == [5, 1, 5, 9, 1, 5, 9]


def test_boundary_examples():
    assert not [(n, t) for n, ok, t in syn.items() if not ok]


def test_report_examples():
    assert not [(n, t) for n, ok, t in syn.report_items() if not ok]


def test_report_module_needs_only_numpy():
    code = "import sys, cerebel.evaluation.redirect_report; print([m for m in ('torch', 'scipy', 'libero', 'robosuite', 'mujoco', 'h5py', 'cerebel.data', 'cerebel.envs', 'cerebel.runtime') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


@pytest.fixture
def fake(script, tmp_path, monkeypatch):
    """两个开头的假正式批，写在临时目录里。"""
    info = {"git_commit": "0" * 40, "git_dirty": False, "ckpt_sha256": "x", "ema": "y"}
    monkeypatch.setattr(rd, "FORMAL_N", 2)
    monkeypatch.setattr(script, "BASE", tmp_path)
    monkeypatch.setattr(script.batch, "need_clean", lambda: None)
    monkeypatch.setattr(script.batch, "head", lambda: "1" * 40)
    (tmp_path / "b2/steps").mkdir(parents=True)

    def write(rec):
        np.savez_compressed(tmp_path / "b2" / rec["meta"]["file"], **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **info), ensure_ascii=False)))
    recs = {rec["meta"]["file"]: rec for i in range(2) for _, rec in syn.fake_records(i)}
    for rec in recs.values():
        write(rec)
    (tmp_path / "b2/plan.json").write_text(json.dumps({"tasks": rd.tasks("b2"), "commit": info["git_commit"], "ckpt_sha256": "x", "ema": "y"}))
    (tmp_path / "b2/queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 8}))
    return recs, write


def test_formal_report_runs_on_a_fake_batch(script, fake, tmp_path):
    assert script.verify_b2(1)
    rep = json.loads((tmp_path / "b2/report.json").read_text())
    text = (tmp_path / "b2/report.md").read_text()
    assert rep["passed"] and len(rep["rows"]) == 42 and len(rep["cells"]) == 21 and len(rep["pairs"]) == 18 and [p[0] for p in rep["predictions"]] == ["Claude 2", "Claude 3", "Claude 4", "Claude 5", "Astra 1", "Astra 2", "Astra 3"]
    order = [text.index(x) for x in ("## 主数", "## 四个差值", "## 预测", "## 逐格", "## 单一来源", "## 诊断", "**事后加的**")]
    assert order == sorted(order)                                   # 主数、差值、预测在前，诊断在后
    with pytest.raises(SystemExit, match="不覆盖"):
        script.verify_b2(1)


@pytest.mark.parametrize("what", ["接触", "噪声", "少一个", "窗口"])
def test_formal_report_stops_before_showing_scores(script, fake, tmp_path, capsys, what):
    recs, write = fake
    rec = copy.deepcopy(next(r for r in recs.values() if r["meta"]["f"] and r["meta"]["r"] and r["meta"]["branch"] == "I5"))
    if what == "接触":
        rec["contact_mask"][3, 5] ^= 1
    elif what == "噪声":
        rec["meta"]["samples"][-1]["noise"] = "0"
        rec["meta"]["samples"][[x["step"] > rec["meta"]["second"] for x in rec["meta"]["samples"]].index(True)]["noise"] = "0"
    elif what == "窗口":                                            # 报完成之后少录一步
        T = rec["meta"]["steps"]
        rec = {k: v[:-1] if isinstance(v, np.ndarray) and len(v) in (T, T + 1) else v for k, v in rec.items()}
        rec["meta"]["steps"] = T - 1
    (tmp_path / "b2" / rec["meta"]["file"]).unlink()
    if what != "少一个":
        write(rec)
    assert not script.verify_b2(1)
    said = capsys.readouterr().out
    assert "没有写报表" in said and not any(x in said for x in ("主数", "做成", "Claude")) and not (tmp_path / "b2/report.json").exists() and not (tmp_path / "b2/report.md").exists()


def test_formal_batch_is_refused(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "BASE", tmp_path)
    with pytest.raises(SystemExit, match="没有批准"):
        script.run("b2", 1, False)
    with pytest.raises(SystemExit, match="没有批准"):
        script.worker("b2", 0, 1, False)
    for b, what in (("b0", "映射"), ("b1", "B0")):                 # 前一步没过也拒绝
        with pytest.raises(SystemExit, match=what):
            script.run(b, 1, False)
    assert not list(tmp_path.iterdir())


def fault(rec, change):
    r = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in rec.items()}
    change(r)
    return r


def test_self_check_catches_each_single_fault():
    _, rec = syn.play(5, "H9", syn.Script(preds={9: lambda t: t >= 80}))
    assert rs.self_check(rec) == [] and (rec["meta"]["f"], rec["meta"]["second"], rec["meta"]["r"]) == (20, 40, 89)
    put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)
    slipped = [i for i, change in enumerate((put("count", 85, 0), put("sampled", 30, True), put("sampled", 40, False), put("instr", 45, 0), put("stage", 39, 2), put("pred9", 84, False), put("pred9", 78, True), put("state_obj_pos", (16, 0, 2), 2.0),
                   put("state_eef_pos", (40, 0), 0.7), put("action_cmd", (25, 6), -1.0), put("action_policy", (3, 0), np.nan), lambda r: r["meta"].update(f=21), lambda r: r["meta"].update(second=41), lambda r: r["meta"].update(r=88),
                   lambda r: r["meta"].update(dropped=3), lambda r: r["meta"]["samples"][-1].update(hist="0"), lambda r: r["meta"].update(start_checks=[{}]), lambda r: r["meta"].update(end="timeout"))) if not rs.self_check(fault(rec, change))]
    assert not slipped


def test_prefix_checks_catch_each_single_fault(script):
    recs = {f"cut/{s}_{b}_ep000.npz": syn.play(s, b, syn.Script(), seed=3, cut=8)[1] for s in rd.SOURCES for b in rd.BRANCHES}
    for r in recs.values():
        r.update(gripper_action_start=np.zeros(2), fixture_names=np.array(["a"]), fixture_pos=np.zeros((1, 3)), fixture_quat=np.zeros((1, 4)))
    items, bad = script.prefix_checks(recs, 1, "cut")
    assert not bad and all(ok for _, ok, _ in items), bad
    def broken(name, change):
        items, bad = script.prefix_checks({**recs, name: fault(recs[name], change)}, 1, "cut")
        return bad and not all(ok for _, ok, _ in items)
    put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)
    assert broken("cut/5_I9_ep000.npz", put("state_eef_pos", (20, 1), 9.0))          # s_f
    assert broken("cut/5_I9_ep000.npz", put("action_cmd", (19, 0), 9.0))             # a_f
    assert broken("cut/5_I9_ep000.npz", put("contact_mask", (5, 7), 1))
    assert broken("cut/5_I9_ep000.npz", put("pred9", 7, True))
    assert not broken("cut/5_I9_ep000.npz", put("state_eef_pos", (21, 1), 9.0))      # f 之后本来就不要求相同
    assert broken("cut/5_H9_ep000.npz", put("state_eef_pos", (40, 1), 9.0))          # H 要比到 f+20
    assert not broken("cut/5_H9_ep000.npz", put("state_eef_pos", (41, 1), 9.0))
    assert broken("cut/9_H1_ep000.npz", put("fixture_pos", (0, 0), 1.0)) and broken("cut/9_H1_ep000.npz", put("flat", (0, 0), 1.0))
    assert broken("cut/1_H5_ep000.npz", lambda r: r["meta"]["samples"][-1].update(noise="0")) and broken("cut/1_I5_ep000.npz", lambda r: r["meta"]["samples"][0].update(hist="0"))
    assert broken("cut/1_O_ep000.npz", lambda r: r["meta"]["samples"][-1].update(noise=recs["cut/1_I1_ep000.npz"]["meta"]["samples"][-1]["noise"]))      # O 的随机流不应重设
    assert broken("cut/1_I5_ep000.npz", lambda r: r["meta"].update(dropped=0))
    _, none = syn.play(1, "O", syn.Script(grip=lambda t: -1.0))                      # 某个来源一次都没触发：不放行
    recs2 = {**recs, **{f"cut/1_{b}_ep000.npz": {**syn.play(1, b, syn.Script(grip=lambda t: -1.0), seed=3, cut=8)[1], **{k: recs["cut/1_O_ep000.npz"][k] for k in ("gripper_action_start", "fixture_names", "fixture_pos", "fixture_quat")}} for b in rd.BRANCHES}}
    items, _ = script.prefix_checks(recs2, 1, "cut")
    assert none["meta"]["f"] is None and not all(ok for _, ok, _ in items)
