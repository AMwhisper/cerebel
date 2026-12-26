"""把"放完先抬手"写进「拿起、停住」的流程（docs/gen2/retreat.md"写进流程"一节）：清单、现在采用的配置、合成检查；逐位比较查得出故意弄错的一处；
核对入口在假批次上走完、有一处不对就停在那一条；没过前一步就拒绝。不需要 LIBERO。"""
import copy
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import adopt_design as ad
from cerebel.evaluation import adopt_stats as st
from cerebel.evaluation import adopt_synth as syn
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import retreat_design as rd
from cerebel.evaluation import retreat_synth as rs
from cerebel.evaluation.pickwait_flow import FLOW

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("gen2_adopt", ROOT / "scripts/gen2_adopt.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_task_list():
    T = ad.tasks()
    assert {a: sum(t["arm"] == a for t in T) for a in ad.ARMS} == ad.ARMS and len({t["file"] for t in T}) == len(T) == 105
    cells = lambda arm: {(t["target"], t["episode"], t["seed"]) for t in T if t["arm"] == arm}
    ten = lambda s: {(k, e, s + e) for k in (1, 5, 9) for e in range(10)}
    assert cells("off") == ten(96000) and cells("off_card") < ten(96000) and cells("on_card") == ten(97000) and cells("on") == ten(97000) | {(5, e, 97000 + e) for e in (21, 175, 235)}
    assert all(t["card"] == t["arm"].endswith("_card") and (t["wait"], t["carrier"], t["then"], t["tail"]) == (80, "stove", ["turn on the stove"], 20) for t in T)
    assert {(t["way"], t["episode"]) for t in T if t["arm"] == "entry"} == {(w, e) for w in rd.ORDER for e in (5, 175)} and all(t["way"] == "retreat" for t in T if t["arm"] in st.ON)
    assert T[0]["old"] == "runs/gen2_pickwait/wait/steps/stove_w080_1_ep000.npz" and all(t["old"].startswith({"off": "runs/gen2_pickwait/wait/steps/", "off_card": "runs/gen2_pickwait/card/card/"}.get(t["arm"], "runs/gen2_retreat/main/steps/")) for t in T)


def test_the_flow_is_off_unless_asked():
    import inspect
    assert inspect.signature(pw.run_pickwait).parameters["lift_off"].default is None and inspect.signature(pw.HoldMiddle.__init__).parameters["lift_off"].default is None and set(FLOW) == {"lift_off"}


def test_synthetic_checks():
    if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", ad.BEFORE + "^{commit}"], capture_output=True).returncode:
        pytest.skip(f"这份克隆里没有提交 {ad.BEFORE}，取不到改之前的代码")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        res = syn.items(d)
    assert len(res) == 14 and not [(n, t) for n, ok, t in res if not ok]


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    """每组一对假记录（新的、旧的），应当逐位相同。"""
    mem, sc, out = base.teach(tmp_path_factory.mktemp("sys")), base.Script(preds=syn.OK5), {}
    old_e = rs.play(sc, "retreat", syn.LOW, seed=0)[1]
    old_e["flat"][:, 4] = 0
    for arm, run, task, memory in (("off", syn.OFF, syn.spoken(), None), ("off_card", syn.OFF, syn.card_of(), mem), ("on", syn.ON, syn.spoken(), None), ("on_card", syn.ON, syn.card_of(), mem)):
        out[arm] = syn.play(run, sc, task, memory)[1], old_e if arm in st.ON else syn.play(syn.OFF, sc, task, memory)[1]
    out["entry"] = rs.play(sc, "wait", syn.LOW, seed=0)[1], rs.play(sc, "wait", syn.LOW, seed=0)[1]
    return out


def fault(rec, change):
    r = {k: v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v) for k, v in rec.items()}
    change(r)
    return r


put = lambda k, i, v: lambda r: r[k].__setitem__(i, v)
meta = lambda **kw: lambda r: r["meta"].update(kw)


@pytest.mark.parametrize("arm", list(ad.ARMS))
def test_compare_catches_each_single_fault(pairs, arm):
    new, old = pairs[arm]
    T, cols, keys, d = st.compare(new, old, arm)
    assert d == [] and T == len(new["action_cmd"]) and cols >= 30 and keys >= 20
    faults = [put("action_cmd", (T - 1, 0), new["action_cmd"][T - 1, 0] + 1e-9), put("state_obj_pos", (T, 1, 2), 1e-9), put("state_eef_quat", (0, 0), -0.0), put("contact_mask", (T - 1, 3), 1), put("pred9", 5, True), put("count", T - 1, 7), put("sampled", 3, True), put("fixture_pos", (0, 0), 1e-9),
              meta(steps=T - 1), meta(finish="x"), meta(f=21), meta(z0=0.0), meta(carrier_text="x"), lambda r: r["meta"]["marks"][0].update(step=31), lambda r: r["meta"]["samples"][-1].update(noise="0"), lambda r: r["meta"]["samples"].pop(), lambda r: r["meta"]["start_checks"][0].update(dist=0.5),
              lambda r: r.pop("pred1"), lambda r: r.update(more=np.zeros(T)), meta(more=1), lambda r: r["meta"].pop("f"), lambda r: r.update(action_cmd=r["action_cmd"].astype(np.float32)), lambda r: r.update({k: v[:-1] for k, v in r.items() if k != "meta" and v.ndim and len(v) == T})]
    if arm != "on_card":
        faults += [lambda r: r["meta"]["events"].pop(), lambda r: r["meta"]["trace"].pop()]
    if arm in st.ON:
        faults += [put("lift", 189, 0), put("lift", 209, 1), lambda r: r.pop("lift"), meta(lifts=[]), lambda r: r["meta"]["lifts"][0].update(rise=0.05), lambda r: r["meta"].pop("lift_off")]
    if arm == "entry":
        faults += [put("away", 189, 0), put("cap_limit", (5, 0, 0), 1e-9), put("cap_contact_force", 2, 7.0)]
    assert not [i for i, f in enumerate(faults) if not st.compare(fault(new, f), old, arm)[3]]
    assert st.compare(fault(new, meta(pid=9, seconds=3.0, git_commit="x", batch="y", group="z", file="w", arm="a", old="b")), old, arm)[3] in ([], ["只有一边有的 meta ['batch', 'git_commit', 'pid', 'seconds']"])      # 来源不比（假记录里原来没有这几项）


def test_card_faults(pairs):
    m = dict(pairs["on_card"][0]["meta"], pid=2)
    assert st.card_faults(m, m["memory"], 1) == [] and st.card_faults(m, m["memory"], 2) and st.card_faults(m, {}, 1) and st.card_faults(dict(m, memory_same=False), m["memory"], 1) and st.card_faults(dict(m, issued=m["issued"][1:]), m["memory"], 1)


@pytest.fixture
def fake(script, pairs, tmp_path, monkeypatch):
    """假批次：五组各两个回合，写在临时目录里。"""
    base_dir, sha = tmp_path / "out", pairs["on_card"][0]["meta"]["memory"]
    tasks = [dict(next(t for t in ad.tasks() if t["arm"] == a and t["target"] == 5), file=f"{a}/{i}.npz", old=str(tmp_path / f"old/{a}{i}.npz")) for a in ad.ARMS for i in range(2)]
    monkeypatch.setattr(ad, "tasks", lambda: tasks)
    monkeypatch.setattr(ad, "ARMS", dict.fromkeys(ad.ARMS, 2))
    monkeypatch.setattr(script, "BASE", base_dir)
    monkeypatch.setattr(script, "OLD_SYSTEM", tmp_path / "old_system")
    monkeypatch.setattr(script.batch, "need_clean", lambda: None)
    monkeypatch.setattr(script.batch, "head", lambda: "1" * 40)
    prov = {"git_commit": "0" * 40, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y", "batch": "run", "seconds": 1.0}

    def write(p, rec, **more):
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **prov, **more), ensure_ascii=False)))
    for t in tasks:
        new, old = pairs[t["arm"]]
        drop = ("file", "group", "arm", "old")
        write(base_dir / "run" / t["file"], dict(new, meta={**new["meta"], **t}), pid=5)
        write(Path(t["old"]), dict(old, meta={**old["meta"], **{k: v for k, v in t.items() if k not in drop and k != "card"}, "card": t["card"] and t["arm"] == "off_card"}), pid=6)
    for d in (base_dir / "system", tmp_path / "old_system"):
        d.mkdir(parents=True)
        (d / "teach.json").write_text(json.dumps({"sha256": sha, "pid": 1, "passed": True, "commit": "x"}))
    (base_dir / "run/plan.json").write_text(json.dumps({"tasks": tasks, "commit": "0" * 40, "ckpt_sha256": "x", "ema": "y", "memory": sha}))
    (base_dir / "run/queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 8}))
    return base_dir / "run"


def test_verify_runs_on_a_fake_batch(script, fake):
    assert script.verify(1)
    rep = json.loads((fake / "report.json").read_text())
    assert rep["passed"] and len(rep["items"]) == 5 and len(rep["rows"]) == 10
    with pytest.raises(SystemExit, match="不覆盖"):
        script.verify(1)


@pytest.mark.parametrize("arm, upto", [("off_card", 2), ("on", 3), ("on_card", 4), ("entry", 5)])
def test_verify_stops_at_the_first_failed_item(script, fake, capsys, arm, upto):
    p = fake / arm / "1.npz"
    with np.load(p) as z:
        rec = {k: z[k] for k in z.files}
    rec["action_cmd"][-1, 0] += 1e-9
    p.unlink()
    np.savez(p, **rec)
    assert not script.verify(1)
    said = capsys.readouterr().out
    assert said.count("| 通过 |") == upto - 1 and said.count("**不通过**") == 1 and "action_cmd" in said and not (fake / "report.json").exists()


def test_out_dir_reaches_the_workers(script, tmp_path, monkeypatch):
    """--out 换了输出目录，跑批的子进程也要用同一个；不给就是原来那个。"""
    seen = []
    monkeypatch.setattr(script, "BASE", script.BASE)                # 用完还原
    monkeypatch.setattr(script, "needs", lambda: None)
    monkeypatch.setattr(script.batch, "launch", lambda entry, out, name, plan, n, extra=(): seen.append((out, extra, plan["memory"])) or True)
    (tmp_path / "system").mkdir()
    (tmp_path / "system/teach.json").write_text(json.dumps({"sha256": "s"}))
    monkeypatch.setattr("sys.argv", ["x", "run", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        script.main()
    assert e.value.code == 0 and seen == [(tmp_path / "run", ("--out", str(tmp_path)), "s")]
    monkeypatch.setattr(script, "worker", lambda *a: seen.append((script.BASE, a)))
    for extra, want in ((["--out", str(tmp_path)], tmp_path), ([], Path("runs/gen2_retreat_adopt"))):
        monkeypatch.setattr("sys.argv", ["x", "worker", "run", "3", "14", *extra])
        script.main()
        assert seen[-1] == (want, ("run", 3, 14))


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "BASE", tmp_path)
    with pytest.raises(SystemExit, match="合成检查还没有过"):
        script.run(1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: c == "x")
    put_ = lambda name, commit: ((tmp_path / name).parent.mkdir(exist_ok=True), (tmp_path / name).write_text(json.dumps({"passed": True, "commit": commit})))
    put_("synth/report.json", "x")
    with pytest.raises(SystemExit, match="教卡片还没有过"):
        script.run(1)
    put_("system/teach.json", "y")
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run(1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["synth", "system"]
