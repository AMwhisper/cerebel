"""随时停、随时续的主实验（docs/gen2/pause.md 第 1～10 节）：随机表、清单、停点；合成检查（含故意弄错一处）；与旧记录的核对查得出每一种不同；
正式批的核对和报表在假批次上走完、有一处不对就停而且不写报表；前一步没过、换了提交都拒绝。设计原文不变由 test_refuse.py 核。不需要 LIBERO。"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.envs.libero.specs import JOINTS, OBJECTS
from cerebel.evaluation import pause_design as pd
from cerebel.evaluation import pause_stats as pt
from cerebel.evaluation import pause_synth as syn
from cerebel.evaluation import redirect_stats as rs

ROOT = Path(__file__).resolve().parents[1]
INFO = {"git_commit": "0" * 40, "git_dirty": False, "ckpt_sha256": "x", "ema": "y", "ema_after": "y"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_pause", ROOT / "scripts/gen2_pause.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_pause", m)               # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    monkeypatch.setattr(m.batch, "head", lambda: "0" * 40)
    return m


def test_table_and_task_lists():
    U = np.array(pd.table())
    assert U.shape == (11, 100) and (U == np.random.default_rng(20270101).random((11, 100))).all()
    a, old = pd.tasks("a"), pd.tasks("old")
    stops = {pd.key(k, e): 1 + k + e for k in range(11) for e in range(100)}
    rest = pd.tasks("bcd", stops)
    assert (len(old), len(a), len(rest)) == (55, 1100, 3300) and len({t["file"] for t in a + rest}) == 4400
    assert {t["seed"] for t in a} == {t["seed"] for t in rest} == set(range(98000, 99100)) and not {t["seed"] for t in old} & set(range(98000, 99100))
    assert all(t["seed"] == 98000 + 100 * t["instr"] + t["episode"] and t["start"] == t["episode"] % 50 for t in a + rest)
    assert all(t["t"] == stops[pd.key(t["instr"], t["episode"])] for t in rest) and all(t["t"] is None for t in a + old)
    assert [t["seed"] for t in old if t["instr"] == 4] == [4000, 4001, 4002, 4003, 4004]
    assert list(pd.JOINTS) == JOINTS and list(pd.THINGS) == OBJECTS and all(x in (*pd.THINGS, *pd.JOINTS, None) for w in pd.WORK for x in w)


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 10 and not [(n, t) for n, ok, t in res if not ok]


def save(path, rec, **more):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(dict(rec["meta"], **more), ensure_ascii=False)))


def batch_of(m, base, name):
    """假批次写进临时目录，→ {(支, 指令, 回合): 记录}。"""
    T, out = m.tasks_of(name), {}
    for t in T:
        out[t["arm"], t["instr"], t["episode"]] = rec = syn.fake_record(t)
        rec["meta"].update(INFO, batch=name, fixtures="demo" if t["instr"] == pd.DEMO else "random")
        save(base / name / t["file"], rec)
    (base / name / "plan.json").write_text(json.dumps({"tasks": T, "commit": "0" * 40, "ckpt_sha256": "x", "ema": "y"}))
    (base / name / "queue.jsonl").write_text(json.dumps({"wall": 1, "jobs": 14}))
    return out


def test_formal_report_on_a_fake_batch(script, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pd, "EPISODES", 4)
    monkeypatch.setattr(pd, "STARTS", 2)
    recs = batch_of(script, tmp_path, "a")
    assert script.stops(1)
    assert "做成" not in capsys.readouterr().out                     # 算停点的时候不露成败
    recs.update(batch_of(script, tmp_path, "bcd"))
    plan = json.loads((tmp_path / "bcd/plan.json").read_text())
    ok = lambda: script.verify_main(1)
    # 有一处不对就停，不写报表
    file = lambda w, k, e: tmp_path / ("a" if w == "A" else "bcd") / f"steps/{w}_i{k:02d}_ep{e:03d}.npz"
    r = recs["C", 3, 1]
    t = r["meta"]["t"]
    old = r["action_cmd"][t + 7, 1]
    r["action_cmd"][t + 7, 1] = old + 1e-6
    save(file("C", 3, 1), r)
    assert not ok() and "没有写报表" in capsys.readouterr().out and not (tmp_path / "main").exists()
    r["action_cmd"][t + 7, 1] = old
    save(file("C", 3, 1), r)
    save(file("D", 6, 2), recs["D", 6, 2], git_dirty=True)
    assert not ok() and not (tmp_path / "main").exists()
    save(file("D", 6, 2), recs["D", 6, 2])
    (tmp_path / "bcd/plan.json").write_text(json.dumps(dict(plan, commit="1" * 40)))
    assert not ok()
    (tmp_path / "bcd/plan.json").write_text(json.dumps(plan))
    file("B", 0, 0).rename(tmp_path / "away.npz")
    assert not ok() and not (tmp_path / "main").exists()
    (tmp_path / "away.npz").rename(file("B", 0, 0))
    # 都对：走完
    assert ok()
    rep, text = json.loads((tmp_path / "main/report.json").read_text()), (tmp_path / "main/report.md").read_text()
    assert len(rep["rows"]) == 176 and len(rep["stops"]) == 44 and len(rep["predictions"]) == 9 and all(x[1] for x in rep["items"])
    Y = {w: sum(recs[w, k, e]["meta"]["success"] for k in range(11) for e in range(4)) for w in pd.ARMS}
    assert abs(rep["tests"]["main"]["C-A"]["diff"] - (Y["C"] - Y["A"]) / 44) < 1e-12 and rep["passed"] == rep["tests"]["passed"]
    assert all(h in text for h in ("## 判据", "## 每条指令", "## 停得怎样", "## 接得怎样", "## 停在什么时候", "## 碰动了什么", "## 副口径", "## 预测", "## 按设计第 8 节怎么读", "逐个列"))


def test_old_seed_check_catches_each_kind(script, tmp_path, monkeypatch, capsys):
    recs = batch_of(script, tmp_path, "old")
    base = tmp_path / "ref"

    def trace(rec, n):
        s = [rs.digest(*(rec[f"state_{k}"][i] for k in rs.FRAMES)) for i in range(n + 1)]
        return [f"reset seed={rec['meta']['seed']} fixtures=0 {s[0]}", *(f"step {rs.digest(rec['action_cmd'][i])} {s[i + 1]}" for i in range(n))]
    per = [{"index": k, "episodes": []} for k in range(11)]
    for (_, k, e), rec in recs.items():
        m = rec["meta"]
        m["start_desc"] = f"demo_{e}@split_frame=5" if k == pd.DEMO else f"init_states[{e}]"
        save(tmp_path / "old" / m["file"], rec)
        per[k]["episodes"].append({"episode": e, "success": m["success"], "steps": m["first"] or 300, "achieved": m["achieved"], "unavailable": [], "goal_true_at_start": False, "seed": m["seed"], "fixtures": m["fixtures"], "start": m["start_desc"] + (" (train)" if k == pd.DEMO else "")})
    base.mkdir()
    (base / "results.json").write_text(json.dumps({"per_instruction": per}))
    for k in (1, 4):
        for e in range(5):
            save(base / f"i{k}/steps/{k:02d}_ep{e:03d}.npz", dict(recs["A", k, e], pred=recs["A", k, e]["own"] == 1))
        (base / f"i{k}/results.json").write_text(json.dumps({"per_instruction": [per[k]]}))
    (tmp_path / "old/trace").mkdir()
    (tmp_path / "old/trace/worker0_1.trace").write_text("\n".join(x for r in recs.values() for x in trace(r, r["meta"]["steps"])))
    full = [x for k in script.TRACED for e in range(3) for x in trace(recs["A", k, e], recs["A", k, e]["meta"]["first"] or 300)]
    (base / "o.trace").write_text("\n".join(full))
    monkeypatch.setattr(script, "OLD_EVAL", base / "results.json")
    monkeypatch.setattr(script, "OLD_STEPS", {1: base / "i1", 4: base / "i4"})
    monkeypatch.setattr(script, "OLD_TRACES", (base / "o.trace",))
    # 三种旧记录各改一处，都要停
    per[7]["episodes"][2]["achieved"] = [7, 3]
    (base / "results.json").write_text(json.dumps({"per_instruction": per}))
    assert not script.verify_old() and "#7 2 号 achieved" in capsys.readouterr().out
    per[7]["episodes"][2]["achieved"] = recs["A", 7, 2]["meta"]["achieved"]
    (base / "results.json").write_text(json.dumps({"per_instruction": per}))
    r = dict(recs["A", 4, 3], pred=recs["A", 4, 3]["own"] == 1, state_eef_pos=recs["A", 4, 3]["state_eef_pos"].copy())
    r["state_eef_pos"][9, 0] = np.nextafter(r["state_eef_pos"][9, 0], 9)
    save(base / "i4/steps/04_ep003.npz", r)
    assert not script.verify_old() and "#4 3 号" in capsys.readouterr().out
    save(base / "i4/steps/04_ep003.npz", dict(recs["A", 4, 3], pred=recs["A", 4, 3]["own"] == 1))
    (base / "o.trace").write_text("\n".join([*full[:50], "step 0 0", *full[51:]]))
    assert not script.verify_old() and "摘要" in capsys.readouterr().out and not (tmp_path / "old/report.json").exists()
    (base / "o.trace").write_text("\n".join(full))
    assert script.verify_old() and json.loads((tmp_path / "old/report.json").read_text())["passed"]


def test_refuses_to_run_out_of_order(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script.batch, "launch", lambda *a, **k: "跑了")
    for name in ("old", "a", "bcd"):
        with pytest.raises(SystemExit, match="还没有过"):
            script.run(name, 1)
    for d in ("synth", "old", "a"):
        (tmp_path / d).mkdir()
        (tmp_path / d / ("plan.json" if d == "a" else "report.json")).write_text(json.dumps({"passed": True, "commit": "0" * 40, "tasks": []}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("a", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    assert script.run("a", 1) == "跑了"
    with pytest.raises(SystemExit, match="停点还没有算"):
        script.run("bcd", 1)
    (tmp_path / "stops.json").write_text(json.dumps({"commit": "2" * 40, "t": {}}))
    with pytest.raises(SystemExit, match="不是从这一批 A"):
        script.run("bcd", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "3" * 40)
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("bcd", 1)


def test_prediction_edges():
    """边界按未舍入的点估计判，含两端；分母为零不可判。"""
    rows = [{"arm": w, "instr": k, "episode": e, "success": w == "A" or not (k < 3 and e < 11), "strict": True, "ten": True, "t": 8} for w in pd.ARMS for k in range(11) for e in range(100)]
    stops = {(k, e): {"class": "张着没碰", "left": 0, "drift": 10.0} for k in range(11) for e in range(100)}
    P = {p[0]: p[3] for p in pt.predictions(rows, stops, pt.tests(rows))}
    assert P["Claude 1"] == "成立" and P["Astra 1"] == "成立" and P["Astra 2"] == "成立"      # 恰好 −3
    assert P["Claude 2"] == "不成立" and P["Claude 4"] == "不可判" and P["Claude 5"] == "成立" and P["Astra 3"] == "不可判" and P["Astra 4"] == "不成立"
