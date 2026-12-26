"""停、继续、换、取消 · 乙（docs/gen2/stop_go.md 第 9～16 节）：随机表、清单、上限；合成检查，每条规矩故意弄错一次都查得出；假批次从算分母到报表走完，弄错一处就停、不写报表；
前一步没过、换了提交、分母不是这一批的都拒绝；另写的重算脚本不导入 cerebel。不需要 LIBERO。"""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from cerebel.evaluation import stopgo_b_design as bd
from cerebel.evaluation import stopgo_b_synth as syn

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_stopgo_b", ROOT / "scripts/gen2_stopgo_b.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_stopgo_b", m)            # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_task_lists():
    a, flow = bd.tasks("a"), bd.tasks("flow")
    assert (len(a), len(flow)) == (1100, 300) and all(t["seed"] == 100000 + 100 * t["instr"] + t["episode"] and t["start"] == t["episode"] % 50 for t in a) and all(t["seed"] == 102000 + t["episode"] and t["start"] == t["episode"] % 50 for t in flow)
    assert [(bd.HOLD, bd.MAX_TASK, bd.WAIT, bd.TAIL, bd.WATCH, bd.DROPS), (bd.U_SEED, bd.U_CHAIN, bd.CI_SEED, bd.DRAWS, bd.MARGIN), bd.CHAIN_CAP] == [(80, 300, 20, 20, 100, 10), (20270201, 20270202, 20270203, 10_000, -5), 340]
    on = ["3_7", "3_9", "10_0"]
    cd = bd.tasks("cd", on)
    assert [(t["arm"], t["instr"], t["episode"]) for t in cd] == [(w, k, e) for k, e in ((3, 7), (3, 9), (10, 0)) for w in "CD"]
    same = {(t["instr"], t["episode"]): (t["t"], t["seed"], t["start"]) for t in a}
    assert all(same[t["instr"], t["episode"]] == (t["t"], t["seed"], t["start"]) for t in cd)
    on = [f"{k}_{e}" for k in (1, 5, 9) for e in range(3, 40)]
    drop = bd.tasks("drop", on)
    assert [(t["target"], t["episode"]) for t in drop] == [(k, e) for k in (1, 5, 9) for e in range(3, 13)] and {t["arm"] for t in drop} == {"X"}      # 最小的 10 个，不挑
    assert [(t["target"], t["episode"]) for t in bd.tasks("flow_c", on)] == [(k, e) for k in (1, 5, 9) for e in range(3, 40)]
    assert len({t["file"] for n, o in (("a", None), ("cd", bd.stops("basic")), ("flow", None), ("flow_c", bd.stops("chain")), ("drop", on)) for t in bd.tasks(n, o)}) == 1100 + 2200 + 300 + 300 + 30


def test_synthetic_checks():
    assert syn.constants()
    res = syn.items("x")
    assert len(res) == len(syn.CHECKS) + 1 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    res = script.fake(tmp_path / "small", script.SMALL)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert (bd.EPISODES, bd.STARTS, bd.DROPS, bd.DRAWS) == (100, 50, 10, 10_000) and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("a", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("a", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    with pytest.raises(SystemExit, match="a 还没有跑完"):
        script.run("cd", 1)
    (tmp_path / "a").mkdir()
    (tmp_path / "a/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("cd", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    with pytest.raises(SystemExit, match="还没有算"):
        script.run("cd", 1)
    (tmp_path / "basic.json").write_text(json.dumps({"commit": "y", "alive": []}))
    with pytest.raises(SystemExit, match="不是从这一批算的"):
        script.run("cd", 1)
    with pytest.raises(SystemExit, match="没有跑全"):
        script.alive("basic", 1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_stopgo_b_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
