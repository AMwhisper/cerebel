"""继续时把手感还回去（I，docs/gen2/resume_feel.md）：设计原文不变；随机表、清单、种子；合成检查，每条规矩故意弄错一次都查得出；假批次从回归到报表走完，弄错一处就停、不写报表；
前一步没过、换了提交、分母不是这一批的都拒绝；另写的重算脚本不导入 cerebel；实验用的子类没有装到别处。不需要 LIBERO。"""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import feel_design as fd
from cerebel.evaluation import feel_synth as syn
from cerebel.evaluation import stopgo_b_design as gd

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_feel", ROOT / "scripts/gen2_feel.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_feel", m)                # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / fd.DOC).read_bytes()
    a = text.index("# 继续时把手感还回去（简称 I）：小实验设计".encode())
    assert hashlib.sha256(text[a: a + fd.DESIGN_BYTES]).hexdigest() == fd.DESIGN_SHA256 and text[:a].decode().rstrip().endswith("---") and text[a + fd.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_table_seeds_and_lists():
    assert (np.array(fd.table()) == np.random.default_rng(20270321).random((11, 400))).all()
    a, t = fd.tasks("a"), fd.stops()
    assert len(a) == 900 and [sum(x["instr"] == k for x in a) for k in range(11)] == [50] * 6 + [400] + [50] * 4
    assert all(x["seed"] == 200000 + 1000 * x["instr"] + x["episode"] and x["start"] == x["episode"] % 50 and x["t"] == t[fd.key(x["instr"], x["episode"])] and 1 <= x["t"] <= gd.CAPS[x["instr"]] for x in a) and len({x["seed"] for x in a}) == 900
    on = ["6_3", "6_399", "2_7", "10_0"]
    cde = fd.tasks("cde", on)
    assert [(x["instr"], x["episode"], x["arm"]) for x in cde] == [(2, 7, "C"), (2, 7, "E"), (6, 3, "C"), (6, 3, "D"), (6, 3, "E"), (6, 399, "C"), (6, 399, "D"), (6, 399, "E"), (10, 0, "C"), (10, 0, "E")]
    assert all("far" not in x for x in cde) and [(x["arm"], x["far"]) for x in fd.tasks("zero", on)] == [("E", 0.0)] * 4
    old = fd.tasks("old", [f"{k}_{e}" for k in range(11) for e in (30, 4, 9, 2)])
    assert [(x["instr"], x["episode"]) for x in old] == [(k, e) for k in range(11) for e in (2, 4, 9)] and all(x == gd._basic("C", x["instr"], x["episode"], gd.stops("basic")[gd.key(x["instr"], x["episode"])]) for x in old)
    assert (fd.HOLD, fd.MAX_TASK, fd.FAR, fd.TURN, fd.ENOUGH, fd.MARGIN, fd.DRAWS, fd.CI_SEED, fd.WINDOW, fd.UP, fd.BACK, fd.CHUNK) == (80, 300, 0.02, 10.0, 150, -5, 10_000, 20270322, 60, 0.03, 0.001, 8)


def test_the_switch_is_off_by_default_and_nothing_else_uses_it():
    assert syn.fl.GiveBack.on is False and (syn.fl.GiveBack.far, syn.fl.GiveBack.turn) == (0.02, 10.0)
    mine = {"src/cerebel/evaluation/feel.py", "src/cerebel/evaluation/feel_synth.py", "scripts/gen2_feel.py", "src/cerebel/evaluation/align_synth.py", "src/cerebel/evaluation/inflow.py", "src/cerebel/evaluation/inflow_synth.py"}      # align_synth：开关关着，照那时的走法造旧记录；inflow（R）：放进那次的接线里核
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "GiveBack" in p.read_text() or "import feel " in p.read_text()} <= mine


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == len(syn.CHECKS) + 1 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    keep = {k: getattr(fd, k) for k in (*script.SMALL, "OLD")}, gd.STARTS
    res = script.fake(tmp_path / "small", script.SMALL)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert ({k: getattr(fd, k) for k in (*script.SMALL, "OLD")}, gd.STARTS) == keep and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("a", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("a", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    with pytest.raises(SystemExit, match="old 还没有跑完"):
        script.run("a", 1)
    (tmp_path / "old").mkdir()
    (tmp_path / "old/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("a", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    with pytest.raises(SystemExit, match="回归还没有过"):
        script.run("a", 1)
    (tmp_path / "old/report.json").write_text(json.dumps({"passed": True, "commit": "别的提交"}))
    (tmp_path / "a").mkdir()
    (tmp_path / "a/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="还没有算"):
        script.run("cde", 1)
    (tmp_path / "alive.json").write_text(json.dumps({"commit": "y", "alive": []}))
    with pytest.raises(SystemExit, match="不是从这一批算的"):
        script.run("cde", 1)
    with pytest.raises(SystemExit, match="没有跑全"):
        script.alive(1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_feel_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
