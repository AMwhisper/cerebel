"""看偏（K，docs/gen2/blur.md）：设计原文不变；偏的方向表、清单、种子、写死的数；核对那边的清单从设计原文里读，和跑批的一样；合成检查，跑的时候弄错、记录被改了都查得出；假批次从偏 0 到报表走完，弄错一处就停、不写报表；
前一步没过、换了提交、原批变了的都拒绝；另写的重算脚本不导入 cerebel；看偏的类只多收一样，没有装到别处。不需要 LIBERO。"""
import ast
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import blur_design as bd
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import blur_synth as syn

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/evaluation/blur.py", "src/cerebel/evaluation/blur_design.py", "src/cerebel/evaluation/blur_stats.py", "src/cerebel/evaluation/blur_synth.py", "scripts/gen2_blur.py", "scripts/gen2_blur_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_blur", ROOT / "scripts/gen2_blur.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_blur", m)                # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / bd.DOC).read_bytes()
    a = text.index("# 看偏（简称 K）".encode())
    assert hashlib.sha256(text[a: a + bd.DESIGN_BYTES]).hexdigest() == bd.DESIGN_SHA256 == "4f8065a7857d76bba23872ea9c1af7f20347d0e1c5eea58cc3294c4406f6d45a"
    assert text[:a].decode().rstrip().endswith("---") and text[a + bd.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_direction_table():
    whole = 2 * np.pi * np.random.default_rng(20270501).random((11, 400, 7))
    table = json.loads(bd.TABLE.read_text())
    assert set(table) == {"1", "2", "7", "9"} and all((np.array(v) == whole[int(k)]).all() for k, v in table.items())
    for k in ad.INSTR:                                              # 两边各算各的向量，逐字节相同；米，不是毫米
        for e in (0, 57, 399):
            for mm in (10, 15, 20):
                v = np.array(bd.vectors(k, e, "all", mm))
                assert v.tobytes() == bt.aim(bt.one("here", "all", mm, k, e), whole).tobytes() and np.abs(np.hypot(*v.T) - mm / 1000).max() < 1e-15


def test_lists_and_numbers():
    run = {b: bd.tasks(b) for b in bd.BATCHES}
    assert {b: len(v) for b, v in run.items()} == {"zero": 36, "here": 4800, "moved": 1000}
    every = {t["file"]: t for v in run.values() for t in v}
    L = bt.registered()
    assert len(every) == len(L) == len({x["file"] for x in L}) == 5836      # 从设计原文读出来的，和跑批的一个不多一个不少
    assert all(all(every[x["file"]][k] == x[k] for k in ("layout", "blur", "mm", "instr", "episode", "start", "seed")) for x in L)
    assert all((t["arm"], t["way"], t["t"]) == ("A", "align", None) and t["seed"] == 300000 + 1000 * t["instr"] + t["episode"] and t["start"] == t["episode"] % 50 for t in every.values())
    assert {"steps/here_align_all10_i01_ep000.npz", "steps/here_align_thing20_i01_ep000.npz", "steps/here_align_goal20_i09_ep099.npz", "steps/goal_align_all20_i07_ep000.npz", "steps/here_align_i01_ep378.npz"} <= set(every)
    assert {t["file"] for t in run["zero"]} <= {t["file"] for t in ad.tasks("here") + ad.tasks("moved")}      # 偏 0 的用 J 原来的文件名
    n = {c: v[3:] for c, v in bt.cells(L).items()}
    assert n["here_all10"] == n["here_all15"] == ((1, 2, 7, 9), 400) and n["here_all20"] == ((1, 2, 7, 9), 200) and n["here_thing20"] == n["here_goal20"] == ((1, 2, 7, 9), 100) and n["thing_all10"] == n["thing_all15"] == ((1, 2, 7), 50) and n["thing_all20"] == ((1, 2, 7), 100) and n["goal_all10"] == n["goal_all15"] == ((7, 9), 50) and n["goal_all20"] == ((7, 9), 100)
    assert (bt.SEED_ANGLE, bt.SEED_DRAW, bt.DRAWS, bt.LEVELS, bt.LINES, bt.SHY, bt.BOLD, bt.TINY) == (20270501, 20270502, 10_000, (10, 15, 20), {"原位等权": -5, "原位每条": -10, "挪了要抓的等权": 0, "挪了目的地等权": 0}, 0.9, 1.1, 1e-12) and bt.SCALE == {}
    assert bt.ORDER == bd.SEVEN and (bd.J, bd.SEAL, bd.OUT) == ("runs/gen2_align", "runs/gen2_align_seal.sha256", "runs/gen2_blur")


def test_the_class_takes_only_the_bias_and_is_used_nowhere_else():
    assert list(inspect.signature(syn.bl.Blur.__init__).parameters) == ["self", "inner", "bias", "kw"] and [k for k in vars(syn.bl.Blur) if not k.startswith("__")] == ["seen", "measure", "dress"]
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "evaluation.blur" in (t := p.read_text()) or "import blur" in t} <= MINE | {"src/cerebel/evaluation/coast.py", "src/cerebel/evaluation/coast_stats.py", "src/cerebel/evaluation/coast_synth.py", "scripts/gen2_coast.py", "src/cerebel/evaluation/rejoin_stats.py", "src/cerebel/evaluation/walk_stats.py", "src/cerebel/evaluation/again_stats.py", "src/cerebel/evaluation/late_stats.py"}      # 顺着停（L）的乙套在它外面；接回去（M）、边走边对（N）、半路又挪（P）、看得晚看得抖（Q）只用 blur_stats 里核记录的几样


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 6 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    keep = ad.STARTS, bt.DRAWS, bd.CELLS, bd.J, bd.SEAL
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert (ad.STARTS, bt.DRAWS, bd.CELLS, bd.J, bd.SEAL) == keep and bt.SCALE == {} and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("zero", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("zero", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    with pytest.raises(SystemExit, match="zero 还没有跑完"):
        script.run("here", 1)
    (tmp_path / "zero").mkdir()
    (tmp_path / "zero/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("here", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    monkeypatch.setattr(script, "sealed", lambda: (["变了 1 个"], 3))
    with pytest.raises(SystemExit, match="原批变了"):
        script.run("here", 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    monkeypatch.setattr(script, "zero_same", lambda: False)
    with pytest.raises(SystemExit, match="36 局和 J 的不同"):
        script.run("here", 1)
    monkeypatch.setattr(script, "zero_same", lambda: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    with pytest.raises(SystemExit, match="golden"):
        script.run("here", 1)
    with pytest.raises(SystemExit, match="here 还没有跑完"):
        script.run("moved", 1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_blur_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
