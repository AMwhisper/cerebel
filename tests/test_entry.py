"""新入口 · 甲（docs/gen2/new_entry.md）：设计原文不变；清单；合成检查，每条规矩故意弄错一次都查得出；假批次从核对到报表走完，弄错一处就停、不写报表；
前一步没过、换了提交都拒绝；两个开关默认关、现在采用的配置没有动；另写的重算脚本不导入 cerebel。不需要 LIBERO。"""
import ast
import hashlib
import importlib.util
import inspect
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

from cerebel.evaluation import entry_design as ed
from cerebel.evaluation import entry_synth as syn
from cerebel.evaluation.entry_flow import ENTRY
from cerebel.evaluation.pickwait_design import CODES
from cerebel.evaluation.pickwait_flow import FLOW
from cerebel.runtime.pause import Pausable

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_entry", ROOT / "scripts/gen2_entry.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_entry", m)               # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    assert hashlib.sha256((ROOT / ed.DESIGN).read_bytes()[:ed.DESIGN_BYTES]).hexdigest() == ed.DESIGN_SHA256


def test_task_lists():
    top, side, same = (ed.tasks(b) for b in ("top", "side", "same"))
    assert (len(top), len(side), len(same)) == (440, 88, 30) and len({t["file"] for t in top}) == 440
    assert all(t["seed"] == 104000 + t["episode"] and t["start"] == t["episode"] % 50 and t["target"] == 5 for t in top) and all(t["seed"] == 105000 + t["episode"] and t["arm"] == "new" for t in side)
    assert [ed.SHORT[t["then"][0]] for t in top[::2]][:11] == ["开中层抽屉", "碗放炉子", "酒瓶放柜顶", "开上层抽屉", "碗放上层抽屉", "碗放柜顶", "推盘子", "奶酪放碗里", "碗放盘子", "酒瓶放酒架", "拿起碗"]
    count = lambda T: sorted({[t["then"][0] for t in T].count(x) for x in ed.NEXT})
    assert count(top) == [40] and count(side) == [8] and all(a["then"] == b["then"] and a["seed"] == b["seed"] for a, b in zip(top[::2], top[1::2]))
    assert {(t["target"], t["episode"]) for t in same} == {(k, e) for k, v in {1: (0, 1, 2, 4, 5, 6, 7, 8, 9, 10), 5: (0, 2, 4, 5, 6, 7, 8, 9, 10, 11), 9: (0, 2, 4, 5, 6, 7, 8, 9, 10, 11)}.items() for e in v} and all(t["seed"] == 102000 + t["episode"] for t in same)
    assert ed.WIDE[:5] == CODES and (ed.NEED_PAIRS, ed.NEED_EACH, ed.MAX_TOUCH, ed.MAX_LOST, ed.MAX_STUCK) == (176, 10, 1, 2, 5)


def test_both_switches_are_off_by_default():
    a, b = FLOW["lift_off"], ENTRY["lift_off"]
    assert not a.always and set(FLOW) == {"lift_off"} and a.before == {"turn on the stove"} and inspect.signature(Pausable).parameters["guard"].default is False
    assert (b.always, b.before, ENTRY["guard"]) == (True, frozenset(), True) and (a.after, a.up, a.least, a.steps) == (b.after, b.up, b.least, b.steps)
    # 新配置只有新入口的装配和它的实验、核对在用：老入口、老流程都没有用到它
    mine = {"entry_flow.py", "entry.py", "entry_synth.py", "entry_design.py", "entry_stats.py", "entry_rig.py", "entry_b_synth.py"}
    used = {p.name for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "entry_flow" in p.read_text() or re.search(r"always=True|guard=True", p.read_text())}
    assert used <= mine, used - mine


def test_synthetic_checks():
    with tempfile.TemporaryDirectory() as d:
        res = syn.items(d)
    assert len(res) == len(syn.CHECKS) + 1 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    res = script.fake(tmp_path / "small", script.SMALL)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert (ed.N_TOP, ed.N_SIDE, ed.NEED_PAIRS, ed.NEED_EACH, ed.SAME[1][:3]) == (220, 44, 176, 10, (0, 1, 2)) and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="合成检查还没有过"):
        script.run("same", 1)
    for name, what in (("synth", "接开炉子的 30 个还没有过"), ("same", None)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
        monkeypatch.setattr(script.batch, "same_code", lambda c: False)
        with pytest.raises(SystemExit, match="之后改过代码"):
            script.run("top", 1)
        monkeypatch.setattr(script.batch, "same_code", lambda c: True)
        if what:
            with pytest.raises(SystemExit, match=what):
                script.run("top", 1)
    (tmp_path / "same/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("top", 1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_entry_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "multiprocessing", "numpy"}
