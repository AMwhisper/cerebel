"""对准（J，docs/gen2/align.md）：设计原文不变；方向表、清单、种子、写死的数；合成检查，每条规矩故意弄错一次都查得出；假批次从回归到报表走完，弄错一处就停、不写报表；
前一步没过、换了提交的都拒绝；另写的重算脚本不导入 cerebel；对准的类不收挪动向量，也没有装到别处。不需要 LIBERO。"""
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
from cerebel.evaluation import align_synth as syn
from cerebel.runtime import pause, pickwait

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_align", ROOT / "scripts/gen2_align.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_align", m)               # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / ad.DOC).read_bytes()
    a = text.index("# 对准（简称 J）：小实验设计 · 定稿".encode())
    assert hashlib.sha256(text[a: a + ad.DESIGN_BYTES]).hexdigest() == ad.DESIGN_SHA256 == "a279b2046c250817700b74a1b8f732c8dbfa60724f3cc203002569a835a39429"
    assert text[:a].decode().rstrip().endswith("---") and text[a + ad.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_direction_table():
    whole = 2 * np.pi * np.random.default_rng(20270401).random((11, 400, 2, 10))
    table = json.loads(ad.TABLE.read_text())
    assert {k: len(v) for k, v in table.items()} == {"1_0": 200, "2_0": 200, "7_0": 200, "7_1": 400, "9_1": 200}      # 指令_挪哪样（0 要抓的，1 目的地）
    for k, v in table.items():
        i, w = map(int, k.split("_"))
        assert (np.array(v) == whole[i, :len(v), w]).all()
    assert ad.angles(7, "goal", 399) == whole[7, 399, 1].tolist() and ad.angles(1, "thing", 0) == whole[1, 0, 0].tolist()


def test_lists_and_numbers():
    here, moved = ad.tasks("here"), ad.tasks("moved")
    n = {(a, w): {k: sum((t["layout"], t["way"], t["instr"]) == (a, w, k) for t in here + moved) for k in ad.INSTR} for a in ad.LAYOUTS for w in ad.WAYS}
    assert n["here", "now"] == n["here", "align"] == dict.fromkeys(ad.INSTR, 400) and n["here", "stop"] == dict.fromkeys(ad.INSTR, 200)
    assert n["thing", "now"] == n["thing", "align"] == {1: 200, 2: 200, 7: 200, 9: 0} and n["goal", "now"] == {1: 0, 2: 0, 7: 400, 9: 200} and n["goal", "align"] == {1: 0, 2: 0, 7: 200, 9: 200}
    assert len(here) == 4000 and len(moved) == 2200 and all(t["seed"] == 300000 + 1000 * t["instr"] + t["episode"] and t["start"] == t["episode"] % 50 and t["arm"] == "A" and t["t"] is None for t in here + moved) and len({t["file"] for t in here + moved}) == 6200
    assert [(t["instr"], t["episode"], t["seed"]) for t in ad.tasks("old")] == [(k, e, 200000 + 1000 * k + e) for k in (1, 2, 7, 9) for e in range(3)]
    assert (ad.SHIFT, ad.SETTLE, ad.TRIES, ad.NEAR, ad.SLOW, ad.LEAST, ad.MOST, ad.HIGH, ad.WAIT, ad.CHUNK, ad.MAX_TASK, ad.CI_SEED, ad.DRAWS, ad.WEAK, ad.STRONG, ad.PAIRS, ad.SPREAD, ad.NEAR_BY, ad.USEFUL, ad.HARMLESS, ad.GONE) == (0.05, 10, 10, 0.002, 0.001, 20, 40, 0.08, 8, 8, 300, 20270402, 10_000, 0.2, 0.3, 50, 25, -10, 0, -5, 0.08)
    assert (ad.LIFT, ad.LIFT_MIN, ad.GRIP_MIN, ad.LEAST) == (pickwait.LIFT, pickwait.LIFT_MIN, pickwait.GRIP_MIN, pause.LEAST)      # 和现在的触发、拿稳、最少停几步一样
    assert {k: [round(1000 * v, 2) for p in j.old for v in p] for k, j in ad.JOBS.items()} == {1: [-89.64, -0.62, -260.24, 210.23], 2: [-200.37, -49.06, 25.98, -255.14], 7: [-49.70, 130.59, -85.62, 1.56], 9: [-90.76, -0.09, 48.57, -19.22]}


def test_the_class_gets_no_displacement_and_is_used_nowhere_else():
    assert list(inspect.signature(syn.al.Align.__init__).parameters) == ["self", "inner", "way", "thing", "goal", "old", "kw"] and inspect.signature(syn.al.Align.__init__).parameters["way"].default == "now"
    mine = {"src/cerebel/evaluation/align.py", "src/cerebel/evaluation/align_synth.py", "src/cerebel/evaluation/align_design.py", "src/cerebel/evaluation/align_stats.py", "src/cerebel/evaluation/align_replay.py", "scripts/gen2_align.py", "scripts/gen2_align_recount.py",
            "src/cerebel/evaluation/blur.py", "src/cerebel/evaluation/blur_design.py", "src/cerebel/evaluation/blur_stats.py", "src/cerebel/evaluation/blur_synth.py", "scripts/gen2_blur.py", "scripts/gen2_blur_recount.py",      # 看偏（K）的类是它的子类
            "src/cerebel/evaluation/coast.py", "src/cerebel/evaluation/coast_stats.py", "src/cerebel/evaluation/coast_synth.py", "scripts/gen2_coast.py",      # 顺着停（L）套在 K 的类外面
            "src/cerebel/evaluation/rejoin_stats.py", "src/cerebel/evaluation/rejoin_synth.py", "scripts/gen2_rejoin.py",      # 接回去（M）只用 align_design 里的数
            "src/cerebel/evaluation/walk.py", "src/cerebel/evaluation/walk_design.py", "src/cerebel/evaluation/walk_stats.py", "src/cerebel/evaluation/walk_synth.py", "scripts/gen2_walk.py",      # 边走边对（N）：摆场景、老地方、数法照 J，对准是它的对照
            "src/cerebel/evaluation/again.py", "src/cerebel/evaluation/again_design.py", "src/cerebel/evaluation/again_stats.py", "src/cerebel/evaluation/again_synth.py", "scripts/gen2_again.py",      # 半路又挪（P）：同 N
            "src/cerebel/evaluation/late.py", "src/cerebel/evaluation/late_design.py", "src/cerebel/evaluation/late_stats.py", "src/cerebel/evaluation/late_synth.py", "scripts/gen2_late.py",      # 看得晚、看得抖（Q）：同 P
            "src/cerebel/evaluation/follow_flow.py", "src/cerebel/evaluation/inflow.py", "src/cerebel/evaluation/inflow_design.py", "src/cerebel/evaluation/inflow_stats.py", "src/cerebel/evaluation/inflow_synth.py", "scripts/gen2_inflow.py",      # 接进流程（R）：老地方那张表、摆场景、数法照 J
            "src/cerebel/evaluation/leave.py", "src/cerebel/evaluation/leave_design.py", "src/cerebel/evaluation/leave_stats.py", "scripts/gen2_leave.py",      # 放完先退开（S）：摆场景、种子、起点照 J
            "src/cerebel/evaluation/elbow.py", "src/cerebel/evaluation/elbow_design.py", "src/cerebel/evaluation/elbow_stats.py", "src/cerebel/evaluation/elbow_synth.py", "scripts/gen2_elbow.py",      # 看一眼肘（T）：同 S
            "src/cerebel/evaluation/plate.py",      # 看图认盘子（V）：当场拍要照当年的清单真跑
            "src/cerebel/evaluation/see.py", "src/cerebel/evaluation/see_design.py", "src/cerebel/evaluation/see_synth.py",      # 照眼睛走（W）：种子、起点、老地方照 J
            "src/cerebel/evaluation/shape_design.py", "src/cerebel/evaluation/shape_run.py",      # 认整个形状（X）：同 W
            "src/cerebel/evaluation/upper_run.py", "src/cerebel/evaluation/upper_stats.py",      # 上层直接指挥（U）：甲照 T 的摆法；起点的个数
            "src/cerebel/evaluation/pair_design.py", "src/cerebel/evaluation/pair_run.py"}      # 碗也靠看（Y）：同 X
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "evaluation.align" in (t := p.read_text()) or "import align" in t} <= mine


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == len(syn.CHECKS) + 2 and not [(n, t) for n, ok, t in res if not ok]


def test_the_narrow_rule_covers_every_number_and_nothing_more():
    """j 的补充（2026-12-28）：仿真状态 79 个数每个正好归一样；许差的编号、五样、限度写死；每条该核多少只看清单。"""
    from collections import Counter

    from cerebel.evaluation import align_stats as st
    assert sorted(i for a, b in st.COLS.values() for i in range(a, b)) == list(range(79)) and st.BODIES == tuple(syn.OBJECTS)
    assert (st.SLIP, st.LEANS, st.EPS, st.WIDTH) == ((21, 71, 121, 171), (6, 21), 1e-12, 79) and set(st.FIVE.values()) == {"奶酪朝向", "酒瓶朝向", "手臂手指速度", "奶酪速度", "酒瓶速度"} and (ad.LEAN_MM, ad.LEAN_DEG) == (2.0, 3.0)
    assert st.eight() == {(9, e, w) for e in (21, 71, 121, 171) for w in ("goal_now", "goal_align")}
    n = sum((st.owed(k, e, ("thing_now", "thing_align") if (k, e) in ((1, 112), (1, 145)) else ()) for k in ad.INSTR for e in range(ad.MANY)), Counter())
    assert dict(n) == {"局": 6196, "摆场景": 6196, "挪不成的": 4, "起点 原位": 2400, "起点 同布局": 998, "起点 补充": 2196, "起点 原来的 j": 2196, "碗的 13 个数": 16, "进不了共同步": 16, "随机流": 1600, "重新算的任务步": 1600, "对调": 1000, "逐局": 6196, "逐对": 1000}
    assert {x for x, _ in syn.HERD if x == 9} and {e for k, e in syn.HERD if k == 9} >= {6, 56, 106, 156, 21, 71, 121, 171} and all(set(R) == set(ad.arms(*q)) for q, R in syn.herd().items())


def test_only_verify_takes_another_golden(script, monkeypatch):
    assert script.GOLDEN == ("runs/refactor_golden/ref", "runs/refactor_golden/gen2_align")
    used = []
    monkeypatch.setattr(script, "verify", lambda golden: used.append(golden) or True)
    monkeypatch.setattr(script, "golden_in", lambda folder: folder)
    for extra in ([], ["--golden", "别处"]):
        monkeypatch.setattr(sys, "argv", ["x", "verify", "--out", "y", *extra])
        with pytest.raises(SystemExit) as e:
            script.main()
        assert e.value.code == 0
    assert used[0] is script.golden_same and used[1]() == "别处"
    monkeypatch.setattr(sys, "argv", ["x", "run", "here", "--golden", "别处"])
    with pytest.raises(SystemExit) as e:
        script.main()
    assert e.value.code == 2


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    keep = {k: getattr(ad, k) for k in (*script.SMALL, "OLD")}
    res = script.fake(tmp_path / "small", script.SMALL)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert {k: getattr(ad, k) for k in (*script.SMALL, "OLD")} == keep and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("here", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("here", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    with pytest.raises(SystemExit, match="old 还没有跑完"):
        script.run("here", 1)
    (tmp_path / "old").mkdir()
    (tmp_path / "old/plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("here", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    with pytest.raises(SystemExit, match="回归还没有过"):
        script.run("here", 1)
    (tmp_path / "old/report.json").write_text(json.dumps({"passed": True, "commit": "别的提交"}))
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    with pytest.raises(SystemExit, match="golden"):
        script.run("here", 1)
    with pytest.raises(SystemExit, match="here 还没有跑完"):
        script.run("moved", 1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_align_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
