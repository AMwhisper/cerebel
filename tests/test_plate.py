"""看图认盘子（V，docs/gen2/plate.md）：设计原文不变；登记时写死的数、清单、封存清单、眼睛的常数，跑批那边和核对那边（从文档读）一样；默认不装，没有别的地方用它；眼睛只收图、深度、标定、名字。
合成检查：手算例，故意弄错的每一种都有一条抓得住；复算那份不导入 cerebel；前一步没过、改过代码的都拒绝。不需要 LIBERO、显卡和看图模型。"""
import ast
import hashlib
import importlib.util
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import plate as pl
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation import plate_stats as pt
from cerebel.evaluation import plate_synth as syn
from cerebel.perception import look, place

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/perception/__init__.py", "src/cerebel/perception/place.py", "src/cerebel/perception/look.py", "src/cerebel/envs/libero/camera.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("plate_design", "plate", "plate_stats", "plate_synth")), "scripts/gen2_plate.py", "scripts/gen2_plate_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_plate", ROOT / "scripts/gen2_plate.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_plate", m)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / pd.DOC).read_bytes()
    a = text.index("# 看图认盘子（V）· 设计第 4 稿".encode())
    assert hashlib.sha256(text[a: a + pd.DESIGN_BYTES]).hexdigest() == pd.DESIGN_SHA256 == pt.SHA == "8f055491d30a7c72c55f14d852330e9767bd30c4d24f7d2c9fba3fb863276e56" and pd.DESIGN_BYTES == pt.BYTES == 16639
    assert text[:a].decode().rstrip().endswith("---") and text[a + pd.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_numbers_are_the_registered_ones():
    num = pt.rules()
    assert (place.LEAST, place.PART, place.WAIT, place.KEEP) == (num.least, num.part, num.wait, num.keep) == (200, 0.8, 10, 4)
    assert (num.off, num.clear, num.fast_part, num.fast, num.none, num.quiet, num.back, num.back_off) == (10, 114, 95, 50, 38, 38, 36, 10)
    assert (num.quiet_from, num.quiet_to, num.back_from, num.back_to, num.early) == (7, 24, 25, 44, 4) and num.steps == {"here": 1541, "moved": 1594, "slide": 1610} and num.single == (13, 136)
    assert (pd.DEEP, pd.AWAY, pd.BACK) == (num.hop, num.out, num.back_at) == (5.0, 5, 25) and list(pd.NAMES) == num.names and pd.TARGET == num.target == "plate" and (num.near, num.dead) == (0.1, 0.001)
    assert (num.table, num.side, num.low, num.high, num.wrong, num.same) == (0.2, 0.4, -1.0, 18.0, 5, 0.5) and num.pixels == [(460, 40), (460, 470), (490, 100), (490, 410), (340, 470), (380, 440), (420, 470), (420, 400)]
    text = (ROOT / pd.DOC).read_text()
    assert num.weights == [look.WEIGHTS[k] for k in ("gdino", "owl", "sam")] and all(pd.WEIGHTS[k][0] == look.WEIGHTS[k][1] and "model.safetensors" in pd.WEIGHTS[k][1] for k in look.WEIGHTS)
    assert (look.BOX, look.WORD, look.SURE) == (0.4, 0.3, 0.1) and "框 0.4、字 0.3，都要严格大于" in text and "七个名字各当一条问；严格大于 0.1" in text
    assert pd.FINDER in (None, "gdino", "owl") and set(look.FINDERS) == set(pd.FINDERS)


def test_lists():
    X, mine = pt.registered(), [t for p in pd.PARTS for t in pd.tasks(p)]
    assert [(x["path"], x["source"], x["part"], x["cell"], x["tier"], x["episode"]) for x in X] == [(pd.path(t), t["source"], t["part"], t["cell"], t["tier"], t["episode"]) for t in mine] and len({x["path"] for x in X}) == 1018 and len(pd.scenes()) == 519
    assert ("moved", 80) not in {(x["cell"], x["episode"]) for x in X} and not {(x["cell"], x["episode"]) for x in X if x["part"] == "dev"} & {(x["cell"], x["episode"]) for x in X if x["part"] in ("name", "true")}
    assert {t["plate"] for t in pd.tasks("gone")} == {pt.source("moved", e) for e in range(60, 100)} and pd.MOST_JOBS == {"name": 1} and pd.JOBS == 4
    text = (ROOT / pd.DOC).read_text()
    assert [(t["cell"], t["tier"], t["episode"], t["cut"]) for t in pd.tasks("peek")] == [("here", "name", 10, "c"), ("moved", "name", 10, "c"), ("slide", "name", 10, "c"), ("gone", "name", 60, 25), ("none", "name", 10, 20), ("slide", "true", 11, "c")] and "gone 的 060，从第 25 帧起；none 的 010，从第 20 帧起；圈好档 slide 的 011，从第 c + 1 帧起" in text
    assert [(t["cell"], t["episode"], t["stop"]) for t in pd.tasks("live")] == [(c, e, k) for c in ("here", "moved", "slide") for e in (10, 11) for k in (None, -20, 0, 5)]
    assert all(f"{n:,}" in text for n, _ in pd.SEALS.values()) and all(p in text for p in pd.SEALS)


def test_hand_worked_cases():
    assert [a for a, ok, _ in syn.by_hand() if not ok] == []


def test_every_deliberate_error_is_caught():
    got = syn.faults(3)
    assert [(a, b) for a, b, ok in got if not ok] == [] and sum("什么都没弄错" in a for a, _, _ in got) == 10
    said = [a for a, _, _ in got]
    assert {"图没翻正", "上下少半格", "左右少半格", "深度没换成米", "深度画了 site", "图晚一步", "圈的是碗", "最大面积重找时清掉了", "沿用的当新鲜", "超过 4 步还算", "关门那一步也算", "拿真值当眼睛的数", "后面的帧漏进来", "编号错位"} <= set(said)      # 设计第 8 节第 8 条的每一种，加小克补的那一种
    assert {f"修订那一条：{x}" for x in ("彩色差 2 级", "证据放成相邻那一帧的图")} <= set(said)


def test_the_layers_are_named_alike():
    assert len(pl.LAYERS) == len(pt.LAYERS) == len(syn.COLOR) and pl.LAYERS[pl.PLATE] == pd.THING and pt.LAYERS[pl.PLATE] == "盘子" and place.WHY == pt.WHY
    ring = np.random.default_rng(0).random((3, 512, 512)) < 0.7
    ring[:, 100:200, 50:300] = True
    other = syn.script()
    for m in ring:
        a = place.shrink(m)
        assert np.array_equal(a, pt.one_in(m)) and np.array_equal(a, other.neighbours(m))
    lens = place.Lens(*syn.POSE, 512)
    assert all(np.allclose(lens.rays(r, c), pt.straight((*syn.POSE, 512), r, c), atol=1e-15) for r, c in ((0, 0), (511, 3), (250, 400)))


def test_nothing_else_uses_it():
    """默认不装：入口、流程、中间层、上层都没有用到。"""
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"cerebel\.perception|libero\.camera|import camera|evaluation import plate|evaluation\.plate|plate_(?:design|stats|synth)\b|gen2_plate", p.read_text())}
    assert used <= MINE | {"src/cerebel/perception/still.py", "src/cerebel/evaluation/see.py", "src/cerebel/evaluation/see_synth.py", "scripts/gen2_see.py",      # 照眼睛走（W）：眼睛、相机、假画面照 V
                            "src/cerebel/perception/shape.py", "src/cerebel/perception/shape_look.py", "src/cerebel/evaluation/shape_run.py", "src/cerebel/evaluation/shape_synth.py", "scripts/gen2_shape.py",      # 认整个形状（X）：同 W
                            "src/cerebel/perception/pair.py", "src/cerebel/perception/pair_look.py", "src/cerebel/evaluation/pair_run.py", "src/cerebel/evaluation/pair_synth.py", "scripts/gen2_pair.py",      # 碗也靠看（Y）：同 X
                            "src/cerebel/evaluation/pair2_synth.py", "scripts/gen2_pair2.py"}      # 碗也靠看第二版（Y2）：同 Y


def test_the_eye_never_gets_the_truth():
    """眼睛那两个模块不认是哪一局、哪一格；父进程送出去的只有那几样。"""
    for p in ("place.py", "look.py"):
        words = {n.id for n in ast.walk(ast.parse((ROOT / "src/cerebel/perception" / p).read_text())) if isinstance(n, ast.Name)}
        assert not words & {"episode", "cell", "truth", "plate"}, p
    assert place.BEGIN == ({"do", "names", "target", "fovy", "size"}, {"pos", "mat"}) and place.SEE == ({"do"}, {"rgb", "depth"})
    assert set(inspect.signature(pl.Link.see).parameters) == {"self", "rgb", "depth", "outline"} and set(inspect.signature(pl.Link.begin).parameters) == {"self", "pos", "mat", "fovy", "size"}
    assert look.BARRED == ("libero", "robosuite", "mujoco", "cerebel.envs", "cerebel.data", "cerebel.evaluation")


def test_the_checking_side_is_written_separately():
    tree = lambda p: ast.walk(ast.parse((ROOT / p).read_text()))
    imported = lambda p: {f"{n.module}.{a.name}" for n in tree(p) if isinstance(n, ast.ImportFrom) for a in n.names} | {a.name for n in tree(p) if isinstance(n, ast.Import) for a in n.names}
    assert not {x for x in imported("src/cerebel/evaluation/plate_stats.py") if x.startswith("cerebel")}
    assert {x.split(".")[0] for x in imported("scripts/gen2_plate_recount.py")} == {"argparse", "json", "math", "collections", "multiprocessing", "pathlib", "numpy"} and "cerebel" not in "".join(imported("scripts/gen2_plate_recount.py"))


def test_steps_refuse_out_of_order(script, monkeypatch):
    for f in (lambda: script.run("dev", 1), lambda: script.verify(1), lambda: script.pick_finder(1), lambda: script.check(1)):
        with pytest.raises(SystemExit, match="还没有过"):
            f()
    for d in ("synth", "check"):
        (script.BASE / d).mkdir()
        (script.BASE / d / "report.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script, "but_finder", lambda *a: False)
    with pytest.raises(SystemExit, match="改过代码"):
        script.run("dev", 1)
    monkeypatch.setattr(script, "but_finder", lambda *a: True)
    monkeypatch.setattr(pd, "FINDER", None)
    with pytest.raises(SystemExit, match="还没有定"):
        script.run("name", 1)
    monkeypatch.setattr(pd, "FINDER", "gdino")
    with pytest.raises(SystemExit, match="开发还没有跑完"):
        script.run("name", 1)


def test_only_the_finder_may_change(script, monkeypatch):
    said = {"diff": ""}
    monkeypatch.setattr(script.subprocess, "run", lambda *a, **kw: type("R", (), {"stdout": said["diff"]})())
    head = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n"
    for diff, ok in (("", True), (head + "-FINDER = None  # a\n+FINDER = \"owl\"  # a\n", True), (head + "-FINDER = None  # a\n+FINDER = \"sam\"  # a\n", False), (head + "-WAIT = 10\n+WAIT = 9\n", False), (head + "-FINDER = None  # a\n+FINDER = \"owl\"  # a\n+x = 1\n", False)):
        said["diff"] = diff
        assert script.but_finder("a") is ok, diff


def test_the_amendment_is_only_that(script):
    """修订：放行的正好是写下的 8 帧；数据跑完以后许改的文件、动过的函数都写死；补的第 6 条原文没有动。"""
    text = (ROOT / pd.DOC).read_text()
    assert pt.let_through() == [("here", 127, 45), ("moved", 21, 15), ("moved", 35, 29), ("moved", 62, 50), ("moved", 127, 42), ("moved", 127, 45), ("slide", 12, 74), ("slide", 127, 45)]
    assert set(script.CHECKERS) == {"scripts/gen2_plate.py", "src/cerebel/evaluation/plate_stats.py", "src/cerebel/evaluation/plate_synth.py", "tests/test_plate.py"} and all(f"`{p}`" in text for p in script.CHECKERS) and script.RETOLD == {"twins", "let_through", "apart", "proof"} and script.AFRESH == "synth_b"
    assert "所以圈好档那一趟重新画，每帧彩色、深度的摘要必须和名字档的相同，有一帧不同就停。" in text.split("# 修订：")[0]
    a = "x = 1\n\n\ndef f():\n    return 1\n\n\ndef twins():\n    return 2\n"
    assert script.pieces(a) == {"x = 1": "x = 1", "f": "def f():\n    return 1", "twins": "def twins():\n    return 2"}
    old = pt.load
    two = np.zeros((2, 8, 8, 3), np.uint8)
    two[1, 3, 4, 2] = 1
    shas, outline = tuple(pl.digest(x) for x in two), np.zeros((8, 8), bool)
    assert pt.proof(two, shas, outline) == ([], 1, 1, 0) and pt.proof(two[::-1], shas, outline)[0] == [] and pt.load is old
    outline[3, 4] = True
    assert pt.proof(two, shas, outline)[3] == 1 and pt.proof(two, (shas[0], "0" * 16), outline)[0] and pt.proof(two[[0, 0]], shas, outline)[0] and pt.proof(two * 2, tuple(pl.digest(x) for x in two * 2), outline)[0] == ["差 2 级"]


def test_picks_for_the_figures(script):
    row = lambda part, cell, e, **kw: {"part": part, "cell": cell, "episode": e, "c": 52, "last": 63, "first": {"right": True}} | kw
    base = [row("name", c, 10) for c in pt.CELLS]
    no = {"first": {"right": False}}
    bad = [row("gone", "gone", 61, quiet=False), row("none", "none", 12, clean=False), row("name", "slide", 14, **no), row("name", "moved", 20, **no), row("gone", "gone", 60, quiet=True), row("none", "none", 11, clean=True)]
    got, many = script.chosen(base + bad)
    assert [(r["cell"], r["episode"], n) for r, n, _ in got] == [(c, 10, n) for c in pt.CELLS for n in (52, 63)] + [("moved", 20, 0), ("slide", 14, 0)] and many == 4
    got, many = script.chosen(base + bad[:2])
    assert [(r["cell"], r["episode"]) for r, _, _ in got[6:]] == [("none", 12), ("gone", 61)] and many == 2 and len(script.chosen(base)[0]) == 6
