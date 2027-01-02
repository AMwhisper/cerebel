"""认整个形状（X，docs/gen2/shape.md）：设计原文不变；登记时写死的数、清单、方向表、封存清单，跑批那边和核对那边（从文档读）一样；对形状的几个常数和设计的文字一样；默认不装，没有别的地方用它；W、V 的类没有改；眼睛只收图、深度、标定、名字。
合成检查：手算例，故意弄错的每一种都有一条抓得住，反例照实记；复算那份不导入 cerebel；前一步没过、改过代码的、少占显存没定的都拒绝。不需要 LIBERO、显卡和看图模型。"""
import ast
import hashlib
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import again as ag
from cerebel.evaluation import plate as pl
from cerebel.evaluation import see as se
from cerebel.evaluation import see_design as sd
from cerebel.evaluation import shape_design as xd
from cerebel.evaluation import shape_run as xr
from cerebel.evaluation import shape_stats as xt
from cerebel.evaluation import shape_synth as syn
from cerebel.evaluation import walk_design as wd
from cerebel.perception import look, place, shape, shape_look

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/perception/shape.py", "src/cerebel/perception/shape_look.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("shape_design", "shape_run", "shape_stats", "shape_synth")), "scripts/gen2_shape.py", "scripts/gen2_shape_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_shape", ROOT / "scripts/gen2_shape.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_shape", m)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / xd.DOC).read_bytes()
    a = text.index("# 认整个形状（X）· 设计第 3 稿".encode())
    assert hashlib.sha256(text[a: a + xd.DESIGN_BYTES]).hexdigest() == xd.DESIGN_SHA256 == xt.SHA == "d197544656e5094c1d0acefc2a4e10332ee84ffb748590acb023969014395cab" and xd.DESIGN_BYTES == xt.BYTES == 19661
    assert text[:a].decode().rstrip().endswith("---") and text[a + xd.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_numbers_are_the_registered_ones():
    num, d = xt.rules(), xt.design().decode()
    assert num.lines == {"一": -5, "二": -5, "四": -5, "五": 2} and (float(num.share), num.many, num.of, num.off, float(num.part), num.run, num.stop, float(num.behind)) == (0.95, 540, 600, 10, 0.001, 5, 38, 0.01) and (xt.SEED_DRAW, xt.SEED_ANGLE, xd.ANGLE_SEED) == (20280302, 20280301, 20280301)
    n = lambda p: tuple(float(v) for v in re.search(p, d).groups())
    assert (shape.HIT, shape.NEAR, shape.ENOUGH) == (n(r"\|e\| < (\d) 毫米的点")[0], n(r"那个像素的点离 x 不到 (\d+) 毫米")[0], 0.6) and "**3. 对上了** = 至少六成" in d
    assert (shape.FIRST, shape.WIDE, shape.TIGHT) == n(r"头 (\d) 轮 s = (\d)，以后 s = (\d)") and (shape.ROUNDS,) == n(r"最多 (\d+) 轮") and (shape.LEAST_PAIRS,) == n(r"有对应的不到 (\d+) 个") and (shape.MOST,) == n(r"⌈点数 ÷ (\d+)⌉") and (shape.LEAST_ROUND,) == n(r"不到 (\d) 个点的，没有朝向")
    assert (shape.SOFT, shape.SOFT, shape.SOFT, shape.STIFF, shape.STIFF, shape.STIFF) == n(r"diag\(([\d.]+), ([\d.]+), ([\d.]+), (\d+), (\d+), (\d+)\)") and (shape.TURN,) == n(r"转角的长度不超过 ([\d.]+) 弧度") and (shape.STEP,) == n(r"单独缩到长度不超过 (\d) 毫米") and (shape.STILL, shape.STEADY) == n(r"平移不到 ([\d.]+) 毫米而且转角不到 ([\d.]+) 弧度")
    assert (place.LEAST, place.PART, place.WAIT) == (200, 0.8, 10) and "至少 200 个点才对" in d and "都满 10 张才找" in d and list(shape.KINDS.values()) == list(xt.KIND) == ["对上了", "没找到", "不在了", "点太少", "没对上"] and list(shape.KINDS) == [0, 1, 2, 3, 4]
    text = (ROOT / xd.DOC).read_text()
    assert xd.SEALS["runs/gen2_again_seal_walk.sha256"] == sd.SEALS["runs/gen2_again_seal_walk.sha256"] and all(f"{n:,}" in text for n, _ in xd.SEALS.values()) and all(p in text for p in xd.SEALS)


def test_lists():
    X, mine = xt.registered(), [t for b in xd.BATCHES for t in xd.tasks(b)]
    key = lambda v: sorted((x["batch"], x["cell"], x["arm"], x["episode"]) for x in v)
    assert key(X) == key(mine) and {x["path"] for x in X} == {xd.path(t) for t in mine} and len({x["path"] for x in X}) == 1520
    assert all(t["seed"] == 309000 + t["episode"] and t["start"] == t["episode"] % 50 and t["scene"] == 8 and t["slow"] == 0 and t["way"] == "again" for t in mine)
    assert all(t["vector"] == xt.vector_of({"batch": t["batch"], "cell": t["cell"], "episode": t["episode"]}) for t in mine) and {t["vector"].split("/")[1] for t in mine if t["vector"]} == {"gen2_shape", "gen2_walk"}
    assert [x["old"] for x in X if x["old"]] == [f"runs/gen2_see/main/steps/{c}_truth_ep{e:03d}.npz" for c in xt.CELLS for e in range(200, 210)] and xd.JOBS == {"blind": 14, "shape": 3, "see": 3}
    parts = [t for p in xd.PARTS for t in xd.part(p)[1]]
    assert key(parts) == key(mine) and all(len({xd.group(t) for t in xd.part(p)[1]}) == 1 for p in xd.PARTS) and list(xd.PARTS).index("moved") < min(list(xd.PARTS).index(p) for p in ("truth", "check", "shape", "see"))
    t = xd.task("main", "slide", "shape", 405)
    assert xd.located(t, "别处")["vector"] == "别处/main/steps/moved_truth_ep405.npz" and xd.located(xd.task("old", "slide", "truth", 205), "别处")["vector"].startswith("runs/gen2_walk/")


def test_direction_table():
    """照登记的式子重新生成来比；400 以前的照 N 的表。"""
    T = 2 * np.pi * np.random.default_rng(20280301).random((200, 10))
    assert xd.table() == T.tolist() == xt.directions().tolist() and xd.angles(400) == T[0].tolist() and xd.angles(599) == T[199].tolist() and xd.angles(205) == wd.angles(9, "goal", 205)


def test_hand_worked_cases():
    assert [a for a, ok, _ in syn.by_hand() if not ok] == []


def test_the_known_wrong_answer_is_told():
    """反例：只露平底中间一小块、真的横挪了，会原地对上、报错位置。照实记，不当成拒得了。"""
    kind, said, true = syn.counter()
    assert kind == shape.FIT and said < 1 and true == 8


def test_every_deliberate_error_is_caught():
    got = syn.faults(3)
    assert [(a, b) for a, b, ok in got if not ok] == [] and sum("什么都没弄错" in a for a, _, _ in got) == 18
    said = {a for a, _, _ in got}
    assert {"模板用了第 1 张", "从头对没有看八成", "六成写成五成", "没对上也改了位置", "没对上也报", "重找的钟还是照面积", "找到以后重做了模板", "旧看图用了新规矩"} <= said      # 设计第 8 节第 6 条的每一种
    assert {"高度没对齐", "拿真值当眼睛的", "早到一步", "晚到一步", "没有新的到也报", "旧的当刚对上的", "旧看图的脚印用了上一帧的", "谓词漏进规则乙", "报完没停", "停的时候张了爪", "拿起来以前就按没了停", "编号错位", "读错了对照"} <= said      # W 第 8 节第 9 条的


def test_the_two_ways_of_fitting_agree():
    """仓库里的和复算那份各写各的：同一串看，状态、几轮一样，位置差不到 0.001 毫米。"""
    other, w = syn.script(syn.OTHER), syn.world()
    looks = [syn.view(), syn.view((3, 1, 0), 2), syn.view((8, 3, -1), 5, only=lambda x, y: x < 10), syn.view((12, 5, 0), 5, other=0.35), syn.view((-140, 60, 0))]
    cam, s = (w.lens.pos, w.lens.mat, w.lens.fovy), shape.Shape(w.lens)
    mould, t, R = None, np.zeros(3), np.eye(3)
    for n, (ring, depth) in enumerate(looks):
        got = s.look(n, 0, ring, depth, True)
        p = 1000 * other.cloud(ring, depth[ring], cam)[0]
        if n == 0:
            mould = other.mould(ring, depth[ring], cam)
            continue
        q = p[::int(np.ceil(len(p) / 800))]
        a = other.settle(mould, q, t, R, cam)
        if a[2] < 0.6:
            b = other.settle(mould, q, q.mean(0) - mould["o"], np.eye(3), cam)
            assert got["again"] and got["rounds"] == [a[3], b[3]]
            a = b if b[2] > a[2] else a
        assert np.isclose(a[2], got["fit"], atol=1e-12) and (a[2] >= 0.6) == (got["kind"] == 0) and np.abs(a[0] - got["move"]).max() < 1e-3
        if a[2] >= 0.6:
            t, R = a[:2]
            assert np.abs((mould["o"] + t) / 1000 - s.pos).max() < 1e-6
    assert s.t[0] < -130


def test_old_files_are_only_used():
    """W、V 的类没有改，只继承：旧看图走的就是 W 自己的；新的眼睛没有另开收东西的口子。"""
    assert xr.Real.__mro__[1] is se.Real and {n for n in vars(xr.Real) if not n.startswith("__")} == set() and xr.Eyes.__mro__[1] is se.Eyes and xr.Link.__mro__[1] is pl.Link and {n for n in vars(xr.Link) if not n.startswith("__")} == set()
    src = inspect.getsource(xr.run)
    assert "se.run(rig, kit, specs, t)" in src and "type(rig.eyes) is not se.Eyes" in src and xr.inside({"arm": "shape"})["arm"] == "see" and all(xr.inside({"arm": a})["arm"] == a for a in ("truth", "see", "fed"))
    assert shape_look.Eye.__mro__[1] is place.Eye and shape_look.Sam.__mro__[1] is look.Sam and "serve(eye, sys.stdin.buffer" in inspect.getsource(shape_look.main) and "still" not in inspect.getsource(xr.Eyes).replace('"still"', "").replace("eye_still", "")
    assert set(inspect.signature(xr.Link.see).parameters) == {"self", "rgb", "depth", "outline"} and isinstance(ag.Follow, type)


def test_the_eye_never_gets_the_truth():
    for p in ("shape.py", "shape_look.py"):
        words = {n.id for n in ast.walk(ast.parse((ROOT / "src/cerebel/perception" / p).read_text())) if isinstance(n, ast.Name)}
        assert not words & {"episode", "cell", "truth", "plate", "batch"}, p
    assert "circle" not in (text := (ROOT / "src/cerebel/perception/shape.py").read_text()) and "outline" not in text


def test_old_pictures_are_let_go():
    import torch
    f = {k: torch.full((3, 4, 4), float(k)) for k in range(4)}
    shape_look.let_go(f)
    assert [v.numel() for v in f.values()] == [0, 0, 0, 48] and list(f) == [0, 1, 2, 3] and float(f[3][0, 0, 0]) == 3


def test_nothing_else_uses_it():
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"perception\.shape|perception import .*\bshape|evaluation import shape_|evaluation\.shape_|gen2_shape", p.read_text())}
    assert used <= MINE | {"src/cerebel/perception/pair.py", "src/cerebel/perception/pair_look.py", "src/cerebel/evaluation/pair_design.py", "src/cerebel/evaluation/pair_stats.py", "src/cerebel/evaluation/pair_synth.py", "scripts/gen2_pair.py"}      # 碗也靠看（Y）：对形状、放掉旧图、老编号、假世界照用


def test_the_checking_side_is_written_separately():
    tree = lambda p: ast.walk(ast.parse((ROOT / p).read_text()))
    imported = lambda p: {f"{n.module}.{a.name}" for n in tree(p) if isinstance(n, ast.ImportFrom) for a in n.names} | {a.name for n in tree(p) if isinstance(n, ast.Import) for a in n.names}
    assert {x for x in imported("src/cerebel/evaluation/shape_stats.py") if x.startswith("cerebel")} == {"cerebel.evaluation.see_stats"}
    assert {x.split(".")[0] for x in imported("scripts/gen2_shape_recount.py")} == {"argparse", "json", "math", "collections", "fractions", "multiprocessing", "pathlib", "numpy"}


def test_steps_refuse_out_of_order(script, monkeypatch):
    with pytest.raises(SystemExit, match="合成检查还没有过"):
        script.run("old", 1)
    (script.BASE / "synth").mkdir()
    (script.BASE / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="用不用还没有定"):
        script.run("old", 1)
    (script.BASE / "logs").mkdir()
    (script.BASE / "logs/memory.json").write_text('{"use": true, "commit": "x"}')
    with pytest.raises(SystemExit, match="改过代码"):
        script.run("old", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    monkeypatch.setattr(script, "card", lambda *a, **k: ["1, 别的程序, 9"])
    for name, need in (("time", "old 还没有跑完"), ("time", "显卡上有别的程序"), ("moved", "old 那一关还没有过"), ("truth", "moved 还没有跑完"), ("check", "truth 还没有跑完"), ("shape", "fed 那一关还没有过"), ("see", "fed 那一关还没有过"), ("gone", "fed 那一关还没有过"), ("none", "fed 那一关还没有过")):
        with pytest.raises(SystemExit, match=need):
            script.run(name, 1)


def test_picks_for_the_figures(script):
    row = lambda b, c, e, **kw: {"batch": b, "cell": c, "arm": "shape", "episode": e, "changed": 50, "steps": 90, "event": "放好了", "right": True, "wrong": None, "lost": [0, None]} | kw
    base = [row("main", c, 400) for c in xt.CELLS] + [row("gone", "here", 400, event="盘子不见了", steps=62)]
    late = lambda r, m: m + 1
    assert [(r and (r["batch"], r["cell"]), n) for r, n, _ in script.chosen(base, late)] == [(("main", c), n) for c in xt.CELLS for n in (50, 90)] + [(None, None), (None, None), (("gone", "here"), 62)]
    bad = [row("main", "slide", 410, right=False, wrong="报早了"), row("main", "here", 590, right=False, wrong="报早了", lost=[3, 70]), row("main", "moved", 401, lost=[4, 90])]
    got = script.chosen([dict(base[0], event="没报"), *base[1:3], dict(base[3], event="没报"), *bad], late)
    assert [(r["cell"], r["episode"], n) for r, n, _ in got] == [("here", 400, 50), ("here", 400, None), ("moved", 400, 50), ("moved", 400, 90), ("slide", 400, 50), ("slide", 400, 90), ("here", 590, 90), ("moved", 401, 90), ("here", 400, None)] and "还没到手" in got[7][2] and "第 90 张" in got[7][2]


def test_the_rule_for_saving_memory(script):
    """没定用不用就不许开跑；核对那边从计划里查几批一样。"""
    with pytest.raises(SystemExit, match="没有定"):
        script.decided()
    assert json.loads(script.dump({"a": np.nan, "b": np.arange(2)})) == {"a": None, "b": [0, 1]} and "no_default" not in inspect.getsource(shape_look) and "--free 用不用要明说" in inspect.getsource(shape_look)
