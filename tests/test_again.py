"""半路又挪（P，docs/gen2/again.md）：设计原文不变；登记时写死的数、清单、封存清单；核对那边的清单从设计原文读，和跑批的一样；类只收边走边对的那几样，不知道滑没滑；滑的那一层不挡住里面的场景；
合成检查，跑的时候弄错、记录被改了、数法错了都查得出；假批次从头走到报表，弄错一处就停、不写报表；前一步没过、换了提交、旧记录变了的都拒绝；另写的重算脚本不导入 cerebel；没有装到别处。不需要 LIBERO。"""
import ast
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import again_design as gd
from cerebel.evaluation import again_stats as gt
from cerebel.evaluation import again_synth as syn
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import walk_stats as wt

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/evaluation/again.py", "src/cerebel/evaluation/again_design.py", "src/cerebel/evaluation/again_stats.py", "src/cerebel/evaluation/again_synth.py", "scripts/gen2_again.py", "scripts/gen2_again_recount.py"}
LOST = {(ad.THING, 1, e) for e in (112, 145, 371)}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_again", ROOT / "scripts/gen2_again.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_again", m)               # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / gd.DOC).read_bytes()
    a = text.index("# 半路又挪（简称 P）".encode())
    assert hashlib.sha256(text[a: a + gd.DESIGN_BYTES]).hexdigest() == gd.DESIGN_SHA256 == "a46fe3661ee4c48ee242476194f68c4cbc41790c9fb4f905b1f803d8bf7a3cbc"
    assert text[:a].decode().rstrip().endswith("---") and text[a + gd.DESIGN_BYTES:].decode().lstrip().startswith("---")
    assert all(f"`{p}`".encode() in text and f"`{sha}`".encode() in text and f"{n:,}".encode() in text for p, (n, sha) in gd.SEALS.items())      # 三份封存清单自己的校验值，登记里也写着


def test_numbers():
    assert (gd.NEAR, gd.NEXT, gd.DEAD, gd.PIECES) == (0.150, 0.100, 0.001, 10) == (gt.BY_HAND, gt.BY_GOAL, gt.MOVED, gt.PARTS)      # 两边各写各的，数一样
    assert (syn.ag.NEAR, syn.ag.NEXT, syn.ag.DEAD, syn.ag.PIECES) == (0.150, 0.100, 0.001, 10)
    assert gt.LINE == {"一": 10, "二": 10, "三": -5, "四": -5, "五": 2} and (gt.SEED_DRAW, wt.DRAWS, ad.STARTS, gt.INSTR) == (20270703, 10_000, 50, (1, 2, 7, 9)) and gt.picks().shape == (10_000, 4, 50)
    assert (gt.picks() == np.random.default_rng(20270703).integers(0, 50, (10_000, 4, 50))).all()
    assert (gt.WINDOW, gt.REACH_MM, gt.NEED, gt.SLOWLY, gt.LONG) == (10, 12.0, 15.0, 0.2, 20) and (gt.ENOUGH, gt.ARRIVED, gt.NEAR_MM, gt.FAR_MM, gt.DRIFT, gt.SIDE, gt.FEW) == (1e-12, 0.001, 5.0, 10.0, 0.1, -15.0, 200) and gt.SCALE == {}
    assert (gt.ONE, gt.TOP_UP, gt.LITTLE, gt.STAY, gt.GONE) == (wt.ONE, wt.TOP_UP, wt.LITTLE, wt.STAY, wt.GONE)
    assert gt.KNOWN == {"做成": {"here": (1472, 1600), "thing": (973, 1197), "goal": (696, 800)}, "进展小": (94, 90), "stalled": (72, 71)}


def test_lists():
    X = gt.registered(LOST)
    n = {b: [x for x in X if x["batch"] == b] for b in gd.BATCHES}
    assert {b: len(v) for b, v in n.items()} == {"plain": 40, "still": 400, "main": 2995, "late": 3992} and len({x["path"] for x in X}) == len(X) == 7427 and gt.CELLS == gd.CELLS
    assert {"plain/steps/here_walk_i09_ep009.npz", "still/steps/here_again_i01_ep099.npz", "main/steps/grab10_again_i07_ep399.npz", "main/steps/carry00_walk_i09_ep199.npz", "late/steps/grab20_walk_i02_ep199.npz", "late/steps/carry05_again_i07_ep000.npz"} <= {x["path"] for x in X}
    assert not {x["path"] for x in X} & {"main/steps/grab10_again_i01_ep371.npz", "main/steps/grab10_walk_i01_ep112.npz", "late/steps/grab15_again_i01_ep145.npz", "main/steps/grab10_walk_i07_ep200.npz"}
    run = {f"{b}/{t['file']}": t for b in gd.BATCHES for t in gd.tasks(b)}
    assert set(run) == {x["path"] for x in X} and all(run[x["path"]][c] == x[c] for x in X for c in ("instr", "episode", "way", "slide", "after"))
    assert all(t["seed"] == 300_000 + 1000 * t["instr"] + t["episode"] and t["start"] == t["episode"] % 50 and (t["arm"], t["layout"], t["t"]) == ("A", "here", None) for t in run.values())      # 种子、起点照 N 的原位同编号，故意重的
    assert gd.source(run["late/steps/carry05_again_i07_ep003.npz"]) == gt.n_path(ad.GOAL, 7, 3) == "runs/gen2_walk/walk/steps/goal_walk_i07_ep003.npz"
    assert [gt.align_path(*z) for z in ((ad.THING, 1, 199), (ad.THING, 1, 200), (ad.HERE, 9, 399))] == ["runs/gen2_align/moved/steps/thing_align_i01_ep199.npz", "runs/gen2_walk/align/steps/thing_align_i01_ep200.npz", "runs/gen2_align/here/steps/here_align_i09_ep399.npz"]


def test_the_class_knows_nothing_of_the_slide_and_is_used_nowhere_else():
    P = inspect.signature(syn.ag.Follow.__init__).parameters
    assert list(P) == ["self", "inner", "thing", "goal", "old", "on", "kw"] and P["on"].default is False and "__init__" not in vars(syn.ag.Follow)      # 收什么都照边走边对
    words = set(inspect.getsource(syn.ag.Follow).replace("(", " ").replace(".", " ").replace("[", " ").split())
    assert not {"pause", "offset", "moved", "layout", "after", "vector", "piece", "slide", "scene"} & words      # 从来不喊停，也不知道滑没滑、滑了多少、第几步滑
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "evaluation.again" in (t := p.read_text()) or "import again" in t} <= MINE | {"src/cerebel/evaluation/late.py", "src/cerebel/evaluation/late_design.py", "src/cerebel/evaluation/late_stats.py", "src/cerebel/evaluation/late_synth.py", "scripts/gen2_late.py", "src/cerebel/evaluation/inflow.py", "src/cerebel/evaluation/inflow_design.py", "src/cerebel/evaluation/inflow_synth.py", "scripts/gen2_inflow.py", "src/cerebel/evaluation/plate.py", "src/cerebel/evaluation/see.py", "src/cerebel/evaluation/see_synth.py", "src/cerebel/evaluation/shape_run.py", "src/cerebel/evaluation/pair_run.py"}      # 看得晚、看得抖（Q）：Follow 的子类；接进流程（R）：放进 P 的接线里核；看图认盘子（V）：当场拍照当年的 P 真跑；照眼睛走（W）：Follow 的子类，滑的那一层照 P；认整个形状（X）：照 W；碗也靠看（Y）：照 X


def test_switched_off_is_the_old_path(monkeypatch):
    """开关关着：和原来的那条路逐位相同，一次都不认。"""
    class Off(syn.ag.Follow):
        def __init__(self, inner, on=False, **kw):
            super().__init__(inner, on=False, **kw)
    what = "拿着走的时候目的地自己动了"
    a, b = syn.stage(what), syn.stage(what)
    old = syn.ws.play(ad.task(ad.HERE, ad.NOW, 9, 1), new=False, world=a, policy=syn.ws.Told(a))
    run = syn.ag.run
    monkeypatch.setattr(syn.ag, "run", lambda *z, **kw: run(*z, **kw, cls=Off))
    new = syn.play(gd.task(9, 1, gt.AGAIN), world=b, policy=syn.ws.Told(b))
    assert not [c for c in old if c != "meta" and not wt.hs.same(old[c], new[c])] and not new["walk_u"].any() and not new["again_new"].any() and new["meta"]["heard"] == {"shut": [], "news": []}


def test_the_slide_does_not_hide_the_scene():
    """外面这层自己的东西都带 slide_ 开头：里面场景有的名字，一个都不能挡住（step、reset 是要接的）。"""
    own = {n for n in vars(syn.ag.Slide) if not n.startswith("__")} | {t.attr for f in ast.walk(ast.parse(inspect.getsource(syn.ag.Slide))) if isinstance(f, ast.Assign) for v in f.targets for t in ast.walk(v) if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"}
    assert {n for n in own if not n.startswith("slide_")} == {"step", "reset", "scene"}


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 8 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    keep = ad.STARTS, wt.DRAWS, wt.HALF, gt.FEW, gt.N, gt.J, dict(gt.KNOWN), dict(script.SEALS), syn.ag.NEAR, gt.BY_HAND
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert (ad.STARTS, wt.DRAWS, wt.HALF, gt.FEW, gt.N, gt.J, gt.KNOWN, script.SEALS, syn.ag.NEAR, gt.BY_HAND) == keep and gt.SCALE == {} and script.BASE == tmp_path      # 缩小的规模、改小的门用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("plain", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    for go in (lambda: script.run("plain", 1), script.verify):
        with pytest.raises(SystemExit, match="之后改过代码"):
            go()
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    done = lambda *names: [((tmp_path / x).mkdir(exist_ok=True), (tmp_path / x / "plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))) for x in names]
    for name, before, lack in (("still", (), "plain"), ("main", ("plain",), "still"), ("late", ("still",), "main")):
        done(*before)
        monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
        with pytest.raises(SystemExit, match=f"{lack} 还没有跑完"):
            script.run(name, 1)
        done(lack)
        monkeypatch.setattr(script.batch, "head", lambda: "现在的提交")
        with pytest.raises(SystemExit, match="同一个提交"):
            script.run(name, 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    monkeypatch.setattr(script, "sealed", lambda: (["变了"], 3))
    for name in gd.BATCHES:
        with pytest.raises(SystemExit, match="旧记录变了"):
            script.run(name, 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    for bad, names in (("plain", ("still", "main", "late")), ("still", ("main", "late"))):
        monkeypatch.setattr(script, "first_look", lambda name, bad=bad: name != bad)
        for name in names:
            with pytest.raises(SystemExit, match="没有核过"):
                script.run(name, 1)
    monkeypatch.setattr(script, "first_look", lambda name: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    for name in ("main", "late"):
        with pytest.raises(SystemExit, match="golden"):
            script.run(name, 1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_again_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
