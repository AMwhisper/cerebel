"""照眼睛走（W，docs/gen2/see.md）：设计原文不变；登记时写死的数、清单、封存清单，跑批那边和核对那边（从文档读）一样；默认不装，没有别的地方用它；P、N 的类没有改；谓词、接触到不了中间层。
合成检查：手算例，故意弄错的每一种都有一条抓得住；碰倒别的和 P 的数法一样；复算那份不导入 cerebel；前一步没过、改过代码的都拒绝。不需要 LIBERO、显卡和看图模型。"""
import ast
import hashlib
import importlib.util
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import again as ag
from cerebel.evaluation import confirm_rules
from cerebel.evaluation import see as se
from cerebel.evaluation import see_design as sd
from cerebel.evaluation import see_stats as st
from cerebel.evaluation import see_synth as syn
from cerebel.evaluation import walk as wk
from cerebel.evaluation import walk_stats as wt
from cerebel.perception import still

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/perception/still.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("see_design", "see", "see_stats", "see_synth")), "scripts/gen2_see.py", "scripts/gen2_see_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_see", ROOT / "scripts/gen2_see.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_see", m)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / sd.DOC).read_bytes()
    a = text.index("# 照眼睛走（W）· 设计第 3 稿".encode())
    assert hashlib.sha256(text[a: a + sd.DESIGN_BYTES]).hexdigest() == sd.DESIGN_SHA256 == st.SHA == "f57c95e244abbcd8948da0fcf924ff51026c2e344951ea10031f5c0133748e1a" and sd.DESIGN_BYTES == st.BYTES == 17395
    assert text[:a].decode().rstrip().endswith("---") and text[a + sd.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_numbers_are_the_registered_ones():
    num = st.rules()
    assert (still.BEAT, still.PLAIN, still.SEARCH, sd.SLOW) == (num.beat, num.plain, num.search, num.slow) == (50, 20, 140, 100) and (still.GRID, still.SAME, still.GROW) == (num.grid, num.same, 2) and still.SPARE == 4
    assert (sd.NEAR, sd.HOLD, sd.LOST, sd.STAY, sd.LIMIT) == (num.near, num.hold, num.lost, num.stay, num.limit) == (0.03, 12, 10, 20, 300) and sd.HOLD == confirm_rules.HOLD_STEPS and (confirm_rules.WINDOW, confirm_rules.MAJORITY) == (5, 3)
    assert num.lines == {"一": -5, "二": 10, "三": -5, "四": 2} and (float(num.share), num.many, num.of, num.stop, float(num.behind)) == (0.95, 480, 600, 38, 0.01) and st.SEED_DRAW == 20271231
    assert sd.Z == num.z == 0.9023145976636141 and sd.UNDER[:2] == num.under and np.isclose(np.linalg.norm(sd.Q), 1, atol=1e-12)
    text = (ROOT / sd.DOC).read_text()
    assert all(f"{n:,}" in text for n, _ in sd.SEALS.values()) and all(p in text for p in sd.SEALS)


def test_lists():
    X, mine = st.registered(), [t for b in sd.BATCHES for t in sd.tasks(b)]
    assert [(x["path"], x["batch"], x["cell"], x["arm"], x["episode"]) for x in X] == [(sd.path(t), t["batch"], t["cell"], t["arm"], t["episode"]) for t in mine] and len({x["path"] for x in X}) == 1700
    assert all(t["seed"] == 309000 + t["episode"] and t["start"] == t["episode"] % 50 and t["scene"] == 8 for t in mine) and {t["slow"] for t in mine if t["arm"] == "late"} == {100} and {t["slow"] for t in mine if t["arm"] != "late"} == {0}
    assert {x["old"] for x in X if x["cell"] == "slide" and x["batch"] == "check" and x["arm"] == "twice"} == {f"runs/gen2_again/main/steps/carry00_walk_i09_ep{e:03d}.npz" for e in range(10)} and sum(x["old"] is not None for x in X) == 610
    assert sum(sd.early(t) for t in mine) == 30 and sd.JOBS == {"eye": 4, "blind": 14}


def test_hand_worked_cases():
    assert [a for a, ok, _ in syn.by_hand() if not ok] == []


def test_every_deliberate_error_is_caught():
    got = syn.faults(3)
    assert [(a, b) for a, b, ok in got if not ok] == [] and sum("什么都没弄错" in a for a, _, _ in got) == 11
    said = {a for a, _, _ in got}
    assert {"高度没对齐", "拿真值当眼睛的", "早到一步", "晚到一步", "没有新的到也报", "脚印用了上一帧的", "对不上也报", "谓词漏进规则乙", "报完没停", "停的时候张了爪", "拿起来以前就按没了停", "编号错位", "读错了对照"} <= said and any(a.startswith("旧的当新鲜") for a in said)      # 设计第 8 节第 9 条的每一种


def test_spills_are_counted_as_in_p():
    r = np.random.default_rng(5)
    q = r.standard_normal((200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    assert np.allclose([st.lean(a, b) for a, b in zip(q[:100], q[100:])], [float(wt.lean(a, b[None])[0]) for a, b in zip(q[:100], q[100:])], atol=1e-9)


def test_the_old_classes_are_not_touched():
    """只在外面套一层：Swap 只有这几样，Follow、Walk 自己的一个没盖住；别的旧文件也没有跟着改。"""
    own = {n for n in vars(se.Swap) if not n.startswith("__")}
    assert own == {"note", "reset", "observe"} and se.SeeFollow.__mro__[1:3] == (se.Swap, ag.Follow) and se.SeeWalk.__mro__[1:3] == (se.Swap, wk.Walk) and "note" not in vars(ag.Follow) and "note" not in vars(wk.Walk)


def test_nothing_else_uses_it():
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"perception\.still|perception import still|evaluation import see\b|evaluation\.see\b|see_(?:design|stats|synth)\b|gen2_see", p.read_text())}
    assert used <= MINE | {"src/cerebel/evaluation/shape_design.py", "src/cerebel/evaluation/shape_run.py", "src/cerebel/evaluation/shape_stats.py", "src/cerebel/evaluation/shape_synth.py", "scripts/gen2_shape.py",      # 认整个形状（X）：第二版，别的照用
                            "src/cerebel/evaluation/pair_design.py", "src/cerebel/evaluation/pair_run.py", "src/cerebel/evaluation/pair_stats.py", "src/cerebel/evaluation/pair_synth.py", "scripts/gen2_pair.py", "scripts/gen2_pair2.py"}      # 碗也靠看（Y）、第二版（Y2）：规则乙、裁判、换状态、存法照用


def test_the_judge_stays_outside():
    """中间层、手上的数、规则乙都没有谓词、接触的口子；play 里不碰裁判；眼睛只拿得到图和标定。"""
    for c in (se.Feed, se.Rule, se.Swap):
        words = {n.attr for n in ast.walk(ast.parse(inspect.getsource(c))) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(ast.parse(inspect.getsource(c))) if isinstance(n, ast.Name)}
        assert not words & {"check", "judge", "contact", "physics", "scene", "goal"}, c
    play = inspect.getsource(se.play)
    assert "judge" not in play and "scene" not in play and "check" not in play and "rule.push(raw[\"state\"] if raw_rule else inner.state" in play
    assert set(inspect.signature(se.Feed.__init__).parameters) == {"self", "by_eye", "row"} and set(inspect.signature(se.Rule.push).parameters) == {"self", "state", "grip", "new", "good"}


def test_the_checking_side_is_written_separately():
    tree = lambda p: ast.walk(ast.parse((ROOT / p).read_text()))
    imported = lambda p: {f"{n.module}.{a.name}" for n in tree(p) if isinstance(n, ast.ImportFrom) for a in n.names} | {a.name for n in tree(p) if isinstance(n, ast.Import) for a in n.names}
    assert not {x for x in imported("src/cerebel/evaluation/see_stats.py") if x.startswith("cerebel")}
    assert {x.split(".")[0] for x in imported("scripts/gen2_see_recount.py")} == {"argparse", "json", "math", "collections", "fractions", "multiprocessing", "pathlib", "numpy"}


def test_steps_refuse_out_of_order(script, monkeypatch):
    with pytest.raises(SystemExit, match="合成检查还没有过"):
        script.run("check", 1)
    (script.BASE / "synth").mkdir()
    (script.BASE / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="改过代码"):
        script.run("check", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    for name, need in (("first", "check"), ("main", "first"), ("gone", "first"), ("none", "first")):
        with pytest.raises(SystemExit, match=f"{need} 那一关还没有过"):
            script.run(name, 1)


def test_picks_for_the_figures(script):
    row = lambda b, c, e, **kw: {"batch": b, "cell": c, "arm": "see", "episode": e, "changed": 50, "steps": 90, "event": "放好了", "right": True, "wrong": None} | kw
    base = [row("main", c, 200) for c in st.CELLS] + [row("gone", "here", 200, event="盘子不见了", steps=62)]
    got = script.chosen(base)
    assert [(r and (r["batch"], r["cell"]), n) for r, n, _ in got] == [(("main", c), n) for c in st.CELLS for n in (50, 90)] + [(None, None), (("gone", "here"), 62)]
    bad = [row("main", "slide", 210, right=False, wrong="报早了"), row("main", "here", 390, right=False, wrong="报早了"), row("main", "moved", 201, right=False, wrong="手还碰着")]
    got = script.chosen([dict(base[0], event="没报"), *base[1:3], dict(base[3], event="没报"), *bad])
    assert [(r["cell"], r["episode"], n) for r, n, _ in got] == [("here", 200, 50), ("here", 200, None), ("moved", 200, 50), ("moved", 200, 90), ("slide", 200, 50), ("slide", 200, 90), ("here", 390, 90), ("moved", 201, 90), ("here", 200, None)]
