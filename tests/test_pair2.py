"""碗也靠看第二版（Y2，docs/gen2/pair2.md）：设计原文不变；清单、方向表、判据的线，跑批那边和核对那边（从文档读）一样；两个开关默认关着，关着就是 Y；Y 的那几份没有被换掉；合成检查：手算例，宽线，故意弄错的每一种都有一条抓得住；前一步没过、改过代码的都拒绝。不需要 LIBERO、显卡和看图模型。"""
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

from cerebel.evaluation import pair2_synth as syn
from cerebel.evaluation import pair_design, pair_run, pair_stats
from cerebel.evaluation.pair2_design import Y2 as yd
from cerebel.evaluation.pair2_run import R as yr
from cerebel.evaluation.pair2_stats import T as yt
from cerebel.perception import pair, pair_look

ROOT = Path(__file__).resolve().parents[1]
MINE = {*(f"src/cerebel/evaluation/pair2_{x}.py" for x in ("own", "design", "run", "stats", "synth")), "scripts/gen2_pair2.py", "scripts/gen2_pair2_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_pair2", ROOT / "scripts/gen2_pair2.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_pair2", m)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / yd.DOC).read_bytes()
    a = text.index("# 碗也靠看 · 第二版（Y2）· 设计草稿（第 2 稿）".encode())
    assert hashlib.sha256(text[a: a + yd.DESIGN_BYTES]).hexdigest() == yd.DESIGN_SHA256 == yt.SHA == "9db476dd834a5d2b74e5142358dc68bf7488a8b6f920f19a4c32c93f3ee4f98f" and yd.DESIGN_BYTES == yt.BYTES == 10113
    assert text[:a].decode().rstrip().endswith("---") and text[a + yd.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_lists_and_lines():
    X, mine = yt.registered(), [t for b in yd.BATCHES for t in yd.tasks(b)]
    key = lambda v: sorted((x["batch"], x["cell"], x["arm"], x["episode"]) for x in v)
    assert key(X) == key(mine) and {x["path"] for x in X} == {yd.path(t) for t in mine} and len({x["path"] for x in X}) == 1740
    assert all(t["seed"] == 309000 + t["episode"] and t["start"] == t["episode"] % 50 and t["near"] == (t["batch"] != "old") and t["whole"] == (t["arm"] in ("pair", "fed")) for t in mine)
    assert all(t["vector"] == yt.vector_of({"batch": t["batch"], "cell": t["cell"], "episode": t["episode"]}) for t in mine) and {t["vector"].split("/")[1] for t in mine if t["vector"]} == {"gen2_pair", "gen2_pair2"}
    assert [x["old"] for x in X if x["old"]] == [f"runs/gen2_pair/main/steps/{c}_truth_ep{e}.npz" for c in ("here", "moved", "slide") for e in range(800, 810)] and yd.JOBS == {"blind": 12, "eye": 3}
    num = yt.rules()
    assert num.lines == {"一": -5, "二": -5, "四": 2} and (float(num.share), num.many, num.of, num.off, float(num.part), num.run, num.stop) == (0.95, 450, 500, 10, 0.001, 5, 38) and num is pair_stats.rules() and (yt.SEED_DRAW, yt.SEED_ANGLE, yd.ANGLE_SEED) == (20290102, 20290101, 20290101)
    text = (ROOT / yd.DOC).read_text()
    assert all(f"{k:,}" in text and (own in text or own in (ROOT / "docs/gen2/pair.md").read_text()) for k, own in yd.SEALS.values())


def test_direction_table():
    """新编号照登记的式子重新生成来比；老编号就是 Y 的表。三张表、手的外框就是 Y 那两个文件。"""
    T = 2 * np.pi * np.random.default_rng(20290101).random((100, 2, 20))
    assert yd.table() == T.tolist() == yt.directions().tolist() and yd.angles("bowl", 900) == T[0, 0].tolist() and yd.angles("moved", 999) == T[99, 1].tolist() and yd.angles("moved", 805) == pair_design.angles("moved", 805) == yt.old_directions()[405].tolist()
    assert (yd.PLACES, yd.HAND) == (pair_design.PLACES, pair_design.HAND) and hashlib.sha256(yd.PLACES.read_bytes()).hexdigest() in (ROOT / yd.DOC).read_text()


def test_switches_are_off_unless_asked_for():
    """两个开关默认都关；Y 的清单里没有这两项；关着的眼睛打招呼的话和 Y 一样。"""
    assert pair.Mould.whole is False and [inspect.signature(f).parameters["whole"].default for f in (pair.One, pair_look.Eye, pair_look.main, pair_run.Link, pair_run.Rig.eye)] == [False] * 5
    assert not {"near", "whole"} & set(pair_design.task("main", "here", "pair", 800)) and 't.get("near")' in inspect.getsource(pair_run.play) and '{"whole": True} if whole else {}' in inspect.getsource(pair_look.main)


def test_y_itself_is_left_alone():
    """另载一份换的名字，没有换到大家用的那一份上。"""
    assert (pair_design.OUT, pair_design.START, pair_stats.OUT, pair_stats.SEED_DRAW, pair_stats.START) == ("runs/gen2_pair", 800, "runs/gen2_pair", 20280402, 800) and pair_run.yd is pair_design and yr.yd is yd and syn.old.yr is pair_run and syn.S.yr is yr and syn.S.yt is yt
    assert yt.brief is not pair_stats.brief and "twelve" not in inspect.getsource(pair_stats)


def test_hand_worked_cases():
    with syn.pretend():
        got = syn.by_hand()
    assert [(a, c) for a, ok, c in got if not ok] == [] and sum(a.startswith("宽线") for a, _, _ in got) == 11


def test_every_deliberate_error_is_caught():
    with syn.pretend():
        got = syn.faults(3)
    assert [(a, b) for a, b, ok in got if not ok] == [] and sum("什么都没弄错" in a for a, _, _ in got) == 26
    assert {"没见过的又扣了（照 Y 的老规矩打分）", "没有对应的没进分母", "不到三成的又记成 0", "规则乙报的那一步不查区域", "报的那一步查的是手补过的碗（张爪以后还接着补，两份才会不一样）", "报的那一步拿上一份查，不是最新那一份", "区域不成立就把数清零", "核对弄错：宽线用到了没走满的那个起点上", "核对弄错：当选的没走满、别的起点走满了，也给宽线", "核对弄错：一张的姿态从没对上的那一张取"} <= {a for a, _, _ in got}      # 设计第 6 节另加的每一种
    assert {"参考点没跟着转", "碗、盘子的参考点弄反", "手的点没去", "手的位姿用了下一张的", "圈外的也当没见过的数了", "补的时候搬了盘子", "张爪以后还在搬", "搬的时候从错的那一张算起", "转角没去掉", "别的东西漏了真值", "只看一样对上就报（盘子正好在要报的时候看不见）", "规则乙看了手补过的碗", "补和停用了场景认的拿起来", "滑盘子用了中间层认的拿起来"} <= {a for a, _, _ in got}      # Y 第 8 节第 10 条别的每一种


def test_predictions_follow_the_design():
    """十四条说的话逐字在设计第 7 节里。"""
    d, R = yt.design().decode(), {"五条": {k: {"diff": 0} for k in "一二四"}, "判": dict.fromkeys("一二三四五", True), "五格合起来": {"看图": {"说对": 470, "报了": 480}}, "半路没了": {t: {"停对": 40, "报放好了": 0} for t in yt.THING}, "看图五格": {"误停": [0] * 6} | {t: {"超过 10 毫米": 1, "对上了": 50000, "最长连着超过": 3} for t in yt.THING}}
    got = yt.predictions(R, True)
    assert len(got) == 14 and all(any(line.startswith(f"{i}. {said}") for line in d.split("【Claude】" if who == "Claude" else "【Astra】")[1].split("\n")) for who, i, said, _, _ in got) and all(ok for *_, ok in got)
    R["看图五格"]["误停"] = [0] * 4
    assert [(w, i) for w, i, *_, ok in yt.predictions(R, True) if not ok] == [("Astra", 7)]


def test_nothing_else_uses_it():
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"pair2_|gen2_pair2", p.read_text())}
    assert used <= MINE


def test_the_recount_stands_alone():
    tree = ast.walk(ast.parse((ROOT / "scripts/gen2_pair2_recount.py").read_text()))
    assert {n.module.split(".")[0] if isinstance(n, ast.ImportFrom) else n.names[0].name.split(".")[0] for n in tree if isinstance(n, (ast.Import, ast.ImportFrom))} == {"argparse", "json", "math", "collections", "fractions", "multiprocessing", "pathlib", "numpy"}


def test_steps_refuse_out_of_order(script, monkeypatch):
    monkeypatch.setattr(script, "Y_PLAN", script.BASE / "y.json")
    (script.BASE / "y.json").write_text(json.dumps({"places": script.digest_of(yd.PLACES), "hand": script.digest_of(yd.HAND)}))
    with pytest.raises(SystemExit, match="合成检查还没有过；编码共用还没有定；离线对一遍还没有过"):
        script.run("old", 1)
    for d in ("synth", "logs"):
        (script.BASE / d).mkdir()
    (script.BASE / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    (script.BASE / "logs/share.json").write_text('{"use": true, "commit": "x"}')
    (script.BASE / "logs/offline.json").write_text('{"passed": false, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="合成检查之后改过代码：先重做；编码共用之后改过代码：先重做；离线对一遍还没有过"):
        script.run("old", 1)
    (script.BASE / "logs/offline.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    monkeypatch.setattr(script, "card", lambda *a, **k: ["1, 别的程序, 9"])
    for name, need in (("time", "old 还没有跑完"), ("time", "显卡上有别的程序"), ("offsets", "old 那一关还没有过"), ("truth", "offsets 还没有跑完"), ("ideal", "truth 还没有跑完"), ("check", "ideal 还没有跑完"), *((b, "one 那一关还没有过") for b in ("pair", "gone_bowl", "gone_plate", "none_bowl", "none_plate"))):
        with pytest.raises(SystemExit, match=need):
            script.run(name, 1)
    (script.BASE / "gate_one.json").write_text('{"passed": false}')
    with pytest.raises(SystemExit, match="one 那一关还没有过"):      # 关一没过：停，不往下跑
        script.run("pair", 1)
    (script.BASE / "y.json").write_text('{"places": "别的", "hand": "别的"}')
    with pytest.raises(SystemExit, match="不是 Y 跑批用的那一份"):
        script.run("old", 1)


def test_the_worker_turns_the_scoring_on_and_numbers_stay_hidden(script):
    assert "rig.eye(log, decided(), whole=True)" in inspect.getsource(script.worker) and "yr.run(" in inspect.getsource(script.worker)
    row = lambda c, **kw: {"batch": "main", "cell": c, "arm": "pair", "episode": 900, "lift": 50, "steps": 90, "event": "放好了"} | kw
    got = script.chosen([row("here"), row("bowl", event="没报", steps=300), row("reach", lift=None), row("moved", event="碗不见了", steps=40), row("slide", event="没看到碗", steps=0, lift=None)])
    assert [n for _, n, _ in got] == [50, 90, 50, None, None, 90, 50, 40, None, None] and len(got) == 10
    said = script.wide_line({"宽线": [["main/a.npz", "plate", 148, "pos", 0.0016]], "走满": {"bowl": [["a", [3, 4]], ["b", [5]]], "plate": [["a", [148]]]}})
    assert "碗 3 张、2 局，盘子 1 张、1 局" in said and "盘子 pos 1 张（最多差 0.0016 毫米，main/a.npz 第 148 张）" in said and "一张都没有" in script.wide_line({"宽线": [], "走满": {"bowl": [], "plate": []}})
