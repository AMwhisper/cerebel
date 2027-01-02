"""碗也靠看（Y，docs/gen2/pair.md）：设计原文不变；登记时写死的数、清单、方向表、外框、封存清单，跑批那边和核对那边（从文档读）一样；对形状改过的几个常数和设计的文字一样；默认不装，没有别的地方用它；旧的类没有改；眼睛只收图、深度、标定、名字、外框、参考点、手自己的。
合成检查：手算例，故意弄错的每一种都有一条抓得住；复算那份不导入 cerebel；前一步没过、改过代码的、编码共用没定的、三张表没量的都拒绝。不需要 LIBERO、显卡和看图模型。"""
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
from cerebel.evaluation import pair_design as yd
from cerebel.evaluation import pair_run as yr
from cerebel.evaluation import pair_stats as yt
from cerebel.evaluation import pair_synth as syn
from cerebel.evaluation import plate as pl
from cerebel.evaluation import see as se
from cerebel.evaluation import shape_design as xd
from cerebel.perception import look, pair, pair_look, place, shape, shape_look

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/perception/pair.py", "src/cerebel/perception/pair_look.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("pair_design", "pair_run", "pair_stats", "pair_synth")), "scripts/gen2_pair.py", "scripts/gen2_pair_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_pair", ROOT / "scripts/gen2_pair.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_pair", m)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / yd.DOC).read_bytes()
    a = text.index("# 碗也靠看（Y）· 设计草稿（第 3 稿）".encode())
    assert hashlib.sha256(text[a: a + yd.DESIGN_BYTES]).hexdigest() == yd.DESIGN_SHA256 == yt.SHA == "c8a31136fe33367e155b15c9fbd16f27f311bff7581fe38ba42715db644c269c" and yd.DESIGN_BYTES == yt.BYTES == 22395
    assert text[:a].decode().rstrip().endswith("---") and text[a + yd.DESIGN_BYTES:].decode().lstrip().startswith("---")


def test_numbers_are_the_registered_ones():
    num, d = yt.rules(), yt.design().decode()
    assert num.lines == {"一": -5, "二": -5, "四": 2} and (float(num.share), num.many, num.of, num.off, float(num.part), num.run, num.stop) == (0.95, 450, 500, 10, 0.001, 5, 38) and (yt.SEED_DRAW, yt.SEED_ANGLE, yd.ANGLE_SEED) == (20280402, 20280401, 20280401)
    assert (num.seen, float(num.loose), float(num.grip), num.wrong, float(num.behind), num.ideal) == (99, 0.01, 0.9, 1, 0.01, -5)      # 关一
    n = lambda p: tuple(float(v) for v in re.search(p, d).groups())
    assert (pair.ROUNDS, shape.ROUNDS) == n(r"最多 (\d+) 轮（X 是 (\d+)）") and (pair.STIFF, shape.STIFF) == n(r"转角的阻尼 (\d+)（X 是 (\d+)）") and (pair.STILL, pair.STEADY) == n(r"平移不到 ([\d.]+) 毫米而且转角不到 ([\d.]+) 弧度就停") and (pair.MOST, shape.MOST) == n(r"最多取 (\d+) 个点（X 是 (\d+)）")
    assert "对得上的还得占全部的三成" in d and "对得上不到九成" in d and (pair.SOME, pair.GOOD, pair.ENOUGH, pair.NEAR, pair.HIT) == (0.3, 0.9, 0.6, 10, 2)
    assert (pair.PLAIN, pair.SEARCH) == (num.plain, num.search) == (40, 160) and pair.BEAT == num.beat == 50 and num.lost == se.sd.LOST == 10 and num.drop == yd.DROP == 11
    assert num.under == {0: yd.UNDER[yd.BOWL], 3: yd.UNDER[yd.PLATE]} and yd.UNDER[yd.PLATE] == se.sd.UNDER and yd.NAMES == (pl.pd.NAMES[0], pl.pd.TARGET)
    text = (ROOT / yd.DOC).read_text()
    assert all(f"{k:,}" in text and own in text for k, own in yd.SEALS.values()) and all(v in text for v in yd.DATA.values())


def test_lists():
    X, mine = yt.registered(), [t for b in yd.BATCHES for t in yd.tasks(b)]
    key = lambda v: sorted((x["batch"], x["cell"], x["arm"], x["episode"]) for x in v)
    assert key(X) == key(mine) and {x["path"] for x in X} == {yd.path(t) for t in mine} and len({x["path"] for x in X}) == 1740
    assert all(t["seed"] == 309000 + t["episode"] and t["start"] == t["episode"] % 50 and t["scene"] == 8 and t["way"] == "again" for t in mine)
    assert all(t["vector"] == yt.vector_of({"batch": t["batch"], "cell": t["cell"], "episode": t["episode"]}) for t in mine) and {t["vector"].split("/")[1] for t in mine if t["vector"]} == {"gen2_shape", "gen2_pair"}
    assert [x["old"] for x in X if x["old"]] == [f"runs/gen2_shape/main/steps/{c}_truth_ep{e:03d}.npz" for c in ("here", "moved", "slide") for e in range(400, 410)] and yd.JOBS == {"blind": 14, "eye": 3}
    parts, order = [t for p in yd.PARTS for t in yd.part(p)[1]], list(yd.PARTS)
    assert key(parts) == key(mine) and all(len({yd.group(t) for t in yd.part(p)[1]}) == 1 for p in yd.PARTS) and order.index("offsets") < min(order.index(p) for p in ("truth", "ideal", "check", "pair"))
    assert yd.located(yd.task("main", "reach", "pair", 805), "别处")["vector"] == "别处/main/steps/bowl_truth_ep805.npz" and yd.task("old", "slide", "truth", 405) | {"file": 0, "hide": 0, "slow": 0} == xd.task("main", "slide", "truth", 405) | {"batch": "old", "file": 0, "hide": 0}
    assert len(yd.demos()) == 48 and not {"demo_32", "demo_38"} & set(yd.demos()) and yd.ref_path("demo_7") == "ref/steps/demo_07.npz"


def test_direction_table_and_hand_boxes():
    """方向照登记的式子重新生成来比，老编号照 X 的表；外框一个数都没有舍入，就是单子写的那一份。"""
    T = 2 * np.pi * np.random.default_rng(20280401).random((100, 2, 20))
    assert yd.table() == T.tolist() == yt.directions().tolist() and yd.angles("bowl", 800) == T[0, 0].tolist() and yd.angles("moved", 899) == T[99, 1].tolist() and yd.angles("moved", 405) == xd.angles(405) == yt.old_directions()[5].tolist()
    assert hashlib.sha256(yd.HAND.read_bytes()).hexdigest() == "4416b399f661e007dd5283b9b15bc5f3eef5a9c30ce7e8bc68748d3ebcce01bb" in (ROOT / yd.DOC).read_text() and np.shape(yd.boxes()) == (3, 2, 3)


def test_the_three_tables(script):
    """三张表量过以后：碗、盘子的朝向和 W 的老地方一样的量法；参考点和小克离线量的每一项差不超过 3 毫米。没量以前不许开跑。"""
    if not yd.PLACES.exists():
        pytest.skip("三张表还没有量")
    p = yd.places()
    assert len(p["条"]) == 48 and np.abs(np.array(p["c"]) - script.MINE_C).max() <= 3 and np.abs(np.array(p["Q0"][1]) - se.sd.Q).max() < 1e-12 and np.isclose(p["obj_pos"][3][2], se.sd.Z, atol=1e-15) and p["从哪来"] == yd.DATA
    assert np.shape(p["obj_pos"]) == (4, 3) and np.shape(p["obj_quat"]) == (4, 4) and np.shape(p["site_pos"]) == (7, 3) and np.shape(p["fixture_qpos"]) == (4,)


def test_hand_worked_cases():
    with syn.pretend():
        assert [(a, c) for a, ok, c in syn.by_hand() if not ok] == []


def test_every_deliberate_error_is_caught():
    with syn.pretend():
        got = syn.faults(3)
    assert [(a, b) for a, b, ok in got if not ok] == [] and sum("什么都没弄错" in a for a, _, _ in got) == 24 and sum(a.startswith("例外没有放宽别处") for a, _, _ in got) == 11
    assert {"参考点没跟着转", "碗、盘子的参考点弄反", "手的点没去", "手的位姿用了下一张的", "没见过的没扣", "圈外的也当没见过的扣了", "补的时候搬了盘子", "张爪以后还在搬", "搬的时候从错的那一张算起", "转角没去掉", "别的东西漏了真值", "只看一样对上就报（盘子正好在要报的时候看不见）", "规则乙看了手补过的碗", "补和停用了场景认的拿起来", "滑盘子用了中间层认的拿起来"} <= {a for a, _, _ in got}      # 设计第 8 节第 10 条的每一种


def test_the_two_ways_of_fitting_agree():
    """仓库里的和复算那份各写各的：同一串看，状态、起点、几轮一样，位置差不到 0.001 毫米；手混进来、慢慢歪、不够六成都走到。"""
    with syn.pretend():
        assert syn.turned_over(pair) == set() and syn.turned_over(pair, [syn.egg(), syn.dirty(syn.egg((10, 0, 0))), syn.egg((3, 2, 1), (5, 0, 0))]) == set()


def test_old_files_are_only_used():
    """旧的类没有改，只继承；眼睛的规矩两样走同一份代码。"""
    assert yr.Real.__mro__[1] is se.Real and yr.Mirror.__mro__[1] is se.Mirror and yr.Rig.__mro__[1] is se.Rig and yr.Link.__mro__[1] is pl.Link and yr.Hide.__mro__[1] is ag.Slide and yr.Tape.__mro__[1] is se.Tape
    assert pair.Mould.__mro__[1] is shape.Template and pair_look.Sam.__mro__[1] is shape_look.Sam and shape_look.Sam.__mro__[1] is look.Sam
    src = inspect.getsource(yr.play)
    assert "se.SeeFollow(inner" in src and "se.Rule(*rows)" in src and "feed.plain" in src and "scene" not in src and "slide_" not in src      # 中间层、规则乙拿不到场景认的拿起来
    assert not re.search(r"bowl|\bplate|碗|盘子", "".join(inspect.getsource(v) for v in (pair.One.look, pair.One.clean, pair.Mould, pair.Hand, pair_look.Eye.see)))      # 哪一条都不认东西是什么


def test_the_eye_never_gets_the_truth():
    for p in ("pair.py", "pair_look.py"):
        words = {n.id for n in ast.walk(ast.parse((ROOT / "src/cerebel/perception" / p).read_text())) if isinstance(n, ast.Name)}
        assert not words & {"episode", "cell", "truth", "batch", "lift"}, p
    assert pair_look.BEGIN == ({"do", "names", "targets", "fovy", "size"}, {"pos", "mat", "boxes", "centres"}) and pair_look.SEE == ({"do"}, {"rgb", "depth", "hand_pos", "hand_quat", "grip"})
    import io
    f = io.BytesIO()
    place.put(f, {"do": "see"}, rgb=np.zeros((2, 2, 3), np.uint8), depth=np.ones((2, 2), np.float32), hand_pos=np.zeros(3), hand_quat=np.array([0, 0, 0, 1.0]), grip=np.zeros(2), plate=np.zeros(3))
    with pytest.raises(ValueError, match="不收这样的消息"):
        pair_look.serve(None, io.BufferedReader(io.BytesIO(f.getvalue())), io.BytesIO())


def test_shared_features_follow_each_session():
    """共用的那份特征照各自会话的帧号放；谁先看谁算，后看的拿去用；各算各的时候不碰。"""
    calls = []

    class Cache:
        def __init__(self, who):
            self.who, self.kept = who, {}

        def cache_vision_features(self, k, v):
            calls.append((self.who, k, v))
            self.kept[k] = v

        def get_vision_features(self, k):
            return self.kept.get(k)

    class Session:
        def __init__(self, who, n):
            self.processed_frames, self.cache = dict.fromkeys(range(n)) or None, Cache(who)

    def follow(self, rgb):
        k = len(self.session.processed_frames or ())
        if self.session.cache.get_vision_features(k) is None:
            self.session.cache.kept[k] = f"{self.session.cache.who} 算的第 {k} 帧"
        self.session.processed_frames = dict.fromkeys(range(k + 1))
        return self.session.cache.kept[k], 0.0
    for share, want in ((True, [("盘子", 0, "碗 算的第 5 帧"), ("盘子", 1, "碗 算的第 6 帧")]), (False, [])):
        calls.clear()
        desk = pair_look.Desk(share)
        a, b = (pair_look.Sam.__new__(pair_look.Sam) for _ in range(2))
        for s, who, n in ((a, "碗", 5), (b, "盘子", 0)):
            s.desk, s.session = desk, Session(who, n)
        keep, shape_look.Sam.follow = shape_look.Sam.follow, follow
        try:
            for _ in range(2):
                desk.clear()
                got = [s.follow(None)[0] for s in (a, b)]
        finally:
            shape_look.Sam.follow = keep
        assert calls == want and got == (["碗 算的第 6 帧"] * 2 if share else ["碗 算的第 6 帧", "盘子 算的第 1 帧"])


def test_measuring_gives_zero_centres(script, monkeypatch):
    """量参考点的时候 c 给 0，别的时候读三张表；ref 那一步给的就是两行 0。"""
    monkeypatch.setattr(yr, "Mirror", lambda: None)
    monkeypatch.setattr(yr, "Link", lambda log, share: None)
    monkeypatch.setattr(yd, "places", lambda: {"c": [[1.0] * 3, [2.0] * 3]})
    rig = yr.Rig.__new__(yr.Rig)
    rig.eye(None, False, np.zeros((2, 3)))
    assert np.array_equal(rig.eyes.centres, np.zeros((2, 3))) and "rig.eye(log, use, np.zeros((2, 3)))" in inspect.getsource(script.ref)
    rig.eye(None, False)
    assert rig.eyes.centres == [[1.0] * 3, [2.0] * 3]


def test_nothing_else_uses_it():
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"perception\.pair|perception import .*\bpair|evaluation import pair_|evaluation\.pair_|gen2_pair", p.read_text())}
    assert used <= MINE | {*(f"src/cerebel/evaluation/pair2_{x}.py" for x in ("own", "design", "run", "stats", "synth")), "scripts/gen2_pair2.py", "scripts/gen2_pair2_recount.py"}      # 碗也靠看第二版（Y2）：另载一份，换清单、打开两个开关


def test_the_checking_side_is_written_separately():
    tree = lambda p: ast.walk(ast.parse((ROOT / p).read_text()))
    imported = lambda p: {f"{n.module}.{a.name}" for n in tree(p) if isinstance(n, ast.ImportFrom) for a in n.names} | {a.name for n in tree(p) if isinstance(n, ast.Import) for a in n.names}
    assert {x for x in imported("src/cerebel/evaluation/pair_stats.py") if x.startswith("cerebel")} == {"cerebel.evaluation.see_stats"}
    assert {x.split(".")[0] for x in imported("scripts/gen2_pair_recount.py")} == {"argparse", "json", "math", "collections", "fractions", "multiprocessing", "pathlib", "numpy"}


def test_steps_refuse_out_of_order(script, monkeypatch, tmp_path):
    places = tmp_path / "places.json"
    monkeypatch.setattr(yd, "PLACES", places)
    with pytest.raises(SystemExit, match="三张表还没有量"):
        script.run("old", 1)
    places.write_text("{}")
    with pytest.raises(SystemExit, match="合成检查还没有过"):
        script.run("old", 1)
    (script.BASE / "synth").mkdir()
    (script.BASE / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="共用不共用还没有定"):
        script.run("old", 1)
    (script.BASE / "logs").mkdir()
    (script.BASE / "logs/share.json").write_text('{"use": true, "commit": "x"}')
    monkeypatch.setattr(script, "same_but_places", lambda *a: False)
    with pytest.raises(SystemExit, match="合成检查之后改过代码.*改过三张表以外的代码"):
        script.run("old", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    monkeypatch.setattr(script, "same_but_places", lambda *a: True)
    monkeypatch.setattr(script, "card", lambda *a, **k: ["1, 别的程序, 9"])
    for name, need in (("time", "old 还没有跑完"), ("time", "显卡上有别的程序"), ("offsets", "old 那一关还没有过"), ("truth", "offsets 还没有跑完"), ("ideal", "truth 还没有跑完"), ("check", "ideal 还没有跑完"), *((b, "one 那一关还没有过") for b in ("pair", "gone_bowl", "gone_plate", "none_bowl", "none_plate"))):
        with pytest.raises(SystemExit, match=need):
            script.run(name, 1)
    (script.BASE / "gate_one.json").write_text('{"passed": false}')
    with pytest.raises(SystemExit, match="one 那一关还没有过"):      # 关一没过：停，不往下跑
        script.run("pair", 1)
    (script.BASE / "gate_one.json").write_text('{"passed": true}')
    with pytest.raises(SystemExit, match="关一过了"):
        script.stopped(1)


def test_the_two_commits_differ_only_by_the_tables(script, monkeypatch):
    said = {"out": ""}
    monkeypatch.setattr(script.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0, "stdout": said["out"]})())
    for out, ok in (("", True), ("src/cerebel/evaluation/pair_places.json\n", True), ("src/cerebel/evaluation/pair_places.json\nscripts/gen2_pair.py\n", False)):
        said["out"] = out
        assert script.same_but_places("x") is ok


def test_the_exception_is_one_episode_only(script, monkeypatch):
    """跑完以后加的例外（Jingqi 2027-01-01）：写死一局、一样、六栏、第 147 张起、0.05 毫米，报表里三个数；两份脚本里没有第二处。"""
    other = syn.script(syn.OTHER)
    assert other.LET == {"path": "main/steps/moved_pair_ep837.npz", "what": "plate", "from": 147, "columns": {"pos": (1e3, 0.05), "move": (1.0, 0.05), "turn": (100.0, 0.05), "fit": (1.0, 0.01), "three": (1.0, 0.01), "rounds": (1.0, 60)}}
    assert script.LET == ("/各支/盘子开局就挪 看图/盘子/差/最大", "/各支/盘子开局就挪 看图/盘子/绕竖轴量出来的飘了/最大", "/看图五格/盘子/绕竖轴量出来的飘了/最大") and syn.LET == ("moved", 837)
    assert {k: tol for k, _, tol in other.NEARLY} == {"pos": 1e-3, "spot": 1e-3, "area": 1e-6, "big": 1e-6, "move": 1e-3, "turn": 1e-5, "fit": 1e-9, "unseen": 1e-9, "three": 1e-9}      # 平常的线一条没动


def test_only_the_checking_side_changed_since_the_runs(script, monkeypatch):
    """几批的提交到现在：只许改核对那三个文件，入口脚本里跑的那几个函数逐字不变，开跑以前的合成检查是同一份代码的。"""
    now, said = (ROOT / "scripts/gen2_pair.py").read_text(), {}
    monkeypatch.setattr(script, "git", lambda *a: type("R", (), {"returncode": 0, "stdout": said["files"] if a[0] == "diff" else now if a[1].startswith("HEAD") else said["then"]})())
    monkeypatch.setattr(script, "same_but_places", lambda *a: said["same"])
    (script.BASE / "synth").mkdir()
    (script.BASE / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    good = {"files": "scripts/gen2_pair.py\nsrc/cerebel/evaluation/pair_synth.py\n", "then": now.replace("def settled(", "def unsettled("), "same": True}
    assert set(script.running(now)) == set(script.RUNS)
    for change, want in (({}, []), ({"files": "src/cerebel/perception/pair.py\n"}, ["跑完以后改过 src/cerebel/perception/pair.py"]), ({"then": now.replace("def worker(name, i, n):", "def worker(name, i, n, more=0):")}, ["跑的那几个函数变了：worker"]), ({"same": False}, ["开跑以前的合成检查不是这一份代码的"])):
        said.update(good | change)
        assert script.only_checks("aa") == want
    assert script.synth_at() == script.BASE / "synth/report.json"
    (script.BASE / "synth_837").mkdir()
    (script.BASE / "synth_837/report.json").write_text("{}")
    assert script.synth_at() == script.BASE / "synth_837/report.json"


def test_numbers_stay_hidden_and_picks(script):
    row = lambda c, **kw: {"batch": "main", "cell": c, "arm": "pair", "episode": 800, "lift": 50, "steps": 90, "event": "放好了"} | kw
    got = script.chosen([row("here"), row("bowl", event="没报", steps=300), row("reach", lift=None), row("moved", event="碗不见了", steps=40), row("slide", event="没看到碗", steps=0, lift=None)])
    assert [n for _, n, _ in got] == [50, 90, 50, None, None, 90, 50, 40, None, None] and len(got) == 10
    assert "json.dump" not in inspect.getsource(script.gate_one).split("passed = all")[1].split("print")[1].split("\n")[0] and json.loads(script.dump({"a": np.nan, "b": np.arange(2)})) == {"a": None, "b": [0, 1]} and "--share 用不用要明说" in inspect.getsource(pair_look)
