"""边走边对（N，docs/gen2/walk.md）：设计原文不变；登记时写死的数、方向表、清单；核对那边的清单从设计原文读，和跑批的一样；类只收登记的那几样，关着走的就是原来的路；合成检查，跑的时候弄错、记录被改了、数法错了都查得出；
假批次从关着的到全部报表走完，弄错一处就停、不写报表；前一步没过、换了提交、旧记录变了的都拒绝；另写的重算脚本不导入 cerebel；没有装到别处。不需要 LIBERO。"""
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
from cerebel.evaluation import walk_design as wd
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation import walk_synth as syn
from cerebel.evaluation.stopgo import Sampled

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/evaluation/walk.py", "src/cerebel/evaluation/walk_design.py", "src/cerebel/evaluation/walk_stats.py", "src/cerebel/evaluation/walk_synth.py", "scripts/gen2_walk.py", "scripts/gen2_walk_recount.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_walk", ROOT / "scripts/gen2_walk.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_walk", m)                # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / wd.DOC).read_bytes()
    a = text.index("# 边走边对（简称 N）".encode())
    assert hashlib.sha256(text[a: a + wd.DESIGN_BYTES]).hexdigest() == wd.DESIGN_SHA256 == "24c8badbf81b9e1cf4a0a94dd090e91dc702e95416a34f1a10701c299701d885"
    assert text[:a].decode().rstrip().endswith("---") and text[a + wd.DESIGN_BYTES:].decode().lstrip().startswith("---")
    assert f"`{wd.SEAL_SHA}`".encode() in text and f"`{wd.SEAL}`".encode() in text and wd.SEALED == 6253      # 清单自己的校验值，登记里也写着


def test_numbers():
    assert (wd.GAIN, wd.KEEP, wd.GET, wd.PUSH, wd.DONE, wd.UNIT, wd.REACH) == (0.27, 0.6, 0.4, 0.4, 1e-9, 0.27 * 0.05, 0.05)
    assert (wt.RATE, wt.STAY, wt.GONE, wt.TOP_UP, wt.LITTLE, wt.ONE) == (wd.GAIN, wd.KEEP, wd.GET, wd.PUSH, wd.DONE, wd.UNIT)      # 两边各写各的，数一样
    assert wt.LINE == {"一": -5, "二": -5, "三": -3, "四": 2} and (wt.SEED_DRAW, wt.DRAWS, ad.STARTS, wt.INSTR) == (20270702, 10_000, 50, (1, 2, 7, 9)) and wt.picks().shape == (10_000, 4, 50)
    assert (wt.HALF, wt.CLOSE_ENOUGH, wt.FAR, wt.TIGHT, wt.COARSE, wt.SIDE) == (200, 0.001, 5.0, 1e-12, 0.002, -15.0) and (ad.LIFT, ad.GRIP_MIN, ad.BUMP_MM, ad.BUMP_DEG) == (0.03, 0.002, 20.0, 30.0) and wt.SCALE == {} and (wt.SUB, wt.LATE, wt.EXACT) == (25, 2, 1e-12)      # 最后三个是 2026-12-28 的补充：2 毫米的线（COARSE）没有动
    assert wt.KNOWN["碰倒"] == {"here #1": (11, 27), "here #2": (0, 0), "here #7": (24, 24), "here #9": (12, 22), "thing #1": (17, 23), "thing #2": (1, 8), "thing #7": (14, 20), "goal #7": (12, 13), "goal #9": (4, 11)}
    assert (wt.KNOWN["碰倒合起来"], wt.KNOWN["酒瓶"], wt.KNOWN["第二段是空的"], wt.KNOWN["原位·现在五类"], wt.KNOWN["#7 第二段碰着碗"]) == ((95, 148, 53), (200, 62, 38), 3, (0, 3, 77, 60, 1460), (333, 84))


def test_direction_table():
    """照 J 登记的公式取，每个键 400 行；J 有的那些逐个相同。"""
    T, J, W = 2 * np.pi * np.random.default_rng(20270401).random((11, 400, 2, 10)), json.loads(ad.TABLE.read_text()), wd.table()
    assert set(W) == set(J) == {"1_0", "2_0", "7_0", "7_1", "9_1"} and all(W[k] == T[int(k[0]), :, int(k[2])].tolist() for k in W) and all(W[k][:len(v)] == v for k, v in J.items())
    assert {k: len(v) for k, v in J.items()} == {"1_0": 200, "2_0": 200, "7_0": 200, "7_1": 400, "9_1": 200} and "align_table" not in (ROOT / "src/cerebel/evaluation/walk.py").read_text()
    assert wd.angles(9, ad.GOAL, 399) == T[9, 399, 1].tolist() and wd.angles(7, ad.THING, 250) == T[7, 250, 0].tolist()


def test_lists():
    X = wt.registered()
    n = {b: [x for x in X if x["batch"] == b] for b in wd.BATCHES}
    assert {b: len(v) for b, v in n.items()} == {"off": 40, "again": 20, "align": 1000, "walk": 3600} and len({x["path"] for x in X}) == 4660 and wt.CELLS == wd.CELLS
    assert {"walk/steps/goal_walk_i07_ep399.npz", "align/steps/thing_align_i02_ep200.npz", "again/steps/goal_align_i09_ep165.npz", "off/steps/here_now_i01_ep009.npz"} <= {x["path"] for x in X} and "align/steps/thing_align_i02_ep199.npz" not in {x["path"] for x in X}
    run = {f"{b}/{t['file']}": t for b in wd.BATCHES for t in wd.tasks(b)}
    assert set(run) == {x["path"] for x in X} and all((run[x["path"]]["instr"], run[x["path"]]["episode"], run[x["path"]]["layout"], run[x["path"]]["way"]) == (x["instr"], x["episode"], x["layout"], x["way"]) for x in X)
    assert all(t["seed"] == 300_000 + 1000 * t["instr"] + t["episode"] and t["start"] == t["episode"] % 50 and t["arm"] == "A" and t["t"] is None for t in run.values())
    old = [wt.old_path(*z) for z in ((ad.THING, ad.ALIGN, 1, 199), (ad.THING, ad.ALIGN, 1, 200), (ad.GOAL, ad.NOW, 7, 250), (ad.HERE, ad.STOP, 9, 200), (ad.HERE, ad.NOW, 9, 399))]
    assert old == ["runs/gen2_align/moved/steps/thing_align_i01_ep199.npz", None, None, None, "runs/gen2_align/here/steps/here_now_i09_ep399.npz"]


def test_the_class_gets_no_displacement_and_is_used_nowhere_else():
    P = inspect.signature(syn.wk.Walk.__init__).parameters
    assert list(P) == ["self", "inner", "thing", "goal", "old", "on", "kw"] and P["on"].default is False
    assert not {"pause", "offset", "moved", "layout"} & set(inspect.getsource(syn.wk.Walk).replace("(", " ").replace(".", " ").split())      # 从来不喊停，也不知道挪没挪、挪了多少
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if "evaluation.walk" in (t := p.read_text()) or "import walk" in t} <= MINE | {"src/cerebel/evaluation/again.py", "src/cerebel/evaluation/again_design.py", "src/cerebel/evaluation/again_stats.py", "src/cerebel/evaluation/again_synth.py", "scripts/gen2_again.py", "src/cerebel/evaluation/late_stats.py", "src/cerebel/evaluation/late_synth.py", "scripts/gen2_late.py", "src/cerebel/evaluation/inflow.py", "src/cerebel/evaluation/inflow_stats.py", "src/cerebel/evaluation/inflow_synth.py", "scripts/gen2_inflow.py", "src/cerebel/evaluation/leave.py", "src/cerebel/evaluation/leave_stats.py", "scripts/gen2_leave.py", "src/cerebel/evaluation/elbow.py", "src/cerebel/evaluation/elbow_stats.py", "scripts/gen2_elbow.py", "src/cerebel/evaluation/plate.py", "src/cerebel/evaluation/see.py", "src/cerebel/evaluation/shape_design.py", "src/cerebel/evaluation/upper_run.py", "src/cerebel/evaluation/upper_stats.py", "scripts/gen2_upper.py", "src/cerebel/evaluation/pair_run.py"}      # 半路又挪（P）：Walk 的子类，核记录、数法照 N；看得晚、看得抖（Q）：核记录、数法照 N；接进流程（R）：摆场景、策略外壳、数法照 N；放完先退开（S）、看一眼肘（T）：策略外壳、数法照 N；看图认盘子（V）：当场拍照当年的 N 真跑；照眼睛走（W）：摆场景、策略外壳照 N，补偿只算两次那支是 Walk 的子类；碗也靠看（Y）：策略外壳照 N


def test_refuses_another_hand():
    """命令 ±1 不是 5 厘米的，账不能用：报错，不照旧跑。"""
    kit = syn.asyn.kit_of(syn.asyn.Route(9, 8))
    inner = lambda: Sampled(kit.policy, kit.cfg, kit.encode, lambda s: False)
    kw = {"thing": 0, "goal": ("obj_pos", (3,)), "old": ((0, 0), (0, 0)), "max_rot": 0.5, "atoms": {}}
    assert syn.wk.Walk(inner(), max_pos=0.05, **kw).on is False
    with pytest.raises(ValueError, match="账是照这只手量的"):
        syn.wk.Walk(inner(), max_pos=0.04, **kw)


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 11 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    keep = ad.STARTS, wt.DRAWS, wt.HALF, wt.J, dict(wt.KNOWN), wd.SEAL, wd.SEALED, wd.SEAL_SHA
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert (ad.STARTS, wt.DRAWS, wt.HALF, wt.J, wt.KNOWN, wd.SEAL, wd.SEALED, wd.SEAL_SHA) == keep and wt.SCALE == {} and script.BASE == tmp_path      # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("off", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    with pytest.raises(SystemExit, match="之后改过代码"):
        script.run("off", 1)
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    done = lambda *names: [((tmp_path / x).mkdir(exist_ok=True), (tmp_path / x / "plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))) for x in names]
    for name, before, lack in (("align", (), "off"), ("align", ("off",), "again")):
        done(*before)
        with pytest.raises(SystemExit, match=f"{lack} 还没有跑完|同一个提交"):
            script.run(name, 1)
    done("off", "again")
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("align", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    with pytest.raises(SystemExit, match="align 还没有跑完"):
        script.run("walk", 1)
    done("align")
    monkeypatch.setattr(script, "sealed", lambda: (["变了"], 3))
    for name in wd.BATCHES:
        with pytest.raises(SystemExit, match="旧记录变了"):
            script.run(name, 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    for bad in ("off", "again"):
        monkeypatch.setattr(script, "same_as_old", lambda name, bad=bad: name != bad)
        for name in ("align", "walk"):
            with pytest.raises(SystemExit, match="和旧记录不同"):
                script.run(name, 1)
    monkeypatch.setattr(script, "same_as_old", lambda name: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    with pytest.raises(SystemExit, match="golden"):
        script.run("walk", 1)


def test_the_supplement_changes_only_the_checkers(script, monkeypatch, tmp_path):
    """补充以后只许核对用的几个文件变；gen2_walk.py 里 run、worker 变了一个字也要说出来。核对、回放看重做的合成检查，不看旧的。"""
    now = (ROOT / "scripts/gen2_walk.py").read_text()
    names, was = [], [now]
    monkeypatch.setattr(script.batch, "git", lambda what, *a: "\n".join(names) if what == "diff" else was[0] if a[0].startswith("旧") else now)
    names[:] = sorted(script.CHECKERS)
    assert script.untouched("旧") == []
    names.append("src/cerebel/evaluation/walk.py")
    assert script.untouched("旧") == ["src/cerebel/evaluation/walk.py 变了"]
    names.pop()
    was[0] = now.replace("todo = sorted((t for t in load_json", "todo = sorted((t  for t in load_json")
    assert was[0] != now and script.untouched("旧") == ["worker 变了"]
    was[0] = now.replace('raise SystemExit("旧记录变了")', 'raise SystemExit("旧记录变了。")')
    assert was[0] != now and script.untouched("旧") == ["run 变了"]
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    for f in (script.verify, script.replay):
        with pytest.raises(SystemExit, match="还没有过"):
            f()


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_walk_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
