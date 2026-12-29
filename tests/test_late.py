"""看得晚、看得抖（Q，docs/gen2/late.md）：设计原文不变；登记时写死的数、清单、封存清单；核对那边的清单从设计原文读，和跑批的一样；类比 P 的只多收四样，不知道滑没滑，不挡住上一层的名字；晚 0、抖 0、不推就是 P 原样；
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
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import late as lt
from cerebel.evaluation import late_design as qd
from cerebel.evaluation import late_stats as qt
from cerebel.evaluation import late_synth as syn
from cerebel.evaluation import walk_stats as wt

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/evaluation/late.py", "src/cerebel/evaluation/late_design.py", "src/cerebel/evaluation/late_stats.py", "src/cerebel/evaluation/late_synth.py", "scripts/gen2_late.py"}
LOST = {(ad.THING, 1, e) for e in (112, 145, 371)}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_late", ROOT / "scripts/gen2_late.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_late", m)                # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / qd.DOC).read_bytes()
    a = text.index("# 看得晚、看得抖（简称 Q）".encode())
    assert hashlib.sha256(text[a: a + qd.DESIGN_BYTES]).hexdigest() == qd.DESIGN_SHA256 == "668532c47c5acbc88418f6179e31d4ddf72c1cfff82c176e26507380797e265f" and qd.DESIGN_BYTES == 17249
    assert text[:a].decode().rstrip().endswith("---") and text[a + qd.DESIGN_BYTES:].decode().lstrip().startswith("---")
    assert len(qd.SEALS) == 4 and all(f"`{p}`".encode() in text and f"`{sha}`".encode() in text and f"{n:,}".encode() in text for p, (n, sha) in qd.SEALS.items())      # 四份封存清单自己的校验值，登记里也写着


def test_numbers():
    assert qd.ARMS == {"zero": (0, 0, True, 10), "low": (2, 2, False, 400), "late2": (2, 0, False, 200), "jitter2": (0, 2, False, 200), "high": (4, 5, False, 200), "late4": (4, 0, False, 200), "jitter5": (0, 5, False, 200), "push4": (4, 0, True, 200)}
    assert qt.settings() == ({k: tuple(v) for k, v in qd.ARMS.items()}, {"here": None, "thing": 10, "goal": 0})      # 核对那边从设计原文读出来的，和跑批的一样
    assert (qd.NOISE_SEED, qd.REPORTS, qd.SEVEN, qd.SITE_OF, qd.HOLD_GAP, qd.HOLD_STILL) == (20270901, 1001, 7, (4, 4, 4, 4, 5, 5, 6), 0.002, 0.0005) and (qt.SEED_NOISE, tuple(qt.OWNER), qt.WIDE, qt.STEADY) == (20270901, qd.SITE_OF, 0.002, 0.0005)      # 两边各写各的，数一样
    E = np.random.default_rng([20270901, 7, 33]).standard_normal((1001, 7, 3))
    assert (lt.noise(7, 33) == E).all() and (qt.table(7, 33) == E).all()
    assert qt.LINE == {"一": ("lo", -5), "二": ("lo", -5), "三": ("hi", 2), "高一": ("lo", -5), "高二": ("lo", -5), "高三": ("hi", 2), "五": ("lo", 0)}
    assert (qt.SEED_DRAW, wt.DRAWS, ad.STARTS, qt.INSTR, qt.FEW, qt.STILL) == (20270902, 10_000, 50, (1, 2, 7, 9), 200, 100) and (qt.picks() == np.random.default_rng(20270902).integers(0, 50, (10_000, 4, 50))).all()
    assert (qt.SAME_MM, qt.SAME_RAD, qt.QUIET, qt.FAR_MM, qt.HAND_MM, qt.THING_MM, qt.FIRST_N, list(qt.LAGS)) == (1e-9, 1e-9, 0.001, 10.0, 2.0, 0.2, (1, 2, 3, 4), list(range(7))) and qt.SCALE == {}
    from cerebel.runtime import stall as rs
    assert (qt.STALL_N, qt.STALL_HAND, qt.STALL_THING, qt.STALL_JOINT) == (rs.STALL_WINDOW, rs.STALL_DIST, rs.STALL_OBJ_TOL, rs.STALL_JOINT_TOL)
    assert qt.KNOWN == {"P 主要的更新": {"thing #1": (395, 397), "thing #2": (330, 400), "thing #7": (285, 400), "goal #7": (324, 400), "goal #9": (388, 400)}, "N 原位": (1472, 1600), "J 原位照现在": (1376, 1600), "会重新认的": [[9, 91]]}


def test_lists():
    X = qt.registered(LOST)
    n = {b: sum(x["batch"] == b for x in X) for b in qd.BATCHES}
    assert n == {"zero": 90, "low": 3597, "rest": 10788} and len({x["path"] for x in X}) == len(X) == 14475 and qt.CELLS == tuple((a or "here", k) for a, k in qd.CELLS)
    assert {"zero/steps/here_again_i01_ep009.npz", "zero/steps/carry00_again_i09_ep000.npz", "low/steps/grab10_low_i02_ep399.npz", "rest/steps/carry00_push4_i07_ep199.npz", "rest/steps/here_jitter5_i09_ep000.npz"} <= {x["path"] for x in X}
    assert not {x["path"] for x in X} & {"low/steps/grab10_low_i01_ep371.npz", "rest/steps/grab10_high_i01_ep112.npz", "rest/steps/here_high_i01_ep200.npz"}
    run = {f"{b}/{t['file']}": t for b in qd.BATCHES for t in qd.tasks(b)}
    assert set(run) == {x["path"] for x in X} and all(run[x["path"]][c] == x[c] for x in X for c in ("instr", "episode", "way", "slide", "after", "see", "late", "jitter", "push"))
    old = {(t["slide"], t["instr"], t["episode"]): t for b in ("still", "main") for t in gd.tasks(b) if t["way"] == gd.AGAIN}
    assert all(t[c] == o[c] for t in run.values() for o in [old.get((t["slide"], t["instr"], t["episode"]))] if o for c in ("seed", "start", "scene", "arm", "layout", "after", "t", "way"))      # 种子、起点照 P 的同编号，故意重的
    assert all(t["file"] == old[t["slide"], t["instr"], t["episode"]]["file"] for t in run.values() if t["see"] == "zero")      # 零误差的，文件名也照 P
    assert [qt.exact_path(*z) for z in (("here", 9, 99), ("here", 9, 100), ("thing", 1, 399), ("goal", 7, 0))] == ["runs/gen2_again/still/steps/here_again_i09_ep099.npz", "runs/gen2_walk/walk/steps/here_walk_i09_ep100.npz", "runs/gen2_again/main/steps/grab10_again_i01_ep399.npz", "runs/gen2_again/main/steps/carry00_again_i07_ep000.npz"]
    assert [qt.beside_path(*z) for z in (("here", 1, 5), ("goal", 9, 5))] == ["runs/gen2_align/here/steps/here_now_i01_ep005.npz", "runs/gen2_again/main/steps/carry00_walk_i09_ep005.npz"]


def test_the_class_takes_four_things_more_and_knows_nothing_of_the_slide():
    P = inspect.signature(lt.Late.__init__).parameters
    assert list(P) == ["self", "inner", "lag", "sigma", "table", "push", "kw"] and issubclass(lt.Late, lt.ag.Follow)
    words = set(inspect.getsource(lt.Late).replace("(", " ").replace(".", " ").replace("[", " ").replace('"', " ").split())
    assert not {"pause", "offset", "layout", "after", "vector", "piece", "slide", "scene", "check", "is_done", "truth"} & words      # 从来不喊停，不知道滑没滑、滑多少，也不知道成没成
    assert {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if any(f"import late{w}" in (t := p.read_text()) or f"evaluation.late{w}" in t for w in ("\n", " ", "_design", "_stats", "_synth"))} <= MINE


def test_new_names_do_not_hide_the_old_ones():
    """Late 自己添的名字，P、N 和暂停那一层里一个都没有；接过来改的只有这几样。"""
    names = lambda c: {n for n in vars(c) if not n.startswith("__")} | {t.attr for f in ast.walk(ast.parse(inspect.getsource(c))) if isinstance(f, ast.Assign) for v in f.targets for t in (v.elts if isinstance(v, ast.Tuple) else [v]) if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"}
    old = set().union(*(names(c) for c in lt.Late.__mro__[1:] if c is not object))
    assert names(lt.Late) & old == {"reset", "observe", "look", "arrays"}


def test_nothing_late_nothing_shaken_nothing_carried_is_p(monkeypatch):
    """晚 0、抖 0：推开着、关着，都和 P 原样逐位相同。"""
    k, e = 9, 3
    with syn.door():
        base = syn.old_p(ad.GOAL, k, e)
        for push in (True, False):
            t = qd.task(k, e, "zero", ad.GOAL) | {"push": push}
            rec = syn.syn.play(t, syn.vector(ad.GOAL, k, e), how=lt, world=syn.air(k, e), policy=syn.route(k, e))
            assert not [c for c in base if c != "meta" and not wt.hs.same(base[c], rec[c])] and set(rec) - set(base) == {*qt.SEEN_COLUMNS, "late_won", *(qt.PUSH_COLUMNS if push else ())}


def test_the_table_is_never_added_when_nothing_shakes():
    """抖是 0 就是不加，不是加 0：−0.0 还是 −0.0。"""
    m = object.__new__(lt.Late)
    m.lag, m.sigma, m.table, m.count = 1, 0.0, None, 0
    s = {k: -np.zeros((2, 3)) for k in lt.LAGGED} | {k: np.ones(2) for k in ("eef_pos", "eef_quat", "gripper_qpos")}
    m.tape = syn.syn.ag.deque([s] * 2, maxlen=2)
    out = lt.Late.see(m, s)
    assert np.signbit(out["obj_pos"]).all() and np.signbit(out["site_pos"]).all() and out["obj_pos"] is not s["obj_pos"]


def test_synthetic_checks():
    res = syn.items()
    assert len(res) == 6 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    look = lambda: (ad.STARTS, wt.DRAWS, wt.HALF, gt.FEW, qt.FEW, gt.N, gt.J, qt.P, dict(qt.KNOWN), dict(script.SEALS), syn.syn.ag.NEAR, gt.BY_HAND, dict(gt.SCALE), dict(qt.SCALE), script.BASE)
    keep = look()
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert look() == keep                                           # 缩小的规模、改小的门用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("zero", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    for go in (lambda: script.run("zero", 1), script.verify):
        with pytest.raises(SystemExit, match="之后改过代码"):
            go()
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    for name, lack in (("low", "zero"), ("rest", "low")):
        monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
        with pytest.raises(SystemExit, match=f"{lack} 还没有跑完"):
            script.run(name, 1)
        (tmp_path / lack).mkdir()
        (tmp_path / lack / "plan.json").write_text(json.dumps({"tasks": [], "commit": "别的提交"}))
        monkeypatch.setattr(script.batch, "head", lambda: "现在的提交")
        with pytest.raises(SystemExit, match="同一个提交"):
            script.run(name, 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    monkeypatch.setattr(script, "sealed", lambda: (["变了"], 3))
    for name in qd.BATCHES:
        with pytest.raises(SystemExit, match="旧记录变了"):
            script.run(name, 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    monkeypatch.setattr(script, "first_look", lambda: False)
    for name in ("low", "rest"):
        with pytest.raises(SystemExit, match="没有核过"):
            script.run(name, 1)
    monkeypatch.setattr(script, "first_look", lambda: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    for name in ("low", "rest"):
        with pytest.raises(SystemExit, match="golden"):
            script.run(name, 1)


def test_the_recount_is_written_separately():
    tree = ast.parse((ROOT / "scripts/gen2_late_recount.py").read_text())
    used = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
