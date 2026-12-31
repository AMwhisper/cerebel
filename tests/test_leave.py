"""放完先退开（S，docs/gen2/leave.md）：设计原文不变；登记时写死的数、清单、封存清单、判据、预测；核对那边的数和清单从设计原文、登记读，和跑批的一样；默认不装，没有别的地方用它；移位器和中间层那两个子类不认物体、不认句子、没有默认值，没有挡住旧的名字。
合成检查；三种边上的情形两份统计程序都和手算的一样；假批次从头走到报表，弄错一处就停、不写报表；前一步没过、换了提交、旧记录变了的都拒绝；另写的重算脚本不导入 cerebel。不需要 LIBERO。"""
import ast
import dataclasses
import hashlib
import importlib.util
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import entry_rig as rg
from cerebel.evaluation import leave as lv
from cerebel.evaluation import leave_design as ld
from cerebel.evaluation import leave_flow as lf
from cerebel.evaluation import leave_stats as lt
from cerebel.evaluation import leave_synth as syn
from cerebel.evaluation.entry_flow import ENTRY
from cerebel.runtime import leave as rl
from cerebel.runtime import middle, pickwait, reposition

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/runtime/leave.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("leave_flow", "leave", "leave_design", "leave_stats", "leave_synth")), "scripts/gen2_leave.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_leave", ROOT / "scripts/gen2_leave.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_leave", m)               # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / ld.DOC).read_bytes()
    a = text.index("# 放完先退开（简称 S）".encode())
    assert hashlib.sha256(text[a: a + ld.DESIGN_BYTES]).hexdigest() == ld.DESIGN_SHA256 == "d2b5f7a820a1b884f8b15d00e1ee84866b525bbc3d5984be7123148a5ef38b40" and ld.DESIGN_BYTES == 20263
    assert text[:a].decode().rstrip().endswith("---") and text[a + ld.DESIGN_BYTES:].decode().lstrip().startswith("---")
    ((path, (n, own)),) = ld.SEAL.items()
    assert all(x.encode() in text for x in (path, own, f"{n:,}"))


def test_numbers():
    ways, script_ = lt.rules()
    assert set(ways) == set(lf.WAYS) == {"now", "leave", "open", "half"}
    for w, a in lf.WAYS.items():
        b = ways[w]
        assert (a.up, a.to, a.least, a.near, a.wide, a.open_steps, a.steps) == (b.up, b.to, b.least, b.near, b.wide, b.let, b.most), w      # 核对那边从登记读出来的，和跑的一样
    assert dataclasses.astuple(lf.AWAY) == (0.10, 0.10, 0.05, 0.005, 0.07, 15, 30) and (lf.WAYS["now"].up, lf.WAYS["open"].to, lf.WAYS["half"].to) == (0.0, 0.0, 0.06)
    assert script_ == {"pause": ld.PAUSE, "tail": ld.TAIL, "most": ld.MOST} == {"pause": 80, "tail": 20, "most": 980}
    assert (lt.SEED_DRAW, lt.DRAWS, lt.SCENES, ad.STARTS, lt.STOP_LINE, lt.SCALE) == (20271230, 10_000, (1, 2, 3, 8, 9, 10), 50, -8, {}) and (lt.picks() == np.random.default_rng(20271230).integers(0, 50, (10_000, 6, 50))).all()
    text = lt.DOC.read_text()
    part, run = text[text.index("## 5. 怎么算"): text.index("## 6. 核对")], text[text.index("## 4. 跑什么"): text.index("## 5. 怎么算")]
    for i, (end, most) in lt.LINE.items():                          # 线照设计原文
        row = re.search(rf"\| {i}、[^|]*\| [^|]*\| (下|上)界 ([><]) ([−+]\d+)", part)
        assert (row[1], row[2], int(row[3].replace("−", "-"))) == ({"lo": "下", "hi": "上"}[end], {"lo": ">", "hi": "<"}[end], most)
    assert "低 8 个百分点或者更多" in part and "不到 30 毫米" in part and lt.BACK_BY == 0.030 and "歪不到 30 度" in part and lt.STAND == 30
    cells, _, _ = lt.table()
    assert [c["name"] for c in cells["main"].values()] == [lt.NAME[c] for c in lt.ALL] == re.findall(r"^\| ([^|]+) \| “", run, re.M)
    assert [c for c in lt.ALL if cells["main"][c]["say"][0] == "把酒瓶放到柜顶"] == list(lt.TOPS) and lt.OTHERS == ("drawer_8", "rack_1") and "抽屉·碗·开炉、酒架·碗炉 2 格" in part
    assert lt.PAIRS == {i: 200 * len(g) for i, (_, g) in lt.TESTS.items()} == {"一": 800, "二": 800, "三": 800, "四": 400, "五": 1200} and lt.expected() == (29, 25, 4)
    assert syn.recount().CELL == {c: (x["scene"], x["say"], set(x["free"]), x["pause"]) for c, x in cells["main"].items()} and syn.recount().NAMES == tuple(lt.KEY_SAY.values())


def test_bets_are_the_registered_ones():
    text = lt.DOC.read_text()
    part = text[text.index("## 8. 预测"): text.index("## 9. 顺序")].replace("−", "-")
    for who, bets in lt.BETS.items():
        mine = part[part.index(f"【{who}】"):].split("【", 2)[1]
        for n, (want, a, b) in enumerate(bets.values(), 1):
            line = re.search(rf"^{n}\. (.*)$", mine, re.M)[1]
            assert [float(x) for x in re.search(r"([-+]?[\d.]+)～([-+]?[\d.]+)", line).groups()] == [a, b], (who, n)
            assert want is None and "酒瓶留得住" in line or line.startswith(f"第{'一二三四五'[n - 1]}条{'过' if want else '没过'}")


def test_lists():
    X = lt.registered()
    run = {f"{b}/{t['file']}": t for b in ld.BATCHES for t in ld.tasks(b)}
    assert set(run) == {x["path"] for x in X} and len(X) == len(run) == 2980 and sum(x["batch"] == "check" for x in X) == 180
    assert {"check/steps/chain_2_1_now_ep029.npz", "check/steps/swap_9_leave_ep000.npz", "main/steps/top_1_half_ep799.npz", "main/steps/rack_1_now_ep600.npz"} <= set(run) and "check/steps/wait_1_now_ep000.npz" not in run
    cells, ways, _ = lt.table()
    for b in ld.BATCHES:
        assert {k: tuple(v) for k, v in ld.WAYS[b].items()} == ways[b]
        for k, c in cells[b].items():
            d = ld.cell(b, k)
            assert (c["name"], c["scene"], c["say"], c["stop"], c["then"], set(c["free"]), c["pause"]) == (d.name, d.scene, d.say, d.stop, d.then, set(d.free), getattr(d, "pause", 0)), k
    t = run["main/steps/top_8_leave_ep677.npz"]
    assert (t["instr"], t["seed"], t["start"], t["scene"], t["layout"]) == (8, 308677, 27, 7, "here") and [run[f"main/steps/{c}_now_ep600.npz"]["scene"] for c in ("top_1", "top_9", "top_8", "pause_1", "drawer_8", "rack_1")] == [1, 8, 7, 2, 3, 9]
    assert ld.LOOSE == lt.LOOSE and all(ld.LOOSE[k] == ad.loose(k) for k in (1, 2, 9)) and (ld.LOOSE[3], ld.LOOSE[8], ld.LOOSE[10]) == ((), (), (ad.BOTTLE,))
    assert all(x["old"] == f"runs/gen2_inflow/calm/steps/{x['cell']}_off_ep{x['episode']:03d}.npz" for x in X if x["batch"] == "check")


def test_it_refuses_wrong_numbers():
    ok = ENTRY["lift_off"]
    for way, away in ((ld.LEAVE, lf.WAYS["open"]), (ld.LEAVE, lf.WAYS["now"]), (ld.HALF, lf.WAYS["now"]), (ld.NOW, lf.AWAY), (ld.LET_GO, lf.AWAY), (ld.LEAVE, dataclasses.replace(lf.AWAY, to=0.2))):
        with pytest.raises(rg.WontStart, match="数不对"):
            lf.check(way, away, ok)
    for off in (None, dataclasses.replace(ok, always=False)):
        with pytest.raises(rg.WontStart, match="没有打开"):
            lf.check(ld.LEAVE, lf.AWAY, off)
    for kw in ({"least": 0.0}, {"least": 0.11}, {"up": -0.1}, {"open_steps": 0}, {"near": 0.0}):
        with pytest.raises(ValueError):
            dataclasses.replace(lf.AWAY, **kw)
    with pytest.raises(TypeError, match="LeaveFirst"):
        rl.LeaveMiddle(repositioner=reposition.Repositioner())


def test_the_layer_knows_no_object_and_no_sentence():
    text = inspect.getsource(rl).split("if __name__")[0]
    assert not re.search(r"bowl|plate|stove|cabinet|bottle|drawer|rack|evaluation", text) and set(re.findall(r"^(?:from|import) (\S+)", text, re.M)) == {"dataclasses", "numpy", "cerebel.runtime.pickwait", "cerebel.runtime.reposition"}
    assert all(f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING for f in dataclasses.fields(rl.Away))
    assert inspect.signature(rl.LeaveFirst.__init__).parameters["away"].default is inspect.Parameter.empty and inspect.signature(rl.LeaveMiddle.__init__).parameters["repositioner"].default is inspect.Parameter.empty


def names(c):
    """一个类自己定义的、往自己身上放的名字。"""
    own = {t.attr for f in ast.walk(ast.parse(inspect.getsource(c))) if isinstance(f, ast.Assign) for v in f.targets for t in (v.elts if isinstance(v, ast.Tuple) else [v]) if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"}
    return {n for n in vars(c) if not n.startswith("__")} | own


def test_new_names_do_not_hide_the_old_ones():
    """新添的名字，移位器和中间层那几层里一个都没有；接过来改的只有这几样。拿碗用的那个 z0 不碰。"""
    assert names(rl.LeaveFirst) & names(reposition.Repositioner) == {"start", "phase_name", "_goal", "_advance", "update", "steps"}
    assert names(rl.LeaveMiddle) & (names(pickwait.HoldMiddle) | names(middle.Cerebel)) == {"reset", "act", "_lifted", "observe", "state", "repositioning", "picking", "locked", "lock"}
    assert "z0" not in names(rl.LeaveMiddle) | names(rl.LeaveFirst) and "z0" in names(pickwait.HoldMiddle)


def test_nothing_else_uses_it():
    """默认不装：入口、流程、演示都没有用到；四支走同一份代码，外面套的是现在那层，边走边对关着。"""
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"runtime\.leave|leave_flow|import leave|evaluation\.leave|gen2_leave", p.read_text())}
    assert used <= MINE | {"scripts/gen2_leave_recount.py", "src/cerebel/runtime/glance.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("elbow_flow", "elbow", "elbow_design", "elbow_stats", "elbow_synth", "upper_plan", "upper_run", "upper_stats", "upper_synth"))} and inspect.signature(rg.assemble).parameters["middle"].default is pickwait.HoldMiddle
    flow = inspect.getsource(lv.flow)
    assert "middle=middle(t[\"way\"], Seen), layer=Waiting" in flow and "follow" not in flow.replace("follow_chunks", "")


def test_exact_edges_and_hand_worked_cases():
    assert syn.exact() == [] and syn.edges() == [] and [k for k, ok in syn.special() if not ok] == []


@pytest.mark.parametrize("kind", list(syn.HAND_MADE))
def test_both_programs_agree_with_the_numbers_worked_out_by_hand(kind):
    want = syn.HAND_MADE[kind][-1]
    for got in syn.counted(kind, lt, syn.recount()):
        assert {k: syn.near(got[k], v) for k, v in want.items()} == dict.fromkeys(want, True), {k: got[k] for k in want}


def test_synthetic_checks():
    res = syn.items(ids=20, talks=60)
    assert len(res) == 8 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    look = lambda: (ad.STARTS, lt.DRAWS, dict(lt.SCALE), lt.OLD, dict(script.SEALS), script.BASE)
    keep = look()
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert look() == keep                                           # 缩小的规模用完就还原


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("check", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    for go in (lambda: script.run("check", 1), script.verify):
        with pytest.raises(SystemExit, match="之后改过代码"):
            go()
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    monkeypatch.setattr(script.batch, "head", lambda: "现在的提交")
    with pytest.raises(SystemExit, match="甲还没有跑完"):
        script.run("main", 1)
    (tmp_path / "check").mkdir()
    (tmp_path / "check/plan.json").write_text('{"tasks": [], "commit": "别的提交"}')
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("main", 1)
    monkeypatch.setattr(script.batch, "head", lambda: "别的提交")
    monkeypatch.setattr(script, "sealed", lambda: (["变了"], 3))
    for name in ld.BATCHES:
        with pytest.raises(SystemExit, match="旧记录变了"):
            script.run(name, 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    monkeypatch.setattr(script, "first_look", lambda: False)
    with pytest.raises(SystemExit, match="一局都不跑"):
        script.run("main", 1)
    monkeypatch.setattr(script, "first_look", lambda: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    with pytest.raises(SystemExit, match="golden"):
        script.run("main", 1)


def test_the_checking_side_is_written_separately():
    """核对那边不导入新的那两个子类、配置和跑批那边的；另写的重算只用 numpy 和标准库。用的是 R 那台状态机的一份拷贝，R 的那份没有被改。"""
    tree = lambda p: ast.walk(ast.parse((ROOT / p).read_text()))
    imported = lambda p: {f"{n.module}.{a.name}" for n in tree(p) if isinstance(n, ast.ImportFrom) for a in n.names} | {a.name for n in tree(p) if isinstance(n, ast.Import) for a in n.names}
    assert not {x for x in imported("src/cerebel/evaluation/leave_stats.py") if re.search(r"runtime|leave|entry_rig|inflow_design|evaluation\.inflow$", x)} - {"cerebel.evaluation.leave_synth"}      # 只有自检时才载入
    assert {x.split(".")[0] for x in imported("scripts/gen2_leave_recount.py")} == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
    from cerebel.evaluation import inflow_stats as ft
    assert lt.RULES is not ft and len(ft.WHOLE) == 7 and len(ft.PREDS) == 6 and len(lt.RULES.WHOLE) == 10 and len(lt.RULES.PREDS) == 9
