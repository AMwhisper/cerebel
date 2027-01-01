"""接进流程（R，docs/gen2/in_flow.md）：设计原文不变；登记时写死的数、清单、封存清单、表；核对那边的清单从设计原文读，和跑批的一样；开关默认关，没有装到别处；新的那层不认物体、不认句子；关着的那支走的还是原来的代码；
合成检查，跑的时候弄错、记录被改了、数法错了都查得出；假批次从头走到报表，弄错一处就停、不写报表；前一步没过、换了提交、旧记录变了的都拒绝；另写的重算脚本不导入 cerebel。不需要 LIBERO。"""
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

from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.evaluation import again_design as gd
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import entry_rig as rg
from cerebel.evaluation import follow_flow as ff
from cerebel.evaluation import inflow as nf
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation import inflow_stats as ft
from cerebel.evaluation import inflow_synth as syn
from cerebel.evaluation import walk_design as wd
from cerebel.runtime import follow as fw
from cerebel.runtime import pause, pickwait, stall

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/runtime/follow.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("follow_flow", "inflow", "inflow_design", "inflow_stats", "inflow_synth")), "scripts/gen2_inflow.py"}


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_inflow", ROOT / "scripts/gen2_inflow.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_inflow", m)              # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / nd.DOC).read_bytes()
    a = text.index("# 接进流程（简称 R）".encode())
    assert hashlib.sha256(text[a: a + nd.DESIGN_BYTES]).hexdigest() == nd.DESIGN_SHA256 == "41327dc9e9b3a5b232d5fe7122ece9a12f836aecf743848e15cca78b685ca135" and nd.DESIGN_BYTES == 23413
    assert text[:a].decode().rstrip().endswith("---") and text[a + nd.DESIGN_BYTES:].decode().lstrip().startswith("---")
    assert len(nd.SEALS) == 5 and all(f"`{p}`".encode() in text and f"`{sha}`".encode() in text and f"{n:,}".encode() in text for p, (n, sha) in nd.SEALS.items())      # 五份封存清单自己的校验值，登记里也写着


def test_numbers():
    R = ff.RATES
    assert (R.reach, R.unit, R.push, R.done, R.keep, R.get, R.near, R.next, R.dead, R.lift, R.grip, R.far, R.tall) == (wd.REACH, wd.UNIT, wd.PUSH, wd.DONE, wd.KEEP, wd.GET, gd.NEAR, gd.NEXT, gd.DEAD, ad.LIFT, ad.GRIP_MIN, 0.100, 0.020)      # 前面的都是 P 的，一个不改
    assert (ft.RATE, ft.TOP_UP, ft.LITTLE, ft.KEEP, ft.GET, ft.BY_HAND, ft.BY_GOAL, ft.MOVED, ft.LIFT, ft.GRIP_MIN, ft.FAR, ft.TALL) == (R.unit, R.push, R.done, R.keep, R.get, R.near, R.next, R.dead, R.lift, R.grip, R.far, R.tall)      # 两边各写各的，数一样
    assert (ft.WINDOW, ft.LIFT_MIN, ft.REST, ft.SEED_STEP, ft.LEAST_STOP, ft.STALL_N, ft.STALL_HAND, ft.STALL_THING, ft.STALL_JOINT) == (pickwait.WINDOW, pickwait.LIFT_MIN, pickwait.REST, pickwait.SEED_STEP, pause.LEAST, stall.STALL_WINDOW, stall.STALL_DIST, stall.STALL_OBJ_TOL, stall.STALL_JOINT_TOL)
    assert ft.MOST == {"pick": pickwait.LIMITS["pick"], "put": pickwait.LIMITS["place"], "other": pickwait.LIMITS["other"]} and (ft.UP, ft.LEAST, ft.UP_STEPS) == (rg.ENTRY["lift_off"].up, rg.ENTRY["lift_off"].least, rg.ENTRY["lift_off"].steps)
    assert ft.LINE == {"一": ("lo", -5), "二甲": ("lo", 10), "二乙": ("lo", 10), "三": ("lo", 10), "四甲": ("lo", 10), "四乙": ("lo", 10), "五": ("hi", 2), "六": ("lo", 10)} and ft.STOP_LINE == -8 and ft.SCALE == {}
    assert (ft.SEED_DRAW, ft.DRAWS, ad.STARTS, ft.INSTR) == (20271102, 10_000, 50, (1, 2, 7, 9)) and (ft.picks() == np.random.default_rng(20271102).integers(0, 50, (10_000, 4, 50))).all()
    text = ft.DOC.read_text()
    part = text[text.index("## 5. 怎么算"): text.index("## 6. 核对")]
    for i, (end, most) in ft.LINE.items():                          # 线照设计原文
        row = re.search(rf"\| {i}、[^|]*\| [^|]*\| (下|上)界 ([><]) ([−+]\d+)", part) if i != "六" else re.search(r"\*\*六、[^*]*\*\*（停·近 3 格）：(下|上)界 ([><]) ([−+]\d+)", part)
        assert (row[1], int(row[3].replace("−", "-"))) == ({"lo": "下", "hi": "上"}[end], most)
    assert ft.rules() == {"wait": nd.WAIT, "hold": nd.HOLD, "far": nd.FAR_STEPS, "swap": nd.SWAP_STEPS, "near": nd.NEAR_AFTER, "held": nd.HELD_AFTER, "stopped": nd.AFTER_STOP, "lifted": nd.AFTER_LIFT, "parts": nd.PIECES, "tail": nd.TAIL, "most": nd.MOST}      # 核对那边从设计原文读出来的，和跑批的一样


def test_bets_are_the_registered_ones():
    text = ft.DOC.read_text()
    part = text[text.index("## 8. 预测"): text.index("## 9. 顺序")]
    for who, bets in ft.BETS.items():
        mine = part[part.index(f"【{who}】"):].split("【", 2)[1]
        for n, (i, v) in enumerate(bets.items(), 1):
            line = re.search(rf"^{n}\. (.*)$", mine, re.M)[1]
            if i == "酒瓶":
                assert f"{v[0]}%" in line and ("没有并列" in line) == v[1] and "三格里最低" in line
            else:
                a, b = (float(x.replace("−", "-")) for x in re.search(r"差在 ([−+]?[\d.]+)～([−+]?[\d.]+)", line).groups())
                assert line.startswith(f"第{i}条{'过' if v[0] else '不过'}") and (a, b) == v[1:]


def test_lists():
    X = ft.registered_first() + ft.registered()
    n = {b: sum(x["batch"] == b for x in X) for b in nd.BATCHES}
    assert n == {"off": 90, "single": 140, "apart": 30, "calm": 3600, "moved": 3000} and len({x["path"] for x in X}) == len(X) == 6860
    run = {f"{b}/{t['file']}": (b, t) for b in nd.BATCHES for t in nd.tasks(b)}
    assert set(run) == {x["path"] for x in X} and all(nd.old_of(*run[x["path"]]) == x["old"] for x in X if x["batch"] in nd.FIRST)
    assert {"off/swap/on_card_9_ep004.npz", "single/steps/grab10_again_i07_ep006.npz", "apart/steps/A_i04_ep004.npz", "calm/steps/wait_9_off_ep199.npz", "moved/steps/wait_9_on_ep099.npz", "moved/steps/near_2_on_ep000.npz"} <= set(run)
    cells, many = ft.table()
    assert many == {"calm": 200, "moved": 100} and {b: list(v) for b, v in cells.items()} == {b: list(v) for b, v in nd.CELLS.items()} and [tuple(c) for c in ft.ALL] == [(b, c) for b in cells for c in cells[b]]
    marks = {"": None, "close": "shut", "let": "let", "open": "open"}
    for b, C in cells.items():
        for k, c in C.items():
            d = nd.CELLS[b][k]
            z = d.slide and (d.slide.layout, d.slide.instr, d.slide.when, marks[d.slide.ends], d.slide.line)
            assert (c["name"], c["scene"], c["say"], c["stop"], c["then"], c["judge"], set(c["free"]), c["slide"]) == (d.name, d.scene, d.say, d.stop, d.then, d.judge, set(d.free), z), k
            assert c["slide"] is None or ad.moved(c["slide"][1], c["slide"][0]) in c["free"]      # 滑的都在剧本要动的里面，碰倒不用扣
    t = run["moved/steps/wait_9_on_ep077.npz"][1]
    assert (t["instr"], t["seed"], t["start"], t["scene"], t["layout"]) == (9, 309077, 27, 8, "here") and nd.source(nd.MOVED["wait_9"], 77) == "runs/gen2_walk/walk/steps/goal_walk_i09_ep077.npz"
    assert {i: 200 * len(g) if i == "一" else 100 * len(g) for i, g in ft.GROUPS.items() if i != "五"} | {"五": 3300} == ft.PAIRS and len(ft.GROUPS["五"]) == 24


def test_the_table():
    """五句，#1、#2、#7、#9 就是 J 那张表；核对那边从设计原文读的一样；三个去向和“拿起碗”的载体都在里面。"""
    T, mine = ft.places(), ff.rows(syn.House.state_spec)
    assert set(T) == set(mine) == set(ff.SAID.values()) and {*rg.PLACES.values(), rg.CARRIERS["stove"]} <= set(mine)
    spec = syn.House.state_spec
    for t, (thing, goal, rows, old, high) in T.items():
        r = mine[t]
        assert (spec.objects[r.thing], r.goal[0], r.old, r.high) == (thing, "site_pos" if goal in spec.sites else "obj_pos", old, high) and [(spec.sites if r.goal[0] == "site_pos" else spec.objects)[i] for i in r.goal[1]] == list(rows)
    assert all(ff.TABLE[k] == ad.JOBS[k] for k in ad.JOBS)


def test_it_refuses_what_it_was_not_measured_on(monkeypatch):
    kit, w = syn.kit_of(syn.Walker()), syn.House(1)
    ff.layer(kit, w)
    for change, word in ((lambda: monkeypatch.setitem(ff.SAID, 5, "别的"), "表里缺：柜顶"), (lambda: monkeypatch.setattr(syn.House, "control_spec", LIBERO_OSC_ACTIONS.__class__(kind="eef_delta", dim=7, pos_scale=0.04, rot_scale=0.5)), "控制规格"), (lambda: setattr(kit.cfg, "n_obs_steps", 3), "历史是 3 帧")):
        with monkeypatch.context() as m:
            monkeypatch, keep = m, monkeypatch
            change()
            with pytest.raises(rg.WontStart, match=word):
                ff.layer(kit, w)
            monkeypatch = keep
    kit = syn.kit_of(syn.Walker())
    core = rg.assemble(kit, w, syn.book(), lambda s: False).core
    core.obs_transform = lambda f, t: f
    with pytest.raises(rg.WontStart, match="观测变换"):
        ff.layer(kit, w)(core, max_pos=0.05, max_rot=0.5, atoms=())


def test_the_layer_knows_no_object_and_no_sentence():
    text = inspect.getsource(fw)
    assert not re.search(r"bowl|plate|stove|cabinet|cheese|bottle|cerebel\.evaluation import (?!inflow_synth)", text.split('if __name__')[0]) and "evaluation" not in text.split('if __name__')[0]
    assert list(inspect.signature(fw.Follow.__init__).parameters) == ["self", "inner", "table", "rates", "kw"] and all(f.default is inspect.Parameter.empty for f in inspect.signature(fw.Rates).parameters.values())
    assert ff.FollowWaiting.idle is False and ff.FollowWaiting.pressed is rg.Waiting.pressed and ff.FollowWaiting.__mro__[1:4] == (fw.Follow, rg.Waiting, pause.Pausable)      # 不算空着、看得到没处理的停和取消，都留着


def test_new_names_do_not_hide_the_old_ones():
    """新的那层自己添的名字，暂停那几层里一个都没有；接过来改的只有这几样。"""
    names = lambda c: {n for n in vars(c) if not n.startswith("__")} | {t.attr for f in ast.walk(ast.parse(inspect.getsource(c))) if isinstance(f, ast.Assign) for v in f.targets for t in (v.elts if isinstance(v, ast.Tuple) else [v]) if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"}
    assert names(fw.Follow) & (names(pause.Pausable) | names(rg.Waiting)) == {"reset", "set_instruction", "act", "sent", "observe", "_go"}


def test_the_switch_is_off_and_nothing_else_uses_it():
    """默认关：入口、流程、演示都没有用到它；关着的那支套的就是原来的那层。"""
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"runtime\.follow|follow_flow|import inflow|evaluation\.inflow|gen2_inflow", p.read_text())}
    assert used <= MINE | {"scripts/gen2_inflow_recount.py", "src/cerebel/evaluation/leave.py", "src/cerebel/evaluation/leave_design.py", "src/cerebel/evaluation/leave_stats.py", "src/cerebel/evaluation/leave_synth.py", "src/cerebel/evaluation/elbow.py", "src/cerebel/evaluation/elbow_stats.py", "src/cerebel/evaluation/elbow_synth.py", "src/cerebel/evaluation/upper_plan.py", "src/cerebel/evaluation/upper_run.py", "src/cerebel/evaluation/upper_stats.py", "src/cerebel/evaluation/upper_synth.py", "src/cerebel/evaluation/upper_fix_synth.py"} and inspect.signature(rg.assemble).parameters["layer"].default is rg.Waiting
    assert "layer(kit, scene) if t[\"way\"] == nd.ON else Waiting" in inspect.getsource(nf.flow) and "Waiting, init" in inspect.getsource(nf.again)


def test_synthetic_checks():
    res = syn.items(talks=60)
    assert len(res) == 8 and not [(n, t) for n, ok, t in res if not ok]


@pytest.mark.parametrize("kind", list(syn.LATE))
def test_what_is_still_owed_when_the_first_command_after_resuming_closes_or_opens(kind):
    """继续的头一步就合爪（张爪）：补量在发命令以前，还欠的要照补完的算。数是手算的，见 inflow_synth 里那段；两份统计程序都要对，改回原来的读法，两份都要露出来。"""
    now, was = ([syn.reading(w, old) for w in ("stats", "recount")] for old in (False, True))
    assert syn.late_owed(kind, *now) == pytest.approx((50.0, 50.0), abs=1e-9)
    assert syn.late_owed(kind, *was) == pytest.approx((3.24, 3.24), abs=1e-9)


def said_in_the_report(d):
    """“各句做成多少”那张表：句子是真的句子，次序是 成了 / 说了，步数中位印到一位小数，和 report.json 一个一个对；开头那句说清五批和报表各在哪个提交。"""
    R, text = json.loads((d / "report.json").read_text()), (d / "report.md").read_text()
    part = text[text.index("## 各句做成多少"): text.index("## 滑了多少")]
    rows = [[y.strip() for y in x.strip("|").split("|")] for x in part.splitlines() if x.startswith("| ")][1:]
    cells, _ = ft.table()
    assert "每句列成了几局 / 说了几局" in part and [r[0] for r in rows] == [ft.TITLE[ft.label(c)] for c in ft.ALL]
    for r, (b, c) in zip(rows, ft.ALL):
        v, say = R["report"]["cells"][f"{b} {c}"], cells[b][c]["say"]
        say = ["拿起碗", "放到炉子", "放到盘子", "打开炉子"] if c == "swap_9" else say
        for way, told in zip(("on", "off"), r[1:3]):
            assert told == "；".join(f"{w} {v[way][f'第 {i} 句 {w} 成了']}/{v[way][f'第 {i} 句 {w} 说了']}" for i, w in enumerate(say, 1))
        assert r[4] == f"{v['on']['步数']:.1f}/{v['off']['步数']:.1f}"
    assert f"五批数据在 {R['commit'][:7]}；合成检查、核对、报表在 {R['report_commit'][:7]}。" in text


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    look = lambda: (ad.STARTS, ft.DRAWS, dict(ft.SCALE), ft.N, ft.J, ft.P, ft.ENTRY, ft.FEEL, dict(script.SEALS), script.BASE)
    keep = look()
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert look() == keep                                           # 缩小的规模用完就还原
    said_in_the_report(tmp_path / "small/R/report")


def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("off", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text(json.dumps({"passed": True, "commit": "x"}))
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    for go in (lambda: script.run("off", 1), script.verify):
        with pytest.raises(SystemExit, match="之后改过代码"):
            go()
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    for name, lack in (("single", "off"), ("apart", "single"), ("calm", "apart"), ("moved", "calm")):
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
    for name in nd.BATCHES:
        with pytest.raises(SystemExit, match="旧记录变了"):
            script.run(name, 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    monkeypatch.setattr(script, "first_look", lambda name: name != "single")
    for name in ("apart", "calm", "moved"):
        with pytest.raises(SystemExit, match="没有核过"):
            script.run(name, 1)
    monkeypatch.setattr(script, "first_look", lambda name: True)
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    for name in ("calm", "moved"):
        with pytest.raises(SystemExit, match="golden"):
            script.run(name, 1)


def test_the_checking_side_is_written_separately():
    """核对那边不导入新的那层、配置和跑批那边的；另写的重算只用 numpy 和标准库。"""
    names = lambda p: {(n.module, a.name) for n in ast.walk(ast.parse((ROOT / p).read_text())) if isinstance(n, ast.ImportFrom) for a in n.names} | {(a.name, None) for n in ast.walk(ast.parse((ROOT / p).read_text())) if isinstance(n, ast.Import) for a in n.names}
    checker = {f"{m}.{a}" for m, a in names("src/cerebel/evaluation/inflow_stats.py")}
    assert not {x for x in checker if re.search(r"runtime|follow_flow|inflow_design|evaluation\.inflow$|entry_rig", x)}
    used = {m.split(".")[0] for m, _ in names("scripts/gen2_inflow_recount.py")}
    assert used == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
