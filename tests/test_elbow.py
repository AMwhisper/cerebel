"""看一眼肘（T，docs/gen2/elbow.md）：设计原文不变；登记时写死的数、清单、封存清单、判据、预测；核对那边的数和清单从设计原文、登记读，和跑批的一样；默认不装，没有别的地方用它；移位器和中间层那两个子类不认物体、不认句子、不认是哪台臂，没有默认值，没有挡住旧的名字；肘的余量只在机器人那边算。
合成检查；五种边上的情形两份统计程序都和手算的一样；提议哪一支的 32 种组合；假批次从头走到报表和岔口表，弄错一处就停、不写报表；前一步没过、换了提交、旧记录变了的都拒绝；另写的重算脚本不导入 cerebel。不需要 LIBERO。"""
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

from cerebel.envs.libero import slack
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import elbow as eb
from cerebel.evaluation import elbow_design as ed
from cerebel.evaluation import elbow_flow as ef
from cerebel.evaluation import elbow_stats as et
from cerebel.evaluation import elbow_synth as syn
from cerebel.evaluation import entry_rig as rg
from cerebel.evaluation import leave_flow as lf
from cerebel.evaluation import leave_stats as lt
from cerebel.evaluation.entry_flow import ENTRY
from cerebel.runtime import glance, middle, pickwait, reposition
from cerebel.runtime import leave as rl

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/runtime/glance.py", "src/cerebel/envs/libero/slack.py", *(f"src/cerebel/evaluation/{x}.py" for x in ("elbow_flow", "elbow", "elbow_design", "elbow_stats", "elbow_synth")), "scripts/gen2_elbow.py", "scripts/gen2_elbow_recount.py"}
UPPER = {"scripts/gen2_upper.py", "scripts/chat_model.py", *(f"src/cerebel/evaluation/upper_{x}.py" for x in ("flow", "plan", "run", "stats", "synth"))}      # 上层直接指挥（U）装的是看一眼，默认关
parts = lambda a, b: (lambda text: text[text.index(a): text.index(b)])(et.DOC.read_text())


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_elbow", ROOT / "scripts/gen2_elbow.py")
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gen2_elbow", m)               # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    return m


def test_design_text_is_untouched():
    text = (ROOT / ed.DOC).read_bytes()
    a = text.index("# 看一眼肘（简称 T）".encode())
    assert hashlib.sha256(text[a: a + ed.DESIGN_BYTES]).hexdigest() == ed.DESIGN_SHA256 == "3306c7accede2a96f2101856407898d9bdcfed6c27e46a919e1ab9f1dd3b2e46" and ed.DESIGN_BYTES == 23446
    assert text[:a].decode().rstrip().endswith("---") and text[a + ed.DESIGN_BYTES:].decode().lstrip().startswith("---")
    ((path, (n, own)),) = ed.SEAL.items()
    assert all(x.encode() in text for x in (path, own, f"{n:,}"))


def test_numbers():
    num = et.rules()
    assert set(num.ways) == set(num.eyes) == set(ef.LOOKS) == set(ef.AWAY) == {"now", "leave", "early", "look", "blind"}
    for w, k in ef.LOOKS.items():
        a, b, y = ef.AWAY[w], num.ways[w], num.eyes[w]
        assert (a.up, a.to, a.least, a.near, a.wide, a.open_steps, a.steps) == (b.up, b.to, b.least, b.near, b.wide, b.let, b.most) and (k.at, k.need, ef.READABLE[w]) == tuple(y), w      # 核对那边从登记读出来的，和跑的一样
        assert a is lf.WAYS["now" if w == "now" else "leave"]       # 退开的数一个字不改
    assert (num.at, num.eyes["look"].need, num.far) == (0.080, 0.1, -0.467) == (ef.GLANCE.at, ef.GLANCE.need, slack.FAR) and slack.JOINT == "robot0_joint4"
    assert num.script == {"pause": 80, "tail": 20, "most": 980} and ed.MOST == 980
    assert (et.SEED_DRAW, et.DRAWS, ad.STARTS, et.STOP_LINE, et.SCALE) == (20271231, 10_000, 50, -8, {}) and (et.picks() == np.random.default_rng(20271231).integers(0, 50, (10_000, 6, 50))).all()
    part = parts("## 5. 怎么算", "## 6. 给学习留什么")
    who = {"看一眼": et.LOOK, "现在": et.NOW, "够 8 就走": et.EARLY, "退开": et.LEAVE}
    for i, (end, most) in et.LINE.items():                          # 线、谁减谁照设计原文
        row = re.search(rf"\| {i}、[^|]*\| ([^|]*) \| [^|]*\| (下|上)界 ([><]) ([−+]\d+)", part)
        assert (row[2], row[3], int(row[4].replace("−", "-"))) == ({"lo": "下", "hi": "上"}[end], {"lo": ">", "hi": "<"}[end], most) and [who[v] for v in row[1].split(" − ")] == list(et.TESTS[i][2:])
    assert [et.TESTS[i][:2] for i in et.FIVE] == [lt.TESTS[i] for i in et.FIVE] and {i: et.LINE[i] for i in et.FIVE} == lt.LINE      # 前五条和 S 一字不差
    assert "一、二、三、六、七各 800，四 400，五 1,200" in part and et.PAIRS == {i: 200 * len(t[1]) for i, t in et.TESTS.items()} == {"一": 800, "二": 800, "三": 800, "四": 400, "五": 1200, "六": 800, "七": 800}
    assert "小于 0、0～0.1、0.1～0.2、0.2～0.3、0.3 以上，左闭右开" in part and [et.BINS[et.bin_of(m)] for m in (-1e-9, 0.0, 0.0999, 0.1, 0.2, 0.3, 2.0)] == ["小于 0", "0～0.1", "0～0.1", "0.1～0.2", "0.2～0.3", "0.3 以上", "0.3 以上"]
    rc = syn.recount()
    assert rc.CELL == {c: (x["scene"], x["say"], set(x["free"]), x["pause"]) for c, x in et.table().items()} and rc.NAMES == tuple(et.KEY_SAY.values()) and rc.ENDS == tuple(et.WHY.values()) and (rc.AT, rc.NEED, rc.FAR) == (0.080, 0.1, -0.467) and tuple(et.WHY) == glance.WHY


def test_bets_are_the_registered_ones():
    part = parts("## 9. 预测", "## 10. 顺序").replace("−", "-")
    for who, bets in et.BETS.items():
        mine = part[part.index(f"【{who}】"):].split("【", 2)[1]
        for n, (want, a, b) in enumerate(bets.values(), 1):
            line = re.search(rf"^{n}\. (.*)$", mine, re.M)[1]
            assert [float(x) for x in re.search(r"([-+]?[\d.]+)～([-+]?[\d.]+)", line).groups()] == [a, b], (who, n)
            assert want is None and "够 8 就走 - 现在，手回得来，柜顶 4 格" in line or line.startswith(f"第{'一二三四五六七'[n - 1]}条{'过' if want else '没过'}")


def test_lists():
    X = et.registered()
    run = {f"{b}/{t['file']}": t for b in ed.BATCHES for t in ed.tasks(b)}
    assert set(run) == {x["path"] for x in X} and len(X) == len(run) == 4957 and sum(x["batch"] == "check" for x in X) == 157
    assert {"check/steps/top_1_blind_ep629.npz", "check/steps/drawer_8_look_ep765.npz", "main/steps/top_1_early_ep000.npz", "main/steps/rack_1_look_ep199.npz"} <= set(run) and "main/steps/top_1_blind_ep000.npz" not in run and "check/steps/drawer_8_leave_ep612.npz" not in run
    for x in X:
        t = run[x["path"]]
        assert (t["cell"], t["way"], t["episode"], t["instr"], t["seed"]) == (x["cell"], x["way"], x["episode"], x["instr"], x["seed"])
    for k, c in et.table().items():
        d = ed.CELLS[k]
        assert (c["name"], c["scene"], c["say"], set(c["free"]), c["pause"]) == (d.name, d.scene, d.say, set(d.free), d.pause), k
    assert (run["main/steps/top_8_look_ep077.npz"]["seed"], run["check/steps/top_1_look_ep601.npz"]["seed"], run["main/steps/rack_1_now_ep199.npz"]["seed"]) == (408077, 301601, 410199)
    seeds = {b: [t["seed"] for t in ed.tasks(b)] for b in ed.BATCHES}
    assert (min(seeds["main"]), max(seeds["main"])) == (401000, 410199) and all(s % 1000 < 200 for s in seeds["main"]) and max(seeds["check"]) < 311000
    assert all(x["old"] == f"runs/gen2_leave/main/steps/{x['cell']}_{'now' if x['way'] == 'now' else 'leave'}_ep{x['episode']:03d}.npz" for x in X if x["batch"] == "check") and not any(x["old"] for x in X if x["batch"] == "main")
    assert et.expected() == ({600, 615, 619}, {601, 605, 610, 623, 627}, 22)


def test_it_refuses_wrong_numbers():
    ok = ENTRY["lift_off"]
    for way, away, look in ((ed.LOOK, ef.AWAY["look"], ef.NEVER), (ed.LOOK, ef.AWAY["look"], ef.LOOKS["early"]), (ed.EARLY, ef.AWAY["early"], ef.GLANCE), (ed.LEAVE, ef.AWAY["leave"], ef.GLANCE), (ed.NOW, ef.AWAY["now"], ef.LOOKS["early"]), (ed.NOW, ef.AWAY["leave"], ef.NEVER), (ed.LOOK, ef.AWAY["now"], ef.GLANCE)):
        with pytest.raises(rg.WontStart, match="不对"):
            ef.check(way, away, look, ok)
    with pytest.raises(rg.WontStart, match="没有打开"):
        ef.check(ed.LOOK, ef.AWAY["look"], ef.GLANCE, None)
    for kw in ({"at": None, "need": 0.1}, {"at": float("nan"), "need": None}, {"at": 0.08, "need": float("inf")}):
        with pytest.raises(ValueError):
            glance.Look(**kw)
    for at in (0.04, 0.11):                                         # 比没退开的线还低、比要抬的还高
        with pytest.raises(ValueError, match="之间"):
            glance.GlanceFirst(ef.AWAY["look"], glance.Look(at=at, need=0.1))
    with pytest.raises(TypeError, match="GlanceFirst"):
        glance.GlanceMiddle(repositioner=rl.LeaveFirst(ef.AWAY["look"]))


def test_the_layer_knows_no_object_no_sentence_and_no_arm():
    text = inspect.getsource(glance).split("if __name__")[0]
    assert not re.search(r"bowl|plate|stove|cabinet|bottle|drawer|rack|evaluation|joint|0\.467|flat|robot0", text) and set(re.findall(r"^(?:from|import) (\S+)", text, re.M)) == {"math", "dataclasses", "numpy", "cerebel.runtime.leave"}
    assert all(f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING for f in dataclasses.fields(glance.Look))
    assert all(inspect.signature(glance.GlanceFirst.__init__).parameters[k].default is inspect.Parameter.empty for k in ("away", "look")) and inspect.signature(glance.GlanceMiddle.__init__).parameters["repositioner"].default is inspect.Parameter.empty


def test_the_two_numbers_are_added_on_the_robots_side_only():
    """四处返回的状态都多两个键，别的原样；协议没有改。"""
    from cerebel import protocols
    code = ast.unparse(ast.parse(inspect.getsource(protocols)))      # 只看程序：U 在注释里写明这两个是可以有的键
    assert "arm_slack" not in code and not [p for p in (ROOT / "src/cerebel").rglob("*.py") if "arm_slack" in p.read_text() and str(p.relative_to(ROOT)) not in MINE | UPPER | {"src/cerebel/protocols.py"}]
    w = syn.Limb(1, plain=True)
    s = slack.ArmSlack(w)
    first = s.reset(0, seed=3)
    for state in (first, s.hold(3), s.step(np.zeros(7)), s.state()):
        assert set(state) == {*w.state(), "arm_slack", "arm_slack_ok"} and state["arm_slack"] == -0.467 - w.flat()[4] and state["arm_slack_ok"] is True
    assert slack.ArmSlack(w, readable=False).state()["arm_slack_ok"] is False


def names(c):
    """一个类自己定义的、往自己身上放的名字。"""
    own = {t.attr for f in ast.walk(ast.parse(inspect.getsource(c))) if isinstance(f, ast.Assign) for v in f.targets for t in (v.elts if isinstance(v, ast.Tuple) else [v]) if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"}
    return {n for n in vars(c) if not n.startswith("__")} | own


def test_new_names_do_not_hide_the_old_ones():
    assert names(glance.GlanceFirst) & (names(rl.LeaveFirst) | names(reposition.Repositioner)) == {"start", "update", "give_up", "rise"}
    assert names(glance.GlanceMiddle) & (names(rl.LeaveMiddle) | names(pickwait.HoldMiddle) | names(middle.Cerebel)) == {"observe"}


def test_nothing_else_uses_it():
    """默认不装：入口、流程、演示都没有用到；五支走同一份代码，外面套的是现在那层，边走边对关着。"""
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(r"runtime\.glance|import glance|elbow_(?:flow|design|stats|synth)|evaluation import elbow|gen2_elbow|libero\.slack|ArmSlack", p.read_text())}
    assert used <= MINE | UPPER and inspect.signature(rg.assemble).parameters["middle"].default is pickwait.HoldMiddle
    flow = inspect.getsource(eb.flow)
    assert "middle=middle(t[\"way\"], Seen), layer=Waiting" in flow and "follow" not in flow.replace("follow_chunks", "")


def test_exact_edges_and_hand_worked_cases():
    assert syn.exact() == [] and syn.edges() == []


def test_which_arm_would_be_proposed():
    assert syn.proposals() == [] and set(syn.PROPOSALS.values()) == {None, "look", "early"}


@pytest.mark.parametrize("kind", list(syn.HAND_MADE))
def test_both_programs_agree_with_the_numbers_worked_out_by_hand(kind):
    for got, name in zip(syn.counted(kind, et, syn.recount()), (lambda k: k, lambda k: et.KEY_SAY[k])):
        assert syn.off(kind, got, name) == []


def test_synthetic_checks():
    res = syn.items(ids=40, talks=60)
    assert len(res) == 9 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    look = lambda: (ad.STARTS, et.DRAWS, dict(et.SCALE), et.OLD, dict(script.SEALS), script.BASE)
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
    for name in ed.BATCHES:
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


def test_the_registered_episodes_are_counted(script):
    """甲哪几号该怎样，照登记写的数；有一号对不上就说出来。"""
    never, less, _ = et.expected()
    kinds = {(w, "top_1", e): "没离开" if e in never else "接着抬" if w == "look" and e in less else "走" for w in ("look", "early") for e in range(600, 630)} | {("look", "drawer_8", e): "走" for e in ed.TWICE}
    want, wrong = script.listed_counts(kinds)
    assert wrong == [] and want == {"甲 整局 now": 30, "甲 整局 leave": 30, "甲 整局 blind": 30, "甲 整局 look": 8, "甲 整局 early": 3, "甲 该动 look": 29, "甲 该动 early": 27, "甲 两支整局": 22}
    assert script.listed_counts(kinds | {("look", "top_1", 601): "走"})[1] == ["look 接着抬 的编号", "look 走 的编号"]


def test_the_checking_side_is_written_separately():
    """核对那边不导入新的那两个子类、配置、机器人那边的和跑批那边的；另写的重算只用 numpy 和标准库。S 的核对没有被改。"""
    tree = lambda p: ast.walk(ast.parse((ROOT / p).read_text()))
    imported = lambda p: {f"{n.module}.{a.name}" for n in tree(p) if isinstance(n, ast.ImportFrom) for a in n.names} | {a.name for n in tree(p) if isinstance(n, ast.Import) for a in n.names}
    assert not {x for x in imported("src/cerebel/evaluation/elbow_stats.py") if re.search(r"runtime|glance|slack|elbow|entry_rig|_design|_flow|evaluation\.(leave|inflow)$", x)} - {"cerebel.evaluation.elbow_synth", "cerebel.evaluation.align_design"}      # 前一样只有自检时才载入；后一样只用起点的个数
    assert {x.split(".")[0] for x in imported("scripts/gen2_elbow_recount.py")} == {"argparse", "json", "math", "fractions", "multiprocessing", "pathlib", "numpy"}
    assert et.Tale.__mro__[1] is lt.Tale and lt.KEYS == et.KEYS[:-2] and lt.SEED_DRAW == 20271230
