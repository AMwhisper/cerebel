"""上层直接指挥（U，docs/gen2/upper_direct.md）：设计原文不变；清单、说法、规模、判据、预测、提示词，跑批那边的和核对那边从设计原文、登记读出来的一样；新名字没有挡住旧的；
没有别的地方用它，看一眼默认关，老入口一个字不动；场景那个参数不给就和原来一样；钥匙和原话不进记录。合成检查；假批次从头走过三关到报表，弄错一处就停、不写报表；前一步没做完的都拒绝；另写的重算不导入 cerebel。不需要 LIBERO，不联网。"""
import ast
import hashlib
import importlib.util
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cerebel.evaluation import batch
from cerebel.evaluation import elbow_flow as ef
from cerebel.evaluation import upper_flow as uf
from cerebel.evaluation import upper_plan as plan
from cerebel.evaluation import upper_run as ur
from cerebel.evaluation import upper_stats as us
from cerebel.evaluation import upper_synth as syn
from cerebel.upper import director, relay

ROOT = Path(__file__).resolve().parents[1]
MINE = {"src/cerebel/upper/director.py", *(f"src/cerebel/evaluation/upper_{x}.py" for x in ("flow", "plan", "run", "stats", "synth")), "scripts/chat_model.py", "scripts/gen2_upper.py", "scripts/gen2_upper_recount.py",
        *(f"src/cerebel/evaluation/upper_fix_{x}.py" for x in ("plan", "run", "rules", "stats", "synth")), "scripts/gen2_upper_fix.py"}      # 后一行是补停、继续、取消（U 补）的
BASE = "8a95dff"                                                    # 这一支从哪个提交开的


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m                                           # 多进程要能按名字找到它
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def script(tmp_path, monkeypatch):
    m = load("gen2_upper")
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m.batch, "need_clean", lambda: None)
    yield m
    sys.modules.pop("gen2_upper", None)


# ======================================================================
# 写死的
# ======================================================================
def test_design_text_is_untouched():
    text = (ROOT / plan.DOC).read_bytes()
    a = text.index("\n# 上层模型直接指挥新的中间层（简称 U）：设计".encode()) + 1
    assert hashlib.sha256(text[a: a + plan.DESIGN_BYTES]).hexdigest() == plan.DESIGN_SHA256 == "e5cc46e254f09bd90e1c79990e976f6e9072bb7a9c7e5ca964fde5df44373352" and plan.DESIGN_BYTES == 36968
    assert text[:a].decode().rstrip().endswith("---") and text[a + plan.DESIGN_BYTES:].decode().lstrip().startswith("---")
    assert all(x.encode() in text for path, (n, own) in plan.SEAL.items() for x in (path, own, f"{n:,}"))


def test_lists():
    X = {x["path"]: x for x in us.registered()} | {x["path"]: x for v in us.speeds().values() for x in v}
    run = {t["path"]: t for p in plan.PARTS if not p.startswith("again") for t in plan.tasks(p)}
    assert set(X) == set(run) and len(run) == 3944
    for p, x in X.items():
        keys = ("cell", "look", "episode", "old", "src") if x["kind"] in ("jia", "yi") else ("goal", "arm", "look", "instr", "scene", "episode", "seed", "start", "words", "say", "talk", "cut", "src")
        assert [x[k] for k in keys] == [run[p][k] for k in keys], p
        assert x["kind"] != "speed" or x["L"] == run[p]["L"]
    fresh = [t for t in run.values() if t["src"] is None]
    assert sum(t.get("arm") in (plan.NEW, plan.OLD) and t["kind"] in ("goal", "talk") for t in fresh) == 1070
    seeds = {t["seed"] for t in run.values() if t["kind"] not in ("jia", "yi")}
    assert (min(seeds), max(seeds)) == (501000, 530039)
    assert (run["main/steps/G8_new_ep049.npz"]["seed"], run["talk/steps/t8_G2_new_ep014.npz"]["seed"], run["wire/yi2/steps/b4_off_ep019.npz"]["seed"], run["main/steps/G3_off_ep799.npz"]["start"]) == (508049, 518014, 524019, 49)
    assert [t["arm"] for e in range(4) for t in next(u for u in plan.units("pairs0") if u[0]["goal"] == "G1" and u[0]["episode"] == e)] == ["new", "old"] * 2 + ["old", "new"] * 2      # 同编号的新、老挨着跑，谁先谁后照 (编号 // 2) 的单双
    each = {}
    for t in fresh:
        if t["path"].startswith("main/") and t["arm"] == plan.NEW and t["goal"] != "G8":
            each.setdefault((t["goal"], t["start"]), []).append(t["style"])
    assert all(len(v) == 2 and sorted(k // 2 for k in v) == [0, 1] for v in each.values()) and len(each) == 350      # 每个起点一次中文、一次英文


def test_words_and_prompt():
    B = us.books()
    assert {g: [list(v) if isinstance(v, tuple) else [v, None] for v in x] for g, x in plan.STYLES.items()} == B["styles"]
    assert {k: [list(v) if isinstance(v, tuple) else [v, None] for v in x.words] for k, x in plan.TALKS.items()} == {k: v["words"] for k, v in B["talks"].items()}
    assert {k: (x.goal, ur.TEXT_OF.get(x.when, x.when), x.step, x.empty) for k, x in plan.TALKS.items()} == {k: (v["goal"], v["when"], v["step"], v["empty"]) for k, v in B["talks"].items()}
    assert {g: (x.instr, list(x.say), [us.NUMBER[v] for v in us.finals(x.say)]) for g, x in plan.GOALS.items()} == {g: (v["instr"], v["say"], list(plan.GOALS[g].want)) for g, v in B["goals"].items()}
    assert B["says"] == list(uf.SAID) and us.prompt() == director.system_prompt(uf.SAID) and uf.SAID["拿起碗"] == "pick up the bowl"
    n = us.numbers_of()
    assert n == {"most": plan.MOST, "tail": plan.TAIL, "later": plan.LATER, "answer": plan.ANSWER, "asks": director.ASKS, "says": director.SAYS, "window": director.WINDOW, "every": uf.EVERY, "ago": uf.EVERY, "pairs": director.PAIRS, "hz": uf.HZ, "calls": uf.CALLS, "usd": uf.USD // 1_000_000}
    d = us._doc()[0]
    assert set(re.search(r"当场按：(.*?)；取消；继续；重来；退出。", d).group(1).split("、")) == director.STOPS == set(us.STOPS)


def test_criteria_and_bets_are_the_designs():
    d = us._doc()[0].replace("−", "-")
    part = d[d.index("## 5. 看什么"):d.index("## 6. 核对")]
    assert "下界 > -5 |" in part and "下界 > +10 |" in part and "下界 > -5；上界 < +2" in part and us.LINE == {"二": ("lo", -5), "三": ("lo", 10), "四做成": ("lo", -5), "四碰倒": ("hi", 2)}
    assert re.search(r"一共至少 (\d+)，每种至少 (\d+)/15。追问：至少 (\d+)", part).groups() == tuple(map(str, (us.TALK_ALL, us.TALK_EACH, us.G8_ALL)))
    assert "低 8 个点或者更多；“新的”比“照剧本”，G3～G7 哪一个目标 100 对里净少 10 局或者更多" in part and (us.HALT_OLD, us.HALT_LOST, us.HALT_FOUR) == (-8, 10, -8)
    assert "default_rng(20280101).integers(0, 50, (10000, 5, 50))，第二维是任务号 0、1、3、7、9" in us._doc()[1] and (us.SEED_DRAW, us.DRAWS, us.TASKS, us.STARTS, us.SCALE) == (20280101, 10_000, (0, 1, 3, 7, 9), 50, {})
    rows = [us.cells(x) for x in d[d.index("## 8. 预测"):d.index("## 9. 管不到的")].splitlines() if re.match(r"\| [二三四五说]", x)]
    for (name, *said), key in zip(rows, us.BET_SAY, strict=True):
        assert name == us.BET_SAY[key].replace("−", "-")
        for who, text in zip(("小克", "Astra"), said):
            want, a, b = us.BETS[who][key]
            assert [float(x) for x in re.findall(r"[-+]?[\d.]+", text)] == [a, b] and want == (None if key == "说错" else "偏不过" not in text), (who, key)


# ======================================================================
# 接在哪儿
# ======================================================================
def names(c):
    """一个类自己定义的、往自己身上放的名字。"""
    own = {t.attr for f in ast.walk(ast.parse(inspect.getsource(c))) if isinstance(f, ast.Assign) for v in f.targets for t in (v.elts if isinstance(v, ast.Tuple) else [v]) if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"}
    return {n for n in vars(c) if not n.startswith("__")} | own


def test_new_names_do_not_hide_the_old_ones():
    assert names(director.Director) & names(relay.Relay) == {"start", "on_tick", "_do", "_press", "_tell", "_on_handback", "_on_refused", "_line", "_step"}      # 改写的，和本来就要改的两样
    assert names(ur.Played) & (names(director.Director) | names(relay.Relay)) == {"on_tick", "_taken", "_step", "want", "owed", "out_q"} and names(ur.Ender) & (names(director.Director) | names(relay.Relay)) == {"_s", "_step"}
    assert names(ur.Reader) & names(relay.Relay) == {"on_event", "on_tick"}


def test_the_director_reads_nothing_inside_the_middle_layer():
    text = inspect.getsource(director).split("if __name__")[0]
    assert set(re.findall(r"^(?:from|import) (\S+)", text, re.M)) == {"hashlib", "json", "collections", "dataclasses", "cerebel.protocols", "cerebel.upper.relay"}
    assert set(re.findall(r"self\.mid\.(\w+)", text)) == {"pause"} and not re.search(r"bowl_1|stove_1|cabinet_1|\bcore\b|\.ex\b|runtime", text.replace("runtime/", ""))


def test_nothing_else_uses_it_and_the_old_entries_are_untouched():
    word = r"upper_(?:flow|plan|run|stats|synth)|upper\.director|import director|gen2_upper|chat_model"
    used = {str(p.relative_to(ROOT)) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py") if re.search(word, p.read_text())}
    assert used == MINE - {"src/cerebel/upper/director.py"} | {"src/cerebel/envs/libero/scene.py"}      # 场景那边只在说明里提到谁关掉自动画图；director.py 自己不提自己
    assert inspect.signature(uf.assemble).parameters["look"].default is False
    kept = ["src/cerebel/runtime", "src/cerebel/upper/relay.py", "src/cerebel/upper/planner.py", "src/cerebel/upper/clients.py", "src/cerebel/upper/eyes.py", "src/cerebel/evaluation/entry_rig.py", "src/cerebel/evaluation/elbow_flow.py", "src/cerebel/envs/libero/slack.py", "scripts/chat_entry.py", "scripts/chat_upper.py", "scripts/run_upper.py"]
    assert subprocess.run(["git", "diff", "--quiet", BASE, "--", *kept], cwd=ROOT).returncode == 0


def test_the_scene_is_the_same_unless_asked():
    """场景那个参数默认照旧；协议只多了注释。"""
    old = lambda p: subprocess.run(["git", "show", f"{BASE}:{p}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    code = lambda text: ast.unparse(ast.parse(text))
    now, was = (ROOT / "src/cerebel/envs/libero/scene.py").read_text(), old("src/cerebel/envs/libero/scene.py")
    back = now.replace(", draw_every_step=True):", "):").replace(", **({} if draw_every_step else {\"use_camera_obs\": False}))", ")")
    back = re.sub(r"    draw_every_step：.*?跑批关掉它。\n", "", back, flags=re.S)
    assert back == was and now.count("draw_every_step") == 3
    assert code((ROOT / "src/cerebel/protocols.py").read_text()) == code(old("src/cerebel/protocols.py"))
    a, b = (ROOT / "src/cerebel/protocols.py").read_text().splitlines(), old("src/cerebel/protocols.py").splitlines()
    more = [x for x in a if x not in b]
    assert len(a) == len(b) + 2 and len(more) == 2 and all(x.strip().startswith("#") and k in x for x, k in zip(more, ("arm_slack ", "arm_slack_ok")))


def test_far_is_this_arms():
    """−0.467 从机器人模型文件里的连杆尺寸另算；看一眼的数照 T。"""
    import math
    import xml.etree.ElementTree as E
    spec = importlib.util.find_spec("robosuite")
    if spec is None:
        pytest.skip("没有 robosuite")
    r = E.parse(Path(spec.origin).parent / "models/assets/robots/panda/robot.xml").getroot()
    at = {b.get("name"): [float(v) for v in b.get("pos").split()] for b in r.iter("body") if b.get("name") in ("link3", "link4", "link5")}
    far = -(math.atan2(at["link4"][0], -at["link3"][1]) + math.atan2(-at["link5"][0], at["link5"][1]))
    assert abs(far - uf.FAR) < 1e-5 and ef.LOOKS["look"] == ef.GLANCE


# ======================================================================
# 钥匙、发出去的内容
# ======================================================================
def test_no_key_no_raw_error_no_local_path():
    for p in MINE:
        text = (ROOT / p).read_text()
        assert not re.search(r"environ(\.get)?[\[(]\"OPENAI_API_KEY\"[\])](?!:|\s|$|\))", text) and not re.search(r"print\([^)]*(api_key|API_KEY\"\])", text), p
    from cerebel.evaluation import upper_flow
    assert "str(e)" not in inspect.getsource(upper_flow.Outlet) and "repr(e)" not in inspect.getsource(upper_flow.Outlet)
    t = plan.main("G1", plan.NEW, 2)
    m = syn.play_talk(t, slip=0.0)["meta"]
    sent = m["system"] + "".join(a["text"] for a in m["asks"])
    assert not re.search(r"/home|/tmp|cerebel|jingqi|gen2|ep0|seed|\.npz", sent, re.I) and m["asks"]


# ======================================================================
# 合成检查
# ======================================================================
def test_options_table_and_hand_worked_cases():
    assert syn.grid()[0] == [] and syn.by_hand() == []


def test_outlet_ledger_requests_and_assembly():
    assert syn.outlet_cases() == [] and syn.requests_same() == [] and syn.ledger() == [] and syn.fitted() == []


def test_synthetic_checks():
    res = syn.items(n_jobs=4, talks=60, going=24, every_=60, ids=3, meet=False)
    assert len(res) == 13 and not [(n, t) for n, ok, t in res if not ok]


def test_fake_batch_and_deliberate_errors(script, tmp_path):
    look = lambda: (us.STARTS, us.DRAWS, dict(us.SCALE), us.T_OLD, us.R_OLD, dict(script.SEALS), script.BASE, script.REGIONS, script.KEPT[0], script.TAG[0])
    keep = look()
    res = script.fake(tmp_path / "small", small=True)
    assert len(res) == 2 and not [(n, t) for n, ok, t in res if not ok]
    assert look() == keep                                           # 缩小的规模用完就还原


def test_a_person_talks_to_it(tmp_path):
    """真人用的脚本：真线程，两轮，停、改口、重来、退出，还没回来的问题作废，存得下。"""
    import time
    chat = load("chat_model")

    def typed():
        for wait, x in ((0.05, "把碗搁灶上"), (0.9, "停"), (0.1, "接着弄吧"), (1.2, "重来"), (0.05, "把碗搁灶上"), (0.05, "退出"), (0.0, "停")):
            time.sleep(wait)
            yield x + "\n"
    stub = chat.Stub()
    stub.ask = lambda *a: _quick(chat, *a)                          # 想得快一点
    world = syn.calm_town()
    world.init_states = [0, 1]
    n = chat.session(world, syn.kit_of(syn.Hands()), stub, typed(), tmp_path, hz=300, look=True, video=False, catch=False)
    rows = [json.loads(x) for x in (tmp_path / "session.jsonl").read_text().splitlines()]
    assert n == len(rows) == 2 and [r["finish"] for r in rows] == ["重来", "退出"] and [r["seed"] for r in rows] == [0, 1000] and rows[0]["fit"] == {"want": "look", "got": "look", "why": None}
    assert any(e["kind"] == "paused" for e in rows[0]["events"]) and (tmp_path / "round2.npz").exists()


def _quick(chat, *a):
    from unittest import mock
    with mock.patch.object(chat, "THINK", 0.1):
        return chat.Stub.ask(None, *a)


# ======================================================================
# 次序
# ======================================================================
def test_refuses_out_of_order(script, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="还没有过"):
        script.run("wire", 1)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: False)
    for go in (lambda: script.run("wire", 1), lambda: script.verify(3), lambda: script.gate(1), script.probe, lambda: script.speed(1)):
        with pytest.raises(SystemExit, match="之后改过代码"):
            go()
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    monkeypatch.setattr(script.batch, "head", lambda: "现在的提交")
    with pytest.raises(SystemExit, match="接线核对还没有核过"):
        script.run("scripts", 1)
    with pytest.raises(SystemExit, match="wire 还没有跑完"):
        script.wired(1)
    with pytest.raises(SystemExit, match="第 1 关还没有过"):
        script.run("first", 1)
    (tmp_path / "gates").mkdir()
    (tmp_path / "gates/gate1.json").write_text('{"passed": false}')      # 没过就停在那儿，不往下叫模型
    with pytest.raises(SystemExit, match="第 1 关还没有过"):
        script.run("first", 1)
    (tmp_path / "gates/gate1.json").write_text('{"passed": true}')
    with pytest.raises(SystemExit, match="核 key"):
        script.run("first", 1)
    with pytest.raises(SystemExit, match="第 2 关还没有过"):
        script.run("pairs0", 1)
    with pytest.raises(SystemExit, match="wire 还没有跑完"):
        script.gate(1)
    monkeypatch.setattr(script, "sealed", lambda: (["变了"], 3))
    with pytest.raises(SystemExit, match="旧记录变了"):
        script.run("wire", 1)
    monkeypatch.setattr(script, "sealed", lambda: ([], 3))
    monkeypatch.setattr(script, "golden_same", lambda: (False, ""))
    with pytest.raises(SystemExit, match="golden"):
        script.run("wire", 1)
    monkeypatch.setattr(script, "golden_same", lambda: (True, ""))
    with pytest.raises(SystemExit, match="提速还没有量过"):
        script.run("wire", 1)
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans/speed_A_draw.json").write_text('{"commit": "别的提交", "units": []}')
    (tmp_path / "speed").mkdir()
    (tmp_path / "speed/decision.json").write_text('{"draw": true}')
    with pytest.raises(SystemExit, match="同一个提交"):
        script.run("wire", 1)


def test_money_is_estimated_as_registered(script, tmp_path, monkeypatch):
    """登记写死的算式：已花的 + 还剩几次 × 平均每次；估过停线就不接着跑。"""
    x = script.estimate()
    assert x["new each"] == 0.02
    left = {"new": 6 * 100 * 3.3 + 100 * 4.4 + 50 * 4.2 + 120 * 5.0, "old": 200 * 3.2}
    assert x["left"] == pytest.approx(left) and x["spent"] == 0 and x["old each"] == 0.0124
    book = script.till()
    no = book.book("a", "old")
    book.paid(no, {"in": 1000, "out": 100, "cached": 0, "thought": 0}, "m")
    no = book.book("b", "new")
    book.paid(no, {"in": 2000, "out": 100, "cached": 0, "thought": 0}, "m")
    y = script.estimate()
    assert y["old each"] == 0.012 and y["new each"] == 0.02 and y["usd"] == pytest.approx(0.032 + left["new"] * 0.02 + left["old"] * 0.012, abs=1e-9)
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth/report.json").write_text('{"passed": true, "commit": "x"}')
    monkeypatch.setattr(script.batch, "same_code", lambda c: True)
    monkeypatch.setattr(script, "ready", lambda part: None)
    monkeypatch.setattr(script, "sealed", lambda: ([], 0))
    monkeypatch.setattr(script, "golden_same", lambda: (True, ""))
    for usd, why in ((85.0004, "停线"), (85.0, "提速还没有量过")):      # 拿原值比：多一点点也停；正好 85 不算过
        monkeypatch.setattr(script, "estimate", lambda usd=usd: {"usd": usd, "spent": 1.0, "left": {}, "calls": 2})
        with pytest.raises(SystemExit, match=why):
            script.run("first", 1)


def test_which_way_to_draw(script):
    rule = lambda same, *w: script.rule(same, dict(zip(("A draw", "A none", "B none", "B draw"), w)))[1]
    assert [rule(True, 100, 95, 95, 100), rule(True, 100, 96, 95, 100), rule(True, 100, 101, 80, 100), rule(False, 100, 50, 50, 100), rule(True, 100, 50, 100, 100)] == [True, False, False, False, False]


def test_the_worker_runs_every_kind(script, tmp_path, monkeypatch):
    """跑批的进程从清单到存盘走一遍：场景、策略、传输层是假的，别的都是真的。照剧本、新的、老的、插话、甲、乙，再重放；中断了接着跑不重做；账上停住了就不再跑。"""
    import cerebel.envs.libero as env
    from cerebel.policies import loading
    from cerebel import provenance
    made = []

    class Scene(syn.Town):
        def __init__(self, task_id, substeps=False, horizon=None, draw_every_step=True):
            super().__init__(1, plain=True)
            assert substeps and horizon == 1600 and draw_every_step is False
            self.init_states, self.name, self.jam, self.bend0 = list(range(50)), f"假的 {task_id}", False, 1.2
            made.append(task_id)

        def close(self):
            pass
    task_of = dict(enumerate(plan.SCENE))
    specs = [{"text": t, "goal": g, "task_id": task_of[k]} for k, (t, g) in enumerate(zip(syn.TEXTS, syn.GOALS))]
    monkeypatch.setattr(env, "LiberoGoalScene", Scene, raising=False)
    monkeypatch.setattr(script.batch, "rig", lambda: (syn.kit_of(syn.Hands()), specs, {"git_commit": "c", "git_dirty": False, "ckpt": "m", "ckpt_sha256": "x", "ema": "y", "control": "delta"}))
    monkeypatch.setattr(loading, "weights_digest", lambda d: "y")
    monkeypatch.setattr(provenance, "sha256_file", lambda p: "x")
    monkeypatch.setattr(syn.Hands, "state_dict", lambda self: {}, raising=False)

    def answer(sent):
        """照假上层的样子答：新的看能说的，老的看触发。"""
        keys = sent["text"]["format"]["schema"]["properties"]
        text = sent["input"][-1]["content"][0]["text"]
        if "decision" in keys:
            n = sum(x["role"] == "assistant" for x in sent["input"])
            return json.dumps(dict(zip(("decision", "instruction", "reason"), ("instruct", keys["instruction"]["enum"][0], "x") if n == 0 else ("finish", "", "x"))))
        can = keys["say"]["enum"]
        want = next((x for x in ("继续", "拿起碗，放到炉子") if x in can and "手退开了" not in text and "超时" not in text), "")
        return syn.ur.Parrot.answer(want, "working" if want else "done")
    real, sent = uf.Outlet, []
    monkeypatch.setattr(uf, "Outlet", lambda book, kind: real(book, kind, http=syn.served(answer=answer, log=sent), sleep=lambda s: None))
    a, b = syn.syn.arms()
    some = lambda *P: [[next(t for t in plan.tasks(part) if t["path"] == p)] for part, p in P]
    parts = {"wire": some(("wire", "wire/jia/steps/top_1_look_ep000.npz"), ("wire", "wire/yi/steps/wait_1_look_ep000.npz"), ("wire", "wire/bing/steps/G1_fake_ep000.npz")), "scripts": some(("scripts", "main/steps/G3_off_ep000.npz")),
             "first": some(("first", "talk/steps/t1_G7_new_ep000.npz")), "rest": some(("rest", "main/steps/G7_new_ep000.npz")) + [[next(t for t in plan.tasks("pairs0") if t["path"] == "main/steps/G1_old_ep000.npz")]], "replay2": some(("replay2", "replay/talk_t1_G7_new_ep000.npz"))}
    (tmp_path / "plans").mkdir()
    with a, b:
        for part, units in parts.items():
            (tmp_path / f"plans/{part}.json").write_text(json.dumps({"units": units, "draw": False}))
            script.worker(part, 0, 1)
            before = len(sent)
            script.worker(part, 0, 1)                               # 都有了：不重做，也不再叫
            assert len(sent) == before
    assert all((tmp_path / u[0]["path"]).exists() for units in parts.values() for u in units) and not list(tmp_path.rglob("part*_*.npz"))
    rec = {p.stem: us.hs.load(p) for p in tmp_path.rglob("*.npz")}
    m = rec["t1_G7_new_ep000"]["meta"]
    assert m["spoken"] and m["asks"][0]["till"] == [0] and m["asks"][0]["L"] == max(1, __import__("math").ceil(20 * m["asks"][0]["seconds"])) and m["draw"] is False and m["fit"]["got"] == "look"
    line = next(x for x in us.registered() if x["path"] == "talk/steps/t1_G7_new_ep000.npz")
    here = {"commit": "c", "ckpt_sha256": "x", "ema": "y", "draw": False}
    X = {x["path"]: x for x in us.registered()}
    assert {r["meta"]["path"]: script.sourced(r, X[r["meta"]["path"]], here) for r in rec.values()} == {u[0]["path"]: [] for units in parts.values() for u in units}      # 来源那几样：跑批的进程真写下来的，核对要认得
    assert syn.audit(rec["t1_G7_new_ep000"], line)[1] == [] and us.alike(rec["talk_t1_G7_new_ep000"], rec["t1_G7_new_ep000"], "丁", asks=True) == []
    assert us.one_old(rec["G1_old_ep000"], next(x for x in us.registered() if x["path"] == "main/steps/G1_old_ep000.npz"), us.numbers_of())["bad"] == [] and rec["G1_old_ep000"]["meta"]["asks"][0]["till"]
    book = script.till()
    assert book.told()["calls"] == len(sent) == sum(len(x["till"]) for r in rec.values() if not r["meta"]["path"].startswith("replay") for x in r["meta"].get("asks", []) if "till" in x) and set(book.told()["kinds"]) == {"new", "old"}
    used = [(no, r["meta"]["path"], x["usage"]) for r in rec.values() if not r["meta"]["path"].startswith("replay") for x in r["meta"].get("asks", []) for no in x.get("till", ())]
    assert script.on_the_books(used, book) == [] and len(script.on_the_books([*used, used[0]], book)) == 1 and len(script.on_the_books([(used[0][0], "别的局", used[0][2]), *used[1:]], book)) == 1 and len(script.on_the_books([(used[0][0], used[0][1], dict(used[0][2], out=1)), *used[1:]], book)) == 1
    book.stop("quota")
    (tmp_path / "plans/talks.json").write_text(json.dumps({"units": some(("talks", "talk/steps/t3_G1_new_ep001.npz")), "draw": False}))
    with pytest.raises(SystemExit, match="停住"):
        script.worker("talks", 0, 1)


def test_speed_is_decided_from_the_records(script, tmp_path, monkeypatch):
    """两道：逐位相同，墙上的钟都少。照原来画的那一份自己不对，不许定。"""
    import os
    from collections import defaultdict
    monkeypatch.setattr(script, "REGIONS", syn.REGIONS)
    monkeypatch.setattr(script, "DEVICE", "cpu")
    all_, X = us.speeds(), defaultdict(list)
    for k, v in all_.items():
        for arm in (us.SCRIPT, us.OLD, us.FAKE):
            x = next(x for x in v if x["arm"] == arm)
            X[k].append(x)
            script.save(tmp_path / x["path"], syn.play(x), git_dirty=False, began=1000.0, clock={"step": 1.0})
            end = 1000.0 + {"A draw": 100, "A none": 90, "B none": 90, "B draw": 100}[k]
            os.utime(tmp_path / x["path"], (end, end))
    y = script.decide(X)
    assert y["broken"] == [] and y["same"] and y["draw"] is False and y["saved"] == pytest.approx(0.1) and y["wall"]["A draw"] == 100
    p = tmp_path / X["B none"][0]["path"]
    rec = us.hs.load(p)
    rec["state_obj_pos"][-1, 0, 0] += 1e-12
    script.save(p, rec)
    os.utime(p, (1090.0, 1090.0))
    assert (z := script.decide(X))["draw"] is True and not z["same"] and z["broken"] == []      # 不同就照原来的画，不算核对没过
    p = tmp_path / X["A draw"][2]["path"]
    rec = us.hs.load(p)
    rec["meta"]["asks"].pop()
    script.save(p, rec)
    assert script.decide(X)["broken"]


def test_the_checking_side_is_written_separately():
    """核对那边不导入跑批、装配、上层、中间层；另写的重算只用 numpy 和标准库。"""
    tree = lambda p: ast.walk(ast.parse((ROOT / p).read_text()))
    imported = lambda p: {f"{n.module}.{a.name}" for n in tree(p) if isinstance(n, ast.ImportFrom) for a in n.names} | {a.name for n in tree(p) if isinstance(n, ast.Import) for a in n.names}
    assert {x for x in imported("src/cerebel/evaluation/upper_stats.py") if re.search(r"runtime|cerebel\.upper|slack|entry_rig|_flow|upper_|evaluation\.(leave|inflow|elbow)$", x)} == {"cerebel.evaluation.upper_synth"}      # 只有自检时才载入
    assert {x.split(".")[0] for x in imported("scripts/gen2_upper_recount.py")} == {"argparse", "json", "math", "collections", "fractions", "multiprocessing", "pathlib", "numpy"}
    rc = syn.recount()
    assert [us.SHORT[w] for w in us.WIDE] == list(rc.CODE) and rc.FIELDS == tuple(us.KEY_SAY.values()) and tuple(rc.I) == us.KEYS and {k: v[1] for k, v in rc.SAY.items()} == us.NUMBER and {k: set(v[2]) for k, v in rc.SAY.items()} == {k: set(us.MOVED_BY.get(k, ())) for k in us.NUMBER}
    B = us.books()
    assert {g: (x["scene"], tuple(us.finals(x["say"]))) for g, x in B["goals"].items()} == rc.GOAL and {k: tuple(v.values()) for k, v in us.BETS.items()} == rc.BETS and tuple(us.BET_SAY.values()) == rc.ASKED and rc.STOP == set(us.STOPS)
    assert batch.load_json.__module__ == "cerebel.evaluation.batch"
