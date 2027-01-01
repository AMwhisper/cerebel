"""补停、继续、取消（U 补，docs/gen2/upper_fix.md）：设计原文不变；清单、段数、算式和登记的一样；该不动的一个字不动；查的那份不导入 director 和状态机；
丁组、真线程、18 种弄错；3.8 写哪半句、为什么；判据的数法。不需要 LIBERO，不联网。"""
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import upper_fix_plan as fx
from cerebel.evaluation import upper_fix_rules as rules
from cerebel.evaluation import upper_fix_stats as fs
from cerebel.evaluation import upper_fix_synth as syn
from cerebel.evaluation import upper_stats as us
from cerebel.protocols import Event
from cerebel.upper import director as dr
from cerebel.upper.relay import Words

ROOT = Path(__file__).resolve().parents[1]
START = "4521941"                                                   # 从哪个提交开始改的
DOC = (ROOT / fx.DOC).read_text()


def test_design_text_and_lists_are_the_registered_ones():
    d = (ROOT / fx.DOC).read_bytes()
    a = d.index("# 补停、继续、取消（U 补）· 设计草稿（第 3 稿）".encode())
    assert hashlib.sha256(d[a: a + fx.DESIGN_BYTES]).hexdigest() == fx.DESIGN_SHA256
    rows = re.findall(r"^\| \d+ \| `(\S+\.npz)` \| (\d+) \| (\d+) \|", DOC, re.M)
    assert [(p, int(n), int(s)) for p, n, s in rows] == list(fx.SIXTEEN)
    seeds = [[int(x) for x in m] for m in re.findall(r"^\| (\d) \| (\d+) \| (\d{6}) \| (\d{6}) \| (\d+) \| (\d{6}) \|", DOC, re.M)]
    assert seeds == [[j, fx.one("A", j, a)["start"], fx.one("A", j, a)["seed"], fx.one("B", j, a)["seed"], c, fx.one("C", j, c)["seed"]] for j, (a, c) in enumerate(zip(fx.STARTS["A"], fx.STARTS["C"]))]
    design = d[a: a + fx.DESIGN_BYTES].decode()
    assert "A、B：" + "、".join(map(str, fx.STARTS["A"])) + "，候补 " + "、".join(map(str, fx.SPARE["A"])) in design and "C：" + "、".join(map(str, fx.STARTS["C"])) + "，候补 " + "、".join(map(str, fx.SPARE["C"])) in design
    assert len(fx.replays()) == 870 and (fx.CALLS, fx.USD) == (300, 6_000_000)
    assert [x[0] for x in fx.LINES["A"]] == [0, 6, 46] and [x[0] for x in fx.LINES["B"]] == [0, 4] and [x[0] for x in fx.LINES["C"]] == [2, 42]


def test_groups_are_the_registered_formula():
    G = syn.groups()
    assert {k: len(v) for k, v in G.items()} == {"甲": 4416, "乙": 5376, "丙": 648, "丁": 124, "戊": 4000} and sum(map(len, G.values())) == 14564
    table = {m[0]: [int(x) for x in m[1:]] for m in re.findall(r"^\| ((?:底子|落点一|末句落点|几步答) × \S+) \| (\d+)/\d+，(\d+)～(\d+) \| (\d+)/\d+，(\d+)～(\d+) \|", DOC, re.M)}
    key = {"底子": lambda x: x["base"], "落点一": lambda x: x["land"][0], "末句落点": lambda x: x["land"][-1], "几步答": lambda x: x["L"], "答什么": lambda x: x["kind"]}
    assert len(table) == 10
    for name, want in table.items():
        a, b = name.split(" × ")
        got = []
        for g in ("甲", "乙"):
            n = list({(key[a](x), key[b](x)): 0 for x in G[g]} | {})
            c = [sum((key[a](x), key[b](x)) == k for x in G[g]) for k in n]
            got += [len(n), min(c), max(c)]
        assert got == want, name
    assert len({(tuple(x["words"]), tuple(x["gaps"]), x["base"]) for x in G["甲"]}) == 4416 and len({(tuple(x["words"]), tuple(x["gaps"])) for x in G["乙"]}) == 5376


def test_the_rest_is_untouched():
    kept = ["src/cerebel/upper/relay.py", "src/cerebel/runtime", "src/cerebel/protocols.py", "src/cerebel/envs", "scripts/chat_model.py", "src/cerebel/upper/planner.py", "scripts/gen2_upper.py", "scripts/gen2_upper_recount.py", *(f"src/cerebel/evaluation/upper_{x}.py" for x in ("flow", "plan", "run")), "docs/gen2/upper_direct.md"]
    assert subprocess.run(["git", "diff", "--quiet", START, "--", *kept], cwd=ROOT).returncode == 0
    old = subprocess.run(["git", "show", f"{START}:src/cerebel/upper/director.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    prompt = lambda t: next(n.value.value for n in ast.parse(t).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPT")
    assert prompt(old) == dr.PROMPT


def test_the_checker_stands_alone():
    t = (ROOT / "src/cerebel/evaluation/upper_fix_rules.py").read_text()
    assert {n.split(".")[0] for n in re.findall(r"^(?:from|import) (\S+)", t, re.M)} == {"re", "bisect"}
    table = re.findall(r"^\| ([^|]+?) \| [^|]+ \|$", DOC[DOC.index("条目：\n"):DOC.index("- 听见的时候那一步")], re.M)
    assert [x for x in table if x not in ("条", "---")] == list(rules.RULES)
    wrong = dict(re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", DOC[DOC.index("## 丙：故意弄错"):DOC.index("18 种。每一种")], re.M))
    assert {k: v for k, v in wrong.items() if k not in ("弄错", "---")} == {k: v[2] for k, v in syn.WRONG.items()}


@pytest.mark.parametrize("case", syn.CASES)
def test_registered_cases(case):
    for n in range(len(syn.STEPS)):
        assert syn.run(("丁", syn.CASES.index(case) * len(syn.STEPS) + n))["bad"] == []
    assert syn.unwrapped(case, 5)


def test_a_sample_of_the_rotated_groups():
    rng = np.random.default_rng(0)
    for g in ("甲", "乙", "丙", "戊"):
        for i in rng.permutation(len(syn.groups()[g]))[:12]:
            assert syn.run((g, int(i)))["bad"] == [], (g, i)


@pytest.mark.parametrize("k", syn.THREADS)
def test_real_threads(k):
    assert syn.one_thread(k)[0] == []


@pytest.mark.parametrize("name", list(syn.WRONG))
def test_deliberate_errors_are_caught(name):
    _, clean, got, by = syn.mutant(name)
    assert clean == [] and by in got


# ======================================================================
# 只喂 director：3.8 写哪半句、为什么，手没有停着就不写还在哪一件
# ======================================================================
class Box:
    def __init__(self):
        self.q, self.r = None, None

    def send(self, q, step):
        self.q = q

    def fetch(self, step):
        r, self.r = self.r, None
        return r


def made(look):
    w = Words(places={"炉子": "S", "盘子": "P"}, say={"放到炉子": "S", "放到盘子": "P", "打开炉子": "F", "拿起碗": "拿"}, only={}, phrases={}, pick="拿")
    d = dr.Director(w, {"拿起碗": "a", "拿起碗，放到炉子": "b", "打开炉子": "c"}, Box(), lambda s: [(s, b"x")])
    d.mid = type("M", (), {"step": 0, "pause": lambda self: None, "cancel": lambda self: None, "pressed": lambda self: set()})()
    d.look = lambda: look[0]
    return d


def look(mode=dr.RUN, phase=dr.NONE, hand=dr.EMPTY, held=0, **kw):
    return dr.Look(mode, held, phase, hand, *(kw.get(k, False) for k in ("picked", "firm", "now", "at_stop", "locked", "checking", "pending")))


say = lambda s, state="working", asks="nothing": dr.Reply(json.dumps({"say": s, "state": state, "asks": asks, "to_person": "好"}))


def test_only_the_half_that_failed_is_written():
    L = [look()]
    d = made(L)
    d.hear("碗搁灶上")
    d.start("t")
    d.desk.r = say("拿起碗，放到炉子")
    assert d.on_tick(1).instruction == "拿" and d.due["say"] == "拿起碗，放到炉子" and d.bar
    d._s = dr.Relay.__init__.__globals__["State"](asked=True)      # 拿起接了，可是已经问过放哪儿：后半句当场下达，被拒
    d.on_tick(2)
    assert list(d.due["left"].values()) == ["放到炉子"] and d.bar
    d.on_event(Event("refused", "S", 2, 0, 0, {"asked": "instruct", "why": "hand_full", "text": "还没拿稳"}))
    assert d.lost == ("放到炉子", "不接：还没拿稳") and d.due is None and d.bar
    d.turn(3)
    assert "Your last answer, 放到炉子, did not take effect (不接：还没拿稳)." in d.desk.q.text.split("\n") and "Not settled yet. The person said: 碗搁灶上" in d.desk.q.text.split("\n")


def test_still_on_is_written_only_while_stopped():
    L = [look(phase=dr.ACT)]
    d = made(L)
    d.start("t")
    d.hear("不对，放盘子")
    d.on_event(Event("paused", "S", 1, 0, 0, {}))
    L[0] = look(dr.PAUSED, dr.ACT, dr.EMPTY, 12)
    d.turn(2)
    d.desk.r = say("换成打开炉子")
    d.turn(3)
    d.hear("停")
    d.hear("继续")
    d.on_event(Event("paused", "S", 3, 0, 0, {"already": True}))
    d.turn(4)
    lines = d.desk.q.text.split("\n")
    assert lines[1:3] == ["Not settled yet. The person said: 不对，放盘子", "Your last answer, 换成打开炉子, did not take effect (the person stopped it first). The arm is still on: 放到炉子."]
    assert [v["text"] for v in d.voiced if v["kind"] == "ask_first"] == ["先问清你刚才那句，再动"]


def test_words_said_before_the_start():
    d = made([look()])
    for x in ("打开炉子", "停"):
        d.hear(x)
    assert d.voiced[-1]["text"] == "还没开始，先不动。说继续再做" and not any(t["kind"] == "nothing" for t in d.told)
    d.start("t")
    assert d.desk.q is None
    d.hear("继续")
    d.turn(1)
    assert d.desk.q.text.split("\n")[1:3] == ["The person said: 打开炉子", "The person said: 继续"]
    d = made([look()])
    for x in ("打开炉子", "取消", "停"):
        d.hear(x)
    assert d.voiced[-1]["text"] == "好，还没开始的都不做了" and d.told[-1]["text"] == "这会儿没有在做的，不用停"
    d.start("t")
    d.hear("继续")
    assert d.told[-1]["text"] == "没有停着的活，不用继续" and d.desk.q is None


# ======================================================================
# 判据怎么数
# ======================================================================
def record(who, asks, heard, spoken, issued=(), events=()):
    return {"follow_who": np.array(who), "meta": {"asks": asks, "heard": heard, "spoken": spoken, "issued": [list(v) for v in issued], "events": list(events)}}


def test_third_and_fourth():
    h, s = [{"who": "人", "step": 2, "text": "放盘子"}], [{"what": "放盘子", "step": 2}]
    a = [{"fate": "dropped", "at": 4, "step": 3, "text": "The person said: 放盘子"}, {"fate": "taken", "at": 7, "step": 5, "text": "x\nNot settled yet. The person said: 放盘子"}]
    assert fs.third(record([0, 0, 1, 1, 1, 1, 1, 0, 0], a, h, s)) == (True, None)
    assert fs.third(record([0, 0, 1, 1, 1, 3, 1, 0, 0], a, h, s)) == (False, 6) and fs.third(record([0, 0, 1, 1, 1, 1, 1, 0], a[:1], h, s)) == (False, 8)
    P, F, K = fs.PUT_PLATE, fs.PUT_STOVE, {"kind": "unpaused", "step": 9, "instruction": fs.PUT_STOVE, "info": {"switched": None}}
    four = lambda issued, events=(): fs.fourth(record([1] * 20, a, h, s, [(1, F), *issued], events), "A")
    assert four([(9, P)]) and four([(9, P), (15, us.WHOLE["打开炉子"])]) and not four([(12, P)], [K]) and not four([(9, P), (15, F)]) and not four([]) and not four([(9, us.WHOLE["打开炉子"]), (12, P)])
    c = lambda issued: fs.fourth(record([1] * 20, a, h, [{"what": "停", "step": 2}, {"what": "继续", "step": 8}], issued), "C")
    assert c([(9, us.PICK)]) and not c([(5, us.PICK)]) and not c([(9, us.WHOLE["打开炉子"])])


def test_lines_and_refills():
    R = [{"group": k, "j": j, "reached": True, "lost": False, "third": (True, None), "fourth": True} for k in fx.ABC for j in range(10)]
    got = fs.judge(R, [False] * 43 + [True] * 5)
    assert [got[k]["过"] for k in "三四五"] == [True] * 3 and fs.judge(R, [False] * 42 + [True] * 6)["五"]["过"] is False and fs.judge(R, [False] * 47)["五"]["过"] is None
    assert fs.judge([dict(r, fourth=not (r["group"] in "AB" and r["j"] == 0)) for r in R], None)["四"]["过"] and not fs.judge([dict(r, fourth=not (r["group"] in "AB" and r["j"] == 0) and (r["group"], r["j"]) != ("A", 1)) for r in R], None)["四"]["过"]
    assert fs.judge(R[1:], None)["三"]["过"] is None and fs.judge([dict(r, third=(r["j"] > 0, 5)) for r in R], None)["三"]["过"] is False
    first = {(k, j, s): True for k in fx.ABC for j, s in enumerate(fx.STARTS[k])}
    assert fs.refill(first) == [] and fs.refill({**first, ("A", 0, 0): False, ("C", 9, 16): False}) == [("A", 0, 14), ("C", 9, 17)]
    none = {k: False for k in first}
    assert len(fs.refill(none)) == fx.REFILL and fs.refill({**none, **{("A", j, s): False for j, s in enumerate(fx.SPARE["A"])}}) == []


def test_only_that_line_may_change():
    path, no = fx.SIXTEEN[0][0], fx.SIXTEEN[0][1]
    rec = lambda *t: {"meta": {"asks": [{"no": k, "text": x} for k, x in enumerate(t)]}}
    old = ["a", "b", "You can say now:\n取消\nImages"]
    new = ["a", "b", old[2].replace("取消", rules.GRIP)]
    assert no == 2 and fs.texts_apart(rec(*new), rec(*old), path) == ([], [[2, "取消", rules.GRIP]]) and rules.GRIP == "取消" + dr.SHAKY == "取消" + us.GRIP_NOTE
    assert fs.texts_apart(rec(*old), rec(*old), path)[0] and fs.texts_apart(rec("x", *new[1:]), rec(*old), path)[0] and fs.texts_apart(rec(*new), rec(*old), "main/steps/G1_new_ep000.npz")[0]
