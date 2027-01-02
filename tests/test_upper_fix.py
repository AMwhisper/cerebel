"""补停、继续、取消（U 补，docs/gen2/upper_fix.md）：设计原文不变；清单、段数、算式和登记的一样；该不动的一个字不动；查的那份不导入 director 和状态机；
丁组、真线程、18 种弄错；3.8 写哪半句、为什么；判据的数法。不需要 LIBERO，不联网。"""
import ast
import copy
import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import inflow_synth
from cerebel.evaluation import upper_fix_plan as fx
from cerebel.evaluation import upper_fix_rules as rules
from cerebel.evaluation import upper_fix_run as fr
from cerebel.evaluation import upper_fix_stats as fs
from cerebel.evaluation import upper_fix_synth as syn
from cerebel.evaluation import upper_flow as uf
from cerebel.evaluation import upper_plan as plan
from cerebel.evaluation import upper_stats as us
from cerebel.evaluation import upper_synth as town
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
    assert {k: len(v) for k, v in G.items()} == {"甲": 4416, "乙": 5376, "丙": 648, "丁": 160, "戊": 4000} and sum(map(len, G.values())) == 14600      # 丁组小补添了 9 条
    small = DOC[DOC.index("# 小补（登记"):]
    assert [x for x in re.findall(r"^\| (\d+) \| [^|]+ \|$", small[: small.index("**真线程添 4 种**")], re.M)] == list(syn.CASES[31:])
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
    kept = ["src/cerebel/upper/relay.py", "src/cerebel/runtime", "src/cerebel/protocols.py", "src/cerebel/envs", "scripts/chat_entry.py", "src/cerebel/evaluation/entry_rig.py", "src/cerebel/upper/planner.py", "scripts/gen2_upper.py", "scripts/gen2_upper_recount.py", *(f"src/cerebel/evaluation/upper_{x}.py" for x in ("plan", "run")), "docs/gen2/upper_direct.md"]      # chat_model.py、upper_flow.py 小补准许改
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
    small = DOC[DOC.index("**丙添 3 种**"):]
    wrong |= {a.replace("，不照", "，不照"): b.split("：")[-1] for a, b in re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", small[: small.index("最后一种真的流程里碰不到")], re.M)}
    assert {k: v for k, v in wrong.items() if k not in ("弄错", "---")} == {k: v[2] for k, v in syn.WRONG.items()} and len(syn.WRONG) == 21


@pytest.mark.parametrize("case", syn.CASES)
def test_registered_cases(case):
    for n, L in enumerate(syn.STEPS):
        r = syn.run(("丁", syn.CASES.index(case) * len(syn.STEPS) + n))
        assert r["bad"] == [] and r["struck"] == ((case, L) not in syn.CANNOT) and r["tail"] >= 3 * L + syn.TAIL      # 真落在要落的那一刻；尾巴够长
    assert syn.unwrapped(case, 5)


def test_a_sample_of_the_rotated_groups():
    rng = np.random.default_rng(0)
    for g in ("甲", "乙", "丙", "戊"):
        for i in rng.permutation(len(syn.groups()[g]))[:12]:
            assert syn.run((g, int(i)))["bad"] == [], (g, i)


@pytest.mark.parametrize("k", syn.THREADS)
def test_real_threads(k):
    assert syn.one_thread(k)[0] == []


@pytest.mark.parametrize("k", syn.NEWER)
def test_one_lock_leaves_no_gap(k):
    """记下听见以后、放进去以前硬切线程：共一把锁的一步都不多走，不共的看得见多走 1 步；印字卡住，手照样停。"""
    r = syn.one_new_thread(k)
    assert r["犯规"] == [] and r["反例看得见"], r["说明"]


def test_a_jam_that_was_not_reached_does_not_pass():
    """印字卡住那一条：哪一处等不到、没有堵满、停以后多走了一步，都不算过。"""
    good = {"没测成": [], "停以前": 5, "停以后": [], "堵了": 5.1, "堵着走了": 200, "次序": True}
    assert syn.jam_bad(good) == []
    for k, v in (("没测成", ["印字没有堵住"]), ("停以前", 4), ("停以后", [80]), ("堵了", 4.9), ("堵着走了", 49), ("次序", False)):
        assert syn.jam_bad({**good, k: v}), k


def test_the_lock_is_shared_before_the_hand_over():
    d = made([look()])
    rig = type("R", (), {"mid": type("M", (), {"_key": object()})()})()
    uf.one_lock(rig, d)
    assert rig.mid._key is d._key
    d.mid = rig.mid
    with pytest.raises(RuntimeError, match="已经交出去"):
        uf.one_lock(rig, d)
    for f in ("scripts/chat_model.py", "src/cerebel/evaluation/upper_fix_run.py", "src/cerebel/evaluation/upper_fix_synth.py"):
        assert "one_lock(rig, up)" in (ROOT / f).read_text()


def test_only_the_two_main_groups_are_counted():
    """第二张覆盖表只数甲、乙；每一次没归类的都说得出为什么。"""
    for g in ("丙", "丁", "戊"):
        r = syn.run((g, 0))
        assert not r["met"] and not r["shown"]
    r = syn.run(("甲", 100))
    assert sum(v for k, v in r["met"].items() if k[0] == "二" and k[2] != "被拒") + sum(r["left_out"].values()) == r["asks"] > 0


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


def sent(d, text, at=2):
    """上层说了 text，收下、定下。"""
    d.desk.r = say(text)
    return d.on_tick(at)


def stopped(word="停", **info):
    """改口以后上层答换成，中间层办下来了，回执还没到，人开口 → 回执到了以后的 director。"""
    L = [look(dr.PAUSED, dr.ACT, dr.EMPTY, 12)]
    d = made(L)
    d.start("t")
    d.hear("不对，放盘子")
    d.on_event(Event("paused", "S", 1, 0, 0, {}))
    d.turn(1)
    assert sent(d, "换成打开炉子").kind == "switch"
    d.hear(word)
    return d, L


def test_a_late_receipt_only_mends_the_old_words():
    d, L = stopped()
    assert d.lost == ("换成打开炉子", dr.STOPPED) and d.bar
    d.on_event(Event("unpaused", "S", 3, 0, 0, {"switched": "F"}))  # 其实换好了
    assert d.lost is None and d.bar and d.due is None and d.unsettled == ["不对，放盘子"] and not any(o["what"] == "settled" for o in d.order)      # 不算办妥，不放行，原话照留
    d.on_event(Event("paused", "F", 3, 0, 0, {}))
    d.hear("继续")
    d.turn(4)
    assert d.desk.q.text.split("\n")[1] == "Not settled yet. The person said: 不对，放盘子" and "did not take effect" not in d.desk.q.text
    for ev, why in ((Event("refused", "F", 3, 0, 0, {"asked": "switch", "why": "hand_full", "text": "手里有碗"}), "没换成：手里有碗"), (Event("unpaused", "S", 3, 0, 0, {"switched": "P"}), "换成“放到盘子”了")):
        d, _ = stopped()
        d.on_event(ev)                                              # 真的原因是中间层的原话，不是人先喊了停
        assert d.lost == ("换成打开炉子", why) and d.bar
    d, _ = stopped("取消")
    d.on_event(Event("unpaused", "S", 3, 0, 0, {"switched": "F"}))
    assert d.lost is None and d.off and d.gone is None
    d, _ = stopped()
    d.on_event(Event("paused", "S", 3, 0, 0, {"already": True, "voided": ["switch"]}))
    d.on_event(Event("unpaused", "S", 3, 0, 0, {"switched": "F"}))  # 那一句早被停掉了，这一条不是它的
    assert d.lost == ("换成打开炉子", dr.STOPPED)


def test_printing_never_holds_anyone_up():
    import threading
    import time
    spec = importlib.util.spec_from_file_location("chat_model", ROOT / "scripts/chat_model.py")
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    go, out = threading.Event(), []
    p = chat.Printer(lambda x: (go.wait(20), out.append(x)))
    t = time.monotonic()
    for k in range(50):
        p(k)
    assert time.monotonic() - t < 0.5 and out == []
    t = time.monotonic()
    p.close(0.3)                                                    # 印不完也不多等
    assert 0.2 < time.monotonic() - t < 2
    go.set()
    p.t.join(5)
    assert out == list(range(50))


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


# ======================================================================
# 正式核对走的两条路，用假世界的局真走一遍：甲的 compare，丁的 talk_one
# ======================================================================
@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gen2_upper_fix", ROOT / "scripts/gen2_upper_fix.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path / "new")
    monkeypatch.setattr(m, "OLD", tmp_path / "old")
    monkeypatch.setattr(m, "fed", lambda say, rec, g: us.RULES.feeds(rec, g["b"], inflow_synth.VEC, None, m.Config(), us.RULES.places())[0] if g["b"] is not None else [])
    monkeypatch.setattr(town, "GOAL_OF", town.GOAL_OF)
    return m


def save(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in rec.items() if k != "meta"}, meta=np.array(json.dumps(rec["meta"], ensure_ascii=False, default=lambda v: v.item())))


def fixed():
    nums, B, system = town.told()
    return town.REGIONS, town.num(), nums, B, system


FROM = {"git_commit": "x", "git_dirty": False, "ckpt_sha256": hd.CKPT_SHA256, "ema_after": hd.CKPT_EMA}


def replayed(t):
    """一局旧的、照它存下的答复重放的新的。旧的是旧字，没有先后。"""
    old = town.play_talk(t)
    old["meta"] |= FROM
    for a in old["meta"]["asks"]:
        a["text"] = a["text"].replace(rules.GRIP, "取消")
    new = plan.sames([t["path"]], "replay")[0]
    a, b = inflow_synth.arms()
    with a, b:
        r, full, log, kept = fr.replay(town.town(t), town.kit_of(town.hands(t)), inflow_synth.book(), new, t["start"], town.GOALS, old["meta"]["asks"])
        rec = inflow_synth.saved(log, r, full, new)
    return new, old, dict(rec, meta={**rec["meta"], **FROM}), kept


RESUMED, SWITCHED, CANCELLED = plan.talk(4, 1), plan.talk(2, 1), plan.talk(5, 1)


@pytest.mark.parametrize("t, kind", [(RESUMED, "resumed"), (SWITCHED, "switched"), (CANCELLED, "cancelled")])
def test_replays_are_checked_the_way_the_batch_does(script, t, kind):
    new, old, rec, _ = replayed(t)
    assert any(x["kind"] == kind for x in rec["meta"]["told"]) and any(o["what"] == "edge" for o in rec["meta"]["order"])
    save(script.OLD / t["path"], old)

    def bad(r):
        save(script.BASE / new["path"], r)
        x = script.compare(None, fixed(), inflow_synth.fresh(), "x", new)
        return {b[0] for b in x["bad"]}, x
    got, x = bad(rec)
    assert got == set() and x["changed"] == [] and x["steps"] == len(rec["follow_who"])
    said = next(h for h in rec["meta"]["heard"] if h["who"] == "人" and h["step"])["step"]
    if kind == "cancelled":
        said = next(h for h in rec["meta"]["heard"] if h["text"] == "取消")["step"]
    w = copy.deepcopy(rec)
    w["follow_who"][said + 3] = us.RULES.POLICY                     # 说了以后多动一步
    want = {"resumed": "规矩：停和取消按得到", "switched": "规矩：问清再动", "cancelled": "规矩：取消就是取消"}[kind]
    assert {want, "新旧逐位相同", "新回放照新规矩另推"} <= bad(w)[0]
    w = copy.deepcopy(rec)
    w["meta"]["order"] = [o for o in w["meta"]["order"] if o["what"] != "edge"]      # 没有记边界：查不下去也算没过
    assert bad(w)[0] == {"规矩：查不下去"}
    w = copy.deepcopy(rec)
    w["meta"]["asks"][1]["text"] += " "
    assert {"问话的文字"} <= bad(w)[0]


def test_the_whole_request_is_kept(script, monkeypatch):
    t = plan.main("G8", plan.NEW, 16)                               # 假世界里没拿稳的一局：最后一问只能说取消
    n = 1
    monkeypatch.setattr(fr, "NEED", {t["path"]: n})
    monkeypatch.setattr(fs, "NEED", {(t["path"], n): 0})
    monkeypatch.setattr(fs, "NEED_NO", {t["path"]: n})
    new, old, rec, kept = replayed(t)
    assert kept["can"] == ["取消"] and rules.GRIP in kept["text"] and fs.request_bad(kept, old, t["path"]) == [] and kept["history"][0][0] == "user"
    save(script.OLD / t["path"], old)
    save(script.BASE / new["path"], rec)
    q = script.BASE / "requests" / (Path(new["path"]).stem + ".json")
    q.parent.mkdir(parents=True)
    q.write_text(json.dumps({"src": t["path"], **kept}, ensure_ascii=False))
    x = script.compare(None, fixed(), inflow_synth.fresh(), "x", new)
    assert x["bad"] == [] and x["changed"] == [[n, "取消", rules.GRIP]]
    for k, v in (("images", kept["images"][::-1]), ("history", kept["history"][:-1]), ("text", kept["text"] + " "), ("system", "x")):
        assert fs.request_bad({**kept, k: v}, old, t["path"]), k


@pytest.mark.parametrize("kind, start", [("A", 4), ("B", 4), ("C", 2)])
def test_live_rounds_are_checked_the_way_the_report_does(tmp_path, kind, start):
    t = fx.one(kind, 1, start)
    a, b = inflow_synth.arms()
    with a, b:
        r, full, log = fr.talk(town.calm_town(), town.kit_of(town.Hands()), inflow_synth.book(), t, t["start"], town.GOALS, fr.fake_outlet(uf.Till(tmp_path)))
        rec = inflow_synth.saved(log, r, full, t)
    regions, num, nums, B, system = fixed()
    one = lambda x: fs.talk_one(x, t, regions, num, nums, B, inflow_synth.fresh(), system)
    x = one(rec)
    assert x["bad"] == [] and x["row"]["reached"] and x["row"]["fourth"] and [v["what"] for v in x["row"]["spoken"]] == [w for _, w in t["cues"]]
    steps = [v["step"] for v in x["row"]["spoken"]]
    assert [s - steps[0] for s in steps] == [n - t["cues"][0][0] for n, _ in t["cues"]]
    if kind == "C":
        done = next(v["step"] for v in rec["meta"]["told"] if v["text"] == fr.WINE)
        assert steps[0] == done + 2 and x["row"]["spoken"][0]["thinking"]
    else:
        assert x["row"]["third"] == (True, None)
    w = copy.deepcopy(rec)
    w["follow_who"][steps[0] + 3] = us.RULES.POLICY
    y = one(w)
    assert {r for r, _ in y["bad"]} & {"规矩：问清再动", "规矩：停和取消按得到"} and (kind == "C" or y["row"]["third"] == (False, steps[0] + 4))


# ======================================================================
# 平时用的入口 chat_model.py：看一眼默认开着；账不许落在封存的上面
# ======================================================================
@pytest.fixture
def chat():
    return syn.chat_script()


def test_the_everyday_ledger_never_lands_on_a_sealed_one(chat, tmp_path, monkeypatch):
    """ROOT 换成别处，照真路径里的名字也认得出来。全用造出来的假账。"""
    monkeypatch.setattr(chat, "ROOT", tmp_path / "empty")
    (tmp_path / "empty").mkdir()
    for name in ("gen2_upper", "gen2_upper_fix"):
        till = tmp_path / f"main/runs/{name}/till"
        till.mkdir(parents=True)
        (till / "till.jsonl").write_bytes(b"sealed\n")
        (tmp_path / f"to_{name}").symlink_to(till)
        (tmp_path / f"in_{name}").mkdir()
        (tmp_path / f"in_{name}/till.jsonl").symlink_to(till / "till.jsonl")
        for x in (till, till.parent, till / "../till", tmp_path / f"to_{name}", tmp_path / f"in_{name}"):
            with pytest.raises(SystemExit, match="已经封存"):
                chat.open_till(str(x), 20)
        assert (till / "till.jsonl").read_bytes() == b"sealed\n" and [p.name for p in till.iterdir()] == ["till.jsonl"]
    assert chat.safe_till(tmp_path / "main/runs/gen2_upper_fix_b/till") and chat.safe_till(chat.TILL) == tmp_path / "empty/runs/interactive/till"
    monkeypatch.undo()
    for x in ("runs/gen2_upper/till", "runs/gen2_upper_fix/till"):  # 这个工作树里的，只问路径，不写
        with pytest.raises(SystemExit, match="已经封存"):
            chat.safe_till(x)


def test_the_everyday_limit_can_be_raised_but_other_stops_stay(chat, tmp_path, capsys):
    t = chat.open_till(tmp_path / "a", 0.06)
    assert (t.calls, t.usd) == (1500, 60_000) and "账上用了 0 次，约 0.00 美元；累计到 1,500 次或者 0.06 美元就停" in capsys.readouterr().out
    n = t.book("demo", "demo")
    t.paid(n, {"in": 5000, "out": 500, "cached": 0, "thought": 0}, "m")
    assert t.book("demo", "demo") is None and t.told()["stops"] == ["usd"]
    assert chat.open_till(tmp_path / "a", 0.06).told()["stops"] == ["usd"] and "已经停住了" in capsys.readouterr().out
    assert chat.open_till(tmp_path / "a", 20).told()["stops"] == [] and "已经停住了" not in capsys.readouterr().out
    t.stop("auth")
    assert chat.open_till(tmp_path / "a", 20).told()["stops"] == ["auth"]      # 鉴权、额度、模型名停住的，人查清以后才放开


def test_the_look_is_on_unless_told_otherwise(chat, tmp_path, monkeypatch):
    import types
    seen = []
    libero = types.ModuleType("cerebel.envs.libero")
    libero.LiberoGoalScene = lambda *a, **kw: types.SimpleNamespace(close=lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "cerebel.envs.libero", libero)
    from cerebel.evaluation import batch
    monkeypatch.setattr(batch, "rig", lambda: (None, [{"task_id": k} for k in range(11)], {}))
    monkeypatch.setattr(chat, "session", lambda *a, look, **kw: seen.append(look))
    for k, more in enumerate(([], ["--look"], ["--no_look"], ["--look", "--no_look"])):
        monkeypatch.setattr("sys.argv", ["chat_model.py", "--fake", "--no_show", "--out", str(tmp_path / str(k)), *more])
        chat.main()
    assert seen == [True, True, False, False]
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr("sys.argv", ["chat_model.py", "--no_show", "--till", "runs/gen2_upper/till", "--out", str(tmp_path / "no")])
    with pytest.raises(SystemExit, match="已经封存"):
        chat.main()
    assert not (tmp_path / "no").exists()                           # 账不对，什么都没有建


# ======================================================================
# 换入口的更正：平时那本账。抢锁、到顶、--lift、说明里的命令，全用假账
# ======================================================================
def clean(rows, n):
    assert len(rows) == n and [x for x in rows if x["不对"]] == []


def test_two_processes_never_lose_a_stop(tmp_path):
    """旧写法三种都丢，是反例；新写法，乙先写进去的、排着队等锁的，停因都还在。"""
    clean(syn.races(tmp_path), 15)


def test_both_limits_are_counted_from_what_is_left(tmp_path):
    clean(syn.limits(tmp_path), 30)


def test_lifting_by_hand(tmp_path):
    clean(syn.lifts(tmp_path), 25)


def test_commands_in_the_notes_run_as_written(tmp_path):
    clean(syn.copied(tmp_path), 5)                                  # --fake 那一条要开真场景，在 gen2_upper_fix.py ledger 里走
    assert len(syn.commands()) == 6 and all(any(x in c for c in syn.commands()) for x in ("--usd 30 --calls", "--lift", "--fake", "--no_look"))
    for f in syn.TOLD_IN[:-1]:                                      # 平时的账不再叫人用 gen2_upper.py 放开；专题里留着旧的那句，在更正里说它错
        assert not re.search(r"gen2_upper\.py[^`\n]*(?:runs/interactive|--lift)", (ROOT / f).read_text()), f


def test_lifting_opens_no_scene_and_needs_no_key(chat, tmp_path, monkeypatch, capsys):
    syn.ledger(tmp_path / "a", usd=20_000_000, stops=["model"])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setitem(__import__("sys").modules, "cerebel.envs.libero", None)      # 谁要开场景，谁就报错
    monkeypatch.setattr(chat, "session", None)
    monkeypatch.setattr("sys.argv", ["chat_model.py", "--till", str(tmp_path / "a"), "--lift", "查清了", "--out", str(tmp_path / "out")])
    assert chat.main() is None and not (tmp_path / "out").exists() and uf.Till(tmp_path / "a").told()["stops"] == []
    assert chat.RENAMED == syn.RENAMED and chat.RENAMED in capsys.readouterr().out
    t = uf.Till(tmp_path / "a")                                     # 那句话说的是真的：放开以后只叫得成一次；另开一本就不停
    t.paid(t.book("demo", "demo"), syn.USED, "新名字")
    assert t.told()["stops"] == ["model"] and t.book("demo", "demo") is None
    t = uf.Till(tmp_path / "b")
    for _ in range(3):
        t.paid(t.book("demo", "demo"), syn.USED, "新名字")
    assert t.told()["stops"] == []
