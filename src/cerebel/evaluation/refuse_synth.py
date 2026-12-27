"""听不懂、不能做的话，不动手上的活：合成检查（设计见 docs/gen2/pause.md 第 12 节），不开仿真。

    python -m cerebel.evaluation.refuse_synth
两个执行器各查一遍：照带空位的卡片做的 SlotMiddle（假场景沿用 adopt_synth），「教一次」的 SkillMiddle（假场景沿用 memory_synth）。
做法：同一串话，中间插一句做不了的，和不插的比：插的前后，执行器和中间层的每一项都不变（snapshot，含随机流、计时、排队的）；之后逐步相同，直到最后。
同一份检查也用在改之前的代码上（从 git 取 BEFORE 那一份）：手上有活的每一种都应当查得出；手上没活的、正在问的、锁住的、合法换的，应当和改之前逐步相同。
"""
import json
import subprocess
import tempfile
import types
from collections import deque
from functools import cache
from pathlib import Path

import numpy as np
import torch

from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
from cerebel.evaluation import adopt_synth as ad
from cerebel.evaluation import edge_synth as es
from cerebel.evaluation import memory_synth as ms
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation.adopt_synth import PLATE, TOP, Drive, S, X
from cerebel.evaluation.edge_synth import WITH, WITHOUT
from cerebel.evaluation.memory_design import BOWL, ORDER, SAY, STOVE
from cerebel.protocols import CONTINUE, Command, Event
from cerebel.runtime import skills
from cerebel.runtime.cards import ANY, MUST, REDO, CardStore, from_form, slot_form
from cerebel.runtime.skills import run_skill_episode
from cerebel.upper.waiting import WaitPlanner

BEFORE = "d06ca03"                                                  # 改之前的最后一个提交
UNKNOWN = "冰箱"
SLOT_BAD = {UNKNOWN: "unknown_skill", "rule-9": "bad_card", "rule-1": "bad_card", f"{WITH}@9": "version_mismatch", "rule-8": "missing_skill"}      # 不认识；文件坏了；不带空位的卡片；版本不对；缺要用的指令
SKILL_BAD = {UNKNOWN: "unknown_skill", "bad-1": "bad_card", "slot-1": "bad_card", "rule-1@9": "version_mismatch", "lack-1": "missing_skill", "loop-1": "cycle"}


@cache
def old_skills():
    """改之前的 skills.py。"""
    root = Path(__file__).resolve().parents[3]
    text = subprocess.run(["git", "-C", str(root), "show", f"{BEFORE}:src/cerebel/runtime/skills.py"], capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType(f"_{BEFORE}_skills")
    exec(compile(text, f"{BEFORE}:skills.py", "exec"), mod.__dict__)
    return mod


# ======================================================================
# 每一项都不变
# ======================================================================
def freeze(v):
    """一项内容 → 可以比的样子。带状态的小对象摊开，别的对象（策略、场景的函数）只认是不是同一个。"""
    if isinstance(v, np.ndarray):
        return v.dtype.str, v.shape, v.tobytes()
    if isinstance(v, torch.Tensor):
        return freeze(v.cpu().numpy())
    if isinstance(v, torch.Generator):
        return freeze(v.get_state())
    if isinstance(v, dict):
        return tuple((k, freeze(x)) for k, x in v.items())
    if isinstance(v, (list, tuple, deque)):
        return type(v).__name__, *map(freeze, v)
    if isinstance(v, (set, frozenset)):
        return tuple(sorted(map(repr, v)))
    if type(v).__name__ in ("StallDetector", "Repositioner", "ObsHistory", "SlotPlan", "Plan", "Step", "LiftOff", "Event"):
        return freeze(vars(v))
    return v if v is None or isinstance(v, (bool, int, float, str, np.generic)) else id(v)


def snapshot(mid):
    """执行器和里面的中间层此刻的每一项。log 和这次要回的话（_report）除外：回一句拒绝本来就要记。"""
    own = {k: v for k, v in vars(mid).items() if k not in ("inner", "log", "_report", "direct", "set_instruction", "store", "check", "_inner_done")}
    inner = {k: v for k, v in vars(mid.inner).items() if k not in ("policy", "encode", "is_done", "_ask", "cfg", "_report", "stall_", "name_emb")}
    return {**{f"执行器.{k}": freeze(v) for k, v in own.items()}, **{f"中间层.{k}": freeze(v) for k, v in inner.items()}}


def changed(a, b):
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b or a[k] != b[k])


LATER = {"执行器.offered", "中间层.hand", "中间层.lock", "中间层.carry", "中间层.leaving", "执行器.strict"}      # 2026-12-26 以后加的（停、继续、换、取消，和新入口的两条规矩用，见 runtime/pickwait.py）：改之前的代码没有，不比


def same_ids(a, b):
    """两次运行的每一项相同；只认对象身份的项（策略、函数）两次本来就不是同一个，不比。"""
    a, b = ({k: v for k, v in x.items() if k in y or k not in LATER} for x, y in ((a, b), (b, a)))
    big = lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 10 ** 9
    return set(a) == set(b) and not [k for k in a if a[k] != b[k] and not (big(a[k]) and big(b[k]))]


def differs(a, b):
    """两次运行的全部过程 → 不同的项。"""
    return [k for k in a if not (same_ids(a[k], b[k]) if k == LAST else a[k] == b[k])]


LAST = "最后的每一项"


def watched(mid, bad):
    """下达前后各照一张；只看 bad 里的话。→ 记录 [(说什么, 变了的项)]。"""
    real, seen = mid.set_instruction, []

    def say(text, mode="new"):
        a = snapshot(mid) if text in bad else None
        real(text, mode)
        if a is not None:
            seen.append((text, changed(a, snapshot(mid))))
    mid.set_instruction = say
    return seen


def refusal_faults(events, word, why, at, empty):
    """回的拒绝：只有一条，只说被拒的那句，不带正在做的卡片的版本和进度。"""
    r = [e for e in events if e.kind == "refused"]
    ok = len(r) == 1 and (r[0].instruction, r[0].step, r[0].instr_step, r[0].retries) == (word, at, 0, 0) and r[0].info["why"] == why and word in r[0].info["text"] + word and {k: v for k, v in r[0].info.items() if k not in ("why", "text")} == empty
    return [] if ok else [f"回的话 {[(e.instruction, e.info) for e in r]}"]


# ======================================================================
# 带空位的卡片：SlotMiddle
# ======================================================================
def slot_cards(root):
    mem = es.teach(root)
    store = CardStore(mem[1])
    store.save(from_form("rule-1", [(TOP, "放到柜顶")], order=MUST))
    store.save(slot_form("rule-8", (pd.PICK, "拿起碗"), (pd.QUESTION, pd.OPTIONS), "放", [("open the window", "开窗")], (TOP, "放到柜顶")))
    store.path("rule-9").write_text("{")
    return mem


class Probe(Drive):
    def go(self, said, until, seed=7):
        self.seen = watched(self.mid, SLOT_BAD) if self.mid is not self.inner else []
        super().go(said, until, seed)


def slot_run(said, mem, lift=X, code=pw, until=460, **kw):
    return Probe(said, sc=kw.pop("sc", None) or es.two_rounds(), slot=mem, lift_off=lift, code=code, until=until, **kw)


def trail(x):
    """一次运行里除了拒绝以外的一切。"""
    return {"命令": x.cmds.tobytes(), "采样的步": x.calls, "逐步": x.now, "事件": [vars(e) for e in x.events if e.kind != "refused"], "中间层报过的事": x.inner.marks, "随机流": x.inner.samples, "起始区域": x.inner.start_checks,
            "决定": [y for y in x.mid.log if y["what"] != "refused"], "下达": x.mid.issued, LAST: snapshot(x.mid)}


DO = {0: WITH, 100: "柜顶"}                                         # 第 20 步拿起、30 问、100 答、129 放好、189 停满；开着抬手时 190～209 抬，接着移位、开炉子
AGAIN = {**DO, 140: WITH, es.ANSWER: "盘子"}                        # 停着时又排了一个技能：第 300 步起又拿得起来，第 340 步答盘子
MOMENTS = (("刚下达那一步", DO, 0), ("正在拿起", DO, 10), ("拿起以后还没问", DO, 25), ("正在放", DO, 110), ("报做完那一步", DO, 129), ("停着", DO, 150), ("停满前一步", DO, S - 1), ("恰好停满", DO, S), ("抬手或移位", DO, S + 6), ("移位或开炉子", DO, S + 23), ("正在开炉子", DO, 235),
           ("停着，已经排了一个技能", AGAIN, 160), ("排队的那个正在拿起", AGAIN, 250), ("排队的那个还没问", AGAIN, 305), ("排队的那个正在放", AGAIN, 360),
           ("直接下的拿起碗", {0: pd.PICK, 100: TOP, S: pd.STOVE}, 10), ("直接下的放柜顶，停着", {0: pd.PICK, 100: TOP, S: pd.STOVE}, 150), ("直接下的打开炉子", {0: pd.PICK, 100: TOP, S: pd.STOVE}, S + 8))
FULL_AT = ("拿起以后还没问", "正在放", "排队的那个还没问", "排队的那个正在放")      # 手里有碗：先放下再说


def slot_busy(code, mem):
    """手上有活：每个时刻 × 每种说法 × 开关两态 → {情形: 问题}。"""
    out, base_ = {}, {}
    for name, do, when in MOMENTS:
        for lift in (X, None):
            at = when - X.steps if name == "正在开炉子" and lift is None else when      # 不抬手，早 20 步开始
            key = (tuple(do.items()), lift is not None)
            if key not in base_:
                base_[key] = trail(slot_run(do, mem, lift, code))
            for word, why in (SLOT_BAD.items() if lift and name in ("正在拿起", "停着", "停着，已经排了一个技能", "直接下的拿起碗") else [(UNKNOWN, SLOT_BAD[UNKNOWN])]):
                x = slot_run({**do, at: do[at]} if at in do else {**do, at: word}, mem, lift, code) if at not in do else both(do, at, word, mem, lift, code)
                want = "hand_full" if name in FULL_AT else why
                bad = [f"变了 {c}" for _, c in x.seen if c] + ([] if len(x.seen) == 1 else ["没有说上"])
                bad += refusal_faults(x.events, word, want, at, {"place": None, "finished": [], "version": None})
                out[name, "开着抬手" if lift else "关着", word] = bad + [f"之后不同：{k}" for k in differs(trail(x), base_[key])]
    return out


def both(do, at, word, mem, lift, code):
    """同一步先说原来那句，再插一句。"""
    class Two(Probe):
        def go(self, said, until, seed=7):
            real = self.mid.set_instruction
            self.seen = watched(self.mid, SLOT_BAD)
            say = self.mid.set_instruction

            def twice(text, mode="new"):
                (say if text in SLOT_BAD else real)(text, mode)
                if self.mid.step == at and text == do[at]:
                    r = self.mid.take_report()
                    self.extra += [r] if r is not None else []
                    say(word)
            self.extra, self.mid.set_instruction = [], twice
            Drive.go(self, said, until, seed)
    return Two(do, sc=es.two_rounds(), slot=mem, lift_off=lift, code=code, until=460)


def slot_same(mem):
    """手上没活、正在问、锁住、合法换：和改之前逐步相同，连每一项内容也相同。→ [不同的]。"""
    old, wrong, n = ad.before(BEFORE)[0], [], 0
    lid = dict(lid=es.LOW_LID)
    dip = base.Script(up=lambda t: 0.0 if t < 20 or t == 25 else 0.05, preds={5: base.late(120), 8: base.late(0)})
    cases = [("手上没活，一开始", {0: w}, {"until": 0}) for w in SLOT_BAD] + [("手上没活，整张卡片做完以后", {**DO, 400: w}, {}) for w in SLOT_BAD]
    cases += [("手上没活，没把握交还以后", {0: WITH, 60: w, 70: WITH}, {"sc": dip}) for w in SLOT_BAD] + [("手上没活，直接下的都做完、停满以后", {0: pd.PICK, 100: TOP, S + 20: w, S + 30: pd.STOVE}, {}) for w in SLOT_BAD]
    cases += [("正在问放哪儿", {0: WITH, 60: w, 100: "柜顶"}, {}) for w in (*SLOT_BAD, WITHOUT, PLATE)] + [("没退开锁住", {**DO, es.STOPPED + 5: w, es.STOPPED + 9: WITH}, lid) for w in SLOT_BAD]
    cases += [("合法换卡", {0: WITH, at: w, 110: "柜顶"}, {}) for at in (0, 10, 150) for w in (WITHOUT, WITH)] + [("合法换成指令", {**(DO if at > 100 else {0: WITH}), at: w}, {}) for at in (10, 150, S + 6, 235) for w in (PLATE, pd.PICK, pd.STOVE)]
    kinds = {}
    for name, said, kw in cases:
        for lift in (X,) if "lid" in kw else (X, None):              # 关着抬手就锁不住
            a, b = (slot_run(said, mem, lift, code, **{"until": 430, **kw}) for code in (pw, old))
            n += 1
            kinds[name] = kinds.get(name, 0) + 1
            wrong += [] if es.alike(a, b) and same_ids(snapshot(a.mid), snapshot(b.mid)) else [(name, said)]
    return n, kinds, wrong


# ======================================================================
# 「教一次」：SkillMiddle
# ======================================================================
def skill_cards(root):
    s = CardStore(Path(root) / "cards")
    two = [(t, SAY[t]) for t in ORDER["A"]]
    s.save(from_form("rule-1", two, order=MUST))
    s.save(from_form("redo-1", [(BOWL, SAY[BOWL], REDO), (STOVE, SAY[STOVE])], order=MUST))
    s.save(from_form("any-1", two, order=ANY))
    s.save(from_form("swap-1", two[::-1], order=MUST))
    s.save(from_form("lack-1", [(BOWL, "放"), ("open the window", "开窗")], order=MUST))
    s.save(from_form("loop-1", [("@loop-1", "转")], order=MUST))
    s.save(slot_form("slot-1", (pd.PICK, "拿起碗"), (pd.QUESTION, pd.OPTIONS), "放", [], (TOP, "放到柜顶")))
    s.path("bad-1").write_text("{")
    return s


def skill_run(said, store, mod=skills, world=None, hand=None, until=400):
    """said = {第几步之后: [说什么, …]}；执行器空了就停。→ 带着全部过程的对象。"""
    w = ms.World(**(world or {}))
    inner = ms.middle(w)
    mid = mod.SkillMiddle(inner, w.check, store, ORDER["A"], hand_clear=None if hand is None else lambda s: hand)
    x, adapter = types.SimpleNamespace(mid=mid, inner=inner, world=w, events=[], seen=watched(mid, SKILL_BAD)), ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS)
    state = w.state()
    mid.reset(state, 5)
    for t in range(until + 1):
        if t:
            if mid.idle:
                break
            state = w.step(adapter(mid.act(), state), inner.instruction, inner.repositioning)
            ev = mid.observe(state)
            x.events += [ev] if ev is not None else []
        for word in said.get(t, ()):
            mid.set_instruction(word)
            r = mid.take_report()
            x.events += [r] if r is not None else []
    x.stopped = inner.step
    return x


def skill_trail(x):
    return {"命令": [c.tobytes() for c in x.world.cmds], "谓词、移位": x.world.hist, "采样": x.inner.policy.calls, "停在": x.stopped, "事件": [vars(e) for e in x.events if e.kind != "refused"], "决定": [y for y in x.mid.log if y["what"] != "refused"], "下达": x.mid.issued, LAST: snapshot(x.mid)}


LATE = {"need": {BOWL: None}}
SKILL_MOMENTS = (                                                   # 第 12 步放碗的谓词变真，第 21 步报完成；接着移位二十来步，再开炉子
    ("刚下达那一步", {0: ["rule-1"]}, 0, {}, None), ("做第一件", {0: ["rule-1"]}, 5, {}, None), ("第一件连续成立到一半", {0: ["rule-1"]}, 15, {}, None), ("换到第二件的那一步", {0: ["rule-1"]}, 21, {}, None), ("移位", {0: ["rule-1"]}, 30, {}, None), ("做第二件", {0: ["rule-1"]}, 50, {}, None),
    ("盯着的已经假了 5 步", {0: ["rule-1"]}, 28, {"force": [(24, 999, BOWL, False)]}, None), ("要做一遍、还没假过", {0: [BOWL], 21: ["redo-1"]}, 24, {"force": [(30, 34, BOWL, False)]}, None), ("超时改做另一件以后", {0: ["any-1"]}, ms.MAX + 30, LATE, True),
    ("跳过了做好的那件", {0: [BOWL], 21: ["rule-1"]}, 30, {}, None), ("直接下的指令", {0: [BOWL]}, 5, LATE, None), ("直接下的指令，连续成立到一半", {0: [BOWL], 21: [STOVE]}, 15, {}, None))


def skill_busy(mod, store):
    out = {}
    for name, do, at, world, hand in SKILL_MOMENTS:
        ref = skill_trail(skill_run(do, store, mod, world, hand, until=260))
        for word, why in (SKILL_BAD.items() if name in ("做第一件", "移位", "直接下的指令") else [(UNKNOWN, SKILL_BAD[UNKNOWN])]):
            x = skill_run({**do, at: [*do.get(at, []), word]}, store, mod, world, hand, until=260)
            bad = [f"变了 {c}" for _, c in x.seen if c] + ([] if len(x.seen) == 1 else ["没有说上"]) + refusal_faults(x.events, word, why, at, {"skipped": [], "finished": [], "version": None})
            out[name, word] = bad + [f"之后不同：{k}" for k in differs(skill_trail(x), ref)]
    return out


def skill_same(store):
    """手上没活、合法换：和改之前逐步相同。"""
    wrong, kinds, n, old = [], {}, 0, old_skills()
    end = skill_run({0: ["rule-1"]}, store).stopped
    cases = [("手上没活，一开始", {0: [w]}, {}) for w in SKILL_BAD] + [("手上没活，整张卡片做完以后", {0: ["rule-1"], end: [w, "swap-1"]}, {}) for w in SKILL_BAD] + [("手上没活，直接下的已经报完成", {0: [BOWL], at: [w]}, {}) for w in SKILL_BAD for at in (21, 25)]
    cases += [("手上没活，直接下的已经超时", {0: [BOWL], ms.MAX: [w]}, LATE) for w in SKILL_BAD] + [("手上没活，丢了交还以后", {0: ["rule-1"], 33: [w, STOVE]}, {"force": [(24, 999, BOWL, False)]}) for w in SKILL_BAD]
    cases += [("合法换卡", {0: ["rule-1"], at: [w]}, {}) for at in (0, 5, 21, 30, 50) for w in ("swap-1", "redo-1", "rule-1")] + [("合法换成指令", {0: ["rule-1"], at: [w]}, {}) for at in (5, 30, 50) for w in (BOWL, STOVE)] + [("直接下的指令换成卡片", {0: [BOWL], 5: ["swap-1"]}, {})]
    for name, said, world in cases:
        a, b = (skill_run(said, store, mod, world, until=200) for mod in (skills, old))
        n, kinds[name] = n + 1, kinds.get(name, 0) + 1
        same = not differs(skill_trail(a), skill_trail(b)) and [vars(e) for e in a.events] == [vars(e) for e in b.events] and a.mid.log == b.mid.log
        wrong += [] if same else [(name, said)]
    return n, kinds, wrong


# ======================================================================
# 经过真的运行循环：上层选择继续
# ======================================================================
class Interject:
    """包在一个上层外面：第 at 步插一句，被拒了就当没说过。"""

    def __init__(self, planner, at, word):
        self.planner, self.at, self.word = planner, at, word

    def start(self, task):
        return self.planner.start(task)

    def on_event(self, ev):
        return CONTINUE if ev.kind == "refused" else self.planner.on_event(ev)

    def on_tick(self, step):
        cmd = self.planner.on_tick(step)
        return Command("instruct", self.word) if step == self.at and cmd.kind == "continue" else cmd


class Once:
    """说一句，报做完就结束。"""

    def __init__(self, word):
        self.word = word

    def start(self, task):
        return Command("instruct", self.word)

    def on_event(self, ev):
        return Command("finish", reason=ev.kind) if isinstance(ev, Event) and ev.kind in ("done", "handback", "refused") and ev.instruction == self.word else CONTINUE

    def on_tick(self, step):
        return CONTINUE


def loop_slot(mem, at=None, code=pw):
    x = Drive({}, sc=es.two_rounds(), slot=mem, code=code, until=0)
    adapter, planner = ControlAdapter(x.kit.action_spec, x.world.control_spec), WaitPlanner(WITH, [(80, "柜顶")], tail=20)

    def step(cmd):
        x.inner.sent(cmd)
        return x.world.step(cmd)
    o = run_skill_episode(planner if at is None else Interject(planner, at, UNKNOWN), x.mid, "说", x.world.reset(), 7, step, adapter=adapter, tick_every=1, max_total_steps=500)
    return o, np.array(x.world.cmds).tobytes()


def loop_skill(store, at=None, mod=skills):
    w = ms.World()
    inner = ms.middle(w)
    mid = mod.SkillMiddle(inner, w.check, store, ORDER["A"])
    planner = Once("rule-1")
    o = run_skill_episode(planner if at is None else Interject(planner, at, UNKNOWN), mid, "说", w.state(), 5, lambda c: w.step(c, inner.instruction, inner.repositioning), adapter=ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS), tick_every=1, max_total_steps=300)
    return o, np.array(w.cmds).tobytes()


def through_loop(run, at):
    """插了和没插的，去掉那一句和它的回话，全部相同。"""
    (a, x), (b, y) = run(at), run(None)
    clean = lambda o: {**o, "events": [e for e in o["events"] if e["kind"] != "refused"], "commands": [c for c in o["commands"] if c["instruction"] != UNKNOWN]}
    return x == y and json.dumps(clean(a), default=str) == json.dumps(b, default=str) and len(a["events"]) == len(b["events"]) + 1


# ======================================================================
def items(tmp):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    out, tmp = [], Path(tmp)
    mem, store, old = slot_cards(tmp / "slot"), skill_cards(tmp / "skill"), ad.before(BEFORE)[0]

    def add(name, checks):
        out.append((name, all(ok for ok, _ in checks), "；".join(("" if ok else "✗ ") + s for ok, s in checks)))
    tell = lambda d: [f"{'、'.join(k)}：{v[0]}" for k, v in d.items() if v][:2] or ""
    count = lambda d: sum(map(bool, d.values()))

    now, then = slot_busy(pw, mem), slot_busy(old, mem)
    add("带空位的卡片，手上有活时插一句做不了的", [(not count(now), f"{len(MOMENTS)} 个时刻（{'、'.join(m[0] for m in MOMENTS)}），开关两态；其中 4 个时刻五种说法都试（不认识、文件坏了、不带空位的卡片、版本不对、缺要用的指令），共 {len(now)} 种：每一项都不变，之后逐步相同，回的只说被拒的那句。有问题的 {count(now)} 种 {tell(now)}")])
    # 直接下指令时，改之前也没有计划可丢：只有名字被改掉、整句照做，所以那几个时刻只查得出"变了 名字"
    add("改之前的代码，每一种都查得出", [(count(then) == len(then), f"{len(then)} 种里查出 {count(then)} 种；例如 {tell(then)}")])

    x, y = slot_run({**AGAIN, 160: UNKNOWN}, mem, until=560), slot_run({**DO, 150: UNKNOWN}, mem)
    z = slot_run({**DO, 10: UNKNOWN}, mem)
    ask = [e.step for e in x.events if e.kind == "ask"]
    done = lambda x: [(e.instruction, e.info["finished"]) for e in x.events if e.kind == "done"]
    c = [(len(ask) == 2 and ask[1] > 300 and done(x) == [(WITH, [PLATE, pd.STOVE])], f"停着时排了一个技能，再说不认识的：后来照样拿起，第 {ask[-1]} 步问放哪儿，答了才放，两件都做完")]
    c += [(done(y) == [(WITH, [TOP, pd.STOVE])], "停着时插一句：炉子照样打开"), (done(z) == [(WITH, [TOP, pd.STOVE])] and [e.step for e in z.events if e.kind == "ask"] == [30], "正在拿起时插一句：照样问，照样做完")]
    bad = [slot_run({**AGAIN, 160: UNKNOWN}, mem, code=old, until=560), slot_run({**DO, 150: UNKNOWN}, mem, code=old), slot_run({**DO, 10: UNKNOWN}, mem, code=old)]
    c.append((not any(done(q) for q in bad) and [len([e for e in q.events if e.kind == "ask"]) for q in bad] == [1, 1, 0], "改之前：三种都没有做完，该问的没有问"))
    add("设计里点名的三种", c)

    n, kinds, wrong = slot_same(mem)
    add("带空位的卡片，别的情形和改之前逐步相同", [(not wrong, f"{n} 种：" + "，".join(f"{k} {v}" for k, v in kinds.items()) + f"；不同 {len(wrong)} {wrong[:2] or ''}")])

    now, then = skill_busy(skills, store), skill_busy(old_skills(), store)
    add("「教一次」的执行器，手上有活时插一句做不了的", [(not count(now), f"{len(SKILL_MOMENTS)} 个时刻（{'、'.join(m[0] for m in SKILL_MOMENTS)}），其中 3 个时刻六种说法都试，共 {len(now)} 种：计划、排队的、盯着的、计时、idle、随机流都不变，之后逐步相同。有问题的 {count(now)} 种 {tell(now)}")])
    add("改之前的代码，每一种都查得出（「教一次」）", [(count(then) == len(then), f"{len(then)} 种里查出 {count(then)} 种；例如 {tell(then)}")])
    n, kinds, wrong = skill_same(store)
    add("「教一次」的执行器，别的情形和改之前逐步相同", [(not wrong, f"{n} 种：" + "，".join(f"{k} {v}" for k, v in kinds.items()) + f"；不同 {len(wrong)} {wrong[:2] or ''}")])

    slots, sk = [10, 25, 110, 150, S - 1, S + 6, 235], [5, 15, 21, 30, 50]
    a, b = [through_loop(lambda at: loop_slot(mem, at), t) for t in slots], [through_loop(lambda at: loop_skill(store, at), t) for t in sk]
    p, q = [through_loop(lambda at: loop_slot(mem, at, old), t) for t in slots], [through_loop(lambda at: loop_skill(store, at, old_skills()), t) for t in sk]
    keep = [t for t, y in zip(slots, p) if y]                       # 改之前手里有碗时本来就不丢计划
    add("经过真的运行循环，上层选择继续", [(all(a) and all(b), f"带空位的卡片插在 {slots} 步，「教一次」插在 {sk} 步：和没插的全部相同"), (keep == [25, 110] and not any(q), f"改之前：带空位的卡片只有手里有碗时（第 {keep} 步）不受影响，「教一次」每一种都不同")])
    return out


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(d)
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
