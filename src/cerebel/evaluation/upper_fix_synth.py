"""补停、继续、取消（U 补，docs/gen2/upper_fix.md 的登记）：假世界里五组撞 14,564 段、真线程 6 种、故意弄错 18 种。不开仿真，不联网，不用显卡。

真的 director、relay、中间层、装配；场景、策略、上层模型是假的（upper_synth 的平静世界）。查的那份在 upper_fix_rules.py，只看记录。
    rows = run(job)          # job = (哪一组, 第几段)；→ 犯规、放过几步、真碰上了什么
最后一节查平时用的那本账（换入口的更正）：races 两个真进程抢锁，limits 到顶以后怎么调，lifts 放开，copied 说明里的命令照抄跑。都用假账
"""
import io
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import replace
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.evaluation import inflow_synth as syn
from cerebel.evaluation import upper_flow as uf
from cerebel.evaluation import upper_run as ur
from cerebel.evaluation import upper_synth as us_
from cerebel.evaluation.upper_fix_rules import Story
from cerebel.upper import director as dr
from cerebel.upper.director import EMPTY, UNKNOWN
from cerebel.upper.relay import Relay

WORDS = ("改口", "停", "继续", "取消")
TURNS = ("不对，放盘子", "还是放炉子吧", "改放柜顶")                 # 这一段里第几次改口用哪一句
LAND = ("步前", "算到一半", "算完", "报事")
STEPS = (1, 5, 12, 38)                                              # 上层几步答
KINDS = ("继续", "换成", "整句", "取消", "等人", "做不到", "做完了", "不合格式", "被拒")
BASES = ("拿", "等", "送", "退", "问", "刚定")
BOWL, HOLD, BOTH = "把碗搁灶上，再开炉子", "帮我拿一下碗", "把酒收到柜顶，再把碗搁灶上"
OPENING = {"拿": BOWL, "等": HOLD, "送": BOWL, "退": BOWL, "问": BOTH, "刚定": BOWL}
GAP2, GAP3 = (0, 1, 2, 5, 9, 10, 11, 19, 20, 21, 22, 40), (1, 9, 10, 19, 20, 21, 40)
QUEUE, PLACES = ("打开炉子", "停", "继续", "取消", "重来", "退出"), ("开场以前", "重来排着", "两轮之间")
UNSURE, SHAKY = "手里可能有碗，说不准拿没拿稳，先继续，或者取消", "还没拿稳，等一下再说，或者先停、取消"      # 中间层真会回的两句
MOVES = (0, 3, 5, 6)                                                # follow_who 里手在做事的：策略发的、移位、停满、抬手
CAUGHT_ = 2                                                         # hand 那一列里“抓着”
RANDOM, TAIL = 4000, 60
answer = ur.Parrot.answer


# ======================================================================
# 假的上层：照人的意思答；第一句插话以后，头一次能这样答的时候照指定的答一次
# ======================================================================
class Mind:
    """只看问话的文字和能说的几句。kind：指定怎么答；after：从第几步起才轮得到。deny：要不要让中间层拒掉这一句。"""

    def __init__(self, kind=None, after=0, noise=None):
        self.kind, self.after, self.noise, self.place, self.wine, self.used, self.deny = kind, after, noise, None, False, None, None

    def __call__(self, q):
        L = q.text.split("\n")
        said, low = [x.split("said: ", 1)[1] for x in L if "The person said: " in x], [x for x in L if x.startswith("The lower layer")]
        for x in said:
            self.wine = self.wine or "酒" in x
            self.place = next((w for k, w in (("盘子", "盘子"), ("炉子吧", "炉子"), ("改放柜顶", "柜顶"), ("灶", "炉子")) if k in x), self.place)
        if self.noise is not None and self.noise.random() < 0.08:
            return "not json"
        put = [f"换成放到{self.place}", f"放到{self.place}", f"拿起碗，放到{self.place}"] if self.place else []
        if self.kind and self.used is None and q.step >= self.after:
            x = self._told(q.can, put)
            if x is not None:
                self.used = q.step
                return x
        if any("做完了：把酒瓶" in x for x in low):
            self.wine = False
        if self.wine and "把酒瓶放到柜顶" in q.can:
            return answer("把酒瓶放到柜顶", "working")
        if any("手退开了" in x for x in low):
            self.place = None
            return answer("打开炉子", "working") if "打开炉子" in q.can else answer("", "done")
        x = next((w for w in (*put, "继续", *(() if self.place else ("拿起碗",))) if w in q.can), None)
        return answer(x, "working") if x else answer("", "waiting", "place", "放到哪儿？")

    def _told(self, can, put):
        k, first = self.kind, lambda xs: next((w for w in xs if w in can), None)
        if k == "不合格式":
            return "not json"
        if k in ("等人", "做不到", "做完了"):
            return answer("", {"等人": "waiting", "做不到": "cannot", "做完了": "done"}[k], "place" if k == "等人" else "nothing", "？")
        swap, whole = first([*put[:1], "换成打开炉子", "换成拿起碗"]), first([*put[1:], "打开炉子"])
        if k == "被拒":                                             # 取消以后手空着的整句不造：真的中间层不会这样回
            x = swap or whole
            self.deny = x if x and not (self.calm and not x.startswith("放到") and not swap) else None
            return answer(self.deny, "working") if self.deny else None
        x = {"继续": first(["继续"]), "换成": swap, "整句": whole, "取消": first(["取消"])}[k]
        return answer(x, "working") if x else None

    calm = False                                                    # 这会儿是不是取消以后、手空着：由说话的人告诉它


# ======================================================================
# 说话的人：落点照一步里的先后
# ======================================================================
class Who(us_.Free):
    """plan_：{(第几轮, 第几步, 落点): [话]}；第 0 轮 = 第一轮开场以前；两轮之间 = (第几轮, "之间")。marks：要不要包中间层、记可拦边界。
    hooks：{时候: [话]}，卡在代码里某一点的：("定下", 哪一句) 命令刚定下、锁刚放开；("取图", 第几步) 那一步取图的时候。"""

    def __init__(self, words, desk, frames, plan_, limit, marks=True, hooks=None, batch=False, threads=False, astray=None):
        super().__init__(words, desk, frames, {}, limit)
        self.when, self.marks, self.hooks, self.batch, self.told_ev, self.seen = plan_, marks, dict(hooks or {}), batch, None, {}
        self.cut_at, self.threads, self.astray = None, threads, astray      # threads：另开一条线说；astray：中间层头一次换好了的时候，报成换到了这一件（弄错的时候用）
        self.draw_ = frames

    def utter(self, xs):
        if not self.threads or not xs:
            return self._utter(xs)
        t = threading.Thread(target=self._utter, args=(xs,), daemon=True)      # 主循环停在这一点上，等那条线说完；要是还拿着锁，那条线就说不进去
        t.start()
        t.join(10)
        if t.is_alive():
            raise RuntimeError("另一条线说不进去：这一点上还拿着锁")

    def _utter(self, xs):
        for x in xs:
            if x == "Ctrl+C":
                if self.marks:
                    with self._key:
                        self._mark("away")
                self.leave()
            else:
                self.hear(x)
            self.cut_at = self._step if self.cut_at is None else self.cut_at

    def fire(self, key):
        if key in self.hooks:
            self.utter(self.hooks.pop(key))

    def at_(self, step, where):
        self.utter(self.when.pop((self._round, step, where), ()))

    def start(self, task):
        mid, act = self.mid, self.mid.act

        def wrap(edge, ahead):
            def boundary():
                with self._key:                                     # 先传话那把锁，再进中间层自己的锁，和人说话那条路一样
                    self._mark("edge", mid.step + ahead)
                    edge()
            return boundary

        def acted():
            n = mid.step + 1
            self.at_(n, "步前")
            if self.marks:
                mid._boundary = wrap(type(mid)._boundary.__get__(mid), 1)
            half = mid._boundary

            def then():
                half()
                self.at_(n, "算到一半")
            mid._boundary = then
            out = act()
            mid._boundary = wrap(type(mid)._boundary.__get__(mid), 1) if self.marks else type(mid)._boundary.__get__(mid)      # 收工的 drain 里还有一次
            self.at_(n, "算完")
            return out
        mid.act, self.told_ev = acted, None
        self._refuse()
        return ur.Director.start(self, task)

    def _refuse(self):
        """中间层对上层指定的那一句临时回一次不接，走完整条真的回执；别的什么都不变。"""
        mid, brain = self.mid, getattr(self.desk, "brain", None)
        if not isinstance(brain, Mind):
            return

        def deny(f, why):
            def g(text):
                want = brain.deny
                if want is not None and self.words.say.get(want.removeprefix("换成").split("，")[0], self.words.places.get(want.removeprefix("换成放到").removeprefix("放到"))) == text:
                    brain.deny = None
                    return "hand_full", why
                return f(text)
            return g
        mid._cannot, mid._unfit = deny(type(mid)._cannot.__get__(mid), UNSURE), deny(type(mid)._unfit.__get__(mid), SHAKY)
        steady = type(mid)._steady.__get__(mid)
        still = lambda: steady() and not (brain.deny or "").startswith("放到")      # 取消以后的“放到…”：中间层看最后一窗稳不稳

        def set_(text, mode="new", f=type(mid).set_instruction.__get__(mid)):
            stop = mid.mode == "still" and (brain.deny or "").startswith("放到")
            mid._steady = still
            f(text, mode)
            mid._steady = steady
            brain.deny = None if stop else brain.deny
        mid.set_instruction = set_

    def landed(self):
        n = self.mid.step
        if self.told_ev != n:
            self.told_ev = n
            if self.marks:
                with self._key:
                    self._mark("stepped", n)
            self.at_(n, "报事")

    def on_event(self, ev):
        self.landed()
        if self.astray and ev.kind == "unpaused" and ev.info.get("switched"):
            ev = replace(ev, info={**ev.info, "switched": self.words.places[self.astray]})
            self.astray = None
        out = ur.Director.on_event(self, ev)
        if out.kind != "continue":
            self.fire(("定下", self.short_of(out)))
        return out

    def on_tick(self, step):
        self.landed()
        if step >= self.limit and not self._line:
            return ur.Command("finish", reason="够了")
        self.frames = self.draw_
        x = self.look()
        if isinstance(getattr(self.desk, "brain", None), Mind):
            self.desk.brain.calm = x.mode == "still" and x.hand in (EMPTY, UNKNOWN)
        if self.batch:                                              # 跑批那样：自己先问一遍，再直接叫传话那一层
            self.turn(step)
            out = Relay.on_tick(self, step)
        else:
            out = ur.Director.on_tick(self, step)
        if out.kind not in ("continue", "finish"):
            self.fire(("定下", self.short_of(out)))
        return out

    def short_of(self, cmd):
        return "继续" if cmd.kind == "unpause" else ("换成" if cmd.kind == "switch" else "") + self.words.short(cmd.instruction)

    def _ready(self, step):
        q = super()._ready(step)
        if q is not None:
            self.seen[q.no] = state_of(self.look())
        return q

    def _hear_down(self, text, who):
        """第一句插话听见的那一刻，真是哪种底子。"""
        i = super()._hear_down(text, who)
        if who == "人" and self._open and self.cut_at is None and "first" not in self.seen:
            self.seen["first"] = "刚定" if self.flight is not None else state_of(self.look())
        return i


def state_of(x):
    """那一刻的样子 → 哪种底子。"""
    return "问" if x.phase == "none" else "等" if x.phase == "wait" else "退" if x.hand == "loose" or x.phase in ("rest", "lift") else "送" if x.hand == "caught" else "拿"


def kind_of(a):
    """真收到的那种答复。"""
    try:
        x = json.loads(a["raw"])
    except (TypeError, ValueError):
        return "不合格式"
    s = x["say"]
    return {"waiting": "等人", "cannot": "做不到", "done": "做完了"}[x["state"]] if not s else s if s in ("继续", "取消") else "换成" if s.startswith("换成") else "整句"


# ======================================================================
# 走一段
# ======================================================================
def world_of(name):
    w = us_.calm_town()
    if name == "滑":                                                # 刚拿起来、停着等的时候碗在手里滑：没拿稳
        w.slips0 = 4                                                # 拿起来以后第 4 步滑脱，还没数满拿稳的那一窗
    return w


def play(opening, plan_, L, limit, brain, *, marks=True, hooks=None, batch=False, world="平", between=None, most=1, scene=1, threads=False, astray=None, shared=True, who=None):
    """→ (这个人, [每一轮的记录])。opening：开场以前说的。between：{第几轮: [话]}，那一轮完了、下一轮开始以前说的。shared：中间层和传话那一层共一把锁，不共的只当反例。"""
    syn.quiet()
    box, recs, w = {}, [], world_of(world)

    def speak(t, rig, eye, sc, outlet, asks):
        if "up" not in box:
            up = box["up"] = (who or Who)(rig.words, ur.uf.Fake(brain, L), ur.uf.Frames(sc, 48), plan_, limit, marks, hooks, batch, threads, astray)
            up.utter(opening)
            up.cut_at = None
        up = box["up"]
        if shared:
            ur.uf.one_lock(rig, up)                                 # 每一轮的中间层都是新的，交出去以前接好
        frames = ur.uf.Frames(sc, 48)
        up.look, up.frames = lambda: ur.uf.look_of(rig), frames

        def draw(step):
            up.fire(("取图", step))
            return frames(step)
        draw.tick = frames.tick
        up.draw_ = draw
        return up

    class Busy(us_.Hands):
        def predict_action(self, obs, generator=None):
            up = box["up"]
            up.fire(("策略在算", up.mid.step + 1))
            return super().predict_action(obs, generator=generator)
    a, b = syn.arms()
    with a, b:
        while len(recs) < most:
            t = {"path": "撞", "kind": "free", "arm": ur.plan.FAKE, "look": True, "instr": scene, "seed": 5 + 1000 * len(recs), "start": 0, "L": None}
            r, full, log = ur.play_new(w, us_.kit_of(Busy()), syn.book(), t, 0, us_.GOALS, speak=speak, most=1590)
            recs.append(syn.saved(log, r, full, t) if r["steps"] else {"meta": {**t, **r}, "follow_who": np.zeros(0, np.int8), "hand": np.zeros(0, np.int8)})
            box["up"].limit = limit
            box["up"].utter((between or {}).get(len(recs), ()))
            if r["finish"] != "重来":
                break
    return box["up"], recs


def story(up, recs):
    moved = {k: np.isin(r["follow_who"], MOVES) for k, r in enumerate(recs, 1)}
    hands = {k: np.asarray(r["hand"]) == CAUGHT_ for k, r in enumerate(recs, 1)}
    return Story(up.heard, up.told, up.asks, up.voiced, up.order, up.trace, moved, hands)


def face(up, recs):
    """命令、报的事、回的话：包和不包中间层要逐位相同。"""
    strip = lambda v: [{k: x for k, x in q.items() if k not in ("t", "seconds", "waited")} for q in v]
    return [(r["action_cmd"].tobytes() if "action_cmd" in r else b"", r["meta"]["events"], r["meta"]["commands"]) for r in recs], strip(up.told), strip(up.heard), strip(up.asks)


@cache
def anchor(base, L, odd=0):
    """不插话走一遍，第一句该落在哪一步。"""
    up, recs = play([OPENING[base]], {}, L, 420, Mind())
    T = lambda kind, text="": next(t["step"] for t in up.told if t["kind"] == kind and text in t["text"])
    if base == "拿":
        return T("ok", "拿起碗") + 8
    if base == "等":
        return next(a["step"] for a in up.asks if "放到哪儿" in a["text"]) + 1 if odd else next(a["at"] for a in up.asks if a["answer"] and a["answer"]["state"] == "waiting") + 5
    if base == "送":
        return next(e["step"] for e in recs[0]["meta"]["events"] if e["kind"] == "picked") + 6
    if base == "退":
        return T("done", "放好了") + 3
    if base == "问":
        return next(a["step"] for a in up.asks if "做完了：把酒瓶" in a["text"]) + 1
    return recs[0]["meta"]["commands"][0]["step"] + 1


# ======================================================================
# 甲、乙、丙、戊四组的清单（登记写死的算式）
# ======================================================================
def digits(c, *sizes):
    out = []
    for k in sizes:
        c, r = divmod(c, k)
        out.append(r)
    return out


@cache
def groups():
    A = []
    for w, g, b in itertools.product(range(16), range(46), range(6)):
        f1, f2, n, k = digits((385 * (46 * w + g) + 97 * b) % 576, 4, 4, 4, 9)
        A.append({"words": digits(w, 4, 4)[::-1], "gaps": [g], "base": BASES[b], "land": [f1, f2], "L": STEPS[n], "kind": KINDS[k], "odd": (w + g) % 2})
    B = []
    for n, (w, g, h) in enumerate(itertools.product(range(64), GAP2, GAP3)):
        b, f1, f2, f3, m, k = digits(5003 * n % 13824, 6, 4, 4, 4, 4, 9)
        B.append({"words": digits(w, 4, 4, 4)[::-1], "gaps": [g, h], "base": BASES[b], "land": [f1, f2, f3], "L": STEPS[m], "kind": KINDS[k], "odd": n % 2})
    C = [{"words": list(w), "place": p, "L": STEPS[n % 4]} for n, (w, p) in enumerate(itertools.product(itertools.product(QUEUE, repeat=3), PLACES))]
    D = [{"case": k, "L": n} for k in CASES for n in STEPS]
    return {"甲": A, "乙": B, "丙": C, "丁": D, "戊": [{"seed": i} for i in range(RANDOM)]}


def spoken(x, t0):
    """甲、乙组的一段 → (什么时候说什么, 最后一句在第几步)。"""
    out, t, turn, last = {}, t0, 0, None
    for j, w in enumerate(x["words"]):
        f = x["land"][j]
        if j:
            t += x["gaps"][j - 1]
            f = max(f, last) if x["gaps"][j - 1] == 0 else f        # 隔 0 步：后一句不早于前一句
        out.setdefault((1, t, LAND[f]), []).append(TURNS[turn] if w == 0 else WORDS[w])
        turn, last = turn + (w == 0), f
    return out, t


def random_one(i):
    rng = np.random.default_rng([93, i])
    L, kind, t, turn, out = int(rng.choice(STEPS)), str(rng.choice(KINDS)), int(rng.integers(3, 150)), 0, {}
    opening, talk = [str(rng.choice([BOWL, HOLD, BOTH]))], lambda n: TURNS[n % 3]
    if rng.random() < 0.25:
        for _ in range(int(rng.integers(1, 4))):
            w = WORDS[rng.integers(4)]
            opening.append(talk(turn) if w == "改口" else w)
            turn += w == "改口"
    t0 = t
    for j in range(int(rng.integers(1, 6))):
        t += int(rng.choice([0, 1, 2, 4, 6, 9, 10, 12, 15, 19, 20, 21, 30, 40, 60])) if j else 0
        w = WORDS[rng.choice(4, p=[0.34, 0.24, 0.3, 0.12])]
        out.setdefault((1, t, LAND[rng.integers(4)]), []).append(talk(turn) if w == "改口" else w)
        turn += w == "改口"
    return opening, out, L, t + 3 * L + TAIL, Mind(kind, t0, rng)


# ======================================================================
# 丁组：指定要撞到的。每条 (L) → 怎么走
# ======================================================================
SEND = TURNS[0]
P = lambda *v: {(1, s, f): list(w) for s, f, *w in v}


def _when(base, L, what, word=None):
    """改口以后（或者自动问以后）上层那句答复收下的那一步。"""
    t0 = anchor(base, L, 1)
    up, _ = play([OPENING[base]], P((t0, "步前", word)) if word else {}, L, t0 + 3 * L + TAIL, Mind(what, t0 - 1 if base in ("等", "问") else t0))
    return next(a["at"] for a in up.asks if a["at"] is not None and a["fate"] == "taken" and a["step"] >= t0 - 1)


def _case(k, L):
    """→ play 的参数；假上层和要说的话每次都新的一份。"""
    opening, plan_, n, limit, mind, kw = _case_args(k, L)
    kw = {**kw, **({"hooks": {a: list(b) for a, b in kw["hooks"].items()}} if "hooks" in kw else {})}
    return list(opening), {a: list(b) for a, b in plan_.items()}, n, limit, Mind(mind.kind, mind.after), kw


@cache
def _case_args(k, L):
    a, b, tail = anchor("送", L), anchor("问", L), 3 * L + TAIL
    sw = lambda *v, kind=None, **kw: ([BOWL], P(*v), L, max(s for s, *_ in v) + tail, Mind(kind, a), kw)
    if k == "1":
        return sw((a, "步前", SEND), (a + 6, "步前", "停"), (a + 40, "步前", "继续"))
    if k == "2":
        return sw((a, "步前", SEND), (a + 4, "步前", "继续"))
    if k == "3":
        t = _when("送", L, "换成", SEND)
        return sw((a, "步前", SEND), (t + 1, "步前", "停"), (t + 31, "步前", "继续"), kind="换成")
    if k in ("4", "5", "6"):
        kind = {"4": "做不到", "5": "做完了", "6": "等人"}[k]
        return sw((a, "步前", SEND), (_when("送", L, kind, SEND) + 5, "步前", "继续"), kind=kind)
    if k == "7":
        return [BOTH], P((b, "步前", "停"), (b + 40, "步前", "继续")), L, b + 40 + tail, Mind(), {}
    if k in ("8", "9"):
        return ["打开炉子", "停" if k == "8" else "取消"], P((30, "步前", "继续")), L, 30 + tail + 40, Mind(), {}
    if k in ("10", "11"):
        up, _ = play([BOWL], {}, L, 300, Mind("取消", 1), world="滑")
        s = next(t["step"] for t in up.told if "锁住了" in t["text"]) + 5
        if k == "11":
            return [BOWL], {}, L, s + tail, Mind("取消", 1), {"world": "滑"}
        return [BOWL], P((s, "步前", "继续"), (s + 10, "步前", "再试一次吧"), (s + 20, "步前", "停"), (s + 30, "步前", "重来")), L, s + 30 + tail, Mind("取消", 1), {"world": "滑", "most": 2}
    if k in ("12", "13"):
        up, recs = play([BOTH], {}, L, 420, Mind())
        d = next(t["step"] for t in up.told if "做完了：把酒瓶" in t["text"])
        v = [(d, "算完", "取消"), (d + 20, "步前", "继续")] if k == "12" else [(d, "算完", "停"), (d + 5, "步前", "取消"), (d + 25, "步前", "继续")]
        return [BOTH], P(*v), L, d + 25 + tail, Mind(), {}
    if k in ("14", "15", "19"):
        kind, t0 = "等人" if k == "19" else "取消", anchor("等", L, 1)
        s = _when("等", L, kind)
        v = [(s + 15, "步前", "继续")] if k == "14" else [(s + 1, "步前", "停"), (s + 21, "步前", "继续")] if k == "15" else [(s + 5, "步前", "继续")]
        return [HOLD], P(*v), L, s + 21 + tail, Mind(kind, t0 - 1), {}
    if k == "16":
        return sw((a, "步前", "取消", TURNS[2]))
    if k == "17":
        return [BOWL, "取消", "继续", "停"], {}, L, 40 + tail, Mind(), {}
    if k == "18":
        return ["退出", "打开炉子"], {}, L, 40 + tail, Mind(), {}
    if k == "20":
        return [BOTH], P((b, "步前", "继续"), (b + 1, "步前", "继续")), L, b + 1 + tail, Mind(), {}
    if k == "21":
        up, _ = play([BOWL], P((a, "步前", SEND)), L, a + tail + 30, Mind("被拒", a))
        s = next(t["step"] for t in up.told if t["text"].startswith("没换成"))
        return sw((a, "步前", SEND), (s + 1, "步前", "继续"), kind="被拒")
    if k == "22":
        return [BOWL], P((anchor("刚定", L) + 30, "步前", "继续")), L, anchor("刚定", L) + 30 + tail, Mind(), {"hooks": {("定下", "拿起碗"): ["停"]}}
    if k in ("23", "30"):                                           # 第二次改口落在定下换成的那一步以后，末句从那里算起
        up, recs = play([BOWL], P((a, "步前", SEND)), L, a + tail + 60, Mind())
        t = next(c["step"] for c in recs[0]["meta"]["commands"] if c["kind"] == "switch")
        x = sw((a, "步前", SEND), hooks={("定下", "换成放到盘子"): [TURNS[1]]}, batch=k == "30")
        return (*x[:3], t + tail, *x[4:])
    if k == "24":
        return ["打开炉子"], {}, L, 60 + tail, Mind("整句"), {"hooks": {("定下", "打开炉子"): [SEND]}}
    if k == "25":
        return sw((a, "步前", SEND))
    if k == "26":
        t = a + 3 + 12 + L                                          # 改口以后停满 10 步才问；答回来的时候离停下不到 20 步
        return sw((a, "步前", "停"), (a + 3, "步前", SEND), (min(t, a + 18), "步前", "停"), (min(t, a + 18) + 30, "步前", "继续"), kind="换成")
    if k == "27":
        return [BOWL], P((a, "步前", "重来", "退出", "停", "取消")), L, a + tail, Mind(), {"most": 2}
    if k == "28":
        return [BOTH], P((b + 1, "步前", "Ctrl+C")), L, b + 1 + tail, Mind(), {}
    if k == "29":
        return [BOTH], P((b + 20, "步前", "继续")), L, b + 20 + tail, Mind(), {"hooks": {("取图", b - 1): ["取消"]}}
    if k == "31":
        return [BOWL], {}, L, a + 40 + tail, Mind(), {"hooks": {("定下", "放到炉子"): [SEND]}}
    if k in ("32", "33", "36", "37", "39", "40"):                   # 换成办下来的那一步，算完的时候：办好了，回执还没到
        kind, kw = "被拒" if k == "37" else "换成", {"astray": "柜顶"} if k == "36" else {}
        s = _told([BOWL], P((a, "步前", SEND)), L, Mind(kind, a), "没换成" if k == "37" else "换成“", kw)
        word = {"33": TURNS[1], "39": "取消", "40": "重来"}.get(k, "停")
        v = [(a, "步前", SEND), (s, "算完", word)] + [(s + 30, "步前", "继续")] * (k not in ("33", "40"))
        return sw(*v, kind=kind, **kw, **({"most": 2} if k == "40" else {}))
    if k in ("34", "38"):                                           # 整句刚接的那一步，算完的时候：接了，还没回声
        first, mind = ["打开炉子"] if k == "34" else [BOWL], lambda: Mind("整句") if k == "34" else Mind()
        up, recs = play(list(first), {}, L, 120, mind())
        s = recs[0]["meta"]["commands"][0]["step"] + 1
        return first, P((s, "算完", "停"), (s + 30, "步前", "继续")), L, s + 30 + tail, mind(), {}
    if k == "35":                                                   # 换成还没生效就停掉；过后又换成同一样，生效了，再停、再继续
        s = _told([BOWL], P((a, "步前", SEND)), L, Mind("换成", a), "换成放到盘子", {}) + 1      # 定下的下一步，步前：可拦边界还没过
        one = [(a, "步前", SEND), (s, "步前", "停"), (s + 30, "步前", "继续")]
        e = _told([BOWL], P(*one), L, Mind("换成", a), "换成“放到盘子”了", {}, s + 30 + tail + 60)
        return sw(*one, (e + 30, "步前", "停"), (e + 60, "步前", "继续"), kind="换成")
    raise KeyError(k)


def _told(opening, plan_, L, mind, text, kw, limit=None):
    """先走一遍，哪一步回了这句话。"""
    up, _ = play(list(opening), plan_, L, limit or max(s for _, s, _ in plan_) + 3 * L + TAIL + 60, mind, **kw)
    return next(t["step"] for t in up.told if t["text"].startswith(text))


CASES = tuple(str(k) for k in range(1, 41))
CANNOT = {("20", 1), ("26", 12), ("26", 38), ("28", 1)}             # 照跑照查，可是物理上落不到要落的那一刻，不算撞到：旧答一步就到，第二句继续赶不上；停满 10 步才问，再等 12 步以上早过 20 步了；旧答一步就到，抢在 Ctrl+C 前面


def struck(k, up):
    """丁组的一段，真落在要落的那一刻没有：从先后里看。"""
    at = {(o["what"], o["ref"]): o["n"] for o in up.order if not isinstance(o["ref"], list)}
    edges = [o["n"] for o in up.order if o["what"] == "edge"]
    words = [(at["heard", h["i"]], h) for h in up.heard if h["who"] == "人"]
    told = [(at["told", t["n"]], t) for t in up.told]
    man = lambda text, n=0: [m for m, h in words if h["text"] == text][n]
    edge = lambda m: max((e for e in edges if e < m), default=-1)   # 那条回执是在哪一下办的
    said = lambda head: next(m for m, t in told if t["text"].startswith(head))
    cmd = lambda text: next(at["command", h["i"]] for h in up.heard if h["who"] == "上层" and h["text"] == text and ("command", h["i"]) in at)
    asked = [(at["asked", a["no"]], at.get(("answered", a["no"]), 1 << 60)) for a in up.asks]
    late = lambda w, m: edge(m) < w < m                             # 办好以后、回执以前
    first = lambda w: next((e for e in edges if e > w), 1 << 60)
    out = lambda w: any(x < w < y for x, y in asked)
    heard = lambda text: next(at["heard", h["i"]] for h in up.heard if h["who"] == "上层" and h["text"] == text)
    switched = lambda w: any(t["text"].startswith("换成“") and edge(m) < w for m, t in told)      # 到那时候已经换好了
    return {"3": lambda: heard("换成放到盘子") < man("停") and not switched(man("停")), "7": lambda: out(man("停")), "12": lambda: late(man("取消"), said("做完了：把酒瓶")), "13": lambda: late(man("停"), said("做完了：把酒瓶")), "15": lambda: man("停") < said("取消了"), "16": lambda: man(TURNS[2]) < said("取消了"),
            "20": lambda: out(man("继续")) and out(man("继续", 1)), "22": lambda: cmd("拿起碗") < man("停") < said("好，拿起碗"), "23": lambda: cmd("换成放到盘子") < man(TURNS[1]) < first(cmd("换成放到盘子")), "24": lambda: cmd("打开炉子") < man(SEND) < first(cmd("打开炉子")), "25": lambda: any(edge(man(SEND)) < o["n"] < man(SEND) for o in up.order if o["what"] == "stepped"),
            "26": lambda: heard("换成放到盘子") < man("停", 1) and not switched(man("停", 1)), "28": lambda: any(x < next(o["n"] for o in up.order if o["what"] == "away") < y for x, y in asked), "29": lambda: any(o["what"] == "withheld" for o in up.order),
            "30": lambda: cmd("换成放到盘子") < man(TURNS[1]) < first(cmd("换成放到盘子")), "31": lambda: cmd("放到炉子") < man(SEND) < first(cmd("放到炉子")), "32": lambda: late(man("停"), said("换成“放到盘子”了")), "33": lambda: late(man(TURNS[1]), said("换成“放到盘子”了")), "34": lambda: first(cmd("打开炉子")) < man("停") < said("好，打开炉子"),
            "35": lambda: cmd("换成放到盘子") < man("停") and not switched(man("继续")) and sum(t["text"].startswith("换成“放到盘子”了") for _, t in told) == 1, "36": lambda: late(man("停"), said("换成“放到柜顶”了")), "37": lambda: late(man("停"), said("没换成")), "38": lambda: first(cmd("拿起碗")) < man("停") < said("好，拿起碗"),
            "39": lambda: late(man("取消"), said("换成“放到盘子”了")), "40": lambda: late(man("重来"), said("换成“放到盘子”了"))}.get(k, lambda: True)()


# ======================================================================
# 一段 → 结果
# ======================================================================
def setup(group, x):
    """一段 → play 的参数。"""
    if group in ("甲", "乙"):
        t0 = anchor(x["base"], x["L"], x["odd"] if x["base"] == "等" else 0)
        plan_, last = spoken(x, t0)
        return [OPENING[x["base"]]], plan_, x["L"], last + 3 * x["L"] + TAIL, Mind(x["kind"], t0), {}
    if group == "丙":
        return queued(x)
    if group == "丁":
        return _case(x["case"], x["L"])
    return (*random_one(x["seed"]), {})


def queued(x):
    """丙组：开场以前、重来排着、两轮之间，三句连着说。"""
    w, L, far = x["words"], x["L"], 3 * x["L"] + TAIL
    if x["place"] == "开场以前":
        return w, {}, L, far, Mind(), {"most": 3}
    s = anchor("送", L)
    if x["place"] == "重来排着":
        return [BOWL], P((s, "步前", "重来", *w)), L, max(s, far), Mind(), {"most": 4}
    return [BOWL], P((s, "步前", "重来")), L, max(s, far), Mind(), {"most": 4, "between": {1: w}}


def run(job, wrong=nullcontext):
    """(哪一组, 第几段) → {"job", "bad", "free", "met", "L", ...}。wrong：弄错的时候换成改过的程序。"""
    group, i = job
    x = groups()[group][i]
    opening, plan_, L, limit, mind, kw = setup(group, x)
    left = dict(plan_)
    with wrong():
        up, recs = play(opening, plan_, L, limit, mind, **kw)
    bad, free = story(up, recs).check(L)
    unsaid = [w for v in up.when.values() for w in v] + [w for v in up.hooks.values() for w in v]
    left_ = any(h["who"] == "人" and h["text"] in ("退出", "重来") for h in up.heard) or any(w == "Ctrl+C" for v in left.values() for w in v)
    if unsaid and not left_:
        bad.append(("没说出去", "、".join(unsaid)))
    met, plain, shown = Counter(), group in ("甲", "乙"), {}         # 登记写的只数甲、乙两组
    first = up.seen.get("first")
    if group in ("甲", "乙") and first:
        met["一", first, LAND[x["land"][0]]] += 1
        met["一", first, str(L)] += 1
    left_out = Counter()
    for a in up.asks if plain else ():
        if a["fate"] in ("taken", "dropped", "invalid", "used_up") and a["raw"] is not None:
            key = up.seen[a["no"]], kind_of(a)
            met[("二", *key)] += 1
            shown.setdefault("｜".join(key), [list(job), a["no"], a["step"]])
        else:
            left_out[a["fate"] or "走到头了，答复还没到"] += 1
    for t in up.told if plain else ():
        if t["kind"] == "no" and (UNSURE in t["text"] or SHAKY in t["text"]):
            q = next((a for a in reversed(up.asks) if a["at"] is not None and a["at"] <= t["step"] and a["fate"] == "taken"), None)
            if q is not None:
                met["二", up.seen[q["no"]], "被拒"] += 1
                shown.setdefault(f"{up.seen[q['no']]}｜被拒", [list(job), q["no"], q["step"]])
    return {"job": job, "bad": bad, "free": free, "met": met, "asks": len(up.asks), "words": sum(h["who"] == "人" for h in up.heard), "resumed": sum(t["kind"] == "resumed" for t in up.told), "shown": shown, "left_out": left_out, "struck": struck(x["case"], up) if group == "丁" else None, "tail": limit - max([h["step"] for h in up.heard if h["who"] == "人" and h["step"] is not None], default=0)}


NEVER = {("拿", "整句"), ("送", "整句"), ("退", "换成"), ("退", "整句"), ("退", "被拒"), ("问", "继续")}      # 照“能说哪几句”那张表碰不上的


def lacking(met):
    """登记的两张表里，该碰上、一次都没碰上的格。"""
    one = [("一", b, x) for b in BASES for x in (*LAND, *map(str, STEPS)) if not met["一", b, x]]
    return one + [("二", b, k) for b in BASES[:5] for k in KINDS if (b, k) not in NEVER and not met["二", b, k]]


def unwrapped(case, L):
    """丁组的一段：包和不包中间层，命令、报的事、回的话逐位相同没有。"""
    out = []
    for marks in (True, False):
        opening, plan_, n, limit, mind, kw = _case(case, L)
        out.append(face(*play(opening, plan_, n, limit, mind, marks=marks, **kw)))
    return out[0] == out[1]


# ======================================================================
# 真线程：另一条线说话，卡在写死的那一点
# ======================================================================
def _sampling(L):
    """往炉子送的时候，策略正在算的那一步（改口落在一步算到一半）。"""
    up, recs = play([BOWL], {}, L, 420, Mind())
    return next(x["step"] for x in recs[0]["meta"]["samples"] if x["step"] > anchor("送", L))


def threaded(k):
    """→ play 的参数。"""
    L, a, b = 12, anchor("送", 12), anchor("问", 12)
    far = 3 * L + TAIL
    return {"1": lambda: ([BOWL], {}, L, a + 20 + far, Mind(), {"hooks": {("策略在算", _sampling(L)): [SEND]}}),
            "2": lambda: (["打开炉子", "取消"], P((30, "步前", "继续")), L, 30 + far, Mind(), {}),
            "3": lambda: ([BOWL], P((a, "步前", SEND)), L, a + 40 + far, Mind(), {"hooks": {("定下", "换成放到盘子"): [TURNS[1]]}}),
            "4": lambda: (["打开炉子"], {}, L, 40 + far, Mind("整句"), {"hooks": {("定下", "打开炉子"): [SEND]}}),
            "5": lambda: ([BOTH], {}, L, b + far, Mind(), {"hooks": {("取图", b - 1): ["取消"]}}),
            "6": lambda: ([BOTH], P((b - 1 + L, "步前", "Ctrl+C")), L, b + far, Mind(), {})}[k]()


THREADS = ("1", "2", "3", "4", "5", "6")


def one_thread(k, wrong=nullcontext):
    opening, plan_, L, limit, mind, kw = threaded(k)
    with wrong():
        up, recs = play(opening, plan_, L, limit, mind, threads=True, **kw)
    bad, free = story(up, recs).check(L)
    bad += [("没说出去", str(v)) for v in (*up.when.values(), *up.hooks.values())]
    return bad, free


# ======================================================================
# 真的入口那一道缝：记下听见以后、放进中间层以前，硬切线程。照平时的入口那样装，不包跑批额外的那一层
# ======================================================================
class Gate:
    """套在中间层那把锁外面：主循环头一次来取停、取消的时候，先记一个事件，再真的去拿。"""

    def __init__(self, lock):
        self.lock, self.armed, self.tried, self.taken = lock, False, threading.Event(), threading.Event()

    def __enter__(self):
        mine = self.armed and threading.current_thread() is threading.main_thread()
        if mine:
            self.tried.set()
        self.lock.acquire()
        return self

    def __exit__(self, *e):
        self.lock.release()
        if self.tried.is_set() and threading.current_thread() is threading.main_thread():
            self.armed = False
            self.taken.set()


def torn(word, wrong=nullcontext, shared=True):
    """另一条线在第 a 步步前开口，记下听见以后停住；主循环真的来试取过了，再接着放进去。共一把锁的，主循环这时拿不到，等着；不共的，等它取走了空的再放。→ (从第 a 步起手还在走的步, 锁共了没有)。"""
    L = 5
    a = anchor("送", L)
    box = {}

    class W(Who):
        def _hear_down(self, text, who):
            i = super()._hear_down(text, who)
            if threading.current_thread() is box.get("t"):
                box["heard"].set()
                gate = self.mid._key
                if not gate.tried.wait(10):
                    raise RuntimeError("主循环没有来试取")
                if gate.lock is not self._key and not gate.taken.wait(10):
                    raise RuntimeError("主循环没有取走")
            return i

        def at_(self, step, where):
            if step == a and where == "步前" and "t" not in box:
                gate = self.mid._key = Gate(self.mid._key)
                box.update(heard=threading.Event(), shared=gate.lock is self._key)
                box["t"] = threading.Thread(target=self.hear, args=(word,), daemon=True)
                box["t"].start()
                if not box["heard"].wait(10):
                    raise RuntimeError("另一条线没有说进来")
                gate.armed = True
            if step == a and where == "算完":
                box["t"].join(10)
            return super().at_(step, where)
    with wrong():
        up, recs = play([BOWL], {}, L, a + 60, Mind(), marks=False, who=W, shared=shared)
    moved = np.isin(recs[0]["follow_who"], MOVES)
    return [s for s in range(a, a + 20) if moved[s - 1]], box["shared"]


def chat_script():
    """平时用的脚本，当模块载入。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("chat_model", HERE / "scripts/chat_model.py")
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    return chat


def stuck_printer(hold=5.0, queued=True, limit=10.0):
    """平时用的脚本：真的读字线程、真的主循环。“拿起接了”那一句往外印的时候卡住，手已经连着走了几步，这时候喊停，说完了主循环才过下一道可拦边界；
    卡满 hold 秒再放开，最后退出。先后都用事件定，等不到（超过 limit 秒）就算没测成。queued：不排队、当场印的当反例。
    → {"没测成": 哪一处等不到, "停以前": 连着走的步数, "停以后": 从那道边界起还在走的步, "堵了": 几秒, "堵着走了": 主循环几步, "次序": 印出来的和排队的一样不一样}。"""
    import tempfile
    import time
    from pathlib import Path
    from unittest import mock
    chat, world = chat_script(), us_.calm_town()
    world.init_states = [0]
    jammed, moving, said, free = (threading.Event() for _ in range(4))      # 印字真的堵住了；手连着走了几步；停说完了；放开
    put, wrote, went, at, lost = [], [], {}, {}, []

    def wait(e, what, most=limit):
        if not e.wait(most):
            lost.append(what)
        return e.is_set()

    def write(text):
        if "好，拿起碗" in text and not jammed.is_set():
            at["堵"] = time.monotonic()
            jammed.set()
            wait(free, "印字一直没有放开", hold + limit)
            at["放"] = time.monotonic()
        wrote.append(text)

    class Loud(chat.Printer):
        def __call__(self, text):
            put.append(text)
            super().__call__(text) if queued else self.write(text)

    def typed():
        yield "把碗搁灶上\n"
        if wait(jammed, "印字没有堵住") and wait(moving, "手没有连着走起来"):
            yield "停\n"                                            # 读字那条线把这一句说完，才来要下一句
            said.set()
        said.set()
        wait(free, "没有放开", hold + limit)
        yield "退出\n"

    def joined(rig, up, real=chat.uf.one_lock):
        real(rig, up)
        mid, take = rig.mid, type(rig.mid)._boundary.__get__(rig.mid)

        def boundary():
            n = mid.step + 1
            if jammed.is_set() and sum(went.values()) >= 5 and not said.is_set() and all(went.get(k) for k in range(n - 5, n)):
                moving.set()
                if wait(said, "停没有说完"):
                    at["步"] = n                                    # 停说完了，才过这一步的可拦边界
            if jammed.is_set() and not free.is_set() and time.monotonic() - at["堵"] >= hold + 0.1:
                free.set()
            take()
            went[n] = mid.mode == "run" and mid.ex.where()["phase"] in ("act", "reposition", "rest", "lift")
            if jammed.is_set() and not free.is_set():
                at["堵着走了"] = at.get("堵着走了", 0) + 1
        mid._boundary = boundary
    syn.quiet()
    with tempfile.TemporaryDirectory() as d, mock.patch.object(chat, "Printer", Loud), mock.patch.object(chat.uf, "one_lock", joined):
        chat.session(world, us_.kit_of(us_.Hands()), chat.Stub(), typed(), Path(d), hz=40, video=False, catch=False, write=write, horizon=1500)
    s = at.get("步")
    k = 0
    while s and went.get(s - 1 - k):
        k += 1
    return {"没测成": lost + ["停没有落在边界以前"] * (s is None), "停以前": k, "停以后": [n for n, x in went.items() if s and n >= s and x], "堵了": round(at.get("放", 0) - at.get("堵", 0), 2), "堵着走了": at.get("堵着走了", 0), "次序": wrote == put and len(put) > 3}


def jam_bad(r, hold=5.0):
    """第 10 项有哪里不对；没测成也算不对。"""
    return [(what, str(r[k])) for what, k, no in (("没测成", "没测成", r["没测成"]), ("喊停以前手没有连着在走", "停以前", r["停以前"] < 5), ("喊停以后手又走了", "停以后", r["停以后"]), ("没有堵满", "堵了", r["堵了"] < hold), ("主循环也停住了", "堵着走了", r["堵着走了"] < 50), ("印出来的和排队的不一样", "次序", not r["次序"])) if no]


TORN = {"7": "停", "8": "取消", "9": SEND}
NEWER = ("7", "8", "9", "10")


def one_new_thread(k):
    """→ {"犯规", "反例看得见", "说明"}。"""
    if k == "10":
        r = stuck_printer()
        return {"犯规": jam_bad(r), "反例看得见": bool(jam_bad(stuck_printer(1.0, queued=False, limit=3.0), 1.0)), "说明": f"喊停以前连着走了 {r['停以前']} 步，从停说完以后的头一道边界起走了 {len(r['停以后'])} 步；印字堵了 {r['堵了']} 秒，堵着的时候主循环走了 {r['堵着走了']} 步；印出来的和排队的{'一行不差' if r['次序'] else '不一样'}"}
    (more, one), (loose, two) = torn(TORN[k]), torn(TORN[k], shared=False)
    return {"犯规": [("记下听见以后多走了一步", f"{more}")] * bool(more) + [("没有共一把锁", "")] * (not one), "反例看得见": len(loose) == 1 and not two, "说明": f"共一把锁多走 {len(more)} 步，不共多走 {len(loose)} 步"}


# ======================================================================
# 丙：故意弄错，要由写明的那一条抓住
# ======================================================================
def _stray(wrong):
    """中间层报换到了别的一件：那一句不算办妥，人再说继续，要先去问。"""
    L, a = 12, anchor("送", 12)
    with wrong():
        up, recs = play([BOWL], P((a, "步前", SEND), (a + 50, "步前", "停"), (a + 75, "步前", "继续")), L, a + 75 + 3 * L + TAIL, Mind(), astray="柜顶")
    return story(up, recs).check(L)[0]


def _cases(*ks):
    return lambda wrong: [b for k in ks for n in range(len(STEPS)) for b in run(("丁", CASES.index(k) * len(STEPS) + n), wrong)["bad"]]


def _leave(wrong):
    """答复到的那一步，人先按了 Ctrl+C。"""
    return one_thread("6", wrong)[0]


def _split(wrong):
    """又各用各的锁：真线程抓。"""
    return [("记下听见以后多走了一步", w) for w in TORN.values() if torn(w, wrong)[0]]


def _ghost(wrong):
    """造的：换成被停掉以后，中间层又送来一条谁也没下过的“换好了”，同一个去处。只喂 director，手不动。真的流程里碰不到：一收下新答复，旧的那句没生效就清掉了。"""
    from cerebel.evaluation.upper_flow import SAID
    from cerebel.protocols import Event
    from cerebel.upper.relay import Words
    syn.quiet()
    P_ = {"炉子": "put the bowl on the stove", "盘子": "put the bowl on the plate"}
    w = Words(places=P_, say={"放到炉子": P_["炉子"], "放到盘子": P_["盘子"], "拿起碗": "拿起碗"}, only={}, phrases={}, pick="拿起碗")

    class Desk:
        q = r = None

        def send(self, q, step):
            self.q = q

        def fetch(self, step):
            r, self.r = self.r, None
            return r
    with wrong():
        d = dr.Director(w, SAID, Desk(), lambda s: [(s, b"x")])
        d.mid = type("M", (), {"step": 0, "pause": lambda self: None, "cancel": lambda self: None, "pressed": lambda self: set()})()
        look = lambda mode, phase: dr.Look(mode, 12 if mode == dr.PAUSED else 0, phase, dr.CAUGHT, True, True, True, True, False, False, False)
        d.look = lambda: look(dr.PAUSED, dr.ACT)
        d.start("t")
        d.hear(SEND)
        d.on_event(Event("paused", P_["炉子"], 1, 0, 0, {}))
        d.on_tick(1)
        d.desk.r = dr.Reply(answer("换成放到盘子", "working"))
        d.on_tick(2)                                                # 收下，定下换成
        d.hear("停")
        d.on_event(Event("paused", P_["炉子"], 3, 0, 0, {"already": True, "voided": ["switch"]}))      # 被停掉了
        d.on_event(Event("unpaused", P_["炉子"], 3, 0, 0, {"switched": P_["盘子"]}))      # 没有人下过的
        d.hear("继续")
        d.on_tick(4)
        d.desk.r = dr.Reply(answer("", "waiting", "other", "？"))
        d.on_tick(5)
    return Story(d.heard, d.told, d.asks, d.voiced, d.order, d.trace, {1: [False] * 5}, {1: [True] * 5}).check(1)[0]


PENDING = 'self.out_q is not None and self.out_q.number == self.number or self.due is not None'
WRONG = {                                                           # 弄错了什么: ([(director 里原来的字, 改成)], 怎么跑, 该由哪一条抓住)
    "收下就当办妥": ([('"left": left, "ids": list(left)}', '"left": left, "ids": list(left)}\n                self.bar = False')], _cases("3"), "接着做有来由"),
    "换到了别的一件也算": ([('kind == "switched" and ev["info"].get("switched") == x["to"]', 'kind == "switched"')], _stray, "办妥对得上"),
    "做不到、做完了、等人也放行": ([('            self.unsettled.clear()\n        if a["to_person"]', '            self.unsettled.clear()\n            self.bar, self.last = False, None\n        if a["to_person"]')], _cases("4", "5", "6"), "接着做有来由"),
    "不放行的时候继续照旧往下传": ([("            if self.bar or self.look().phase == NONE", "            if self.look().phase == NONE")], _cases("1", "2"), "接着做有来由"),
    "催继续每次都从头问": ([(f"            if {PENDING}:", "            if False:")], _cases("20"), "催不作废"),
    "自动问的不算在办": ([(f"            if {PENDING}:", f"            if self.owed and ({PENDING}):")], _cases("20"), "催不作废"),
    "停盖掉了上层说的取消": ([("            self.want, self.quiet = False, True\n", "            self.want, self.quiet, self.off = False, True, False\n")], _cases("15"), "取消就是取消"),
    "取消以后旧回报又把上层叫起来": ([("            if self.quiet or self.off:", "            if False:"), ("        if not self.want or self.off or", "        if not self.want or")], _cases("12", "13"), "取消就是取消"),
    "取消的回执晚到，清掉了新话": ([('            self.doing = ev["text"]\n', '            self.doing = ev["text"]\n        if kind == "cancelled":\n            self._drop()\n            self.news.clear()\n')], _cases("16"), "一定有人管"),
    "开场以前的停、取消没管到": ([("        self.later.append((i, kind, text))\n", '        if kind not in ("stop", "cancel"):\n            self.later.append((i, kind, text))\n')], _cases("8", "17"), "停和取消按得到"),
    "刚定下的命令在锁外面才记在途": ([("            self.flight = item[0], out.kind\n", "            self.flight = None\n")], _cases("23", "24", "30", "31"), "问清再动"),
    "排着退出的时候停没按": ([('self._press(i, kind) if kind in ("stop", "cancel") else self._tell("closed", "已经在退出，不接了", i)', 'self._tell("closed", "已经在退出，不接了", i)')], _cases("27"), "停和取消按得到"),
    "要退出了还收旧答、念给人听": ([("            self._step = max(self._step, step)\n            self._mind()\n", "            self._step = max(self._step, step)\n")], _leave, "要走了就不收不发"),
    "取图的时候取消了，问题照样发出去": ([("            if self._stale(q) is not None: ", "            if False: ")], _cases("29"), "要走了就不收不发"),
    "重问时没写没生效的那一句": ([("        if self.lost is not None:\n            out.append(", "        if False:\n            out.append(")], _cases("3"), "重问写清"),
    "重问时原因写错": ([("            self._failed(STOPPED)", "            self._failed(SPOKE)")], _cases("3"), "重问写清"),
    "3.9 写到了别的时候": ([("can == [CANCEL] and x.hand == CAUGHT)", "CANCEL in can)")], _cases("1", "11"), "可能锁住那句"),
    "锁住以后不回": ([("                self._notice(LOCKED) if self._locked else self._tell(", "                None if self._locked else self._tell("), ("                self.want = False\n                self._notice(LOCKED)\n        elif kind", "                self.want = False\n        elif kind")], _cases("10"), "锁住有回声"),
    "又各用各的锁": ([("    rig.mid._key = up._key\n", "    return\n")], _split, "记下听见以后多走了一步", ur.uf),
    "晚到的回执不撤那句话": ([("            return self._late(kind, text, word, f, no, right)\n", "            return\n")], _cases("32", "34", "38"), "重问写清"),
    "照名字认，不照第几句认": ([('            if f is None or f[0] not in g["left"]:\n                return\n', "")], _ghost, "重问写清"),
}


def mutant(name):
    """→ (弄错了什么, 不弄错的时候干不干净, 抓住的是哪几条, 该由哪一条)。"""
    pairs, how, by, *where = WRONG[name]                            # where：改的是哪个模块，不写就是 director
    clean = how(nullcontext)                                        # 落脚点也在这一遍算好、存着，弄错以后不重算
    try:
        got = {r for r, _ in how(lambda: us_.broken(where[0] if where else dr, *pairs))}
    except Exception as e:                                          # 跑到报错的不算抓住
        got = {f"报错 {type(e).__name__} {str(e)[:60]}"}
    return name, sorted({r for r, _ in clean}), sorted(got), by


# ======================================================================
# 平时用的账：抢锁、到顶、--lift、说明里的命令。全用造出来的假账，不联网
# ======================================================================
USED = {"in": 5000, "out": 500, "cached": 0, "thought": 0}          # 一次 6 美分：5000 × 8 + 500 × 40 = 60,000
HERE = Path(__file__).resolve().parents[3]                          # 这个工作树；ROOT 可能被环境变量换过
NEEDS_A_PERSON = (uf.AUTH, uf.QUOTA, uf.MODEL_CHANGED)
OLD_WAY, FIRST_IN, QUEUED, HAND_FIRST, HAND_QUEUED = "旧写法", "乙先写，甲再判断", "甲持锁，乙排队", "人放：乙先写，甲再判断", "人放：甲持锁，乙排队"
RACES = [(way, why) for way in (OLD_WAY, FIRST_IN, QUEUED, HAND_FIRST, HAND_QUEUED) for why in NEEDS_A_PERSON]
RENAMED = "名字要是真的换了，放开只够再叫一次；要接着用，就用 --till 另开一本账，次数和钱从零算"      # 放开“模型名变了”的时候当场要说的
other = lambda why: uf.QUOTA if why == uf.AUTH else uf.AUTH         # 人放的那几种，本来停在哪一条


def ledger(folder, n=3, calls=1500, usd=200_000, last=USED, stops=()):
    """造一本假账：发过 n 次，照这两条停线再占一次号（不够就停住），再添几条停因。last：最后一次的用量，占不到号以后才记。"""
    t = uf.Till(folder, calls=calls, usd=usd)
    got = [t.book("demo", "demo") for _ in range(n)]
    for no in got[:-1]:
        t.paid(no, USED, "m")
    if last is USED:
        t.paid(got[-1], USED, "m")
    t.book("demo", "demo")
    if last is not USED:
        t.paid(got[-1], last, "m")
    for why in stops:
        t.stop(why)
    return t


def lines_of(folder):
    return [json.loads(x) for x in (Path(folder) / "till.jsonl").read_text().splitlines()]


def _wait(e, what, limit):
    if not e.wait(limit):
        raise TimeoutError(what)


def _queued(lock):
    """有没有别的进程正堵在这把锁上：/proc/locks 里带箭头的那种行。"""
    return any("->" in x and f":{lock.stat().st_ino} " in x for x in Path("/proc/locks").read_text().splitlines())


def _opener(root, E, limit):
    """甲：放开的那一边。只在自己这个进程里插先后，账的写法一个字不改。"""
    chat, out = chat_script(), []
    reopen, held = uf.Till.reopen, uf.Till._held
    for k, (way, why) in enumerate(RACES):
        read, wrote, holding = E[k]
        folder, r, text = root / str(k), {}, io.StringIO()

        def stale(self, *a, **kw):                                  # 判断以前手上先有一份旧的读数，乙这时候写进来
            r["甲原来读到的"] = self.told()["stops"]
            read.set()
            _wait(wrote, "乙没有写完", limit)
            return reopen(self, *a, **kw)

        @contextmanager
        def hold(self, _w=why):                                     # 甲头一次拿住锁：等乙真的堵在锁上才往下；一放锁，先等乙写完。判断和写放开要是拆在两次里，乙就插在中间
            first = not holding.is_set()
            with held(self):
                if first:
                    holding.set()
                    t = time.monotonic()
                    while not _queued(self.folder / "lock"):
                        if time.monotonic() - t > limit:
                            raise TimeoutError("乙没有来排队")
                        time.sleep(0.005)
                yield
                if first:
                    r["持锁的时候乙写进来了"] = any(x.get("why") == _w for x in lines_of(self.folder))
            if first:
                _wait(wrote, "乙没有写完", limit)
        try:
            with redirect_stdout(text), mock.patch.object(uf.Till, "reopen", stale) if way in (FIRST_IN, HAND_FIRST) else mock.patch.object(uf.Till, "_held", hold):
                if way == OLD_WAY:                                  # 4d27390 里的写法：读完放了锁，再去放开
                    till = uf.Till(folder, calls=1500, usd=20_000_000)
                    x = till.told()
                    r["甲原来读到的"] = x["stops"]
                    if x["stops"] and set(x["stops"]) <= {uf.CALLS_UP, uf.USD_UP} and x["calls"] < till.calls and x["usd"] + x["worst"] <= till.usd:
                        till.lift("停线调高了")
                elif way in (FIRST_IN, QUEUED):
                    chat.open_till(folder, 20)
                else:
                    chat.lift_till(folder, "查清了", 20)
        except Exception as e:
            r["没测成"] = f"{type(e).__name__} {e}"
        out.append({**r, "印的": text.getvalue().strip()})
    (root / "甲.json").write_text(json.dumps(out, ensure_ascii=False))


def _stopper(root, E, limit):
    """乙：另一个进程，同一本账，报一条停因。"""
    out = []
    for k, (way, why) in enumerate(RACES):
        read, wrote, holding = E[k]
        try:
            till = uf.Till(root / str(k))
            _wait(read if way in (FIRST_IN, HAND_FIRST) else holding, "没有轮到乙", limit)
            till.stop(why)
            wrote.set()
            out.append({})
        except Exception as e:
            out.append({"没测成": f"{type(e).__name__} {e}"})
    (root / "乙.json").write_text(json.dumps(out, ensure_ascii=False))


def races(root, limit=40.0):
    """两个真的进程抢同一本账，先后用事件定，等不到算没测成 → [{谁先, 乙报的, 剩下的停因, 不对}]。旧写法应当看得出丢，别的都不许丢。"""
    ctx, root = get_context("spawn"), Path(root)
    for k, (way, why) in enumerate(RACES):
        by_hand = way in (HAND_FIRST, HAND_QUEUED)
        ledger(root / str(k), usd=20_000_000 if by_hand else 200_000, stops=[other(why)] if by_hand else ())
    E = [[ctx.Event() for _ in range(3)] for _ in RACES]
    P = [ctx.Process(target=f, args=(root, E, limit)) for f in (_opener, _stopper)]
    for p in P:
        p.start()
    for p in P:
        p.join(limit * 3)
        if p.is_alive():
            p.terminate()
            p.join()
    A, B = (json.loads((root / f"{x}.json").read_text()) if (root / f"{x}.json").exists() else [{"没测成": f"{x}没有走完"}] * len(RACES) for x in "甲乙")
    out = []
    for k, ((way, why), a, b) in enumerate(zip(RACES, A, B)):
        rows, left, bad = [(x["what"], x.get("why")) for x in lines_of(root / str(k)) if x["what"] in ("stop", "lift")], uf.Till(root / str(k)).told()["stops"], []
        was = [other(why)] if way in (HAND_FIRST, HAND_QUEUED) else [uf.USD_UP]
        say = lambda ok, what: None if ok else bad.append(what)
        lift = next((i for i, x in enumerate(rows) if x[0] == "lift"), None)
        text = a.get("印的", "")
        if a.get("没测成") or b.get("没测成"):
            bad.append(f"没测成：甲 {a.get('没测成')}，乙 {b.get('没测成')}")
        elif way == OLD_WAY:
            say(a["甲原来读到的"] == was and a["持锁的时候乙写进来了"] is False and left == [] and rows == [("stop", was[0]), ("stop", why), ("lift", "停线调高了")], f"旧写法没有丢，反例不成立：{rows}")
        elif way == FIRST_IN:
            say(a["甲原来读到的"] == was and left == [*was, why] and lift is None, f"应当两条都还停着、没有写放开：{rows}")
            say(f"已经停住了：{left}" in text and f"{chat_names(why)}：查清以后用 --lift" in text, f"印的不对：{text}")
        elif way == QUEUED:
            say(a["持锁的时候乙写进来了"] is False and rows == [("stop", was[0]), ("lift", "停线调高了"), ("stop", why)] and left == [why], f"应当先放开、乙再写，乙那条还在：{rows}")
            say("已经停住了" not in text, f"印的不对：{text}")
        elif way == HAND_FIRST:                                     # 锁里读到两条，两条都放，也都印出来：清了什么，人看得见
            say(a["甲原来读到的"] == was and rows == [("stop", was[0]), ("stop", why), ("lift", "查清了")] and left == [], f"应当两条一起放开：{rows}")
            say(f"原来停在 {[*was, why]}，现在 没有停着" in text and (RENAMED in text) == (why == uf.MODEL_CHANGED), f"清掉的没有全印出来：{text}")
        else:
            say(a["持锁的时候乙写进来了"] is False and rows == [("stop", was[0]), ("lift", "查清了"), ("stop", why)] and left == [why], f"应当先放开、乙再写，乙那条还在：{rows}")
            say(f"原来停在 {was}，现在 没有停着" in text, f"印的不是锁里读的：{text}")
        out.append({"谁先": way, "乙报的": why, "账上的先后": rows, "剩下的停因": left, "印的": text, "不对": bad})
    return out


def chat_names(why):
    return {uf.AUTH: "鉴权失败", uf.QUOTA: "额度用完", uf.MODEL_CHANGED: "模型名变了"}[why]


FULL = {"钱到顶": (dict(calls=1500, usd=200_000), [uf.USD_UP], 180_000, 60_000), "次数到顶": (dict(calls=3, usd=20_000_000), [uf.CALLS_UP], 180_000, 60_000),
        "两样都到顶，停因只有次数": (dict(calls=3, usd=200_000), [uf.CALLS_UP], 180_000, 60_000),
        "两样都到顶，停因两条都有": (dict(calls=3, usd=200_000, last={**USED, "in": 12_500}), [uf.CALLS_UP, uf.USD_UP], 240_000, 120_000)}      # 怎么造；停因；用了多少；最贵一次（百万分之一美元，手算）


def limits(root):
    """到顶停住的账，两条停线各种调法 → [{…, 不对}]。该不该放、要调到多少，都照手算的。"""
    chat, out = chat_script(), []
    for name, (how, stops, used, worst) in FULL.items():
        enough = round((used + worst) / 1e6, 2)
        tries = {"都不调": (how["calls"], how["usd"] / 1e6), "只调钱": (how["calls"], 20.0), "只调次数": (1500, how["usd"] / 1e6), "都调": (1500, 20.0), "都调到刚好够一次": (4, enough), "钱差一分": (1500, round(enough - 0.01, 2)), "次数差一次": (3, 20.0)}
        for k, (way, (calls, usd)) in enumerate(tries.items()):
            folder, text, bad = Path(root) / f"{name}{k}", io.StringIO(), []
            say = lambda ok, what: None if ok else bad.append(what)
            t = ledger(folder, **how)
            x, before = t.told(), (folder / "till.jsonl").read_bytes()
            say((x["calls"], x["stops"], x["usd"], x["worst"]) == (3, stops, used, worst), f"假账造得不对：{x}")
            with redirect_stdout(text):
                now = chat.open_till(folder, usd, calls)
            free, text, after = calls >= 4 and usd >= enough, text.getvalue(), (folder / "till.jsonl").read_bytes()
            say((now.told()["stops"] == []) == free, "该放的没放，或者不该放的放了")
            say([json.loads(v)["what"] for v in after[len(before):].splitlines()] == ["lift"] * free and after.startswith(before), "账上多写了")
            say(("已经停住了" in text) != free and ("--calls 至少 4" in text) == (calls < 4) and (f"--usd 至少 {enough:.2f}" in text) == (usd < enough) and text.count("至少") == (calls < 4) + (usd < enough), f"说的和实际余量对不上：{text}")
            if free:                                                # 放开以后照样不许越过停线
                while (no := now.book("demo", "demo")) is not None and len(now.booked) < 8:
                    now.paid(no, USED, "m")
                z = now.told()
                say(z["calls"] <= calls and z["usd"] <= round(usd * 1e6) and z["calls"] >= 4, f"放开以后越过了停线，或者一次都叫不了：{z['calls']} {z['usd']}")
            out.append({"账": name, "怎么调": way, "停线": [calls, usd], "放开了": free, "印的": text.strip(), "不对": bad})
    for name, n in (("没有停过的账", 3), ("空的账", 0)):
        folder = Path(root) / name
        t = uf.Till(folder)
        for _ in range(n):
            t.paid(t.book("demo", "demo"), USED, "m")
        before = (folder / "till.jsonl").read_bytes()
        with redirect_stdout(io.StringIO()) as text:
            chat.open_till(folder, 20)
        out.append({"账": name, "怎么调": "照常开场", "停线": [1500, 20], "放开了": False, "印的": text.getvalue().strip(), "不对": ["添了行"] * ((folder / "till.jsonl").read_bytes() != before) + ["说停住了"] * ("停住了" in text.getvalue())})
    return out


def _run(args, cwd=None, **env):
    """照平时那样起一个新进程，没有 key。→ (退出码, 印的, 报错)。"""
    e = {k: v for k, v in {**os.environ, **env}.items() if k not in ("OPENAI_API_KEY", "DISPLAY")}
    p = subprocess.run([sys.executable, str(HERE / "scripts/chat_model.py"), *map(str, args)], cwd=cwd or HERE, env=e, capture_output=True, text=True, timeout=240)
    return p.returncode, p.stdout, p.stderr


def lifts(root, jobs=4):
    """--lift：真的起进程，不给 key → [{怎么用, 退出码, 印的, 不对}]。封存的是造出来的假目录。"""
    root = Path(root)
    (root / "empty").mkdir(parents=True)
    todo = []                                                       # (叫什么, 参数, 环境, 账, 退出码, 印的里要有, 账上添几行)
    for x in ("gen2_upper", "gen2_upper_fix"):
        sealed = root / f"main/runs/{x}/till"
        ledger(sealed, stops=[uf.AUTH])
        (sealed / "lock").unlink()
        (root / f"to_{x}").symlink_to(sealed)
        (root / f"in_{x}").mkdir()
        (root / f"in_{x}/till.jsonl").symlink_to(sealed / "till.jsonl")
        for what, path, env in (("直接给", sealed, {}), ("目录是软链接", root / f"to_{x}", {}), ("里头的文件是软链接", root / f"in_{x}", {}), ("ROOT 换成别处", sealed, {"CEREBEL_ROOT": str(root / "empty")}), ("ROOT 就是那里，给相对路径", f"runs/{x}/till", {"CEREBEL_ROOT": str(root / "main")})):
            todo.append((f"封存的 {x}，{what}", ["--till", path, "--lift", "查清了"], env, sealed, 1, "已经封存", 0))

    def book(name, **kw):
        ledger(root / name, **kw)
        return root / name
    free = dict(usd=20_000_000)
    for k, why in enumerate(("", "  ", None)):
        b = book(f"no_why{k}", **free, stops=[uf.AUTH])
        todo.append((f"原因{'没有写' if why is None else '空着'} {k}", ["--till", b, "--lift", *([why] if why is not None else [])], {}, b, 2 if why is None else 1, "expected one argument" if why is None else "不许空着", 0))
    for name, kw, say in (("只因为钱", dict(calls=1500, usd=200_000), "--usd 至少 0.24"), ("只因为次数", dict(calls=3, usd=20_000_000), "--calls 至少 4"), ("次数、钱都不够", dict(calls=3, usd=200_000), "--calls 至少 4；钱用了约 0.18 美元，不够再叫一次最贵的：--usd 至少 0.24")):
        b = book(name, **kw)
        todo.append((name, ["--till", b, "--lift", "查清了", "--calls", kw["calls"], "--usd", kw["usd"] / 1e6], {}, b, 1, say, 0))
    b = book("停线够了", calls=1500, usd=200_000)
    todo.append(("因为钱停过，这次的停线已经够了", ["--till", b, "--lift", "查清了"], {}, b, 1, "照常开场就会自己放开", 0))
    b = book("没有停着", **free)
    todo.append(("没有停着", ["--till", b, "--lift", "查清了"], {}, b, 0, "账没有停着，什么都没有写", 0))
    for why in NEEDS_A_PERSON:
        b = book(f"停在 {why}", **free, stops=[why])
        todo.append((f"停在 {why}", ["--till", b, "--lift", " 查清了 ", "--out", root / "out"], {}, b, 0, f"原来停在 ['{why}']，现在 没有停着（{b}）" + f"。{RENAMED}" * (why == uf.MODEL_CHANGED) + "\n", 1))
    b = book("钱和鉴权", calls=1500, usd=200_000, stops=[uf.AUTH])
    todo.append(("停在钱和鉴权，钱还不够", ["--till", b, "--lift", "查清了", "--usd", 0.2], {}, b, 0, "--usd 至少 0.24", 1))
    todo.append(("那里没有账", ["--till", root / "nothing", "--lift", "查清了"], {}, None, 1, "里没有账", 0))
    seen = lambda b: {p.name: p.read_bytes() for p in sorted(b.iterdir()) if p.name != "lock" or "main" in b.parts} if b is not None else {}
    before = [seen(x[3]) for x in todo]
    with ThreadPoolExecutor(jobs) as pool:
        got = list(pool.map(lambda x: _run(x[1], **x[2]), todo))
    out = []
    for (name, args, _, b, code, want, more), old, (c, o, e) in zip(todo, before, got):
        bad, new = [], seen(b)
        say = lambda ok, what: None if ok else bad.append(what)
        say(c == code and want in o + e, f"退出码 {c}，印的 {(o + e)[-300:]}")
        say("Traceback" not in e, "报了错")
        if more:
            rows = lines_of(b)
            say(new["till.jsonl"].startswith(old["till.jsonl"]) and len(new["till.jsonl"][len(old["till.jsonl"]):].splitlines()) == 1 and (rows[-1]["what"], rows[-1]["why"]) == ("lift", "查清了"), "账上写的不对")
        else:
            say(new == old, "账或者目录变了")
        out.append({"怎么用": name, "退出码": c, "印的": (o + e).strip()[-260:], "不对": bad})
    t = uf.Till(root / "钱和鉴权", calls=1500, usd=200_000)
    out.append({"怎么用": "钱和鉴权一起放开以后，照原来的停线再占号", "退出码": None, "印的": "", "不对": [] if t.book("demo", "demo") is None and t.told()["stops"] == [uf.USD_UP] else ["越过停线了"]})
    out.append({"怎么用": "--out、没有账的那个目录", "退出码": None, "印的": "", "不对": [x for x in ("out", "nothing") if (root / x).exists()]})
    return out


TOLD_IN = ("scripts/chat_model.py", "README.md", "README_zh.md", "docs/runtime.md", "docs/upper.md", "docs/layout.md", "docs/current.md", "docs/gen2/upper_fix.md")


def commands():
    """说明里写给人用的命令 → {命令: [写在哪几份里]}。只认 python … scripts/chat_model.py 开头的，写在行首或者反引号里。"""
    out = {}
    for f in TOLD_IN:
        for x in re.findall(r"(?:^[ \t]*|`)(python (?:-u )?scripts/chat_model\.py[^\n`#]*)", (HERE / f).read_text(), re.M):
            out.setdefault(x.strip(), []).append(f)
    return out


def copied(root, scene=False, jobs=4):
    """说明里的命令一条一条照抄，交给 bash 跑：在一个临时目录里，脚本是链过去的，ROOT 也指到那里，平时那本账就是造出来的假账：用满 1,500 次、24 美元。
    要叫模型的走到开场印账那一行就停；--lift 走到底；--fake 要开真场景，scene 才走。→ [{命令, 写在哪, 印的, 不对}]"""
    def one(k, cmd, where):
        d, bad = Path(root) / str(k), []
        say = lambda ok, what: None if ok else bad.append(what)
        d.mkdir(parents=True)
        (d / "scripts").symlink_to(HERE / "scripts")
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "OPENAI_API_KEY", "CEREBEL_ROOT")} | {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "PYTHONPATH": str(HERE / "src")}
        book, args = d / "runs/interactive/till", shlex.split(cmd)
        if "--fake" in args:                                        # 模型照相对路径找，平时在项目根目录里跑
            (d / "runs").mkdir()
            (d / "runs/libero").symlink_to((HERE / "runs/libero").resolve())
            p = subprocess.run(["bash", "-c", cmd], cwd=d, env=env, input="退出\n", capture_output=True, text=True, timeout=400)
            say(p.returncode == 0 and "结束，记录在" in p.stdout and len(list(d.glob("runs/interactive/*_model/session.jsonl"))) == 1 and not book.exists(), f"退出码 {p.returncode}：{(p.stdout + p.stderr)[-300:]}")
            return {"命令": cmd, "写在哪": where, "印的": p.stdout.strip()[-300:], "不对": bad}
        env["CEREBEL_ROOT"] = str(d)
        if "--lift" in args:
            ledger(book, usd=20_000_000, stops=[uf.QUOTA])
            p = subprocess.run(["bash", "-c", cmd], cwd=d, env=env, capture_output=True, text=True, timeout=240)
            say(p.returncode == 0 and uf.Till(book).told()["stops"] == [] and lines_of(book)[-1]["why"] == args[args.index("--lift") + 1] and [x.name for x in book.parent.iterdir()] == ["till"], f"退出码 {p.returncode}：{(p.stdout + p.stderr)[-300:]}")
            return {"命令": cmd, "写在哪": where, "印的": p.stdout.strip(), "不对": bad}
        book.mkdir(parents=True)
        (book / "till.jsonl").write_text("".join(json.dumps(r) + "\n" for no in range(1500) for r in ({"what": "book", "no": no, "tag": "demo", "kind": "demo", "nth": 0}, {"what": "paid", "no": no, "usd": 16_000, "in": 1000, "out": 200, "cached": 0, "model": "m"})) + json.dumps({"what": "stop", "why": uf.CALLS_UP}) + "\n")
        p = subprocess.Popen(["bash", "-c", "exec " + cmd], cwd=d, env={**env, "OPENAI_API_KEY": "假的，走不到用它"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        line = next((x for x in p.stdout if x.startswith("账上用了")), "")
        p.terminate()                                               # 印了这一行就停：还没有人说话，什么都没有发
        err = p.communicate(timeout=60)[1]
        of = lambda name, usual: float(args[args.index(name) + 1]) if name in args else usual
        calls, usd = of("--calls", 1500), of("--usd", 20)
        say(f"账上用了 1500 次，约 24.00 美元；累计到 {int(calls):,} 次或者 {usd:g} 美元就停（{book}）" in line, f"印的账不对：{line or err[-300:]}")
        say(("已经停住了" in line, "--calls 至少 1501" in line, "--usd 至少 24.02" in line) == (not (calls >= 1501 and usd >= 24.016), calls < 1501, usd < 24.016), f"该怎么办说得不对：{line}")
        say(sum(x["what"] == "book" for x in lines_of(book)) == 1500, "叫过模型了")
        return {"命令": cmd, "写在哪": where, "印的": line.strip(), "不对": bad}
    todo = [(k, c, w) for k, (c, w) in enumerate(commands().items()) if scene or "--fake" not in c]
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda x: one(*x), todo))


if __name__ == "__main__":
    for g, v in groups().items():
        print(g, len(v))
    print({(b, n): anchor(b, n) for b in BASES for n in STEPS})
    bad = [(k, n, r["bad"]) for j, (k, n) in enumerate(itertools.product(CASES, STEPS)) for r in [run(("丁", j))] if r["bad"]]
    print("丁组", len(CASES) * len(STEPS), "段，犯规", len(bad), bad[:5])
    for k in THREADS:
        print("真线程", k, one_thread(k))
