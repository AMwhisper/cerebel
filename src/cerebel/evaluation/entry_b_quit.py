"""新入口 · 乙，按 Ctrl+C 怎么退的合成检查（docs/gen2/new_entry.md "按第一次 Ctrl+C 要退得掉"那一节），不开仿真。由 entry_b_synth 的"按 Ctrl+C"那一条叫。

假场景、装配、传话都和 entry_b_synth 一样；另在一步里的每一处留了口子（SEAMS），想在哪儿按、在哪儿说都行。按 = 真的叫装到信号上的那个函数（entry_rig.quit_first）。
逐行插、随便什么时候来、两把锁互等、连按两次，用的是真信号，只发给自己开的进程，都有限时（alone）。
"""
import json
import os
import select
import signal
import sys
import threading
import time
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from cerebel.evaluation import entry_b as eb
from cerebel.evaluation import entry_b_synth as syn
from cerebel.evaluation import entry_rig as rg
from cerebel.protocols import Event
from cerebel.runtime import pause as pz
from cerebel.runtime.pause import Pausable
from cerebel.upper import relay as rl
from cerebel.upper.relay import AGAIN, QUIT

say = syn.say
C = "^C"                                                            # 按一次 Ctrl+C
SEAMS = ("取走前", "取走后", "走一步里", "事前1", "事后1", "事前2", "事后2", "轮到前", "轮到后", "结清")      # 一步里的每一处：取走按键的前后，走一步里，第几件事的前后，on_tick 的前后，记完以后
BETWEEN = ("轮间", "复位后")                                         # 说了重来以后；下一轮复位好、还没开始
WAYS = {**syn.WAYS, "先说了盘子": ("备餐", {11: ["盘子"]}), "拿着碗时取消": ("备餐", {33: ["取消"], 36: ["继续"], 50: ["放到盘子"]}), "停着时乱说": ("备餐", {24: ["停"], 25: ["停", "盘子"], 40: ["继续"], 62: ["柜顶"]}), "一直没说话": (None, {9: ["停"], 15: ["取消"]}), "重来过": ("备餐", {12: ["重来"]}), "拿稳了撞上停": ("备餐", {29: ["停"], 52: ["继续"], 60: ["柜顶"]})}      # 最后一条：第 30 步有两件事同一步送到
MOST = 3                                                            # 从按下算起，最多再走几步
CLOSED, WHERE, GONE = "已经在退出，不接了", syn.WHERE, syn.GONE


class Layer(rg.Waiting):
    """中间层，另在取走按键的前后叫一声。"""

    def _boundary(self):
        self.tap("取走前")
        super()._boundary()

    def _first(self, said):
        self.tap("取走后", [k for k, _ in said if k in ("pause", "cancel")])
        return Pausable._first(said)


class Ear(eb.Timed):
    """传话，另在每件事、on_tick、start 的前后叫一声；记下说的先后和发出去的命令。"""

    def say(self, text):
        self.walk.said.append(text)
        return super().say(text)

    def answer(self, place, ticket):
        self.walk.said.append(str(place))
        return super().answer(place, ticket)

    def start(self, task):
        self.at("复位后")
        saw = self.walk.flag is not None
        return self._gave("start", saw, super().start(task))

    def on_event(self, ev):
        self.walk.nth += 1
        n = self.walk.nth
        self.at(f"事前{n}", ev)
        saw = self.walk.flag is not None
        c = self._gave("事", saw, super().on_event(ev))
        self.at(f"事后{n}", ev)
        return c

    def on_tick(self, step):
        self.at("轮到前")
        saw = self.walk.flag is not None
        c = self._gave("轮到", saw, super().on_tick(step))
        self.at("轮到后")
        return c

    def _gave(self, by, saw, c):
        if c.kind != "continue":
            self.walk.gave.append((by, saw, c.kind, self._word))
        if c.kind == "finish":
            self.walk.gone(c)
        return c


@cache
def words_of(root):
    return rg.assemble(syn.kit_of(syn.Play()), syn.Play(), root, lambda t: False).words


class Walk:
    """从头走几轮，直到不是"重来"。plan：[(第几轮, 走完第几步, 哪一处, [话…])]；话里 ^C 是按一次，(地方, 票) 是慢上层答。轮间、复位后算下一轮的第 0 步。
    every：(从总共第几步起, 哪几处, 说什么)：每到一处就说，一直不停手。after：每轮收了尾、截日志以前说的。out(自己, 回话)：每回一句叫一次。"""

    def __init__(self, root, way, plan=(), every=None, after=(), until=60, out=None):
        first, when = WAYS[way]
        self.plan, self.every, self.after, self.root = {(a, b, c): list(x) for a, b, c, x in plan}, every, after, root
        self.said, self.gave, self.took, self.echo, self.byes, self.visited = [], [], [], [], [], []
        self.flag, self.queued, self.total, self.k, self.nth, self.round = None, None, 0, 0, 0, 1
        self.outs, self.cmds, self.cuts = [], [], []
        self.r = r = Ear(words_of(root), dict(when), out=None if out is None else lambda x: out(self, x))
        r.walk, r.at = self, self.at
        self.press = rg.quit_first(r)
        if first:
            r.say(first)
        while True:
            self.one(until)
            if not (self.outs[-1]["finish"] == AGAIN and self.round < 4):
                break
        self.told, self.heard = r.told, r.heard

    def one(self, until):
        w = syn.Play()
        kit = syn.kit_of(w)
        state = w.reset(seed=self.round)
        rig = rg.assemble(kit, w, self.root, lambda t: w.check(kit.goals[t]), middle=eb.Wide, layer=Layer)
        w.core, self.mid, rig.mid.tap, self.k = rig.core, rig.mid, self.at, 0

        def half(n):
            self.k, self.total, self.nth = self.k + 1, self.total + 1, 0
            self.at("走一步里")
        w.shout = half
        self.outs.append(rg.drive(rig, self.r, w, state, self.round, on_step=lambda k, now: self.at("结清"), max_steps=max(1, until - self.total)))
        self.cmds.append(np.array(w.cmds))
        for x in self.after:
            self.do(x)
        was = self.cuts[-1][1] if self.cuts else (0, 0)
        self.cuts.append((was, self.r.so_far()))
        self.r.when = {}
        if self.outs[-1]["finish"] == AGAIN:
            self.round, self.k = self.round + 1, 0
            self.at("轮间")

    def do(self, x):
        if x == C:
            if self.flag is None:
                self.flag, self.queued = self.total, bool(self.r._line)
            self.said.append(QUIT)
            self.press(signal.SIGINT, None)
        elif isinstance(x, tuple):
            self.r.answer(*x)
        else:
            self.r.say(x)

    def at(self, where, x=None):
        if where == "取走后" and x and self.r._open:
            self.took.append((self.total, x))
        if where.startswith("事后") and (x.kind == "paused" or x.kind == "cancelled" and not (x.info or {}).get("secure")):
            self.echo.append((self.total, x.kind))
        if not self.r._open and where not in BETWEEN:               # 这一轮已经收了尾
            return
        self.visited.append((self.round, self.k, where))
        for y in self.plan.pop((self.round, self.k, where), ()):
            self.do(y)
        if self.every and self.total >= self.every[0] and where in self.every[1]:
            for y in self.every[2]:
                self.do(y)

    def gone(self, c):
        """正要收尾：取走过几批、收到几次回音、还有没有没处理的。"""
        self.byes.append((c.reason, self.total, len(self.took), len(self.echo), set(self.mid.pressed())))

    def unanswered(self):
        return [h["text"] for h in self.heard if not any(t["word"] == h["i"] for t in self.told)]


def settled(ok, t, merged=False):
    """按过一次以后该有的样子：3 步以内退出；看见标志以后不再下达（早答正好在那一步自动发出的除外）；取走过几批停、取消就收到几次回音，然后才退；说按了的都真的按了；每句有回话，听到的先后和说的一样；"好，退出"只有一句，以后只有"不接了"。
    merged：打"退出"正在走的时候按的，并进去，不另登记。"""
    if t.flag is None:
        return ok(False, "没有按到")
    ok(t.outs[-1]["finish"] == QUIT, f"没有退出：{t.outs[-1]['finish']}")
    ok(t.total - t.flag <= MOST, f"过了 {t.total - t.flag} 步才退出")
    early = {x["word"] for x in t.told if x["kind"] == "early"}
    late = [g for g in t.gave if g[1] and g[2] != "finish"]
    ok(not [g for g in late if g[0] != "事" or g[3] not in early] and len(late) <= 1, f"按了以后又下达 {late}")
    if t.byes:
        _, at, took, echo, left = t.byes[-1]
        ok(took == echo and not left, f"取走过 {took} 批停、取消，收到 {echo} 次回音就退了，还没处理的 {left}")
    ok(sum(len(x) for _, x in t.took) == sum(x["kind"] == "pressed" for x in t.told), "说按了的，没有真的按下去")
    ok(not t.unanswered(), f"没有回话：{t.unanswered()}")
    said = t.said[:len(t.said) - 1 - t.said[::-1].index(QUIT)] + t.said[len(t.said) - t.said[::-1].index(QUIT):] if merged else t.said
    ok([h["text"] for h in t.heard] == said, f"听到的先后 {[h['text'] for h in t.heard]}，说的 {said}")
    i = [j for j, x in enumerate(t.told) if x["text"] == "好，退出"]
    ok(len(i) == 1 and all(x["text"] == CLOSED for x in t.told[i[0] + 1:]), f"收尾的话 {[x['text'] for x in t.told[-4:]]}")
    ok(t.r._s.ticket is None and not t.r._line, "退了还留着票，或者排着的话")


def view(t):
    return {"怎么结束": [(o["finish"], o["steps"]) for o in t.outs], "下达的命令": [o["commands"] for o in t.outs], "动作": [c.tobytes() for c in t.cmds], "听到的": [h["text"] for h in t.heard], "回话": [(x["round"], x["step"], x["kind"], x["text"], x["word"]) for x in t.told]}


# ======================================================================
# 一处按一次；前后都有话；一直不停手；补报的前后；收了尾以后再说
# ======================================================================
@cache
def places(root, way):
    """这条路从头走到做完再过几步，每一步里真有的那几处。"""
    t = Walk(root, way, until=240)
    last = max((e["step"] for o in t.outs for e in o["events"]), default=0)
    return [v for v in t.visited if v[1] <= last + 3]


def as_typed(root, way, place):
    """一处按一次；和落在同一处打"退出"比：前面没排着话、后面没有停和取消的，命令、动作、听到的、回话、第几步结束都相同。"""
    bad = []
    a, b = (Walk(root, way, [(*place, [x])], until=300) for x in (C, QUIT))
    ok = say(bad, f"{way}，第 {place[0]} 轮第 {place[1]} 步{place[2]}按：")
    settled(ok, a)
    i = [h["text"] for h in b.heard].index(QUIT)
    if not a.queued and not any(h["text"] in ("停", "取消") for h in b.heard[i + 1:]):      # 后面原来还排着停、取消的，打的"退出"会被它们作废，本来就不同
        u, v = view(a), view(b)
        ok(u == v, f"和打“退出”不同的 {[k for k in u if u[k] != v[k]]}：{u['怎么结束']}，{v['怎么结束']}，{u['回话'][-3:]}，{v['回话'][-3:]}")
    return bad


BEFORE = ((), ("盘子",), ("打开上层抽屉", "继续", "放到盘子"), ("停",), ("取消",), ("停", "取消", "备餐"), ("重来",), (QUIT,))
AFTER = ((), ("停",), ("取消",), ("盘子",), ("停", "取消", "打开上层抽屉"), ("取消", "停", "停"), ("重来",), ("备餐", QUIT), ("继续", "换成盘子"), (("盘子", 1), "放到柜顶"))


def mixed(root, way, place, before, after):
    """前面排着话，按了以后又说话。"""
    bad = []
    settled(say(bad, f"{way}，第 {place[0]} 轮第 {place[1]} 步{place[2]}，先说{before}，按，再说{after}："), Walk(root, way, [(*place, [*before, C, *after])], until=300))
    return bad


def endless(root, way, place, gap, seams, keys):
    """按了以后，每一步、每一处都再说，一直不停手；gap 是负的，按以前就开始说。"""
    bad, start = [], place[1] + gap
    t = Walk(root, way, [(*place, [C])], every=(start, seams, keys), until=300)
    settled(say(bad, f"{way}，第 {place[1]} 步{place[2]}按，从第 {start} 步起一直说{keys}（{'、'.join(seams)}）："), t)
    return bad


def rechecked(root, word, few=False):
    """拿着碗取消，过 10 步补报"碗还拿得稳"：按 Ctrl+C，紧跟着说停、取消，让补报落在等回音的那一步。它不算新按的回音。"""
    bad, hit = [], 0
    for k in range(39, 47):
        for where in SEAMS:
            t = Walk(root, "拿着碗时取消", [(1, k, where, [C, word])], until=90)
            if t.flag is None:                                      # 那一步没有这件事
                continue
            settled(say(bad, f"拿着碗时取消，第 {k} 步{where}按，紧跟着说{word}："), t)
            sure = [e["step"] for e in t.outs[0]["events"] if e["kind"] == "cancelled" and e["info"]["secure"]]
            pressed = [s for s, x in t.took if s >= t.flag]
            hit += bool(sure and pressed and t.byes and t.byes[-1][1] >= sure[0] and pressed[0] >= sure[0])      # 补报来了，这一下还没取走
    say(bad)(hit > 0, "补报没有一次落在等回音的那一步")
    return bad


def slowest(root, word):
    """最慢的一条路，正好 3 步：第 29 步记完按，第 30 步拿稳了，先记着的"盘子"照发（等一步）；第 31 步算到一半又说停、取消，等到它的回音，第 32 步退。那句早答照原规矩结清：接受了才回"好"，被取消的回一声。"""
    bad = []
    t = Walk(root, "先说了盘子", [(1, 29, "结清", [C]), (1, 31, "走一步里", [word])], until=60)
    ok = say(bad, f"早答照发以后又说{word}：")
    settled(ok, t)
    told = [(x["step"], x["text"]) for x in t.told if x["step"] >= 30]
    want = [(30, WHERE), (31, "好，放到盘子，之后接着做备餐"), (32, "停住了")] if word == "停" else [(30, WHERE), (30, GONE), (32, "取消了。做完的：拿起碗；没做的：放到盘子、打开炉子")]
    ok(t.total == 32 and [(c["step"], c["instruction"]) for c in t.outs[0]["commands"] if c["kind"] == "instruct"] == [(0, syn.pd.SKILL), (30, "盘子")], f"第 {t.total} 步退，{t.outs[0]['commands']}")
    ok([x for x in told if x[1] not in ("好，这就停", "好，这就取消", "好，退出")] == want and told[-1] == (32, "好，退出"), f"{told}")
    return bad


def turned_down(root):
    """早答照发，中间层却不接：照原来回"不接"，下一步退。假场景里拿稳了就一定接，所以这里直接把事递给传话。"""
    bad, r = [], rl.Relay(words_of(root))

    class Mid:
        step = 0
        pause = cancel = lambda self: None

        def pressed(self):
            return set()
    r.mid = m = Mid()
    r.say("备餐")
    r.start("t")
    r.on_tick(1)
    r.say("盘子")
    r.on_tick(2)
    r.leave()
    m.step = 3
    sent = r.on_event(Event("ask", syn.pd.SKILL, 3, 3, 0, {}))
    r.on_event(Event("refused", "盘子", 3, 0, 0, {"asked": "instruct", "why": "hand_full", "text": "还没拿稳"}))
    a, b = r.on_tick(3), r.on_tick(4)
    say(bad, "早答照发，中间层不接：")((sent.kind, sent.instruction, a.kind, b.kind, b.reason) == ("instruct", "盘子", "continue", "finish", QUIT) and [t["text"] for t in r.told if t["word"] == 1] == ["先记着“盘子”，拿稳了再放", "不接：还没拿稳"] and r.told[-1]["text"] == "好，退出", f"{sent}，{a}，{b}，{[t['text'] for t in r.told]}")
    return bad


def afterwards(root, how, words, k):
    """收了尾以后、截日志以前再说：退出的，这一轮的记录里有这句，也有回话；说了重来的，普通的话留给下一轮。"""
    bad = []
    t = Walk(root, "备餐", [(1, k, "结清", [how]), (2, 9, "结清", [QUIT])], after=words, until=300)
    ok = say(bad, f"第 {k} 步{'按' if how == C else how}，收了尾再说{words}：")
    (i, j), (h, n) = t.cuts[0]
    mine, told = t.heard[i:h], t.told[j:n]
    lone = [x["text"] for x in mine if not any(y["word"] == x["i"] for y in told)]
    ok([x["text"] for x in mine][-len(words):] == [x[0] if isinstance(x, tuple) else x for x in words], f"这一轮的记录里没有这几句：{[x['text'] for x in mine]}")
    if how == AGAIN:                                                # 停、取消当场回，它们以前说的作废；以后说的普通的话留给下一轮
        i = max((n for n, x in enumerate(words) if x in ("停", "取消")), default=-1)
        ok(lone == [x[0] if isinstance(x, tuple) else x for x in words[i + 1:]] and not t.unanswered() and [o["finish"] for o in t.outs] == [AGAIN, QUIT] and not [x for x in t.told if x["text"] == CLOSED and x["round"] == 1], f"留给下一轮的 {lone}，{[x['text'] for x in told]}")
    else:
        ok(not lone and len(t.outs) == 1 and [x["text"] for x in told[-len(words):]] == [CLOSED] * len(words) and not t.took, f"没有回话 {lone}，{[x['text'] for x in told]}")
    return bad


def while_leaving(root, nth):
    """打"退出"正在逐句作废，作废到第 nth 句时按 Ctrl+C：并进去，不再登记；以后再说一句，也不会登记两次。"""
    bad, n = [], [0]

    def out(walk, x):
        n[0] += x["kind"] == "void"
        if x["kind"] == "void" and n[0] == nth:
            walk.do(C)
    t = Walk(root, "备餐", [(1, 12, "结清", [QUIT, "打开炉子", "盘子", "放到柜顶"])], after=("柜顶", "停"), until=60, out=out)
    settled(say(bad, f"打“退出”正在作废第 {nth} 句时按："), t, merged=True)
    say(bad)([h["text"] for h in t.heard].count(QUIT) == 1, f"登记了 {[h['text'] for h in t.heard].count(QUIT)} 次“退出”")
    return bad


class Knock:
    """把一把锁包起来：有人来敲门（要拿锁）就先说一声。"""

    def __init__(self, real, knock):
        self.real, self.knock = real, knock

    def __enter__(self):
        self.knock()
        return self.real.__enter__()

    def __exit__(self, *a):
        return self.real.__exit__(*a)


def halfway(root):
    """收了尾，一条线程说一句，停在"听到"记了、"回话"还没记的中间；另一条线程来取两个长度，取到的必须是整句。拿着锁的一方只等到对方来敲门（或者已经取走了），不等它取完。"""
    bad = []
    t = Walk(root, "备餐", [(1, 12, "结清", [QUIT])], until=60)
    r, inside, came, got = t.r, threading.Event(), threading.Event(), []
    real = r._tell

    def tell(kind, text, word=None):
        inside.set()
        came.wait(5)
        return real(kind, text, word)

    def take():
        inside.wait(5)
        got.append(r.so_far())
        came.set()
    a, b = (threading.Thread(target=f, daemon=True) for f in (lambda: r.say("盘子"), take))
    r._tell, r._key = tell, Knock(r._key, lambda: came.set() if threading.current_thread() is b else None)
    for x in (a, b):
        x.start()
    for x in (a, b):
        x.join(10)
    h, n = got[0] if got else (0, 0)
    say(bad)(got and inside.is_set() and {x["i"] for x in r.heard[:h]} == {x["word"] for x in r.told[:n] if x["word"] is not None}, f"取到半句：听到 {h} 句，回了 {n} 句，{[x['text'] for x in r.heard[:h]]}，{[x['text'] for x in r.told[:n]]}")
    return bad


# ======================================================================
# 真信号
# ======================================================================
def alone(f, limit=15.0):
    """在单独的进程里跑 f，限时。→ f 的结果；到时间还没出来就关掉它，→ None。"""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            try:
                out = f()
            except BaseException as e:
                out = [f"{type(e).__name__}：{e}"]
            os.write(w, json.dumps(out, ensure_ascii=False).encode()[:60000])
        finally:
            os._exit(0)
    os.close(w)
    data, end = b"", time.monotonic() + limit
    while (left := end - time.monotonic()) > 0 and select.select([r], [], [], left)[0]:
        x = os.read(r, 65536)
        if not x:
            break
        data += x
    else:
        data = None
        os.kill(pid, signal.SIGKILL)
    os.close(r)
    os.waitpid(pid, 0)
    return json.loads(data) if data else None


FILES = (rl.__file__, pz.__file__)
LINES = {"正在逐句作废、正在取走": ("备餐", (1, 28, "结清"), ("打开上层抽屉", "打开炉子", "停")), "正在问": ("备餐", (1, 29, "结清"), ()), "早答正好发出": ("先说了盘子", (1, 29, "结清"), ()), "打的退出正在走": ("备餐", (1, 27, "结清"), ("开饭", QUIT, "盘子", "炉子")), "停着，继续和取消": ("停着时乱说", (1, 43, "结清"), ("取消", "打开上层抽屉")), "正在重来": ("备餐", (1, 20, "结清"), ("重来", "备餐"))}


def by_line(root, name, i=None):
    """从那一处说完起，主线程走到 relay.py、pause.py 的第 i 行时，真的来一次 Ctrl+C。i 为空：不按，只数走到哪几行。→ (行 [文件, 行号], 走完的样子)。"""
    way, place, words = LINES[name]
    seen, me, was = [], [], signal.getsignal(signal.SIGINT)

    def line(frame, event, arg):
        if event == "line":
            seen.append((os.path.basename(frame.f_code.co_filename), frame.f_lineno))
            if i is not None and len(seen) == i + 1:
                sys.settrace(None)
                me[0].flag = me[0].total
                signal.raise_signal(signal.SIGINT)
            elif i is None and me[0].total > place[1] + 2:
                sys.settrace(None)
        return line

    class Lined(Walk):
        def at(self, where, x=None):
            on = (self.round, self.k, where) == place and self.r._open and not seen
            super().at(where, x)
            if on:
                me.append(self)
                sys.settrace(lambda f, e, a: line if f.f_code.co_filename in FILES else None)
    try:
        signal.signal(signal.SIGINT, lambda s, f: me[0].press(s, f))
        t = Lined(root, way, [(*place, list(words))], until=place[1] + 40)
    finally:
        sys.settrace(None)
        signal.signal(signal.SIGINT, was)
    return seen, t


def each_line(root, name, part=0, n=1, few=False):
    """逐行插：那几步里主线程走到的每一行，各来一次真的 Ctrl+C。不报错，3 步以内退出，每句有回话。"""
    bad = []
    lines, _ = by_line(root, name)
    for i in range(part, len(lines), n * (13 if few else 1)):
        try:
            seen, t = by_line(root, name, i)
        except Exception as e:
            bad.append(f"逐行插（{name}），走到 {lines[i]} 时按：报错 {type(e).__name__}：{e}")
            continue
        ok = say(bad, f"逐行插（{name}），走到 {seen[i]} 时按：")
        ok(t.outs[-1]["finish"] == QUIT and t.total - t.flag <= MOST and not t.unanswered(), f"{t.outs[-1]['finish']}，过了 {t.total - t.flag} 步，没有回话 {t.unanswered()}")
        _, _, took, echo, left = t.byes[-1] if t.byes else (0, 0, 0, 0, "没有收尾")
        ok(took == echo and not left, f"取走 {took} 批，回音 {echo} 次，还没处理的 {left}")
    return bad


def shouting(root, seed, few=False):
    """真发信号：一条线程一口气一口气地抢着说，另一条随便什么时候来一次 Ctrl+C。不卡、不报错、3 步以内退出、每句有回话。"""
    def games():
        sys.setswitchinterval(1e-5)
        bad = []
        for j in range(4 if few else 12):
            bad += [f"第 {seed} 批第 {j} 局：{x}" for x in storm(root, np.random.default_rng([20270110, seed, j]))]
        return bad
    out = alone(games, 15.0 if few else 60.0)
    return ["一条线程一直说，来一次 Ctrl+C：卡死了，到时间没有出来"] if out is None else out


WORDS = ("停", "停", "停", "停", "取消", "取消", "取消", "继续", "备餐", "盘子", "放到柜顶", "打开上层抽屉", "换成盘子", "开饭", "拿起碗")


def storm(root, g):
    w, main, stop, bad, at = syn.Play(), threading.get_ident(), [False], [], [None]
    rig = rg.assemble(syn.kit_of(w), w, root, lambda t: False, middle=eb.Wide)
    w.core, r = rig.core, rl.Relay(rig.words)
    real = rg.quit_first(r)

    def handler(s, f):
        at[0] = getattr(rig.mid, "step", 0)                         # 可能还没复位好，那时没有步号
        real(s, f)
    talk, nap, wait = [[WORDS[int(i)] for i in g.integers(0, len(WORDS), int(g.integers(1, 5)))] for _ in range(4000)], float(g.random()) * 0.0015, 0.002 + 0.05 * float(g.random())

    def mouth():
        try:
            for xs in talk:
                for x in xs:
                    if stop[0]:
                        return
                    r.say(x)
                time.sleep(nap)
        except Exception as e:
            bad.append(f"说话的那边报错 {type(e).__name__}：{e}")

    def kick():
        time.sleep(wait)
        signal.pthread_kill(main, signal.SIGINT)
    signal.signal(signal.SIGINT, handler)
    r.say("备餐")
    threads = [threading.Thread(target=f, daemon=True) for f in (mouth, kick)]
    out = {"finish": None}
    try:
        for x in threads:
            x.start()
        out = rg.drive(rig, r, w, w.reset(seed=1), 1, on_step=lambda k, now: time.sleep(0), max_steps=20000)
        n = r.so_far()
    except BaseException as e:
        return [*bad, f"报错 {type(e).__name__}：{e}"]
    finally:
        stop[0] = True
    for x in threads:
        x.join(5)
    if out["finish"] != QUIT or out["steps"] - at[0] > MOST:
        bad.append(f"{out['finish']}，第 {at[0]} 步按，第 {out['steps']} 步结束")
    lone = [h["text"] for h in r.heard[:n[0]] if not any(t["word"] == h["i"] for t in r.told[:n[1]])]
    return bad + ([f"没有回话 {lone[:5]}"] if lone else []) + (["有线程没有结束"] if any(x.is_alive() for x in threads) else [])


def locked(root, twice=False):
    """专门造那次卡死：主线程正拿着中间层的锁取走按键，读字的线程正拿着传话的锁要按停，两边确实各拿到一把，这时来 Ctrl+C。靠握手，不靠等时间。twice：紧接着再按一次，应当硬断。"""
    def trap():
        w, held, knock, met = syn.Play(), threading.Event(), threading.Event(), []
        rig = rg.assemble(syn.kit_of(w), w, root, lambda t: False, middle=eb.Wide)
        w.core, r, main = rig.core, rl.Relay(rig.words), threading.main_thread()

        class Lock(Knock):
            def __enter__(self):
                if threading.current_thread() is not main:
                    knock.set()                                     # 读字的线程：传话的锁已经在手里，来敲中间层的门
                self.real.acquire()
                if threading.current_thread() is main and rig.mid.step == 20 and not met:
                    held.set()
                    met.append(knock.wait(5) and not r._key.acquire(blocking=False))      # 传话的锁确实在别人手里
                    for _ in range(1 + twice):
                        signal.raise_signal(signal.SIGINT)

            def __exit__(self, *a):
                self.real.release()
        rig.mid._key = Lock(rig.mid._key, None)
        signal.signal(signal.SIGINT, rg.quit_first(r))
        th = threading.Thread(target=lambda: (held.wait(5), r.say("停")), daemon=True)
        th.start()
        r.say("备餐")
        try:
            out = rg.drive(rig, r, w, w.reset(seed=1), 1, max_steps=60)
        except KeyboardInterrupt:
            return ["硬断", met]
        th.join(5)
        return [out["finish"], met, out["steps"], [h["text"] for h in r.heard], [t["text"] for t in r.told][-4:]]
    bad, out = [], alone(trap)
    if twice:
        say(bad, "同一刻连按两次：")(out == ["硬断", [True]], f"应当硬断：{out}")
    else:
        ok = say(bad, "两边各拿着一把锁的时候按：")
        ok(out is not None, "卡死了，15 秒没有出来")
        ok(out is None or out == [QUIT, [True], 22, ["备餐", "停", QUIT], ["好，备餐：先拿起碗", "好，这就停", "停住了", "好，退出"]], f"{out}")
    return bad


# ======================================================================
# 清单
# ======================================================================
SPOTS = {"备餐": (3, 28, 29, 30, 33, 47, 60, 141), "先说了盘子": (28, 29, 30), "停着时乱说": (23, 24, 25, 44, 60), "拿着碗时取消": (33, 42, 43), "拿稳了撞上停": (30,)}      # 前后都有话的，按在第几步（每一处都试）
TALK = {"停": ("停",), "取消": ("取消",), "换着来": ("停", "取消"), "取消再停": ("取消", "停"), "夹着盘子": ("停", "盘子"), "夹着别的": ("打开上层抽屉", "停", "继续"), "慢答": ("停", ("盘子", 1))}
AT_ONCE = (("走一步里",), ("结清",), ("轮到前",), ("走一步里", "结清"), SEAMS)      # 一直不停手的，每步在哪几处说
AFTERS = (("盘子",), ("停",), (("盘子", 1),), ("打开炉子", "停", "盘子", ("柜顶", 1)))


def jobs(root, few=False):
    """→ [(哪个检查, 参数…)]。few：每条规矩弄错的时候用，挑几种。"""
    one = [(as_typed, way, p) for way in WAYS for p in places(root, way)]
    mix = [(mixed, way, p, b, a) for way, ks in SPOTS.items() for p in places(root, way) if p[1] in ks for b in BEFORE for a in AFTER]
    mix += [(mixed, way, p, b, a) for way, p in (("备餐", (1, 0, "复位后")), *(("重来过", (2, 0, x)) for x in BETWEEN)) for b in BEFORE for a in AFTER]
    non = [(endless, way, (1, k, w), g, at, x) for way in ("备餐", "明说拿起碗") for k in (3, 28, 29, 33, 60, 141) for w in ("取走后", "走一步里", "轮到前", "轮到后", "结清") for g in (-4, -1, 0, 1) for at in AT_ONCE for x in TALK.values()]
    non += [(endless, "先说了盘子", (1, k, w), g, at, x) for k in (28, 29, 30) for w in ("取走后", "走一步里", "轮到前", "轮到后", "结清") for g in (0, 1, 2) for at in AT_ONCE for x in TALK.values()]      # 早答正好照发，过一两步才又开始喊
    end = [(slowest, "停"), (slowest, "取消"), (turned_down,), *((rechecked, x) for x in ("停", "取消")), *((afterwards, how, x, k) for how in (C, QUIT, AGAIN) for x in AFTERS for k in (3, 29, 60)), *((while_leaving, i) for i in (1, 2, 3)), (halfway,)]
    if few:
        return [*one[::151], *mix[::97], *non[::211], *end, *((each_line, name, 0, 1, True) for name in LINES), (shouting, 0, True), (locked,), (locked, True)]
    return [*one, *mix, *non, *end, *((each_line, name, i, 4) for name in LINES for i in range(4)), *((shouting, i) for i in range(60)), (locked,), (locked, True)]


def check(root, part=None, few=False):
    """第一次 Ctrl+C 只立标志：哪一步、哪一处按都在 3 步以内退出，和落在同一处打"退出"一样；前后排着什么话、谁一直喊停都拦不住；受理过的停、取消等到自己的回音；收了尾再说的当场回；逐行插、真发信号、两把锁互等，都不卡、不报错；连按两次硬断。"""
    (i, n), bad = part or (0, 1), []
    for f, *a in jobs(root, few)[i::n]:
        try:
            bad += f(root, *a)
        except KeyboardInterrupt:                                   # 按一次就硬断：接住，不然会冲出进程池
            bad.append(f"{f.__name__} {a}：按一次就硬断了")
        except Exception as e:                                      # 按了以后报错，本来就算没过；故意弄错时，光有这种的不算查出（entry_b_synth.REAL）
            bad.append(f"{syn.CRASH}{f.__name__} {a}：{type(e).__name__}：{e}")
    return bad


def tally(root):
    """数一数，写进报告：每样几种，逐行插走到几行、插了几行。"""
    n = Counter(j[0].__name__ for j in jobs(root))
    lines = {name: by_line(root, name)[0] for name in LINES}
    seen = {x for v in lines.values() for x in v}
    return {"一处按一次": n["as_typed"], "前后都有话": n["mixed"], "一直不停手": n["endless"], "收了尾再说": n["afterwards"], "真信号的局数": 12 * n["shouting"], "逐行插走到几行": len(seen), "其中传话": sum(x[0] == "relay.py" for x in seen), "其中中间层": sum(x[0] == "pause.py" for x in seen), "插了几次": sum(map(len, lines.values()))}


def fake_strike(root, which, out, commit, hit=True):
    """假场景里走"真的开脚本按 Ctrl+C"的那三次之一（entry_b_stats.STRIKES），写成和脚本一样的记录。hit = False：b 没撞到要造的先后（先听到了停）。"""
    import imageio
    out, relay, n, marks, rows = Path(out), None, 0, (0, 0), []
    out.mkdir(parents=True)
    while True:
        w, n = syn.Play(), n + 1
        kit = syn.kit_of(w)
        state = w.reset(seed=n)
        rig = rg.assemble(kit, w, root, lambda t: w.check(kit.goals[t]))
        w.core = rig.core
        if relay is None:
            relay = rl.Relay(rig.words)
            press = rg.quit_first(relay)
            relay.say("备餐")
        steps = rg.Steps(rig, state)

        def on_step(k, now):
            steps.add(now)
            if k == 12:
                for x in {"a": (C,), "b": (C, "停") if hit else ("停", C), "c": (AGAIN,)}[which]:
                    press(signal.SIGINT, None) if x == C else relay.say(x)
        r = rg.drive(rig, relay, w, state, n, on_step=on_step, max_steps=60)
        (i, j), marks = marks, relay.so_far()
        rows.append({"round": n, "heard": relay.heard[i: marks[0]], "told": relay.told[j: marks[1]], **{k: r[k] for k in ("commands", "events", "layer", "steps", "finish")}, "git_commit": commit, "git_dirty": False})
        if steps.rows:                                              # 假场景的手不动，真的在动
            steps.rows["cmd"] = [c + (0.01 if m == "run" else 0.0) for c, m in zip(steps.rows["cmd"], steps.rows["mode"])]
        steps.save(out / f"round{n}.npz")
        if r["finish"] != AGAIN:
            break
        press(signal.SIGINT, None)
    (out / "session.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    (out / "screen.txt").write_text(f"——第 1 轮——\n结束，记录在 {out}\n")
    if which == "a":
        (out / "videos").mkdir()
        for path, m in ((out / "videos/round1.mp4", rows[0]["steps"]), (out.parent / "short.mp4", rows[0]["steps"] - 2)):
            imageio.mimsave(path, [np.full((64, 64, 3), 10 * i, np.uint8) for i in range(m)], fps=20, macro_block_size=1)


if __name__ == "__main__":
    root_ = syn.fake_root()
    bad_ = check(root_, few=True)
    print(tally(root_), bad_[:3])
    assert not bad_
    print("按 Ctrl+C 的合成检查（挑出来的几种）通过")
