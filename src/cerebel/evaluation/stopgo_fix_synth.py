"""停、继续、换、取消 · 补一、补二的合成检查（规矩 a～f 见 docs/gen2/stop_go.md"补一"，整句撞上地方名见"补二"），不开仿真。假场景、真执行器，都沿用 stopgo_synth。

    python -m cerebel.evaluation.stopgo_fix_synth
写法和 stopgo_synth 一样：每条检查 → 问题列表（CHECKS），先在真代码上应当一个问题都没有；再把每条规矩故意弄错一次（FAULTS），同一批检查应当查得出。
原来的 12 项和 54 种在 stopgo_synth 里照跑。
"""
import itertools
import os
import sys
import tempfile
import threading
import time
from dataclasses import replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.evaluation import adopt_synth as ad
from cerebel.evaluation import edge_synth as es
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import refuse_synth as rf
from cerebel.evaluation import retreat_synth as rs
from cerebel.evaluation import stopgo as sg
from cerebel.evaluation import stopgo_stats as st
from cerebel.evaluation import stopgo_synth as syn
from cerebel.evaluation.adopt_synth import PLATE, TOP, X
from cerebel.evaluation.memory_design import BOWL, STOVE
from cerebel.evaluation.redirect_design import SOURCES, TEXT
from cerebel.evaluation.stopgo_design import NEXT, SWAP_AT, SWAP_HOLD
from cerebel.evaluation.stopgo_synth import DROP, FIRE, GO, H, P, SAYS, STAY, SWAP, _all, _swap, _then, after_lock, drive_on, flow, script, through
from cerebel.protocols import CONTINUE, Command
from cerebel.runtime import pause, pickwait
from cerebel.runtime.cards import CardStore, slot_form
from cerebel.runtime.pause import Pausable
from cerebel.runtime.pickwait import SlotMiddle

BOX, BOTTLE = "把碗放进抽屉", "放酒瓶"                              # 既不是拿、也不是那三句"放到哪儿"的整句
NEVER = 10 ** 9
NEAR = {"pos_mean": [0.1, 0, 1.0], "rms_radius": 0.5, "quat_mean_xyzw": [0, 0, 0, 1]}      # 手就在起始区域里：不移位
STOVE_PLACE = TEXT[1]


def run(way, root, preds=None, **kw):
    """flow，另认得 BOX、BOTTLE 两句。preds：它们在剧本第几步以后成立。"""
    more = {BOX: lambda t: False, BOTTLE: lambda t: False, **{k: base.late(t) for k, t in (preds or {}).items()}}
    with mock.patch.object(pw, "CODES", (*pd.CODES, BOX, BOTTLE)):
        return flow(way, root, more=more, after=kw.pop("after", {}), **kw)


def then(x, word, n=0):
    """接着说一句、再走 n 步 → 当场的回话。"""
    with mock.patch.object(pw, "CODES", (*pd.CODES, BOX, BOTTLE)):
        x.mid.set_instruction(word)
        r = x.mid.take_report()
        if n:
            drive_on(x, n)
    return r


# ======================================================================
# a 重复取消
# ======================================================================
HOWS = {"再取消": lambda t, k: {t + k: [(DROP, None)]}, "连着取消": lambda t, k: {t + i: [(DROP, None), (DROP, None)] for i in range(k, 10)}, "停了再取消": lambda t, k: {t + k: [(STAY, None)], t + k + 1: [(DROP, None)]}}


def merged(*many):
    out = {}
    for d in many:
        for k, v in d.items():
            out[k] = [*out.get(k, []), *v]
    return out


def again(root, few=True):
    bad = []
    for way in SAYS:
        ok = lambda cond, what, way=way: None if cond else bad.append(f"{way}：{what}")
        till = lambda t, way=way: {k: v for k, v in SAYS[way].items() if k <= t}
        # 拿着碗取消，第 k 步再喊；十步里第 dip 步不稳（None = 全稳）
        for t, k, how, dip in itertools.product((60, 110), (1, 5, 9) if few else range(1, 10), HOWS, (None, 1, 4, 10) if few else (None, *range(1, 11))):
            x = flow(way, root, stops=merged({t: [(DROP, None)]}, HOWS[how](t, k)), says=till(t), until=t + 25, during=lambda i, dip=dip: (0.0 if i == dip else 0.05, 0.01))
            c = [(e.step, e.info["already"], e.info["secure"]) for _, e in x.events if e.kind == "cancelled"]
            first, asked = x.one("cancelled").info, sorted({s for s in HOWS[how](t, k) if (DROP, None) in HOWS[how](t, k)[s]})
            want = [(t, False, None), *((s, True, None) for s in asked if s <= t + 9), *([(t + 10, False, True)] if dip is None else []), *((s, True, None) for s in asked if s > t + 9)]
            tag = f"第 {t} 步取消，第 {k} 步{how}，{'全稳' if dip is None else f'第 {dip} 步不稳'}"
            ok(sorted(c) == sorted(want), f"{tag}：报的取消 {c}，应为 {want}")
            ok(all({**e.info, "voided": 0, "already": 0, "secure": 0, "locked": 0, "why": 0} == {**first, "voided": 0, "already": 0, "secure": 0, "locked": 0, "why": 0} for _, e in x.events if e.kind == "cancelled"), f"{tag}：清单和第一次报的不同")
            ok([(e.step, e.info["why"], e.info["window"]) for _, e in x.events if e.kind == "handback"] == ([] if dip is None else [(t + 10, "unsure", "paused")]) and x.inner.locked == (dip is not None) and x.quiet(t) and x.mid.mode == "still", f"{tag}：{x.seen()}，锁 {x.inner.lock}")
            r = then(x, PLATE)
            ok((r is None and x.inner.text == PLATE and not x.inner.repositioning) if dip is None else (r is not None and r.kind == "handback" and r.info["why"] == "unsure"), f"{tag}：再说放盘子 {r}")
        # 查完以后再取消：清单、锁都照旧，不再查一遍，所以马上可以放
        x = flow(way, root, stops={60: [(DROP, None)], 75: [(DROP, None)]}, says=till(60), until=76)
        ok([(e.step, e.info["already"], e.info["secure"]) for _, e in x.events if e.kind == "cancelled"] == [(60, False, None), (70, False, True), (75, True, None)] and then(x, PLATE) is None and x.mid.mode == "run", f"查完以后再取消：{x.seen()}")
        # 接上新活以后再取消，是新的一次；说了被拒的话，还是同一次
        x.mid.cancel()
        drive_on(x, 1)
        ok(x.events[-1][1].kind == "cancelled" and x.events[-1][1].info["already"] is False and x.events[-1][1].instruction == PLATE and x.events[-1][1].info["undone"] == [PLATE], "接上新活以后再取消，应当是新的一次")
        x = flow(way, root, stops={60: [(DROP, None)]}, says=till(60), until=64)
        r = then(x, FIRE)
        x.mid.cancel()
        drive_on(x, 12)
        c = [(e.step, e.info["already"], e.info["secure"]) for _, e in x.events if e.kind == "cancelled"]
        ok(r is not None and r.kind == "refused" and c == [(60, False, None), (64, True, None), (70, False, True)], f"说了被拒的话再取消：{c}")
        # 停着换成了，也是接上新活
        x = flow(way, root, stops={60: [(DROP, None)], 75: [(STAY, None)], 76: [(SWAP, PLATE)], 97: [(DROP, None)]}, says=till(60), until=99)
        ok([(e.step, e.info["already"]) for _, e in x.events if e.kind == "cancelled" and not e.info["secure"]] == [(60, False), (97, False)] and x.one("unpaused").info.get("switched") == PLATE, f"取消、停、换成了，再取消：{x.seen()}")
        # 锁住的、空着的：再取消只回一句
        for t, why in ((syn.PLACED + 20, "not_clear"), (18, "maybe_held"), (10, None)):
            x = flow(way, root, stops={t: [(DROP, None)], t + 3: [(DROP, None)], t + 8: [(STAY, None)], t + 40: [(DROP, None)]}, says=till(t), until=t + 60)
            c = [(e.step, e.info["already"], e.info["why"], e.info["finished"], e.info["undone"]) for _, e in x.events if e.kind == "cancelled"]
            ok([y[:3] for y in c] == [(t, False, why), (t + 3, True, why), (t + 40, True, why)] and len({str(y[3:]) for y in c}) == 1 and c[0][3:] != ([], []) and x.quiet(t), f"第 {t} 步取消，后来又取消：{c}")
            ok(after_lock(x, why) if why else then(x, FIRE) is None, f"第 {t} 步取消，后来又取消，再说")
        # 锁着又停住的时候说普通的话：回"在暂停"，不是再交还
        x = flow(way, root, stops={18: [(DROP, None)], 25: [(STAY, None)]}, says=till(18), until=30)
        r = then(x, PLATE)
        ok(r is not None and (r.kind, r.info["why"]) == ("refused", "paused"), "锁着又停住，说普通的话")
        # 每次放行都看最后 10 步：滑过以后又稳满 10 步，可以再放
        for until, good in ((90, False), (96, True)):
            x = flow(way, root, stops={60: [(DROP, None)]}, says=till(60), until=until, during=lambda i: (0.0 if 20 <= i < 26 else 0.05, 0.01))
            ok((then(x, PLATE) is None) == good and not x.inner.locked, f"查过拿稳、又滑过，第 {until} 步再说放盘子")
        # 手被推开以后再取消：还朝第一次锁的位姿走
        x = flow(way, root, stops={60: [(DROP, None)]}, says=till(60), until=62)
        p0 = x.p[60].copy()
        x.world.p = x.world.p + [0.04, 0.0, 0.0]
        x.mid.act()
        x.mid.observe(x.world._state())
        x.mid.cancel()
        drive_on(x, 3)
        ok(np.abs(x.world.p - p0).max() < 1e-9, "手被推开以后再取消，锁的位姿换了")
    # 不知道手里有什么的两种执行器
    for what, words in (("教一次", ([], [BOWL, STOVE])), ("裸的", ([], [BOWL]))):
        x = syn.Pair(what, root, stops={5: [(DROP, None)], 8: [(DROP, None)], 12: [(STAY, None)], 40: [(DROP, None), (GO, None)]}, until=50)
        c = [(e.step, e.info["already"], (e.info["finished"], e.info["undone"]), e.info["voided"]) for _, e in x.events if e.kind == "cancelled"]
        bad += [] if c == [(5, False, words, []), (8, True, words, []), (40, True, words, [GO])] and x.mid.mode == "still" and np.abs(x.cmds[5:]).max() < 1e-9 else [f"{what}，再取消：{c}"]
        x.mid.set_instruction(STOVE)
        x.mid.take_report()
        x.mid.cancel()
        x.mid._boundary()
        e = x.mid._queue[-1]
        bad += [] if e.kind == "cancelled" and not e.info["already"] and e.info["undone"] == [STOVE] else [f"{what}，接上新活以后再取消：{e}"]
    return bad


# ======================================================================
# b 放到哪儿，看最后要做的那句
# ======================================================================
def places(root):
    """卡片里"盘子"填成既不是拿、也不是放的一句。"""
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    real, way = CardStore.resolve_slots, "照卡片"
    odd = lambda self, text, atoms: (lambda p: replace(p, options={**p.options, "盘子": BOX}))(real(self, text, atoms))
    till = lambda t: {k: v for k, v in SAYS[way].items() if k <= t}
    with mock.patch.object(CardStore, "resolve_slots", odd):
        for name, t in (("停着等的时候", 60), ("正在放", 110)):
            stay = {t: [(STAY, None)], t + 40: [(GO, None)]}
            x, y = (run(way, root, says=SAYS[way], stops=merged(stay, z), until=300) for z in ({t + 2: [(SWAP, "盘子")]}, {}))
            ok(x.seen("refused") == [(t + 20, "refused", "hand_full")] and x.one("refused").info["text"] == pause.FULL and x.cmds.tobytes() == y.cmds.tobytes() and x.inner.marks == y.inner.marks and x.rows == y.rows and not rf.changed(syn.slim(x), syn.slim(y)), f"{name}换成填错的地方：{x.seen()}，或者手上的活变了")
            for word, want in (("炉子", STOVE_PLACE), ("柜顶", TOP), (PLATE, PLATE), (STOVE_PLACE, STOVE_PLACE)):      # 本来能换的
                x = run(way, root, says=till(t), stops={t: [(STAY, None)], t + 2: [(SWAP, word)]}, until=t + 40, sc=script(opens=NEVER, preds={5: lambda t: False}))
                ok(x.one("unpaused").info.get("switched") == word and x.inner.text == want and (x.ex.plan is None) == (word in (PLATE, STOVE_PLACE)), f"{name}换成 {word}：{x.seen()} {x.inner.text}")
            x = run(way, root, says=till(t), stops={t: [(DROP, None)]}, until=t + 15)
            before = syn.shot(x.ex)
            r = then(x, "盘子")
            ok(r is not None and (r.kind, r.info["why"], r.info["text"]) == ("refused", "hand_full", pause.FULL) and x.mid.mode == "still" and rf.changed(before, syn.shot(x.ex)) == [], f"{name}取消，再说填错的地方：{r}")
            ok(then(x, "柜顶") is None and x.inner.text == TOP and x.mid.mode == "run", f"{name}取消，再说柜顶")
        # 卡片换成整句以后，卡片就没了，再单说地方名不认
        stops = {110: [(STAY, None)], 111: [(SWAP, PLATE)], 135: [(STAY, None)], 136: [(SWAP, "柜顶")]}
        x = run(way, root, says=till(110), stops=stops, until=160, sc=script(opens=NEVER, preds={5: lambda t: False}))
        ok(x.seen("unpaused", "refused") == [(130, "unpaused", None), (155, "refused", "hand_full")] and x.ex.plan is None, f"换成整句以后再单说地方名：{x.seen()}")
        x = run(way, root, says=till(110), stops={**stops, 136: [(DROP, None)]}, until=160, sc=script(opens=NEVER, preds={5: lambda t: False}))
        r = then(x, "柜顶")
        ok(r is not None and r.info["why"] == "hand_full" and then(x, TOP) is None, "换成整句、取消以后再单说地方名")
        # 没停的时候照卡片回答：不在这次范围，照旧
        x = run(way, root, says={0: SAYS[way][0], 100: ["盘子"]}, until=110)
        ok(x.inner.text == BOX and not x.seen("refused"), "没停时照卡片回答，应当照旧")
    return bad


# ======================================================================
# 补二 说的话既是整句，又正好是卡片里的地方名
# ======================================================================
ODD = "rule-9"
CLASHES = (                                                         # (名字, 卡片里能选的地方, 说什么, 该做哪句（None = 拒绝）, 卡片留不留)
    ("同名同值", {PLATE: PLATE, "炉子": STOVE_PLACE}, PLATE, PLATE, False), ("同名不同值", {PLATE: STOVE_PLACE, "柜顶": TOP}, PLATE, PLATE, False),
    ("不是放的整句撞名", {BOX: PLATE, "炉子": STOVE_PLACE}, BOX, None, True), ("拿起那句撞名", {pd.PICK: PLATE, "炉子": STOVE_PLACE}, pd.PICK, None, True),
    ("平常的简称", {"盘子": PLATE, "炉子": STOVE_PLACE}, "盘子", PLATE, True), ("平常的整句", {"盘子": PLATE, "炉子": STOVE_PLACE}, PLATE, PLATE, False))


def clash(root):
    """五种卡片（另加"拿起"那句撞名）× 停着等时换、放的时候换、取消以后说。卡片都先过真的核验。"""
    bad = []
    for name, options, word, do, keep in CLASHES:
        ok = lambda cond, what, name=name: None if cond else bad.append(f"{name}：{what}")
        with tempfile.TemporaryDirectory() as d:                    # 每个进程写自己的目录
            _, store = es.teach(Path(d))
            CardStore(store).save(slot_form(ODD, (pd.PICK, "拿起碗"), (pd.QUESTION, options), "放到你说的地方", [(FIRE, "打开炉子")], (STOVE_PLACE, "放到炉子")))
            first = next(k for k in options if k != word)           # 先答另一个地方
            go = partial(run, "照卡片", d, sc=script(opens=NEVER, preds={5: lambda t: False, 9: base.late(130)}))
            for when, t in (("停着等的时候", 60), ("放的时候", 110)):
                says = {0: [ODD], **({100: [first]} if t > 100 else {})}
                n0 = 1 + (t > 100)                                  # 之前下过几句
                stops = {t: [(STAY, None)], t + 1: [(SWAP, word)]}
                # 当下真下的是哪句，卡片留不留
                x = go(says=says, stops=stops, until=t + 22)
                got = [w for _, w in x.ex.issued[n0:]]
                if do is None:
                    y = go(says={**says, 100: [first]}, stops={t: [(STAY, None)], t + 40: [(GO, None)]}, until=330)
                    z = go(says={**says, 100: [first]}, stops={**stops, t + 40: [(GO, None)]}, until=330)
                    ok(x.seen("refused") == [(t + 20, "refused", "hand_full")] and x.one("refused").info["text"] == pause.FULL and got == [] and x.ex.plan is not None and x.quiet(t), f"{when}换：{x.seen()} {got}")
                    ok(z.cmds.tobytes() == y.cmds.tobytes() and z.inner.marks == y.inner.marks and z.rows == y.rows and z.ex.issued == y.ex.issued and not rf.changed(syn.slim(z), syn.slim(y)), f"{when}换，拒绝了，可是手上的活和没说过的不一样")
                else:
                    ok(x.one("unpaused").info.get("switched") == word and got == [do] and (x.ex.plan is not None) == keep and (x.ex.place == word) == keep, f"{when}换：{x.seen()}，下的是 {got}，卡片{'还在' if x.ex.plan else '没了'}")
                    # 换过去马上取消：报的做完、没做
                    x = go(says=says, stops={**stops, t + 22: [(DROP, None)]}, until=t + 24)
                    c = x.one("cancelled").info
                    ok((c.get("finished"), c.get("undone")) == (([pd.PICK], [PLATE, FIRE]) if keep else ([], [PLATE])), f"{when}换，马上取消：报的做完 {c.get('finished')}，没做 {c.get('undone')}")
                    # 一路走到底：没有多做，没有少做
                    x = go(says=says, stops=stops, until=430)
                    want = [do, FIRE] if keep else [do]
                    done = [m["text"] for m in x.inner.marks if m["kind"] == "done"]
                    last = [(e.kind, e.instruction) for _, e in x.events if e.kind in ("done", "ready")]
                    ok([w for _, w in x.ex.issued[n0:]] == want == done and last == ([("done", ODD)] if keep else [("done", do), ("ready", do)]) and x.ex.plan is None and x.inner.n == n0 + len(want) - 1, f"{when}换，走到底：下过 {x.ex.issued[n0:]}，做完 {done}，报的 {last}")
                # 取消以后说：本来就没有卡片，说简称也只放这一件
                x = go(says=says, stops={t: [(DROP, None)]}, until=t + 15)
                before = syn.shot(x.ex)
                r = then(x, word)
                if do is None:
                    ok(r is not None and (r.kind, r.info["why"], r.info["text"]) == ("refused", "hand_full", pause.FULL) and x.mid.mode == "still" and rf.changed(before, syn.shot(x.ex)) == [], f"{when}取消，再说：{r}")
                    continue
                ok(r is None and [w for _, w in x.ex.issued[n0:]] == [do] and x.ex.plan is None and x.mid.mode == "run", f"{when}取消，再说：{r} {x.ex.issued[n0:]}")
                y = go(says=says, stops={t: [(DROP, None)]}, until=t + 15)
                then(y, word)
                y.mid.cancel()
                drive_on(y, 1)
                c = y.events[-1][1].info
                ok((c.get("finished"), c.get("undone"), c.get("already")) == ([], [PLATE], False), f"{when}取消，再说，马上又取消：{c.get('finished')} {c.get('undone')}")
                drive_on(x, 330)
                ok([w for _, w in x.ex.issued[n0:]] == [do] == [m["text"] for m in x.inner.marks if m["kind"] == "done"], f"{when}取消，再说，走到底：{x.ex.issued[n0:]}")
            # 没停的时候照卡片回答：这次不动，先查卡片里的名字
            x = go(says={0: [ODD], 100: [word]}, until=104)
            want = options.get(word)
            ok([w for _, w in x.ex.issued[1:]] == ([want] if want else []) and x.ex.plan is not None, f"没停时照卡片回答，应当照旧：{x.ex.issued}")
    return bad


# ======================================================================
# c 会做的清单
# ======================================================================
def lists(root):
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    for way in SAYS:
        x = flow(way, root, until=0, says={})
        for ex, must in ((x.inner, True), (x.ex, way == "明说")):
            try:
                Pausable(ex, max_pos=0.05, max_rot=0.5)
                ok(not must, f"{type(ex).__name__} 没给 atoms，构造时没有报错")
            except ValueError as e:
                ok(must and "atoms" in str(e), f"{type(ex).__name__}：{e}")
    for what, must in (("裸的", True), ("教一次", False)):
        x = syn.Pair(what, root, until=0)
        try:
            Pausable(x.ex, max_pos=0.05, max_rot=0.5)
            ok(not must, f"{what}，没给 atoms，构造时没有报错")
        except ValueError as e:
            ok(must and "atoms" in str(e), f"{what}：{e}")
        x = syn.Pair(what, root, stops={5: [(STAY, None)], 6: [(SWAP, "冰箱")]}, until=30)
        ok(x.seen("refused") == [(25, "refused", "unknown_skill")] and x.mid.mode == "paused", f"{what}，换成不认识的：{x.seen()}")
    x = flow("明说", root, stops={5: [(STAY, None)], 6: [(SWAP, "冰箱")]}, says={0: [pd.PICK]}, until=30)
    ok(x.seen("refused") == [(25, "refused", "unknown_skill")] and x.mid.mode == "paused", f"明说，换成不认识的：{x.seen()}")
    return bad


# ======================================================================
# d 手的状态
# ======================================================================
def grips(*spans):
    """合着爪的几段 [a, b)，别的时候张着。"""
    return lambda t: 1.0 if any(a <= t < b for a, b in spans) else -1.0


HELD = {"empty": ("empty", None), "unknown": ("unknown", None), "maybe": ("maybe", False), "caught": ("maybe", True), "loose": ("loose", None)}


def ask_hand(way, root, tag, t, hand, firm=True, **kw):
    """第 t 步之后手该是 hand：停、换成放盘子、换成开炉子、取消、取消以后再说放哪儿，各试一次。firm：抓到以后的，查起来是不是稳的。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(f"{way}，{tag}，第 {t} 步（{hand}）：{what}")
    go = partial(run, way, root, **{**kw, "says": {k: v for k, v in kw["says"].items() if k <= t}})
    x = go(stops={t: [(STAY, None)]}, until=t + 2)
    i = x.one("paused").info
    ok(x.rows[t - 1]["hand"] == x.inner.hand == hand and (i.get("hand"), i.get("caught")) == HELD[hand], f"手记的 {x.rows[t - 1]['hand']}，停下时报的 {i.get('hand')} {i.get('caught')}")
    free = hand in ("empty", "unknown")
    for word, fine in ((PLATE, free or hand == "caught" and firm), (FIRE, free)):
        x = go(stops={t: [(STAY, None)], t + 1: [(SWAP, word)]}, until=t + 23)
        r = [(e.kind, (e.info or {}).get("switched") or (e.info or {}).get("why")) for _, e in x.events if e.kind in ("unpaused", "refused")]
        ok(r == [("unpaused", word) if fine else ("refused", "in_bowl" if hand == "loose" else "hand_full")] and (fine or x.quiet(t)), f"换成 {word}：{r}")
    x = go(stops={t: [(DROP, None)]}, until=t + 14)
    c = [(e.step, e.info["hand"], e.info["secure"], e.info["why"]) for _, e in x.events if e.kind == "cancelled"]
    why = {"maybe": "maybe_held", "loose": "not_clear"}.get(hand)
    ok(c == [(t, HELD[hand][0], None, why), *([(t + 10, "maybe", True, None)] if hand == "caught" and firm else [])] and x.quiet(t), f"取消：{c}")
    if hand == "caught" and not firm:
        ok(x.seen("handback")[-1:] == [(t + 10, "handback", "unsure")], f"取消，没拿稳：{x.seen()}")
        why = "unsure"
    ok(x.inner.locked == (why is not None), f"取消，锁 {x.inner.lock}")
    r = then(x, PLATE)
    ok(r is not None and (r.kind, r.info["why"]) == ("handback", why) if why else r is None and x.inner.text == PLATE and (hand != "caught" or not x.inner.repositioning), f"取消，再说放盘子：{r}")
    return bad


def hand_cases():
    """(名字, 场景, [(第几步, 手该是什么)])。每个场景：接连说的话、爪子的剧本、碗高、几句指令什么时候成立、步数上限。"""
    up = lambda *spans: (lambda t: 0.05 if any(a <= t < b for a, b in spans) else 0.0)
    held = {0: [pd.PICK], 100: [BOX]}
    late = lambda **k: {"sc": script(**{**k, "opens": NEVER}) if "grip" not in k else script(**k)}
    S = syn.PLACED                                                   # 第 129 步报放好
    yield "拿着碗做别的整句", dict(says=held, **late(grip=grips((15, 125), (128, NEVER))), preds={BOX: 140}), ((99, "caught"), (101, "caught"), (124, "caught"), (125, "loose"), (130, "loose"), (149, "loose"), (160, "loose"))
    yield "拿着碗做别的整句，没张过爪就报做完", dict(says=held, **late(), preds={BOX: 131}), ((139, "caught"), (140, "loose"), (141, "loose"), (150, "loose"))
    yield "没拿起来，做别的整句，没张过爪就报做完", dict(says={0: [pd.PICK], 60: [BOX]}, **late(up=up()), limits={"pick": 40, "place": 240, "other": 300}, preds={BOX: 71}), ((41, "maybe"), (70, "maybe"), (80, "loose"), (81, "loose"), (90, "loose"))
    yield "没拿稳交还以后再拿，先张爪", dict(says={0: [pd.PICK], 80: [pd.PICK]}, **late(up=up((20, 60), (110, NEVER)), grip=grips((15, 80), (95, NEVER)))), ((70, "caught", False), (81, "loose"), (94, "loose"), (95, "maybe"), (109, "maybe"), (110, "caught"), (125, "caught"))
    yield "没拿稳交还以后再拿，先合爪", dict(says={0: [pd.PICK], 80: [pd.PICK]}, **late(up=up((20, 60), (130, NEVER)), grip=grips((15, 90), (100, 115), (118, NEVER))), regions={STOVE_PLACE: NEAR}), ((81, "maybe"), (89, "maybe"), (90, "loose"), (99, "loose"), (100, "maybe"), (116, "maybe"), (131, "caught"))
    yield "没拿起来以后再拿", dict(says={0: [pd.PICK], 60: [pd.PICK]}, **late(up=up((90, NEVER)), grip=grips((15, 61), (75, NEVER))), limits={"pick": 40, "place": 240, "other": 300}), ((40, "maybe"), (50, "maybe"), (62, "loose"), (76, "maybe"), (90, "caught"))
    yield "没拿就直接放", dict(says={0: [TOP]}, **late(grip=grips((15, 112), (114, NEVER)))), ((2, "empty"), (14, "empty"), (15, "maybe"), (60, "maybe"), (112, "loose"), (116, "loose"), (S + 9, "loose"), (S + 20, "loose"))
    yield "没拿就直接放，合了就没再张", dict(says={0: [TOP]}, **late()), ((S + 8, "maybe"), (S + 9, "loose"), (S + 10, "loose"))
    yield "没拿就直接放，一次都没合过就报放好", dict(says={0: [TOP]}, **late(grip=grips()), ), ((60, "empty"), (S + 8, "empty"), (S + 9, "loose"), (S + 10, "loose"), (S + 19, "loose"))
    yield "放好、没抬过，直接再放", dict(says={0: [pd.PICK], 100: [TOP], 200: [PLATE]}, **late(grip=grips((15, 125), (220, NEVER))), regions={PLATE: ad.LOW}), ((199, "loose"), (215, "loose"), (225, "loose"))
    yield "放酒瓶", dict(says={0: [BOTTLE], 90: [FIRE], 150: [pd.PICK]}, **late(grip=grips((15, 50), (170, NEVER)), up=up((180, NEVER))), preds={BOTTLE: 61}, region=NEAR, regions={STOVE_PLACE: NEAR}), ((14, "empty"), (15, "unknown"), (55, "unknown"), (70, "unknown"), (80, "unknown"), (100, "unknown"), (160, "unknown"), (170, "maybe"), (181, "caught"))
    yield "放酒瓶以后直接放碗", dict(says={0: [BOTTLE], 60: [TOP]}, **late(grip=grips((15, 50), (75, 100))), regions={TOP: NEAR}), ((55, "unknown"), (70, "unknown"), (75, "maybe"), (100, "loose"))
    few = {"pick": 40, "place": 40, "other": 40}
    yield "拿起，没合过爪就超时", dict(says={0: [pd.PICK]}, **late(grip=grips()), limits=few), ((39, "empty"), (40, "empty"), (41, "maybe"), (50, "maybe"))
    yield "没拿就直接放，没合过爪就超时", dict(says={0: [PLATE]}, **late(grip=grips()), limits=few), ((40, "empty"), (41, "maybe"), (50, "maybe"))
    yield "别的整句，没合过爪就超时", dict(says={0: [BOX]}, **late(grip=grips()), limits=few), ((40, "empty"), (41, "unknown"), (50, "unknown"))
    yield "拿着碗放，超时后合着爪停住", dict(says={0: [pd.PICK], 100: [PLATE]}, **late(), limits=few), ((139, "caught"), (140, "caught"), (141, "caught"), (150, "caught"))
    yield "张过爪又超时，合着爪停住", dict(says={0: [pd.PICK], 100: [PLATE]}, **late(grip=grips((15, 120))), limits=few), ((119, "caught"), (120, "loose"), (141, "loose"), (150, "loose"))


CASES = tuple(hand_cases())


def hands(root):
    bad = []
    for way in SAYS:
        for tag, kw, points in CASES:
            for t, hand, *firm in points:
                bad += ask_hand(way, root, tag, t, hand, *firm, **kw)
            if len(bad) > 8:
                return bad
    return bad


def derived(x, begins, dones):
    """hand_states（stopgo_stats，照规矩另写的）算出来的，和中间层记的逐步比。"""
    kind = lambda w: "pick" if w == pd.PICK else "place" if w in TEXT.values() else "other"
    rows = x.rows
    return st.hand_states(x.cmds[:, 6], [r["own"] for r in rows], [not r["own"] and r["hold"] != 0 for r in rows], [(s, kind(w)) for s, w in begins], np.array(x.high), np.array(x.p)[:, 2], [r.get("lift", 0) for r in rows], dones)


def follow(root, n=60):
    """随机的话、随机的爪子、随机的碗高：手的状态每一步都和另推的相同；停、换、取消也夹在里面。"""
    bad, seen = [], set()
    g = np.random.default_rng(20270315)
    for i in range(n):
        way = ("明说", "照卡片")[i % 2]
        flips = np.cumsum(g.integers(3, 60, 30))
        closed = grips(*zip(flips[::2], flips[1::2])) if g.random() < 0.8 else grips((15, NEVER)) if g.random() < 0.6 else grips()
        lifted = np.cumsum(g.integers(10, 90, 20))
        words = [pd.PICK, pd.PICK, TOP, PLATE, STOVE_PLACE, FIRE, BOX, BOTTLE]
        says = {0: [words[int(g.integers(len(words)))]], **{int(t): [words[int(g.integers(len(words)))]] for t in g.integers(5, 480, 9)}}
        late = {k: base.late(int(g.integers(0, 500))) for k in (*SOURCES, 8)}
        lim = {k: int(g.integers(30, 120)) for k in ("pick", "place", "other")}
        stops = {}
        for t in g.integers(10, 480, 3):
            stops.update({int(t): [(STAY, None)], int(t) + int(g.integers(1, 40)): [((GO, SWAP, DROP)[int(g.integers(3))], words[int(g.integers(len(words)))])]})
        begins, real = [], H._begin

        def begin(self, text):
            begins.append((self.step, text))
            return real(self, text)
        with mock.patch.object(H, "_begin", begin):
            x = run(way, root, says=says, stops=stops, limits=lim, until=520, after={"ready": FIRE} if i % 3 else {}, preds={BOX: int(g.integers(0, 500)), BOTTLE: int(g.integers(0, 500))},
                    sc=script(grip=closed, up=lambda t, s=lifted: 0.05 if np.searchsorted(s, t, "right") % 2 else 0.0, preds=late), region={"pos_mean": [0.1, 0, 0.9], "rms_radius": float(g.choice([0.01, 0.5])), "quat_mean_xyzw": [0, 0, 0, 1]})
        want, got = derived(x, begins, [m["step"] for m in x.inner.marks if m["kind"] == "done"]), [r["hand"] for r in x.rows]
        seen |= set(got)
        if got != want:
            k = next(j for j, (a, b) in enumerate(zip(got, want)) if a != b)
            bad.append(f"第 {i} 个随机剧本，{way}，第 {k + 1} 步：记的 {got[k]}，另推的 {want[k]}；接过的 {[b for b in begins if b[0] <= k]}")
    return bad + ([] if seen == set(st.HANDS) else [f"随机剧本只走到了 {seen}"])


# ======================================================================
# e 别的线程按停
# ======================================================================
def threads(root):
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    # 一条线程不停地说，循环那条线程同时问 idle、取话：不报错，每一句都取到、只取一次，次序不乱。只问不取的那遍，队列越来越长，边走边看就一定撞上
    n, first, old = 4000, Pausable._first, sys.getswitchinterval()
    for take in (False, True):
        mid, got, errors, over = syn.Pair("教一次", root, until=0).mid, [], [], threading.Event()

        def note(said, got=got):
            got.extend(w for k, w in said if k == SWAP)
            return first(said)

        def talk(mid=mid, over=over):
            for i in range(n):
                mid.switch(i)
                if i % 7 == 0:
                    mid.unpause()
            over.set()
        sys.setswitchinterval(1e-6)
        try:
            with mock.patch.object(Pausable, "_first", staticmethod(note)):
                who = threading.Thread(target=talk)
                who.start()
                while not over.is_set() and len(errors) < 5:
                    try:
                        mid.idle
                        if take:
                            mid._boundary()
                    except Exception as e:
                        errors.append(f"{type(e).__name__}：{e}")
                who.join()
                mid._boundary()
        finally:
            sys.setswitchinterval(old)
        ok(not errors, f"问 idle{'、取话' if take else ''}的时候另一条线程在说：{errors[:1]}")
        ok(got == list(range(n)), f"说了 {n} 句，取到 {len(got)} 句，或者次序不对")
    # 策略正在算的时候按：马上按得进去（锁里没有在跑策略）；正在算的那一步照发，下一步就停住；几句一起来，取消优先
    for words, kind in ((((STAY, None),), "paused"), (((GO, None), (SWAP, FIRE), (DROP, None), (STAY, None)), "cancelled")):
        x = flow("明说", root, says={0: [pd.PICK]}, until=16)
        real, stuck = x.kit.policy.predict_action, []

        def predict(obs, generator=None, words=words, real=real, stuck=stuck):
            who = threading.Thread(target=lambda: [x.mid.command(*w) for w in words], daemon=True)
            who.start()
            who.join(1.0)
            stuck.append(who.is_alive())
            return real(obs, generator)
        x.kit.policy.predict_action = predict
        drive_on(x, 6)
        ok(stuck == [False], f"策略正在算的时候按不进去，或者策略又被叫了：{stuck}")
        ok([r["own"] for r in x.rows[16:]] == [False] + [True] * 5 and x.cmds[16, 6] == 1.0 and x.quiet(17), "策略正在算的时候按：这一步照发，下一步起停住")
        ok([(e.step, e.kind) for _, e in x.events] == [(17, kind)] and set(x.one(kind).info["voided"]) == {k for k, _ in words} - {{"paused": STAY, "cancelled": DROP}[kind]}, f"策略正在算的时候按 {words}：{x.seen()}")
    # 真的运行循环，另一条线程想按就按：每次停都报到、不重报；停收下以后，没有新动作越过去
    for what, start, more in (("裸的", BOWL, STOVE), ("明说", pd.PICK, PLATE)):
        bad += [f"{what}：{b}" for b in pressed(what, root, start, more)]
    return bad


def pressed(what, root, start, more, times=12):
    bad, tick, acts, spans, gone = [], itertools.count(), [], [], []
    done, box = threading.Event(), {}
    g = np.random.default_rng(5)

    def wait(mid, n, kinds, limit=5.0):
        end = time.time() + limit
        while time.time() < end:
            if any(y["kind"] in kinds for y in mid.log[n:]):
                return True
            time.sleep(0)
        return False

    def button(mid):
        try:
            for _ in range(times):
                time.sleep(float(g.uniform(0, 0.002)))
                n = len(mid.log)
                mid.pause()
                a = next(tick)
                if not wait(mid, n, ("paused",)):
                    bad.append("按了停，没有报停下")
                    return
                n, b = len(mid.log), next(tick)
                mid.unpause()
                spans.append((a, b))
                if not wait(mid, n, ("unpaused", "refused", "handback")):
                    bad.append("按了继续，没有回话")
                    return
            n = len(mid.log)
            mid.cancel()
            gone.append(next(tick))
            if not wait(mid, n, ("cancelled",)):
                bad.append("按了取消，没有报取消")
            time.sleep(0.01)
        finally:
            done.set()

    class Upper:
        def start(self, task):
            return Command("instruct", start)

        def on_event(self, ev):
            return Command("instruct", more if ev.instruction == start else start) if ev.kind in ("done", "picked", "timeout") and not gone else CONTINUE

        def on_tick(self, step):
            return Command("finish", reason="够了") if done.is_set() else CONTINUE

    def loop(planner, mid, *a, **k):
        real, box["mid"] = mid.act, mid

        def act():
            i = next(tick)
            out = real()
            acts.append((i, mid.own or mid.now["mode"] == "paused"))      # 停着等的那段由里面停住
            return out
        mid.act = act
        who = threading.Thread(target=button, args=(mid,), daemon=True)
        who.start()
        out = (syn.run_episode if what == "裸的" else syn.run_skill_episode)(planner, mid, *a, **k)
        who.join(6.0)
        return out
    out, mid, *_ = through(what, root, Upper(), until=200_000, which=loop)
    late = [i for i, still in acts for a, b in [*spans, *((c, 10 ** 12) for c in gone)] if a < i < b and not still]
    said = [e["kind"] for e in out["events"]]
    bad += [f"停收下以后，还有 {len(late)} 个动作越过去"] if late else []
    bad += [] if said.count("paused") == len(spans) == times and said.count("cancelled") >= 1 and out["finish"] == "够了" else [f"按了 {times} 次停，报了 {said.count('paused')} 次；{out['finish']}"]
    return bad


# ======================================================================
# f 连说两次换
# ======================================================================
def twice(root):
    bad = []
    for way in SAYS:
        ok = lambda cond, what, way=way: None if cond else bad.append(f"{way}：{what}")
        till = lambda t, way=way: {k: v for k, v in SAYS[way].items() if k <= t}
        a, b = (TOP, PLATE) if way == "明说" else ("柜顶", "盘子")
        for name, stops, void in (("先后两步", {112: [(SWAP, a)], 118: [(SWAP, b)]}, [SWAP]), ("同一步", {118: [(SWAP, a), (SWAP, b)]}, [SWAP]), ("停满以后同一步", {140: [(SWAP, a), (SWAP, b)]}, [SWAP]), ("中间夹着继续", {112: [(SWAP, a)], 114: [(GO, None)], 118: [(SWAP, b)]}, [SWAP, GO]), ("三次", {112: [(SWAP, a)], 114: [(SWAP, FIRE)], 118: [(SWAP, b)]}, [SWAP]), ("只说一次", {118: [(SWAP, b)]}, []), ("先继续", {112: [(GO, None)], 118: [(SWAP, b)]}, [GO])):
            x = flow(way, root, stops={110: [(STAY, None)], **stops}, says=till(110), until=145)
            u = x.one("unpaused")
            ok(u.info.get("switched") == b and x.inner.text == PLATE and sorted(u.info["voided"]) == sorted(void) and not x.seen("refused"), f"连说两次换，{name}：{u.info}")
        # 后一句换不成：不退回前一句
        x = flow(way, root, stops={110: [(STAY, None)], 112: [(SWAP, b)], 118: [(SWAP, FIRE)]}, says=till(110), until=145)
        ok(x.seen("refused", "unpaused") == [(130, "refused", "hand_full")] and x.one("refused").instruction == FIRE and x.one("refused").info["voided"] == [SWAP] and x.quiet(110), f"后一句换不成：{x.seen()}")
        # 后来又停、又取消：前面的都作废
        for k, kind in ((STAY, "paused"), (DROP, "cancelled")):
            x = flow(way, root, stops={110: [(STAY, None)], 112: [(SWAP, a)], 114: [(SWAP, b), (GO, None)], 118: [(k, None)]}, says=till(110), until=145)
            e = next((e for _, e in x.events if e.kind == kind and e.step == 118), None)
            ok(e is not None and sorted(e.info["voided"]) == sorted([SWAP, GO]) and not x.seen("unpaused"), f"连说两次换，又 {k}：{x.seen()}")
        # 没停的时候
        for name, words, text, void in (("继续和换", [(GO, None), (SWAP, b)], b, [GO]), ("换和继续", [(SWAP, b), (GO, None)], b, [GO]), ("两次换", [(SWAP, a), (SWAP, b)], b, [SWAP]), ("继续", [(GO, None)], None, [])):
            x = flow(way, root, stops={110: words}, says=till(110), until=112)
            e = x.one("refused")
            ok((e.step, e.instruction, e.info["why"], e.info["voided"]) == (110, text, "no_work", void) and len(x.seen("refused")) == 1, f"没停时同一步说{name}：{e.instruction} {e.info}")
    return bad


# ======================================================================
# 另加的 30 回合：接线和逐条核的办法，先在假场景里走一遍
# ======================================================================
class SynLog(base.SynLog):
    """假场景的逐步记录，另加 pause、lift、hand 三列。"""

    def before_layer(self, mid, inner, action, cmd):
        now = sg.now_of(mid, inner)
        self.before_step(now, action, cmd)
        self.inner = inner
        self._put(lift=np.int8(now["lift"]), pause=np.int16(mid.now["held"]))

    def after_step(self, state, count):
        super().after_step(state, count)
        self._put(hand=np.int8(st.HANDS.index(self.inner.hand)))


class OldLog(base.SynLog):
    def before_step(self, now, action, cmd):
        super().before_step(now, action, cmd)
        self._put(lift=np.int8(now["lift"]))


def swap_pair(root, card, k, ep, up=None, never=(), opens=160):
    """→ (换过的记录, 没换的记录, 清单里的一项)。opens：第几步起张爪。"""
    from cerebel.evaluation.pickwait_flow import FLOW
    t = dict(base.task_of(card=card, target=k, then=[pd.STOVE]), episode=ep, seed=97000 + ep, tail=20, card=card, to=NEXT[NEXT[k]] if ep % 2 else NEXT[k], at=SWAP_AT, hold=SWAP_HOLD)
    out = []
    for cut in (True, False):
        preds = {y: base.late(NEVER if y in never else 150 + y) for y in SOURCES} | {8: base.late(NEVER if 8 in never else 330)}
        w = base.World(base.Script(up=up, grip=lambda t: 1.0 if 15 <= t < opens else -1.0, preds=preds))
        kit, task = base.kit_of(w), {y: v for y, v in t.items() if cut or y != "to"}
        kit.regions = {**kit.regions, FIRE: rs.far(1.1)}
        log, memory = (SynLog if cut else OldLog)(w), (Path(root) / "upper.json", Path(root) / "cards") if card else None
        r = (sg.run_flow if cut else pw.run_pickwait)(w, kit, task, None, log, memory, **FLOW)
        out.append(log.record(dict(task, **r)))
    return (*out, t)


def noise(seed):
    return es.fresh(seed)


BRANCHES = {"做成": ({}, "unpaused"), "最后 10 步里有一步不稳": ({"up": lambda t: 0.05 if t >= 20 and t != 125 else 0.0}, "refused"), "停着时掉了": ({"up": lambda t: 0.05 if 20 <= t < 113 else 0.0}, "handback"), "新去向没放成": ({"never": (1, 5, 9)}, "unpaused"), "炉子没开成": ({"never": (8,)}, "unpaused"), "没张过爪就报放好": ({"opens": NEVER}, "unpaused")}


def swapping(root, few=True):
    """接线和逐条核：真代码上没有问题，每条分支都走到；再把记录故意改坏，每一样都查得出。"""
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    for card in (False, True):
        for k, ep in itertools.product(SOURCES, (0,) if few else (0, 1)):
            new, old, t = swap_pair(root, card, k, ep)
            r = st.swap_check(new, old, t, noise)
            ok(not r["bad"] and r["went"] == "unpaused" and r["placed"] and r["lit"] and r["stay"] and new["meta"]["finish"] == "plan_complete", f"照卡片 {card}，{k} → {t['to']}：{r}")
        for name, (kw, went) in BRANCHES.items():
            new, old, t = swap_pair(root, card, 5, 1, **kw)
            r = st.swap_check(new, old, t, noise)
            ok(not r["bad"] and r["went"] == went and bool(r["placed"]) == (went == "unpaused" and "没放成" not in name) and bool(r["lit"]) == (name in ("做成", "没张过爪就报放好")) and r["opened"] == (30 if went == "unpaused" and "没张过" not in name else None), f"照卡片 {card}，{name}：{r}")
        new, old, t = swap_pair(root, card, 9, 0)
        for name, i, f in spoil_swaps(new, t):
            rec = {y: v.copy() if isinstance(v, np.ndarray) else syn.json.loads(syn.json.dumps(v)) for y, v in new.items()}
            f(rec)
            try:
                got = {b[0] for b in st.swap_check(rec, old, t, noise)["bad"]}
            except Exception as e:                                  # 坏得算不下去，也是查出来了
                got = {str(i), type(e).__name__}
            ok(str(i) in got, f"照卡片 {card}，记录改坏（{name}），第 {i} 样没有查出来：{got}")
    return bad


def spoil_swaps(new, t):
    at, info = 110, lambda r, i: r["meta"]["layer"][i]["info"]      # 第 110 步停，第 130 步换
    put = lambda k, i, v: (lambda r: r[k].__setitem__(i, v))
    drop = lambda kind: (lambda r: r["meta"].update(events=[e for e in r["meta"]["events"] if e["kind"] != kind]))
    yield "停之前的命令差一位", 1, put("action_cmd", (50, 0), np.nextafter(new["action_cmd"][50, 0], 9))
    yield "停之前的状态差一位", 1, put("state_obj_quat", (at, 1, 3), 0.999)
    yield "停着时爪子合", 1, put("action_cmd", (at + 5, 6), 1.0)
    yield "停着时命令差一点", 1, put("action_cmd", (at + 5, 1), 1e-3)
    yield "停着时内部目标动了", 1, put("gripper_action", (at + 7, 0), 0.5)
    yield "停着时采了样", 1, put("sampled", at + 3, True)
    yield "少停一步", 1, put("pause", at + 19, 0)
    yield "其实没拿稳，却接了", 2, put("state_gripper_qpos", at + 15, 0.0)
    yield "停的那一刻没拿稳，却接了", 2, put("state_gripper_qpos", at, 0.0)
    yield "换成了别处", 2, lambda r: info(r, 1).update(switched="别处")
    yield "晚一步才采样", 3, put("sampled", at + 20, False)
    yield "还在做旧的那句", 3, put("instr", at + 21, st.CODE[t["target"]])
    yield "随机流没有重设", 3, lambda r: next(s for s in r["meta"]["samples"] if s["step"] == at + 21).update(noise="x")
    yield "停着时张过爪", 4, put("action_cmd", (at + 9, 6), -1.0)
    yield "放好以前移过位", 4, put("phase", at + 25, 0)
    yield "手的状态错一步", 5, put("hand", at + 30, 1)
    yield "手的状态从头就错", 5, lambda r: r["hand"].fill(0)
    yield "没有抬手", 6, lambda r: r["lift"].fill(0)
    yield "报的事丢了一件", 6, drop("unpaused")
    yield "报的事重了一件", 6, lambda r: r["meta"]["events"].insert(2, r["meta"]["events"][1])
    yield "最后没有报做完", 6, lambda r: r["meta"]["events"].pop()


CHECKS = (("重复取消", again), ("放到哪儿", places), ("整句撞上地方名", clash), ("会做的清单", lists), ("手的状态，逐格", hands), ("手的状态，随机", follow), ("别的线程", threads), ("连说两次换", twice), ("换的接线和核法", swapping))


# ======================================================================
# 每条规矩故意弄错一次
# ======================================================================
def _dropped(value, when=lambda self: True):
    def make(real):
        def new(self, *a, **k):
            if when(self):
                self.dropped = value
            return real(self, *a, **k)
        return new
    return make


def _repose(real):
    def cancel(self, voided):
        if self.dropped:
            self.pose = None
            self._lock_pose()
        return real(self, voided)
    return cancel


def _probe_again(real):
    """查完以后再取消，又查一遍、又报一次拿稳了。"""
    def cancel(self, voided):
        was = self.dropped
        real(self, voided)
        if was and self._holding() and not self.hand.locked and not self.probe:
            self.probe = True
            self.good.clear()
    return cancel


def _new_list(real):
    def cancel(self, voided):
        if self.dropped:
            self._cancelled = self._cancelled[0], {**self.ex.work(), **self._hand()}
        return real(self, voided)
    return cancel


def _silent_again(real):
    return lambda self, voided: None if self.dropped else real(self, voided)


def _old_place(where):
    """place_of 的旧写法：只看名字在不在卡片里。where：卡片还在的时候，还是已经取消了。"""
    def make(real):
        def place_of(self, text):
            if (self.plan is not None) == (where == "停着换"):
                return self.inner.place_of(text) or (self.offered if self.plan is None else self.plan.options).get(text)
            return real(self, text)
        return place_of
    return make


def _by_name(real):
    """补二之前的 put：按名字在不在卡片里，决定留不留卡片。"""
    def put(self, text):
        do = self.place_of(text)
        if self.plan is not None and text in self.plan.options:
            self.asking, self.place, self.i, self.finished = False, text, 0, []
            self._log("answer", place=text, do=do)
        else:
            self._clear()
        self._issue(do)
    return put


def _as_short(where):
    """补二之前的 place_of：不是放的整句，降成卡片里的简称。where：卡片还在的时候，还是已经取消了。"""
    def make(real):
        def place_of(self, text):
            if (self.plan is not None) != (where == "停着换"):
                return real(self, text)
            do = self.inner.place_of(text) or (self.offered if self.plan is None else self.plan.options).get(text)
            return None if do is None else self.inner.place_of(do)
        return place_of
    return make


def _card_first(real):
    """先查卡片里的名字，再当整句。"""
    def place_of(self, text):
        do = (self.offered if self.plan is None else self.plan.options).get(text, text)
        return self.inner.place_of(do)
    return place_of


def _no_need(real):
    def init(self, inner, *, atoms=None, **k):
        real(self, inner, atoms=() if atoms is None else atoms, **k)
    return init


def _always_need(real):
    def init(self, inner, *, atoms=None, **k):
        if atoms is None:
            raise ValueError("要给 atoms")
        real(self, inner, atoms=atoms, **k)
    return init


def _any_word(real):
    def cannot(self, text):
        no = real(self, text)
        return None if no is not None and no[0] == "unknown_skill" else no
    return cannot


def _sent(change):
    """change(self, 之前的状态, 爪子) → 改成什么；None = 照真的。"""
    def make(real):
        def sent(self, cmd):
            was, carry = self.hand, self.carry
            real(self, cmd)
            to = change(self, was, carry, float(cmd[-1]))
            if to is not None:
                self.hand = to
        return sent
    return make


def _hold_free(real):
    """里面自己停住时发的不算。"""
    def sent(self, cmd):
        if self.hold is None:
            return real(self, cmd)
        self.cmd = np.array(cmd, dtype=np.float64)
    return sent


def _done_stays(real):
    def observe(self, state):
        was = self.hand
        ev = real(self, state)
        if ev is not None and ev.kind == "done" and self.text not in self.places:
            self.hand = was
        return ev
    return observe


def _done_place_stays(real):
    """没拿就放、一次都没合过，报放好不算松过手。"""
    def observe(self, state):
        was = self.hand
        ev = real(self, state)
        if ev is not None and ev.kind == "done" and was == "empty":
            self.hand = was
        return ev
    return observe


def _unknown(real, to):
    """不知道，当成 to 来办。"""
    def new(self, *a):
        h = self.hand
        if h is None or h.hand != "unknown":
            return real(self, *a)
        h.hand = to
        try:
            return real(self, *a)
        finally:
            h.hand = "unknown"
    return new


def _live_idle(self):
    return self.mode == "run" and not any(k in ("pause", "cancel") for k, _ in self._asked) and getattr(self.ex, "idle", False)


def _leaky(real):
    """取话分两下：先照一份，过一会儿再清空。"""
    def boundary(self):
        said = tuple(self._asked)
        time.sleep(2e-5)
        self._asked.clear()
        self._asked.extend(said)
        return real(self)
    return boundary


def _lock_all(real):
    """拿着锁跑策略。"""
    def act(self):
        with self._key:
            return real(self)
    return act


def _slip_by(real):
    """手里还有没发完的动作，就先发完再处理。"""
    def boundary(self):
        if self.mode == "run" and self.core.queue:
            return None
        return real(self)
    return boundary


def _first_wins(said):
    kinds = [k for k, _ in said]
    first = next((k for k in ("cancel", "pause", "switch", "unpause") if k in kinds), None)
    return first, next((x for k, x in said if k == first), None), [k for k in dict.fromkeys(kinds) if k != first or k == "switch" and kinds.count(k) > 1]


def _no_twice(said):
    kinds = [k for k, _ in said]
    first = next((k for k in ("cancel", "pause", "switch", "unpause") if k in kinds), None)
    return first, next((x for k, x in reversed(said) if k == first), None), [k for k in dict.fromkeys(kinds) if k != first]


def _quiet_refuse(real):
    def refuse(self, asked, which, why, words, voided=()):
        return real(self, asked, which, why, words, () if why == "no_work" else voided)
    return refuse


def _static(f):
    return lambda: mock.patch.object(P, "_first", staticmethod(f))


full, put = lambda h: h in ("maybe", "caught"), lambda self: self.text in self.places
FAULTS = (                                                          # (弄错的规矩, 怎么弄错)
    ("a 再取消，重新开始查", (_swap(P, "_cancel", _dropped(False)),)), ("a 插了停，就算新的一次取消", (_swap(P, "_pause", _dropped(False)),)), ("a 说了被拒的话，就算新的一次取消", (_swap(P, "set_instruction", _dropped(False)),)), ("a 再取消，锁的位姿换了", (_swap(P, "_cancel", _repose),)),
    ("a 查完以后再取消，又报一次拿稳了", (_swap(P, "_cancel", _probe_again),)), ("a 再取消，清单重报", (_swap(P, "_cancel", _new_list),)), ("a 再取消，一声不吭", (_swap(P, "_cancel", _silent_again),)), ("a 接上新活以后，还算同一次取消", (_swap(P, "_leave", lambda real: lambda self: _keep_dropped(real, self)),)),
    ("b 停着换，只看名字在不在卡片里", (_swap(SlotMiddle, "place_of", _old_place("停着换")),)), ("b 取消以后说，只看名字在不在卡片里", (_swap(SlotMiddle, "place_of", _old_place("取消以后")),)), ("b 卡片里的地方名都不认了", (_swap(SlotMiddle, "place_of", lambda real: lambda self, text: self.inner.place_of(text)),)),
    ("b 换成整句以后，还认卡片里的地方", (_swap(SlotMiddle, "put", lambda real: lambda self, text: _keep_offered(real, self, text)),)),
    ("补二 按名字在不在卡片里，决定留不留卡片", (_swap(SlotMiddle, "put", _by_name),)), ("补二 不是放的整句，降成卡片里的简称", (_swap(SlotMiddle, "place_of", _as_short("停着换")),)), ("补二 取消以后那条路没改", (_swap(SlotMiddle, "place_of", _as_short("取消以后")),)), ("补二 先查卡片里的名字，再当整句", (_swap(SlotMiddle, "place_of", _card_first),)),
    ("c 不给 atoms，构造时不报错", (_swap(P, "__init__", _no_need),)), ("c 自己知道会做什么的，也非要 atoms", (_swap(P, "__init__", _always_need),)), ("c 不认识的话也许换", (_swap(P, "_cannot", _any_word),)),
    ("d 里面自己停住时发的不算", (_swap(H, "sent", _hold_free),)), ("d 做别的整句报做完，不算松过手", (_swap(H, "observe", _done_stays),)), ("d 没合过就报放好，不算松过手", (_swap(H, "observe", _done_place_stays),)),
    ("d 手里有东西又接别的整句，张爪不算", (_swap(H, "sent", _sent(lambda self, was, carry, g: was if g < 0 and full(was) and not put(self) and self.text != self.pick else None)),)), ("d 手里有东西又去拿，张爪不算", (_swap(H, "sent", _sent(lambda self, was, carry, g: was if g < 0 and full(was) and self.text == self.pick else None)),)),
    ("d 拿的中途又张又合，也算松过手", (_swap(H, "sent", _sent(lambda self, was, carry, g: "loose" if g < 0 and full(was) and self.text == self.pick else None)),)),
    ("d 没拿就放，没合过爪张着也算松过手", (_swap(H, "sent", _sent(lambda self, was, carry, g: "loose" if g < 0 and put(self) else None)),)), ("d 没拿就放，合了爪还算空着", (_swap(H, "sent", _sent(lambda self, was, carry, g: was if g > 0 and put(self) else None)),)),
    ("d 松过手以后再放，合爪就算没抓到", (_swap(H, "sent", _sent(lambda self, was, carry, g: "maybe" if g > 0 and put(self) and was == "loose" else None)),)),
    ("d 做别的整句，合过爪还报空着", (_swap(H, "sent", _sent(lambda self, was, carry, g: "empty" if self.hand == "unknown" else None)),)), ("d 不知道，冲掉了抓到以后、松过手", (_swap(H, "sent", _sent(lambda self, was, carry, g: "unknown" if g > 0 and not put(self) and self.text != self.pick else None)),)),
    ("d 不知道以后，去拿一开始就变回空着", (_swap(H, "_begin", _then(lambda self: setattr(self, "hand", "empty" if self.hand == "unknown" else self.hand))),)), ("d 不知道，取消就锁", (_swap(P, "_cancel", lambda real: _unknown(real, "maybe")),)), ("d 不知道，不许换", (_swap(P, "_cannot", lambda real: _unknown(real, "maybe")),)),
    ("e idle 边走边看那条活的队列", (lambda: mock.patch.object(P, "idle", property(_live_idle)),)), ("e 取话分两下，中间来的丢了", (_swap(P, "_boundary", _leaky),)), ("e 拿着锁跑策略", (_swap(P, "act", _lock_all),)), ("e 停收下以后，先把剩的动作发完", (_swap(P, "_boundary", _slip_by),)),
    ("f 连说两次换，算前一句", (_static(_first_wins),)), ("f 前一句换不写进 voided", (_static(_no_twice),)), ("f 没停时被盖掉的不写", (_swap(P, "_refuse", _quiet_refuse),)),
)


def _keep_dropped(real, self):
    was = getattr(self, "dropped", False)
    real(self)
    self.dropped = was


def _keep_offered(real, self, text):
    options = self.offered if self.plan is None else self.plan.options
    real(self, text)
    if self.plan is None:
        self.offered = options


def caught(job):
    """弄错第 i 种 → {哪条检查: (问题几个, 第一个)}。"""
    i, root = job
    out = {}
    with _all(*FAULTS[i][1]):
        syn.plain.cache_clear()
        for name, f in CHECKS:
            try:
                bad = f(root)
            except Exception as e:                                  # 弄错以后跑到报错，也是查出来了
                bad = [f"报错 {type(e).__name__}：{e}"]
            if bad:
                out[name] = (len(bad), str(bad[0])[:200])
    syn.plain.cache_clear()
    return out


def run_check(job):
    """真代码：跑全的那份。"""
    name, root = job
    f = dict(CHECKS)[name]
    return name, f(root, False) if name in ("重复取消", "换的接线和核法") else f(root, 600) if name == "手的状态，随机" else f(root)


SAY = {"重复取消": "拿着碗取消以后第 1～9 步，每一步再取消、连着取消、停了再取消，全稳和第 1～10 步各有一步不稳，两个时刻：位姿、清单、那 10 步都不重来，不稳照样报、照样锁；查完以后再取消；接上新活、说了被拒的话、停着换成了以后再取消；锁住的、空着的；四种执行器",
       "放到哪儿": "卡片里“盘子”填成别的整句：停着换、停着等时换、取消以后说，都拒绝，手上的活和没说过一样；本来能换的照旧；卡片换成整句以后不再认地方名；没停时照旧",
       "整句撞上地方名": "同名同值、同名不同值、不是放的整句撞名、“拿起”那句撞名、平常的简称、平常的整句，六种卡片都过真的核验 × 停着等时换、放的时候换、取消以后说：当下真下的是哪句、卡片留不留，马上取消时报的做完和没做，一路走到底没有多做，拒绝时什么都没变；没停时照卡片回答照旧",
       "会做的清单": "四种执行器，不给 atoms：Cerebel、HoldMiddle 构造时报错，另两种不用给；换成不认识的，回一句，仍然停着",
       "手的状态，逐格": f"{len(CASES)} 个场景、{sum(len(p) for *_, p in CASES)} 个时刻，明说和照卡片，各试停、换成放盘子、换成开炉子、取消、取消以后再说放盘子",
       "手的状态，随机": "600 个随机剧本，每一步都和照规矩另写的一份推算相同，五种状态都走到",
       "别的线程": "一条线程连说 4,000 句，另一条同时只问、同时又问又取，各一遍：不报错，不丢，不重，次序不乱；策略正在算的时候按得进去，那一步照发、下一步停住，几句一起来取消优先；两个真的运行循环，另一条线程随时按停、按继续各 12 次再取消，每次都报到，停收下以后没有新动作越过去",
       "连说两次换": "先后两步、同一步、夹着继续、三次；后一句换不成不退回前一句；后来又停、又取消；没停时同一步说两句",
       "换的接线和核法": "假场景里走一遍真的接线：两种说法、三个去向、奇偶编号都对；拒绝、停着时掉了、新去向没放成、炉子没开成、没张过爪就报放好五条分支都走到、都核得对；记录故意改坏 21 处，每处都由该查它的那一样查出"}


def items(tmp, jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    root = str(Path(tmp) / "sys")
    Path(root).mkdir()
    es.teach(Path(root))
    with Pool(jobs or min(14, os.cpu_count()), initializer=syn._threads) as pool:
        a, b = pool.imap_unordered(run_check, [(c, root) for c, _ in CHECKS], chunksize=1), pool.imap(caught, [(i, root) for i in range(len(FAULTS))], chunksize=1)
        checks, faults = dict(a), list(b)
    out = [(name, not checks[name], f"{SAY[name]}。有问题的 {len(checks[name])} 个 {checks[name][:2] or ''}") for name, _ in CHECKS]
    missed = [FAULTS[i][0] for i, x in enumerate(faults) if not x]
    out.append(("补一、补二的每条规矩故意弄错一次，都查得出", not missed, f"{len(FAULTS)} 种，没查出的 {len(missed)} 种 {missed or ''}。各由哪条查出：" + "；".join(f"{FAULTS[i][0]} → {'、'.join(x) or '没有'}" for i, x in enumerate(faults))))
    return out


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(d)
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"补一、补二的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    assert st.HANDS == (pickwait.EMPTY, pickwait.MAYBE, pickwait.CAUGHT, pickwait.LOOSE, pickwait.UNKNOWN) and (st.WINDOW, st.REST, st.UP) == (pickwait.WINDOW, pickwait.REST, X.steps)
    main()
