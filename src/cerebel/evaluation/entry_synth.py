"""新入口 · 甲的合成检查和假批次（设计见 docs/gen2/new_entry.md 第 6 节第 1、6 条，和"接线要留意的"），不开仿真。

    python -m cerebel.evaluation.entry_synth
真的执行器、Pausable、运行循环和记录的写法；场景和策略是假的，沿用 stopgo_synth。
写法同 stopgo_synth：每条检查 → 问题列表（CHECKS），先在真代码上应当一个问题都没有；再把每条规矩故意弄错一次（FAULTS），同一批检查应当查得出。
剧本（不停的时候）：第 15 步第一次合爪，20 抓到，30 报拿稳，100 说柜顶，125 第一次张爪，129 报放好，189 停满、开始抬，209 退开，接着移位、开炉子。
fake_record(name, task)  清单里的一项 → 一个假记录：给 scripts/gen2_entry.py 从核对到报表走完整条管线用，同编号的两支到停满那一步为止逐位相同
"""
import copy
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.evaluation import adopt_synth as ad
from cerebel.evaluation import entry
from cerebel.evaluation import entry_design as ed
from cerebel.evaluation import entry_stats as es
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import refuse_synth as rf
from cerebel.evaluation import stopgo_b_design as bd
from cerebel.evaluation import stopgo_b_synth as sy
from cerebel.evaluation import stopgo_synth as syn
from cerebel.evaluation.adopt_synth import PLATE, TOP, X
from cerebel.evaluation.edge_synth import WITH, WITHOUT
from cerebel.evaluation.entry_flow import ENTRY
from cerebel.evaluation.pickwait_flow import FLOW
from cerebel.evaluation.redirect_design import SOURCES, TEXT
from cerebel.evaluation.stopgo_fix_synth import then as speak
from cerebel.evaluation.stopgo_synth import DROP, FIRE, GO, STAY, SWAP, _set, _swap
from cerebel.runtime import pause, pickwait
from cerebel.runtime.cards import CardStore, slot_form
from cerebel.runtime.pause import Pausable
from cerebel.runtime.pickwait import HoldMiddle, SlotMiddle

ALWAYS, NEVER, STOVE_AT = ENTRY["lift_off"], 10 ** 9, TEXT[1]
SHUT, CAUGHT, PICKED, ASKED, OPENED, PLACED, RESTED, AWAY = 15, 20, 30, 100, 125, 129, 189, 209
WAYS, SHORTS = ("明说", "照卡片"), {TEXT[1]: "炉子", TEXT[5]: "柜顶", TEXT[9]: "盘子"}
BOX, FRIDGE, ODD = "把碗放进抽屉", "冰箱", "rule-7"                   # 不是"放到哪儿"的整句；谁都不认识的；把地方填成别的指令的卡片


def script(**kw):
    kw.setdefault("opens", OPENED)
    return syn.script(**kw)


def flow(way, root, on=True, guard=True, place="柜顶", **kw):
    """一轮：拿起、说放哪儿、停满那一步说开炉子（照卡片的自己接）。on、guard：两个开关。"""
    whole = {v: k for k, v in SHORTS.items()}[place]
    kw.setdefault("sc", script())
    kw.setdefault("says", {0: [pd.PICK], ASKED: [whole]} if way == "明说" else {0: [WITH], ASKED: [place]})
    return syn.Run(way, kw.pop("says"), kw.pop("after", {"ready": FIRE} if way == "明说" else {}), root=root, lift=ALWAYS if on else X, guard=guard, more={BOX: lambda t: False}, **kw)


def say(bad, tag=""):
    return lambda cond, what: None if cond else bad.append(f"{tag}{what}")


def same_end(a, b):
    """两轮走完，命令、逐步的样子、里面每一项都相同（记的流水账不算）。"""
    return a.cmds.tobytes() == b.cmds.tobytes() and a.rows == b.rows and not [k for k in rf.changed(syn.slim(a), syn.slim(b)) if not k.endswith(".strict")]      # strict 是开关本身


# ======================================================================
# 规矩一
# ======================================================================
def leaves(root):
    """放完接开炉子：每步命令和现在采用的配置逐字节相同，只多报一次退开了；抬手那 20 步算在放好的那件里。三个去向，两种执行器。"""
    bad = []
    for way in WAYS:
        for place, k in (("炉子", 1), ("柜顶", 5), ("盘子", 9)):
            ok = say(bad, f"{way}，{place}：")
            sc = lambda k=k: base.Script(grip=lambda t: 1.0 if SHUT <= t < OPENED else -1.0, preds={k: base.late(120), 8: base.late(260)}, up=lambda t: 0.05 if t >= CAUGHT else 0.0)
            a, b = flow(way, root, on=False, guard=False, place=place, sc=sc()), flow(way, root, place=place, sc=sc())
            ok(a.cmds.tobytes() == b.cmds.tobytes() and np.array_equal(a.p, b.p) and a.calls == b.calls, "每步命令和现在的配置不同")
            clear = [(t, e) for t, e in b.events if e.kind == "clear"]
            ok(len(clear) == 1 and clear[0][0] == clear[0][1].step == AWAY and clear[0][1].instruction == TEXT[k] and clear[0][1].info == {"rise": b.inner.lifts[0]["rise"], "then": FIRE} and abs(clear[0][1].info["rise"] - 0.06) < 1e-9, f"退开了那件事 {clear}")
            keep = lambda x: [(t, e.kind, e.instruction, e.step) for t, e in x.events if e.kind != "clear"]
            ok(keep(a) == keep(b), f"别的事不一样：{keep(a)}，{keep(b)}")
            lift = [i for i, r in enumerate(b.rows) if r["lift"]]
            ok(lift == list(range(RESTED, AWAY)) and {r["stage"] for r in b.rows[RESTED:AWAY]} == {1} and {r["stage"] for r in a.rows[RESTED:AWAY]} == {2} and [{**r, "stage": 0} for r in a.rows] == [{**r, "stage": 0} for r in b.rows], "逐步的样子除了抬手那 20 步算在哪件里，还有不同")
            ok((b.inner.hand, b.inner.last_done) == (a.inner.hand, a.inner.last_done) and [s["noise"] for s in a.inner.samples] == [s["noise"] for s in b.inner.samples], "手的状态、随机流")
            ok((a.inner.start_checks[0]["step"], b.inner.start_checks[0]["step"]) == (RESTED, AWAY), "起始区域该在退开以后查")
    return bad


def alone(root):
    """没有下一句：卡片最后一件就是放、后面没人说话、碗本来就在那儿、从没合过爪，都退开；退开以后停在那里，取消不锁，过很久再说也不再抬。"""
    bad = []
    cases = {"明说，没人说话": ("明说", {}, {0: [pd.PICK], ASKED: [TOP]}, script()), "卡片最后一件就是放": ("照卡片", {}, {0: [WITHOUT], ASKED: ["柜顶"]}, script()), "从头到尾没张过爪": ("明说", {}, {0: [pd.PICK], ASKED: [TOP]}, script(opens=NEVER)),
             "没拿，碗本来就在": ("明说", {}, {0: [TOP]}, script(preds={5: lambda t: True}, grip=lambda t: -1.0))}
    for name, (way, after, says, sc) in cases.items():
        ok = say(bad, f"{name}：")
        x = flow(way, root, sc=sc, says=says, after=after, until=420)
        placed = next(e.step for _, e in x.events if e.kind == "done")
        s, c = placed + 60, next(((t, e) for t, e in x.events if e.kind == "clear"), None)
        ok(c is not None and c[0] == s + 20 and c[1].instruction == TOP and c[1].info["then"] is None, f"退开了 {c}")
        z = np.array(x.p)[:, 2]
        ok(abs(z[s + 20] - z[s] - 0.06) < 1e-9 and np.abs(z[s + 20:] - z[s + 20]).max() < 1e-9 and (x.cmds[s:, -1] == -1).all() and x.inner.hand == "empty" and x.inner.where()["phase"] == "none" and len(x.inner.lifts) == 1 and len(x.calls) == len([t for t in x.calls if t < placed]), "该停在抬高的地方，爪张着，不采样")
        n0, stop = x.inner.n, len(x.rows)
        x.mid.set_instruction(FIRE)                                 # 过了很久才说：照旧查起始区域、移位，不再抬第二次
        ok(x.mid.take_report() is None and x.inner.n == n0 + 1 and x.inner.where()["phase"] == "reposition" and x.inner.lifting is None, f"再说开炉子：{x.inner.where()}")
        syn.drive_on(x, 3)
        ok(len(x.inner.lifts) == 1 and x.rows[stop]["phase"] >= 0, "又抬了一次")
        y = flow(way, root, sc=sc, says=says, after=after, until=420)
        y.mid.cancel()
        syn.drive_on(y, 2)
        ok(not y.inner.locked and y.events[-1][1].info["finished"] == y.events[-1][1].info["undone"] == [], f"退开以后取消：锁 {y.inner.lock}，{y.events[-1][1].info}")
    # "接哪几句"里也写着开炉子：退开过了就不再抬第二次，不管是排着的还是很久以后才说的
    both = replace(X, always=True)
    for t in (150, AWAY - 1, AWAY + 1, 300):
        x = syn.Run("明说", {0: [pd.PICK], ASKED: [TOP], t: [FIRE]}, {}, root=root, lift=both, guard=True, sc=script(), until=t + 60)
        say(bad, f"“接哪几句”里也有开炉子，第 {t} 步说：")([e["step"] for e in x.inner.lifts] == [RESTED] and x.moved(max(t, AWAY)) and x.inner.text == FIRE, f"抬在 {x.inner.lifts}")
    return bad


def not_these(root):
    """不退开的：放超时、交还、取消、不是那三句的；"接哪几句"是空的、开关没开，照旧一句都不抬；开关没开，接别的话照旧不抬。"""
    bad = []
    late = script(preds={5: base.late(NEVER)})
    for name, x in {"放超时": flow("明说", root, sc=late, until=420), "放的路上取消": flow("明说", root, stops={110: [(DROP, None)]}), "停满以前取消": flow("明说", root, stops={150: [(DROP, None)]}), "没拿稳": flow("明说", root, sc=script(up=lambda t: 0.05 if 20 <= t < 27 else 0.0)),
                    "开炉子做完以后": flow("明说", root, says={0: [FIRE]}, after={}, sc=script(preds={8: base.late(20)}), until=160)}.items():
        say(bad, f"{name}：")(not x.inner.lifts and not x.seen("clear") and (name == "开炉子做完以后" or not x.seen("ready")), f"抬了 {x.inner.lifts}")
    none = replace(X, before=frozenset())
    ok = say(bad)
    for word in (FIRE, PLATE, pd.PICK, BOX):
        x = syn.Run("明说", {0: [pd.PICK], ASKED: [TOP]}, {"ready": word}, root=root, lift=none, sc=script(), more={BOX: lambda t: False}, regions={BOX: ad.LOW, PLATE: ad.LOW, TEXT[1]: ad.LOW})
        ok(not x.inner.lifts and not x.seen("clear") and x.moved(RESTED), f"“接哪几句”是空的，接“{word}”却抬了")
        if word != FIRE:
            x = syn.Run("明说", {0: [pd.PICK], ASKED: [TOP]}, {"ready": word}, root=root, lift=X, sc=script(), more={BOX: lambda t: False}, regions={BOX: ad.LOW, PLATE: ad.LOW, TEXT[1]: ad.LOW})
            ok(not x.inner.lifts and not x.seen("clear"), f"开关没开，接“{word}”却抬了")
            y = syn.Run("明说", {0: [pd.PICK], ASKED: [TOP]}, {"ready": word}, root=root, lift=ALWAYS, guard=True, sc=script(), more={BOX: lambda t: False}, regions={BOX: ad.LOW, PLATE: ad.LOW, TEXT[1]: ad.LOW})
            c, first = y.inner.start_checks[-1], next((i for i, r in enumerate(y.rows) if not r["own"] and r["phase"] >= 0), None)
            ok([e["step"] for e in y.inner.lifts] == [RESTED] and first == AWAY and (c["step"], c["instruction"]) == (AWAY, TEXT[1] if word == pd.PICK else word) and y.inner.n == 2, f"一律退开，接“{word}”：抬在 {y.inner.lifts}，第 {first} 步起移位")
            ok(abs(c["dist"] - np.linalg.norm(np.array(y.p[AWAY]) - np.array(ad.LOW["pos_mean"]))) < 1e-12, "起始区域没有用退开那一刻的位姿查")
    return bad


def stuck(root):
    """没退开：照旧停住、交还、锁住这一轮，写明排着的那句没做；停满、抬到最后才说的也一样；之后说什么都再交还一次。"""
    bad = []
    lid = (RESTED, lambda t: 0.03)
    for way in WAYS:
        for name, says, then in (("接开炉子", None, FIRE), ("没有下一句", {}, None)):
            if way == "照卡片" and then is None:
                kw = {"says": {0: [WITHOUT], ASKED: ["柜顶"]}}
            else:
                kw = {"after": {}} if then is None else {}
            ok, x = say(bad, f"{way}，{name}："), flow(way, root, lid=lid, until=260, **kw)
            h = [e for _, e in x.events if e.kind == "handback"]
            ok(len(h) == 1 and h[0].step == AWAY and h[0].info["why"] == "not_clear" and h[0].info.get("dropped") == then and abs(h[0].info["rise"] - 0.03) < 1e-9 and not x.seen("clear"), f"交还 {h}")
            ok(x.inner.locked and x.inner.lock["why"] == "not_clear" and x.inner.hand == "loose" and x.quiet_open(AWAY), "没锁住，或者手还在动")
            ok(way == "明说" and (h[0].instruction == TOP) or way == "照卡片", f"交还写的是哪句 {h[0].instruction}")
            r = speak(x, PLATE)
            ok(r is not None and r.kind == "handback" and r.info["why"] == "not_clear" and x.inner.n == 1, f"锁住以后再说：{r}")
    return bad


def quiet_open(self, a):
    """第 a 步之后：停在原地，爪张着，没有采样、移位。"""
    return all(r["hold"] == -1 or r["own"] for r in self.rows[a:]) and np.abs(np.array(self.p[a:]) - self.p[a]).max() < 1e-9 and not [t for t in self.calls if t >= a]


syn.Run.quiet_open = quiet_open


def talking(root, few=False):
    """停满（129～188）、抬手（189～208）的每一步说话：都先记着，退开以后才开始，算最后那句；n、随机流、起始区域都到那时才动。停满那一步（正要抬）也一样，不能当成松过手拒掉。"""
    bad = []
    for way in WAYS:
        for t in (PLACED, 150, 188, RESTED, 200, 207, AWAY) if few else range(PLACED, AWAY + 1):
            words = [BOX, PLATE] if t % 2 else [PLATE]              # 奇数步连说两句：算后一句
            says = {0: [pd.PICK if way == "明说" else WITH], ASKED: [TOP if way == "明说" else "柜顶"], t: words}
            x = flow(way, root, says=says, until=240, **({"after": {}} if way == "明说" and t < RESTED else {}))      # 停满以前就说了的，上层停满时不再说
            ok = say(bad, f"{way}，第 {t} 步说话：")
            late = t == AWAY                                        # 已经退开：马上开始。那一步排着的开炉子已经开始过
            begun = [(m["step"], m["text"]) for m in x.inner.marks if m["kind"] == "clear"]
            ok(not x.seen("refused") and [e["step"] for e in x.inner.lifts] == [RESTED] and x.inner.text == PLATE and begun == [(AWAY, TOP)], f"{x.seen('refused')}，抬在 {x.inner.lifts}，在做 {x.inner.text}")
            ok(x.inner.n == 2 + late * len(words) and {r["stage"] for r in x.rows[PLACED:AWAY]} == {1} and [c["step"] for c in x.inner.start_checks][-1:] == [AWAY], f"第几件 {x.inner.n}，起始区域在 {[c['step'] for c in x.inner.start_checks]}")
            c = next(e for _, e in x.events if e.kind == "clear")
            ok(c.info["then"] == (PLATE if not late else FIRE), f"退开时报接着做 {c.info['then']}")
            first = next((s for s in x.inner.samples if s["step"] > AWAY), None)
            ok(first is None or first["noise"] == es_fresh(7 + x.inner.n * pickwait.SEED_STEP), "随机流该在下一句开始时重设")
            if way == "照卡片":
                ok(x.ex.plan is None, "说了整句，卡片该不要了")
    return bad


@cache
def es_fresh(seed):
    return sy.fresh(seed)


def stops(root, few=False):
    """停满、抬手的每一步停 80 步、停 20 步再继续，取消，两种执行器：停住不动，继续以后退开的高度不变、步数重新给满；取消报的清单、锁。"""
    bad = []
    for way in WAYS:
        done = [TOP] if way == "明说" else [pd.PICK, TOP]
        for t in (133, 160, 188, RESTED, 190, 196, 208, AWAY) if few else range(PLACED, AWAY + 1):
            ok = say(bad, f"{way}，第 {t} 步")
            if t < AWAY:
                hold = 20 if t % 2 else 80
                x = flow(way, root, stops={t: [(STAY, None)], t + hold: [(GO, None)]}, until=250 + hold + 20)
                k = 0 if t < RESTED else t - RESTED                 # 已经抬了几步
                s, c = RESTED + (hold if t < RESTED else 0), [e for _, e in x.events if e.kind == "clear"]
                ok(len(c) == 1 and c[0].step == RESTED + hold + k + 20 and abs(c[0].info["rise"] - 0.06) < 1e-9 and [e["step"] for e in x.inner.lifts] == [s] and x.inner.lifts[0]["z"] == x.p[s][2], f"停 {hold} 步再继续：退开了 {[(e.step, e.info) for e in c]}，抬在 {x.inner.lifts}")
                ok((x.cmds[t:t + hold, -1] == 0).all() and not x.inner.locked and x.inner.n == 2 and x.inner.text == FIRE, f"停 {hold} 步：停住的命令，或者后面没接上")
                p = x.one("paused").info
                ok((p["phase"], p["hand"], p["doing"]) == ("rest" if t < RESTED else "lift", "loose", TOP), f"停下时报的 {p}")
            x = flow(way, root, stops={t: [(DROP, None)]}, until=t + 130)
            c = x.one("cancelled").info
            queued = t >= RESTED or way == "照卡片"                  # 明说的，停满那一步上层才说开炉子
            if t < AWAY:
                ok((c["finished"], c["undone"]) == (done, [FIRE] if queued else []) and (c["locked"], c["why"]) == (True, "not_clear"), f"取消：做完 {c['finished']}，没做 {c['undone']}，锁 {c['why']}")
                ok(x.inner.rest == 0 and x.inner.lifting is None and x.inner.leaving is False and x.inner.pending is None, "取消以后里面还留着停满、抬手或者排着的那句")
                ok(not x.seen("clear") and (x.cmds[t:, -1] == 0).all() and np.abs(np.array(x.p[t:]) - x.p[t]).max() < 1e-9 and len(x.inner.lifts) == (t >= RESTED), "取消以后该停在原地，不自己抬手")
            else:
                ok((c["finished"], c["undone"]) == (done if way == "照卡片" else [], [FIRE]) and not c["locked"], f"退开那一步取消：{c}")
            # 停着的时候松过手：换不了
            if t < AWAY and t % 7 == 0:
                x = flow(way, root, stops={t: [(STAY, None)], t + 20: [(SWAP, PLATE)]}, until=t + 25)
                ok([w for *_, w in x.seen("refused")] == ["in_bowl"], f"停着换：{x.seen('refused')}")
    return bad


# ======================================================================
# 规矩二
# ======================================================================
def cell_of(t):
    """第 t 步结清以后，手里是什么情况，照剧本。"""
    return ("空着" if t < SHUT else "没抓到" if t < CAUGHT else "等着，还没报拿稳" if t < PICKED else "等着" if t < ASKED else "放的路上" if t < OPENED else "松过手" if t < PLACED else "停满、抬手" if t < AWAY else "空着")


def due(cell, word, asking, shaky=False):
    """该怎么办，照设计第 3 节那张表另写的一份 → "照旧"、"接"、"再问"，或者拒绝的理由。"""
    place = word in SHORTS or asking is not None and word in SHORTS.values()
    if cell in ("空着", "停满、抬手"):
        return "照旧"
    if cell == "没抓到":
        return "hand_full"
    if cell == "松过手":
        return "in_bowl"
    if not place:
        return "再问" if asking and word == FRIDGE else "hand_full"
    return "hand_full" if cell == "等着，还没报拿稳" or shaky else "接"


WORDS = (PLATE, "盘子", FIRE, BOX, FRIDGE, WITH, WITHOUT, pd.PICK)
MOMENTS = (0, 8, 14, 15, 17, 19, 20, 25, 29, 30, 35, 70, 99, 101, 110, 124, 125, 127, 128, 140, 188, 195, 208, 209, 215)


def table(root, few=False):
    """规矩二那张表逐格：25 个时刻 × 8 种话 × 两种执行器。该拒的：只多一句回话，和没说过的一轮从头比到尾逐位相同；照旧的：和开关关着时说同一句逐位相同；该接的：和停着时换的结果一样。"""
    bad, seen = [], Counter()
    for way in WAYS:
        silent = flow(way, root, until=300)
        for t in (8, 17, 25, 35, 70, 110, 127, 140, 195, 215) if few else MOMENTS:
            for word in WORDS:
                if way == "明说" and word in ("盘子", FRIDGE, WITH, WITHOUT) and cell_of(t) in ("空着", "停满、抬手"):
                    continue                                        # 直接说给 HoldMiddle 的只有会做的整句；这些照旧由上层保证
                asking = None if way == "明说" else PICKED <= t < ASKED
                want, ok = due(cell_of(t), word, asking), say(bad, f"{way}，第 {t} 步（{cell_of(t)}）说“{word}”：")
                seen[want] += 1
                says = {0: [pd.PICK if way == "明说" else WITH], ASKED: [TOP if way == "明说" else "柜顶"]}
                if t < CAUGHT and want == "照旧":
                    says.pop(ASKED)                                 # 一开始就换了别的活：后面不再说，免得那一句又过一次这一关
                both = {**says, t: [*says.get(t, []), word]}
                x = flow(way, root, says=both, until=300)
                r = [e for _, e in x.events if e.kind == "refused" and e.step == t]
                if want in ("hand_full", "in_bowl"):
                    ok(len(r) == 1 and (r[0].info["why"], r[0].info["asked"], r[0].instruction) == (want, "instruct", word), f"该拒（{want}），报的 {[(e.step, e.kind, e.info) for _, e in x.events if e.step == t]}")
                    ok(same_end(x, silent), "拒了，可是和没说过的一轮不一样")
                    ok(same_end(flow(way, root, says=both, until=t), flow(way, root, says=says, until=t)), "拒了，可是当时就有东西变了")
                elif want == "再问":
                    q = [e for _, e in x.events if e.kind == "ask" and e.step == t]
                    ok(not r and len(q) == 1 + (t == PICKED) and q[-1].info["why"] == "not_in_list" and same_end(x, silent), f"该再问一次：{x.seen('ask', 'refused')}")
                elif want == "照旧":
                    y = flow(way, root, says=both, until=300, guard=False)
                    ok(same_end(x, y) and x.seen() == y.seen(), f"该照旧，和开关关着时不一样：{x.seen()}，{y.seen()}")
                else:
                    card, y = way == "照卡片" and word == "盘子", flow(way, root, says=both, until=t)
                    ok(not r and y.inner.text == PLATE and y.inner.where()["phase"] == "act", f"该接：{x.seen('refused')}，在做 {y.inner.where()}")
                    n0 = 1 if t < ASKED else 2                       # 之前下过几件；等着时先接了这句，第 100 步那句是换过去
                    marks = [m for m in x.inner.samples if m["step"] == t + 1]
                    ok(len(marks) == 1 and marks[0]["noise"] == es_fresh(7 + n0 * pickwait.SEED_STEP), "接了以后下一步就该采样，随机流照这一件的重设")
                    if way == "照卡片":
                        ok([w for s, w in y.ex.issued if s == t] == [PLATE] and (y.ex.plan is not None) == card and (y.ex.place == "盘子") == card and not y.ex.asking, f"卡片{'该接着做' if card else '该不要了'}：下过 {y.ex.issued}")
    bad += [f"没走到 {k}" for k in ("照旧", "接", "再问", "hand_full", "in_bowl") if not seen[k]]
    return bad


def steady(root):
    """拿稳才接：等着的时候一步不稳，最近 10 步里有它都不接，稳满 10 步再答就接；放的路上只看这一步。问着的还在问，卡片还是那张。"""
    bad = []
    for way in WAYS:
        first, late, word = (pd.PICK, TOP, TOP) if way == "明说" else (WITH, "柜顶", "柜顶")
        for d in (0, 1, 9, 10, 11):
            shake = 60
            x = flow(way, root, sc=script(up=lambda t: 0.05 if t >= 20 and t != shake else 0.0), says={0: [first], shake + d: [word], ASKED: [word] if d < 10 else []}, until=300)
            r = [e.info["why"] for _, e in x.events if e.kind == "refused"]
            ok = say(bad, f"{way}，第 {shake} 步抖了一下，过 {d} 步说放哪儿：")
            ok(r == (["hand_full"] if d < 10 else []) and not x.seen("handback") and any(m["kind"] == "done" and m["text"] == TOP for m in x.inner.marks), f"{r}，{x.seen('handback')}")
            begun = next((s["step"] for s in x.inner.samples if s["step"] > PICKED), 0) - 1
            ok(begun == (shake + d if d >= 10 else ASKED), f"第 {begun} 步才接下")
            if d < 10:                                              # 开关关着：整件交还
                y = flow(way, root, guard=False, on=False, sc=script(up=lambda t: 0.05 if t >= 20 and t != shake else 0.0), says={0: [first], shake + d: [word]}, until=120)
                ok([(e.step, e.info["why"], e.info["window"]) for _, e in y.events if e.kind == "handback"] == [(shake + d, "unsure", "last")], "开关关着，该照旧整件交还")
        short = PLATE if way == "明说" else "盘子"
        for d in (-1, 0, 1):                                        # 放的路上：这一步稳不稳
            x = flow(way, root, sc=script(up=lambda t: 0.05 if t >= 20 and t != 110 else 0.0), says={0: [first], ASKED: [late], 110 + d: [short]}, until=120)
            say(bad, f"{way}，放的路上第 110 步抖了一下，第 {110 + d} 步换盘子：")([w for *_, w in x.seen("refused")] == (["hand_full"] if d == 0 else []) and x.inner.text == (TOP if d == 0 else PLATE), f"{x.seen('refused')}，在做 {x.inner.text}")
    # 刚抓到 10 步里就回答，再等到报了拿稳再说
    x = flow("明说", root, says={0: [pd.PICK], 24: [TOP], 30: [TOP]}, until=300)
    say(bad, "抓到第 4 步就说，报拿稳那步再说：")(x.seen("refused") == [(24, "refused", "hand_full")] and x.inner.n == 2 and x.inner.start_checks[0]["step"] > 0 and not x.seen("handback"), f"{x.seen('refused', 'handback')}")
    return bad


def answers(root):
    """照卡片：问着时插了不该接的，被拒以后再答还接得上；说整句，只做这一句，卡片不留；放的路上说卡片里的地方，卡片接着做；卡片自己往下接的不过这一关。"""
    bad, ok_ = [], lambda bad, tag: say(bad, tag)
    for word in (FIRE, BOX, WITHOUT, FRIDGE, pd.PICK):
        x = flow("照卡片", root, says={0: [WITH], 50: [word], ASKED: ["盘子"]}, sc=script(preds={9: base.late(120), 5: base.late(NEVER)}), until=300)
        y = flow("照卡片", root, says={0: [WITH], ASKED: ["盘子"]}, sc=script(preds={9: base.late(120), 5: base.late(NEVER)}), until=300)
        ok_(bad, f"问着时插“{word}”，再答盘子：")(same_end(x, y) and [e.kind for _, e in x.events if e.kind != "stalled"][-1] == "done" and x.events[-1][1].instruction == WITH, f"{x.seen()}")
    preds = {5: base.late(NEVER), 9: base.late(150), 8: base.late(300)}
    cases = (("问着时说整句", 60, PLATE, False), ("问着时说地方", 60, "盘子", True), ("放的路上说整句", 110, PLATE, False), ("放的路上说地方", 110, "盘子", True))
    for name, t, word, keep in cases:
        says = {0: [WITH], **({ASKED: ["柜顶"]} if t > ASKED else {}), t: [word]}
        x = flow("照卡片", root, says=says, sc=script(preds=preds, opens=140), until=420)
        sw = flow("照卡片", root, says={0: [WITH], **({ASKED: ["柜顶"]} if t > ASKED else {})}, stops={t: [(STAY, None)], t + 20: [(SWAP, word)]}, sc=script(preds=preds, opens=140), until=440)
        ok = ok_(bad, f"{name}：")
        want = [PLATE, FIRE] if keep else [PLATE]
        ok([w for s, w in x.ex.issued if s >= t] == want == [w for s, w in sw.ex.issued if s >= t], f"下达 {x.ex.issued}，停着时换 {sw.ex.issued}")
        ok([m["text"] for m in x.inner.marks if m["kind"] == "done"] == want and x.ex.plan is None and not x.seen("refused") and len(x.seen("clear")) == 1, f"做完 {[m for m in x.inner.marks if m['kind'] == 'done']}")
        last = [(e.kind, e.instruction) for _, e in x.events if e.kind == "done"][-1]
        ok(last == ("done", WITH if keep else PLATE), f"最后报的 {last}")
        fin = next(e.info for _, e in x.events if e.kind == "done") if keep else None
        ok(fin is None or (fin["place"], fin["finished"]) == ("盘子", [PLATE, FIRE]), f"卡片做完时写的 {fin}")
    return bad


def cards(root):
    """卡片把地方填成别的指令：开关开着，装的时候就拒，手上的活不动；停着换、取消以后说也拒；硬塞进去的，回答时再拒一遍。关着和现在一样。"""
    bad = []
    with tempfile.TemporaryDirectory() as d:
        es_dir = Path(d)
        syn.es.teach(es_dir)
        CardStore(es_dir / "cards").save(slot_form(ODD, (pd.PICK, "拿起碗"), (pd.QUESTION, {"盘子": FIRE, "柜顶": TOP}), "放到你说的地方", [(BOX, "放进抽屉")], (STOVE_AT, "放到炉子")))
        go = lambda **kw: flow("照卡片", d, **kw)
        ok = say(bad)
        x = go(says={0: [ODD]}, until=30)
        r = [e for _, e in x.events if e.kind == "refused"]
        ok(len(r) == 1 and r[0].info["why"] == "bad_card" and "盘子" in r[0].info["text"] and x.inner.n == -1 and not x.ex.issued, f"一开始就说：{r}，{x.ex.issued}")
        x, y = go(says={0: [WITH], 8: [ODD]}, until=60), go(says={0: [WITH]}, until=60)
        ok([w for *_, w in x.seen("refused")] == ["bad_card"] and same_end(x, y), f"手上有活时说：{x.seen('refused')}")
        x = go(says={0: [FIRE]}, after={}, stops={5: [(STAY, None)], 25: [(SWAP, ODD)]}, until=40)
        ok([w for *_, w in x.seen("refused")] == ["bad_card"] and x.mid.mode == "paused", f"停着换：{x.seen('refused')}")
        x = go(says={0: [FIRE]}, after={}, stops={5: [(DROP, None)]}, until=10)
        r = speak(x, ODD)
        ok(r is not None and r.info["why"] == "bad_card" and x.mid.mode == "still", f"取消以后说：{r}")
        x = go(says={0: [ODD], 60: ["盘子"]}, guard=False, on=False, until=70)
        ok(not x.seen("refused") and x.inner.text == FIRE, "关着：该和现在一样，照卡片去开炉子")
        real = SlotMiddle._resolve                                  # 装的时候漏过去了：回答时再查一遍
        with mock.patch.object(SlotMiddle, "_resolve", lambda self, text: (setattr(self, "strict", False), real(self, text))[1]):
            x, y = go(says={0: [ODD], 60: ["盘子"], ASKED: ["柜顶"]}, until=200), go(says={0: [ODD], ASKED: ["柜顶"]}, until=200)
        ok(x.seen("refused") == [(60, "refused", "hand_full")] and same_end(x, y) and x.ex.place == "柜顶", f"回答时：{x.seen('refused')}")
    return bad


def overtime(root):
    """放超时：张过爪的不接；没张过、还拿稳的，可以再说放哪儿；没张过、没拿稳的不接。没拿起来的，说什么都不接。"""
    bad = []
    lim = {"pick": 300, "place": 50, "other": 300}
    for name, kw, want in (("张过爪", {"opens": 125}, "in_bowl"), ("没张过，还拿稳", {"opens": NEVER}, None), ("没张过，没拿稳", {"opens": NEVER, "up": lambda t: 0.05 if 20 <= t < 148 else 0.0}, "hand_full")):
        x = flow("明说", root, sc=script(preds={5: base.late(NEVER), 9: base.late(200)}, **kw), limits=lim, says={0: [pd.PICK], ASKED: [TOP], 160: [PLATE], 170: [FIRE]}, until=180)
        ok = say(bad, f"放超时，{name}：")
        ok(x.seen("handback") == [(150, "handback", "timeout")], f"{x.seen('handback')}")
        r = [(s, w) for s, _, w in x.seen("refused")]
        ok(r == ([(160, want), (170, want)] if want else [(170, "hand_full")]) and (x.inner.text == PLATE) == (want is None) and not x.moved(150), f"{r}，在做 {x.inner.text}")
        ok(want is None or x.quiet(150) and not x.inner.locked, "拒了以后手该不动，也不锁")
    x = flow("明说", root, sc=script(up=lambda t: 0.0), limits={**lim, "pick": 40}, says={0: [pd.PICK], 45: [PLATE], 50: [FIRE], 55: [pd.PICK]}, until=70)
    say(bad, "没拿起来：")(x.seen("handback") == [(40, "handback", "not_picked")] and [w for *_, w in x.seen("refused")] == ["hand_full"] * 3 and x.quiet(40), f"{x.seen()}")
    return bad


def switches(root):
    """两个开关默认关；关着时，和改之前的代码走得一样（另由 stopgo_synth、edge_synth、adopt_synth 照跑核）。只开一个，另一个照旧。"""
    bad = []
    ok = say(bad)
    x = syn.Run("照卡片", {0: [WITH], ASKED: ["柜顶"]}, {}, root=root, sc=script())
    ok(x.mid.guard is False and x.ex.strict is False and X.always is False and x.inner.leaving is False and [e["step"] for e in x.inner.lifts] == [RESTED] and not x.seen("clear"), "默认该都关着")
    for t, word in ((17, FIRE), (60, FIRE), (110, FIRE), (127, FIRE)):   # 关着：照做（这正是要治的毛病）
        x = flow("明说", root, guard=False, on=False, says={0: [pd.PICK], ASKED: [TOP], t: [word]}, until=t + 1)
        ok(x.inner.text == FIRE and not x.seen("refused"), f"关着，第 {t} 步说开炉子，该照旧马上换过去")
    x = flow("明说", root, guard=False, on=True, says={0: [pd.PICK], ASKED: [TOP], 110: [FIRE]}, until=112)
    ok(x.inner.text == FIRE, "只开一律退开：没停的时候该照旧不管手里有什么")
    x = flow("明说", root, guard=True, on=False, until=300)
    ok(not x.seen("clear") and not x.inner.lifts and x.seen("refused") == [(RESTED, "refused", "in_bowl")] and x.inner.n == 1, f"只开第二条：放好以后没有退开，手一直算松过手，照表什么都不接：{x.seen('refused')}")
    return bad


def babble(root, n=60):
    """随机乱说：一轮里随便什么时候说 12 句随便什么话。每句该拒该接，和照表另推的一样；把被拒的全删掉重来一遍，从头到尾逐位相同；手里有碗的时候，只有放那三句才张爪。"""
    bad, seen = [], Counter()
    for i in range(n):
        g, way = np.random.default_rng([20261230, i]), WAYS[i % 2]
        shake = {int(t) for t in g.integers(31, 200, 3)}
        sc = lambda: script(up=lambda t: 0.05 if t >= CAUGHT and t not in shake else 0.0, opens=int(150 + i % 60), preds={k: base.late(130 + 20 * (i % 5)) for k in SOURCES})
        words = [w for w in WORDS if way == "照卡片" or w in (PLATE, FIRE, BOX, pd.PICK, TOP)] + [TOP]
        says = {}
        for t in sorted(int(t) for t in g.integers(1, 330, 12)):
            says.setdefault(t, []).append(words[int(g.integers(len(words)))])
        says = {0: [pd.PICK if way == "明说" else WITH], **says}
        x = Watch(way, root, sc(), says)
        for t, word, h, asking, got in x.told:
            cell = ("停满、抬手" if h["queue"] else {"empty": "空着", "unknown": "空着", "maybe": "没抓到", "loose": "松过手"}.get(h["hand"]) or ("等着" if h["waiting"] and h["held"] else "等着，还没报拿稳" if h["waiting"] else "放的路上"))
            want = due(cell, word, asking, shaky=not h["firm"])
            why = got.info["why"] if got is not None and got.kind == "refused" and got.info.get("asked") == "instruct" else None
            seen[want] += 1
            if (want if want in ("hand_full", "in_bowl") else None) != why:
                bad.append(f"第 {i} 轮第 {t} 步（{cell}，{h}）说“{word}”：该{want}，{got}")
        again = {}
        for t, word, _, _, got in x.told:
            if not (got is not None and got.kind == "refused" and got.info.get("asked") == "instruct"):
                again.setdefault(t, []).append(word)
        y = Watch(way, root, sc(), again)
        if not (x.x.cmds.tobytes() == y.x.cmds.tobytes() and not rf.changed(syn.slim(x.x), syn.slim(y.x))):
            bad.append(f"第 {i} 轮：删掉被拒的 {len(x.told) - sum(map(len, again.values()))} 句重来，不一样")
        for r, c, was in zip(x.x.rows, x.x.cmds, [None, *x.x.rows]):
            if was is not None and was["hand"] == "caught" and c[-1] < 0 and r["instr"] not in (1, 2, 3):
                bad.append(f"第 {i} 轮：手里有碗，做第 {r['instr']} 号却张了爪")
    return bad + [f"没走到 {k}" for k in ("照旧", "接", "hand_full", "in_bowl") if n >= 60 and not seen[k]]


class Watch:
    """边走边说；每句说之前记下手里的情况（只读执行器的公开状态），说完记下回话。"""

    def __init__(self, way, root, sc, says, until=360):
        x = self.x = flow(way, root, sc=sc, says={}, after={}, until=0)
        self.told = []
        for t in range(until + 1):
            if t:
                syn.drive_on(x, 1)
            for word in says.get(t, ()):
                h, ex = x.inner, x.ex
                firm = len(h.ok) >= 10 and all(h.ok[-10:]) if h.waiting else h.held and h.secure(h.state)
                now = {"hand": h.hand, "queue": bool(h.rest or h.lifting is not None), "waiting": h.waiting, "held": h.held, "firm": bool(firm)}
                asking = None if way == "明说" else ex.asking if ex.plan is not None else None
                x.mid.set_instruction(word)
                self.told.append((t, word, now, asking, x.mid.take_report()))


# ======================================================================
# 实验的接线、核对和评分
# ======================================================================
@cache
def regions(high=False):
    r = {t: ad.LOW for t in ed.WIDE if t != pd.PICK}
    return r


def next_world(i, k, seed=0):
    """按编号编的剧本 → 假场景。都是轨迹的函数，两支到停满为止相同；抬过手没有，决定移位时碗掉不掉。"""
    g = np.random.default_rng([273, i, k, seed])
    f, never = int(g.integers(12, 40)), g.random() < 0.03
    place = f + 25 + int(g.integers(5, 60)) if g.random() < 0.96 else NEVER
    slip = g.random() < 0.05                                        # 报过拿稳、说放哪儿之前掉了
    grip = lambda t: -1.0 if never else 1.0 if f - 4 <= t < place + int(i % 9) - 3 else -1.0
    sc = base.Script(up=lambda t: 0.0 if t < f or slip and f + 14 <= t else 0.05, grip=grip, preds={k: lambda t: t >= place and not w.gone, 8: base.late(NEVER)})
    w = NextWorld(sc, lid=(place + 9 + 60, lambda t: 0.03) if g.random() < 0.02 else None)
    w.hit, w.drop = g.random() < 0.45, g.random() < 0.2
    w.brush = g.random() < 0.1
    return w


class NextWorld(sy.World):
    """hit：没抬就移位，手会碰到碗；drop：碰到了还会带下去；brush：抬手时蹭一下。"""
    hit = drop = brush = gone = False
    from_z, tick, touching = None, 0, False

    def step(self, cmd):
        before = self.p.copy()
        out = super().step(cmd)
        self.tick += 1
        side = np.linalg.norm(self.p[:2] - before[:2]) > 0.02 and cmd[6] == -1 and self.t > 60      # 横着走
        up = self.p[2] - before[2] > 0.005 and cmd[6] == -1 and self.t > 60
        if self.from_z is None and (side or up):
            self.from_z = before[2]
        low = self.from_z is not None and self.p[2] - self.from_z < 0.05
        self.touching = bool(side and low and self.hit or up and self.brush)
        if self.touching and side and self.drop:
            self.gone = True
        return out


class NextLog(sy.ChainLog):
    """手碰没碰碗照假场景说的记。"""

    def after_step(self, state, count):
        super().after_step(state, count)
        self.rows.setdefault("hit", []).append(self.world.touching)

    def record(self, meta):
        rec = super().record(meta)
        hit = rec.pop("hit")
        rec["contact_mask"][:, :2] = 0
        rec["contact_mask"][hit, 0] = 1
        return rec


def play(task, world=None, flags=None, clock=None):
    from cerebel.evaluation.stopgo_synth import Still
    w = world or next_world(task["episode"], task["target"])
    kit = base.kit_of(w)
    kit.policy = Still(w, kit.cfg.n_action_steps)
    kit.goals.update({t: t for t in ed.OTHERS.values()})
    w.more.update({t: lambda s: False for t in ed.OTHERS.values()})
    kit.regions = regions()
    log = NextLog(w)
    r = entry.run_next(w, kit, task, None, log, clock or entry.NextClock, flags or entry.FLAGS)
    return log.record(dict(task, **r))


def pair_of(i, k=ed.TOP, make=None, flags=None):
    T = {t["arm"]: t for t in ed.tasks("top") if t["episode"] == i} if k == ed.TOP else {}
    return {w: play(t, make() if make else None, flags) for w, t in T.items()}


def judged(R):
    X, bad = {}, []
    for w, r in R.items():
        X[w], _, x = es.check(r, regions(), sy.Fresh())
        bad += [f"{w} {y}" for y in x]
    return X, bad or (es.pair_check(R["old"], R["new"], X)[1] if len(R) == 2 else [])


def wiring(root, n=66):
    """实验的接线：随机剧本两支，走出来的和照剧情另推的每一步都一样，到停满逐位相同；11 句都轮到；滑掉的、没拿起、放超时、没退开都走到。"""
    bad, seen = [], Counter()
    for i in range(n):
        R = pair_of(i)
        X, b = judged(R)
        bad += [f"{i} 号：{x}" for x in b[:3]]
        if not b:
            rows = {w: es.row_of(R[w], X[w]) for w in R}
            seen.update([X["new"]["finish"], X["old"]["finish"], ("碰", rows["old"].get("touch")), ("丢", rows["old"].get("lost")), ed.SHORT[rows["new"]["then"]]])
            s = X["new"]["s"]
            if s is not None and X["new"]["b"] is not None:
                e = [np.flatnonzero(R[w]["phase"] >= 0) for w in ("old", "new")]
                if not (e[0][0] == s and e[1][0] == s + 20 and all(len(R[w]["phase"]) == v[-1] + 1 + ed.TAIL for w, v in zip(("old", "new"), e))):
                    bad.append(f"{i} 号：移位从哪步起、走完再走 10 步，不对")
    want = {*ed.SHORT.values(), "plan_complete", es.REFUSED, es.SHAKY, "handback:timeout", "handback:not_clear", ("碰", True), ("丢", True)}
    if n >= 66:
        bad += [f"没走到 {want - set(seen)}"] if want - set(seen) else []
    # 不用移位：手就在起始区域里
    near = {"pos_mean": [0.1, 0, 1.0], "rms_radius": 0.5, "quat_mean_xyzw": [0, 0, 0, 1]}
    with mock.patch(f"{__name__}.regions", lambda high=False: dict.fromkeys([t for t in ed.WIDE if t != pd.PICK], near)):
        R = pair_of(5, make=lambda: NextWorld(sy.script(opens=70, place=60)))
        X, b = judged(R)
        rows = {w: es.row_of(R[w], X[w]) for w in R}
        s = X["new"]["s"]
        say(bad, "不用移位：")(not b and (X["old"]["b"], X["new"]["b"]) == (s, s + 20) and [len(R[w]["phase"]) for w in ("old", "new")] == [s + 10, s + 30] and not any(r["moved"] or r["touch"] is not None for r in rows.values()) and all(r["fit"] and not r["lost"] for r in rows.values()), f"{b[:2]}，{rows}")
    return bad


def slipped(root):
    """第 5 节许可的那种例外，照 G 乙的 3 号：f = 53，63 报拿稳，说放哪儿时后 7 步没了。旧支交还，新支只拒，同一步结束；都不算适用。"""
    bad = []
    make = lambda: NextWorld(base.Script(up=lambda t: 0.03 + 1e-3 if 53 <= t < 67 else 0.0004 if t >= 67 else 0.0, grip=lambda t: 1.0 if t >= 40 else -1.0))
    R = pair_of(3, make=make)
    X, b = judged(R)
    ok = say(bad)
    ok(not b and [(X[w]["f"], X[w]["asked"], X[w]["firm"], X[w]["finish"], X[w]["steps"]) for w in ("old", "new")] == [(53, 73, False, es.SHAKY, 73), (53, 73, False, es.REFUSED, 73)], f"{b[:3]}，{[X[w]['finish'] for w in X]}")
    ok(all(not es.row_of(R[w], X[w])["fit"] for w in R) and R["new"]["meta"]["lock"] is None if "lock" in R["new"]["meta"] else True, "不该算适用")
    # 稳却被拒、不稳却接了：核对都要停下
    for name, flags in (("稳却被拒", lambda self, text: ("hand_full", "x") if self.hand.waiting else None), ("不稳却没拒", lambda self, text: None)):
        with mock.patch.object(Pausable, "_unfit", flags):
            R = pair_of(3, make=make if name == "不稳却没拒" else lambda: NextWorld(sy.script(opens=70, place=60)))
        ok(judged(R)[1], f"{name}，核对没有查出来")
    return bad


def spoiled(root):
    """记录故意改坏一处，每一种都查得出。"""
    bad, tiny = [], lambda v: np.nextafter(v, np.inf)
    R0 = pair_of(5, make=lambda: NextWorld(sy.script(opens=70, place=60)))
    X, b = judged(R0)
    s = X["new"]["s"]
    if b or s is None:
        return [f"没改坏的却报了 {b[:3]}"]

    def put(w, k, i, v):
        def f(R):
            R[w][k][i] = v(R[w][k][i]) if callable(v) else v
        return f
    ev = lambda w, kind, **kw: lambda R: next(y for y in R[w]["meta"]["events"] if y["kind"] == kind)["info"].update(kw)
    faults = {"停满以前的状态差一位": put("new", "state_obj_pos", (s, 1, 0), tiny), "停满以前的命令差一位": put("old", "action_cmd", (30, 0), tiny), "抬手的命令差一点": put("new", "action_cmd", (s + 4, 2), lambda v: v + 1e-6), "抬手时转了一下": put("new", "action_cmd", (s + 4, 4), 1e-3),
              "没验过就移位": put("new", "phase", s + 8, 1), "移位的命令差一点": put("old", "action_cmd", (s + 3, 0), lambda v: v + 1e-6), "停住的命令差一点": put("new", "action_cmd", (s - 9, 0), 1e-6), "抬手的步": put("new", "lift", s + 3, 0), "抬手算在哪件里": put("new", "stage", s + 3, 2), "手的状态": put("new", "hand", s + 20, 3),
              "在做哪句": put("old", "instr", -1, 0), "谓词": put("new", "pred5", 64, False), "计数": put("old", "count", 62, 0), "随机流": lambda R: R["new"]["meta"]["samples"][-1].update(noise="x"), "观测历史": lambda R: R["old"]["meta"]["samples"][2].update(hist="x"), "采样": put("new", "sampled", 44, True),
              "没报退开了": lambda R: R["new"]["meta"].update(events=[y for y in R["new"]["meta"]["events"] if y["kind"] != "clear"]), "退开时净升多少": ev("new", "clear", rise=0.07), "退开时接着做哪句": ev("new", "clear", then=None), "拒了一句": lambda R: R["new"]["meta"]["layer"].append({"kind": "refused", "step": s}),
              "起始区域查早了": lambda R: R["new"]["meta"]["start_checks"][0].update(step=s), "移位走完的步": lambda R: R["old"]["meta"].update(end=3), "怎么结束": lambda R: R["new"]["meta"].update(finish="watched"), "抬手的配置": lambda R: R["new"]["meta"]["lift_off"].pop("always"), "下一句说错": lambda R: R["old"]["meta"]["trace"][-1].update(text="x") if R["old"]["meta"]["trace"][-1]["what"] == "say" else R["old"]["meta"]["commands"][2].update(instruction="x"),
              "抬手的净升高": lambda R: R["new"]["meta"]["lifts"][0].update(rise=0.07), "最后一步丢了": lambda R: R["old"].update({y: v[:-1] for y, v in R["old"].items() if isinstance(v, np.ndarray) and len(v) in (len(R["old"]["pause"]), len(R["old"]["pause"]) + 1)}), "同编号不同种子": lambda R: R["old"]["meta"].update(seed=1)}
    for name, f in faults.items():
        R = copy.deepcopy(R0)
        f(R)
        bad += [] if sy.caught_by(lambda R=R: judged(R)[1]) else [f"改坏（{name}），没有查出来"]
    # 第 6 节第 3 条的比法
    w = lambda: sy.chain_world(t["target"], t["episode"])
    for t in bd.tasks("flow"):                                      # 第一个抬过手、退开了的
        old = sy.play(t, world=w())
        if old["meta"]["lifts"] and old["meta"]["finish"] == "plan_complete":
            break
    new = same_play(t, w())
    b = es.same_check(new, old)[1]
    if b:
        return bad + [f"接开炉子的比法，没改坏却报了 {b[:3]}"]
    up = int(np.flatnonzero(old["lift"])[0])
    for name, f in {"命令差一位": lambda r: r["action_cmd"].__setitem__((up + 30, 0), tiny(r["action_cmd"][up + 30, 0])), "别的步 stage 不同": lambda r: r["stage"].__setitem__(up + 25, 1), "手的状态": lambda r: r["hand"].__setitem__(up + 2, 0), "多报两次退开": lambda r: r["meta"]["events"].append(next(y for y in r["meta"]["events"] if y["kind"] == "clear")),
                    "随机流": lambda r: r["meta"]["samples"][-1].update(noise="x"), "起始区域离多远以外的项": lambda r: r["meta"]["start_checks"][0].update(outside=False), "少一步": lambda r: r.update(pause=r["pause"][:-1]), "最后的谓词": lambda r: r["meta"]["final"].update(stove=None), "报的事": lambda r: r["meta"]["events"][0].update(step=1)}.items():
        r = copy.deepcopy(new)
        f(r)
        bad += [] if sy.caught_by(lambda r=r: es.same_check(r, old)[1]) else [f"接开炉子的比法，改坏（{name}），没有查出来"]
    return bad


def same_play(task, w):
    """第 6 节第 3 条的接线（entry.run_same）在假场景里走一遍。"""
    kit, log = base.kit_of(w), sy.ChainLog(w)
    kit.policy, kit.regions = syn.Still(w, kit.cfg.n_action_steps), {**kit.regions, pd.STOVE: sy.REGION}
    return log.record(dict(task, **entry.run_same(w, kit, task, None, log)))


def same_flow(root, n=12):
    """第 6 节第 3 条在假场景里走一遍：新配置接开炉子，和现在的配置除了写死的那几样都相同。"""
    bad, went = [], 0
    for t in [t for t in bd.tasks("flow") if t["episode"] < n]:
        w = lambda t=t: sy.chain_world(t["target"], t["episode"])
        old = sy.play(t, world=w())
        if not old["meta"]["lifts"] or old["meta"]["finish"] == "handback:not_clear":
            continue
        went += 1
        bad += [f"{t['target']} 的 {t['episode']} 号：{x}" for x in es.same_check(same_play(t, w()), old)[1][:3]]
    return bad + ([f"只有 {went} 个抬过手"] if went < n else [])


def scoring(root):
    """数法和判据的手算例子、边界，十条预测的边界。"""
    bad = []
    ok = say(bad)

    def rows(touch=(0, 0), lost=(0, 0), fit=220, moved=220, each=None, stuck=(0, 0, 0), side_touch=0, side_lost=0, lift=0):
        out = []
        for a, w in enumerate(("old", "new")):
            for i in range(220):
                f = i < fit
                mv = f and i < moved and (each is None or ed.NEXT[i % 11] != ed.NEXT[0] or i // 11 < each)
                out.append(one(w, 5, i, f, mv, i < touch[a], i < lost[a], not (w == "new" and i < stuck[0]), w == "new" and i < lift))
        for n, k in enumerate((1, 9)):
            out += [one("new", k, i, True, True, i < side_touch, i < side_lost, not i < stuck[n + 1], False) for i in range(44)]
        return out

    def one(w, k, i, fit, mv, touch, lost, clear, lift):
        return {"arm": w, "target": k, "episode": i, "start": i % 50, "then": ed.NEXT[i % 11], "s": 189, "finish": "plan_complete", "asked": 40, "firm": True, "reached": True, "fit": fit, "lifted": w == "new", "clear": clear if w == "new" else None, "moved": mv, "end": 230, "kept": not lost, "lost": bool(lost and fit),
                "touch": bool(touch) if mv else None, "touch_steps": int(touch), "touch_lift": lift, "touch_tail": False, "stuck": False, "cut": False, "lost_tail": False, "drag": 0.02 if touch else 0.0 if mv else None, "fell": False if mv else None, "shift": 0.0}
    J = lambda **kw: es.report(rows(**kw))
    ok([J(touch=(60, n))["tests"]["touch"] for n in (0, 1, 2)] == [True, True, False], "判据 1：最多 1 个")
    ok([J(lost=(o, n))["tests"]["lost"] for o, n in ((5, 2), (5, 3), (1, 1), (1, 2), (0, 0), (0, 1))] == [True, False, True, False, True, False], "判据 2：最多 2 个，而且不比现在多")
    ok([J(moved=n)["evidence"]["enough"] for n in (176, 175)] == [True, False] and [J(each=n)["evidence"]["enough"] for n in (10, 9)] == [True, False], "证据够不够：176 对，每句 10 对")
    ok([J(stuck=v)["halt"] for v in ((11, 0, 0), (12, 0, 0), (0, 2, 0), (0, 3, 0), (0, 0, 3))] == [[], [5], [], [1], [9]], "没退开超过 5% 就停下来看，按每个去向实际抬了手的算")
    r = J(touch=(60, 1), lost=(4, 1), fit=200, moved=190)
    ok((r["top"]["old"]["fit"], r["top"]["old"]["moved"], r["top"]["old"]["touch"], r["top"]["old"]["lost"], r["top"]["old"]["still"], r["evidence"]["pairs"]) == (200, 190, 60, 4, 10, 190) and r["each"][ed.NEXT[0]]["old"]["n"] == 20, f"小计 {r['top']['old']}")
    # 丢碗算在全部适用的上，不移的、没退开的也算；碰碗只在走到移位的里算
    x = [dict(y, touch=None, moved=False, lost=True) if (y["arm"], y["target"], y["episode"]) == ("new", 5, 0) else y for y in rows(lost=(3, 0))]
    ok(es.report(x)["top"]["new"]["lost"] == 1 and es.report(x)["top"]["new"]["moved"] == 219, "没移位的丢了碗，也要算")
    P = lambda **kw: {a: d == "成立" for a, _, _, d in J(**kw)["predictions"]}
    ok([P(touch=(n, 0), fit=200, moved=200)["Claude 2"] for n in (59, 60, 100, 101)] == [False, True, True, False] and [P(touch=(n, 0), fit=200, moved=200)["Astra 2"] for n in (59, 60, 96, 97)] == [False, True, True, False], "第 2 条：占适用的百分之几，含两端")
    ok([P(touch=(60, n))["Claude 1"] for n in (0, 1)] == [True, False] and not P(touch=(60, 0), lost=(1, 2))["Claude 1"], "Claude 1")
    ok([P(lost=v)["Claude 3"] for v in ((3, 1), (13, 0), (2, 0), (14, 0), (5, 2))] == [True, True, False, False, False] and [P(lost=v)["Astra 4"] for v in ((3, 2), (12, 0), (2, 0), (13, 0), (5, 3), (3, 3))] == [True, True, False, False, False, False], "丢碗的两条")
    ok([P(stuck=v)["Claude 4"] for v in ((0, 0, 0), (0, 1, 0))] == [True, False] and [P(stuck=v)["Astra 5"] for v in ((0, 1, 0), (1, 1, 0))] == [True, False], "没退开的两条")
    ok([P(side_touch=v)["Claude 5"] for v in (0, 1)] == [True, False] and [P(side_lost=v)["Astra 5"] for v in (0, 1)] == [True, False], "炉子和盘子")
    ok([P(fit=n, moved=n)["Astra 1"] for n in (181, 182, 208, 209)] == [False, True, True, False] and [P(lift=n)["Astra 3"] for n in (4, 5)] == [False, True] and not P(touch=(60, 2), lift=9)["Astra 3"], "Astra 1、3")
    # 碰碗：左右指、手掌任意一个、任意一个子步；抬手那 20 步、再走的 10 步都另算
    R = pair_of(5, make=lambda: NextWorld(sy.script(opens=70, place=60)))
    X, _ = judged(R)
    s, e = X["new"]["s"], X["new"]["e"]
    for col, i, want in ((0, s + 20, "touch"), (1, e - 1, "touch"), (2, s + 25, "touch"), (0, s, "touch_lift"), (1, s + 19, "touch_lift"), (0, e, "touch_tail"), (0, s - 1, None), (3, s + 25, None)):
        r = dict(R["new"], contact_mask=R["new"]["contact_mask"] * 0)
        r["contact_mask"][i, col] = 1 << 24
        row = es.row_of(r, X["new"])
        ok({k for k in ("touch", "touch_lift", "touch_tail") if row[k]} == ({want} - {None}), f"第 {i - s + 1} 步、第 {col} 列碰了：{row}")
    for i, want in ((e - 1, (True, False)), (e, (False, True)), (s + 5, (False, False)), (s - 1, None)):      # 从第 i+1 步起谓词为假一步或到底
        r = dict(R["new"], pred5=R["new"]["pred5"].copy())
        r["pred5"][i:] = i == s + 5
        r["pred5"][i] = False
        row = es.row_of(r, X["new"])
        ok((row["lost"], row["lost_tail"]) == want if want else not row["fit"], f"第 {i - s + 1} 步起不在：{row}")
    return bad


CHECKS = (("退开：接开炉子", leaves), ("退开：没有下一句", alone), ("哪些不退开", not_these), ("没退开", stuck), ("停满、抬手时说话", talking), ("停满、抬手时停、取消", stops), ("规矩二逐格", table), ("拿稳才接", steady), ("照卡片回答", answers), ("卡片填错了地方", cards), ("放超时、没拿起来", overtime), ("两个开关", switches), ("随机乱说", babble),
          ("实验的接线", wiring), ("说放哪儿之前滑掉", slipped), ("接开炉子的比法", same_flow), ("记录改坏", spoiled), ("数法、判据、预测", scoring))


# ======================================================================
# 每条规矩故意弄错一次
# ======================================================================
def _only_next(real):
    """有下一句才抬。"""
    def rested(self):
        x = self.lift_off
        if self.rest == 1 and self.pending is None and x is not None and x.always:
            with mock.patch.object(self, "lift_off", None):
                return real(self)
        return real(self)
    return rested


def _swallow(real):
    """照卡片做的时候，退开了没有往上报。"""
    def observe(self, state):
        ev = real(self, state)
        return None if ev is not None and ev.kind == "clear" and self.plan is not None else ev
    return observe


def _silent(real):
    """退开了没有报。"""
    def lifted(self):
        ev = real(self)
        return None if ev is not None and ev.kind == "clear" else ev
    return lifted


def _keeps_last(real):
    """退开以后没有清掉"刚做完的那句"。"""
    def lifted(self):
        leaving, last = self.leaving, self.last_done
        if leaving and self.pending is None and self.lifting + 1 >= self.lift_off.steps:
            ev = real(self)
            self.last_done = last
            return ev
        return real(self)
    return lifted


def _checks_early(real):
    """起始区域用停满那一刻的位姿查。"""
    def check(self, text):
        out = real(self, text)
        if self.lifts and self.step == self.lifts[-1]["step"] + 20:
            out["dist"] = out["dist"] + 0.01
            out["step"] = self.lifts[-1]["step"]
        return out
    return check


def _first_wins(real):
    """停满、抬手时说了几句，算第一句。"""
    def say(self, text, mode="new"):
        keep = self.pending
        real(self, text, mode)
        if keep is not None and (self.rest or self.lifting is not None) and not self.locked:
            self.pending = keep
    return say


def _begins_now(real):
    """抬手的时候说的马上开始，不等退开。"""
    def say(self, text, mode="new"):
        if self.leaving:
            self.leaving, self.lifting, self.hold = False, None, None
        real(self, text, mode)
    return say


def _twice(real):
    """照卡片做、抬手时取消，放好的那句写了两遍。"""
    def work(self):
        out = real(self)
        return {**out, "finished": [*self.inner.work()["finished"], *out["finished"]]} if self.plan is not None and self.inner.leaving and self.finished else out
    return work


def _not_done(real):
    """抬手时放好的那句算没做。"""
    def work(self):
        out = real(self)
        return {"finished": [], "undone": out["finished"] + out["undone"]} if self.leaving else out
    return work


def _stays_loose(real):
    def lifted(self):
        ev = real(self)
        if ev is not None and ev.kind == "clear":
            self.hand = "loose"
        return ev
    return lifted


def _no_lock(real):
    def lifted(self):
        ev = real(self)
        if ev is not None and ev.kind == "handback":
            self.locked = False
        return ev
    return lifted


def _lift_after_drop(real):
    """取消以后接着抬。"""
    def cancel(self):
        keep = self.rest, self.lifting, self.leaving, self.hold
        real(self)
        if keep[2]:
            self.rest, self.lifting, self.leaving, self.hold = keep
    return cancel


def _unfit(change):
    """规矩二改一处：change(外面那层, 话, 原来的结果) → 新的结果。"""
    def make(real):
        return lambda self, text: change(self, text, real(self, text))
    return make


def _falsy(self, text, was):
    """在不在抬，用"抬了几步是不是 0"判：停满那一步说的下一句被当成松过手拒掉。"""
    h = self.hand
    return ("in_bowl", "x") if h is not None and h.lifting == 0 and not h.locked else was


def _by_instruct(real):
    """该接的不走换过去的那条路。"""
    def say(self, text, mode="new"):
        with mock.patch.object(self.ex, "put", lambda t: self.ex.set_instruction(t)):
            real(self, text, mode)
    return say


def _inside(real):
    """先进卡片那层再查：问着的状态已经清掉，拒了也回不去。"""
    def unfit(self, text):
        no = real(self, text)
        if no is not None and getattr(self.ex, "asking", False):
            self.ex.asking = False
        return no
    return unfit


def _own_too(real):
    """卡片自己往下接的也过这一关。"""
    def issue(self, text):
        if self.strict and self.inner.lifting is not None and self.inner.hand == "loose":
            self.issued.append([self.step, text])
            self._report = self._refuse(text, "in_bowl", "x")
            return
        real(self, text)
    return issue


def _touch_first(real):
    """碰碗只看移位的头一步。"""
    def touch(rec):
        out = real(rec)
        mv = np.flatnonzero(np.asarray(rec["phase"]) >= 0)
        hand = out["hand"].copy()
        hand[mv[1:]] = False
        return {**out, "hand": hand}
    return touch


def _row(change):
    def make(real):
        return lambda rec, x: change(real(rec, x), rec, x)
    return make


def _moved_only(real):
    """丢碗只在走到移位的里数。"""
    return lambda g: {**real(g), "lost": sum(r["lost"] for r in g if r["fit"] and r["moved"])}


def _const(name, v):
    return lambda: mock.patch.object(ed, name, v)


hold = lambda name, make: _swap(HoldMiddle, name, make)
guard = lambda f: _swap(Pausable, "_unfit", _unfit(f))
FAULTS = (                                                          # (弄错的规矩, 怎么弄错)
    ("一 有下一句才抬", (hold("_rested", _only_next),)), ("一 退开了没有报", (hold("_lifted", _silent),)), ("一 照卡片时退开了没有往上报", (_swap(SlotMiddle, "observe", _swallow),)), ("一 退开以后没清掉刚做完的那句", (hold("_lifted", _keeps_last),)), ("一 起始区域查早了", (hold("check_start", _checks_early),)),
    ("一 说了几句算第一句", (hold("set_instruction", _first_wins),)), ("一 抬手时说的马上开始", (hold("set_instruction", _begins_now),)), ("一 取消时放好的那句写两遍", (_swap(SlotMiddle, "work", _twice),)), ("一 取消时放好的那句算没做", (hold("work", _not_done),)), ("一 退开以后手还算松过手", (hold("_lifted", _stays_loose),)), ("一 没退开不锁", (hold("_lifted", _no_lock),)),
    ("一 取消以后接着抬", (hold("cancel", _lift_after_drop),)), ("一 默认就开着", (lambda: mock.patch.object(syn, "X", ALWAYS), lambda: mock.patch(f"{__name__}.X", ALWAYS))), ("一 抬到一半停过，步数接着数", (hold("relift", lambda real: lambda self: None),)),
    ("二 停满那一步说的被当成松过手", (guard(_falsy),)), ("二 没抓到也接", (guard(lambda s, t, w: None if s.hand.hand == "maybe" else w),)), ("二 松过手也接", (guard(lambda s, t, w: None if s.hand.hand == "loose" else w),)), ("二 拿着碗什么都接", (guard(lambda s, t, w: None if s.hand.hand == "caught" else w),)),
    ("二 停满、抬手时也拒", (guard(lambda s, t, w: ("in_bowl", "x") if s.hand.hand == "loose" and not s.hand.locked else w),)), ("二 不查稳不稳", (guard(lambda s, t, w: None if w is not None and w[1] == pause.RUN_SHAKY else w),)), ("二 等着时只看这一步稳不稳", (guard(lambda s, t, w: None if w is not None and w[1] == pause.RUN_SHAKY and s.hand.held and s.hand.secure(s.hand.state) else w),)),
    ("二 还没报拿稳就接", (guard(lambda s, t, w: None if w is not None and w[1] == pause.RUN_SHAKY and not s.hand.held else w),)), ("二 不认识的地方也当场拒", (guard(lambda s, t, w: ("hand_full", "x") if getattr(s.ex, "asking", False) and s.ex.stray(t) else w),)), ("二 该接的不走换过去的那条路", (_swap(Pausable, "set_instruction", _by_instruct),)),
    ("二 拒了以后不再问着", (_swap(Pausable, "_unfit", _inside),)), ("二 卡片自己往下接的也过这一关", (_swap(SlotMiddle, "_issue", _own_too),)), ("二 装卡片时不查地方", (_swap(SlotMiddle, "_resolve", lambda real: lambda self, t: self.store.resolve_slots(t, self.atoms)),)), ("二 默认就开着", (_swap(Pausable, "__init__", _set(guard=True)),)), ("二 不知道的也拦", (guard(lambda s, t, w: ("hand_full", "x") if s.hand.hand in ("unknown", "empty") and s.hand.n >= 0 else w),)),
    ("实验 说下一句晚一步", (_swap(entry.NextClock, "on_event", lambda real: lambda self, ev: entry.CONTINUE if ev.kind == "ready" else real(self, ev)),)), ("实验 只再走 9 步", (lambda: mock.patch.object(ed, "TAIL", 9),)), ("实验 拒了还接着走", (_swap(entry.NextClock, "on_event", lambda real: lambda self, ev: entry.CONTINUE if ev.kind == "refused" else real(self, ev)),)),
    ("数法 碰碗只看移位头一步", (lambda: mock.patch.object(es.rs, "touch", _touch_first(es.rs.touch)),)), ("数法 抬手时碰的也算", (_swap(es, "row_of", _row(lambda r, rec, x: dict(r, touch=r["touch"] or r["touch_lift"]) if r["fit"] and r["moved"] else r)),)), ("数法 丢碗看最后一步", (_swap(es, "row_of", _row(lambda r, rec, x: dict(r, lost=bool(not rec[f"pred{r['target']}"][-1])) if r["fit"] else r)),)), ("数法 丢碗只数走到移位的", (_swap(es, "tally", _moved_only),)),
    ("判据 碰碗许 2 个", (_const("MAX_TOUCH", 2),)), ("判据 丢碗许 3 个", (_const("MAX_LOST", 3),)), ("判据 每句 9 对就够", (_const("NEED_EACH", 9),)), ("判据 没退开许 6%", (_const("MAX_STUCK", 6),)))


@contextmanager
def _all(*patches):
    with patches[0]():
        if len(patches) == 1:
            yield
        else:
            with _all(*patches[1:]):
                yield


def caught(job):
    """弄错第 i 种 → {哪条检查: (问题几个, 第一个)}。"""
    i, root = job
    out = {}
    with _all(*FAULTS[i][1]):
        for name, f in CHECKS:
            try:
                bad = f(root, 22) if f is wiring else f(root, 8) if f is babble else f(root, 4) if f is same_flow else f(root, True) if f in (table, stops, talking) else f(root)      # 弄错的那些用精简的格子，真代码跑全的
            except Exception as e:                                  # 弄错以后跑到报错，也是查出来了
                bad = [f"报错 {type(e).__name__}：{e}"]
            if bad:
                out[name] = (len(bad), str(bad[0])[:300])
    return out


def run_check(job):
    name, root = job
    return name, dict(CHECKS)[name](root)


def items(tmp, jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    root = str(Path(tmp) / "sys")
    Path(root).mkdir(parents=True)
    syn.es.teach(Path(root))
    with Pool(jobs or min(14, os.cpu_count()), initializer=syn._threads) as pool:
        a, b = pool.imap_unordered(run_check, [(c, root) for c, _ in CHECKS], chunksize=1), pool.imap(caught, [(i, root) for i in range(len(FAULTS))], chunksize=1)
        checks, faults = dict(a), list(b)
    out = [(name, not checks[name], f"{(f.__doc__ or '').split(chr(10))[0].strip()}有问题的 {len(checks[name])} 个 {checks[name][:2] or ''}") for name, f in CHECKS]
    missed = [FAULTS[i][0] for i, x in enumerate(faults) if not x]
    out.append(("每条规矩故意弄错一次，都查得出", not missed, f"{len(FAULTS)} 种，没查出的 {len(missed)} 种 {missed or ''}。各由哪条查出：" + "；".join(f"{FAULTS[i][0]} → {'、'.join(x) or '没有'}" for i, x in enumerate(faults))))
    return out


# ======================================================================
# 假批次
# ======================================================================
def fake_record(name, task):
    """清单里的一项 → 一个假记录。"""
    if name == "same":
        return same_play(task, sy.chain_world(task["target"], task["episode"]))
    return play(task)


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(Path(d))
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"新入口甲的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    assert hs and FLOW["lift_off"] == X
    main()
