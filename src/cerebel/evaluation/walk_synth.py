"""边走边对（N）的合成检查和假记录（设计见 docs/gen2/walk.md 第 6 节第 9、10 条和登记），不开仿真。

    python -m cerebel.evaluation.walk_synth
真的 Walk、J 的 Align、Pausable、Cerebel、运行循环和记录的写法；世界、策略、剧本借 J 的 align_synth，都是假的。J 的旧记录也由它造。
Hand    手照账的那套数走，可以差一点：gain 总量乘几倍，stay 每步留着几成没走。路上会碰着柜子、酒架、炉子、别的东西，会把别的东西碰倒、有的又回来；目的地会被推开；手会被挡住
弄错    MUTANTS 把 walk.py 的源码改一处再跑，记的和跑的一致；DATA_FAULTS 是记录被改了；COUNT_FAULTS 是数法错了，手算的例子要看得出。每种写明该由哪一条抓住，跑到报错的不算
"""
import json
import os
import types
from collections import Counter
from fractions import Fraction
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_stats as st
from cerebel.evaluation import align_synth as asyn
from cerebel.evaluation import walk as wk
from cerebel.evaluation import walk_design as wd
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, NOW, STOP, THING

WALK, ps, OBJECTS, SITES = wd.WALK, asyn.ps, asyn.OBJECTS, asyn.SITES
RACK, TOP, STOVE = "wine_rack_1_main", "wooden_cabinet_1_cabinet_top", "flat_stove_1_button"
BODIES = [*ps.BODIES, RACK]                                         # 假世界原来没有酒架
FROM = {"git_dirty": False, "git_commit": wt.J_COMMIT}
main_ = asyn.main_


class Hand(asyn.World):
    """push：第几步 → 目的地这一步被推多少（米，x、y）。stuck：从第几步起 x 方向走不动。slick：要抓的滑，怎么都拿不起来。dash：第 20 步以前手往下得特别快。"""

    def __init__(self, k, gain=1.0, stay=0.6, push=None, stuck=None, slick=False, dash=False, plain=False):
        super().__init__(k, plain=plain)
        self.gain, self.stay, self.push, self.stuck, self.slick, self.dash = gain, stay, push, stuck, slick, dash

    def reset(self, init=None, seed=None, fixtures=None):
        self.brush, self.rub, self.tip, self.flash, self.edge, self.closed = [], [], None, None, False, False
        s = super().reset(init, seed, fixtures)
        r = np.random.default_rng([51, seed or 0])
        rest = [o for o in OBJECTS if o not in (self.job.thing, self.job.goal)]
        odd = lambda p: not self.plain and r.random() < p
        span = lambda: (a := int(r.integers(8, 60)), a + int(r.integers(1, 12)))
        self.brush = [(b, span()) for b in (TOP, RACK, STOVE, main_(rest[0]), "table") if odd(0.25)]      # 手臂碰着
        self.rub = [(b, span()) for b in (TOP, RACK, STOVE, main_(rest[0]), "table") if odd(0.25)]      # 手里的东西碰着
        a = int(r.integers(8, 110))
        self.tip = (rest[-1], a, a + int(r.integers(1, 12)), odd(0.6)) if odd(0.5) else None      # 哪样东西，从第几步到第几步歪出去，后来回不回来；结束得早的那支可能还没碰上
        self.edge = odd(0.5)                                        # 正好在合爪那一步、拿起来那一步碰一下酒架
        return s

    def step(self, cmd):
        v0, p0 = self.v.copy(), self.p.copy()
        where, low = self.pos[self.job.thing].copy(), self.pos[self.job.thing][2] - asyn.TABLE <= 0.03
        shut = cmd[6] > 0 and not self.closed
        self.closed = self.closed or shut
        super().step(cmd)
        if self.slick and self.lag is not None:
            self.lag, self.pos[self.job.thing] = None, where
        v = self.stay * v0 + (1 - self.stay) * 0.27 * self.gain * 0.05 * np.clip(cmd[:3], -1, 1)
        if self.stuck is not None and self.t >= self.stuck:
            v[0] = 0.0
        self.v, self.p = v, p0 + v
        if self.lag is not None:
            self.pos[self.job.thing] = self.p + self.lag
        if self.push is not None and not self.job.sites:
            self.pos[self.job.goal] = self.pos[self.job.goal] + [*self.push(self.t), 0.0]
        if self.tip:
            o, a, b, back = self.tip
            self.pos[o] = self.pos[o] + [0.03 * ((self.t == a) - (self.t == b and back)), 0, 0]
        self.flash = RACK if self.edge and (shut or low and self.pos[self.job.thing][2] - asyn.TABLE > 0.03) else None
        self.contacts = self.touch()
        return self._state()

    def shove(self, name, d):
        super().shove(name, d)
        if self.k == 2 and d.any() and self.seed % ad.STEP in (12, 212):      # 这一格多一个摆不成的：各格的分母不一样
            self.wall.add(name)

    def touch(self):
        near = lambda v: [b for b, (a, z) in v if a <= self.t < z]
        return super().touch() + [("robot0_link7", b) for b in [*near(self.brush), *([self.flash] if self.flash else [])]] + [(main_(self.job.thing), b) for b in near(self.rub) if self.lag is not None]


def ahead(dash, s):
    """第 s 步出命令那一刻，真的手比记录里的手（早 2 个小拍）多走了多少：平常半毫米；手下得特别快的那一步超过 2 毫米。"""
    return np.array([5e-4, -5e-4, -2.324e-3 if dash and s == 20 else 0.0])


class Log(asyn.Log):
    """控制器收到的目标照真的来：出命令那一刻真的手 + 0.05 × 命令（限在顶满以内）。"""

    def after(self, state, pred):
        super().after(state, pred)
        self.rows["goal_pos"][-1] = self.rows["state_eef_pos"][-2] + ahead(getattr(self.scene, "dash", False), len(self.rows["goal_pos"])) + 0.05 * np.clip(self.rows["action_cmd"][-1][:3], -1, 1)


def hand(k, e):
    """同一个编号，哪几支都用同一个世界：总量差 15%、快慢差一倍的都有；目的地有时被推开。"""
    push = (lambda t: (0.003 * (5 <= t < 15), 0.0)) if e % 5 == 2 else (lambda t: (0.0, 0.001 * (18 <= t < 40))) if e % 5 == 4 else None
    return Hand(k, gain=(1.0, 0.85, 1.15)[e % 3], stay=(0.6, 0.3, 0.8, 0.6)[e % 4], push=push, slick=e % 10 == 8, dash=(k, e) == (9, 4))


class Hasty(asyn.Route):
    """拿起来几步就松手，不管走到哪里。"""

    def predict_action(self, obs, generator=None):
        out = super().predict_action(obs, generator)
        z = float(obs["objects"][0, -1, OBJECTS.index(self.job.thing), 2])
        if z > asyn.TABLE + 0.04:
            out["action"][0, :, 6] = -1.0
        return out


class Fixed(asyn.Route):
    """爪子有毛病：一直不合，或者合上以后一直不松。"""

    def __init__(self, *a, never):
        super().__init__(*a)
        self.never = never

    def predict_action(self, obs, generator=None):
        out = super().predict_action(obs, generator)
        g = out["action"][0, :, 6]
        if self.never == "合":
            g[:] = -1.0
        elif float(obs["objects"][0, -1, OBJECTS.index(self.job.thing), 2]) > asyn.TABLE + 0.02:
            g[:] = 1.0
        return out


def route(k, e):
    return Hasty(k, 8) if e % 10 == 7 else Fixed(k, 8, never="合" if e % 20 == 5 else "松") if e % 10 == 5 else asyn.Route(k, 8)


def play(t, new=True, how=wk, world=None, policy=None):
    """清单里的一项 → 假记录。new：用这次的接线（边走边对、关着的）；不然是 J 那时的。how：接线的模块，弄错的时候换成改过的。"""
    k = t["instr"]
    with mock.patch.object(ps, "BODIES", BODIES):
        w = world or hand(k, t["episode"])
        scene = how.place(w, t, ps.GOALS[k])
        log, full = Log(scene), {}
        try:
            r, full = (how.run if new and t["way"] in (WALK, NOW) else al.run)(scene, asyn.kit_of(policy or route(k, t["episode"])), t, ps.TEXTS[k], ps.GOALS, t["start"], log=log)
        except al.NoPlace as x:
            return {"meta": json.loads(json.dumps(dict(t, **FROM, placed=x.told, nowhere=True), default=lambda v: v.item()))}
        rec = {**log.arrays({**t, **FROM, **{a: b for a, b in r.items() if a not in t}, "placed": scene.told}), **full}
    return dict(rec, meta=json.loads(str(rec["meta"])))


def back(t, rec):
    """假的回放：同一个世界再走一遍，走到粗查过线的那一步做完；每个小拍手在哪，照“记录里的手早 2 个小拍、控制器取最新的”摆，中间的随便填。"""
    n, again = max(s for s, *_ in wt.over_line(rec)), play(t)
    P, dash = again["state_eef_pos"], hand(t["instr"], t["episode"]).dash
    at, spot = [v for s in range(n) for v in (25 * s, 25 * s + 23)] + [25 * n], [v for s in range(n) for v in (P[s] + ahead(dash, s + 1), P[s + 1])] + [P[n]]
    path = np.stack([np.interp(np.arange(25 * n + 1), at, np.array(spot)[:, i]) for i in range(3)], 1)
    path[at] = spot
    return {**{k: again[k][:n + 1].copy() for k in wt.BACK}, "cmd": again["action_cmd"][:n].copy(), "goal": again["goal_pos"][:n].copy(), "hand": path}


@cache
def old(layout, way, k, e):
    """J 的旧记录，或者这次补的对准：都是 J 的接线。"""
    r = play(ad.task(layout, way, k, e), new=False)
    r["meta"]["batch"] = "here" if layout == HERE else "moved"
    return r


def partners(x):
    a, k, e = x["layout"], x["instr"], x["episode"]
    if x["way"] == WALK:
        return {"starts": [old(a, ALIGN, k, e)] + ([old(HERE, NOW, k, e)] if a == HERE else []), "now": old(HERE, NOW, k, e)}
    return ({"old": old(a, x["way"], k, e)} if x["batch"] in (wt.OFF, wt.AGAIN) else {}) | ({"now": old(HERE, NOW, k, e)} if x["way"] == ALIGN else {})


def audit(x, rec, **more):
    """一局照正式的核法核 → ({抓住的是哪几条}, 问题, 核了多少, 重算的账)。more：换掉哪个对照。粗查过了线的，回放三样都满足就不算（补充）。"""
    if rec["meta"].get("nowhere"):
        bad = wt.nowhere(rec, x, old(x["layout"], ALIGN, x["instr"], x["episode"]), asyn.table())
        return {r for r, _ in bad}, bad, Counter({"摆不成": 1}), None
    got = wt.check(rec, x, partners(x) | more, asyn.table())
    bad, n = got["bad"], got["n"]
    if not any(r == "长度" for r, _ in bad):
        d, many = wt.fed_check(rec, got["x"], asyn.VEC[ps.TEXTS[x["instr"]]], None, Config())
        bad, n = bad + d, n + Counter({"采样": many})
    if any(r == ROUGH for r, _ in bad) and "now" not in more and not wt.timing(rec, back(task_of(x), rec))[0]:
        bad, n = [z for z in bad if z[0] != ROUGH], n + Counter({"回放": 1})
    return {r for r, _ in bad}, bad, n, got["x"]


ROUGH = "控制器的目标粗查"
line = lambda batch, a, w, k, e: wt.one(batch, a, w, k, e)
walk_of = lambda a, k, e: line(wt.WALK, a, WALK, k, e)
task_of = lambda x: ad.task(x["layout"], x["way"], x["instr"], x["episode"])
IDS = tuple((a, k, e) for a, k in wt.CELLS for e in (0, 2, 3, 4, 8, 17, 21, 27, 205, 317))      # 17 摆不成，8 拿不起来，27、317 早早松手；200 以后的是这次补的


# ======================================================================
# 检查
# ======================================================================
def clean(job):
    """开着、关着、对准各跑一遍，照正式的核法核。→ (问题, 走到了哪些)。"""
    a, k, e = job
    bad, went = [], Counter()
    todo = [walk_of(a, k, e), line("align", a, ALIGN, k, e), line("again", a, ALIGN, k, e)] + ([line("off", HERE, NOW, k, e)] if a == HERE else [])
    for x in todo:
        rec = play(task_of(x))
        _, d, n, y = audit(x, rec)
        bad += [f"{x['path']}：{d[:2]}"] if d else []
        went.update({"摆不成": n["摆不成"], "粗查过了线、回放放过": n["回放"]})
        if x["way"] == WALK and y is not None:
            z = wt.arm(rec, st.facts(rec), y)
            went.update({"换过": y["changed"] is not None, "没换过": y["changed"] is None, "永久不加": y["over_at"] is not None, "顶满被截掉": bool(y["cut"].any()), "换的那一刻正好采样": bool(y["changed"] and y["changed"] % 8 == 0), "换的时候 S 还没到": bool(y["changed"]) and z["S1"] is None, "没加完就张爪": bool(y["over_at"]) and z["B2"] is None, "目的地被推过": len(y["D2"]) > 1 and bool(np.abs(y["D2"][1] - y["D2"][0]).max() > 0.002),
                         "换过方向": len(rec["meta"]["placed"]["tries"]) > 1, "做成": z["success"], "没做成": not z["success"], "碰倒又回来": z["ever"] and not z["bump"], "两段都碰着": bool(z["one"] and z["two"]), "手里的碰着": bool(z["held"])})
        went.update({"关着整局相同": x["batch"] == "off" and n["整局"], "对准停过": bool(x["way"] == ALIGN and n["挪手"])})
    return bad, went


def zeros(_=None):
    """两个偏差（开始的、拿起来那一刻的）都强制成 0，开着也和"现在"逐位相同。"""
    class Zero(wk.Walk):
        off_thing = off_goal = lambda self, state: np.zeros(2)
    how, bad = types.SimpleNamespace(place=wk.place, run=lambda *a, **kw: wk.run(*a, **kw, cls=Zero)), []
    for a, k in wt.CELLS:
        for e in (0, 3, 4):
            x, y = play(ad.task(a, WALK, k, e), how=how), play(ad.task(a, NOW, k, e), new=False)
            d = [c for c in y if c != "meta" and not wt.hs.same(x[c], y[c])] + [c for c in y["meta"] if c not in ("way", "file") and x["meta"][c] != y["meta"][c]]
            bad += [f"{a} #{k} {e} 号：{d[:4]}"] if d or x["walk_u"].any() else []
            bad += [f"{a} #{k} {e} 号：没有换过，看不出"] if y["meta"]["success"] and x["meta"]["walk"]["changed"] is None else []
    return bad


def reach(_=None):
    """手的总量差 15%、快慢差一倍：不看东西的假策略，挪了照现在做不成，边走边对都做成；S 和手真的多走的差不多。"""
    bad = []
    for a, k in wt.CELLS:
        for gain, stay in ((1.0, 0.6), (0.85, 0.6), (1.15, 0.6), (1.0, 0.3), (1.0, 0.8), (0.85, 0.8), (1.15, 0.3)):
            go = lambda w, a=a, k=k, gain=gain, stay=stay: play(ad.task(a, w, k, 3), new=w == WALK, world=Hand(k, gain, stay, plain=True), policy=asyn.Route(k, 8, noise=0.0, eye=0.0))
            x, y = go(WALK), go(NOW)
            bad += [] if x["meta"]["success"] and y["meta"]["success"] == (a == HERE) else [f"{a} #{k} 总量 {gain} 快慢 {stay}：边走边对 {x['meta']['success']}，现在 {y['meta']['success']}"]
            if (gain, stay, a) == (1.0, 0.6, THING):                # 手和账是同一套数：没合爪以前，手多走的就是 S
                n = next(i for i in range(len(y["held"])) if y["action_cmd"][i, 6] > 0)
                m = min(n, next(i for i in range(len(x["held"])) if x["action_cmd"][i, 6] > 0))
                gap = np.abs(x["state_eef_pos"][1: m + 1, :2] - y["state_eef_pos"][1: m + 1, :2] - x["walk_S"][:m]).max()
                bad += [] if gap < 1e-3 else [f"{a} #{k}：手多走的和 S 差 {1000 * gap:.2f} 毫米"]
    return bad


class Told:
    """照剧本发：爪子看剧本，x、y 由 way 给，别的是随机流取的小数。"""

    def __init__(self, world, way=lambda n: (0.0, 0.0)):
        self.w, self.way = world, way

    def predict_action(self, obs, generator=None):
        import torch
        a = 0.02 * torch.randn((1, 8, 7), generator=generator)
        a[0, :, -1] = torch.tensor([self.w.say_grip(self.w.x + i + 1) for i in range(8)])
        a[0, :, :2] = torch.tensor([self.way(self.w.x + i + 1) for i in range(8)], dtype=torch.float32)
        return {"action": a}


UP, SHUT, S_ = 0.05, asyn.SHUT, asyn.steps_
OPEN = lambda *at: S_((0, -1.0), (5, 1.0), *at)                     # 第 5 步合爪，以后照给的
EDGES = {                                                           # 名字：(高度，爪子，开度，x、y 发多少，该在第几步换，第几步起永久不加)
    "满 3 厘米不算": (S_((0, 0), (8, 0.03), (12, asyn.TINY(0.03, 1))), OPEN(), 0.02, None, 12, None), "没合爪就高了不算": (S_((0, 0), (3, UP)), SHUT, 0.02, None, 5, None), "开度正好 2 毫米": (S_((0, 0), (8, UP)), OPEN(), 0.002, None, 8, None), "开度差一点点不到 2 毫米": (S_((0, 0), (8, UP)), OPEN((30, -1.0)), asyn.TINY(0.002, 0), None, None, None),
    "没加完就张爪": (S_((0, 0), (8, UP)), OPEN((11, -1.0)), 0.02, None, 8, 11), "换完紧接着就张爪": (S_((0, 0), (8, UP)), OPEN((9, -1.0)), 0.02, None, 8, 9), "张了又合": (S_((0, 0), (8, UP)), OPEN((11, -1.0), (15, 1.0)), 0.02, None, 8, 11), "拿起来又掉": (S_((0, 0), (8, UP), (12, 0.0), (20, UP)), OPEN((60, -1.0)), 0.02, None, 8, 60),
    "换以前张过爪": (S_((0, 0), (20, UP)), OPEN((9, -1.0), (12, 1.0), (40, -1.0)), 0.02, None, 20, 40), "一直没拿起来": (S_((0, 0), (8, 0.02)), OPEN((30, -1.0)), 0.02, None, None, None), "策略的命令超过顶满": (S_((0, 0), (30, UP)), OPEN((50, -1.0)), 0.02, lambda n: (1.3, -1.2) if n % 3 else (-1.4, 0.2), 30, 50), "一直顶着满": (S_((0, 0), (30, UP)), OPEN((50, -1.0)), 0.02, lambda n: (0.97, -0.97), 30, 50)}


def script(what, layout=GOAL, e=1, push=None, how=wk, away=(0.0, 0.0)):
    """照剧本走一局 #9。away：要抓的一开始就离老地方多远。"""
    high, grip, wide, way, *_ = EDGES[what]

    class World(asyn.Script):
        def reset(self, *a, **kw):
            super().reset(*a, **kw)
            self.pos[self.job.thing] = self.pos[self.job.thing] + [*away, 0.0]
            return self._state()

        def step(self, cmd):
            super().step(cmd)
            if push is not None:
                self.pos[self.job.goal] = self.pos[self.job.goal] + [*push(self.x), 0.0]
            return self._state()
    w = World(high, grip, lambda n: wide)
    return play(ad.task(layout, WALK, 9, e), world=w, policy=Told(w, way or (lambda n: (0.0, 0.0))), how=how)


def edges(_=None):
    """边上的情形照剧本走，第几步换、第几步起不加是手算的；每一局再照正式的核法核。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    for what, (*_, L, over) in EDGES.items():
        r = script(what)
        m, a, B, S, w, raw, sent = r["meta"]["walk"], r["walk_a"], r["walk_B"], r["walk_S"], r["walk_w"], r["walk_raw"], r["walk_sent"]
        ok((m["changed"], m["over"]) == (L, over), f"{what}：第 {m['changed']} 步换、第 {m['over']} 步起不加，应为 {L}、{over}")
        ok(len(m["D2"]) == 1 + (L is not None) and np.abs(B - S - 1.5 * w).max() < 1e-12, f"{what}：D2 量了几次，或者 B = S + 1.5 w")
        ok(over is None or not a[over - 1:].any() and (sent[over - 1:] == raw[over - 1:]).all() and (S[-1] != S[over - 1]).any(), f"{what}：张爪以后还在加，或者 S 没有接着走完")
        x = dict(line(wt.WALK, GOAL, WALK, 9, 1))
        rules, d, *_ = audit(x, r, now=script_now(what), starts=[r])
        ok(rules == ({BIG, ROUGH} if "超过" in what else set()), f"{what}：{d[:2]}")      # 超过顶满的那几步，控制器自己又限了一遍，目标粗查也会报
    r = script("没加完就张爪")
    ok(np.hypot(*(np.array(r["meta"]["walk"]["D2"][1]) - r["walk_B"][-1])) > 0.005, "没加完就张爪：应当还欠着")
    r = script("没加完就张爪", away=(0.04, -0.03))
    z = wt.arm(r, st.facts(r), wt.replay(r, True))
    ok(z["B1"] is None and z["S1"] is None and 5 < z["short open"] and (r["walk_B"][8] != 0).any() and abs(np.hypot(*(r["walk_B"][8] - r["walk_B"][7])) - 0.0054) < 1e-12, "拿起来那一刻 B、S 都还没到：接着往新的凑，不从头来")
    r = script("一直顶着满")
    far = np.abs(r["walk_u"]) > 0.05
    ok((r["walk_a"][:, 0] <= 0.0301).all() and (r["walk_a"][:, 1] >= -0.0301).all() and far.any(), "一直顶着满：多发的只有剩下的那一点")
    r = script("策略的命令超过顶满")
    free = ~r["walk_u"].any(1)
    ok(free.any() and (r["walk_sent"][free] == r["walk_raw"][free]).all() and np.abs(r["walk_sent"][free, :2]).max() > 1.2 and np.abs(r["walk_sent"][~free, :2]).max() <= 1, "超过顶满：不欠的原样发，有欠的先限底")
    return bad


@cache
def script_now(what):
    """同一个剧本，原位·现在：只拿来比随机流、第一次的手。"""
    high, grip, wide, way, *_ = EDGES[what]
    w = asyn.Script(high, grip, lambda n: wide)
    return play(ad.task(HERE, NOW, 9, 1), new=False, world=w, policy=Told(w, way or (lambda n: (0.0, 0.0))))


def pushed(_=None):
    """换的那一刻落在一口里的哪一步都试到：目的地早就被推开、最近两帧没动的，和最近两帧正在动的，喂出来两帧的差都等于它真的动了多少；换以后减的是新量的。"""
    bad, seen = [], set()
    for L in range(8, 16):
        for name, push in (("早就推开", lambda t: (0.0291 * (t == 3), 0.0)), ("正在动", lambda t, L=L: (0.0, 0.001 * (abs(t - L) < 7)))):
            with mock.patch.dict(EDGES, {"推": (S_((0, 0), (L, UP)), OPEN((60, -1.0)), 0.02, None, L, 60)}):
                r = script("推", push=push)
            i, G = OBJECTS.index(ad.JOBS[9].goal), r["state_obj_pos"][:, OBJECTS.index(ad.JOBS[9].goal), :2]
            for y, fed in zip(r["meta"]["feeds"], r["fed_things"]):
                s = y["step"] - 1
                gap = np.abs((fed[1, i, :2] - fed[0, i, :2]) - (G[s] - G[max(s - 1, 0)])).max()
                bad += [f"{name}，第 {L} 步换，第 {s} 步以后采样：差 {1000 * gap:.4f} 毫米"] if gap > 1e-7 else []
                seen |= {(name, "换的那一刻正好采样")} if s == L else set()
            now, first = (np.array(v) for v in (r["meta"]["walk"]["D2"][1], r["meta"]["walk"]["D2"][0]))
            bad += [f"{name}：两次量的一样，看不出"] if np.abs(now - first).max() < 0.004 else []
            rules, d, *_ = audit(walk_of(GOAL, 9, 1), r, now=script_now("没加完就张爪"), starts=[r])
            bad += [f"{name}，第 {L} 步换：{d[:2]}"] if rules else []
    return bad + ([] if len(seen) == 2 else [f"没走到 {seen}"])


def blocked(_=None):
    """手被挡住：S 照样往前走，手真的没到；账和喂的照样对得上。"""
    bad = []
    for a, k in ((THING, 1), (GOAL, 9)):
        r = play(ad.task(a, WALK, k, 6), world=Hand(k, stuck=4))
        n = play(ad.task(HERE, NOW, k, 6), new=False, world=Hand(k, stuck=4))
        rules, d, _, y = audit(walk_of(a, k, 6), r, now=n, starts=[r])
        bad += [f"{a} #{k}：{d[:2]}"] if rules else []
        far = np.abs((r["state_eef_pos"][10, 0] - n["state_eef_pos"][10, 0]) - r["walk_S"][9, 0])
        bad += [f"{a} #{k}：没有挡住，看不出"] if far < 0.003 else []
    return bad


# ======================================================================
# 数法的手算例子
# ======================================================================
def toy(k=9, T=100, close=20, lift=30, leave=60, own=None, stops=(), arm_at=(), held_at=(), bend=(), wide=0.02, hand_at=(), thing_at=(), goal_at=()):
    """手写的一个记录。arm_at、held_at：[(刚体, 第几个环境步)]，手臂碰着、碗碰着（或者被手里的东西碰着）。bend：[(哪样东西, 从第几行, 到第几行, 挪几米, 歪几度)]。hand_at、thing_at、goal_at：[(第几行, (x, y) 米)]。"""
    j, i = ad.JOBS[k], OBJECTS.index(ad.JOBS[k].thing)
    P, O, Q, S = np.zeros((T + 1, 3)), np.zeros((T + 1, 4, 3)), np.tile([0, 0, 0, 1.0], (T + 1, 4, 1)), np.zeros((T + 1, 7, 3))
    s = np.arange(T + 1)
    O[:, i, 2] = np.where((s >= (lift or T + 1)) & (s < (leave or T + 1)), 0.05, 0.0)
    P[:, 2] = O[:, i, 2]
    for r, v in hand_at:
        P[r, :2] = v
    for r, v in thing_at:
        O[r, i, :2] = v
    for r, v in goal_at:
        (S[r, SITES.index(j.goal)] if j.sites else O[r, OBJECTS.index(j.goal)])[:2] = v
    for o, a, b, far, deg in bend:
        O[a: b + 1, OBJECTS.index(o), 0] += far
        Q[a: b + 1, OBJECTS.index(o)] = Rotation.from_euler("x", deg, degrees=True).as_quat()
    c, hold = np.zeros((T, 7)), np.zeros(T, int)
    c[:, 6] = -1.0
    c[(close or T + 1) - 1: (leave or T + 1) - 1, 6] = 1.0
    for a, n in stops:
        hold[a: a + n], c[a: a + n, 6] = np.arange(1, n + 1), 0
    names = ["robot0_link7", "gripper0_leftfinger", *dict.fromkeys(b for b, _ in arm_at)]
    hits = sorted((at - 1, 0, names.index(b)) for b, at in arm_at)
    other = ["gripper0_leftfinger", *dict.fromkeys(b for b, _ in held_at)]
    mask = np.zeros((T, len(other)), np.uint32)
    mask[:, 0] = 1
    for b, at in held_at:
        mask[at - 1, other.index(b)] = 1 << 7
    y = np.zeros(T, np.int8)
    if own:
        y[own - 1:] = 1
    y[hold > 0] = -1
    return {"action_cmd": c, "state_eef_pos": P, "state_obj_pos": O, "state_obj_quat": Q, "state_site_pos": S, "state_gripper_qpos": np.tile(np.array([0.5, -0.5]) * wide, (T + 1, 1)), "held": hold, "task": np.cumsum(hold == 0), "own": y, "contact_bodies": np.array(other), "contact_mask": mask, "cap_bodies": np.array(names),
            "cap_contact_step": np.array([h[0] for h in hits], int), "cap_contact_body": np.array([h[1:] for h in hits], np.int16).reshape(-1, 2), "meta": {"instr": k, "state_objects": list(OBJECTS), "state_sites": list(SITES), "moves": [], "placed": {"offset": [0.0, 0.0]}}}


arm_ = lambda x=None, **kw: (lambda r: wt.arm(r, st.facts(r), x))(toy(**kw))


def by_hand(_=None):
    """一支一份、账、区间、翻符号，都拿手算得出的例子对。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    B, C, W, P = ps.pd.BOWL, ps.pd.CHEESE, ps.pd.BOTTLE, ps.pd.PLATE
    # 两段接触：合爪第 20 步、拿起来第 30 步、张爪第 60 步。第一段是第 1～19 步，第二段是第 31～59 步
    one = lambda at, b=TOP, **kw: arm_(arm_at=[(b, at)], **kw)
    ok([one(n)["one"] for n in (1, 19, 20, 25)] == [["柜子"], ["柜子"], [], []], "第一段到合爪那一步以前为止")
    ok([one(n)["two"] for n in (30, 31, 59, 60)] == [[], ["柜子"], ["柜子"], []], "第二段从拿起来以后到张爪那一步以前")
    ok(one(95, leave=None)["two"] == ["柜子"] and one(95, close=None, lift=None, leave=None)["one"] == ["柜子"] and one(40, lift=None, leave=None)["two"] is None, "没张过爪、没合过爪的看到结束；没拿起来的没有第二段")
    ok(arm_(lift=30, leave=31)["empty"] and not arm_(lift=30, leave=32)["empty"], "刚拿起来下一步就张的，第二段是空的")
    ok(one(5, stops=((0, 10),))["one"] == ["柜子"] and one(45, stops=((40, 10),))["two"] == ["柜子"], "停着的时候碰着的也算")
    ok([one(5, b)["one"] for b in (RACK, STOVE, main_(C), main_(P), main_(B), "table", "mount0_base")] == [["酒架"], ["炉子"], ["别的东西"], [], [], [], []], "手臂碰着的分四样；要抓的、目的地、桌子、底座不算")
    held = lambda k, b, at=40: arm_(k=k, held_at=[(b, at)])["held"]
    ok([held(9, b) for b in (TOP, RACK, STOVE, main_(C), main_(P), "table")] == [["柜子"], ["酒架"], ["炉子"], ["别的东西"], ["目的地"], ["桌子"]] and held(9, TOP, 25) == [], "手里的碗碰着的六样")
    ok(held(1, STOVE) == ["炉子"] and held(1, main_(P)) == ["别的东西"], "#1 的目的地在炉子上，归炉子")
    ok(held(7, main_(C)) == ["目的地"] and held(7, TOP) == [] and held(2, main_(W)) == ["别的东西"] and "柜子" not in wt.BY_HELD[2] and wt.BY_HELD[7] == ("目的地",), "#2、#7 只有碰没碰碗")
    # 碰倒别的
    k_ = lambda *bend, k=9: wt.knocked(toy(k=k, bend=bend))
    ok([k_((C, 40, 100, 0.02, 0)), k_((C, 40, 60, 0.02, 0)), k_((C, 40, 100, 0.0199, 29.9)), k_((W, 40, 100, 0, 30.1)), k_((W, 40, 50, 0, 40)), k_()] == [(True, True), (False, True), (False, False), (True, True), (False, True), (False, False)], "末帧、途中；挪 2 厘米、歪 30 度")
    ok(k_((B, 40, 100, 0.5, 80), (P, 40, 100, 0.5, 80)) == (False, False) and k_((B, 40, 100, 0.5, 0), k=2) == (True, True), "要抓的、目的地不算")
    r = toy(bend=[(W, 40, 100, 0, 77)])
    ok(bool(st.facts(r)["bump"]) == wt.knocked(r)[0], "末帧和 J 的数法一样")
    # 和现在比三样：先结束的那一支，最后那一口也比到
    one_ = lambda n, odd=None: {"fed_hand": np.zeros((n, 2, 11), np.float32), "meta": {"samples": [{"task": 8 * i + 1, "noise": "x" if i == odd else i} for i in range(n)], "feeds": [{"proprio": "p"}]}}
    ok(wt.beside(one_(3), one_(5)) == ([], 3) and wt.beside(one_(3, 2), one_(5))[0] and wt.beside(one_(5), one_(3, 2))[0] and not wt.beside(one_(5, 3), one_(3))[0], "先结束的那一支，最后那一口也比到")
    # 五类、距离、第一次成立
    ok([arm_(**kw)["five"] for kw in ({"close": None, "lift": None, "leave": None}, {"lift": None, "leave": None}, {"leave": None}, {})] == list(wt.FIVE[1:]), "五类互相不重")
    x = arm_(own=70, stops=((0, 10),), hand_at=[(19, (0.003, 0.004)), (20, (9, 9))], thing_at=[(59, (0.03, 0.04))])
    ok((x["at"], round(x["reach"], 9), round(x["gap"], 9)) == (70, 5.0, 50.0), "第一次成立的环境步，停的也算；合爪、放手都取那条命令执行以前")
    ok(arm_(wide=0.0019)["narrow"] and not arm_()["narrow"], "开度不够")
    # 账：没有策略的命令，要凑 5 厘米：每步 5.4 毫米，第 10 步加完
    T = 60
    r = toy(T=T, close=25, lift=30, leave=45, goal_at=[(i, (0.0, 0.03)) for i in range(T + 1)])
    old_, raw = ad.JOBS[9].old, np.zeros((T, 7), np.float32)
    raw[:, 6] = r["action_cmd"][:, 6]
    r["state_obj_pos"][:, 0, :2] += np.array(old_[0]) + [0.03, 0.04]
    r["state_obj_pos"][:, 3, :2] += np.array(old_[1])
    r["walk_raw"] = raw
    y = wt.replay(r, True)
    push = [0.0054] * 9 + [0.05 - 9 * 0.0054]
    S = lambda n: sum(v * (1 - 0.6 ** (n - i)) for i, v in enumerate(push[:n]))      # 第 i + 1 步多发的，到第 n 步走了几成
    ok(all(abs(np.hypot(*y["S"][n - 1]) - S(n)) < 1e-12 for n in range(1, 30)) and abs(np.hypot(*y["B"][9]) - 0.05) < 1e-15 and (y["adding"][:30].sum(), y["full"][:30].sum()) == (10, 9), "账和手算的一样；用满的 9 步")
    z = wt.arm(r, st.facts(r), y)
    s1 = next(n for n in range(1, 30) if 0.05 - S(n) < 0.001)
    more, far = [0.0054] * 5 + [np.hypot(0.03, 0.01) - 5 * 0.0054], np.hypot(0.03, 0.01)      # 第二次：从 (30, 40) 毫米到 (0, 30)，第 6 步加完
    s2 = next(n for n in range(1, 30) if far - sum(v * (1 - 0.6 ** (n - i)) for i, v in enumerate(more[:n])) < 0.001)
    ok((z["changed"], z["over"], z["B1"], z["S1"], z["B2"], z["S2"]) == (30, 45, 10, s1, 6, s2) and abs(z["short close"] - 1000 * (0.05 - S(24))) < 1e-9 and abs(z["short open"] - 1000 * np.hypot(*(y["S"][43] - [0.0, 0.03]))) < 1e-9, f"B、S 第几步到，两次分开 {z['B1'], z['S1'], z['B2'], z['S2']}")
    none = wt.replay(r, False)
    ok(not none["u"].any() and not none["S"].any() and none["changed"] is None and len(none["D2"]) == 1, "关着的全是 0")
    # 区间：起点有的缺编号，和一次一次慢慢算的比；翻符号和一种一种列出来的比
    g = np.random.default_rng(4)
    cells = [(k, [(int(s), int(g.integers(-1, 2))) for s in range(50) for _ in range(8 - (g.random() < 0.3))]) for k in (1, 7, 9)]
    pick = wt.picks()[:300]
    slow = sorted(sum(Fraction(sum(v for s in p[wt.INSTR.index(k)] for t, v in c if t == s), sum(1 for s in p[wt.INSTR.index(k)] for t, _ in c if t == s)) for k, c in cells) / 3 for p in pick)
    fast, at = wt.spread(cells, pick), lambda p: (lambda x, i: slow[i] + (x - i) * (slow[min(i + 1, 299)] - slow[i]))(p * 299, int(p * 299))
    ok((fast["lo"], fast["hi"]) == tuple(100 * at(Fraction(*p)) for p in ((1, 40), (39, 40))) and fast["diff"] == 100 * sum(Fraction(sum(v for _, v in c), len(c)) for _, c in cells) / 3, "每次重抽分母重新数，格与格等权，两点插值是精确分数；第二维是 #1、#2、#7、#9")
    ok(wt.spread([(1, [(0, 1)])], pick)["empty"] > 50 and wt.spread([(1, [(0, 1)])], pick)["lo"] is None and wt.spread([(1, [])], pick) is None, "有的重抽一对都没抽到：没有区间")
    d = [(s, int(g.integers(-2, 3))) for s in range(9)]
    all_ = [abs(sum(v if n >> i & 1 else -v for i, (_, v) in enumerate(d))) for n in range(512)]
    ok(wt.flip(d) == Fraction(sum(v >= abs(sum(x for _, x in d)) for v in all_), 512) and wt.flip([(0, 1), (0, 1), (1, -1), (1, 1), (2, 1)]) == Fraction(2, 4) and wt.flip([(3, 0)]) == 1, "翻符号按起点整簇，和一种一种列出来的一样")
    return bad


def timing_by_hand(_=None):
    """粗查过了线的，回放三样都满足才放过：一样一样单独弄坏，都放不过。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    rec = play(task_of(walk_of(GOAL, 9, 4)))
    if [(s, j, round(d, 9)) for s, j, d in wt.over_line(rec)] != [(20, 2, -2.324)]:
        return ["过线的应当只有第 20 步"]
    good = back(task_of(walk_of(GOAL, 9, 4)), rec)
    ok(len(good["goal"]) == 20 and good["hand"].shape == (501, 3), "回放正好到那一步做完")
    d, told = wt.timing(rec, good)
    ok(d == [] and [(s, a, round(v, 6), round(m, 6), z) for s, a, v, m, z in told] == [(20, "z（竖直）", -2.324, -2.324, bool(rec["walk_a"][19].any()))], "三样都满足；差就是手最后 2 个小拍走的路")
    change = lambda key, at, by: dict(good, **{key: (lambda v: (v.__setitem__(at, by(v[at])), v)[1])(good[key].copy())})
    up = lambda v: np.nextafter(v, 9)
    kinds = lambda r, b: [x[0] for x in wt.timing(r, b)[0]]
    for i, key in enumerate(wt.BACK):
        at = (7, 1, 0) if good[key].ndim == 3 else (7, 0)
        ok(kinds(rec, change(key, at, up)) == (["a"]), f"回放的 {key} 差末位")
    ok(kinds(rec, change("cmd", (3, 6), lambda v: v + 0.5)) == ["a"], "回放的命令不同")
    aside = lambda v: v + 0.003
    off = dict(rec, goal_pos=change("goal", (11, 0), aside)["goal"].copy() if len(rec["goal_pos"]) == 20 else np.concatenate([change("goal", (11, 0), aside)["goal"], rec["goal_pos"][20:]]))
    ok([(s, j) for s, j, _ in wt.over_line(off)] == [(12, 0), (20, 2)] and kinds(off, change("goal", (11, 0), aside)) == ["b"], "目标真的偏了 3 毫米，不是时间差")
    ok(kinds(rec, change("hand", (25 * 12, 1), lambda v: v + 2e-12)) == ["b"] and kinds(rec, change("hand", (25 * 12, 1), lambda v: v + 1e-13)) == [], "目标和那一刻的手，差要不到 1e-9 毫米")
    ok(kinds(rec, change("hand", (25 * 7 - 2, 0), up)) == ["c"], "记录里的手，不是那时的手")
    one_ = good["hand"].copy()
    one_[25 * np.arange(1, 21) - 1], one_[25 * np.arange(1, 21) - 2] = good["hand"][25 * np.arange(1, 21) - 2], good["hand"][25 * np.arange(1, 21) - 3] + 1e-5
    ok(kinds(rec, dict(good, hand=one_)) == ["c"], "记录里的手只早 1 个小拍")
    ok(all(len(x) == 1 and "没有正好" in x[0] for x in (wt.timing(rec, {**good, "goal": good["goal"][:-1]})[0], wt.timing(rec, {**good, "hand": good["hand"][:-1]})[0], wt.timing(rec, {k: v for k, v in good.items() if k != "state_obj_quat"})[0])), "回放短了、缺了一样")
    calm = play(task_of(walk_of(GOAL, 9, 3)))
    ok(wt.over_line(calm) == [] and "没有正好" in wt.timing(calm, good)[0][0], "没有过线的，回放放不过什么")
    edge = {"goal_pos": np.array([[0.002, 0, 0], [np.nextafter(0.002, 0), 0, 0]]), "state_eef_pos": np.zeros((3, 3)), "action_cmd": np.zeros((2, 7))}
    ok(wt.over_line(edge) == [(1, 0, 2.0)], "正好 2 毫米算过线")
    return bad


BASE_ARM = {"success": True, "at": 60, "close": 20, "lift": 30, "leave": 60, "five": wt.FIVE[4], "kind": None, "fell": False, "reach": 5.0, "gap": 6.0, "bump": False, "ever": False, "pushed": None, "one": [], "two": [], "held": [], "empty": False, "narrow": False}
BASE_WALK = {"changed": 30, "over": 60, "B1": 10, "S1": 14, "B2": 9, "S2": 12, "short close": 0.1, "short open": 0.2, "adding": 20, "full": 10, "cut": 2}


def rows_of(change=lambda a, w, k, e: {}, many=400, G=lambda a, k, e: 1.0):
    """手写的 1,600 行：每一支都一样，照 change(场景, 做法, 指令, 编号) 改几项；给 None 就是摆不成。"""
    out = []
    for k in wt.INSTR:
        for e in range(many):
            arms, g = {}, {}
            for a in [HERE, *(b for b, kk in wt.CELLS if kk == k and b != HERE)]:
                for w in (WALK, ALIGN, NOW, STOP):
                    if w == STOP and (a != HERE or e >= wt.HALF) or w == NOW and a != HERE and e >= wt.HALF:
                        continue
                    c = change(a, w, k, e)
                    arms[f"{a}_{w}"] = None if c is None else {**BASE_ARM, **(BASE_WALK if w == WALK else {}), **c}
                g |= {} if a == HERE else {f"{a}_{w}": G(a, k, e) for w in (WALK, ALIGN) if arms[f"{a}_{w}"]}
            out.append({"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms, "G": g, "offset": {a: [0.0, -15.0 if e % 2 else -14.9] for a in (THING, GOAL)}})
    return out


def whole_report(_=None):
    """整张报表：四条的线正好碰着、分母、用不上的、配对的接触、酒瓶、预测，都拿手算得出的例子对。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    near = lambda a, b: a is not None and abs(float(a) - b) < 1e-9
    # 正好碰线：每个起点 20 个编号、丢一个，差正好 −5；每个起点 50 个、多碰倒一个，差正好 +2
    edge = lambda n, key, a, k, w: rows_of(lambda b, v, kk, e: {key: key == "bump"} if (b, v) == (a, w) and kk in k and e < 50 else {}, n)
    pick = wt.picks()
    five = wt.contrast(edge(1000, "success", THING, (1, 2, 7), WALK), wt.cells_of((THING,), WALK, ALIGN), pick)
    two = wt.contrast(edge(2500, "bump", HERE, wt.INSTR, WALK), wt.cells_of((HERE,), WALK, ALIGN), pick, "bump")
    ok((five["lo"], five["hi"], wt.passes(five, "一"), wt.passes(five, "二")) == (-5, -5, False, False) and (two["lo"], two["hi"], wt.passes(two, "四")) == (2, 2, False), "正好 −5、正好 +2：没过")
    tiny = Fraction(1, 10 ** 12)
    ok([wt.passes({"lo": Fraction(wt.LINE[i]) + d, "hi": Fraction(wt.LINE[i]) - d}, i) for i in wt.LINE for d in (tiny, 0, -tiny)] == [True, False, False] * 4 and not wt.passes({"lo": None, "hi": None}, "一"), "差一点点就过；碰线、没有区间都没过")
    ok([wt.passes({"lo": Fraction(v), "hi": Fraction(v)}, i) for i, v in (("一", -4), ("二", -4), ("三", -4), ("三", -2), ("四", 1), ("四", 3), ("一", -6), ("二", -6))] == [True, True, False, True, True, False, False, False], "四条各用各的线：−5、−5、−3、+2")
    # 分母：摆不成的两支都缺；只有做成那一支缺的也不进
    R = wt.report(rows_of(lambda a, w, k, e: None if (a, k) == (THING, 1) and e in (112, 145, 250) and w != NOW else {"success": w != WALK or e % 4 > 0} if (a, k) == (THING, 1) else {}))
    c = R["tests"]["一"]["each"]["thing #1"]
    ok((c["n"], c["a"], c["b"], c["lost"]) == (397, 298, 397, 99) and c["diff"] == Fraction(-100 * 99, 397) and R["tests"]["一"]["diff"] == Fraction(-100 * 99, 397 * 3), f"摆不成的不进分母，格与格等权 {c['n'], c['a']}")
    x = R["won"]["thing #1"]
    ok((x["asked"], x["lost"], x["对准 前半"]["n"], x["对准 后半"]["n"], x["now"]["n"]) == (400, 3, 198, 199, 200) and R["follow"]["thing #1 walk"]["five 摆不成"] == 3 and sum(R["follow"]["thing #1 walk"][f"five {y}"] for y in wt.FIVE) == 400, "前后两半、五类加起来是全部")
    ok(all(R["tests"][i]["each"][c]["n"] == 200 for i, c in (("挪放对现在", "goal #7"), ("原位对只停", "here #2"), ("J 2a", "goal #9"))), "对现在、对只停、照 J 的三条线，只用前 200 个")
    # 第四条九格；第三条对现在
    R = wt.report(rows_of(lambda a, w, k, e: {"bump": w == WALK and (a, k) == (GOAL, 9) and e < 90, "ever": w == WALK and (a, k) == (GOAL, 9) and e < 120, "success": not (w == WALK and a == HERE and e < 20)}))
    ok(near(R["tests"]["四"]["diff"], 22.5 / 9) and (R["follow"]["goal #9 walk"]["bump"], R["follow"]["goal #9 walk"]["ever"], R["follow"]["goal #9 walk"]["back"]) == (90, 120, 30) and near(R["tests"]["三"]["diff"], -5) and R["ok"] == {"一": True, "二": True, "三": False, "四": False}, f"四条各算各的 {R['ok']}")
    ok([y[0] for y in wt.reading(R)] == ["第三条没过", "第四条没过"] and wt.reading(wt.report(rows_of()))[0][0] == "四条都过", "照第 7 节怎么读")
    # 接触配对、第二段只在两支都拿起来的编号上
    def meet(a, w, k, e):
        if (a, k) != (THING, 2):
            return {}
        lift = None if (w, e) in ((WALK, 1), (ALIGN, 2), (WALK, 3), (ALIGN, 3)) else 30
        return {"one": ["柜子"] if e < (30 if w == WALK else 50) else ["酒架"] if w == WALK and e < 40 else [], "lift": lift, "two": None if lift is None else ["炉子"] if e < 10 and w == ALIGN else [], "held": None if lift is None else [], "success": e % 3 > 0}
    R = wt.report(rows_of(meet))
    a, b = R["road"]["thing #2"]["第一段"], R["road"]["thing #2"]["第二段"]
    ok(a["n"] == 400 and a["柜子"] == {"both": 30, "more": 0, "less": 20} and a["酒架"] == {"both": 0, "more": 10, "less": 0}, "第一段：都有的、多出来的、没有了的")
    ok((b["n"], b["只有边走边对拿起来过"], b["只有对准拿起来过"], b["都没拿起来过"], b["炉子"]) == (397, 1, 1, 1, {"both": 0, "more": 0, "less": 7}) and "桌子" not in R["road"]["thing #2"]["手里的"], f"第二段的分母；没有记的不写 0 {b['n'], b['炉子']}")
    w = R["bottle"]
    ok((w["往 −y 15 毫米以上"]["n"], w["其余的"]["n"], w["合起来"]["边走边对 先碰过"], w["合起来"]["对准 先碰过"], w["合起来"]["没有了的"], w["合起来"]["边走边对 碰过没做成"]) == (200, 200, 40, 50, 10, 14), "酒瓶：正好 15 毫米算进去；柜子、酒架碰过哪样都算")
    # 用了几步：只看做成的；逐对差只看两边都做成的
    R = wt.report(rows_of(lambda a, w, k, e: {"at": {WALK: 70, ALIGN: 120, NOW: 80}.get(w, 90) + e % 2, "success": not (w == WALK and e >= 100)}))["won"]["here #9"]
    ok(R["walk"]["steps"] == 70.5 and R["步 减对准"] == {"n": 100, "mid": -50.0} and R["步 减现在"] == {"n": 100, "mid": -10.0}, "用了几步")
    # 账的表、预测 5、预测的端点
    R = wt.report(rows_of(lambda a, w, k, e: {} if w != WALK else {"changed": None, "over": None, "B2": None, "S2": None, "short open": None} if e < 8 else {"over": None, "short open": None} if e < 20 else {"short open": 5.0 if e < 40 else 5.1 if e < 59 else 1.0}))
    x = R["ledger"]["goal #9"]
    ok((x["n"], x["changed"], x["over"], x["short open far"], x["B2 missed"], x["adding"], x["full"], x["cut"]) == (400, 392, 380, 19, 0, 8000, 4000, 800) and wt.share_far(R) == (95, 1900), "没换过、没张过爪的不进分母；严格大于 5 毫米")
    say = {a: d for a, *_, d in wt.predictions(R)}
    ok(say["Claude 5"] == "成立" and wt.within(Fraction(5), 0, 5) and not wt.within(Fraction(5) + tiny, 0, 5) and say["Claude 3"] == "不成立" and say["Astra 1"] == "不成立", "预测：正好 5% 算不超过；连着写的都对才算")
    none = {a: d for a, *_, d in wt.predictions(wt.report(rows_of(lambda a, w, k, e: {"changed": None, "over": None, "short open": None} if w == WALK else {}, G=lambda a, k, e: "有一局没张过爪")))}
    ok(none["Claude 5"] == none["Claude 6"] == none["Astra 6"] == wt.CANNOT, "一局都没有：不可判")
    try:
        wt.tame({"a": np.inf})
        bad.append("非有限数混过去了")
    except ValueError:
        pass
    return bad


def counting(_=None):
    """数法的手算例子：一支一份，整张报表。"""
    bad = by_hand() + timing_by_hand()
    with mock.patch.object(wt, "DRAWS", 200):                       # 整张报表的例子不靠重抽多少次，少抽一点
        return bad + whole_report()


# ======================================================================
# 跑的时候就弄错：把 walk.py 的源码改一处再跑
# ======================================================================
SOURCE = Path(wk.__file__).read_text()


def mutant(*pairs):
    s = SOURCE
    for a, b in pairs:
        if s.count(a) != 1:
            raise ValueError(f"源码里有 {s.count(a)} 处：{a}")
        s = s.replace(a, b)
    m = types.ModuleType("walk_mutant")
    exec(compile(s, "walk_mutant", "exec"), m.__dict__)
    return m


LEDGER, SENT, WHEN, FEED, REAL, PUT, SAMPLE, BESIDE, STOPPED, BIG = "命令和账", "送进环境的", "什么时候换、什么时候不加", "喂的五样", "真的历史、当前状态", "摆场景", "采样", "和现在比三样", "停", "策略原来的超过 ±1"
CHANGE, AWAY = "                self.changed = self.step\n", "            g[key][rows, :2] -= self.away[-1]\n"
RET, OWED = "return PolicyAction(np.concatenate([out, self.raw[2:].astype(np.float64)]))", "if self.over is not None or np.hypot(owe[0], owe[1]) <= wd.DONE:"
AFTER = "                self.aim = self.away[-1]\n"
MUTANTS = (                                                         # (弄错了什么, 改哪几处, 该抓住的那一条, 在哪些编号上试)
    ("把人为挪了多少告诉了它", (("        return state[\"obj_pos\"][self.thing, :2] - self.old[0]", "        return self.cheat"), ("        return tap.mid\n", "        tap.mid.cheat = np.array(scene.told[\"offset\"])\n        return tap.mid\n")), WHEN, "挪抓"), ("方向反了", (("        owe = self.aim - self.B\n", "        owe = -self.aim - self.B\n"),), LEDGER, None), ("账按想多发的记", (("d = wd.UNIT * self.a", "d = wd.UNIT * self.u"),), LEDGER, "截"), ("策略原来的被改过的盖掉了", ((RET, "self.raw[:2] = out\n        " + RET),), LEDGER, None),
    ("没多发的步 w 不衰减", (("            self.w = wd.KEEP * self.w + wd.GET * d\n", "            self.w = wd.KEEP * self.w + wd.GET * d if self.a.any() else self.w\n"),), LEDGER, None), ("换的时候清了 B", ((AFTER, AFTER + "                self.B = np.zeros(2)\n"),), LEDGER, None), ("换的时候清了 S", ((AFTER, AFTER + "                self.S = np.zeros(2)\n"),), LEDGER, None), ("换的时候清了 w", ((AFTER, AFTER + "                self.w = np.zeros(2)\n"),), LEDGER, "推着换"),
    ("手的两帧减了同一个 S", (("g[\"eef_pos\"][:2] -= s", "g[\"eef_pos\"][:2] -= self.S"),), FEED, None), ("目的地一帧减旧的、一帧减新的", ((AWAY, "            g[key][rows, :2] -= self.away[-1] if f is self.core.hist.frames[-1] or self.changed != self.step else self.away[0]\n"),), FEED, "推着换"), ("换了以后两帧还都减旧的", ((AWAY, AWAY.replace("[-1]", "[0]")),), FEED, "推着换"), ("目的地每步重新量，把真的位移抹掉了", ((AWAY, "            g[key][rows, :2] -= self.off_goal(f)\n"),), FEED, "推着换"),
    ("拿起来以后东西没有跟着减", (("                self.o = self.o + self.w\n", "                pass\n"),), FEED, None), ("换的那一步 o 多加了一次 w", ((AFTER, AFTER + "                self.o = self.o + self.w\n"),), FEED, "推着换"), ("目的地没有挪回去", ((AWAY, ""),), FEED, None), ("别的东西也减了", (("g[\"obj_pos\"][self.thing, :2] -= o", "g[\"obj_pos\"][:, :2] -= o"),), FEED, None), ("只减了参考点，同一件设施别的标记点没有减", ((AWAY, "            g[key][rows[:1], :2] -= self.away[-1]\n"),), FEED, "设施"),
    ("换早了", (("- self.z0 > ad.LIFT", "- self.z0 > 0.01"),), WHEN, None), ("换晚了一步", (("            elif self.lifted(state):\n", "            elif self.lifted(state) and self.__dict__.setdefault(\"wait\", self.step) < self.step:\n"),), WHEN, None), ("换了两次", ((CHANGE, "                self.changed = self.step\n                self.again = self.step + 3\n"), ("        self.marks.append((self.S, self.o))\n", "        if self.on and self.__dict__.get(\"again\") == self.step:\n            self.away.append(self.off_goal(state) + 0.001)\n            self.aim = self.away[-1]\n        self.marks.append((self.S, self.o))\n")), WHEN, None), ("开度不够也算拿起来", ((" and q[0] - q[1] >= ad.GRIP_MIN", ""),), WHEN, "开度差一点点不到 2 毫米"),
    ("张了爪还在加", ((OWED, "if np.hypot(owe[0], owe[1]) <= wd.DONE:"),), LEDGER, "没加完就张爪"), ("张了又合以后补旧账", ((OWED, "if self.over is not None and self.raw[6] < 0 or np.hypot(owe[0], owe[1]) <= wd.DONE:"),), LEDGER, "张了又合"), ("换完紧接着张爪的不算", (("self.over is None and self.raw[6] < 0:", "self.over is None and self.raw[6] < 0 and self.step > self.changed:"),), WHEN, "换完紧接着就张爪"), ("换以前张过爪也锁上", (("if self.changed is not None and self.over is None", "if self.grip > 0 and self.over is None"),), WHEN, "换以前张过爪"),
    ("超过顶满", (("        out = np.clip(base + u, -1, 1)\n", "        out = base + u\n"),), LEDGER, "截"), ("动了高度", ((RET, "self.raw[2:].astype(np.float64)".join(RET.split("self.raw[2:].astype(np.float64)")).replace("self.raw[2:].astype(np.float64)", "self.raw[2:].astype(np.float64) + np.eye(5)[0] * 1e-9")),), SENT, None), ("动了转动", ((RET, RET.replace("self.raw[2:].astype(np.float64)", "self.raw[2:].astype(np.float64) + np.eye(5)[2] * 1e-9")),), SENT, None), ("动了爪子", ((RET, RET.replace("self.raw[2:].astype(np.float64)", "self.raw[2:].astype(np.float64) * [1, 1, 1, 1, 0.999]")),), SENT, None),
    ("多采了一次", ((AFTER, AFTER + "                self.core.queue.clear()\n"),), SAMPLE, None), ("真的历史被改了", (("g = frame(f)", "g = f"),), REAL, None), ("叫模型以后真的历史被改了", (("        after = self.truth()\n", "        self.mid.core.hist.frames[-1] = dict(self.mid.core.hist.frames[-1], eef_pos=self.mid.core.hist.frames[-1][\"eef_pos\"] + 1e-9)\n        after = self.truth()\n"),), REAL, None), ("老地方拿错", (("[np.array(v, float) for v in old]", "[np.array(v, float) + 1e-4 for v in old]"),), WHEN, None),
    ("扩展的表串了行", (("wd.angles(k, a, task[\"episode\"])", "wd.angles(k, a, (task[\"episode\"] + 1) % 400)"),), PUT, "挪抓"), ("后 200 个方向拿 J 的短表循环顶上", (("wd.angles(k, a, task[\"episode\"])", "ad.angles(k, a, task[\"episode\"] % 200)"),), PUT, "后半"), ("送进环境的记成了策略原来的", (("\"walk_sent\": np.stack(door.sent)", "\"walk_sent\": tap.mid.arrays()[\"walk_raw\"].astype(np.float64)"),), SENT, None), ("w 那一项的 0.4 写成了 0.6", (("+ wd.GET * d", "+ wd.KEEP * d"),), LEDGER, None),
    ("w 用了上一步的 a", (("            self.w = wd.KEEP * self.w + wd.GET * d\n", "            self.w = wd.KEEP * self.w + wd.GET * self.__dict__.get(\"last\", 0 * d)\n            self.last = d\n"),), LEDGER, None), ("欠的只差 1e-10 还在加", ((OWED, OWED.replace("wd.DONE", "1e-11")),), LEDGER, "只差 1e-10"), ("归一化和米弄混", (("u = owe / wd.UNIT", "u = owe / 0.27"),), LEDGER, None), ("拿起来以后没有再量目的地", (("                self.away.append(self.off_goal(state))\n", "                self.away.append(self.away[0])\n"),), WHEN, "推着换"), ("另外停了一下", ((AFTER, AFTER + "                self.pause()\n"), ("            raise RuntimeError(\"边走边对从来不停，却发了别的命令\")\n", "            self.raw, self.u, self.a = np.zeros(7, np.float32), np.zeros(2), np.zeros(2)\n            return cmd\n")), "停", None),
    ("关着的也加", (("        if not self.on:\n            return cmd\n", ""), ("        if self.on:\n            d =", "        if True:\n            d =")), "整局逐位相同", "关着"))
SHOVE = lambda t: (0.0, 0.002 * (4 <= t < 30))                      # 换的前后目的地一直在动
WHERE = {None: ((THING, 1, 3), (GOAL, 9, 3), (HERE, 7, 0)), "挪抓": ((THING, 1, 3), (THING, 7, 3)), "截": ((THING, 1, 3), (GOAL, 9, 3), (THING, 2, 0)), "设施": ((THING, 1, 3), (HERE, 2, 0)), "后半": ((THING, 1, 205), (THING, 2, 317)), "关着": ((HERE, 1, 3), (HERE, 9, 0))}
with_push = {"推": (S_((0, 0), (16, UP)), OPEN((60, -1.0)), 0.02, None, 16, 60)}      # 第 16 步换，那时正好采样，S 也还没走完


def fault(i):
    """第 i 种 → [每个编号抓住的是哪几条]。对照先照对的造好。"""
    _, pairs, _, where = MUTANTS[i]
    how = mutant(*pairs)
    if where in WHERE:
        out = []
        for a, k, e in WHERE[where]:
            x = line("off", HERE, NOW, k, e) if where == "关着" else walk_of(a, k, e)
            partners(x)
            out.append(audit(x, play(task_of(x), how=how))[0])
        return out
    with mock.patch.dict(EDGES, with_push):
        if where == "推着换":
            right, wrong = (script("推", push=SHOVE, how=h, e=1) for h in (wk, how))
        elif where == "只差 1e-10":                                 # 目的地的偏差比已经多发的只多 1e-10
            near = lambda h: script("推", push=lambda t: tuple(gap * (t == 5)), how=h, layout=HERE)
            m = script("推", layout=HERE)["meta"]["walk"]
            gap = np.array(m["D1"]) - np.array(m["D2"][0]) + [1e-10, 0]
            right, wrong = near(wk), near(how)
        else:
            right, wrong = script(where), script(where, how=how)
        layout = right["meta"]["layout"]
        fair = {"now": right, "starts": [right]}
        ok = audit(walk_of(layout, 9, 1), right, **fair)[0]
        return [audit(walk_of(layout, 9, 1), wrong, **fair)[0] if not ok else set()]


# ======================================================================
# 记录被改了
# ======================================================================
def _copy(rec):
    return {k: v.copy() if isinstance(v, np.ndarray) else json.loads(json.dumps(v)) for k, v in rec.items()}


def data_faults():
    """[(弄错了什么, 哪一局, 怎么改, 该抓住的)]"""
    tiny = lambda v: np.nextafter(v, np.asarray(np.inf, np.asarray(v).dtype))
    a, off, again, more = walk_of(THING, 1, 3), line("off", HERE, NOW, 9, 3), line("again", GOAL, ALIGN, 9, 3), line("align", THING, ALIGN, 2, 203)
    here, lost = walk_of(HERE, 7, 0), walk_of(THING, 1, 17)
    meta = lambda f: lambda r: f(r["meta"])

    def cell(key, at, how=tiny):
        return lambda r: r[key].__setitem__(at, how(r[key][at]))

    def both(at, how):
        """策略给的、模型那一口一起改：自己前后对得上，只有喂的、别的看得出。"""
        def f(r):
            r["walk_raw"][at] = how(r["walk_raw"][at])
        return f
    return (*((f"第 6 步的 {c} 差末位", a, cell(f"walk_{c}", (5, 1)), LEDGER) for c in ("u", "a", "B", "w", "S")), ("策略原来的差末位", a, cell("walk_raw", (5, 0)), LEDGER), ("模型那一口差末位", a, cell("walk_chunk", (1, 2, 3)), LEDGER), ("策略原来的换成 float64", a, lambda r: r.update(walk_raw=r["walk_raw"].astype(np.float64)), LEDGER), ("永久不加差一步", a, lambda r: r["walk_over"].__setitem__(np.flatnonzero(r["walk_over"])[0], False), LEDGER),
            ("门口抄的差末位", a, cell("walk_sent", (5, 0)), SENT), ("记下来的命令，转动差末位", a, cell("action_cmd", (5, 4)), SENT), ("控制器的目标差 3 毫米", a, cell("goal_pos", (5, 0), lambda v: v + 0.003), ROUGH), ("粗查过了线的那一局，别处的目标又偏了 3 毫米", walk_of(GOAL, 9, 4), cell("goal_pos", (9, 1), lambda v: v + 0.003), ROUGH), ("粗查过了线的那一局，门口抄的差末位", walk_of(GOAL, 9, 4), cell("walk_sent", (5, 0)), SENT), ("记的第几步换", a, meta(lambda m: m["walk"].update(changed=m["walk"]["changed"] + 1)), WHEN), ("记的第几步起不加", a, meta(lambda m: m["walk"].update(over=m["walk"]["over"] + 1)), WHEN), ("记的 D2 差末位", a, meta(lambda m: m["walk"]["D2"][1].__setitem__(0, float(tiny(m["walk"]["D2"][1][0])))), WHEN), ("记的开关", a, meta(lambda m: m["walk"].update(on=False)), WHEN),
            ("策略原来的有一步超过 1", a, both((-1, 0), lambda v: np.float32(1.01)), BIG), ("对准那支，策略给的有一步超过 1", again, lambda r: r["action_policy"].__setitem__((-1, 0), 1.01), BIG), ("喂的手差末位", a, cell("fed_hand", (2, 1, 0)), FEED), ("喂的标记点差末位", a, cell("fed_sites", (2, 0, 4, 1)), FEED), ("喂的摘要，朝向", a, meta(lambda m: m["feeds"][3].update(objects="x")), FEED), ("关着的，喂的设施", off, meta(lambda m: m["feeds"][1].update(fixture="x")), FEED), ("对准的，喂的东西", more, cell("fed_things", (3, 1, 2, 0)), FEED),
            ("采样以前的真历史", a, meta(lambda m: m["samples"][2].update(hist="x")), REAL), ("喂的时候的真历史", again, meta(lambda m: m["feeds"][2].update(hist="x")), REAL), ("叫模型以前的当前状态", a, meta(lambda m: m["calls"][2].update(now="x")), REAL), ("叫模型以后的真历史", off, meta(lambda m: m["calls"][-1].update({"hist after": "x"})), REAL),
            ("最后一次采样的随机流", a, meta(lambda m: m["samples"][-1].update(noise="x")), BESIDE), ("新补的对准，后面一次采样的随机流", more, meta(lambda m: m["samples"][-2].update(noise="x")), "随机流"), ("第一次采样，手那一项", a, meta(lambda m: m["feeds"][0].update(proprio="x")), BESIDE), ("采样在第几个任务步", a, meta(lambda m: m["samples"][1].update(task=10)), BESIDE),
            ("落稳后的朝向差末位", a, cell("state_obj_quat", (0, 1, 2)), "起点"), ("原位的，爪子的内部目标", here, cell("gripper_action_start", (0,)), "起点"), ("试过的方向", a, meta(lambda m: m["placed"]["tries"][0].update(angle=1.0)), PUT), ("摆不成的，少试了一个", lost, meta(lambda m: m["placed"]["tries"].pop()), PUT), ("摆不成的，另一支却摆得成", lost, None, "起点"),
            ("关着的，最后一个状态差末位", off, cell("state_eef_pos", (-1, 0)), "整局逐位相同"), ("关着的，0 变成 −0", off, cell("state_fixture_qpos", (3, 0), lambda v: -v), "整局逐位相同"), ("关着的，结束原因", off, meta(lambda m: m.update(finish="x")), "整局逐位相同"), ("关着的，多了没说过的一项", off, meta(lambda m: m.update(别的=1)), "整局逐位相同"), ("重跑的，停住的命令差末位", again, cell("action_cmd", (3, 0)), "整局逐位相同"), ("重跑的，挪手的账", again, meta(lambda m: m["moves"][1].update(queue=1)), "整局逐位相同"),
            ("边走边对有一步记成停着的", a, lambda r: r["held"].__setitem__(4, 1), STOPPED), ("新补的对准，停的步少一步", more, lambda r: r["held"].__setitem__(np.flatnonzero(r["held"])[-1], 0), STOPPED), ("新补的对准，实际挪了多少", more, meta(lambda m: m["moves"][0]["got"].__setitem__(0, m["moves"][0]["got"][0] + 1e-9)), STOPPED), ("新补的对准，想挪的差 1e-11", more, meta(lambda m: m["moves"][1]["want"].__setitem__(0, m["moves"][1]["want"][0] + 1e-11)), STOPPED),
            ("采样的步", a, meta(lambda m: m["samples"][-1].update(step=m["samples"][-1]["step"] + 1)), SAMPLE), ("少记了一次叫模型", a, meta(lambda m: m["calls"].pop()), SAMPLE), ("账里有 NaN", a, lambda r: r["walk_S"].__setitem__((-1, 0), np.nan), "非有限数"), ("对准停着的步，占位误填成 0", more, lambda r: r["action_policy"].__setitem__(3, 0), "非有限数"), ("少一行", a, lambda r: r.update(walk_S=r["walk_S"][:-1]), "长度"), ("少一口", a, lambda r: r.update(walk_chunk=r["walk_chunk"][:-1]), "长度"), ("谓词改了一步", a, lambda r: r["own"].__setitem__(-4, 1 - r["own"][-4]), "自己前后"))


def data_fault(i):
    _, x, f, _ = data_faults()[i]
    rec = _copy(play(task_of(x)))
    if f is None:
        other = old(THING, ALIGN, 1, 3)
        return {r for r, _ in wt.nowhere(rec, x, other, asyn.table())}
    f(rec)
    return audit(x, rec)[0]


# ======================================================================
# 数法错了：手算的例子要看得出
# ======================================================================
sub = lambda name, make: lambda: mock.patch.object(wt, name, make(getattr(wt, name)))
kept = lambda real: lambda rec, a, b: real(dict(rec, cap_contact_step=np.where(rec["held"][rec["cap_contact_step"]] > 0, -1, rec["cap_contact_step"]) if len(rec["cap_contact_step"]) else rec["cap_contact_step"]), a, b)


def _spread(change):
    """区间换一种算法：change(格, 重抽表) → 新的格、新的表。"""
    return sub("spread", lambda real: lambda cells, pick: real(*change(cells, pick)))


def _pooled(real):
    """不按格等权，合起来算。"""
    def f(cells, pick):
        out = real(cells, pick)
        if out is None:
            return out
        n = [len(g) for _, g in cells]
        return dict(out, diff=Fraction(100 * sum(v for _, g in cells for _, v in g), sum(n)))
    return f


def _two_of(skip):
    """三样只看两样：第 skip 样没满足，也当成满足。"""
    return sub("timing", lambda real: lambda rec, back: (lambda bad, told: ([x for x in bad if not x.startswith(skip)], told))(*real(rec, back)))


COUNT_FAULTS = (("2 个小拍当成 1 个", lambda: mock.patch.object(wt, "LATE", 1)), *((f"回放三样只看两样，漏了 {x}", _two_of(x)) for x in "abc"), ("目标和手差 1 毫米也算对上", lambda: mock.patch.object(wt, "EXACT", 1e-3)), ("2 毫米的线放宽了", lambda: mock.patch.object(wt, "COARSE", 0.0025)), ("第一段多看了合爪那一步", sub("arm_hits", lambda real: lambda rec, a, b: real(rec, a, b + 1))), ("第二段从拿起来那一步就看", sub("arm_hits", lambda real: lambda rec, a, b: real(rec, a - 1 if a else a, b))), ("第二段少看了一步", sub("arm_hits", lambda real: lambda rec, a, b: real(rec, a, b - 1 if a else b))), ("手里的，从拿起来那一步就看", sub("held_hits", lambda real: lambda rec, a, b: real(rec, a - 15, b))), ("停着的步没有算进接触", sub("arm_hits", kept)),
                ("第四条数了要抓的、目的地", sub("knocked", lambda real: lambda rec: real(dict(rec, meta=dict(rec["meta"], instr=7 if rec["meta"]["instr"] != 7 else 9))))), ("碰过又回到原位的，当成没碰过", sub("knocked", lambda real: lambda rec: (real(rec)[0],) * 2)), ("没有记的写成了 0", lambda: mock.patch.dict(wt.BY_HELD, {2: wt.BY_HELD[9], 7: wt.BY_HELD[9]})),
                ("没合、没拿起、没张重着数", sub("arm", lambda real: lambda rec, f, x=None: (lambda y: dict(y, five=wt.FIVE[2]) if y["leave"] is None and y["close"] else y)(real(rec, f, x)))), ("摆不成的编号进了分母", sub("pairs", lambda real: lambda rows, k, a, b, key="success", most=None, least=0: [(r["start"], int((r["arms"].get(a) or {}).get(key, 0)), int((r["arms"].get(b) or {}).get(key, 0))) for r in rows if r["instr"] == k and r["episode"] < (most or 10 ** 9) and a in r["arms"] and b in r["arms"]])),
                ("某一格的分母用了 200", sub("pairs", lambda real: lambda rows, k, a, b, key="success", most=None, least=0: real(rows, k, a, b, key, 200))), ("碰线当成过", sub("passes", lambda real: lambda c, i: c["lo"] is not None and (c["hi"] <= wt.LINE[i] if i == "四" else c["lo"] >= wt.LINE[i]))), ("第四条看了下界", sub("passes", lambda real: lambda c, i: c["lo"] is not None and (c["lo"] < wt.LINE[i] if i == "四" else c["lo"] > wt.LINE[i]))), ("第一条的线拿成了第三条的", lambda: mock.patch.dict(wt.LINE, {"一": -3})),
                ("格与格没有等权", sub("spread", _pooled)), ("重抽表第二维用错", _spread(lambda cells, pick: (cells, pick[:, [1, 0, 3, 2]]))), ("分母不重新数", sub("spread", lambda real: lambda cells, pick: (lambda y: y and dict(y, lo=y["lo"] and Fraction(round(y["lo"] * 40, 0), 40)))(real(cells, pick)))), ("翻符号没有按起点整簇", sub("flip", lambda real: lambda g: real([(i, d) for i, (_, d) in enumerate(g)]))), ("对现在用了全部编号", lambda: mock.patch.object(wt, "HALF", 10 ** 6)),
                ("酒瓶正好 15 毫米的没算进去", lambda: mock.patch.object(wt, "SIDE", -15.0001)), ("还差 5 毫米的线，正好也算", lambda: mock.patch.object(wt, "FAR", 4.999)), ("S 到了的线用成 1 厘米", lambda: mock.patch.object(wt, "CLOSE_ENOUGH", 0.01)), ("账用成 0.25", lambda: mock.patch.object(wt, "ONE", 0.25 * 0.05)), ("第二段在只有一支拿起来的编号上也配", sub("road", lambda real: lambda rows: real([dict(r, arms={w: x and dict(x, lift=x["lift"] or 1, two=x["two"] or [], held=x["held"] or []) for w, x in r["arms"].items()}) for r in rows]))),
                ("用了几步数成任务步", sub("arm", lambda real: lambda rec, f, x=None: (lambda y: dict(y, at=y["at"] and int(rec["task"][y["at"] - 1])))(real(rec, f, x)))), ("先结束的那一支，漏了最后一口", sub("beside", lambda real: lambda rec, now: real(dict(rec, meta=dict(rec["meta"], samples=rec["meta"]["samples"][:-1])), dict(now, meta=dict(now["meta"], samples=now["meta"]["samples"][:-1]))))), ("酒瓶只看柜子", sub("bottle", lambda real: lambda rows: real([dict(r, arms={w: x and dict(x, one=[y for y in x["one"] if y != "酒架"]) for w, x in r["arms"].items()}) for r in rows]))))


def count_fault(i):
    with COUNT_FAULTS[i][1]():
        return counting()


def known(groups):
    """假的一批里，J 的旧记录照登记第 9 条该是多少：另写的一份，不用 walk_stats 的。groups：[{(场景, 做法): 记录}] → 同 walk_stats.KNOWN 的样子。"""
    bump, five, seven, wine, empty, shy = {wt.cell_of(*c): [0, 0, 0] for c in wt.CELLS}, [0] * 5, [0, 0], [0, 0, 0], 0, []
    for R in groups:
        for (a, w), r in R.items():
            m, k = r["meta"], r["meta"]["instr"]
            if (a, w) not in ((HERE, NOW), *((b, ALIGN) for b, kk in wt.CELLS if kk == k)) or w == ALIGN and a != HERE and m["episode"] >= wt.HALF:
                continue
            if m.get("nowhere"):
                five[0] += w == NOW
                continue
            grip, O, Q = r["action_cmd"][:, 6].tolist(), r["state_obj_pos"], r["state_obj_quat"]
            i, T = OBJECTS.index(ad.JOBS[k].thing), len(grip)
            z = (O[:, i, 2] - O[0, i, 2]).tolist()
            shut = next((s for s in range(1, T + 1) if grip[s - 1] > 0), None)
            up = next((s for s in range(1, T + 1) if grip[s - 1] > 0 and z[s] > 0.03), None)
            let = None if up is None else next((s for s in range(up + 1, T + 1) if grip[s - 1] < 0), None)
            B, S, C = r["cap_bodies"].tolist(), r["cap_contact_step"].tolist(), r["cap_contact_body"].tolist()
            if w == NOW:
                five[1 if shut is None else 2 if up is None else 3 if let is None else 4] += 1
                q = r["state_gripper_qpos"]
                wide = next((s for s in range(1, T + 1) if grip[s - 1] > 0 and z[s] > 0.03 and q[s, 0] - q[s, 1] >= 0.002), None)
                shy += [(k, m["episode"])] if wide != up else []
                if k == 7 and up is not None:
                    names = r["contact_bodies"].tolist()
                    col = r["contact_mask"][:, names.index("cream_cheese_1_main")] if "cream_cheese_1_main" in names else np.zeros(T)
                    seven[0] += 1
                    seven[1] += any(col[s - 1] for s in range(up + 1, (let or T + 1)))
                continue
            turn = lambda o, s, Q=Q: np.degrees(np.arccos(np.clip((Rotation.from_quat(Q[s, o]) * Rotation.from_quat(Q[0, o]).inv()).apply(Rotation.from_quat(Q[0, o]).apply(Rotation.from_quat(Q[0, o]).inv().apply([0, 0, 1])))[2], -1, 1)))
            rest = [o for o in range(4) if o != i and (ad.JOBS[k].sites or OBJECTS[o] != ad.JOBS[k].goal)]
            over = [any(np.linalg.norm(O[s, o] - O[0, o]) >= 0.02 or turn(o, s) >= 30 for o in rest) for s in range(T + 1)]
            c = bump[wt.cell_of(a, k)]
            c[0], c[1], c[2] = c[0] + over[-1], c[1] + any(over), c[2] + (any(over) and not over[-1])
            empty += up is not None and let == up + 1
            if (a, k) == (THING, 2):
                met = any(s + 1 < (shut or T + 1) and {B[p][:4], B[q][:4]} & {"robo", "grip"} and any(B[v].startswith(("wooden_cabinet", "wine_rack")) for v in (p, q)) for s, (p, q) in zip(S, C))
                wine[0], wine[1], wine[2] = wine[0] + 1, wine[1] + met, wine[2] + (met and not (r["own"] == 1).any())
    return {"碰倒": {c: (v[0], v[1]) for c, v in bump.items()}, "碰倒合起来": tuple(sum(v[i] for v in bump.values()) for i in range(3)), "酒瓶": tuple(wine), "第二段是空的": empty, "原位·现在五类": tuple(five), "#7 第二段碰着碗": tuple(seven), "开度不够": tuple(sorted(shy))}


SINGLE = (("两个偏差都是 0", zeros), ("手的脾气差一点", reach), ("边上的情形", edges), ("目的地被推着走", pushed), ("手被挡住", blocked), ("粗查过了线的，回放", timing_by_hand), ("数法", counting))


def do(job):
    kind, x = job
    return {"clean": clean, "run": fault, "data": data_fault, "wrong": count_fault, "single": lambda i: SINGLE[i][1]()}[kind](x)


def items(jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。"""
    F = data_faults()
    todo = [*(("clean", x) for x in IDS), *(("single", i) for i in range(len(SINGLE))), *(("run", i) for i in range(len(MUTANTS))), *(("data", i) for i in range(len(F))), *(("wrong", i) for i in range(len(COUNT_FAULTS)))]
    with Pool(jobs or min(14, os.cpu_count()), initializer=asyn.syn._threads) as pool:
        got = pool.map(do, todo, chunksize=1)
    by = {}
    for (kind, _), y in zip(todo, got):
        by.setdefault(kind, []).append(y)
    out = []
    bad, went = [y for x, _ in by["clean"] for y in x], sum((c for _, c in by["clean"]), Counter())
    need = ("换过", "没换过", "永久不加", "顶满被截掉", "换的那一刻正好采样", "没加完就张爪", "目的地被推过", "换过方向", "摆不成", "做成", "没做成", "碰倒又回来", "两段都碰着", "手里的碰着", "关着整局相同", "对准停过", "粗查过了线、回放放过")
    out.append(("开着、关着、对准各跑一遍，照正式的核法核", not bad and all(went[x] for x in need), f"{len(IDS)} 个编号；有问题的 {len(bad)} 个 {bad[:3] or ''}。走到过的：" + "，".join(f"{x} {went[x]}" for x in need)))
    out += [(name, not y, f"{f.__doc__.strip()}有问题的 {len(y)} 个 {y[:3] or ''}") for (name, f), y in zip(SINGLE, by["single"])]
    told = lambda v: " + ".join(sorted(v)) or "没有"
    miss = [f"{n}：{res}" for (n, _, rule, _), res in zip(MUTANTS, by["run"]) if not res or not any(rule in x for x in res)]
    out.append(("跑的时候就弄错，记的和跑的一致", not miss, f"{len(MUTANTS)} 种，该抓的那一条没抓住的 {miss or 0}。各由哪几条抓住：" + "；".join(f"{n} → {told(set().union(*res))}" for (n, *_), res in zip(MUTANTS, by["run"]))))
    miss = [f[0] for f, rules in zip(F, by["data"]) if f[3] not in rules]
    out.append(("记录被改了", not miss, f"{len(F)} 种，该抓的那一条没抓住的 {miss or 0}。各由哪几条抓住：" + "；".join(f"{f[0]} → {told(r)}" for f, r in zip(F, by["data"]))))
    miss = [n for (n, _), x in zip(COUNT_FAULTS, by["wrong"]) if not x]
    out.append(("数法错了，手算的例子看得出", not miss, f"{len(COUNT_FAULTS)} 种，没看出来的 {miss or 0}。各由哪个例子看出：" + "；".join(f"{n} → {'、'.join(x[:2]) or '没有'}" for (n, _), x in zip(COUNT_FAULTS, by["wrong"]))))
    return out


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"N 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
