"""半路又挪（P）的合成检查和假记录（设计见 docs/gen2/again.md 第 6 节第 10、11 条和登记），不开仿真。

    python -m cerebel.evaluation.again_synth
真的 Follow、Slide、N 的 Walk、Pausable、Cerebel、运行循环和记录的写法；世界、策略、剧本借 N 的 walk_synth、J 的 align_synth，都是假的。N、J 的旧记录也由它造。
Field   N 的假世界，另有平移时要的那几样：整份状态、接触表、sim.step 门口。目的地还可以一近就跟着手走（drag）
门      假世界比真的小，去抓的门照比例改成 60 毫米；边上的情形用真的 150 毫米
弄错    MUTANTS 把 again.py 的源码改一处再跑，记的和跑的一致；DATA_FAULTS 是记录被改了；COUNT_FAULTS 是数法错了，手算的例子要看得出。每种写明该由哪一条抓住，跑到报错的不算
"""
import contextlib
import json
import os
import types
from collections import Counter
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.config import Config
from cerebel.evaluation import again as ag
from cerebel.evaluation import again_design as gd
from cerebel.evaluation import again_stats as gt
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_synth as asyn
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation import walk_synth as ws
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, THING

AGAIN, WALK, ps, OBJECTS = gt.AGAIN, gt.WALK, asyn.ps, asyn.OBJECTS
FROM = {"git_dirty": False}
SMALL = 0.06                                                        # 假世界里去抓的门


# ======================================================================
# 假世界
# ======================================================================
class Sim:
    """sim.step 什么都不做；site_xpos 是出命令那一刻真的手（比记录里的早不早，照 N 的假记录器）。"""

    def __init__(self, w):
        self.model = types.SimpleNamespace(site_name2id=lambda name: 0)
        self.data = type("Data", (), {"site_xpos": property(lambda _: [w.p + ws.ahead(w.dash, w.t + 1)])})()

    def step(self):
        pass


class Eyes(asyn.Hands):
    sim = property(lambda self: self.w.sim)

    def arm_controller(self):
        return types.SimpleNamespace(eef_name="手")

    def flat_state(self):
        return self.w.flat()

    def translate_object(self, name, dpos):
        super().translate_object(name, dpos)
        if self.w.t:                                                # 开局落稳以前那一次照旧的假世界，不动速度
            self.w.vel[name] = np.zeros(6)


class Field(ws.Hand):
    """drag：手拿着东西，离目的地近到这么多米（三维），目的地就跟着手走。aside：目的地开局另外偏多少。blocked：从第几步到第几步手动不了。"""
    physics, drag, aside, blocked = property(Eyes), 0.0, (0.0, 0.0), (0, 0)

    def reset(self, init=None, seed=None, fixtures=None):
        super().reset(init, seed, fixtures)
        self.sim = Sim(self)
        if any(self.aside):
            self.pos[self.job.goal] = self.pos[self.job.goal] + [*self.aside, 0.0]
        return self._state()

    def step(self, cmd):
        for _ in range(wt.SUB):
            self.sim.step()
        p = self.p.copy()
        s = super().step(cmd)
        if self.blocked[0] <= self.t < self.blocked[1]:
            self.p, self.v = p.copy(), np.zeros(3)
            if self.lag is not None:
                self.pos[self.job.thing] = self.p + self.lag
            s = self._state()
        if self.drag and self.lag is not None and np.linalg.norm(self.pos[self.job.thing] - self.pos[self.job.goal]) < self.drag:
            self.pos[self.job.goal] = self.pos[self.job.goal] + [*(self.p - p)[:2], 0.0]
            s = self._state()
        return s

    def beside(self, name):
        by_hand = np.linalg.norm((self.pos[name] - self.p)[:2]) < 0.03 and self.p[2] < asyn.TABLE + 0.05
        return super().beside(name) | ({gt.ROBOT_ROOT} if by_hand else set())


class Early(asyn.Route):
    """第二口就把爪子合上了，手还远着；后面照常。"""
    calls = 0

    def predict_action(self, obs, generator=None):
        out = super().predict_action(obs, generator)
        self.calls += 1
        if self.calls == 2:
            out["action"][0, :, 6] = 1.0
        return out


def field(k, e):
    """N 那边同一个编号的世界，换成能滑的；另有几个编号手被挡住一阵、一直被挡住。"""
    with mock.patch.object(ws, "Hand", Field):
        w = ws.hand(k, e)
    w.blocked = (5, 60) if e % 20 == 6 else (5, 10 ** 9) if e % 20 == 16 else (0, 0)
    return w


def route(k, e):
    """照 N 那边的；另有早早合爪的，和看得见东西在哪的（东西滑开，合爪会早晚几步）。"""
    return Early(k, 8) if e % 10 == 1 else asyn.Route(k, 8, eye=0.6) if e % 10 == 9 else ws.route(k, e)


@contextlib.contextmanager
def door(near=SMALL, next_=None):
    """去抓的门、拿着走的门，跑的、核的一起改。"""
    with mock.patch.object(ag, "NEAR", near), mock.patch.object(gt, "BY_HAND", near), mock.patch.object(ag, "NEXT", next_ or gd.NEXT), mock.patch.object(gt, "BY_GOAL", next_ or gd.NEXT):
        yield


def play(t, vec=None, how=ag, world=None, policy=None):
    """清单里的一项 → 假记录。how：接线的模块，弄错的时候换成改过的。"""
    k = t["instr"]
    with mock.patch.object(ps, "BODIES", ws.BODIES):
        scene = how.place(world or field(k, t["episode"]), t, ps.GOALS[k], vec)
        log = ws.Log(scene)
        r, full = how.run(scene, asyn.kit_of(policy or route(k, t["episode"])), t, ps.TEXTS[k], ps.GOALS, t["start"], log=log)
        rec = {**log.arrays({**t, **FROM, **{a: b for a, b in r.items() if a not in t}, "placed": scene.scene.told}), **full}
    return dict(rec, meta=json.loads(str(rec["meta"])))


@cache
def old(layout, k, e, way=WALK):
    """旧记录：N 的边走边对，J 的对准（后一半是 N 那次补的）。"""
    r = ws.play(ad.task(layout, way, k, e), new=way == WALK, world=field(k, e), policy=route(k, e))
    mine = way == WALK or layout != HERE and e >= wt.HALF
    r["meta"].update(batch=(WALK if way == WALK else "align") if mine else "here" if layout == HERE else "moved", git_commit=gt.N_COMMIT if mine else gt.J_COMMIT)
    return r


def vector(a, k, e):
    """N 那一局挪了多少；摆不成的没有。"""
    m = old(a, k, e)["meta"]
    return None if m.get("nowhere") else m["placed"]["offset"]


def formula(m, table, a, k, e):
    """照公式另算：第几个方向，看 N 那一局试了几个。"""
    th = table[k, e, int(a == GOAL)][len(m["placed"]["tries"]) - 1]
    return (ad.SHIFT * np.array([np.cos(th), np.sin(th)])).tolist()


task_of = lambda x: gd.task(x["instr"], x["episode"], x["way"], x["slide"], x["after"])


def lined(a, k, e, way, i=0):
    """第 i 档（主要的、晚一点、更晚）的一项。"""
    return gt.one(gt.LATE if i else gt.MAIN, a, gt.times()[0][a][i], way, k, e, i)


still_of = lambda k, e, way=AGAIN: gt.one(gt.STILL if way == AGAIN else gt.PLAIN, None, None, way, k, e)


def audit(x, rec, base=None, vec=None):
    """一局照正式的核法核 → ({抓住的是哪几条}, 问题, 核了多少, 重算的)。"""
    a, k, e = x["slide"], x["instr"], x["episode"]
    vec = vec if vec is not None or a is None else formula(old(a, k, e)["meta"], asyn.table(), a, k, e)
    got = gt.check(rec, x, base or old(HERE, k, e), vec)
    bad, n = got["bad"], got["n"]
    if not any(r == "长度" for r, _ in bad):
        d, many = gt.feeds(rec, got["x"], asyn.VEC[ps.TEXTS[k]], None, Config())
        bad, n = bad + d, n + Counter({"采样": many})
    return {r for r, _ in bad}, bad, n, got["x"]


IDS = (0, 1, 2, 3, 4, 6, 8, 9, 16, 17, 21, 27, 205, 317)            # 17 N 摆不成；8 拿不起来；27、317 早早松手；2、4 目的地被推开；1、21 早早合爪；6、16 手被挡住；9 看得见东西在哪


# ======================================================================
# 检查
# ======================================================================
def clean(job):
    """同一个编号，不滑的、三个时刻起滑的，更新、冻结都跑一遍，照正式的核法核。→ (问题, 走到了哪些)。"""
    k, e = job
    bad, went = [], Counter()
    X = [still_of(k, e), still_of(k, e, WALK)] + [lined(a, k, e, way, i) for a, kk in gt.CELLS if kk == k for i in range(3) for way in (AGAIN, WALK)]
    with door():
        for x in X:
            a = x["slide"]
            if a and vector(a, k, e) is None:
                went["N 摆不成，不跑"] += 1
                continue
            rec = play(task_of(x), a and vector(a, k, e))
            _, d, n, y = audit(x, rec)
            bad += [f"{x['path']}：{d[:2]}"] if d else []
            z = gt.arm(rec, y, a)
            went.update({"不滑，整局相同": not a and n["整局"], "不滑，自己认过": not a and bool(y["news"]), "做成": z["success"], "没做成": not z["success"]})
            if a:
                went.update({f"停：{z['why']}": 1, "滑的时候碰着机器人": z["robot"], "滑的时候碰着别的": bool(z["other"]), "到了": z["arrive"] is not None, "滑过没到": bool(z["pieces"]) and z["arrive"] is None, "没轮到分开": not z["pieces"]})
                if x["way"] == AGAIN:
                    s = rec["meta"]["samples"]
                    went.update({f"门：{z['door'] and z['door'][1]}": 1, "关的时候滑到一半": z["door"] is not None and 0 < z["through"] < gt.PARTS, "认过": z["news"] > 0, "滑的时候正好采样": any(z["first"] and z["first"] < v["step"] <= z["first"] + 10 for v in s), "滑以前就认过": bool(y["news"]) and (z["first"] is None or y["news"][0][1] < z["first"])})
    return bad, went


def saves(_=None):
    """东西半路滑开 5 厘米，重新量的都做成，不重新量的都做不成；手的总量差 15%、快慢差一倍也一样。假策略不看东西，只照老路走。"""
    bad = []
    with door():
        for a, k in gt.CELLS:
            for gain, stay in ((1.0, 0.6), (0.85, 0.6), (1.15, 0.6), (1.0, 0.3), (1.0, 0.8)):
                for e in (3, 9):
                    go = lambda way, a=a, k=k, e=e, gain=gain, stay=stay: play(gd.task(k, e, way, a, 2 if a == THING else 0), vector(a, k, e), world=Field(k, gain, stay, plain=True), policy=asyn.Route(k, 8, noise=0.0, eye=0.0))["meta"]
                    x, y = go(AGAIN), go(WALK)
                    bad += [] if x["success"] and not y["success"] and x["slid"]["pieces"] == gt.PARTS else [f"{a} #{k} {e} 号，总量 {gain} 快慢 {stay}：更新 {x['success']}，冻结 {y['success']}，滑了 {x['slid']['pieces']} 段"]
    return bad


def dragged(_=None):
    """目的地一近就跟着手走（开局偏 10 毫米，八个方向）：有门，拿起来以后一次都不认，账不超过量的那一次；把门拆了，每个方向都反复认，至少三个方向多走三成。"""
    bad, more = [], 0
    for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        far = {}
        for name, near, next_ in (("有门", SMALL, gd.NEXT), ("没有门", 1e-9, 1e-9)):
            with door(near, next_):
                w = Field(9, plain=True)
                w.drag, w.aside = 0.09, (0.01 * np.cos(t), 0.01 * np.sin(t))
                r = play(gd.task(9, 3, AGAIN), world=w, policy=asyn.Route(9, 8, noise=0.0, eye=0.0))
                x = gt.replay(r, True)
                d = gt.ledger(r, x, True) + gt.feeds(r, x, asyn.VEC[ps.TEXTS[9]], None, Config())[0]
                bad += [f"{name}：{d[:2]}"] if d else []
            first = x["D2"][1]                                      # 拿起来那一刻量的
            far[name] = float(np.hypot(*r["walk_S"].T).max()), float(np.hypot(*first)), len(x["news"])
        (a, b, n), (c, _, m) = far["有门"], far["没有门"]
        more += c > 1.3 * a
        bad += [] if n == 0 and a <= b + 1e-4 and m >= 5 else [f"偏 {np.degrees(t):.0f} 度：{far}"]
    return bad + ([] if more >= 3 else [f"没有门，只有 {more} 个方向滚大"])


# ======================================================================
# 边上的情形：照剧本走，哪几步滑、门第几步关、哪几步认，都是手算的
# ======================================================================
S_, TINY = asyn.steps_, np.nextafter
OLD = [np.array(v) for v in ad.JOBS[9].old]
FAR, CLOSE_BY = (0.0, 1.0, 0.0), (0.1, 0.0, 0.0)                    # 手离要抓的：一米，十厘米


class Stage(asyn.Script):
    """#9。手、要抓的、目的地都照剧本：hand 是离要抓的多远（没滑的时候的地方），thing、goal 是自己走到哪（滑的另加）。桌面高 0。"""
    physics, dash = property(Eyes), False

    def __init__(self, high, grip, wide, hand, thing, goal, won):
        super().__init__(high, grip, lambda n: wide, won=won)
        self.hand, self.lay = hand, {self.job.thing: thing, self.job.goal: goal}

    def reset(self, init=None, seed=None, fixtures=None):
        super().reset(init, seed, fixtures)
        self.sim = Sim(self)
        for o, f in self.lay.items():
            self.pos[o] = np.array([*f(0), 0.0])
        self.p = np.array([*self.lay[self.job.thing](0), 0.0]) + self.hand(0)
        return self._state()

    def step(self, cmd):
        for _ in range(wt.SUB):
            self.sim.step()
        super().step(cmd)
        for o, f in self.lay.items():
            self.pos[o] = self.pos[o] + [*np.subtract(f(self.x), f(self.x - 1)), 0.0]
        self.p = np.array([*self.lay[self.job.thing](self.x), 0.0]) + self.hand(self.x)
        return self._state()

    def beside(self, name):
        return {"table"}


def case(slide=None, after=None, shut=((5, 1.0),), up=8, wide=0.02, hand=lambda n: FAR, thing=lambda n: OLD[0], goal=lambda n: (0.6, 0.6), won=10 ** 9, vec=(0.03, -0.04), steps=(), why="不滑", doors=(), news=()):
    """shut：爪子的剧本，开局张着。up：第几步离桌（None = 一直不离）。后四样是手算的：滑哪几步、为什么停、门 (哪一道, 第几步, 为什么)、哪几步认。"""
    return dict(slide=slide, after=after, grip=S_((0, -1.0), *shut), high=S_((0, 0.0), *(((up, 0.05),) if up else ())), wide=wide, hand=hand, thing=thing, goal=goal, won=won, vec=vec, want=(list(steps), why, [list(d) for d in doors], list(news)))


R_ = lambda a, b: range(a, b + 1)
AT = lambda n, near=CLOSE_BY: S_((0, FAR), (n, near))
ZERO = lambda n: (0.0, 0.0)
FULL, SHUT_, GONE_, NONE_, OVER_ = gt.WHY_STOP
CLOSED, NEAR_, OPENED, ONCE = gt.WHY_SHUT
LATE_SHUT = ((40, 1.0),)
CASES = {
    "滑到一半合爪；合过又张开，不再接着滑": case(THING, 2, ((5, 1.0), (9, -1.0), (11, 1.0)), None, steps=R_(3, 5), why=SHUT_, doors=[(THING, 5, CLOSED)], news=R_(3, 4)),
    "滑到一半门关了": case(THING, 2, LATE_SHUT, None, hand=AT(6), steps=R_(3, 12), why=FULL, doors=[(THING, 6, NEAR_)], news=R_(3, 5)),
    "门关以后又动": case(THING, 10, LATE_SHUT, None, hand=AT(6), steps=R_(11, 20), why=FULL, doors=[(THING, 6, NEAR_)]),
    "近了又离开，门不再开": case(THING, 10, LATE_SHUT, None, hand=S_((0, FAR), (6, CLOSE_BY), (8, FAR)), steps=R_(11, 20), why=FULL, doors=[(THING, 6, NEAR_)]),
    "滑的时候正好采样，去抓": case(THING, 2, LATE_SHUT, None, steps=R_(3, 12), why=FULL, doors=[(THING, 40, CLOSED)], news=R_(3, 12)),
    "合爪在起滑以前": case(THING, 10, steps=(), up=None, why=SHUT_, doors=[(THING, 5, CLOSED)]),
    "滑到一半回合结束": case(THING, 8, ((99, 1.0),), None, won=3, steps=R_(9, 12), why=OVER_, news=R_(9, 12)),
    "刚拿起来就起滑；滑的时候正好采样，拿着走": case(GOAL, 0, ((5, 1.0), (40, -1.0)), steps=R_(9, 18), why=FULL, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=R_(9, 18)),
    "拿起来五步以后起滑": case(GOAL, 5, ((5, 1.0), (40, -1.0)), steps=R_(14, 23), why=FULL, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=R_(14, 23)),
    "一拿起来就已经近了": case(GOAL, 0, ((5, 1.0), (40, -1.0)), goal=lambda n: OLD[0] + [0.079, 0.0], steps=R_(9, 18), why=FULL, doors=[(THING, 5, CLOSED), (GOAL, 8, ONCE)]),
    "换完紧接着就张爪": case(GOAL, 0, ((5, 1.0), (9, -1.0)), steps=[9], why=GONE_, doors=[(THING, 5, CLOSED), (GOAL, 9, OPENED)]),
    "张了又合，不再接着滑": case(GOAL, 0, ((5, 1.0), (12, -1.0), (15, 1.0), (30, -1.0)), steps=R_(9, 12), why=GONE_, doors=[(THING, 5, CLOSED), (GOAL, 12, OPENED)], news=R_(9, 11)),
    "滑到一半，拿着的近了": case(GOAL, 0, ((5, 1.0), (40, -1.0)), thing=lambda n: OLD[0] + [0.7 * (n >= 13), 0.0], goal=lambda n: OLD[0] + [0.7, 0.05], steps=R_(9, 18), why=FULL, doors=[(THING, 5, CLOSED), (GOAL, 13, NEAR_)], news=R_(9, 12), vec=(0.03, 0.04)),
    "拿着的离目的地十三厘米，还不算近": case(GOAL, 0, ((5, 1.0), (40, -1.0)), thing=lambda n: OLD[0] + [0.7 * (n >= 13), 0.0], goal=lambda n: OLD[0] + [0.7, -0.10], steps=R_(9, 18), why=FULL, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=R_(9, 18), vec=(0.0, -0.05)),
    "一直没拿起来": case(GOAL, 0, up=None, why=NONE_, doors=[(THING, 5, CLOSED)]),
    "开度不够，不算拿起来": case(GOAL, 0, wide=TINY(0.002, 0), why=NONE_, doors=[(THING, 5, CLOSED)]),
    "动了正好一毫米不算": case(shut=LATE_SHUT, up=None, thing=lambda n: (0.001 * (n >= 4), 0.0), doors=[(THING, 40, CLOSED)]),
    "动了一毫米多一点点就算": case(shut=LATE_SHUT, up=None, thing=lambda n: (TINY(0.001, 1) * (n >= 4), 0.0), doors=[(THING, 40, CLOSED)], news=[4]),
    "手离它正好十五厘米不关": case(shut=LATE_SHUT, up=None, thing=ZERO, hand=AT(3, (0.15, 0.0, 0.0)), doors=[(THING, 40, CLOSED)]),
    "手离它差一点点不到十五厘米就关": case(shut=LATE_SHUT, up=None, thing=ZERO, hand=AT(3, (TINY(0.15, 0), 0.0, 0.0)), doors=[(THING, 3, NEAR_)]),
    "手在正上方三十厘米，不算近": case(shut=LATE_SHUT, up=None, hand=lambda n: (0.03, 0.0, 0.3), doors=[(THING, 40, CLOSED)]),
    "去抓的时候目的地动了，不认；拿起来那一刻正好采样": case(shut=((5, 1.0), (40, -1.0)), goal=lambda n: (0.6 + 0.029 * (n >= 3), 0.6), doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)]),
    "拿着走的时候目的地自己动了": case(shut=((5, 1.0), (40, -1.0)), goal=lambda n: (0.6 + 0.003 * (n >= 20), 0.6), doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[20]),
    "滑以前就自己动过": case(GOAL, 10, ((5, 1.0), (40, -1.0)), goal=lambda n: (0.6 + 0.003 * (n >= 12), 0.6), steps=R_(19, 28), why=FULL, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[12, *R_(19, 28)]),
    "已经多发过头，往回补": case(THING, 12, LATE_SHUT, None, thing=lambda n: OLD[0] + [0.04, 0.0], vec=(-0.05, 0.0), steps=R_(13, 22), why=FULL, doors=[(THING, 40, CLOSED)], news=R_(13, 22)),
}


def stage(what):
    c = CASES[what]
    return Stage(c["high"], c["grip"], c["wide"], c["hand"], c["thing"], c["goal"], c["won"])


def act_out(what, way=AGAIN, how=ag, vec=None):
    """照剧本走一局。"""
    c, w = CASES[what], stage(what)
    return play(gd.task(9, 1, way, c["slide"], c["after"]), vec or c["vec"], how=how, world=w, policy=ws.Told(w))


@cache
def plain_of(what):
    """同一个剧本，什么都不滑，N 原样：当 N 的原位。"""
    w = stage(what)
    return ws.play(ad.task(HERE, WALK, 9, 1), world=w, policy=ws.Told(w))


line_of = lambda what, way=AGAIN: gt.one(gt.STILL if CASES[what]["slide"] is None else gt.MAIN, CASES[what]["slide"], CASES[what]["after"], way, 9, 1)


def judge(what, rec, way=AGAIN):
    return audit(line_of(what, way), rec, base=plain_of(what), vec=CASES[what]["vec"])


def edges(_=None):
    """边上的情形照剧本走：滑哪几步、为什么停、门第几步关、哪几步认，都和手算的一样；冻结的那支滑的一样、不认；每一局再照正式的核法核。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    for what, c in CASES.items():
        for way in (AGAIN, WALK):
            r = act_out(what, way)
            m, (steps, why, doors, news) = r["meta"], c["want"]
            ok((r["slide_step"].tolist(), m["slid"]["why"]) == (steps, why), f"{what}，{gt.SAY[way]}：滑了 {r['slide_step'].tolist()}，{m['slid']['why']}")
            if way == AGAIN:
                ok(m["heard"]["shut"] == doors, f"{what}：门 {m['heard']['shut']}")
                ok([v[1] for v in m["heard"]["news"]] == news == (np.flatnonzero(r["again_new"]) + 1).tolist(), f"{what}：认在 {[v[1] for v in m['heard']['news']]}")
            rules, d, *_ = judge(what, r, way)
            ok(not rules, f"{what}，{gt.SAY[way]}：{d[:2]}")
    # 喂的不跳：滑着的时候采样，更新看见的东西一直在老地方，两帧一样；冻结的看得见它在动
    for what, i, at in (("滑的时候正好采样，去抓", 0, OLD[0]), ("刚拿起来就起滑；滑的时候正好采样，拿着走", 3, OLD[1])):
        r, z = act_out(what), act_out(what, WALK)
        lo, hi = r["slide_step"][[0, -1]]
        n = [j for j, y in enumerate(r["meta"]["samples"]) if lo < y["step"] <= hi]
        ok(len(n) and all(np.abs(r["fed_things"][j, :, i, :2] - at).max() < 1e-6 for j in n), f"{what}：更新喂的离老地方远")
        ok(any(np.abs(z["fed_things"][j, 1, i, :2] - z["fed_things"][j, 0, i, :2]).max() > 0.002 for j in n), f"{what}：冻结的看不出它在动")
    # 滑的那一步，命令没有提前看到；下一步才不一样
    r, z = act_out("滑的时候正好采样，去抓"), plain_of("滑的时候正好采样，去抓")
    ok(wt.hs.same(r["action_cmd"][:3], z["action_cmd"][:3]) and not wt.hs.same(r["action_cmd"][3], z["action_cmd"][3]), "滑的那一步就看到了，或者下一步还没看到")
    # 过头了往回补：账最后凑到新的，中间反着加过
    r = act_out("已经多发过头，往回补")
    ok(r["walk_B"][11, 0] > 0.039 and abs(r["walk_B"][38, 0] + 0.01) < 1e-9 and (r["walk_a"][13:, 0] < -0.1).any(), "多发过头，没有往回补")
    # 拿起来那一刻正好采样：两帧都用新量的
    r = act_out("去抓的时候目的地动了，不认；拿起来那一刻正好采样")
    y = [j for j, v in enumerate(r["meta"]["samples"]) if v["step"] == 9]
    ok(len(y) == 1 and np.abs(r["fed_things"][y[0], 1, 3, :2] - r["fed_things"][y[0], 0, 3, :2]).max() < 1e-7 and np.abs(r["fed_things"][y[0], 0, 3, :2] - OLD[1]).max() < 1e-6, "拿起来那一刻，两帧减的不是同一个新量的")
    return bad


# ======================================================================
# 跑的时候就弄错：把 again.py 的源码改一处再跑
# ======================================================================
SOURCE = Path(ag.__file__).read_text()
TAKES = "from cerebel.evaluation.again_design import AGAIN, DEAD, NEAR, NEXT, PIECES\n"


def mutant(*pairs):
    """两道门照现在（可能改小了）的数。"""
    s = SOURCE.replace(TAKES, TAKES.replace("NEAR, NEXT, ", "") + "from cerebel.evaluation.again import NEAR, NEXT\n")
    for a, b in pairs:
        if s.count(a) != 1:
            raise ValueError(f"源码里有 {s.count(a)} 处：{a}")
        s = s.replace(a, b)
    m = types.ModuleType("again_mutant")
    exec(compile(s, "again_mutant", "exec"), m.__dict__)
    return m


LEDGER, SENT, WHEN, GATE, SLID, POINT, BEFORE, WHOLE, FEED, REAL, BIG, STOPPED = "命令和账", "送进环境的", "什么时候换、什么时候不加", "门和认", "滑", "控制器的点", "滑以前", "整局逐位相同", "喂的五样", "真的历史、当前状态", "策略原来的超过 ±1", "停"
GRAB_DOOR, CARRY_DOOR = 'if self.door and (self.grip > 0 or np.linalg.norm(state["eef_pos"] - held) < NEAR):', "if self.door and (self.over is not None or np.linalg.norm(held - goal) < NEXT):"
LEARNED, TAUGHT = "        self.news.append([which, self.step, off.tolist()])\n", "                self.learn(GOAL, goal, self.away[-1])\n"
DUE, GIVEN = "stop is None and start < s <= start + PIECES", "        return tap.mid\n"
PUSHED = "        if self.slide_went[-1]:\n            self.slide_push(s)\n        self.slide_fresh = True\n        state = self.scene.step(cmd)\n"
PEEK = "    # ---------------- 走完一步 ----------------\n    def observe(self, state):\n        was, many"
CUT, NEAR_BY, ACT = "滑到一半合爪；合过又张开，不再接着滑", "拿着的离目的地十三厘米，还不算近", "刚拿起来就起滑；滑的时候正好采样，拿着走"
GET, GRABBED = "滑的时候正好采样，去抓", "去抓的时候目的地动了，不认；拿起来那一刻正好采样"
MUTANTS = (                                                         # (弄错了什么, 改哪几处, 该抓住的那一条, 在哪个剧本、哪个编号上试)
    ("去抓的没关门", ((GRAB_DOOR, "if False:"),), GATE, "门关以后又动"), ("拿着走的没关门", ((CARRY_DOOR, "if False:"),), GATE, "滑到一半，拿着的近了"), ("门关了又开", ((GRAB_DOOR, 'if not self.door and self.grip <= 0 and np.linalg.norm(state["eef_pos"] - held) >= NEAR:\n                self.door = True\n            ' + GRAB_DOOR),), GATE, "近了又离开，门不再开"),
    ("换门那一步没看 100 毫米", (("            if self.over is not None or np.linalg.norm(held - goal) < NEXT:\n", "            if self.over is not None:\n"),), GATE, "一拿起来就已经近了"), ("拿起来以后还拿 150 毫米去比", ((CARRY_DOOR, CARRY_DOOR.replace("NEXT", "NEAR")),), GATE, NEAR_BY), ("NEAR 和 NEXT 弄反", (("COLUMNS = (", "NEAR, NEXT = NEXT, NEAR\nCOLUMNS = ("),), GATE, NEAR_BY),
    ("只看水平距离", ((GRAB_DOOR, GRAB_DOOR.replace('np.linalg.norm(state["eef_pos"] - held)', 'np.hypot(*(state["eef_pos"] - held)[:2])')),), GATE, "手在正上方三十厘米，不算近"), ("门关了还在认", (("            if self.door and np.hypot(held[0]", "            if np.hypot(held[0]"),), GATE, "门关以后又动"), ("动了多少都算", (("held[1] - self.seen[1]) > DEAD", "held[1] - self.seen[1]) > 0"),), GATE, "动了正好一毫米不算"), ("动了五毫米以上才算", (("held[1] - self.seen[1]) > DEAD", "held[1] - self.seen[1]) > 0.0051"),), GATE, GET), ("换的时候，上次认的还是要抓的", (("            self.seen, self.door = goal[:2].copy(), True\n", "            self.door = True\n"),), GATE, "拿起来五步以后起滑"),
    *((f"认的时候清了 {c}", ((LEARNED, LEARNED + f"        self.{c} = np.zeros(2)\n"),), LEDGER, GET) for c in "BwS"), ("认了，要凑到的没换", (("        self.seen, self.aim = at[:2].copy(), off\n", "        self.seen = at[:2].copy()\n"),), LEDGER, GET), ("认的时候只改了目标，没改减数", (("                self.o = self.off_thing(state)\n                self.learn(THING, held, self.o)\n", "                self.learn(THING, held, self.off_thing(state))\n"),), FEED, GET), ("这一帧记的那份减数没有跟着换", (("                self.marks[-1] = (self.S, self.o)\n", ""),), FEED, GET),
    ("目的地的减数没有跟着换", (("        self.goals.append(self.away[-1])\n", "        self.goals.append(self.away[min(1, len(self.away) - 1)])\n"),), FEED, ACT), ("目的地两帧减了同一个", (("self.marks, self.goals):", "self.marks, [self.goals[-1]] * 2):"),), FEED, ACT), ("认的时候，两帧的减数都换了", ((TAUGHT, TAUGHT + "                self.goals = deque([self.away[-1]], maxlen=2)\n"),), FEED, ACT), ("拿起来那一刻，一帧旧、一帧新", (("            self.goals = deque([self.away[-1]], maxlen=2)           # 前一帧也换成新的\n", ""),), FEED, GRABBED),
    ("把人为挪的向量告诉了它", (("        self.seen, self.aim = at[:2].copy(), off\n", "        self.seen, self.aim = at[:2].copy(), self.first + self.cheat\n"), (GIVEN, "        tap.mid.cheat = scene.slide_piece[:2] * PIECES\n" + GIVEN)), LEDGER, GET), ("先认再执行：出命令以前就看到了这一步的滑", ((PEEK, "    def act(self):\n        if self.changed is None and self.door and self.scene.slide_due(self.step + 1):\n            self.aim = self.aim + self.scene.slide_piece[:2]\n        return super().act()\n\n" + PEEK), (GIVEN, "        tap.mid.scene = scene\n" + GIVEN)), LEDGER, GET),
    ("合过爪又接着滑", ((DUE, DUE.replace("stop is None and ", "")),), SLID, CUT), ("张过爪还接着滑", (("self.slide_lift + self.slide_after, self.slide_let)", "self.slide_lift + self.slide_after, None)"),), SLID, "张了又合，不再接着滑"), ("停滑看了这一步正要发的命令", (("self.slide_went.append(self.slide_due(s))", "self.slide_went.append(self.slide_due(s) and not (cmd[6] > 0 if self.slide_what == THING else cmd[6] < 0))"),), SLID, CUT), ("早滑一步", ((DUE, DUE.replace("start < s <= start", "start <= s < start")),), SLID, GET), ("晚滑一步", ((DUE, DUE.replace("start < s <= start + PIECES", "start + 1 < s <= start + PIECES + 1")),), SLID, GET), ("多滑一段", ((DUE, DUE + " + 1"),), SLID, GET), ("少滑一段", ((DUE, DUE + " - 1"),), SLID, ACT),
    ("平移放在执行以后", ((PUSHED, "        self.slide_fresh = True\n        state = self.scene.step(cmd)\n        if self.slide_went[-1]:\n            self.slide_push(s)\n            state = self.scene._state()\n"),), SLID, GET), ("平移带了高度", (("vector[1], 0.0]) / PIECES", "vector[1], 1e-5]) / PIECES"),), SLID, GET), ("向量的两个数弄反", (("[vector[0], vector[1], 0.0]", "[vector[1], vector[0], 0.0]"),), SLID, GET), ("滑错了东西", (("a and ad.moved(k, a), task", "a and ad.JOBS[k].goal, task"),), SLID, GET), ("滑的那一层把拿起来认早了", ((" > ad.LIFT and q[0]", " > 0.01 and q[0]"),), SLID, (GOAL, 9, 3)), ("控制器的点，看的不是那个点", (("np.array(sim.data.site_xpos[site])", "np.array(sim.data.site_xpos[site]) + 2e-12"),), POINT, GET),
    ("冻结的那支也认了", (('(cls if task["way"] == AGAIN else wk.Walk)', "cls"),), GATE, "冻结"), ("拿错了别的编号的向量", (), SLID, "别的向量"), ("拿成了更新的那支，却记成冻结", (('(cls if task["way"] == AGAIN else wk.Walk)', "cls"), ('tap.mid.heard() if task["way"] == AGAIN else None', "None")), GATE, "冻结"), ("更新的那支其实是冻结的", (('(cls if task["way"] == AGAIN else wk.Walk)(inner', '(type("Half", (cls,), {"follow": lambda self, state, was: None}))(inner'),), GATE, GET))


def fault(i):
    """第 i 种 → 抓住的是哪几条。先照对的走一遍，对的不能有问题。"""
    _, pairs, _, where = MUTANTS[i]
    if isinstance(where, tuple):
        a, k, e = where
        x = lined(a, k, e, AGAIN)
        with door():
            ok = audit(x, play(task_of(x), vector(a, k, e)))[0]
            return audit(x, play(task_of(x), vector(a, k, e), how=mutant(*pairs)))[0] if not ok else set()
    what, way = (GET, WALK if where == "冻结" else AGAIN) if where in ("冻结", "别的向量") else (where, AGAIN)
    if judge(what, act_out(what, way), way)[0]:
        return set()
    return judge(what, act_out(what, way, mutant(*pairs), (0.05, 0.0) if where == "别的向量" else None), way)[0]


# ======================================================================
# 记录被改了
# ======================================================================
def data_faults():
    """[(弄错了什么, 哪一局：剧本或者 (哪一项), 哪一支, 怎么改, 该抓住的)]"""
    tiny = lambda v: np.nextafter(v, np.asarray(np.inf, np.asarray(v).dtype))
    cell = lambda key, at, how=tiny: lambda r: r[key].__setitem__(at, how(r[key][at]))
    meta = lambda f: lambda r: f(r["meta"])
    off = lambda v: not v
    A, W, bowl, still = AGAIN, WALK, 10, "滑以前就自己动过"
    out = [(f"{say}差末位", what, A, cell(f"again_{c}", at), rule) for say, c, at, what, rule in (("认的在哪", "seen", (5, 1), GET, GATE), ("要凑到的", "aim", (5, 0), GET, GATE), ("一帧的目的地减数", "goal", (12, 0), ACT, GATE), ("采样时的减数", "used", (2, 1, 0), ACT, GATE))]
    out += [("门开没开差一步", GET, A, cell("again_open", 38, off), GATE), ("少记一次认", GET, A, cell("again_new", 5, off), GATE), ("门关的步", GET, A, meta(lambda m: m["heard"]["shut"][0].__setitem__(1, 39)), GATE), ("门为什么关", CUT, A, meta(lambda m: m["heard"]["shut"][0].__setitem__(2, NEAR_)), GATE), ("认成多少差末位", GET, A, meta(lambda m: m["heard"]["news"][2][2].__setitem__(0, float(tiny(m["heard"]["news"][2][2][0])))), GATE), ("认的 D2 少一个", ACT, A, meta(lambda m: m["walk"]["D2"].pop()), WHEN)]
    out += [("滑没滑，少标一步", GET, A, cell("slide_on", 4, off), SLID), ("第几步滑的", GET, A, cell("slide_step", 0, lambda v: v + 20), SLID), ("平移以前，那样东西的位置差末位", GET, A, cell("slide_before", (3, bowl)), SLID), ("平移以后差末位", GET, W, cell("slide_after", (3, bowl + 1)), SLID), ("平移以后，朝向动了", GET, A, cell("slide_after", (3, bowl + 4)), SLID), ("平移以后，高度动了", GET, A, cell("slide_after", (3, bowl + 2)), SLID), ("平移以后，速度不是 0", GET, A, cell("slide_after", (3, 51), lambda v: 1e-9), SLID), ("平移以后，别的东西动了", GET, W, cell("slide_after", (3, bowl + 7)), SLID), ("平移以后，机器人动了", GET, A, cell("slide_after", (3, 2)), SLID),
            ("一段多少差末位", GET, A, meta(lambda m: m["slid"]["piece"].__setitem__(0, float(tiny(m["slid"]["piece"][0])))), SLID), ("滑了几段", GET, A, meta(lambda m: m["slid"].update(pieces=9)), SLID), ("为什么停", CUT, A, meta(lambda m: m["slid"].update(why=OVER_)), SLID), ("滑的那一层认的第几步拿起来", ACT, A, meta(lambda m: m["slid"].update(lift=9)), SLID), ("滑的是哪样", GET, A, meta(lambda m: m["slid"].update(name="plate_1")), SLID), ("没滑的却有一次平移", "拿着走的时候目的地自己动了", A, lambda r: r.update(slide_step=np.array([5], np.int16)), SLID), ("平移少记了一次", GET, A, lambda r: r.update(slide_after=r["slide_after"][:-1]), SLID)]
    out += [("控制器的点差 2e-9 毫米", GET, A, cell("again_point", (7, 1), lambda v: v + 2e-12), POINT), ("控制器的点，滑的那一步早了一小拍", GET, W, cell("again_point", (3, 2), lambda v: v + 1e-6), POINT), ("控制器的目标偏了 3 毫米", GET, A, cell("goal_pos", (8, 0), lambda v: v + 0.003), POINT)]
    out += [("滑以前有一行状态差末位", "滑到一半，拿着的近了", A, cell("state_obj_quat", (4, 1, 2)), BEFORE), ("滑第一段那一步的命令差末位", ACT, W, lambda r: [r[c].__setitem__((8, 4), tiny(r[c][8, 4])) for c in ("walk_raw", "action_cmd", "walk_sent", "action_policy")], BEFORE), ("滑以前采的样，随机流不同", GET, A, meta(lambda m: m["samples"][0].update(noise="x")), BEFORE), ("滑以前喂的不同", still, A, meta(lambda m: m["feeds"][0].update(sites="x")), BEFORE), ("自己认过以前的状态差末位", still, A, cell("state_eef_pos", (10, 0)), BEFORE), ("整局该相同的，最后一行差末位", "去抓的时候目的地动了，不认；拿起来那一刻正好采样", A, cell("state_eef_pos", (-1, 0)), WHOLE), ("冻结、不滑的，meta 多了一项", "一直没拿起来", W, meta(lambda m: m.update(别的=1)), WHOLE), ("冻结、不滑的，结束原因", "一直没拿起来", W, meta(lambda m: m.update(finish="x")), WHOLE), ("后来有一次采样的随机流不同", GET, A, meta(lambda m: m["samples"][-1].update(noise="x")), "随机流"), ("起点，爪子的内部目标差末位", GET, A, cell("gripper_action_start", (0,)), "起点")]
    out += [(f"账里的 {c} 差末位", GET, A, cell(f"walk_{c}", (20, 1)), LEDGER) for c in "uaBwS"] + [("门口抄的差末位", GET, A, cell("walk_sent", (20, 0)), SENT), ("记的第几步换", ACT, A, meta(lambda m: m["walk"].update(changed=9)), WHEN), ("冻结的那支有了更新的记录", GET, W, meta(lambda m: m.update(heard={"shut": [], "news": []})), GATE), ("喂的东西差末位", GET, A, cell("fed_things", (1, 1, 0, 0)), FEED), ("叫模型以后真的历史变了", GET, A, meta(lambda m: m["calls"][-1].update({"hist after": "x"})), REAL), ("策略原来的有一步超过 1", GET, A, cell("walk_raw", (-1, 0), lambda v: np.float32(1.01)), BIG), ("有一步记成停着的", GET, A, cell("held", 30, lambda v: 1), STOPPED),
            ("认的在哪有坏数", GET, A, cell("again_seen", (-1, 0), lambda v: np.nan), "非有限数"), ("平移以前有坏数", GET, W, cell("slide_before", (0, 0), lambda v: np.inf), "非有限数"), ("少一行", GET, A, lambda r: r.update(again_open=r["again_open"][:-1]), "长度"), ("少一次采样的减数", ACT, A, lambda r: r.update(again_used=r["again_used"][:-1]), "长度"), ("少一行控制器的点", GET, W, lambda r: r.update(again_point=r["again_point"][:-1]), "长度")]
    return out


def data_fault(i):
    _, what, way, f, _ = data_faults()[i]
    rec = ws._copy(act_out(what, way))
    if judge(what, rec, way)[0]:
        return set()
    f(rec)
    return judge(what, rec, way)[0]


# ======================================================================
# 数法的手算例子
# ======================================================================
def toy(k=9, T=100, close=20, lift=30, leave=60, a=None, at=(), piece=(0.0, 0.0), push=None, cmd=None, hand=None, events=(), hits=(), why=None, **kw):
    """手写的一个记录：N 的那种，另加命令、手的路、滑的那几步。at：哪几步滑；push(第几行)：那样东西另外自己动多少。手一直离得远。"""
    r = ws.toy(k=k, T=T, close=close, lift=lift, leave=leave, **kw)
    j, old_ = ad.JOBS[k], ad.JOBS[k].old
    if cmd is not None:
        r["action_cmd"][:, :3] = cmd
    r["state_eef_pos"] = np.array([hand(s) for s in range(T + 1)], float) if hand else np.tile([0.0, 3.0, 0.0], (T + 1, 1))
    who = OBJECTS.index(j.thing if a == THING else j.goal) if a else None
    r["state_obj_pos"][:, OBJECTS.index(j.thing), :2] += np.array(old_[0])
    if not j.sites:
        r["state_obj_pos"][:, OBJECTS.index(j.goal), :2] += np.array(old_[1]) + ([0.0, 0.5] if k == 7 else 0.0)
    for s in at:
        r["state_obj_pos"][s:, who, :2] += piece
    if push:
        r["state_obj_pos"][:, who, :2] += np.array([push(s) for s in range(T + 1)], float)
    raw = np.zeros((T, 7), np.float32)
    raw[:, 6] = r["action_cmd"][:, 6]
    blank = np.zeros((len(at), 79))
    c = st_cols(ad.moved(k, a)) if a else slice(0, 3)
    before, after = blank.copy(), blank.copy()
    for n, s in enumerate(at):
        before[n, c] = r["state_obj_pos"][s - 1, who]
        after[n, c] = before[n, c] + [*piece, 0.0]
    r |= {"walk_raw": raw, "slide_step": np.array(at, np.int16), "slide_before": before, "slide_after": after}
    r["meta"] |= {"events": [{"kind": "stalled", "step": s} for s in events], "slid": {"piece": [*piece, 0.0], "hits": [list(h) for h in hits], "why": why, "name": a and ad.moved(k, a)}}
    return r


def st_cols(name):
    return slice(*gt.st.COLS[name, "位置"])


arm_ = lambda a=None, follow=True, **kw: (lambda r: gt.arm(r, gt.replay(r, follow) if a else None, a))(toy(a=a, **kw))


def by_hand(_=None):
    """一支一份、进展小的线、连着碰几步，都拿手算得出的例子对。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    push_x = lambda n=80, v=1.0: np.tile([v, 0.0, 0.0], (n, 1))
    # 进展小：手一直不动，第 10 步起每一步都算，第 29 步报；窗里有停着的步就从头数
    slow = lambda **kw: gt.slow(toy(**{"T": 80, "close": 5, "lift": None, "leave": None, "cmd": push_x(), **kw}))
    ok(slow() == (29, None), "手不动，第 29 步报")
    ok(slow(stops=((14, 1),))[0] == 44 and slow(stops=((0, 10),), close=15)[0] == 39, "窗里有停着的步：不算，从头数")
    grip = lambda n: (lambda r: (r["action_cmd"][:, 6].__setitem__(slice(n - 1, None), -1.0), gt.slow(r))[1])(toy(T=80, close=5, lift=None, leave=None, cmd=push_x(), events=(35,)))
    ok(grip(29) == (None, None) and grip(30) == (29, None) and grip(35)[1] is None and grip(36) == (29, 35), "从张爪那一步起不报")
    ok(slow(close=None)[0] == 29, "一直没合过就一直看；开局张着的不算")
    ok(slow(own=28)[0] is None and slow(own=29)[0] == 29 and slow(own=34, events=(35,))[1] is None and slow(own=35, events=(35,))[1] == 35, "此前已经成功的不算")
    ok(slow(cmd=push_x(v=0.125))[0] == 29 and slow(cmd=push_x(v=0.1249))[0] is None, "本该走 15 毫米以上才算")
    walk_ = lambda share: slow(hand=lambda s: (0.012 * share * s, 0.0, 0.0))[0]
    ok(walk_(0.25) is None and walk_(0.19) == 29 and walk_(-0.5) == 29, "朝那边走了不到两成，有符号")
    ok(slow(hand=lambda s: (0.0, 0.01 * s, 0.0))[0] == 29, "往旁边走不算朝那边走")
    # 连着碰几步
    hit = lambda steps, b=ws.TOP: [(b, n) for n in steps]
    x = arm_(arm_at=hit([3, 4, 8, 9, 10, 25, 31, 32, 59, 60]) + hit([5], ws.RACK))
    ok(x["run one"] == {"柜子": [3, 8, 10], "酒架": [1, 5, 5]} and x["run two"] == {"柜子": [2, 31, 32]}, f"连着几步、从哪到哪，两段分开 {x['run one'], x['run two']}")
    ok(arm_(arm_at=hit([19, 20]), lift=None, leave=None)["run one"] == {"柜子": [1, 19, 19]} and arm_(lift=None, leave=None)["run two"] is None, "到合爪那一步以前为止")
    # 去抓：第 11～20 步滑 5 厘米。更新一步步跟，冻结差 5 厘米
    G = dict(a=THING, T=80, close=40, lift=None, leave=None, at=range(11, 21), piece=(0.003, 0.004), why=FULL)
    x, y = arm_(**G), arm_(follow=False, **G)
    B, w, S, aim, here = 0.0, 0.0, 0.0, 0.0, None                   # 一条直线上走，另算一遍：每步最多多发 5.4 毫米
    for n in range(1, 40):
        d = min(0.0054, aim - B)
        B, w = B + d, 0.6 * w + 0.4 * d
        S, aim = S + w, 0.005 * min(10, max(0, n - 10))
        here = n if here is None and n >= 20 and abs(aim - S) < 0.001 else here
    ok(abs(x["lag"] - 1000 * abs(0.05 - S)) < 1e-9 and x["arrive"] == here - 10 and (x["pieces"], x["first"], x["news"], x["event"]) == (10, 11, 10, 40), f"更新：还差、第几步到 {x['lag'], x['arrive'], here}")
    ok(abs(y["lag"] - 50) < 1e-9 and y["arrive"] is None and y["door"] is None and y["news"] == 0, "冻结：差 5 厘米，一直没到")
    ok(x["door"] == [40, CLOSED] and x["through"] == 10, "门")
    late = arm_(**G, push=lambda s: (0.1 * (s >= 40), 0.0))
    ok(abs(late["lag"] - x["lag"]) < 1e-9, "取合爪那条命令执行以前的状态")
    ok(abs(arm_(**G, push=lambda s: (0.02 * (s >= 30), 0.0), follow=False)["lag"] - 1000 * float(np.hypot(0.05, 0.04))) < 1e-9, "真的偏差：那样东西这时真的在哪，不只看滑了多少")
    ok(arm_(**{**G, "close": None})["lag"] is None and arm_(**{**G, "close": None})["event"] is None, "没有那件事的不算")
    z = arm_(**{**G, "at": range(11, 14), "close": 13, "why": SHUT_})
    ok((z["pieces"], z["why"], z["through"], z["news"]) == (3, SHUT_, 3, 2) and z["arrive"] is None, f"滑到一半合爪 {z['through'], z['news'], z['arrive']}")
    early = arm_(**{**G, "piece": (0.00009, 0.0)})                  # 一共不到 1 毫米，差一直不到 1 毫米
    ok((early["arrive"], early["news"]) == (10, 0), "滑完那一步起才算到")
    # 拿着走
    C = dict(k=9, a=GOAL, T=90, close=10, lift=20, leave=60, at=range(21, 31), piece=(0.0, 0.005), why=FULL)
    x = arm_(**C)
    ok((x["changed"], x["over"], x["event"]) == (20, 60, 60) and x["door"] == [60, OPENED] and x["news"] == 10 and x["lag"] < 0.01, f"拿着走：数到永久不加那一步 {x['door'], x['lag']}")
    ok(abs(x["pushed"]) < 1e-9 and abs(arm_(**C, push=lambda s: (0.03 * (s >= 70), 0.0))["pushed"] - 30) < 1e-9, "目的地自己被推多远：滑掉的减掉")
    h = arm_(**C, hits=[(), (gt.ROBOT_ROOT,), ("wall",), *[()] * 7])
    ok((h["robot"], h["other"]) == (True, True) and (x["robot"], x["other"]) == (False, False) and not arm_(**C, hits=[(gt.ROBOT_ROOT,)] + [()] * 9)["other"], "滑的时候碰着机器人、碰着别的")
    r = toy(**C)
    r["slide_before"][5, st_cols("plate_1")] += [0.0003, 0.0004, 0.0]
    ok(abs(gt.arm(r, gt.replay(r, True), GOAL)["drift"] - 0.5) < 1e-6, "两次平移之间自己走掉的")
    return bad


BASE_ARM = {"success": True, "at": 60, "close": 20, "lift": 30, "leave": 60, "five": wt.FIVE[4], "kind": None, "fell": False, "bump": False, "ever": False, "pushed": None, "one": [], "two": [], "held": [], "empty": False, "run one": {}, "run two": {}, "line": None, "stall": None}
BASE_MINE = {"changed": 30, "over": 60, "event": 20, "lag": 1.0, "arrive": 12, "pieces": 10, "first": 11, "why": FULL, "door": [18, NEAR_], "through": 10, "news": 10, "robot": False, "other": False, "drift": 0.0}


def rows_of(change=lambda a, i, w, k, e: {}, many=400):
    """手写的每个编号一行：每一支都一样，照 change(场景, 第几档, 哪一支, 指令, 编号) 改几项；给 None 就是摆不成。start、here 是 N 的两支。"""
    when, out = gt.times()[0], []
    for k in gt.INSTR:
        for e in range(many):
            arms = {HERE: BASE_ARM | change(HERE, 0, "here", k, e)}
            for a, kk in gt.CELLS:
                if kk == k:
                    for i in range(3):
                        for w in (AGAIN, WALK):
                            if (i, w) == (0, AGAIN) or e < gt.FEW:
                                c = change(a, i, w, k, e)
                                arms[gt.arm_of(a, when[a][i], w)] = None if c is None else BASE_ARM | BASE_MINE | c
                    c = change(a, 0, "start", k, e)
                    arms[gt.start_of(a)] = None if c is None else BASE_ARM | c
            out.append({"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms, "old": {}, "offset": {a: [0.0, -15.0 if e % 2 else -14.9] for a in (THING, GOAL)}, "landed": [], "still": []})
    return out


def whole_report(_=None):
    """整张报表：五条的线正好碰着、分母、用谁当对照、哪几个编号、排最久的几局、预测，都拿手算得出的例子对。"""
    bad, when = [], gt.times()[0]
    ok = lambda cond, what: None if cond else bad.append(what)
    R_of = lambda *a, **kw: gt.report(rows_of(*a, **kw), when)
    # 正好碰线：每个起点 10 个编号救回一个，差正好 +10；20 个丢一个，正好 −5；50 个多碰倒一个，正好 +2
    pick, tiny = gt.picks(), gt.Fraction(1, 10 ** 12)
    with mock.patch.object(gt, "FEW", 10 ** 9):
        ten = wt.contrast(rows_of(lambda a, i, w, k, e: {"success": w == AGAIN or e >= 50}, 500), gt.pair(gt.GRAB, lambda a: "thing10_again", lambda a: "thing10_walk"), pick)
    five = wt.contrast(rows_of(lambda a, i, w, k, e: {"success": w != AGAIN or e >= 50}, 1000), gt.pair(gt.CARRY, lambda a: "goal00_again", gt.start_of), pick)
    two = wt.contrast(rows_of(lambda a, i, w, k, e: {"bump": w == AGAIN and e < 50}, 2500), gt.pair(gt.CELLS, lambda a: gt.arm_of(a, when[a][0], AGAIN), gt.start_of), pick, "bump")
    ok((ten["lo"], ten["hi"]) == (10, 10) and not gt.passes(ten, "一") and not gt.passes(ten, "二") and (five["lo"], five["hi"]) == (-5, -5) and not gt.passes(five, "三") and not gt.passes(five, "四") and (two["lo"], two["hi"]) == (2, 2) and not gt.passes(two, "五"), "正好 +10、−5、+2：没过")
    ok([gt.passes({"lo": gt.Fraction(gt.LINE[i]) + d, "hi": gt.Fraction(gt.LINE[i]) - d}, i) for i in gt.LINE for d in (tiny, 0, -tiny)] == [True, False, False] * 5 and not gt.passes({"lo": None, "hi": None}, "五"), "差一点点就过；碰线、没有区间都没过")
    x = wt.contrast(rows_of(lambda a, i, w, k, e: {"success": w != AGAIN or e % 50 != 7}), gt.pair(gt.CARRY, lambda a: "goal00_again", gt.start_of), pick)["each"]["goal #9"]
    ok((x["lost"], x["flip"]) == (8, 1) and x["p"] == 2 / 2 ** 8, "同一个起点丢 8 个：翻符号是一整簇，McNemar 是 8 个")
    ok([gt.passes({"lo": gt.Fraction(v), "hi": gt.Fraction(v)}, i) for i, v in (("一", 9), ("二", 11), ("三", -4), ("四", -6), ("五", 1), ("五", 3))] == [False, True, True, False, True, False], "五条各用各的线")
    # 哪几个编号、和谁比、摆不成的
    lost = lambda a, k, e: (a, k) == (THING, 1) and e in (112, 145, 371)
    R = R_of(lambda a, i, w, k, e: None if lost(a, k, e) else {"success": e >= 200 if w == AGAIN and i == 0 else w != "here" and e % 4 > 0})
    T = R["tests"]
    ok((T["一"]["n"], T["二"]["n"], T["三"]["n"], T["四"]["n"], T["五"]["n"]) == (598, 400, 1197, 800, 1997) and T["一"]["a"] == 0 and T["三"]["a"] == 599, f"第一、二条只用前 200 个，摆不成的不进分母 {[T[i]['n'] for i in gt.LINE]}")
    ok(T["三"]["b"] == 898 and T["三"]["each"]["thing #1"]["b"] == 298, f"第三条拿一开始就挪好的比，不是原位的 {T['三']['b']}")
    ok(all(T[f"{w} {gt.PLACE[a]} {x}"]["n"] == (598 if a == THING else 400) for w in gt.LEVELS[1:] for a in (THING, GOAL) for x in ("更新 − 冻结", "更新 − 一开始就挪好的", "更新 − 主要的更新")), "晚的两档只用前 200 个")
    W = R["won"]["thing #1"]
    ok((W["主要的 更新"]["n"], W["主要的 更新 前"]["n"], W["更晚 更新"]["n"], W["N 原位"]["n"]) == (397, 198, 198, 400) and R["time"]["thing #1 主要的 again"]["five 摆不成"] == 3 and R["time"]["thing #1 主要的 walk"]["five 摆不成"] == 2 and sum(R["time"]["thing #1 主要的 again"][f"five {x}"] for x in wt.FIVE) == 400, "五类加起来是清单的全部")
    # 五条各算各的
    R = R_of(lambda a, i, w, k, e: {"success": not (w == WALK and a == THING) and not (w == AGAIN and i == 0 and (a, k) == (GOAL, 7) and e % 4 == 0), "bump": w == AGAIN and (a, k) == (THING, 7) and e < 200})
    ok(R["ok"] == {"一": True, "二": False, "三": True, "四": False, "五": False} and R["tests"]["五"]["diff"] == 10 and R["tests"]["四"]["diff"] == gt.Fraction(-25, 2), f"五条各算各的 {R['ok']}")
    c = R["tests"][gt.KNOCK]
    ok((c["n"], c["a"], c["b"], c["won"]) == (1000, 200, 0, 200) and c["diff"] == 20, f"碰倒的也和冻结配一遍，前 200 个 {c['n'], c['a']}")
    ok([y[0] for y in gt.reading(R)] == ["第二条没过", "第五条没过"], "照第 7 节怎么读")
    R = R_of(lambda a, i, w, k, e: {"success": w != WALK and not (w == AGAIN and a == GOAL and e % 8 == 0)})
    ok([y[0] for y in gt.reading(R)] == ["一、二过，四没过"] and gt.reading(R_of(lambda a, i, w, k, e: {"success": w != WALK}))[0][0] == "五条都过", "照第 7 节怎么读：救得回来，没证明赶得上")
    # 还差多少、门、为什么停
    R = R_of(lambda a, i, w, k, e: {"lag": 5.0 if e < 10 else 5.1 if e < 30 else 10.0 if e < 40 else 11.0, "through": 10 if e < 50 else 4 if e < 60 else 0, "arrive": None if e < 7 else 12} | ({"event": None, "lag": None} if e >= 100 else {}) | ({"pieces": 0, "first": None, "arrive": None} if e >= 150 else {}))
    x = R["time"]["goal #9 更晚 again"]
    ok((x["n"], x["event"], x["in 5"], x["in 10"], x["through"], x["half way"], x["before"], x["started"], x["arrive"], x["missed"]) == (200, 100, 10, 40, 50, 10, 140, 150, 143, 7), f"不超过 5、10 毫米；滑满了、一半、还没滑；到了没有 {x['in 5'], x['through'], x['missed']}")
    # 路上配对、连着碰得最久
    def meet(a, i, w, k, e):
        if (a, k) != (GOAL, 7) or i:
            return {}
        run = {(AGAIN, 5): 9, (AGAIN, 6): 3, (WALK, 6): 40, ("start", 6): 1, (AGAIN, 8): 7, (AGAIN, 9): 50}.get((w, e), 2)
        return {"two": ["柜子"] if e < (30 if w == AGAIN else 20) and (w, e) not in (("start", 9), (WALK, 9)) else [], "run two": {"柜子": [run, 40, 40 + run - 1]} if e < (30 if w == AGAIN else 20) and (w, e) not in (("start", 9), (WALK, 9)) else {}, "lift": None if (w, e) == (AGAIN, 300) else 30}
    R = R_of(meet)
    a, b = R["road"]["对一开始就挪好的"]["goal #7"]["第二段"], R["road"]["对冻结"]["goal #7"]["第二段"]
    ok((a["n"], b["n"], a["柜子"], b["柜子"], a["只有另一支拿起来过"]) == (399, 200, {"both": 19, "more": 11, "less": 0}, {"both": 19, "more": 11, "less": 0}, 1), f"配两遍：400 个，前 200 个 {a['n'], b['n'], a['柜子']}")
    x, y = R["time"]["goal #7 主要的 again"], R["time"]["goal #7 主要的 walk"]
    ok((x["two 柜子"], x["lifted"], x["one 柜子"], y["two 柜子"], y["lifted"]) == (30, 399, 0, 19, 200), f"各自碰着几局 {x['two 柜子'], x['lifted'], y['two 柜子']}")
    p, q = R["long"]["对一开始就挪好的"]["goal #7"], R["long"]["对冻结"]["goal #7"]
    ok([v[0] for v in p] == [5, 8, 6] and [v[0] for v in q] == [6, 5, 8] and q[0][3] == "另一支" and q[0][5] == [40, 40, 79] and p[0][3] == "更新", f"按两支里较长的那一个排；只有一支碰过的不算 {[v[0] for v in p], [v[0] for v in q]}")
    # 酒瓶、两支滑得不一样、进展小、碰倒
    R = R_of(lambda a, i, w, k, e: ({"one": ["酒架"] if e < 11 else ["柜子"] if e < 40 else [], "success": e % 5 > 0, "line": 40 if e < 6 else None, "stall": 50 if e < 3 else None} if (a, k) == (THING, 2) and w == AGAIN else {}) | ({"pieces": 4} if (a, i, w, k, e) == (GOAL, 1, WALK, 9, 33) else {}) | ({"bump": e < 8, "ever": e < 20, "pushed": 20.0 if e < 4 else 3.0} if (a, w) == (GOAL, "start") else {}))
    B = R["bottle"]
    ok((B["往 −y 15 毫米以上 主要的 更新"]["n"], B["其余的 主要的 更新"]["n"], B["合起来 主要的 更新"]["先碰过"], B["合起来 主要的 更新"]["碰过没做成"], B["往 −y 15 毫米以上 主要的 冻结"]["n"]) == (200, 200, 40, 8, 100), "酒瓶：正好 15 毫米算进去；柜子、酒架碰过哪样都算")
    ok(R["uneven"] == [["goal #9", "晚一点", 33, [10, 11], [4, 11]]], f"两支滑得不一样的列出来 {R['uneven'][:2]}")
    x, y = R["time"]["thing #2 主要的 again"], R["time"]["goal #9 start"]
    ok((x["line"], x["line won"], x["stall"], x["stall won"], x["both"]) == (6, 4, 3, 2, 3) and (y["bump"], y["ever"], y["back"], y["pushed far"]) == (8, 20, 12, 4), "进展小、stalled 后来做成几局；碰倒又回来；20 毫米以上")
    # 预测
    say = {a: d for a, *_, d in gt.predictions(R)}
    ok(say["Claude 7"] == say["Astra 7"] == "成立", "报过的都在酒瓶那一格")
    told = lambda n, m: {a: d for a, *_, d in gt.predictions(R_of(lambda a, i, w, k, e: {"line": 40 if (a, i, w) == (THING, 0, AGAIN) and e < {2: n, 1: m}.get(k, 0) else None}))}["Claude 7"]
    ok([told(8, 2), told(79, 21), told(0, 0)] == ["成立", "不成立", "不成立"], "正好八成算对；一局都没报不算对")
    less = lambda share: {a: (v, d) for a, _, v, d in gt.predictions(R_of(lambda a, i, w, k, e: {"success": not (a == THING and i == 2 and w == AGAIN and e % 50 < share)}))}
    x = less(6)
    ok(x["Claude 6"] == ("+12.00", "成立") and x["Astra 6"][1] == "不成立" and less(7)["Astra 6"][1] == "成立" and less(21)["Claude 6"][1] == "不成立", f"第 6 条：第 10 步的减第 20 步的，正好 12 算对 {x['Claude 6']}")
    x = {a: d for a, *_, d in gt.predictions(R_of(lambda a, i, w, k, e: {"success": not (a == GOAL and w == AGAIN and e < 4)}))}
    ok(x["Claude 4"] == "成立" and x["Astra 4"] == "不成立" and x["Claude 1"] == "不成立", "连着写的都对才算")
    return bad


def counting(_=None):
    """数法的手算例子：一支一份，整张报表。"""
    bad = by_hand()
    with mock.patch.object(wt, "DRAWS", 200):                       # 整张报表的例子不靠重抽多少次，少抽一点
        return bad + whole_report()


# ======================================================================
# 数法错了：手算的例子要看得出
# ======================================================================
sub = lambda name, make: lambda: mock.patch.object(gt, name, make(getattr(gt, name)))
less = lambda name, v: lambda: mock.patch.object(gt, name, v)


def _row(change):
    """一支一份，改一项。change(一支, 记录, 账, 哪样)。"""
    return sub("arm", lambda real: lambda rec, x=None, a=None: change(real(rec, x, a), rec, x, a))


def _lag(shift):
    """还差多少取早、取晚一行。"""
    def f(y, rec, x, a):
        if a is None or y["event"] is None:
            return y
        off, S, r = gt.reach_of(rec, rec["meta"]["instr"])[a == GOAL], np.concatenate([np.zeros((1, 2)), x["S"]]), y["event"] - 1 + shift
        return dict(y, lag=1000 * float(np.hypot(*(off[r] - S[r]))))
    return _row(f)


def _tests(change):
    """五条的差换一种配法：change(rows) → 改过的 rows。"""
    return sub("tests", lambda real: lambda rows, when, pick: real(change(rows), when, pick))


def _swap(rows, a, b):
    """每一行里，把 a 那一支换成 b 那一支。"""
    return [dict(r, arms={**r["arms"], **({a: r["arms"][b]} if a in r["arms"] and b in r["arms"] else {})}) for r in rows]


COUNT_FAULTS = (("进展小：把停着的步算进窗", sub("slow", lambda real: lambda rec: real(dict(rec, held=rec["held"] * 0)))), ("进展小：连着 19 个窗就报", less("LONG", 19)), ("进展小：窗少看一步", less("WINDOW", 9)), ("进展小：一步本该走 13 毫米", less("REACH_MM", 13.0)), ("进展小：不到三成都算", less("SLOWLY", 0.3)), ("进展小：张过爪还接着报", sub("slow", lambda real: lambda rec: real(dict(rec, action_cmd=np.abs(rec["action_cmd"]) * [1, 1, 1, 1, 1, 1, 0] + np.eye(7)[6])))), ("进展小：此前已经成功的也算", sub("slow", lambda real: lambda rec: real(dict(rec, own=rec["own"] * 0)))),
                ("还差多少取命令执行以后", _lag(1)), ("还差多少取早一步", _lag(-1)), ("还差多少拿滑满以后的终点", _row(lambda y, rec, x, a: y if a is None or y["event"] is None or not y["pieces"] else dict(y, lag=1000 * float(np.hypot(*(gt.reach_of(rec, rec["meta"]["instr"])[a == GOAL][rec["slide_step"][-1]] + np.array(rec["meta"]["slid"]["piece"][:2]) * (gt.PARTS - y["pieces"]) - np.concatenate([np.zeros((1, 2)), x["S"]])[y["event"] - 1])))))), ("第几步到从开局数", _row(lambda y, *_: y if y.get("arrive") is None else dict(y, arrive=y["arrive"] + y["first"] - 1))), ("滑着的时候也算到", _row(lambda y, rec, x, a: y if y.get("arrive") is None else dict(y, arrive=min(y["arrive"], 1)))), ("到了的线用成 1 厘米", less("ARRIVED", 0.01)),
                ("目的地被推多远没有减掉滑的", sub("arm", lambda real: lambda rec, x=None, a=None: real(dict(rec, meta=dict(rec["meta"], slid=dict(rec["meta"]["slid"], piece=[0.0, 0.0, 0.0]))) if a else rec, x, a))), ("关门时滑了几段少数一段", _row(lambda y, *_: y if not y.get("through") else dict(y, through=y["through"] - 1))), ("连着碰几步多数一步", sub("longest", lambda real: lambda rec, a, b: {w: [v[0] + 1, *v[1:]] for w, v in real(rec, a, b).items()})), ("连着碰几步多看合爪那一步", sub("longest", lambda real: lambda rec, a, b: real(rec, a, b + 1))), ("碰着机器人的算成碰着别的", _row(lambda y, *_: dict(y, other=y["other"] or y["robot"]) if "other" in y else y)),
                ("5 毫米以内不含 5 毫米", less("NEAR_MM", 4.999)), ("碰线当成过", sub("passes", lambda real: lambda c, i: c["lo"] is not None and (c["hi"] <= gt.LINE[i] if i == "五" else c["lo"] >= gt.LINE[i]))), ("第五条看了下界", sub("passes", lambda real: lambda c, i: c["lo"] is not None and (c["lo"] if i == "五" else c["lo"]) * (1 if i != "五" else -1) > gt.LINE[i] * (1 if i != "五" else -1))), ("第一条的线拿成了 0", lambda: mock.patch.dict(gt.LINE, {"一": 0})), ("第一条只用了前 100 个", sub("tests", lambda real: lambda rows, when, pick: (lambda C, ok: ({**C, "一": wt.contrast(rows, gt.pair(gt.GRAB, lambda a: "thing10_again", lambda a: "thing10_walk"), pick, most=100)}, ok))(*real(rows, when, pick)))),
                ("第三条拿 N 的原位去比", _tests(lambda rows: _swap(rows, "start_thing", HERE))), ("第四条配成了冻结", _tests(lambda rows: _swap(rows, "start_goal", "goal00_walk"))), ("晚的两档拿 400 个去比", less("FEW", 10 ** 6)), ("摆不成的编号进了分母", lambda: mock.patch.object(wt, "pairs", lambda rows, k, a, b, key="success", most=None, least=0: [(r["start"], int((r["arms"].get(a) or {}).get(key, 0)), int((r["arms"].get(b) or {}).get(key, 0))) for r in rows if r["instr"] == k and r["episode"] < (most or 10 ** 9) and a in r["arms"] and b in r["arms"]])), ("最久的只按更新那支排", sub("leaning", lambda real: lambda P, most=3: {c: sorted(v, key=lambda y: (-y[4][0], y[0]))[:most] for c, v in real(P, 99).items()})), ("只有一支碰过的也列进最久的", sub("leaning", lambda real: lambda P, most=3: real({c: [(e, x, dict(y, **{"run two": {**{w: [0, 1, 0] for w in (x["run two"] or {})}, **(y["run two"] or {})}})) for e, x, y in g] for c, g in P.items()}, most))),
                ("第二段在只有一支拿起来的编号上也配", sub("road", lambda real: lambda P: real({c: [(e, dict(x, lift=x["lift"] or 1), dict(y, lift=y["lift"] or 1)) for e, x, y in g] for c, g in P.items()}))), ("酒瓶正好 15 毫米的没算进去", less("SIDE", -15.0001)), ("两支滑得不一样的，只看从第几步起", sub("uneven", lambda real: lambda rows, when: [v for v in real(rows, when) if v[3][1] != v[4][1]])), ("预测 6 的差反了", sub("predictions", lambda real: lambda R: real(dict(R, tests={k: dict(v, diff=-v["diff"]) if k.startswith("更晚 去抓 更新 − 主要") and v["diff"] is not None else v for k, v in R["tests"].items()})))), ("一局都没报也算对", sub("predictions", lambda real: lambda R: [[*v[:3], "成立"] if "一局都没报" in v[2] else v for v in real(R)])), ("翻符号没有按起点整簇", dict(ws.COUNT_FAULTS)["翻符号没有按起点整簇"]), ("五类重着数", sub("tail", lambda real: lambda g, asked: (lambda y: dict(y, **{f"five {wt.FIVE[0]}": 0}))(real(g, asked)))))


def count_fault(i):
    with COUNT_FAULTS[i][1]():
        return counting()


def known(records):
    """假的旧记录里，做成、进展小、stalled 该是几局：另写的一份，不用 again_stats 的 → 同 again_stats.KNOWN 的样子。"""
    won, slow, stall = {a: [0, 0] for a in (HERE, THING, GOAL)}, [0, 0], [0, 0]
    for r in records:
        m = r["meta"]
        if m.get("nowhere"):
            continue
        g, own, T, j = r["action_cmd"][:, 6].tolist(), [i + 1 for i, v in enumerate(r["own"].tolist()) if v == 1], len(r["own"]), int(m["way"] == ALIGN)
        if not j:
            won[m["layout"]][0] += bool(own)
            won[m["layout"]][1] += 1
        shut = next((s for s in range(1, T + 1) if g[s - 1] > 0), T + 1)
        end = next((s for s in range(shut, T + 1) if g[s - 1] < 0), T + 1)
        c, H = np.cumsum(np.vstack([np.zeros(3), np.clip(r["action_cmd"][:, :3], -1, 1)]), 0), r["state_eef_pos"]
        low = [False] * (T + 1)
        for s in range(10, T + 1):
            v = 0.012 * (c[s] - c[s - 10])
            low[s] = np.sqrt(v @ v) >= 0.015 and (H[s] - H[s - 10]) @ v < 0.2 * (v @ v) and max(r["held"][s - 10: s]) == 0
        line = next((s for s in range(29, T + 1) if all(low[s - 19: s + 1])), None)
        slow[j] += line is not None and line < end and not (own and own[0] < line)
        stall[j] += any(y["kind"] == "stalled" and y["step"] < end and not (own and own[0] < y["step"]) for y in m["events"])
    return {"做成": {a: tuple(v) for a, v in won.items()}, "进展小": tuple(slow), "stalled": tuple(stall)}


SINGLE = (("重新量的救得回来，不重新量的救不回来", saves), ("目的地一近就跟着手走", dragged), ("边上的情形", edges), ("数法", counting))


def items(jobs=None):
    todo = [*(("clean", (k, e)) for k in gt.INSTR for e in IDS), *(("single", i) for i in range(len(SINGLE))), *(("run", i) for i in range(len(MUTANTS))), *(("data", i) for i in range(len(data_faults()))), *(("wrong", i) for i in range(len(COUNT_FAULTS)))]
    with Pool(jobs or min(14, os.cpu_count()), initializer=asyn.syn._threads) as pool:
        got = pool.map(do, todo, chunksize=1)
    by = {}
    for (kind, _), y in zip(todo, got):
        by.setdefault(kind, []).append(y)
    bad, went = [y for x, _ in by["clean"] for y in x], sum((c for _, c in by["clean"]), Counter())
    out = [("干净的", not bad, f"{len(by['clean'])} 个编号；有问题的 {len(bad)} 个 {bad[:6] or ''}。走到过的：" + "，".join(f"{x} {n}" for x, n in sorted(went.items())))]
    out += [(name, not y, f"{f.__doc__.strip()}有问题的 {len(y)} 个 {y[:6] or ''}") for (name, f), y in zip(SINGLE, by["single"])]
    told = lambda v: " + ".join(sorted(v)) or "没有"
    for name, table, rule, got in (("跑的时候就弄错，记的和跑的一致", MUTANTS, 2, by["run"]), ("记录被改了", data_faults(), 4, by["data"])):
        miss = [f"{f[0]}：{told(r)}" for f, r in zip(table, got) if f[rule] not in r]
        out.append((name, not miss, f"{len(table)} 种，该抓的那一条没抓住的 {miss or 0}。各由哪几条抓住：" + "；".join(f"{f[0]} → {told(r)}" for f, r in zip(table, got))))
    miss = [n for (n, _), x in zip(COUNT_FAULTS, by["wrong"]) if not x]
    out.append(("数法错了，手算的例子看得出", not miss, f"{len(COUNT_FAULTS)} 种，没看出来的 {miss or 0}。各由哪个例子看出：" + "；".join(f"{n} → {'、'.join(x[:2]) or '没有'}" for (n, _), x in zip(COUNT_FAULTS, by["wrong"]))))
    return out


def do(job):
    kind, x = job
    return {"clean": clean, "single": lambda i: SINGLE[i][1](), "run": fault, "data": data_fault, "wrong": count_fault}[kind](x)


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"P 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
