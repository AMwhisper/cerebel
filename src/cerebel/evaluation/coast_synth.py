"""顺着停（L）的合成检查和假记录（设计见 docs/gen2/coast.md 第 6 节和登记），不开仿真。

    python -m cerebel.evaluation.coast_synth
真的 Coast、Pausable、Align、Blur、Cerebel、运行循环和记录的写法；世界、策略借 J 的 align_synth，都是假的。旧记录（F 的 C、D，K 的看偏，J 的现在）也由它造。
Heavy  手有惯性的假世界：每步留 keep 的速度。keep 大的滑满 20 步还没稳，rate 小的 40 步挪不到位。控制器那两列照真的来：转动命令不是 0 才换朝向目标
弄错  RUN_FAULTS 是跑的时候就错了，记录和行为一致；DATA_FAULTS 是记录被改了；COUNT_FAULTS 是数法错了，手算的例子要看得出。每种写明该由哪一条抓住，跑到报错的不算
"""
import json
import os
from collections import Counter
from fractions import Fraction
from functools import cache
from multiprocessing import Pool
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import align_replay as ar
from cerebel.evaluation import align_synth as asyn
from cerebel.evaluation import blur as bl
from cerebel.evaluation import blur_design as bd
from cerebel.evaluation import blur_stats as bt
from cerebel.evaluation import coast as co
from cerebel.evaluation import coast_stats as ct
from cerebel.evaluation import stopgo as sg
from cerebel.protocols import EefDelta

TEXTS, GOALS, VEC, OBJECTS = asyn.ps.TEXTS, asyn.ps.GOALS, asyn.VEC, asyn.OBJECTS
LIKE = {0: 7, 3: 9, 4: 1, 5: 1, 6: 9, 8: 7, 10: 2}                  # 假世界只会 J 那四条：别的照哪一条做
FROM = {"git_dirty": False}
still_ = lambda e: e % 20 == 3                                      # 甲里喊停那一刻手几乎不动的编号


class Heavy(asyn.World):
    """手有惯性。keep：每步留多少速度；走稳了一步还是走命令的四分之一。drift：手里拿着东西停着的时候，目的地那样东西每步自己挪多少米（什么时候量偏差，要看得出）。"""

    def __init__(self, k, rate=1.0, keep=0.5, settle=10, drift=0.0):
        super().__init__(LIKE.get(k, k), rate)
        self.me, self.keep, self.settle_steps, self.drift = k, keep, settle, drift

    def shove(self, name, d):
        super().shove(name, d)
        self.wall.clear()

    def reset(self, init=None, seed=None, fixtures=None):
        s = super().reset(init, seed, fixtures)
        self.aim_R = self.R                                         # 控制器现在的朝向目标
        self.spin = np.eye(3), np.eye(3)
        return s

    def step(self, cmd):
        v0, R0, c = self.v.copy(), self.R, np.clip(cmd, -1, 1)
        if np.abs(cmd[3:6]).max() > 0:                              # 转动命令是 0 就沿用旧的目标
            self.aim_R = Rotation.from_rotvec(np.asarray(cmd[3:6], float) * 0.5) * R0
        self.spin = self.aim_R.as_matrix(), R0.as_matrix()
        super().step(cmd)
        more = 0.25 * self.rate * 0.05 * c[:3] * (1 - self.keep) + self.keep * v0 - self.v
        self.v, self.p = self.v + more, self.p + more
        if self.lag is not None:
            self.pos[self.job.thing] = self.p + self.lag
            if self.drift and cmd[6] == 0 and not self.job.sites:
                self.pos[self.job.goal] = self.pos[self.job.goal] + [self.drift, 0, 0]
        self.contacts = self.touch()
        return self._state()

    def check(self, goal):
        j = GOALS.index(goal)
        return super().check(GOALS[self.k]) if j == self.me else False

    try_check = check


class Log(asyn.Log):
    def after(self, state, pred):
        super().after(state, pred)
        self.rows["cap_goal_ori"][-1], self.rows["cap_ee_ori"][-1] = self.scene.spin


def heavy(k, e):
    """同一个编号，哪几支都用同一个世界。"""
    return Heavy(k, rate=(1, 1, 0.15)[e % 3], keep=(0.3, 0.5, 0.93, 0.5)[e % 4], drift=2e-4 if e % 4 == 1 else 0.0)


def plain(k, e):
    """甲用的：别太重，不然任务做不动。"""
    return Heavy(k, keep=(0.3, 0.5, 0.7, 0.92)[e % 4])


def route(k, e=0):
    return asyn.Route(LIKE.get(k, k), Config().n_action_steps, noise=0.0 if still_(e) else 0.08)


def run_one(t, cls=None, world=None):
    """甲或者 F 的一局。cls 没有给：F 那时的停法，结果照旧入口的样子，没有 events、layer。"""
    k, e = t["instr"], t["episode"]
    w = world or plain(k, e)
    log, args = Log(w), (asyn.kit_of(route(k, e)), t, TEXTS[k], GOALS, t["start"])
    r = sg.run_basic(w, *args, None, log) if cls is None else co.run_one(w, *args, None, log, cls)
    if cls is None:
        r = {a: b for a, b in r.items() if a not in ("events", "layer")}
    rec = log.arrays({**t, **{a: b for a, b in r.items() if a not in t}, **FROM, "fixtures": "random", "start_desc": "假的"})
    return dict(rec, meta=json.loads(str(rec["meta"])))


@cache
def when(k, e):
    """甲的停点：先不停跑一遍，在第一次做成以前挑一步；要几乎不动的，挑第一个手够慢的时候。"""
    t = task_one(k, e, "A", None)
    rec = run_one(t)
    P, Q, end = rec["state_eef_pos"], rec["state_eef_quat"], min(rec["meta"]["first"] or 10 ** 9, len(rec["own"])) - 1
    slow = [i for i in range(3, end) if ct.calm(P, Q, i)]
    if still_(e) and slow:
        return slow[0]
    fast = [i for i in range(2, end) if np.linalg.norm(P[i] - P[i - 1]) >= ct.FAST]
    r = np.random.default_rng([41, k, e])
    return int(r.choice(fast)) if fast and r.random() < 0.8 else int(r.integers(2, max(end, 4)))


def task_one(k, e, arm, t):
    return {"arm": arm, "instr": k, "episode": e, "seed": 98000 + 100 * k + e, "start": e % ad.STARTS, "scene": 0, "t": t, "file": f"steps/{arm}_i{k:02d}_ep{e:03d}.npz"}


def run_two(t, cls=None, world=None):
    """乙、K（cls 是 K 的 Blur）或者 J 的现在（t 里没有 mm）的一局。"""
    k, e = t["instr"], t["episode"]
    scene = al.place(world or heavy(k, e), t, GOALS[k])
    log, args = Log(scene), (asyn.kit_of(route(k)), t, TEXTS[k], GOALS, t["start"])
    r, full = al.run(scene, *args, log=log) if "mm" not in t else (co.run_two(scene, *args, log=log, cls=cls) if cls and cls is not bl.Blur else bl.run(scene, *args, log=log))
    rec = {**log.arrays({**t, **{a: b for a, b in r.items() if a not in t}, "placed": scene.told, **FROM, "fixtures": "random", "start_desc": "假的"}), **full}
    return dict(rec, meta=json.loads(str(rec["meta"])))


def play(path, new=None):
    """照路径造一份：旧记录，或者 L 的（new 是停法的类）。"""
    name = path.rsplit("/", 1)[1]
    k, e = int(name[-12:-10]), int(name[-7:-4])
    if name[:2] in ("C_", "D_"):
        return run_one(task_one(k, e, name[0], when(k, e)), new)
    if "_now_" in name:
        return run_two(ad.task("here", "now", k, e))
    return run_two(bd.task("here", "all", int(name.split("all")[1][:2]), k, e), new or bl.Blur)


def kind(x):
    return {("甲", True): co.CoastPause, ("甲", False): co.CoastPauseOff, ("乙", True): co.CoastBlur, ("乙", False): co.CoastBlurOff}[x["block"], x["on"]]


@cache
def olds(path):
    return play(path)


@cache
def tables():
    return bt.table()


def feeds(saw, x, vec=None, names=None):
    """每次喂的五样，照另推的账拼 → (不同的, 比了几次)。"""
    m, bad = saw["meta"], []
    for i, y in enumerate(m["feeds"]):
        s = y["step"] - 1
        want = ar.fed(ar.due(saw, s, x["books"]), VEC[TEXTS[m["instr"]]] if vec is None else vec, names, Config())
        d = [k for k in ar.FED if y[k] != ar.digest(want[k])] + [k for k, v in (("fed_hand", want["proprio"]), ("fed_things", want["objects"][..., :3]), ("fed_sites", want["sites"][..., :3])) if len(saw[k]) <= i or saw[k][i].tobytes() != v.tobytes() or saw[k].dtype != v.dtype]
        bad += [f"第 {i + 1} 次采样"] if d else []
    return bad, len(m["feeds"])


def audit(x, rec, old=None):
    """一局照正式的核法核 → {抓住的是哪几条}。"""
    got = ct.check(rec, old or olds(x["old"]), x, tables())
    bad = [r for r, _ in got["bad"]]
    if x["block"] == "乙" and got["saw"] is not None:
        bad += ["喂的五样"] * bool(feeds(got["saw"], got["x"])[0])
    return set(bad), got


ONE = tuple((k, e) for k in (1, 6, 7, 9, 10) for e in (0, 1, 2, 3, 7, 23))      # 甲的例子
TWO = tuple((mm, k, e) for mm in (10, 15) for k in ct.FOUR for e in (0, 1, 2, 3, 5, 6, 10, 21))      # 乙的例子：手轻的、重的、慢的都有


def line_one(k, e, on=True):
    return ct.one("one" if on else "off/F", "甲", on, k, e)


def line_two(mm, k, e, on=True):
    return ct.one("two" if on else "off/K", "乙", on, k, e, mm)


# ======================================================================
# 检查
# ======================================================================
def clean(job):
    """开着、关着各跑一遍，照正式的核法核 → (问题, 走到了哪些)。"""
    bad, went = [], Counter()
    for on in (True, False):
        x = line_one(*job, on) if len(job) == 2 else line_two(*job, on)
        rec = play(x["old"], kind(x))
        rules, got = audit(x, rec)
        bad += [f"{x['path']}：{got['bad'][:2] or rules}"] if rules else []
        for y in got["x"]["stops"] if on else ():
            went["滑 0 步"] += y["n"] == 0
            went["滑了几步"] += 0 < (y["n"] or 0) < ct.MOST_GLIDE
            went["滑满 20 步"] += y["n"] == ct.MOST_GLIDE
            went["滑满还没稳"] += y["n"] == ct.MOST_GLIDE and not y["slow"]
            went["锁住以后满 40 步还没到位"] += y["which"] is not None and not y["near"] and y["held"] - y["n"] == ad.MOST
            went["开局的第一次停"] += y["which"] == "thing"
        went["没有第二次停"] += on and len(job) == 3 and len(got["x"]["stops"]) < 2
        went["整局相同"] += got["n"]["整局"]
    return bad, went


def cut_short(_):
    """滑的半路上回合就结束了：步数上限正好落在滑的中间；停法照样推得对，不报错。"""
    bad = []
    for k, e, more in ((7, 3 + 4 * 2, 5), (9, 7, 2), (1, 11, 9)):
        t = task_one(k, e, "C", when(k, e))
        w = Heavy(k, keep=0.95, settle=1000 - t["t"] - more)
        rec = run_one(t, co.CoastPause, w)
        y = ct.stop_one(rec, t["t"])["stops"][0]
        T = len(rec["action_cmd"])
        ok = T == t["t"] + more and y["q"] is None and y["glided"] == more and not ct.commands(rec, [y]) and ct.marks(rec["meta"]["coast"], [y]) == [] and rec["meta"]["coast"][0]["r"] is None
        bad += [] if ok else [f"#{k} {e} 号：{T}、{y}、{rec['meta']['coast']}"]
    return bad


def wild(_):
    """不核过的取消、换：开着的时候要报错；关着的照原来的。"""
    bad = []
    for cls, want in ((co.CoastPause, True), (co.CoastPauseOff, False)):
        for what in ("cancel", "switch"):
            w = plain(9, 1)
            inner = sg.Sampled(route(9), Config(), asyn.kit_of(route(9)).encode, lambda s: False, name_emb=None, stall=sg.StallDetector(), device="cpu")
            mid = cls(inner, max_pos=0.05, max_rot=0.5, atoms={TEXTS[9]: 1, TEXTS[7]: 1})
            mid.reset(w.reset(1, 1), 1)
            mid.set_instruction(TEXTS[9])
            mid.pause()
            mid.act()
            for _ in range(25):
                mid.observe(w._state())
                mid.act()
            mid.cancel() if what == "cancel" else mid.switch(TEXTS[7])
            try:
                mid.act()
                broke = False
            except RuntimeError:
                broke = True
            bad += [] if broke == want else [f"{cls.__name__} {what}"]
    return bad


class Steady:
    """一直发同一个命令，什么都不看：手的惯性照原样看得出来。"""

    def __init__(self, way):
        self.way = way

    def predict_action(self, obs, generator=None):
        import torch
        torch.randn(1, generator=generator)
        return {"action": torch.tensor(np.tile(np.r_[self.way, 0, 0, 0, -1.0], (Config().n_action_steps, 1)), dtype=torch.float32)[None]}


def back(_):
    """假世界里手有惯性：一直往一个方向走，拉回去会少走，顺着停大部分补得回来；没滑就锁一点都补不回来。不然看不出滑不滑。"""
    pick, bad = ct.picks(), []

    def rows(cls):
        out = []
        for e in range(6):
            way, t = np.array([(0.5, 0.2, 0.1), (-0.4, 0.5, 0.0), (0.3, -0.6, 0.2)][e % 3]), 10 + e
            args = lambda arm: (asyn.kit_of(Steady(way)), task_one(9, e, arm, t), TEXTS[9], GOALS, e)
            R = {}
            for w, arm, c in ((ct.PULL, "C", None), (ct.FREE, "D", None), (ct.FRESH, "C", cls)):
                world = Heavy(9, keep=(0.3, 0.5, 0.7)[e % 3])
                log = Log(world)
                res = sg.run_basic(world, *args(arm), None, log) if c is None else co.run_one(world, *args(arm), None, log, c)
                rec = log.arrays({**args(arm)[1], **{a: b for a, b in res.items() if a not in args(arm)[1]}})
                R[w] = dict(rec, meta=json.loads(str(rec["meta"])))
            out.append(ct.row_one(9, e, R[ct.FRESH], R[ct.PULL], R[ct.FREE]))
        return out
    v = ct.regained(rows(co.CoastPause), pick)["ratio"]
    bad += [] if 0.7 < v < 1.05 else [f"补回 {v}"]
    with mock.patch.object(co.Coast, "still", lambda self: True):
        v = ct.regained(rows(co.CoastPause), pick)["ratio"]
    return bad + ([] if abs(v) < 1e-9 else [f"没滑就锁，补回 {v}"])


# ======================================================================
# 数法的手算例子
# ======================================================================
def rows_one(shift, k=0, **more):
    """手写的甲：每个起点一局；拉回走 0，不停走 v 的 1 倍，顺着走 shift 倍。"""
    v = np.array([0.006, 0.0, 0.008])
    return [{"instr": k, "episode": e, "start": e, "phase": ct.REST, "v": v.tolist(), "arms": {ct.PULL: {"go": [0.0] * 3, "success": True}, ct.FREE: {"go": v.tolist(), "success": True}, ct.FRESH: {"go": (shift * v).tolist(), "success": True}}, **more} for e in range(ad.STARTS)]


def counting(_=None):
    """补回几成、中位、两边等权、碰线、阶段、放手、掉过、第几步，都拿手算得出的例子对。"""
    bad, ok, pick = [], lambda cond, what: None if cond else bad.append(what), ct.picks()
    # 甲一
    for s, want in ((0.5, False), (np.nextafter(0.5, 1) + 1e-6, True), (1.0, True), (1.5, False), (1.5 - 1e-6, True), (0.4, False), (1.6, False)):
        r = ct.regained(rows_one(s), pick)
        exact = dict(r, ci=[s, s]) if s in (0.5, 1.5) else r         # 每个起点都一样，区间就是一个点；0.5、1.5 正好压在线上
        ok(abs(r["ratio"] - s) < 1e-9 and ct.between(exact["ci"], ct.LINE["甲一"]) == want, f"补回 {s}")
    big = rows_one(1.0) + [dict(r, v=[0.03, 0, 0.04], arms={**r["arms"], ct.FREE: {"go": [0.03, 0, 0.04]}, ct.FRESH: {"go": [0.0, 0, 0.0]}}) for r in rows_one(1.0, 1)]
    ok(abs(ct.regained(big, pick)["ratio"] - 1e-4 / (1e-4 + 25e-4)) < 1e-12, "先各自加总再相除，不是先除再平均")
    side = [dict(r, arms={**r["arms"], ct.FRESH: {"go": [0.008, 0, -0.006]}}) for r in rows_one(1.0)]
    ok(abs(ct.regained(side, pick)["ratio"]) < 1e-12, "垂直走的不算补回来")
    none = [dict(r, arms={**r["arms"], ct.FREE: {"go": [0.0] * 3}}) for r in rows_one(1.0)]
    x = ct.regained(none, pick)
    ok(x["bad"] == ct.DRAWS and x["ci"] is None and not ct.between(x["ci"], ct.LINE["甲一"]), "分母不是正数的要数出来，算没过")
    # 中位
    n = ct.middle([(9, s, float(v)) for s, v in ((0, 1), (0, 9), (1, 3), (2, 5))], pick)
    ok(n["mid"] == 4.0 and (n["n"], n["starts"]) == (4, 3), "偶数取中间两个的平均")
    items = [(9, s, float(np.random.default_rng([5, s, i]).normal(17, 4))) for s in range(ad.STARTS) for i in range(1 + s % 4)]
    d = 200
    slow = [np.median([v for s in pick[i, 9] for _, t, v in items if t == s]) for i in range(d)]
    with mock.patch.object(ct, "ends", lambda v: v.tolist()):
        fast = ct.middle(items, pick)["ci"][:d]
    ok(np.abs(np.subtract(slow, fast)).max() < 1e-12, "同一个起点的一起抽，抽到几次算几次")
    two = [(k, s, float(k * 100 + s)) for k in (1, 9) for s in range(ad.STARTS)]
    with mock.patch.object(ct, "ends", lambda v: v.tolist()):
        got = ct.middle(two, pick)["ci"][:50]
    ok(np.abs(np.subtract(got, [np.median([100 + s for s in pick[i, 1]] + [900 + s for s in pick[i, 9]]) for i in range(50)])).max() < 1e-12, "重抽表第二维是指令")
    for lo, hi, want in ((8.5, 20.0, False), (np.nextafter(8.5, 9), 20.0, True), (9.0, 25.5, False), (9.0, np.nextafter(25.5, 0), True), (8.4, 20, False)):
        ok(ct.between([lo, hi], ct.LINE["乙一"]) == want, f"乙一碰线 {lo}、{hi}")
    # 做成的差、下界的精确分数
    r = np.random.default_rng(0)
    rows = [{"instr": k, "episode": e, "start": e % ad.STARTS, "arms": {"a": {"success": bool(r.random() < 0.7)}, "b": {"success": bool(r.random() < 0.8)}, "c": {"success": bool(r.random() < 0.9)}}} for k in (1, 7) for e in range(100)]
    g = ct.gap(rows, {"x": (1, "a", "b"), "y": (7, "a", "b"), "z": (1, "c", "b"), "w": (7, "c", "b")}, pick)
    ok(abs(float(Fraction(*g["low"])) - 100 * g["ci"][0]) < 1e-10 and abs(g["diff"] - np.mean([v["diff"] for v in g["each"].values()])) < 1e-12, "两档也等权；精确的下界和报出来的区间对得上")
    ok(abs(ct.gap(rows, {"x": (1, "a", "b"), "y": (7, "a", "b")}, pick)["ci"][0] - ct.st.contrast(rows, "a", "b", pick, (1, 7), 100)["ci"][0]) < 1e-12, "和 K 的报表同一个算法")
    # 放手、掉过、第几步
    P = np.zeros((30, 3))
    P[:, 0] = np.arange(30) * 0.004
    thing = P + [0, 0, -0.02]
    put = np.array([[0.5, 0.2, 0.9]])
    O = np.stack([thing, np.zeros((30, 3)), np.ones((30, 3)), np.repeat(put, 30, 0)], 1)
    c = np.zeros((29, 7))
    c[:, 6] = 1
    c[20:, 6] = -1
    held = np.r_[np.zeros(8), np.arange(1, 7), np.zeros(15)].astype(int)
    c[held > 0, 6] = 0
    base = {"action_cmd": c, "held": held, "task": np.cumsum(held == 0), "own": np.zeros(29, int), "state_eef_pos": P, "state_eef_quat": np.tile([0, 0, 0, 1.0], (30, 1)), "state_obj_pos": O, "state_obj_quat": np.tile([0, 0, 0, 1.0], (30, 4, 1)), "state_site_pos": np.zeros((30, 7, 3)), "contact_bodies": np.array([]), "contact_mask": np.zeros((29, 0), np.uint32), "cap_bodies": np.array(["table"]), "cap_contact_step": np.zeros(0, int), "cap_contact_body": np.zeros((0, 2), int),
            "meta": {"instr": 9, "ten": False, "state_objects": list(OBJECTS), "state_sites": list(asyn.SITES), "moves": []}}
    stop = [{}, {"s": 8, "q": 10, "r": 14, "slow": True, "near": True}]
    x = ct.arm_two(base, stop)
    ok(np.abs(np.array(x["put"]) - 1000 * (P[20, :2] - put[0, :2])).max() < 1e-9 and x["why"] is None, "放手取张爪那一步执行以前的状态")
    ok(abs(x["slid"] - 8) < 1e-9 and abs(x["after"] - 16) < 1e-9 and abs(x["far"] - 24) < 1e-9, "三段各走多远")
    for d_, want in ((0.081, ct.DROPPED), (0.079, None)):
        O2 = O.copy()
        O2[20, 0, 1] += d_
        ok(ct.arm_two(dict(base, state_obj_pos=O2), stop)["why"] == want, f"掉过：变了 {d_} 米")
    O2 = O.copy()
    O2[21:, 0, 1] += 0.5
    ok(ct.arm_two(dict(base, state_obj_pos=O2), stop)["why"] is None and ct.arm_two(base, stop[:1])["why"] == ct.NO_STOP, "放手以后的不算掉；没有第二次停的不配")
    one_ = ct.arm_one(base, 8, ct.REST, {"r": 14, "n": 2, "slow": True})
    ok(np.allclose(one_["go"], P[22] - P[8]) and np.allclose(ct.arm_one(base, 8, ct.REST)["go"], P[16] - P[8]) and ct.arm_one(base, 8, ct.REST, {"r": 22, "n": 2, "slow": True})["go"] is None, "继续以后第 8 步")
    ph = lambda grip, up, k=9: ct.phase({"meta": {"instr": k, "state_objects": list(OBJECTS)}, "action_cmd": np.c_[np.zeros((6, 6)), grip], "state_obj_pos": np.repeat(np.array(up, float)[:, None, None], 4, 1) * [0, 0, 1]}, 6)
    ok([ph([-1] * 6, [0] * 7), ph([-1, 1, 1, 1, 1, 1], [0, 0, 0, 0.02, 0.031, 0.05, 0.05]), ph([-1, 1, 1, 1, 1, 1], [0, 0, 0, 0.02, 0.03, 0.03, 0.03]), ph([-1, 1, 1, 1, 1, -1], [0, 0, 0, 0.02, 0.031, 0.05, 0.05]), ph([-1] * 6, [0] * 7, 6)] == [ct.REACH, ct.CARRY, ct.REST, ct.REST, ct.REST], "停在哪个阶段")
    return bad


def on_the_line(job):
    """甲二、乙二：下界正好等于线，精确分数都判没过；同一批数用浮点数算，记下判反几批。线在 0 以下的随便丢几个，正好是 0 的随便救回一两个。→ (压在线上几批, 精确分数判反几批, 浮点数判反几批)"""
    which, n, cells = job
    line, pick, r, hit, wrong, flip = ct.LINE[which], ct.picks(), np.random.default_rng([9, n, len(cells)]), 0, 0, 0
    ks = sorted({c[0] for c in cells})

    def look(many):
        """many：每格几个。line < 0 是丢的，0 是救回的。"""
        arm = lambda i, k, e: (e >= many[i]) if line else True
        base = lambda i, e: True if line else e >= many[i]
        rows = [{"instr": k, "episode": e, "start": e % ad.STARTS, "arms": {f"{x}{i}": {"success": bool(f)} for i, (kk, *_) in enumerate(cells) if kk == k for x, f in (("a", arm(i, k, e)), ("b", base(i, e)))}} for k in ks for e in range(n)]
        return ct.gap(rows, {str(i): (k, f"a{i}", f"b{i}") for i, (k, *_) in enumerate(cells)}, pick)
    for j in range(100):
        low_, high, share = (0, int(-line * n * len(cells) / 100), r.dirichlet(np.ones(len(cells)) * 3)) if line else (1 + j % 3, 1 + j % 3, None)
        while low_ <= high:
            total = (low_ + high) // 2
            g = look(np.minimum(np.floor(share * total).astype(int), n) if line else np.bincount(r.integers(0, len(cells), total), minlength=len(cells)))
            low = Fraction(*g["low"])
            if low == line:
                hit, wrong, flip = hit + 1, wrong + (low > line), flip + (100 * g["ci"][0] > float(line))
                break
            low_, high = (total + 1, high) if low > line else (low_, total - 1)
    return hit, wrong, flip


# 甲二正式的规模是 1,100 局，−2.5 个百分点是 27.5 局，不是整数，下界不可能正好压在线上；例子用每条 200 局的
ON_LINE = (("甲二", 200, tuple((k,) for k in range(11))), ("乙二", 400, tuple((k, mm) for mm in (10, 15) for k in ct.FOUR)))


# ======================================================================
# 跑的时候就弄错：哪几个编号都错，记的和跑的一致
# ======================================================================
put = lambda cls, name, f: lambda: mock.patch.object(cls, name, f(getattr(cls, name)))


def _glide_with(**kw):
    return lambda: mock.patch.multiple(co, **kw)


def _never(real):
    """没滑就锁。"""
    return lambda self: True


def _back_to_s(real):
    """滑完锁回喊停处。"""
    def f(self):
        fresh = self.pose is None
        if self.slid == 0 and fresh:
            self.home = self.core.state["eef_pos"].copy()
        real(self)
        if fresh and not self.free and self.slid:
            self.pose = np.r_[self.home[:2] + (self.pose[0][:2] - self.core.state["eef_pos"][:2]), self.home[2]], self.pose[1]
    return f


def _last_step(real):
    """锁在上一步的位置。"""
    def f(self):
        fresh = self.pose is None
        real(self)
        if fresh and not self.free and self.slid:
            old = list(self.core.hist.frames)[-2]["eef_pos"]
            self.pose = self.pose[0] - self.core.state["eef_pos"] + old, self.pose[1]
    return f


def _always(real):
    """手几乎不动也滑一步。"""
    return lambda self: real(self) and (self.slid > 0 or self.step == 0)


def _command(change):
    def make(real):
        def f(self):
            cmd = real(self)
            if self.own and self.pose is None:
                return EefDelta(**change(self, cmd))
            return cmd
        return f
    return make


def _measure_at_s(real):
    """对准在喊停那一刻就量：目的地的偏差用那时的，锁住的时候不再量。"""
    def f(self, voided):
        real(self, voided)
        if self.left == [ad.GOAL] and self.free:
            self.early = self.measure(ad.GOAL, self.core.state)
    return f


def _use_early(real):
    def f(self, which, state):
        early, self.early = getattr(self, "early", None), None
        return real(self, which, state) if early is None else early
    return f


def _count_slide(real):
    """滑走的也算进了账。"""
    def f(self):
        real(self)
        x = self.coasts[-1]
        if x["n"]:
            self.shift = self.shift + (self.trail[x["q"]] - self.trail[x["s"]])[:2]
    return f


def _trail(real):
    def f(self, state):
        self.trail = getattr(self, "trail", None) or {}
        ev = real(self, state)
        self.trail[self.step] = state["eef_pos"].copy()
        return ev
    return f


def _forty_from_s(real):
    """40 步从喊停算。"""
    def f(self, state):
        if self.pose is not None:
            keep, self.slid = self.slid, 0
            real(self, state)
            self.slid = keep
    return f


def _check_first(real):
    """锁住以后没发命令就查到位没有：滑满 20 步的，锁的那一刻就算到位。"""
    def f(self):
        real(self)
        if self.held >= self.least and self.slid:
            self.near = True
            self.unpause()
    return f


def _again(real):
    """锁住以后又滑了一步。"""
    def f(self):
        if self.mode == co.PAUSED and self.pose is not None and self.coasts[-1]["n"] and self.held == self.coasts[-1]["n"] + 2:
            self.free = True
            cmd = EefDelta(dpos=np.zeros(3), drot=np.array([0.0, 0.0, co.TINY]), gripper=0.0)
            keep, slid = self.pose, self.slid
            real(self)
            self.pose, self.slid, self.free = keep, slid, False
            return cmd
        return real(self)
    return f


def _late_q(real):
    """记下的 q 比真的晚一步。"""
    def f(self, *a):
        real(self, *a)
        if self.coasts[-1]["n"]:
            self.coasts[-1]["q"] += 1
    return f


ANY, A_, B_ = "都试", "甲", "乙"
RUN_FAULTS = (                                                      # (弄错了什么, 怎么弄错, 该抓住的那一条, 在哪一块试)
    ("没滑就锁", put(co.Coast, "still", _never), "滑几步、锁在哪|记的账|发的命令", ANY), ("滑完锁回喊停处", put(co.Coast, "_lock_pose", _back_to_s), "发的命令", ANY), ("锁在上一步的位置", put(co.Coast, "_lock_pose", _last_step), "发的命令", ANY),
    ("1 毫米当成 1 厘米", _glide_with(SLOW=0.01), "记的账", ANY), ("滑不封顶", _glide_with(SLIDE=60), "记的账", "滑满"), ("转动发 0", put(co.Coast, "act", _command(lambda s, c: dict(dpos=c.dpos, drot=np.zeros(3), gripper=0.0))), "控制器的朝向目标", ANY),
    ("转动绕错了轴", put(co.Coast, "act", _command(lambda s, c: dict(dpos=c.dpos, drot=np.array([0, 1e-6, 0]), gripper=0.0))), "控制器的朝向目标", ANY), ("转动反了号", put(co.Coast, "act", _command(lambda s, c: dict(dpos=c.dpos, drot=-c.drot, gripper=0.0))), "控制器的朝向目标", ANY),
    ("滑的时候爪子发了别的", put(co.Coast, "act", _command(lambda s, c: dict(dpos=c.dpos, drot=c.drot, gripper=-1.0))), "发的命令", ANY), ("手几乎不动也滑", put(co.Coast, "still", _always), "整局逐位相同", "几乎不动"),
    ("对准在喊停那一刻量", lambda: _both(mock.patch.object(co.CoastBlur, "halt", _measure_at_s(co.CoastBlur.halt)), mock.patch.object(bl.Blur, "measure", _use_early(bl.Blur.measure))), "想挪多少|看偏", B_),
    ("滑的算进了账", lambda: _both(mock.patch.object(co.CoastBlur, "_unpause", _count_slide(co.CoastBlur._unpause)), mock.patch.object(co.CoastBlur, "observe", _trail(co.CoastBlur.observe))), "喂的五样", B_), ("40 步从喊停算", put(co.CoastBlur, "settle", _forty_from_s), "记的账", "挪不到位"),
    ("锁住以后没发命令就查到位", put(co.CoastBlur, "locked", _check_first), "记的账", "滑满的乙"), ("停的总步数多一步", lambda: mock.patch.object(sg, "HOLD", ct.HOLD + 1), "滑几步、锁在哪", A_), ("关着的时候也滑", lambda: _both(mock.patch.object(co.CoastPauseOff, "on", True), mock.patch.object(co.CoastBlurOff, "on", True)), "整局逐位相同", "关着"),
    ("锁住以后又滑", put(co.Coast, "act", _again), "发的命令", ANY), ("记下的 q 比真的晚一步", put(co.Coast, "_go", _late_q), "记的账", ANY), ("甲、乙用的规矩不一样：乙走不到 3 毫米就锁", lambda: mock.patch.object(co.CoastBlur, "still", _loose(co.Coast.still)), "记的账", B_))


def _loose(real):
    def f(self):
        a, b = list(self.core.hist.frames)[-2:]
        return bool(np.linalg.norm(b["eef_pos"] - a["eef_pos"]) < 0.003) or real(self)
    return f


class _both:
    def __init__(self, *c):
        self.c = c

    def __enter__(self):
        for x in self.c:
            x.start()

    def __exit__(self, *a):
        for x in self.c:
            x.stop()


WHERE = {A_: [(k, e) for k in (7, 9) for e in (0, 1, 2)], B_: [(10, k, e) for k in (7, 9) for e in (1, 5)], "滑满": [(7, 7), (9, 7), (10, 9, 10), (15, 7, 10), (10, 9, 6)], "滑满的乙": [(10, 9, 10), (15, 7, 10), (10, 9, 6)], "挪不到位": [(10, 9, 6), (15, 7, 10), (10, 1, 6)], "关着": [(7, 1), (9, 2), (10, 9, 1), (15, 7, 5)]}


@cache
def calm_ones():
    """甲的例子里，喊停那一刻手几乎不动的。"""
    out = []
    for k, e in ONE:
        old = olds(line_one(k, e)["old"])
        out += [(k, e)] if ct.calm(old["state_eef_pos"], old["state_eef_quat"], old["meta"]["t"]) else []
    return out


def run_fault(i):
    """第 i 种 → (每个编号都抓住的, 有一个编号抓住的)。有几个编号这种错碰不上（如滑 0 步的），至少要有一个抓住；都要该抓的那一条抓的。"""
    name, patch, _, where = RUN_FAULTS[i]
    jobs = WHERE[A_] + WHERE[B_] if where == ANY else calm_ones() if where == "几乎不动" else WHERE[where]
    lines = [line_one(*j, where != "关着") if len(j) == 2 else line_two(*j, where != "关着") for j in jobs]
    for x in lines:                                                 # 旧记录先照对的造好
        olds(x["old"])
    with patch():
        made = [play(x["old"], kind(x)) for x in lines]
    return [(x["block"], audit(x, rec)[0]) for x, rec in zip(lines, made)]


# ======================================================================
# 记录被改了
# ======================================================================
def _copy(rec):
    return {k: v.copy() if isinstance(v, np.ndarray) else json.loads(json.dumps(v)) for k, v in rec.items()}


def data_faults():
    """[(弄错了什么, 哪一局, 怎么改, 该抓住的)]"""
    tiny = lambda v: np.nextafter(v, np.inf)
    a, b, calm, off = line_one(9, 1), line_two(10, 9, 1), line_one(*calm_ones()[0]), line_one(9, 1, False)
    lone = next(line_two(mm, k, e) for mm, k, e in TWO if len(olds(line_two(mm, k, e)["old"])["meta"]["moves"]) < 2)
    meta = lambda f: lambda r: f(r["meta"])
    s_a, s_b = olds(a["old"])["meta"]["t"], olds(b["old"])["meta"]["moves"][1]["step"]
    held = lambda r: np.flatnonzero(r["held"] > 0)
    act = lambda r: np.flatnonzero(r["held"] == 0)

    def cell(key, at, how=tiny):
        return lambda r: r[key].__setitem__(at, how(r[key][at]))
    return (("停以前一个状态差末位", a, cell("state_obj_pos", (s_a, 1, 0)), "停以前逐位相同"), ("停以前一步命令差末位", a, cell("action_cmd", (s_a - 1, 0)), "停以前逐位相同"), ("停以前的接触", b, lambda r: r["contact_mask"].__setitem__((2, 0), r["contact_mask"][2, 0] ^ 1), "停以前逐位相同"), ("停以前机器人的接触", b, lambda r: r["cap_contact_force"].__setitem__(0, 9.0), "停以前逐位相同"),
            ("停以前采样的摘要", a, meta(lambda m: m["samples"][0].update(noise="x")), "停以前逐位相同"), ("第一次停的账", b, meta(lambda m: m["moves"][0].update(queue=1)), "停以前逐位相同"), ("停以前喂的一列", b, cell("fed_hand", (0, 1, 2), lambda v: np.nextafter(v, np.float32(9))), "停以前逐位相同"),
            ("整局相同的，后面差末位", calm, cell("state_eef_pos", (-1, 0)), "整局逐位相同"), ("整局相同的，结束原因不同", calm, meta(lambda m: m.update(finish="x")), "整局逐位相同"), ("没有第二次停的，后面差末位", lone, cell("state_eef_pos", (-1, 0)), "整局逐位相同"), ("关着的，0 变成 −0", off, cell("state_fixture_qpos", (5, 1), lambda v: -v), "整局逐位相同"), ("关着的，换成 float32", off, lambda r: r.update(cap_q=r["cap_q"].astype(np.float32)), "整局逐位相同"), ("关着的，旧字段 left 改了", off, meta(lambda m: m.update(left=99)), "整局逐位相同"),
            ("随机流的摘要没变，任务步号错了", a, meta(lambda m: m["samples"][-2].update(task=m["samples"][-2]["task"] + 1)), "随机流"), ("随机流后面有一次不同", b, meta(lambda m: m["samples"][-3].update(noise="x")), "随机流"),
            ("滑的步平移发了一点点", a, lambda r: r["action_cmd"].__setitem__((held(r)[0], 0), 1e-9), "发的命令"), ("滑的步转动差末位", b, lambda r: r["action_cmd"].__setitem__((s_b, 5), tiny(2e-6)), "发的命令"), ("锁住以后的命令差 1e-6", a, lambda r: r["action_cmd"].__setitem__((held(r)[-5], 1), r["action_cmd"][held(r)[-5], 1] + 1e-6), "发的命令"), ("停着的时候内部目标变了", a, lambda r: r["gripper_action"].__setitem__((held(r)[7], 0), 0.123), "发的命令"),
            ("控制器没有换朝向目标", a, lambda r: r["cap_goal_ori"].__setitem__(held(r)[0], Rotation.from_euler("x", 1.35, degrees=True).as_matrix() @ r["cap_ee_ori"][held(r)[0]]), "控制器的朝向目标"), ("记的 s", b, meta(lambda m: m["moves"][1].update(s=m["moves"][1]["s"] - 1)), "记的账"), ("记的 r", a, meta(lambda m: m["coast"][0].update(r=m["coast"][0]["r"] + 1)), "记的账"), ("记的滑了几步", a, meta(lambda m: m["coast"][0].update(n=m["coast"][0]["n"] + 1)), "记的账"), ("记的够不够慢", a, meta(lambda m: m["coast"][0].update(slow=not m["coast"][0]["slow"])), "记的账"),
            ("step 记成了锁住那一刻", b, meta(lambda m: m["moves"][1].update(step=m["moves"][1]["q"])), "记的账"), ("before 记成了喊停那一刻", b, lambda r: r["meta"]["moves"][1].update(before=r["state_eef_pos"][s_b].tolist()), "记的账"), ("held 没有算滑的", b, meta(lambda m: m["moves"][1].update(held=m["moves"][1]["held"] - m["moves"][1]["n"])), "记的账"), ("想挪的差 1e-11 米", b, meta(lambda m: m["moves"][1]["want"].__setitem__(0, m["moves"][1]["want"][0] + 1e-11)), "想挪多少"),
            ("第二次量的时刻", b, meta(lambda m: m["looks"][-1].update(step=s_b)), "看偏"), ("记的偏差末位", b, meta(lambda m: m["bias"][3].__setitem__(0, float(tiny(m["bias"][3][0])))), "看偏"), ("喂的手", b, meta(lambda m: m["feeds"][-1].update(proprio="x")), "喂的五样"), ("喂的标记点差末位", b, cell("fed_sites", (-1, 1, 4, 0), lambda v: np.nextafter(v, np.float32(9))), "喂的五样"), ("真的历史", b, meta(lambda m: m["feeds"][-1].update(hist="x")), "真的历史"),
            ("停步的占位误填成 0", a, lambda r: r["action_policy"].__setitem__(held(r)[3], 0), "非有限数"), ("执行的步误填成 NaN", a, lambda r: r["action_policy"].__setitem__(act(r)[-3], np.nan), "非有限数"), ("实发的命令里有 NaN", a, lambda r: r["action_cmd"].__setitem__((act(r)[-3], 1), np.nan), "非有限数"), ("少一行", a, lambda r: r.update(held=r["held"][:-1]), "长度"), ("采样的步", a, meta(lambda m: m["samples"][-1].update(step=m["samples"][-1]["step"] + 1)), "采样"), ("停的那一刻队列里剩几个", a, meta(lambda m: m.update(left=99)), "采样"), ("谓词改了一步", a, lambda r: r["own"].__setitem__(act(r)[-4], 1 - r["own"][act(r)[-4]]), "自己前后"))


def data_fault(i):
    _, x, f, _ = data_faults()[i]
    rec = _copy(play(x["old"], kind(x)))
    f(rec)
    return audit(x, rec)[0]


# ======================================================================
# 数法错了：手算的例子要看得出
# ======================================================================
def _arm_wrong(change):
    """放手、第几步取错。"""
    real2, real1 = ct.arm_two, ct.arm_one

    def two(rec, stops):
        x = real2(rec, stops)
        return change("two", rec, stops, x)

    def one_(rec, t, ph, stop=None):
        return change("one", rec, (t, stop), real1(rec, t, ph, stop))
    return lambda: _both(mock.patch.object(ct, "arm_two", two), mock.patch.object(ct, "arm_one", one_))


def _after_open(which, rec, stops, x):
    if which == "two" and x["put"] is not None:
        j = next(i for i in range(stops[1]["r"], len(rec["action_cmd"])) if rec["action_cmd"][i, 6] < 0) + 1
        x = dict(x, put=(1000 * (rec["state_obj_pos"][j, 0, :2] - rec["state_obj_pos"][j, 3, :2])).tolist())
    return x


def _ninth(which, rec, args, x):
    if which == "one" and x["go"] is not None:
        t, stop = args
        r = t if stop is None else stop["r"]
        x = dict(x, go=(rec["state_eef_pos"][min(r + 9, len(rec["held"]))] - rec["state_eef_pos"][t]).tolist())
    return x


COUNT_FAULTS = (("“第 8 步”数错一步", _arm_wrong(_ninth)), ("放手取成张爪那一步执行以后的状态", _arm_wrong(_after_open)), ("没有剔掉过的", _arm_wrong(lambda w, rec, s, x: dict(x, why=None if x.get("why") == ct.DROPPED else x["why"]) if w == "two" else x)), ("碰线当成过", lambda: mock.patch.object(ct, "between", lambda x, line: x is not None and x[0] >= line[0] and x[1] <= line[1])),
                ("重抽表用错了维", lambda: mock.patch.object(ct, "times", lambda pick, k, real=ct.times: real(pick, 0))), ("先除再平均", lambda: mock.patch.object(ct, "regained", lambda rows, pick, real=ct.regained: dict(real(rows, pick), ratio=float(np.mean([np.dot(r["v"], np.subtract(r["arms"][ct.FRESH]["go"], r["arms"][ct.PULL]["go"])) / np.dot(r["v"], np.subtract(r["arms"][ct.FREE]["go"], r["arms"][ct.PULL]["go"])) if np.dot(r["v"], np.subtract(r["arms"][ct.FREE]["go"], r["arms"][ct.PULL]["go"])) else 0 for r in rows]))))),
                ("分母不是正数的没有数出来", lambda: mock.patch.object(ct, "regained", lambda rows, pick, real=ct.regained: dict(real(rows, pick), bad=0, ci=[1.0, 1.0]))), ("拿起来的线弄错", lambda: mock.patch.object(ad, "LIFT", 0.01)))


def count_fault(i):
    with COUNT_FAULTS[i][1]():
        return counting()


def do(job):
    kind_, x = job
    return {"clean": clean, "short": cut_short, "wild": wild, "back": back, "count": counting, "line": on_the_line, "run": run_fault, "data": data_fault, "wrong": count_fault}[kind_](x)


def items(jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。"""
    todo = [*(("clean", x) for x in ONE + TWO), ("short", 0), ("wild", 0), ("back", 0), ("count", 0), *(("line", x) for x in ON_LINE), *(("run", i) for i in range(len(RUN_FAULTS))), *(("data", i) for i in range(len(data_faults()))), *(("wrong", i) for i in range(len(COUNT_FAULTS)))]
    with Pool(jobs or min(14, os.cpu_count()), initializer=asyn.syn._threads) as pool:
        got = pool.map(do, todo, chunksize=1)
    by = {}
    for (kind_, _), y in zip(todo, got):
        by.setdefault(kind_, []).append(y)
    out = []
    bad, went = [y for x, _ in by["clean"] for y in x], sum((c for _, c in by["clean"]), Counter())
    need = ("开局的第一次停", "没有第二次停", "滑 0 步", "滑了几步", "滑满 20 步", "滑满还没稳", "锁住以后满 40 步还没到位", "整局相同")
    out.append(("开着、关着各跑一遍，照正式的核法核", not bad and all(went[x] for x in need), f"甲 {len(ONE)} 个、乙 {len(TWO)} 个编号；有问题的 {len(bad)} 个 {bad[:2] or ''}。走到过的：" + "，".join(f"{x} {went[x]}" for x in need)))
    for name, key, text in (("滑的半路上回合结束", "short", cut_short.__doc__), ("取消、换没有核过", "wild", wild.__doc__), ("假世界的手有惯性", "back", back.__doc__), ("数法", "count", counting.__doc__)):
        out.append((name, not by[key][0], f"{text.strip()}有问题的 {len(by[key][0])} 个 {by[key][0][:3] or ''}"))
    out.append(("下界正好等于线", all(hit and not wrong for hit, wrong, _ in by["line"]), "正好等于线算没过。" + "；".join(f"{w}，{len(c)} 格各 {n} 个：压在线上的 {hit} 批，精确分数判反 {wrong} 批，浮点数判反 {flip} 批" for (w, n, c), (hit, wrong, flip) in zip(ON_LINE, by["line"])) + "。甲一、乙一正好碰线的例子在上面“数法”里"))
    miss, told = [], []
    for (name, _, rule, where), res in zip(RUN_FAULTS, by["run"]):
        for block in {b for b, _ in res}:
            if not any(set(rule.split("|")) & r for b, r in res if b == block):
                miss.append(f"{name}（{block}）")
        told.append(f"{name} → {' + '.join(sorted(set().union(*(r for _, r in res)))) or '没有'}")
    out.append(("跑的时候就弄错，记的和跑的一致", not miss, f"{len(RUN_FAULTS)} 种，该抓的那一条没抓住的 {miss or 0}。各由哪几条抓住：" + "；".join(told)))
    F = data_faults()
    miss = [f[0] for f, rules in zip(F, by["data"]) if f[3] not in rules]
    out.append(("记录被改了", not miss, f"{len(F)} 种，该抓的那一条没抓住的 {miss or 0}。各由哪几条抓住：" + "；".join(f"{f[0]} → {' + '.join(sorted(r)) or '没有'}" for f, r in zip(F, by["data"]))))
    miss = [n for (n, _), x in zip(COUNT_FAULTS, by["wrong"]) if not x]
    out.append(("数法错了，手算的例子看得出", not miss, f"{len(COUNT_FAULTS)} 种，没看出来的 {miss or 0}。各由哪个例子看出：" + "；".join(f"{n} → {'、'.join(x[:2]) or '没有'}" for (n, _), x in zip(COUNT_FAULTS, by["wrong"]))))
    return out


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"L 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
