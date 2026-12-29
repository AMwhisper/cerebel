"""看得晚、看得抖（Q）的合成检查和假记录（设计见 docs/gen2/late.md 第 6 节第 10、11 条和登记），不开仿真。

    python -m cerebel.evaluation.late_synth
真的 Late、P 的 Follow 和 Slide、Pausable、Cerebel、运行循环和记录的写法；世界、策略、剧本借 P 的 again_synth，都是假的。P、N、J 的旧记录也由它造。
Air     P 的假世界，另让东西的朝向、关节、标记点一直极慢地变：晚没晚，每一项都看得出
Act     照剧本走的场景：手、东西、两指、手腕都由剧本定；抖的表也由剧本给，抖多少、在第几份报告，都是手算得出的
弄错    MUTANTS 把 late.py 的源码改一处再跑，记的和跑的一致；DATA_FAULTS 是记录被改了；COUNT_FAULTS 是数法错了，手算的例子要看得出。每种写明该由哪一条抓住，跑到报错的不算
"""
import contextlib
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
from cerebel.evaluation import again_design as gd
from cerebel.evaluation import again_stats as gt
from cerebel.evaluation import again_synth as syn
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import late as lt
from cerebel.evaluation import late_design as qd
from cerebel.evaluation import late_stats as qt
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.align_design import GOAL, HERE, NOW, THING

asyn, ws, ps, OBJECTS = syn.asyn, syn.ws, syn.ps, syn.OBJECTS
ZERO, EXACT, PUSH, SEES = qt.ZERO, qt.EXACT, qt.PUSH, (qt.ZERO, *qt.SEES)
FROM, WHEN = {"git_dirty": False}, {HERE: None, THING: 10, GOAL: 0}
door = syn.door


# ======================================================================
# 假世界
# ======================================================================
def stir(s, t, which=slice(None)):
    """朝向绕竖直轴慢慢转，关节、标记点慢慢挪：都小得不碍事。"""
    s["obj_quat"][which] = (Rotation.from_rotvec([0, 0, 1e-4 * t]) * Rotation.from_quat(s["obj_quat"][which])).as_quat()
    return s | {"fixture_qpos": 1e-5 * t * np.arange(1.0, 5.0), "site_pos": s["site_pos"] + 1e-7 * t}


class Air(syn.Field):
    """low：要抓的最多只升到离桌这么高（米），差一点点不算拿起来。jam：拿起来几步就掉，两指却合不严。"""
    low, jam = None, False

    def reset(self, init=None, seed=None, fixtures=None):
        super().reset(init, seed, fixtures)
        self.slips = 4 if self.jam else self.slips
        return self._state()

    def opening(self):
        w = super().opening()
        return max(w, 0.0022) if self.jam else w

    def _state(self):
        s = stir(super()._state(), self.t)
        if self.low is not None:
            i = OBJECTS.index(self.job.thing)
            s["obj_pos"][i, 2] = min(s["obj_pos"][i, 2], asyn.TABLE + self.low)
        return s


def air(k, e):
    """P 那边同一个编号的世界，换成 Air。"""
    with mock.patch.object(syn, "Field", Air):
        w = syn.field(k, e)
    w.low, w.jam = 0.028 if e % 20 == 13 else None, e % 20 == 0
    return w


route = syn.route
vector = lambda a, k, e: None if a == HERE else (lambda m: None if m.get("nowhere") else m["placed"]["offset"])(old_n(a, k, e)["meta"])
task_of = lambda x: qd.task(x["instr"], x["episode"], x["see"], x["slide"])


def line_of(see, a, k, e):
    v = qd.ARMS[see]
    return qt.one(see, a, k, e, WHEN[a], v.late, v.jitter, v.push)


@cache
def old_n(a, k, e, way=gt.WALK):
    """N 的边走边对；J 的现在。"""
    r = ws.play(ad.task(a, way, k, e), new=way == gt.WALK, world=air(k, e), policy=route(k, e))
    r["meta"].update(batch=gt.WALK if way == gt.WALK else "here", git_commit=gt.N_COMMIT if way == gt.WALK else gt.J_COMMIT)
    return r


@cache
def old_p(a, k, e, way=gt.AGAIN):
    """P 的更新、冻结：原位的不滑。"""
    r = syn.play(gd.task(k, e, way, None if a == HERE else a, WHEN[a]), vector(a, k, e), world=air(k, e), policy=route(k, e))
    r["meta"].update(batch="still" if a == HERE else "main", git_commit=qt.P_COMMIT)
    return r


def exact(a, k, e):
    """准的那一局，照登记取 P 的或者 N 的。"""
    return old_n(a, k, e) if a == HERE and e >= qt.SCALE.get(qt.STILL, qt.STILL) else old_p(a, k, e)


def beside(a, k, e):
    return old_n(HERE, k, e, NOW) if a == HERE else old_p(a, k, e, gt.WALK)


def play(x, how=lt, world=None, policy=None, vec=None):
    """清单里的一项 → 假记录。"""
    a, k, e = qt.where(x), x["instr"], x["episode"]
    return syn.play(task_of(x), vec or vector(a, k, e), how=how, world=world or air(k, e), policy=policy or route(k, e))


def audit(x, rec, base, vec=None, beside_=None):
    """一局照正式的核法核 → ({抓住的是哪几条}, 问题, 核了多少, check 的结果, 推和不推从哪步分开)。beside_：不推的同编号，推的那支才有。"""
    got = qt.check(rec, x, base, vec)
    bad, n, split = got["bad"], got["n"], None
    if got["x"] is not None:
        d, many, split = qt.feeds(rec, got, asyn.VEC[ps.TEXTS[x["instr"]]], None, Config())
        bad, n = bad + d, n + Counter({"采样": many})
        if beside_ is not None:
            bad, n = bad + qt.upto(rec, beside_, split, "推和不推", own=True), n + Counter({"对不推": 1})
    return {r for r, _ in bad}, bad, n, got, split


IDS = (0, 1, 2, 3, 4, 6, 8, 9, 13, 16, 17, 21, 27, 205, 317)        # 同 P，另加 13 差一点点才算拿起来、0 掉了两指没合严：17 N 摆不成；8 拿不起来；27、317 早早松手；2、4 目的地被推开；1、21 早早合爪；6、16 手被挡住；9 看得见东西在哪


def clean(job):
    """同一个编号，几格、八支（零误差的也在内）都跑一遍，照正式的核法核。→ (问题, 走到了哪些)。"""
    k, e = job
    bad, went = [], Counter()
    with door():
        for a in [HERE, *(a for a, kk in gt.CELLS if kk == k)]:
            vec = vector(a, k, e)
            if a != HERE and vec is None:
                went["N 摆不成，不跑"] += 1
                continue
            base, kept = exact(a, k, e), {}
            qt.arm(base, qt.exact_of(base), {"slide": None if a == HERE else a, "late": 0, "jitter": 0, "push": False})
            for see in SEES:
                x = line_of(see, a, k, e)
                rec = kept[see] = play(x, vec=vec)
                _, d, n, got, split = audit(x, rec, old_p(a, k, e) if see == ZERO else base, vec, kept["late4"] if see == PUSH else None)
                bad += [f"{x['path']}：{d[:2]}"] if d else []
                z = qt.arm(rec, got, x)
                went.update({f"{see} 做成": z["success"], "没做成": not z["success"], "从头到尾和准的没有不同": see != ZERO and got["part"][0] is None, "因为账分开": z["part by"] == "账", "两个拿起来不同步": z["true"] != z["sensed"], "只有真的": bool(z["true"]) and not z["sensed"], "只有看到的": bool(z["sensed"]) and not z["true"], "先松手才认": bool(z["true"] and z["sensed"] and z["let"]) and z["let"] < z["sensed"],
                             "拆不开": z["carry"] is not None and z["carry"][1] is None, "没动也认": sum(z["calm"]) > 0, "推过": bool(z["push"]) and z["push"][0] > 0, "推了进采样": bool(z["push"]) and z["push"][1] > 0, "推和不推整局相同": see == PUSH and split is None, "停滞报过": z["stall"] is not None, "中层自己报过停滞": z["said"] is not None})
    return bad, went


# ======================================================================
# 照剧本走
# ======================================================================
S_, R_ = asyn.steps_, lambda a, b: list(range(a, b + 1))
OLD = syn.OLD
FAR, CLOSE_BY = syn.FAR, syn.CLOSE_BY
REAL = lt.noise


class Act(syn.Stage):
    """#9。wide、turn 是第几步 → 两指多远、手腕转到哪（转动向量）；firm：要抓的朝向跟着手腕转。别的照 P 的 Stage。"""

    def __init__(self, c):
        super().__init__(c["high"], c["grip"], 0.0, c["hand"], c["thing"], c["goal"], c["won"])
        self.wide, self.wrist, self.firm, self.quiet = c["wide"], c["turn"], c["firm"], c["quiet"]

    def _state(self):
        self.R = Rotation.from_rotvec(self.wrist(self.x))
        s = super()._state() if self.quiet else stir(super()._state(), self.t, slice(1, None))
        if self.firm:
            s["obj_quat"][0] = (self.R * Rotation.from_rotvec([0.0, 0.0, 0.3])).as_quat()
        return s


def case(see, slide=None, shut=((5, 1.0),), up=8, high=None, wide=lambda n: 0.02, hand=lambda n: FAR, thing=lambda n: OLD[0], goal=lambda n: (0.6, 0.6), turn=lambda n: (0.0, 0.0, 0.0), firm=False, won=10 ** 9, vec=(0.03, -0.04), after=None, shake=None, quiet=False, **want):
    """shake：{(第几份报告, 第几样, 哪个方向): 抖几毫米}，没写的是 0。quiet：别的东西的朝向、关节、标记点也一动不动。want：手算的。"""
    return dict(see=see, slide=slide, grip=S_((0, -1.0), *shut), high=high or S_((0, 0.0), *(((up, 0.05),) if up else ())), wide=wide, hand=hand, thing=thing, goal=goal, turn=turn, firm=firm, won=won, vec=vec, after=after, shake=shake or {}, quiet=quiet, want=want)


CLOSED, NEAR_, OPENED, ONCE = gt.WHY_SHUT
LATE_SHUT, GRIP = ((40, 1.0),), lambda *at: ((5, 1.0), *at)
fixed = lambda thing, p: lambda n: tuple(np.array([*p, 0.0]) - [*thing(n), 0.0])      # 手站在 p 不动，要抓的照 thing 走
COMES = lambda n: OLD[0] + [0.0 if n >= 6 else 1.0, 0.0]            # 要抓的第 6 步跳到手边上
SLIDES_ = lambda n: OLD[0] + [0.005 * max(0, n - 4), 0.0]           # 第 5 步起和手一起走，每步 5 毫米
TURN = lambda n: (0.02 * max(0, n - 5), -0.03 * max(0, n - 5), 0.04 * max(0, n - 5))
REL = np.array([0.01, 0.02, -0.06])                                 # 要抓的在手里的什么地方
HOLD_ = lambda n: tuple([0.0, 0.0, 0.05 * (n >= 8)] - Rotation.from_rotvec(TURN(n)).apply(REL))      # 抬起来的时候一起升
BUZZ = {(n, 0, 0): 3.0 * (n % 2) for n in range(1, 60)}             # 要抓的 x 方向，隔一份报告抖 3 毫米
CASES = {
    "头几步看到的都是开局": case("late4", thing=lambda n: OLD[0] + [0.003 * n, 0.0], shut=LATE_SHUT, up=None, true=None, sensed=None, doors=[(THING, 40, CLOSED)], news=R_(5, 39)),
    "晚的时候换目标": case("late2", shut=GRIP((40, -1.0)), true=8, sensed=10, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[]),
    "看到它挪过来的那一份，门正好关": case("late2", thing=COMES, hand=fixed(COMES, OLD[0] + [0.1, 0.0]), shut=LATE_SHUT, up=None, true=None, sensed=None, doors=[(THING, 8, NEAR_)], news=[]),
    "门关了才看到它滑": case("late4", THING, after=2, hand=syn.AT(6), shut=LATE_SHUT, up=None, true=None, sensed=None, doors=[(THING, 6, NEAR_)], news=[], slid=R_(3, 12)),
    "滑的时候采样": case("late2", THING, after=2, shut=LATE_SHUT, up=None, true=None, sensed=None, doors=[(THING, 40, CLOSED)], news=R_(5, 14), slid=R_(3, 12)),
    "真的拿起来就滑，中层两步以后才看到": case("late2", GOAL, after=0, shut=GRIP((40, -1.0)), true=8, sensed=10, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=R_(11, 20), slid=R_(9, 18)),
    "刚拿起来两步就松手，看到的要等第二次": case("late2", high=S_((0, 0.0), (8, 0.05), (10, 0.0), (20, 0.05)), shut=GRIP((10, -1.0), (12, 1.0), (40, -1.0)), true=8, sensed=22, let=10, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[]),
    "没拿起来，抖得像拿起来": case("jitter5", up=None, shake={(9, 0, 2): 35.0}, true=None, sensed=9, doors=[(THING, 5, CLOSED)], news=[]),
    "开局那份的高度抖得很大，一直认不出来": case("jitter5", shut=GRIP((40, -1.0)), shake={(0, 0, 2): 25.0}, true=8, sensed=None, doors=[(THING, 5, CLOSED)], news=[]),
    "隔一份报告抖一下，没动也认": case("jitter5", up=None, shut=LATE_SHUT, shake=BUZZ, true=None, sensed=None, doors=[(THING, 40, CLOSED)], news=R_(1, 39)),
    "合爪没抓着东西": case(PUSH, up=None, wide=S_((0, 0.08), (5, 0.04), (6, 0.0)), true=None, sensed=None, doors=[(THING, 5, CLOSED)], news=[], held=[]),
    "拿起来又掉了，两指没合严": case(PUSH, high=S_((0, 0.0), (8, 0.05), (14, 0.0)), wide=lambda n: 0.0022, hand=lambda n: (0.0, 1.0 + 0.003 * max(0, n - 20), 0.0), shut=GRIP((60, -1.0)), true=8, sensed=12, doors=[(THING, 5, CLOSED), (GOAL, 60, OPENED)], news=[], held=R_(5, 59), still=39),
    "两指一直在变": case(PUSH, wide=lambda n: 0.02 + 0.0006 * (-1) ** n, shut=GRIP((40, -1.0)), true=8, sensed=12, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[], held=[]),
    "一步正好变半毫米不算捏住": case(PUSH, wide=lambda n: 0.0005 * (n % 2 + 32), shut=GRIP((40, -1.0)), true=8, sensed=12, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[], held=[]),
    "松爪又合上": case(PUSH, thing=SLIDES_, shut=GRIP((12, -1.0), (15, 1.0), (40, -1.0)), true=8, sensed=15, let=12, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[], held=[*R_(5, 11), *R_(15, 39)]),
    "拿着的时候转了手腕": case(PUSH, thing=lambda n: OLD[0] + [0.02 + 0.004 * max(0, n - 5), 0.01], turn=TURN, hand=HOLD_, firm=True, shut=GRIP((40, -1.0)), high=S_((0, 0.0), (8, 0.05)), true=8, sensed=12, doors=[(THING, 1, NEAR_), (GOAL, 40, OPENED)], news=[], held=R_(5, 39)),
    "采样那两帧，一帧推了、一帧没推": case(PUSH, thing=SLIDES_, shut=((8, 1.0), (40, -1.0)), up=9, true=9, sensed=13, doors=[(THING, 8, CLOSED), (GOAL, 40, OPENED)], news=R_(9, 7), held=R_(8, 39)),
    "推了没进采样": case(PUSH, thing=SLIDES_, shut=((10, 1.0), (14, -1.0)), up=None, true=None, sensed=None, doors=[(THING, 10, CLOSED)], news=R_(9, 9), held=R_(10, 13)),
    "什么都没动，晚也看不出": case("late4", up=None, quiet=True, shut=LATE_SHUT, true=None, sensed=None, doors=[(THING, 40, CLOSED)], news=[]),
    "零误差，推开着": case(ZERO, thing=SLIDES_, shut=GRIP((40, -1.0)), true=8, sensed=8, doors=[(THING, 5, CLOSED), (GOAL, 40, OPENED)], news=[], held=R_(5, 39)),
}


@contextlib.contextmanager
def shaken(what):
    """抖的表换成剧本的，跑的、核的一起换。"""
    c = CASES[what]
    E, mm = np.zeros((1001, 7, 3)), qd.ARMS[c["see"]].jitter
    for at, v in c["shake"].items():
        E[at] = v / mm
    with mock.patch.object(lt, "noise", lambda k, e: E), mock.patch.object(qt, "table", lambda k, e: E):
        yield


def stage_line(what, see=None):
    c = CASES[what]
    v, a = qd.ARMS[see or c["see"]], c["slide"] or HERE
    return qt.one(see or c["see"], a, 9, 1, c["after"], v.late, v.jitter, v.push)


def act_out(what, how=lt, see=None, vec=None):
    """照剧本走一局。调用的外面要套 shaken。"""
    c, w = CASES[what], Act(CASES[what])
    return syn.play(qd.task(9, 1, see or c["see"], c["slide"]) | {"after": c["after"]}, vec or c["vec"], how=how, world=w, policy=ws.Told(w))


@cache
def plain_of(what):
    """同一个剧本，看真值：P 原样。"""
    c, w = CASES[what], Act(CASES[what])
    return syn.play(gd.task(9, 1, gt.AGAIN, c["slide"], c["after"]), c["vec"], world=w, policy=ws.Told(w))


def judge(what, rec, how=None):
    c = CASES[what]
    other = act_out(what, see="late4") if c["see"] == PUSH else None
    return audit(stage_line(what), rec, plain_of(what), c["vec"], other)


def edges(_=None):
    """边上的情形照剧本走：真的、看到的各在第几步拿起来，门第几步关，哪几步认，哪几步滑，哪几步拿着，都和手算的一样；每一局再照正式的核法核。"""
    bad = []
    for what, c in CASES.items():
        with shaken(what):
            r, w = act_out(what), c["want"]
            m = r["meta"]
            ok = lambda cond, text, what=what: None if cond else bad.append(f"{what}：{text}")
            rules, d, _, got, _ = judge(what, r)
            ok(not rules, d[:3])
            if rules:
                continue
            z = qt.arm(r, got, stage_line(what))
            ok((z["true"], z["sensed"], m["sensed"], m["slid"]["lift"]) == (w["true"], w["sensed"], w["sensed"], w["true"]), f"拿起来 真的 {z['true']}，看到的 {z['sensed']}")
            ok([v for v in m["heard"]["shut"]] == [list(v) for v in w["doors"]], f"门 {m['heard']['shut']}")
            ok("news" not in w or [v[1] for v in m["heard"]["news"]] == w["news"], f"认在 {[v[1] for v in m['heard']['news']]}")
            ok(r["slide_step"].tolist() == w.get("slid", []), f"滑在 {r['slide_step'].tolist()}")
            ok("let" not in w or z["let"] == w["let"], f"张爪 {z['let']}")
            ok("held" not in w or np.flatnonzero(r["late_hold"]).tolist() == w["held"], f"拿着 {np.flatnonzero(r['late_hold']).tolist() if 'late_hold' in r else None}")
            ok("still" not in w or z["push"][6] == w["still"], f"说拿着它却没动 {z['push'] and z['push'][6]}")
    # 头几步：前五份报告里的东西都是开局那一刻的，第 5 份起才往前走，一直差四步
    with shaken("头几步看到的都是开局"):
        r = act_out("头几步看到的都是开局")
    X, V = r["state_obj_pos"], r["late_things"]
    if not (all((V[n] == X[0]).all() for n in range(5)) and all((V[n] == X[n - 4]).all() for n in range(5, len(V))) and not (X[4] == X[0]).all()):
        bad.append("头几步：看到的不是开局那一刻的，或者后来没有晚四步")
    # 转手腕：看到的那一刻已经拿着，推出来的就是真的；照看到的差得远；喂的手里那样跟着走
    with shaken("拿着的时候转了手腕"):
        r = act_out("拿着的时候转了手腕")
        z = qt.arm(r, judge("拿着的时候转了手腕", r)[3], stage_line("拿着的时候转了手腕"))
    rows = np.arange(9, 40)                                         # 第 5 步拿住，第 9 步起看到的也已经在手里
    gap = np.linalg.norm(r["late_fwd_pos"][rows] - r["state_obj_pos"][rows, 0], axis=1).max()
    if gap > 1e-9 or qt.apart(r["late_fwd_quat"][rows], r["state_obj_quat"][rows, 0]).max() > 1e-9 or np.linalg.norm(r["late_things"][rows, 0] - r["state_obj_pos"][rows, 0], axis=1).min() < 0.01 or z["push"][5] >= z["push"][4]:
        bad.append(f"转手腕：推出来的离真的 {1000 * gap} 毫米")
    # 哪几次采样推了、喂的变了
    for what, want in (("采样那两帧，一帧推了、一帧没推", [[0, 0, 0], [0, 1, 1], [1, 1, 1]]), ("推了没进采样", [[0, 0, 0]] * 3), ("零误差，推开着", [[0, 0, 0]] * 3)):
        with shaken(what):
            r = act_out(what)
            split = judge(what, r)[4]
        if r["late_used"][:3].astype(int).tolist() != want or split != (9 if want[1][2] else None):
            bad.append(f"{what}：采样那两帧 {r['late_used'][:3].astype(int).tolist()}，第 {split} 步分开")
    # 从头到尾没有不同的：整局比，一行都不差
    with shaken("什么都没动，晚也看不出"):
        what = "什么都没动，晚也看不出"
        r = act_out(what)
        if judge(what, r)[3]["part"] != (None, None) or not wt.hs.same(r["state_eef_pos"], plain_of(what)["state_eef_pos"]):
            bad.append("什么都没动：却和准的不同")
    # 没动也认：每一次都是
    with shaken("隔一份报告抖一下，没动也认"):
        what = "隔一份报告抖一下，没动也认"
        r = act_out(what)
        z = qt.arm(r, judge(what, r)[3], stage_line(what))
    if (z["news"], z["calm"], z["part"], z["part by"]) != ([39, 0], [39, 0], 2, "账"):
        bad.append(f"没动也认 {z['news'], z['calm'], z['part'], z['part by']}")
    return bad


# ======================================================================
# 跑的时候就弄错：把 late.py 的源码改一处再跑
# ======================================================================
SOURCE = Path(lt.__file__).read_text()


def mutant(*pairs):
    s = SOURCE
    for a, b in pairs:
        if s.count(a) != 1:
            raise ValueError(f"源码里有 {s.count(a)} 处：{a}")
        s = s.replace(a, b)
    m = types.ModuleType("late_mutant")
    exec(compile(s, "late_mutant", "exec"), m.__dict__)
    if lt.noise is not REAL:                                        # 剧本给的抖
        m.noise = lt.noise
    return m


GIVEN, BOOK, SENT, WHEN_, GATE, SLID, FEED, HIST, CARRY, STREAM, WON, PART, NIL = "看到的", "命令和账", "送进环境的", "什么时候换、什么时候不加", "门和认", "滑", "喂的五样", "真的历史、当前状态", "随手推", "随机流", "判成没成", "分开以前和准的", "零误差"
SHAKES, OBSERVED, HANDED = "            e = self.sigma * self.table[self.count]\n", "        ev = super().observe(seen)\n", "        super().reset(seen, seed)\n"
TAPE = "deque([{k: np.array(state[k]) for k in LAGGED}] * (self.lag + 1), maxlen=self.lag + 1)"
LAGS_, HANDS_ = 'LAGGED = ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")', "        (p0, q0), (p1, q1) = self.hands[0], self.hands[-1]          # 那时的手，现在的手\n"
MADE, LOOKS, SEES_ = "        return made[-1]\n", "        out = plain = super().look()\n", "        self.count += 1\n"
TURN_ = "        turn = Rotation.from_quat(q1) * Rotation.from_quat(q0).inv()\n"
TRUTH = (SEES_, SEES_ + "        self.truth = {k: np.array(v) for k, v in state.items()}\n")
PUT = "    # ---------------- 随手推 ----------------\n"
WRIST, HALF_, RELEASE, SECOND = "拿着的时候转了手腕", "采样那两帧，一帧推了、一帧没推", "松爪又合上", "真的拿起来就滑，中层两步以后才看到"
LOW, HIGH, LATE, PUSHED = ("low", GOAL, 9, 3), ("high", THING, 1, 3), ("late4", GOAL, 9, 3), (PUSH, GOAL, 9, 3)
MUTANTS = (                                                         # (弄错了什么, 改哪几处, 该抓住的那一条, 在哪个剧本、哪一局上试)
    ("手也晚了", ((LAGS_, LAGS_[:-1] + ', "eef_pos", "eef_quat")'),), GIVEN, LATE), ("爪子也晚了", ((LAGS_, LAGS_[:-1] + ', "gripper_qpos")'),), GIVEN, LATE), ("朝向没晚", ((LAGS_, LAGS_.replace('"obj_quat", ', "")),), GIVEN, LATE), ("标记点没晚", ((LAGS_, LAGS_.replace('"site_pos", ', "")),), GIVEN, LATE), ("关节没晚", ((LAGS_, LAGS_.replace(', "fixture_qpos"', "")),), GIVEN, LATE),
    ("判成没成用了看到的", (("    def step(self, cmd):\n        state = self.scene_", "    def check(self, goal):\n        return bool(self.late_won[-3:-2] and self.late_won[-3])\n\n    def step(self, cmd):\n        state = self.scene_"),), WON, LATE), ("东西什么时候滑用了看到的", ((OBSERVED, OBSERVED + "        self.scene.slide_lift = self.changed\n"), (MADE, "        made[-1].scene = scene\n" + MADE)), SLID, SECOND),
    ("多晚一步", ((TAPE, TAPE.replace("self.lag + 1", "self.lag + 2")),), GIVEN, LATE), ("少晚一步", ((TAPE, TAPE.replace("self.lag + 1", "self.lag")),), GIVEN, LATE), ("头几步拿了现在的", (("self.tape[0].items()", "self.tape[0 if self.count >= self.lag else -1].items()"),), GIVEN, "头几步看到的都是开局"),
    ("旧帧又抽了一次抖", ((LOOKS, '        f = self.core.hist.frames[0]\n        f["obj_pos"] = f["obj_pos"] + self.sigma * self.table[self.count + 1][:4]\n' + LOOKS),), FEED, HIGH), ("几份报告共用一个抖", ((SHAKES, SHAKES.replace("self.count]", "self.count // 2]")),), GIVEN, HIGH), ("同一件设施的标记点各抖各的", (("e[list(SITE_OF)]", "self.sigma * self.table[self.count + 1]"),), GIVEN, HIGH), ("高度没抖", ((SHAKES, SHAKES.replace("self.count]", "self.count] * [1, 1, 0]")),), GIVEN, HIGH), ("毫米当厘米", (("self.lag, self.sigma, self.table, self.push = lag, sigma,", "self.lag, self.sigma, self.table, self.push = lag, 10 * sigma,"),), GIVEN, HIGH),
    ("各支用了不同的抖", (('noise(task["instr"], task["episode"])', 'noise(task["instr"], task["episode"] + 1000 * task["late"])'),), GIVEN, LOW), ("只弄错没有采样到的那几帧", ((OBSERVED, '        if self.count % 8 in range(1, 7):\n            seen["obj_pos"] = np.array(state["obj_pos"])\n' + OBSERVED),), GIVEN, LATE), ("抖动了策略的随机数", ((LOOKS, "        import torch\n        torch.rand(1, generator=self.core.gen)\n" + LOOKS),), STREAM, HIGH),
    ("开局的高度漏进了真值", ((HANDED, HANDED + '        self.z0 = float(state["obj_pos"][self.thing][2])\n'),), WHEN_, "开局那份的高度抖得很大，一直认不出来"), ("门漏进了真值", (TRUTH, (PUT, "    def follow(self, state, was):\n        super().follow(self.truth, was)\n\n" + PUT)), GATE, "看到它挪过来的那一份，门正好关"), ("账漏进了真值", (TRUTH, (PUT, '    def off_goal(self, state):\n        return super().off_goal(getattr(self, "truth", state))\n\n' + PUT)), WHEN_, SECOND),
    ("两帧里的一帧漏进了真值", (TRUTH, (LOOKS, '        if self.count:\n            self.core.hist.frames[1] = self.truth\n' + LOOKS)), FEED, HIGH), ("硬让两个拿起来相等", (TRUTH, (PUT, "    def lifted(self, state):\n        return super().lifted(self.truth)\n\n" + PUT)), WHEN_, "晚的时候换目标"),
    ("推的时候账也改了", ((OBSERVED, '        self.hands.append((seen["eef_pos"], seen["eef_quat"]))\n        seen["obj_pos"][self.thing] = self.carry(seen)[0]\n' + OBSERVED), ('        self.hands.append((seen["eef_pos"], seen["eef_quat"]))\n        self.ahead.append', "        self.ahead.append")), GIVEN, PUSHED), ("推的时候门也改了", ((PUT, '    def follow(self, state, was):\n        s = {k: np.array(v) for k, v in state.items()}\n        if self.push and self.lag > 0 and self.holding:\n            s["obj_pos"][self.thing] = s["obj_pos"][self.thing] + state["eef_pos"] - self.hands[1][0]\n        super().follow(s, was)\n\n' + PUT),), GATE, PUSHED),
    ("没拿着也推", (("self.lag > 0 and self.holding):", "self.lag > 0):"),), CARRY, PUSHED), ("松爪以后还推", (("self.holding = self.grip > 0 and g >= HOLD_GAP and (self.holding or abs(g - self.gap) < HOLD_STILL)", "self.holding = self.holding or self.grip > 0 and g >= HOLD_GAP and abs(g - self.gap) < HOLD_STILL"),), CARRY, RELEASE), ("两指合严了还算拿着", (("self.grip > 0 and g >= HOLD_GAP and", "self.grip > 0 and"),), CARRY, "合爪没抓着东西"), ("只推位置，没转朝向", (("(turn * Rotation.from_quat(q)).as_quat(), True", "q, True"),), CARRY, WRIST), ("转反了", ((TURN_, "        turn = Rotation.from_quat(q0) * Rotation.from_quat(q1).inv()\n"),), CARRY, WRIST), ("没跟着手腕转", ((TURN_, "        turn = Rotation.identity()\n"),), CARRY, WRIST),
    ("先减账再推", (('        g["obj_pos"][self.thing], g["obj_quat"][self.thing] = x, q\n', '        o, turn = np.array([*self.o, 0.0]), Rotation.from_quat(self.hands[-1][1]) * Rotation.from_quat(self.hands[0][1]).inv()\n        g["obj_pos"][self.thing], g["obj_quat"][self.thing] = x + o - turn.apply(o), q\n'),), FEED, WRIST), ("拿这一步的手去配那时的东西", ((HANDS_, HANDS_.replace("self.hands[0], self.hands[-1]", "self.hands[-1], self.hands[-1]")),), CARRY, WRIST), ("手少往回一步", ((HANDS_, HANDS_.replace("self.hands[0],", "self.hands[1],")),), CARRY, WRIST), ("两帧都用这一步算的", (("zip(hist.frames, self.ahead)]", "zip(hist.frames, [self.ahead[-1]] * 2)]"),), FEED, WRIST), ("推的时候用了真的东西位置", (TRUTH, ("        return p1 + turn.apply(x - p0)", '        return p1 + turn.apply(self.truth["obj_pos"][self.thing] - p0)')), CARRY, WRIST),
    ("晚 0 还推", (("self.push and self.lag > 0 and self.holding", "self.push and self.holding"),), CARRY, "零误差，推开着"), ("推的账没有照着减", (("            self.used.pop()                                         # 同一次采样，减数只记一遍\n", ""),), "长度", WRIST), ("喂的变没变，记反了", (("plain[k].numpy().tobytes() != out[k]", "plain[k].numpy().tobytes() == out[k]"),), CARRY, WRIST), ("零误差的那支，多记进了 P 的列", (("        out = super().arrays() | {", '        out = super().arrays() | {"again_extra": np.zeros(1), '),), NIL, "零误差，推开着"))


def run_of(where, how=lt):
    """在哪儿试 → 一局的核对结果里抓住的是哪几条。"""
    if isinstance(where, str):
        with shaken(where):
            return judge(where, act_out(where, how))[0]
    see, a, k, e = where
    with door():
        x, vec = line_of(see, a, k, e), vector(a, k, e)
        return audit(x, play(x, how, vec=vec), exact(a, k, e), vec, play(line_of("late4", a, k, e), vec=vec) if see == PUSH else None)[0]


def fault(i):
    """第 i 种 → 抓住的是哪几条。先照对的走一遍，对的不能有问题。"""
    _, pairs, _, where = MUTANTS[i]
    if run_of(where):
        return set()
    with shaken(where) if isinstance(where, str) else contextlib.nullcontext():
        how = mutant(*pairs)
    return run_of(where, how)


# ======================================================================
# 记录被改了
# ======================================================================
def data_faults():
    """[(弄错了什么, 哪个剧本, 怎么改, 该抓住的)]"""
    tiny = lambda v: np.nextafter(v, np.asarray(np.inf, np.asarray(v).dtype))
    cell = lambda key, at, how=tiny: lambda r: r[key].__setitem__(at, how(r[key][at]))
    meta = lambda f: lambda r: f(r["meta"])
    off, B, W, S, Z = lambda v: not v, "隔一份报告抖一下，没动也认", WRIST, SECOND, "零误差，推开着"
    out = [("没采样的那一步，摘要不同", B, cell("late_given", (11, 4), lambda v: "x"), GIVEN), ("手的摘要不同", S, cell("late_given", (3, 0), lambda v: "x"), GIVEN), ("记下来的东西位置差末位", B, cell("late_things", (11, 0, 0)), GIVEN), ("记下来的标记点差末位", B, cell("late_sites", (11, 6, 2)), GIVEN), ("记的抖的表不是那一张", B, meta(lambda m: m.update(noise="x")), GIVEN), ("记的晚几步不对", S, meta(lambda m: m.update(late=3)), GIVEN), ("记的抖几毫米不对", B, meta(lambda m: m.update(sigma=0.002)), GIVEN), ("推没推，记反了", S, meta(lambda m: m.update(push=True)), GIVEN)]
    out += [("真的状态差末位，看到的没跟着变", S, cell("state_obj_pos", (4, 1, 0)), GIVEN), ("看到的拿起来在第几步", S, meta(lambda m: m.update(sensed=9)), WHEN_), ("拿着，差一步", W, cell("late_hold", 5, off), CARRY), ("推出来的位置差 2e-9 毫米", W, cell("late_fwd_pos", (20, 0), lambda v: v + 2e-12), CARRY), ("推出来的朝向差一点", W, lambda r: r["late_fwd_quat"].__setitem__(20, (Rotation.from_quat(r["late_fwd_quat"][20]) * Rotation.from_rotvec([2e-9, 0, 0])).as_quat()), CARRY), ("没推的那一行差末位", W, cell("late_fwd_pos", (2, 1)), CARRY), ("采样那一次推了没有", W, cell("late_used", (1, 0), off), CARRY), ("喂的变没变", W, cell("late_used", (2, 2), off), CARRY)]
    out += [("推出来的，采样以前改过", W, cell("late_fwd_pos", (16, 0), lambda v: v + 1e-6), FEED), ("喂的东西差末位", W, cell("fed_things", (2, 1, 0, 0)), FEED), ("采样时历史的摘要不同", B, meta(lambda m: m["samples"][2].update(hist="x")), HIST), ("叫模型以后，历史变了", B, meta(lambda m: m["calls"][-1].update({"hist after": "x"})), HIST), ("照真的场景读的成立，和中层判的不同", S, cell("late_won", 30, off), WON), ("中层自己报的停滞少一次", "没拿起来，抖得像拿起来", meta(lambda m: m["events"].append({"kind": "stalled", "step": 60, "instruction": "", "instr_step": 60, "retries": 0, "info": None})), "停滞")]
    out += [("真的拿起来，滑的那一层认的不对", S, meta(lambda m: m["slid"].update(lift=10)), SLID), ("平移以后差末位", S, cell("slide_after", (3, 31)), SLID), ("平移以前，不是上一步那一份", S, cell("slide_before", (3, 12)), SLID), ("滑没滑，少标一步", S, cell("slide_on", 10, off), SLID), ("认的在哪差末位", S, cell("again_seen", (12, 1)), GATE), ("门关的步", B, meta(lambda m: m["heard"]["shut"][0].__setitem__(1, 39)), GATE)]
    out += [(f"账里的 {c} 差末位", B, cell(f"walk_{c}", (20, 1)), BOOK) for c in "uaBwS"] + [("门口抄的差末位", B, cell("walk_sent", (20, 0)), SENT), ("分开以前的状态差末位", S, cell("state_eef_pos", (4, 2)), PART), ("分开以前的命令差末位", "晚的时候换目标", lambda r: [r[c].__setitem__((3, 4), tiny(r[c][3, 4])) for c in ("walk_raw", "action_cmd", "walk_sent", "action_policy")], PART), ("从头到尾该相同的，最后一行差末位", "什么都没动，晚也看不出", cell("state_eef_quat", (-1, 1)), PART), ("零误差的，最后一行差末位", Z, cell("state_eef_quat", (-1, 1)), NIL), ("零误差的，meta 多了一项", Z, meta(lambda m: m.update(别的=1)), NIL), ("零误差的，记的第几步起不加", Z, meta(lambda m: m["walk"].update(over=39)), NIL)]
    out += [("起点，爪子的内部目标差末位", S, cell("gripper_action_start", (0,)), "起点"), ("种子差一个", S, meta(lambda m: m.update(seed=m["seed"] + 1)), "起点"), ("后来有一次采样的随机流不同", S, meta(lambda m: m["samples"][-1].update(noise="x")), STREAM), ("控制器的点差 2e-9 毫米", B, cell("again_point", (7, 1), lambda v: v + 2e-12), "控制器的点"), ("策略原来的有一步超过 1", B, cell("walk_raw", (-1, 0), lambda v: np.float32(1.01)), "策略原来的超过 ±1"), ("有一步记成停着的", B, cell("held", 30, lambda v: 1), "停"), ("看到的有坏数", B, cell("late_things", (3, 0, 0), lambda v: np.nan), "非有限数"), ("少一份报告", B, lambda r: r.update(late_given=r["late_given"][:-1]), "长度"), ("推的少一行", W, lambda r: r.update(late_fwd_quat=r["late_fwd_quat"][:-1]), "长度"), ("不推的却有推的记录", B, lambda r: r.update(late_hold=np.zeros(len(r["late_things"]), bool)), "长度")]
    return out + [("推和不推，分开以前看到的不同", W, "other", "推和不推")]


def data_fault(i):
    _, what, f, _ = data_faults()[i]
    with shaken(what):
        rec = ws._copy(act_out(what))
        if judge(what, rec)[0]:
            return set()
        if f == "other":                                            # 改的是不推的那一局
            other = ws._copy(act_out(what, see="late4"))
            other["late_sites"][3, 0, 0] += 1e-9
            return audit(stage_line(what), rec, plain_of(what), CASES[what]["vec"], other)[0]
        f(rec)
        return judge(what, rec)[0]


# ======================================================================
# 数法的手算例子
# ======================================================================
def toy(late=0, jitter=0, push=False, shake=None, a=None, k=9, T=100, fwd=None, used=None, **kw):
    """手写的一个记录，看到的照登记另拼 → (记录, check 的那几样, 清单里的一项)。shake：{(第几份报告, 第几样, 哪个方向): 几毫米}。fwd：第几行 → 推出来的离真的多远（米，三个方向）。"""
    r, E = syn.toy(a=a, k=k, T=T, **kw), np.zeros((1001, 7, 3))
    for at, v in (shake or {}).items():
        E[at] = v / jitter
    r["count"], r["state_fixture_qpos"] = np.zeros(T, int), np.zeros((T + 1, 4))
    r["meta"]["episode"] = 0
    V, line = qt.seen(r, E, late, jitter), {"slide": a, "late": late, "jitter": jitter, "push": push}
    on = qt.holding(r) if push else None
    if push:
        i = OBJECTS.index(ad.JOBS[k].thing)
        r["late_fwd_pos"] = r["state_obj_pos"][:, i] + (np.array([fwd(n) for n in range(T + 1)]) if fwd else 0.0)
        r["late_used"] = np.array(used or [[False] * 3])
    return r, {"x": gt.replay(V, True), "V": V, "lift": qt.lifted(r), "hold": on, "push": on, "part": (None, None)}, line, E


def arm_(**kw):
    r, got, line, E = toy(**kw)
    with mock.patch.object(qt, "table", lambda k, e: E):
        return qt.arm(r, got, line)


def by_hand(_=None):
    """一支一份，拿手算得出的例子对。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    near = lambda x, y, d=1e-6: x is not None and y is not None and abs(x - y) < d
    # 账：第 11～20 步滑，每步 5 毫米；晚 4 步，第 n 份报告看到第 n − 4 行
    G = dict(a=THING, T=80, lift=None, leave=None, at=range(11, 21), piece=(0.003, 0.004), late=4)
    x = arm_(**G, close=22)
    B = w = S = aim = 0.0
    for n in range(1, 22):                                          # 走完第 21 步的账
        d = min(0.0054, aim - B)
        B, w = B + d, 0.6 * w + 0.4 * d
        S, aim = S + w, 0.005 * min(10, max(0, n - 4 - 10))
    ok(near(x["grab"][0], 1000 * (0.05 - S)) and near(x["grab"][1], 15.0) and near(x["grab"][2], 1000 * (0.035 - S)), f"合爪以前：离账上、没认的 15 毫米、欠着的 {x['grab']}")
    ok(x["news"] == [7, 0] and x["calm"] == [0, 0] and x["door grab"][:2] == [22, gt.WHY_SHUT[0]] and near(x["door grab"][2], 15.0), f"真的动了才认的，不算没动也认；合爪那一步关门，漏了 15 毫米 {x['news'], x['calm'], x['door grab']}")
    ok(near(arm_(**G, close=60)["grab"][1], 0.0) and arm_(**G, close=None)["grab"] is None, "滑完早就认全了，没认的是 0；没合过爪的没有")
    C = dict(k=9, T=90, close=10, lift=20)
    x = arm_(**C, leave=22, late=4)
    ok((x["true"], x["sensed"], x["let"]) == (20, None, 22) and x["carry"][1:] == [None, None] and near(x["carry"][0], 0.0), f"张爪的时候中层还没换目标：拆不开，不当 0 {x['carry']}")
    x = arm_(**C, a=GOAL, at=range(21, 31), piece=(0.0, 0.005), leave=30, late=4)
    ok(x["sensed"] == 24 and near(x["carry"][1], 20.0) and x["over"] == 30 and (x["pieces"], x["first"]) == (10, 21), f"张爪以前：第 29 步末真的滑了 45 毫米，认到第 25 行的 25 毫米 {x['carry'], x['sensed']}")
    x = arm_(**C, leave=40, jitter=5, shake={(0, 0, 2): 30.0})
    ok((x["true"], x["sensed"], x["over"], x["let"]) == (20, None, None, 40) and x["carry"] is not None, "看到的一直没有：张爪照真的拿起来以后数")
    ok(arm_(k=9, T=90, close=10, lift=None, leave=None, jitter=5, shake={(30, 0, 2): 31.0})["sensed"] == 30, "没拿起来，看到的像")
    # 没动也认：隔一份抖 3 毫米；抖完全一样的不算动
    buzz = {(n, 0, 0): 3.0 * (n % 2) for n in range(1, 60)}
    x = arm_(k=9, T=60, close=30, lift=None, leave=None, jitter=5, shake=buzz)
    ok(x["news"] == [29, 0] == x["calm"], f"抖一下就认一次，都是没动也认 {x['news'], x['calm']}")
    x = arm_(k=9, T=60, close=30, lift=None, leave=None, jitter=5, shake=buzz, thing_at=[(n, (0.0011 * n, 0.0)) for n in range(61)])
    ok(x["calm"] == [0, 0] and x["news"][0] > 10, f"真的每步走 1.1 毫米：认了不算没动 {x['news'], x['calm']}")
    # 每步变多少：手每步 3 毫米，命令一步 0.1、一步 −0.1
    cmd = np.zeros((60, 3))
    cmd[:, 0] = 0.1 * (-1.0) ** np.arange(60)
    x = arm_(k=9, T=60, close=30, lift=None, leave=None, cmd=cmd, hand=lambda s: (0.003 * s, 5.0, 0.0))
    ok(near(x["hand"], 3.0) and near(x["command"], 0.2) and near(x["ledger"], 0.0), f"手、命令、账每步变多少 {x['hand'], x['command'], x['ledger']}")
    x = arm_(k=9, T=60, close=30, lift=None, leave=None, hand=lambda s: (0.003 * min(s, 30), 5.0, 0.0) if s <= 30 else (9.0, 9.0, 0.0))
    ok(near(x["hand"], 3.0), "门关以后手怎么走都不算")
    # 响应：第 1 份报告抖 (2, 0)，第 3、4 份 (0, 1) 毫米，开局那份、第 5 份、别的东西的不算；手第 3 步往 x 走 1 毫米，第 4 步往 y 走 2 毫米
    path = lambda s: (0.001 * (s >= 3), 5.0 + 0.002 * (s >= 4), 0.0)
    x = arm_(k=9, T=60, close=30, lift=None, leave=None, jitter=5, shake={(0, 0, 1): 7.0, (1, 0, 0): 2.0, (3, 0, 1): 1.0, (4, 0, 1): 1.0, (5, 0, 0): 100.0, (2, 1, 0): 50.0}, hand=path)
    ok(near(x["resp"][1], 6.0) and np.allclose(x["resp"][0], [2, 2, 2, 0, 0, 0, 0], atol=1e-9), f"响应：分子 {x['resp']}")
    ok(arm_(k=9, late=4)["resp"] is None, "不抖的没有响应")
    # 停滞：手和东西一直不动，满 40 步报一次，报完重新数；东西动过 1 厘米以上的窗不算
    still = lambda **kw: (lambda r: (r["state_eef_pos"].__setitem__(slice(None), [0.0, 5.0, 0.0]), qt.stalls(r))[1])(toy(k=9, T=100, close=None, lift=None, leave=None, **kw)[0])
    ok(still() == [40, 80] and still(thing_at=[(n, (0.011, 0.0)) for n in range(10, 101)]) == [50, 90] and still(thing_at=[(n, (0.0099, 0.0)) for n in range(10, 101)]) == [40, 80], f"停滞照规则另算 {still()}")
    r, got, line, _ = toy(k=9, T=100, close=None, lift=None, leave=None, events=(77,))
    r["state_eef_pos"][:] = [0.0, 5.0, 0.0]
    z = qt.arm(r, got, line)
    ok((z["stall"], z["said"]) == (40, 77), f"停滞两个数：照真的另算，中层自己报的 {z['stall'], z['said']}")
    r["count"][-1], r["held"] = 10, r["held"][:80]
    ok(qt.stalls({**r, "count": r["count"][20:], "task": r["task"][:80]}) == [40], "和完成同一步的不算")
    # 推的：合爪第 10 步、真的第 20 步拿起来、第 40 步张爪。窗是第 10～39 行，30 帧；推的每帧差 3、4 → 5 毫米
    kw = dict(k=9, T=60, close=10, lift=20, late=4, push=True, fwd=lambda n: (0.003, 0.004, 0.0), used=[[False, False, False], [False, True, True], [True, True, False]])
    x = arm_(**kw, leave=40)["push"]
    ok(x[:4] == [30, 2, 1, 30] and near(x[5], 150.0) and near(x[4], 4 * 50.0), f"推了 30 步，进了 2 次采样，变了 1 次；窗里 30 帧，推的一共差 150 毫米，照看到的差 4 帧 × 5 厘米 {x}")
    x = arm_(**kw, leave=22)
    ok(x["push"][3] == 12 and x["sensed"] is None, f"窗到真的拿起来以后第一次张爪为止，不看中层认没认 {x['push']}")
    x = arm_(**{**kw, "lift": None}, leave=None, hand=lambda s: (0.0021 * max(0, s - 30) + 0.0015 * min(max(0, s - 20), 10), 5.0, 0.0))["push"]
    ok(x[6] == 30 and x[3] == 51, f"说拿着，手走了 2 毫米它没动：30 步；没拿起来的窗到结束 {x}")
    # 差几步、末帧碰倒用真的
    ok(arm_(k=9, late=4, bend=[(ps.pd.CHEESE, 100, 100, 0.03, 0)])["bump"] and not arm_(k=9, late=4, bend=[(ps.pd.CHEESE, 90, 97, 0.03, 0)])["bump"], "末帧碰倒看真的那一帧")
    ok(near(arm_(k=9, T=90, close=10, lift=20, leave=60, a=GOAL, at=range(21, 31), piece=(0.0, 0.005))["pushed"], 0.0) and near(arm_(k=9, T=90, close=10, lift=20, leave=60, goal_at=[(90, (0.03, 0.0))])["pushed"], 30.0), "目的地自己被推多远：滑掉的减掉")
    return bad


NONE_PUSH = [10, 2, 1, 20, 100.0, 40.0, 0]
BASE = {**syn.BASE_ARM, "said": None, "true": 30, "sensed": 30, "let": 60, "over": 60, "grab": [3.0, 1.0, 2.0], "carry": [4.0, 1.0, 3.0], "door grab": [18, gt.WHY_SHUT[1], 0.5], "door carry": [50, gt.WHY_SHUT[1], 0.6], "news": [5, 6], "calm": [2, 3], "ledger": 1.0, "command": 0.1, "hand": 7.0, "part": 9, "part by": "喂的", "resp": None, "pieces": None, "first": None, "why": None, "robot": None, "other": None, "drift": None, "push": None}
SLID_ = {"pieces": 10, "first": 11, "why": gt.WHY_STOP[0], "robot": False, "other": False, "drift": 0.0}


def rows_of(change=lambda see, a, k, e: {}, many=400, few=200):
    """手写的每个编号一行：每一支都一样，照 change(哪一支, 场景, 指令, 编号) 改几项；给 None 就是摆不成。"""
    out = []
    for k in qt.INSTR:
        for e in range(many):
            arms = {}
            for a, kk in qt.CELLS:
                for see in (EXACT, *qt.SEES, qt.COLD) if kk == k else ():
                    if e >= (many if see in (EXACT, "low") else few):
                        continue
                    c = change(see, a, k, e)
                    base = BASE | (SLID_ if a != HERE else {}) | ({"resp": [[1.0, 0, 0, 0, 0, 0, 0], 2.0]} if see in qt.SHAKEN else {}) | ({"push": NONE_PUSH} if see == PUSH else {}) | ({"part": None, "part by": None} if see == EXACT else {})
                    arms[qt.arm_of(a, see)] = None if c is None else base | c
            out.append({"instr": k, "episode": e, "start": e % ad.STARTS, "arms": arms, "n here": BASE})
    return out


def whole_report(_=None):
    """整张报表：线正好碰着、分母、用谁当对照、哪几个编号、交互、响应、拆不开的、预测、怎么读，都拿手算得出的例子对。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    R_of = lambda *a, **kw: qt.report(rows_of(*a, **kw))
    pick, tiny = qt.picks(), Fraction(1, 10 ** 12)
    # 正好碰线：每个起点 20 个编号丢一个，正好 −5；50 个多碰倒一个，正好 +2
    x = wt.contrast(rows_of(lambda see, a, k, e: {"success": see != "low" or e >= 50, "bump": False}, 1000), qt.pair(qt.CALM, "low", EXACT), pick)
    y = wt.contrast(rows_of(lambda see, a, k, e: {"bump": see == "low" and e < 50}, 2500), qt.pair(qt.CELLS, "low", EXACT), pick, "bump")
    ok((x["lo"], x["hi"], y["lo"], y["hi"]) == (-5, -5, 2, 2) and not any(qt.passes(x, i) for i in ("一", "二", "高一", "高二", "五")) and not qt.passes(y, "三") and not qt.passes(y, "高三"), "正好 −5、+2：没过")
    ok([qt.passes({"lo": Fraction(line) + d, "hi": Fraction(line) - d}, i) for i, (_, line) in qt.LINE.items() for d in (tiny, 0, -tiny)] == [True, False, False] * 7 and not qt.passes({"lo": None, "hi": None}, "三"), "差一点点就过；碰线、没有区间都没过")
    # 哪几个编号、和谁比、摆不成的
    lost = lambda a, k, e: (a, k) == (THING, 1) and e in (112, 145, 371)
    R = R_of(lambda see, a, k, e: None if lost(a, k, e) else {"success": e % 4 > 0 if see == EXACT else e % 2 > 0 if see == "low" else see != qt.COLD})
    T, X = R["tests"], R["cross"]
    ok([T[i]["n"] for i in ("一", "二", "三", "高一", "高二", "高三", "五")] == [1600, 1997, 3597, 800, 998, 1798, 1798], f"几对 {[T[i]['n'] for i in qt.LINE]}")
    ok(T["一"]["b"] == 1200 and T["一"]["a"] == 800 and T["一"]["diff"] == -25 and T["高一"]["diff"] == 25 and T["五"]["diff"] == 0 and T["low 九格"]["n"] == 1798, "低档减准，高档减准，推减不推；拆开的只用前 200 个")
    ok((T["外面 滑开"]["n"], T["外面 原位"]["n"], T["外面 滑开"]["b"]) == (998, 800, 0), "外面的参照：前 200 个，配的是冻结、现在")
    ok(X["低档 平时"]["n"] == 800 and X["低档 平时"]["diff"] == Fraction(50 - 100 - 100 + 75) and X["高档 九格"]["n"] == 1798 and X["高档 平时"]["diff"] == Fraction(100 - 100 - 100 + 75), f"交互 = 合起来 − 只晚 − 只抖 + 准 {X['低档 平时']['diff']}")
    W = R["won"]["thing #1"]
    ok((W["exact"]["n"], W["exact 前"]["n"], W["low"]["n"], W["high"]["n"]) == (397, 198, 397, 198) and R["cells"]["thing #1 low"]["five 摆不成"] == 3 and R["cells"]["thing #1 high"]["five 摆不成"] == 2 and sum(R["cells"]["thing #1 low"][f"five {x}"] for x in wt.FIVE) == 400, "五类加起来是清单的全部")
    # 三关都过才算过；第五条、高档不救主判
    R = R_of(lambda see, a, k, e: {"success": see == PUSH or see != "low" and not (see == "late4" and e % 10 == 0), "bump": see == "high" and (a, k) == (GOAL, 9)})
    ok(R["ok"] == {"一": False, "二": False, "三": True, "高一": True, "高二": True, "高三": False, "五": True} and not R["main"] and not R["high"], f"各算各的 {R['ok']}")
    ok(R["tests"]["高三"]["diff"] == Fraction(100, 9) and [y[0] for y in qt.reading(R)] == ["主判一、二没过", "第五条过"], f"怎么读 {[y[0] for y in qt.reading(R)]}")
    ok([y[0] for y in qt.reading(R_of())] == ["主判三条过，高档三关也过", "第五条没过"] and [y[0] for y in qt.reading(R_of(lambda see, a, k, e: {"success": see != "high"}))] == ["主判三条过，高档有没过的", "第五条没过"] and [y[0] for y in qt.reading(R_of(lambda see, a, k, e: {"bump": see == "low"}))] == ["主判第三条没过", "第五条没过"], "照第 7 节怎么读")
    # 账、拆不开的、两个拿起来、响应、推的
    def meet(see, a, k, e):
        if (a, k) != (HERE, 9):
            return {}
        out = {"grab": None if e < 5 else [12.0 if e < 25 else 10.0, 1.0, 2.0], "carry": [4.0, None, None] if e < 30 else [4.0, 1.0, 3.0]}
        out |= {"true": None if e < 7 else 30, "sensed": None if e < 3 or 20 <= e < 24 else 31 if e == 50 else 40 if e == 51 else 32, "let": 35 if e in (51, 52) else 60} if see == "late2" else {}
        out |= {"resp": [[3.0 if e == 0 else 0.0] + [0.0] * 6, 1.0 if e == 0 else 2.0]} if see == "high" else {}
        out |= {"push": [4, 2, 1, 10, 50.0, 20.0, int(e < 6)] if e < 100 else [0, 0, 0, 30, 30.0, 60.0, 0], "true": 30 if e < 100 else None} if see == PUSH else {}
        return out
    R = R_of(meet)
    x, y = R["cells"]["here #9 late2"], R["push"]["here #9"]
    ok((x["grab n"], x["grab far"], x["carry n"], x["carry unsplit"], x["carry miss mid"], x["grab mid"]) == (195, 20, 200, 30, 1.0, 10.0), f"没有那件事的不算；正好 10 毫米不算超过；拆不开的单独数，不当 0 {x['grab n'], x['grab far'], x['carry unsplit'], x['carry miss mid']}")
    ok([x[w] for w in qt.WHO_LIFTED] == [189, 4, 4, 3] and (x["gap same"], x["gap less"], x["gap more"], x["gap max"], x["gap min"], x["let first"]) == (187, 1, 1, 10, 1, 1), f"两个拿起来 {[x[w] for w in qt.WHO_LIFTED], x['gap same'], x['gap less'], x['gap more'], x['let first']}")
    ok(abs(R["resp"]["high"]["here #9"][0] - 3 / 399) < 1e-12 and abs(R["resp"]["high"]["九格"][0] - (3 / 399 + 8 * 0.5) / 9) < 1e-12, "响应：先各自加起来再除，九格等权")
    ok((y["steps"], y["fed"], y["changed"], y["still"], y["still n"], y["拿起来过 seen"], y["拿起来过 fwd"], y["没拿起来过 seen"], y["没拿起来过 fwd"]) == (400, 200, 100, 6, 6, 5.0, 2.0, 1.0, 2.0), f"推的，按真的拿起来过没有分开 {y}")
    ok(R["push"]["九格"]["n"] == 1800, "九格合起来")
    # 路上配对、连着碰得最久：低档 400 个，高档前 200 个
    R = R_of(lambda see, a, k, e: {"two": ["柜子"], "run two": {"柜子": [9 if see == "low" and e == 300 else 7 if see == "high" and e == 5 else 2, 40, 41]}} if (a, k) == (GOAL, 7) and see in ("low", "high", EXACT) else {})
    ok((R["road"]["low"]["goal #7"]["第二段"]["n"], R["road"]["high"]["goal #7"]["第二段"]["n"], R["long"]["low"]["goal #7"][0][0], R["long"]["high"]["goal #7"][0][0]) == (400, 200, 300, 5), "配对：低档全部，高档前 200 个")
    # 停滞两个数、几步做成
    R = R_of(lambda see, a, k, e: {"stall": 50 if e < 9 else None, "said": 50 if e < 4 else None, "success": e % 2 > 0, "at": None if e % 2 == 0 else 60 + (e >= 100)} if (see, a, k) == ("jitter5", HERE, 2) else {})
    x = R["cells"]["here #2 jitter5"]
    ok((x["stall"], x["stall won"], x["said"], x["said won"]) == (9, 4, 4, 2) and R["won"]["here #2"]["jitter5"]["at"] == 60.5, f"停滞两个数并排；几步做成只看做成的 {x['stall'], x['said'], R['won']['here #2']['jitter5']['at']}")
    # 预测：正好在端点上算对，连着写的都对才算
    say = lambda f: {a: d for a, *_, d in qt.predictions(R_of(f))}
    x = say(lambda see, a, k, e: {"success": not (see == "low" and a == HERE and e % 40 == 0)})      # 每格 400 个丢 10 个：−2.5
    ok(x["Claude 1"] == "成立" and x["Astra 1"] == "成立" and x["Claude 4"] == "不成立" and x["Claude 5"] == "成立" and x["Claude 6"] == "成立" and x["Astra 6"] == "不成立", f"预测 {x}")
    x = say(lambda see, a, k, e: {"success": not (see == "high" and e % 20 == 0) and not (see == "late4" and e % 50 == 0)})
    ok(x["Claude 4"] == "成立" and x["Astra 4"] == "成立" and x["Claude 7"] == "成立" and x["Claude 5"] in ("成立", "不成立"), f"高档 −5 {x['Claude 4'], x['Astra 4'], x['Claude 7']}")
    ok(say(lambda see, a, k, e: {"success": not (see == "low" and a == HERE and e % 10 == 0)})["Claude 1"] == "不成立", "没过线就不算对")
    x = say(lambda see, a, k, e: {"success": not (see == EXACT and e % 10 == 0)})
    ok(x["Claude 1"] == x["Claude 2"] == x["Astra 1"] == "不成立", "过了线，差不在说的范围里，也不算对")
    text = "\n".join(qt.lines(R))
    ok(all(w in text for w in HEADS) and "nan" not in text.lower(), f"报表缺了 {[w for w in HEADS if w not in text]}")
    return bad


HEADS = ("## 主判：低档 − 准", "## 高档三关：高档 − 准", "## 第五条：随手推有没有用", "## 照第 7 节怎么读", "## 做成：每一格", "## 各支减准，每一格", "## 晚和抖，谁掉得多", "## 外面的参照", "**同时换了两样**", "## 账，去抓", "## 账，拿着走", "## 抖到哪儿去了", "带方向的响应", "## 拿起来：真的、看到的", "## 推的那支", "## 和准的同编号，第几步分开", "## 路上碰着什么：低档和准配对", "## 路上碰着什么：高档和准配对", "连着碰得最久的", "## 路上碰着什么：各支几局", "## 碰倒别的", "这不等于没有停滞", "## 用不上的局、没做成的分四样", "## 预测")


def counting(_=None):
    """数法的手算例子：一支一份，整张报表。"""
    bad = by_hand()
    with mock.patch.object(wt, "DRAWS", 200):                       # 整张报表的例子不靠重抽多少次，少抽一点
        return bad + whole_report()


# ======================================================================
# 数法错了：手算的例子要看得出
# ======================================================================
sub = lambda name, make: lambda: mock.patch.object(qt, name, make(getattr(qt, name)))
less = lambda name, v: lambda: mock.patch.object(qt, name, v)


def _arm(change):
    """一支一份，改一样进去的：change(记录, check 的那几样, 清单里的一项) → 换成什么。"""
    return sub("arm", lambda real: lambda rec, got, line: real(*change(rec, got, line)))


def _out(change):
    """一支一份，改一样出来的。"""
    return sub("arm", lambda real: lambda rec, got, line: change(real(rec, got, line), rec, got, line))


def _books(shift):
    """账取早、取晚一行。"""
    def f(y, rec, got, line):
        if y["grab"] is None:
            return y
        thing, _ = gt.points(rec)
        r = y["close"] - 1 + shift
        return dict(y, grab=[1000 * float(np.hypot(*(thing[r, :2] - np.array(ad.JOBS[rec["meta"]["instr"]].old[0]) - np.concatenate([np.zeros((1, 2)), got["x"]["S"]])[r]))), *y["grab"][1:]])
    return _out(f)


def _tests(change):
    return sub("tests", lambda real: lambda rows, pick: real(change(rows), pick))


def _swap(rows, a, b):
    """每一行里，把 a 那一支换成 b 那一支。"""
    return [dict(r, arms={w: r["arms"].get(w.replace(f"_{a}", f"_{b}"), v) if w.endswith(f"_{a}") else v for w, v in r["arms"].items()}) for r in rows]


def _cells(change):
    """每一格那张表，先改每一支。"""
    return sub("cell_table", lambda real: lambda rows: real([dict(r, arms={w: x and (dict(x, **change(x)) if "carry" in x else x) for w, x in r["arms"].items()}) for r in rows]))


def _window(end):
    """推的窗换一个末端：end(一支) → 第几步以前。"""
    def f(y, rec, got, line):
        if y["push"] is None or y["close"] is None:
            return y
        i, stop = OBJECTS.index(ad.JOBS[rec["meta"]["instr"]].thing), end(y) or len(rec["held"]) + 1
        rows = range(y["close"], stop)
        far = lambda v: 1000 * float(np.linalg.norm(v[rows] - rec["state_obj_pos"][rows, i], axis=1).sum())
        return dict(y, push=[*y["push"][:3], len(rows), far(got["V"]["state_obj_pos"][:, i]), far(rec["late_fwd_pos"]), y["push"][6]])
    return _out(f)


COUNT_FAULTS = (
    ("400 个和前 200 个混了", less("FEW", 10 ** 6)), ("主判只用了前 200 个", sub("tests", lambda real: lambda rows, pick: real([r for r in rows if r["episode"] < 200], pick))), ("主判拿高档去比", _tests(lambda rows: _swap(rows, "low", "high"))), ("准的配成了冻结", _tests(lambda rows: _swap(rows, EXACT, qt.COLD))), ("第五条减成了准", _tests(lambda rows: _swap(rows, "late4", EXACT))), ("外面的参照配成了准", _tests(lambda rows: _swap(rows, qt.COLD, EXACT))),
    ("交互少减了一项", sub("cross", lambda real: lambda rows, cells, tier, pick, key="success": real([dict(r, arms={w: v if v is None or not w.endswith(f"_{tier[2]}") else dict(v, **{key: False}) for w, v in r["arms"].items()}) for r in rows], cells, tier, pick, key))), ("交互忘了加准", sub("cross", lambda real: lambda rows, cells, tier, pick, key="success": real([dict(r, arms={w: v if v is None or not w.endswith(f"_{EXACT}") else dict(v, **{key: False}) for w, v in r["arms"].items()}) for r in rows], cells, tier, pick, key))),
    ("没有已认值的当成了 0", _cells(lambda x: {"carry": x["carry"] and [v or 0.0 for v in x["carry"]]})), ("拆不开的从账里去掉了", _cells(lambda x: {"carry": x["carry"] if x["carry"] and x["carry"][1] is not None else None})), ("正好 10 毫米也算超过", less("FAR_MM", 9.999)),
    ("账取命令执行以后", _books(1)), ("账取早一步", _books(-1)), ("没认的看成了看到的减认的", _arm(lambda rec, got, line: (dict(rec, state_obj_pos=got["V"]["state_obj_pos"]), got, line))), ("张爪看中层换过以后的", _out(lambda y, rec, *_: dict(y, let=y["over"]) if y["let"] != y["over"] else y)), ("碰倒用了看到的", _out(lambda y, rec, got, line: dict(y, bump=wt.knocked(got["V"])[0]))), ("拿起来的两样弄反了", _cells(lambda x: {"true": x["sensed"], "sensed": x["true"]})), ("正好晚几步当成一步不晚", sub("settings", lambda real: lambda text=None: (lambda v, w: ({s: (0, *y[1:]) for s, y in v.items()}, w))(*real(text)))),
    ("没动也认，拿看到的去量", sub("arm", lambda real: lambda rec, got, line: dict(real(rec, got, line), calm=real(dict(rec, state_obj_pos=got["V"]["state_obj_pos"]), got, line)["calm"]))), ("没动的线用成 1 厘米", less("QUIET", 0.01)), ("每步变多少，门关以后也算", _out(lambda y, rec, *_: dict(y, hand=1000 * float(np.hypot(*np.diff(rec["state_eef_pos"][:, :2], axis=0).T).mean())))),
    ("响应从开局那份报告数", less("FIRST_N", (0, 1, 2, 3))), ("响应多看一份报告", less("FIRST_N", (1, 2, 3, 4, 5))), ("响应的滞后差一步", _out(lambda y, *_: y if y["resp"] is None else dict(y, resp=[[*y["resp"][0][1:], 0.0], y["resp"][1]]))), ("响应：每局先除再平均", sub("response", lambda real: lambda rows: {s: {**v, **{z: [float(np.mean([y[0][i] / y[1] for y in [x["resp"] for x in qt.group(rows, *c, s)]])) for i in range(7)] for c in qt.CELLS for z in [qt.cell_of(*c)]}} for s, v in real(rows).items()})), ("响应：九格混在一起除", sub("response", lambda real: lambda rows: {s: v | {"九格": [sum(x["resp"][0][i] for c in qt.CELLS for x in qt.group(rows, *c, s)) / sum(x["resp"][1] for c in qt.CELLS for x in qt.group(rows, *c, s)) for i in range(7)]} for s, v in real(rows).items()})),
    ("停滞拿了中层自己报的", _out(lambda y, *_: dict(y, stall=y["said"]))), ("停滞满 39 步就报", less("STALL_N", 39)), ("停滞报完没有重新数", sub("stalls", lambda real: lambda rec: real(rec)[:1])), ("停滞没看东西动没动", less("STALL_THING", 1.0)), ("停滞和完成同一步也算", less("ad", types.SimpleNamespace(**{**vars(ad), "TEN": 99, "MAX_TASK": 999}))),
    ("推的窗到中层换过以后张爪为止", _window(lambda y: y["over"])), ("推的窗从拿起来才算", _out(lambda y, *_: y if y["push"] is None or not y["true"] else dict(y, push=[*y["push"][:3], y["push"][3] - (y["true"] - y["close"]), *y["push"][4:]]))), ("推的，按看到的拿起来分开", sub("push_table", lambda real: lambda rows: real([dict(r, arms={w: x and dict(x, true=x.get("sensed")) for w, x in r["arms"].items()}) for r in rows]))), ("说拿着它却没动，手走 1 毫米就算", less("HAND_MM", 1.0)), ("说拿着它却没动，没看它动没动", less("THING_MM", -1.0)), ("推了、进采样、喂的变了弄混", _out(lambda y, *_: y if y["push"] is None else dict(y, push=[y["push"][0], y["push"][2], y["push"][1], *y["push"][3:]]))),
    ("碰线当成过", sub("passes", lambda real: lambda c, i: c["lo"] is not None and (c["lo"] >= qt.LINE[i][1] if qt.LINE[i][0] == "lo" else c["hi"] <= qt.LINE[i][1]))), ("碰倒的看了下界", lambda: mock.patch.dict(qt.LINE, {"三": ("lo", 2), "高三": ("lo", 2)})), ("第五条的线拿成了 −5", lambda: mock.patch.dict(qt.LINE, {"五": ("lo", -5)})), ("高档过一关就算过", sub("report", lambda real: lambda rows: (lambda R: dict(R, high=any(R["ok"][i] for i in qt.HIGH_)))(real(rows)))), ("第五条过了去救主判", sub("report", lambda real: lambda rows: (lambda R: dict(R, main=R["main"] or R["ok"]["五"]))(real(rows)))),
    ("摆不成的编号进了分母", dict(syn.COUNT_FAULTS)["摆不成的编号进了分母"]), ("五类重着数", lambda: mock.patch.object(gt, "tail", lambda g, asked, real=gt.tail: dict(real(g, asked), **{f"five {wt.FIVE[0]}": 0}))), ("高档的碰着配了 400 个", sub("met", lambda real: lambda rows, see, few: real(rows, see, 200 if few is None else None))), ("几步做成把没做成的也算进去", sub("won_table", lambda real: lambda rows: real([dict(r, arms={w: x and dict(x, success=True, at=x["at"] or 300) for w, x in r["arms"].items()}) for r in rows]))),
    ("预测只看过没过，不看差", sub("predictions", lambda real: lambda R: [[*v[:3], "成立" if "第一条过" in v[1] and R["ok"]["一"] else v[3]] for v in real(R)])), ("预测 6 拿了只抖 2", sub("predictions", lambda real: lambda R: real(dict(R, tests=dict(R["tests"], **{"jitter5 九格": R["tests"]["low 九格"]}))))))


def count_fault(i):
    with COUNT_FAULTS[i][1]():
        return counting()


SINGLE = (("边上的情形", edges), ("数法", counting))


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
    for name, table, rule, got in (("跑的时候就弄错，记的和跑的一致", MUTANTS, 2, by["run"]), ("记录被改了", data_faults(), 3, by["data"])):
        miss = [f"{f[0]}：{told(r)}" for f, r in zip(table, got) if f[rule] not in r]
        out.append((name, not miss, f"{len(table)} 种，该抓的那一条没抓住的 {miss or 0}。各由哪几条抓住：" + "；".join(f"{f[0]} → {told(r)}" for f, r in zip(table, got))))
    miss = [n for (n, _), x in zip(COUNT_FAULTS, by["wrong"]) if not x]
    out.append(("数法错了，手算的例子看得出", not miss, f"{len(COUNT_FAULTS)} 种，没看出来的 {miss or 0}。各由哪个例子看出：" + "；".join(f"{n} → {'、'.join(x[:2]) or '没有'}" for (n, _), x in zip(COUNT_FAULTS, by["wrong"]))))
    return out


def do(job):
    """弄错的，跑到报错的不算抓住：当成没有抓住，说明里写是什么错。"""
    kind, x = job
    if kind in ("clean", "single"):
        return clean(x) if kind == "clean" else SINGLE[x][1]()
    try:
        return {"run": fault, "data": data_fault, "wrong": count_fault}[kind](x)
    except Exception as y:
        return [] if kind == "wrong" else {f"报错：{type(y).__name__} {str(y)[:80]}"}


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"Q 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
