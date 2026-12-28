"""接回去（M）的合成检查和假记录（设计见 docs/gen2/rejoin.md 第 6 节和登记），不开仿真。

    python -m cerebel.evaluation.rejoin_synth
真的 Rejoin、CoastPause、Pausable、Cerebel、运行循环和记录的写法；世界、策略借 L、J 的合成检查，都是假的。旧记录（F 的 C、D、A，L 的顺着）也由它造。
Shifty  停着的时候什么都在慢慢变：东西的位置、朝向，标记点，设施，手指。漏换哪一样，喂的就和另拼的不同
弄错    RUN_FAULTS 是跑的时候就错了，记的和跑的一致；DATA_FAULTS 是记录被改了；COUNT_FAULTS 是数法错了，手算的例子要看得出。每种写明该由哪一条抓住，跑到报错的不算
"""
import json
import os
from collections import Counter
from functools import cache
from multiprocessing import Pool
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import coast as co
from cerebel.evaluation import coast_stats as ct
from cerebel.evaluation import coast_synth as cs
from cerebel.evaluation import rejoin as rr
from cerebel.evaluation import rejoin_stats as rj
from cerebel.evaluation import stopgo as sg

BACK, FRESH, PULL, FREE, NEVER, OFF = rj.BACK, rj.FRESH, rj.PULL, rj.FREE, rj.NEVER, "关着"
MADE = {BACK: ("C", rr.Rejoin), OFF: ("C", rr.RejoinOff), FRESH: ("C", co.CoastPause), PULL: ("C", None), FREE: ("D", None), NEVER: ("A", None)}      # 哪一支：叫什么，什么停法
AT = {(6, 65): 294, (7, 70): 295, (6, 5): 294, (7, 8): 295}         # 第一口够不到 8 步的：停得晚，而且一直做不成
FIRST = lambda e: e % 50 == 9                                       # 第 1 步就喊停的：那两帧是第 0、1 个状态
QUIET = lambda e: e % 7 == 5                                        # 停着的时候东西不动的
FALLS = lambda k, e: e % 25 == 7                                    # 停点以后手里的东西掉下去的：只有接回去那支这样
DROPS = lambda k, e: e % 25 == 4                                    # 哪一支都这样
put = cs.put


class Shifty(cs.Heavy):
    """停着的时候（爪子命令是 0），东西慢慢挪、慢慢转，标记点、设施、手指也动一点；拿在手里的只转。quiet：不动。never：一直做不成。fall：第几步手里的东西掉下去。"""

    def __init__(self, k, quiet=False, never=False, fall=None, **kw):
        super().__init__(k, **kw)
        self.quiet, self.never, self.fall = quiet, never, fall

    def reset(self, init=None, seed=None, fixtures=None):
        self.hinge, self.slack = np.zeros(4), 0.0
        return super().reset(init, seed, fixtures)

    def _state(self):
        s = super()._state()
        return dict(s, fixture_qpos=self.hinge.copy(), gripper_qpos=s["gripper_qpos"] + np.array([1, -1]) * self.slack)

    def step(self, cmd):
        s, o = super().step(cmd), self.job.thing
        if self.t == self.fall and self.lag is not None:
            self.lag, self.pos[o] = None, np.r_[self.pos[o][:2], cs.asyn.TABLE]
            return self._state()
        if cmd[6] != 0 or self.quiet:
            return s
        for x in self.pos:
            self.quat[x] = (Rotation.from_rotvec([0, 0, 2e-3]) * Rotation.from_quat(self.quat[x])).as_quat()
            if self.lag is None or x != o:
                self.pos[x] = self.pos[x] + [2e-5, 0, 0]
        self.sites, self.hinge, self.slack = self.sites + 1e-5, self.hinge + 1e-4, self.slack + 2e-7      # 手指动得很少：假策略看开度的变化定张合
        return self._state()

    def check(self, goal):
        return not self.never and super().check(goal)

    try_check = check


@cache
def when(k, e):
    return AT.get((k, e)) or (1 if FIRST(e) else cs.when(k, e))


def world(k, e, role=None):
    """同一个编号，哪几支都用同一个世界；掉东西的，停点以后第 5 个任务步掉。"""
    fall = when(k, e) + 5 + (0 if role in (FREE, NEVER) else rj.HOLD) if DROPS(k, e) or role == BACK and FALLS(k, e) else None
    return Shifty(k, QUIET(e), (k, e) in AT, fall, keep=(0.3, 0.5, 0.7, 0.92)[e % 4])


def play(role, k, e):
    """→ 一个假记录，走真的 run_basic。"""
    (arm, how), w = MADE[role], world(k, e, role)
    t = cs.task_one(k, e, arm, None if arm == "A" else when(k, e))
    if not isinstance(how, type) or not issubclass(how, rr.Rejoin):
        return cs.run_one(t, how, w)
    log = cs.Log(w)
    r, full = rr.run(w, cs.asyn.kit_of(cs.route(k, e)), t, cs.TEXTS[k], cs.GOALS, t["start"], None, log, how)
    rec = {**log.arrays({**t, **{a: b for a, b in r.items() if a not in t}, **cs.FROM, "fixtures": "random", "start_desc": "假的"}), **full}
    return dict(rec, meta=json.loads(str(rec["meta"])))


@cache
def olds(role, k, e):
    return play(role, k, e)


def audit(x, rec):
    """一局照正式的核法核 → ({抓住的是哪几条}, 问题, 核了多少)。"""
    k, e = x["instr"], x["episode"]
    old = olds(FRESH, k, e)
    got = rj.check(rec, old, olds(FREE, k, e), x)
    bad, n = got["bad"], got["n"]
    if not any(r == "长度" for r, _ in bad):
        d, many = rj.feeds(rec, old["meta"]["t"], x["swap"], cs.VEC[cs.TEXTS[k]], None, Config())
        bad, n = bad + d, n + many
    return {r for r, _ in bad}, bad, n


def registered_ids(groups):
    """假的一批里该封哪些、在走的是哪些：照设计另写的一份，不用 rejoin_stats 的。groups：[{顺着、拉回、不停: 记录}] → ({放手、合爪、在走的: [[指令, 编号]]}, 登记里那几个数)。"""
    got, many = {"put": [], "grab": [], "moving": []}, Counter({"put dropped": 0, "sixteen": 0})
    for R in groups:
        C = R[PULL]
        k, e, t, H, c = C["meta"]["instr"], C["meta"]["episode"], C["meta"]["t"], C["state_eef_pos"], C["action_cmd"][:, 6]
        from_ = {w: t if w == FREE else t + 80 for w in R}
        long = lambda n, *ws: all(len(R[w]["held"]) - from_[w] >= n for w in ws)
        if np.linalg.norm(H[t] - H[t - 1]) >= 0.005 and long(8, PULL, FREE):
            got["moving"].append([k, e])
            many["sixteen"] += long(16, FRESH, PULL, FREE)
        if k not in ct.THING or np.hypot(*(H[t] - H[t - 1])[:2]) < 0.003:
            continue
        z = lambda w: R[w]["state_obj_pos"][:, cs.OBJECTS.index(ct.THING[k])]
        up = next((i for i in range(t) if c[i] > 0 and z(PULL)[i + 1, 2] - z(PULL)[0, 2] > 0.03), None)
        what = "grab" if not any(c[i] > 0 for i in range(t)) else "put" if up is not None and not any(c[i] < 0 for i in range(up, t)) else None
        if what is None:
            continue
        hits, fell = [], False
        for w in (PULL, FREE):
            a = R[w]["action_cmd"][:, 6]
            hits.append(next((i for i in range(from_[w], len(a)) if (a[i] < 0 if what == "put" else a[i] > 0)), None))
            d = (z(w) - R[w]["state_eef_pos"])[t: (len(a) if hits[-1] is None else hits[-1]) + 1]
            fell |= what == "put" and bool(np.linalg.norm(d - d[0], axis=1).max() > 0.08)
        if None in hits:
            continue
        if fell:
            many["put dropped"] += 1
        else:
            got[what].append([k, e])
    many.update({w: len(x) for w, x in got.items()} | {f"{w} clusters": len({(k, e % ad.STARTS) for k, e in got[w]}) for w in ("put", "grab")})
    return got, dict(many)


line = lambda k, e, on=True: rj.one("one" if on else "off", k, e)
IDS = tuple((k, e) for k in (1, 6, 7, 9, 10) for e in (0, 1, 2, 3, 5, 7, 9)) + ((6, 65), (7, 70))      # 停着东西不动的、几乎不动就停的、第 1 步就停的、第一口不够 8 步的，都有


# ======================================================================
# 检查
# ======================================================================
@cache
def other_grip():
    """L 和不停的第一口，爪子不一样的那些编号。"""
    out = []
    for k in (1, 7, 9, 10):
        for e in range(40):
            t, a, b = when(k, e), olds(FRESH, k, e)["action_policy"], olds(FREE, k, e)["action_policy"]
            n = rj.firsts(t)
            if (a[t + rj.HOLD: t + rj.HOLD + n, 6] != b[t: t + n, 6]).any():
                out.append((k, e))
        if len(out) > 3:
            break
    return out


def clean(job):
    """换、不换各跑一遍，照正式的核法核；旧记录照用处核。→ (问题, 走到了哪些)。"""
    bad, went = [], Counter()
    old = {w: olds(w, *job) for w in rj.OLD}
    for w, rec in old.items():
        bad += [f"旧的 {w} {job}：{y}" for y in rj.matched(rec, w, line(*job), old[PULL])]
    for on in (True, False):
        x = line(*job, on)
        rec = play(BACK if on else OFF, *job)
        _, d, n = audit(x, rec)
        bad += [f"{x['path']}：{d[:2]}"] if d else []
        went.update({y: c for y, c in n.items() if y.startswith("和停末不同")})
        t = old[PULL]["meta"]["t"]
        if on:
            c = old[FRESH]["action_policy"][t + rj.HOLD: t + rj.HOLD + rj.firsts(t)]
            went.update({"第 1 步就停的": t == 1, "第一口不够 8 步的": rj.firsts(t) < rj.CHUNK, "没有第二次采样的": rec["meta"]["samples"][-1]["step"] == t + rj.HOLD + 1, "停着东西不动的": not n["和停末不同 objects"],
                         "第一口和 L 不同的": not rj.hs.same(c, rec["action_policy"][t + rj.HOLD: t + rj.HOLD + len(c)]), "滑了的": rec["meta"]["coast"][0]["n"] > 0, "当场锁的": rec["meta"]["coast"][0]["n"] == 0})
        went["整局相同"] += n["整局"]
    return bad, went


def alone(_=None):
    """单独看那个子类：停着又说停，不覆盖；真的历史后来怎么变，存的都不变；只用一次；新一轮清掉；关着的不换；另有观测变换的不给用。"""
    bad = []
    ok = lambda cond, what: None if cond else bad.append(what)
    k, cfg, kit = 9, Config(), cs.asyn.kit_of(cs.route(9))
    for cls in (rr.Rejoin, rr.RejoinOff):
        w = world(k, 1)
        inner = sg.Sampled(cs.route(k), cfg, kit.encode, lambda s: False, name_emb=None, stall=sg.StallDetector(), device="cpu")
        mid = cls(inner, max_pos=0.05, max_rot=0.5, atoms={cs.TEXTS[k]: 1})
        mid.reset(w.reset(1, 1), 1)
        mid.set_instruction(cs.TEXTS[k])

        def go(n):
            for _ in range(n):
                c = mid.act()
                mid.observe(w.step(np.asarray(getattr(c, "vec", np.r_[c.dpos, c.drot, 0.0] if hasattr(c, "dpos") else None), float)))
        same = lambda a, b: all(x[y].tobytes() == z[y].tobytes() for x, z in zip(a, b) for y in x)
        go(12)
        at = [rr.frame(f) for f in inner.hist.frames]
        mid.pause()
        go(10)
        mid.pause()
        go(25)
        ok(same(mid.kept, at) and not same(mid.kept, inner.hist.frames), f"{cls.__name__}：存的不是喊停那一刻的两帧")
        mid.unpause()
        go(1)
        ok(mid.lent == cls.swap and mid.lend is None and mid.kept is None, f"{cls.__name__}：继续以后第一次采样")
        go(8)
        ok(not mid.lent, f"{cls.__name__}：第二次采样也换了")
        mid.pause()
        go(3)
        mid.reset(w.reset(2, 2), 2)
        ok((mid.kept, mid.lend, mid.lent) == (None, None, False), f"{cls.__name__}：新一轮没有清掉")
    try:
        rr.Rejoin(sg.Sampled(cs.route(k), cfg, kit.encode, lambda s: False, obs_transform=lambda f, t: f), max_pos=0.05, max_rot=0.5, atoms={})
        bad.append("另有观测变换的也给用了")
    except ValueError:
        pass
    return bad


# ======================================================================
# 数法的手算例子
# ======================================================================
U, LEFT = np.array([0.6, 0.8]), np.array([-0.8, 0.6])               # 停以前走的方向；从上往下看，往左转 90 度


def tiny(ph, stop, at=None, wait=9, step=5.0, apart=0.0, later=20, won=True, k=9):
    """手写的一局：前 10 步沿 U 每步走 step 毫米，第 10 步做完停 stop 步；继续以后过 wait 步张爪或者合爪，那以前东西（合爪是手）的水平位置是 at 毫米。apart：到那时东西相对手另外挪了几米。at 是 None：没有那件事。"""
    t, T = 10, 10 + stop + later
    P = np.zeros((T + 1, 3))
    P[: t + 1, :2] = np.arange(t + 1)[:, None] * U * step / 1000
    P[t + 1:, :2] = P[t, :2]
    P[: t + 1, 2] = np.arange(t + 1) * 0.004                        # 竖着也在走：方向只看水平
    P[t + 1:, 2] = P[t, 2]
    c, j = np.zeros((T, 7)), 10 + stop + wait
    c[:t, 6] = -1.0
    if ph == ct.CARRY:
        c[3: t, 6] = 1.0
    c[t + stop:, 6] = c[t - 1, 6]
    if at is not None:
        c[j:, 6] *= -1
        P[j, :2] = np.array(at) / 1000
        P[j + 1:, :2] = 9.0                                         # 取晚一步就差得远
    thing = P + [0, 0, -0.02]
    if ph != ct.CARRY:
        thing = np.tile([0.3, 0.3, 0.0], (T + 1, 1))
    thing[:3] = thing[0]
    thing[j:, 2] -= apart
    O = np.zeros((T + 1, 4, 3))
    O[:, 0], O[:, 0, 2] = thing, thing[:, 2] + (0.05 * (np.arange(T + 1) > 4) if ph == ct.CARRY else 0)
    own = np.zeros(T, int)
    own[-1] = won
    return {"action_cmd": c, "own": own, "state_eef_pos": P, "state_obj_pos": O, "meta": {"instr": k, "state_objects": list(cs.OBJECTS), "t": t, "finish": "done"}}


def rows_of(back=None, **kw):
    """手写的 1,100 行：#0～#4 是放手，别的是合爪，每条 100 个都封着。拉回短 5、横着 2；back：接回去那支的几项，或者给 (指令, 编号) 出几项的函数。"""
    base = {"success": True, "left": 100, "finish": "done", "go": [0.0] * 3, "go16": [0.0] * 3, "spot": [0.0, 0.0], "wait": 10, "drop": False, "why": None, "short": 0.0, "side": 0.0, "far": 0.0}
    pull = dict(base, short=-5.0, side=2.0, far=29 ** 0.5)
    give = back if callable(back) else lambda k, e: back or {}
    out = []
    for k in range(11):
        for e in range(100):
            what, v = "put" if k < 5 else "grab", [0.006, 0.0, 0.008]
            arms = {BACK: dict(base, go=v, **{}), FRESH: dict(pull), PULL: dict(pull), FREE: dict(base, go=v), NEVER: dict(base)}
            arms[BACK] |= give(k, e)
            out.append({"instr": k, "episode": e, "start": e % ad.STARTS, "t": 50, "phase": rj.EVENT[what][1], "what": what, "v": v, "level": 6.0, "out": "封的", "sealed": True, "moving": True, "touch": False, "arms": arms} | kw)
    return out


LOST = {"why": rj.DROPPED, "drop": True, "short": None, "side": None, "far": None}


def counting(_=None):
    """放在哪、方向、两头当最差、碰线、无穷、三关、预测、没有用到的，都拿手算得出的例子对。"""
    bad = by_hand()
    with mock.patch.object(ct, "DRAWS", 400):                      # 整张报表的例子不靠重抽多少次，少抽一点
        return bad + whole_report()


def by_hand():
    """一个编号怎么数，区间怎么取。"""
    bad, pick, inf = [], ct.picks(), np.inf
    ok = lambda cond, what: None if cond else bad.append(what)
    near = lambda a, b: a is not None and b is not None and abs(a - b) < 1e-9
    # 一个编号：短多少、往左多少、离多远，为什么用不上
    at = lambda s, w: 1000 * np.array([0.7, -0.2]) + s * U + w * LEFT
    for ph, what in ((ct.CARRY, "put"), (ct.REACH, "grab")):
        old = {PULL: tiny(ph, 80, at(-5, 2), 3), FREE: tiny(ph, 0, at(0, 0), 9), FRESH: tiny(ph, 80, None), NEVER: tiny(ph, 0, at(7, 0), apart=0.081)}
        r = rj.row(9, 57, tiny(ph, 80, at(1, -3), won=False), old)
        a = r["arms"]
        ok((r["what"], r["out"], r["sealed"], r["start"], r["t"]) == (what, "封的", True, 57 % ad.STARTS, 10) and near(r["level"], 5.0), f"{what}：封没封 {r['out']}")
        ok(near(a[PULL]["short"], -5) and near(a[PULL]["side"], 2) and near(a[PULL]["far"], 29 ** 0.5), f"{what}：拉回短 5、往左 2")
        ok(near(a[BACK]["short"], 1) and near(a[BACK]["side"], -3) and near(a[BACK]["far"], 10 ** 0.5), f"{what}：接回去长 1、往右 3")
        ok((a[PULL]["wait"], a[FREE]["wait"], a[BACK]["wait"], a[BACK]["success"], a[PULL]["success"]) == (3, 9, 9, False, True), f"{what}：再过几步、做没做成")
        ok(a[FRESH]["why"] == rj.EVENT[what][3] and a[FRESH]["short"] is None, f"{what}：没有那件事")
        ok((a[NEVER]["why"], a[NEVER]["drop"]) == ((rj.DROPPED, True) if what == "put" else (None, None)), f"{what}：掉过，只查拿着走的")
        for change, want in ((dict(old, **{FREE: tiny(ph, 0, None)}), "有一支没有那件事"), (dict(old, **{PULL: tiny(ph, 80, at(-5, 2), 3, step=2.9)}), "走不到 3 毫米"), (dict(old, **{PULL: tiny(ph, 80, at(-5, 2), 3, step=3.1)}), "封的"), (dict(old, **{FREE: tiny(ph, 0, at(0, 0), apart=0.081)}), "有一支掉过" if what == "put" else "封的"), (dict(old, **{FREE: tiny(ph, 0, at(0, 0), apart=0.079)}), "封的")):
            ok(rj.row(9, 57, tiny(ph, 80, at(1, -3)), change)["out"] == want, f"{what}：该是“{want}”")
        ok(rj.row(9, 57, tiny(ph, 80, None), old)["out"] == "封的", f"{what}：接回去那支没有那件事，照样封着")
    r = rj.row(9, 0, tiny(ct.CARRY, 80, at(1, 0), 3, later=8), {**old, PULL: tiny(ct.CARRY, 80, at(-5, 2), 3), NEVER: tiny(ct.CARRY, 0, at(0, 0), later=16)})
    ok(r["arms"][BACK]["go"] is not None and r["arms"][BACK]["go16"] is None and r["arms"][NEVER]["go16"] is not None, "正好够 8 步、16 步的")
    ok([rj.firsts(t) for t in (1, 292, 293, 294, 295, 299)] == [8, 8, 7, 6, 5, 1], "第一口该有几步")
    # 2.5%、97.5% 两点，一万次里有 249、250 次无穷
    many = lambda n, end: np.r_[np.full(n, end), np.full(10_000 - n, 6.0)]
    ok([rj.point(many(249, -inf), 0.025), rj.point(many(250, -inf), 0.025)] == [6.0, -inf], "下端点：249 次负无穷是 6，250 次是负无穷")
    ok([rj.point(many(249, inf), 0.975), rj.point(many(250, inf), 0.975)] == [6.0, inf], "上端点：249 次正无穷是 6，250 次是正无穷")
    v = np.random.default_rng(3).normal(size=10_000)
    ok(all(abs(rj.point(v, p) - np.quantile(v, p)) < 1e-12 for p in (0.025, 0.975)) and rj.point(np.array([1.0, 2.0, inf]), 0.5) == 2.0, "没有无穷的时候和 np.quantile 一样；正好落在一个数上的，隔壁是无穷也不碍事")
    # 两头当最差：每个起点一对，数都是 1，缺几个
    lack = lambda n: [(9, s, None if s < n else 1.0) for s in range(50)]
    a, b, c = (rj.two_ended(lack(n), pick) for n in (0, 14, 24))
    ok((a["ci"], b["ci"], c["ci"]) == ([1, 1], [1, 1], [-inf, inf]) and (c["all"], c["n"], c["worst"], c["mid"], c["empty"]) == (50, 26, 24, 1.0, 0), "缺 14 个还是有限的，缺 24 个两头都是无穷；点估计只看可比的")
    d = rj.two_ended([(9, 0, 1.0)], pick)
    ok(d["ci"] is None and 3000 < d["empty"] < 4300 and d["mid"] == 1.0 and not rj.inside(d["ci"], 2.73), "有的重抽一对都没抽到：不报区间，报有几次")
    d = rj.two_ended([(9, s, None) for s in range(50)], pick)
    ok(d["ci"] == [-inf, inf] and d["mid"] is None and d["n"] == 0, "一对可比的都没有：没有点估计，不补 0")
    g = np.random.default_rng(7)
    items = [(k, s, None if g.random() < 0.3 else float(g.normal(17, 4))) for k in (1, 9) for s in range(50) for _ in range(1 + s % 3)]
    for end in (-inf, inf):
        slow = [np.median([end if v is None else v for k in (1, 9) for s in pick[i, k] for kk, t, v in items if (kk, t) == (k, s)]) for i in range(150)]
        fast = rj.draws([(k, s, end if v is None else v) for k, s, v in items], pick[:150])
        ok(all(x == y or abs(x - y) < 1e-12 for x, y in zip(slow, fast)), "同一个（指令、起点）的一起抽，抽到几次算几次；偶数取中间两个的平均，碰到无穷就是无穷")
    return bad


def whole_report():
    """整张报表。"""
    bad, inf = [], np.inf
    ok = lambda cond, what: None if cond else bad.append(what)
    near = lambda a, b: a is not None and b is not None and abs(a - b) < 1e-9
    # 正好碰线：上下两头都算没过
    for what, i, size in (("put", "一", 2.73), ("grab", "二", 4.07)):
        for s in (size, -size):
            ok(not rj.report(rows_of({"short": s, "far": size}))["ok"][i] and rj.report(rows_of({"short": float(np.nextafter(s, 0)), "far": size}))["ok"][i], f"第{i}关正好碰线 {s}")
    R = rj.report(rows_of({"short": 3.0, "far": 3.0}))
    ok((R["ok"]["一"], R["ok"]["二"]) == (False, True), "两关各用各的线")
    ok(not rj.inside([-inf, 0], 2.73) and not rj.inside([0, inf], 2.73) and rj.inside([-2.7, 2.7], 2.73), "碰到无穷就是没过")
    # 第三关：下界正好是 0 没过，高一点就过
    win = lambda many_: rj.report([dict(r, arms={**r["arms"], PULL: dict(r["arms"][PULL], success=not (r["instr"] == 0 and r["episode"] < many_))}) for r in rows_of()])
    a, b = win(1), win(100)
    ok(a["pairs"][f"{BACK} − {PULL}"]["low"] == [0, 1] and a["pairs"][f"{BACK} − {PULL}"]["diff"] > 0 and not a["ok"]["三"] and b["ok"]["三"] and b["passed"], "第三关：差是正的，下界正好是 0，没过")
    # 一张表里的别的数
    half = lambda k, e: {"short": 1.0, "far": 6.0, "side": -4.0} if e % 2 else {"short": -1.0, "far": 5.0, "side": 1.0}
    P = rj.report(rows_of(lambda k, e: LOST if e == 0 else half(k, e)))["places"]["put"]
    x = P["arms"][BACK]
    ok((P["n"], x["short"]["n"], x["short"]["worst"], x["why"]) == (500, 495, 5, {rj.DROPPED: 5}) and x["short"]["mid"] == 1.0 and x["side"]["mid"] == -4.0 and x["side size"] == 4.0 and x["far"]["mid"] == 6.0, "可比的、当最差的各几个；横着的带正负取中位，另取绝对值")
    ok(near(P["near"]["mid"], 29 ** 0.5 - 6) and P["near"]["worst"] == 5, "近了多少 = 拉回离多远 − 接回去离多远，远了是负的")
    ok(P["passed"] and P["same"] == {BACK: 6.0, PULL: 29 ** 0.5, "n": 495, "farther": True} and P["each"] == {"in line": 495, "but farther": 250}, "短了多少达标，离得却更远：整组的、逐个的")
    ok(near(P["gain"]["mid"], 6.0) and P["lack"] == {"可比的": 495, "两边都缺": 0, f"只缺{BACK}": 5, f"只缺{FRESH}": 0}, "第一口的增量：接回去 − 顺着，两边都有的才算")
    ok(any("离得却更远" in y for y in rj.lines(rj.report(rows_of(half)))) and len(rj.reading(rj.report(rows_of(half)))) == 3, "离得更远的写进报表、读法")
    waits = {k: [0, 7, 8, 15, 16, 23, 24, 100, 24, 24][k % 10] for k in range(100)}
    G = rj.report([dict(r, arms={**r["arms"], FREE: dict(r["arms"][FREE], wait=waits[r["episode"]])}) for r in rows_of()])["places"]["put"]["groups"]
    ok({q: y["n"] for q, y in G.items()} == {"0～7": 100, "8～15": 100, "16～23": 100, "24 以上": 200}, "按不停再过几步张爪分四组")
    late = rj.report([dict(r, arms={**r["arms"], BACK: dict(r["arms"][BACK], go16=None if r["episode"] < 3 else [0, 0.003, 0.004]), PULL: dict(r["arms"][PULL], go16=[0.01, 0, 0] if r["episode"] else None)}) for r in rows_of()])["late"]
    ok((late["sealed"], late["n"], late["short"]) == (1089, 1067, {"done": 22}) and near(late["16"][BACK], 5) and near(late["16"][PULL], 10) and near(late["8"][BACK], 0) and near(late["8"][PULL], 10), "第 8、16 步：先封三支都够的，再取接回去也够的；三维距离取平均")
    ok(near(rj.report(rows_of({"go": [0.003, 0, 0.004]}))["back"]["ratio"], 0.5), "补回几成")
    # 预测：正好在端点上算成立，不舍入；几件事都对才算
    say = lambda back: {a: d for a, *_, d in rj.predictions(rj.report(rows_of(back)))}
    ok(say(lambda k, e: {"short": 0.5 if k < 5 else -3.0, "far": 3.0})["Claude 1"] == "成立" and say({"short": 0.5 + 1e-9, "far": 1.0})["Claude 1"] == "不成立" and say(lambda k, e: {"short": 0.5 if k < 5 else -3.0, "far": 3.0})["Claude 2"] == "成立" and say({"short": 0.5, "far": 1.0})["Astra 1"] == "不成立", "预测的端点；连着写的都对才算")
    none = say(dict(LOST))
    ok([none[f"{w} {i}"] for w in ("Claude", "Astra") for i in (1, 2)] == [rj.CANNOT] * 4, "一对可比的都没有：不可判")
    # 无穷写成两个词
    text = json.dumps(rj.tame({"a": [-inf, inf], "b": 1.0, "c": None}), ensure_ascii=False)
    ok(text == '{"a": ["负无穷", "正无穷"], "b": 1.0, "c": null}', "无穷写成“正无穷”“负无穷”")
    try:
        rj.tame({"a": np.nan})
        bad.append("NaN 混过去了")
    except ValueError:
        pass
    return bad


ON_LINE = ("乙二", 100, tuple((k,) for k in range(11)))              # 第三关也是下界高于 0，正式的规模：11 条各 100 局


# ======================================================================
# 跑的时候就弄错：哪几个编号都错，记的和跑的一致
# ======================================================================
HAND = ("eef_pos", "eef_quat", "gripper_qpos")


def _feed(change):
    """喂的两帧换成 change(停点那两帧, 现在的两帧)。"""
    def make(real):
        def f(self):
            if self.lend is not None:
                self.lend = change(list(self.lend), [rr.frame(x) for x in self.core.hist.frames])
            return real(self)
        return f
    return put(rr.Rejoin, "look", make)


swap_only = lambda *keys: _feed(lambda a, b: [dict(y, **{k: x[k] for k in keys}) for x, y in zip(a, b)])
leave_out = lambda *keys: _feed(lambda a, b: [dict(x, **{k: y[k] for k in keys}) for x, y in zip(a, b)])


def _older(real):
    """存成第 t − 2、t − 1 步的。"""
    def f(self, voided):
        fresh = self.mode != co.PAUSED
        real(self, voided)
        if fresh:
            self.kept = [self.trail[max(len(self.trail) - i, 0)] for i in (3, 2)]
    return f


def _trail(real):
    def f(self, state):
        if not hasattr(self, "trail"):
            self.trail = [rr.frame(x) for x in list(self.core.hist.frames)[-1:]]
        ev = real(self, state)
        self.trail.append(rr.frame(state))
        return ev
    return f


def _no_copy(real):
    """存的就是真的历史，没有拷贝：停着的时候它一直在变。"""
    def f(self, voided):
        fresh = self.mode != co.PAUSED
        real(self, voided)
        if fresh:
            self.kept = self.core.hist.frames
    return f


def _twice(real):
    def f(self):
        keep = self.lend
        out = real(self)
        if keep is not None and not hasattr(self, "again"):
            self.lend, self.again = keep, True
        return out
    return f


def _later(real):
    """第一次没换，第二次才换。"""
    def f(self):
        keep = self.lend
        if keep is None or hasattr(self, "again"):
            return real(self)
        self.again, self.lend = True, None
        out = real(self)
        self.lend = keep
        return out
    return f


def _claims(real):
    """没换，却记成换了。"""
    def f(self):
        had, self.lend = self.lend is not None, None
        out = real(self)
        self.lent = had
        return out
    return f


def _before(do):
    """换的那一次，叫模型以前先做 do(mid, 要喂的两帧)。"""
    def make(real):
        def f(self):
            if self.lend is not None:
                do(self, self.lend)
            return real(self)
        return f
    return put(rr.Rejoin, "look", make)


class Shim:
    """夹在记账的那一层和策略中间，只管换的那一次。"""

    def __init__(self, tap, mid, how):
        self.tap, self.inner, self.mid, self.how = tap, tap.policy, mid, how
        tap.policy = self

    def predict_action(self, obs, generator=None):
        self.tap.policy = self.inner
        return self.how(self.mid, self.inner, obs, generator)


def _around(how):
    return _before(lambda mid, frames: Shim(mid.core.policy, mid, how))


def _after(do):
    def how(mid, policy, obs, gen):
        out = policy.predict_action(obs, generator=gen)
        do(mid, gen)
        return out
    return _around(how)


def _own_grip(mid, policy, obs, gen):
    """第一口只有爪子那一维照眼前的来。"""
    import torch
    again = torch.Generator()
    again.set_state(gen.get_state())
    out = policy.predict_action(obs, generator=gen)["action"].clone()
    out[..., 6] = policy.predict_action({k: v[None] for k, v in mid.real().items()}, generator=again)["action"][..., 6]
    return {"action": out}


def _history(mid, frames):
    for i, f in enumerate(frames):
        mid.core.hist.frames[i] = f


def _nudge(mid, *_):
    """真的历史最近一帧差一点点：下一步就换成新的了，8 步以后看不出来。"""
    mid.core.hist.frames[-1] = dict(mid.core.hist.frames[-1], eef_pos=mid.core.hist.frames[-1]["eef_pos"] + 1e-9)


def _state(mid, *_):
    mid.core.state = dict(mid.core.state, eef_pos=mid.core.state["eef_pos"] + 1e-9)


def _draw(mid, gen=None):
    import torch
    torch.randn(1, generator=mid.core.gen)


def _going(do):
    """继续的那一刻另做一件事。"""
    def make(real):
        def f(self, *a):
            real(self, *a)
            do(self)
        return f
    return put(rr.Rejoin, "_go", make)


FEED, CMD, REAL, RAND, STOP, SAME = "第一口喂的", "第一口的命令", "真的历史、当前状态", "随机流", "停法", "整局和 L 逐位相同"
RUN_FAULTS = (                                                      # (弄错了什么, 怎么弄错, 该抓住的那几条, 每一条都要抓住；在哪些编号上试)
    ("只换了手，没换物体", swap_only(*HAND), (FEED,), None), ("只换了物体，没换手", leave_out(*HAND), (FEED, CMD), None), ("只漏换了物体的朝向", leave_out("obj_quat"), (FEED,), None), ("只漏换了物体的位置", leave_out("obj_pos"), (FEED,), None), ("只漏换了标记点", leave_out("site_pos"), (FEED,), None),
    ("只漏换了设施", leave_out("fixture_qpos"), (FEED,), None), ("只漏换了手指", leave_out("gripper_qpos"), (FEED,), None), ("只换了新的那一帧", _feed(lambda a, b: [b[0], a[1]]), (FEED,), None), ("只换了旧的那一帧", _feed(lambda a, b: [a[0], b[1]]), (FEED,), None), ("两帧次序反了", _feed(lambda a, b: a[::-1]), (FEED,), None),
    ("用了第 t − 2、t − 1 步的", lambda: cs._both(mock.patch.object(rr.Rejoin, "_pause", _older(rr.Rejoin._pause)), mock.patch.object(rr.Rejoin, "observe", _trail(rr.Rejoin.observe))), (FEED,), None), ("用了停末的", _feed(lambda a, b: b), (FEED,), None), ("存的两帧没有拷贝，跟着真的历史一起变了", put(rr.Rejoin, "_pause", _no_copy), (FEED,), None),
    ("第二口也换了", put(rr.Rejoin, "look", _twice), (FEED, "别的采样喂的"), None), ("继续以后没换，第二次采样才换", put(rr.Rejoin, "look", _later), (FEED, "别的采样喂的"), None), ("没换，却记成换了", put(rr.Rejoin, "look", _claims), (FEED,), None), ("一直没换", lambda: mock.patch.object(rr.Rejoin, "swap", False), (FEED,), None),
    ("第一口爪子那一维没换", _around(_own_grip), (CMD,), "爪子"), ("换的时候多取了一次随机数，叫模型以前", _before(_draw), (CMD, RAND), None), ("换的时候多取了一次随机数，叫模型以后", _after(_draw), (RAND,), None), ("随机流从头来了", _going(lambda s: s.core.gen.manual_seed(1)), (RAND, CMD), None),
    ("真的历史也换了", _before(_history), (REAL,), None), ("叫模型以前，真的历史被改写", _before(_nudge), (REAL,), None), ("叫模型以后，真的历史被改写", _after(_nudge), (REAL,), None), ("叫模型以前，当前状态被改写", _before(_state), (REAL,), None), ("叫模型以后，当前状态被改写", _after(_state), (REAL,), None),
    ("任务步数从头数", _going(lambda s: setattr(s.core, "instr_step", 0)), ("自己前后",), None), ("停的总步数多一步", lambda: mock.patch.object(sg, "HOLD", rj.HOLD + 1), (STOP,), None), ("没滑就锁", lambda: mock.patch.object(co.Coast, "still", lambda self: True), (STOP,), "滑"), ("接回去那支把顺着滑关了", lambda: mock.patch.object(rr.Rejoin, "on", False), (STOP,), "滑"),
    ("关开关的时候把顺着滑也关了", lambda: mock.patch.object(rr.RejoinOff, "on", False), (SAME, STOP), "关着"), ("关着的也换了第一口", lambda: mock.patch.object(rr.RejoinOff, "swap", True), (FEED, SAME), "关着"))
WHERE = {None: ((7, 0), (7, 1), (9, 1), (9, 2), (10, 6)), "滑": ((7, 1), (9, 1), (9, 2)), "关着": ((7, 1), (9, 1), (9, 2))}


def run_fault(i):
    """第 i 种，几个编号都试 → [抓住的是哪几条]。旧记录先照对的造好。"""
    _, patch, _, where = RUN_FAULTS[i]
    jobs = other_grip()[:4] if where == "爪子" else WHERE[where]
    for j in jobs:
        for w in (FRESH, FREE):
            olds(w, *j)
    with patch():
        made = [play(OFF if where == "关着" else BACK, *j) for j in jobs]
    return [audit(line(*j, where != "关着"), rec)[0] for j, rec in zip(jobs, made)]


# ======================================================================
# 记录被改了
# ======================================================================
def data_faults():
    """[(弄错了什么, 哪一局, 怎么改, 该抓住的)]"""
    tiny_ = lambda v: np.nextafter(v, np.asarray(np.inf, np.asarray(v).dtype))
    a, off, short = line(9, 1), line(9, 1, False), line(6, 65)
    t, ts = when(9, 1), when(6, 65)
    r = t + rj.HOLD
    meta = lambda f: lambda rec: f(rec["meta"])
    first = lambda m, key: next(y for y in m[key] if y["step"] == r + 1)
    BEFORE, OTHER = "继续以前和 L 逐位相同", "别的采样喂的"

    def cell(key, at, how=tiny_):
        return lambda rec: rec[key].__setitem__(at, how(rec[key][at]))

    def both(i, j, how=tiny_):
        """策略给的、实际发的一起改，自己前后照样对得上。"""
        def f(rec):
            v = how(rec["action_policy"][i, j])
            rec["action_policy"][i, j], rec["action_cmd"][i, j] = v, v
        return f
    return (("喊停以前一个状态差末位", a, cell("state_obj_pos", (t - 1, 1, 0)), BEFORE), ("停着的时候手差末位", a, cell("state_eef_pos", (t + 60, 0)), BEFORE), ("继续那一刻的标记点差末位", a, cell("state_site_pos", (r, 0, 0)), BEFORE), ("停的最后一步命令差末位", a, cell("action_cmd", (r - 1, 0)), BEFORE), ("喊停以前的接触", a, lambda rec: rec["contact_mask"].__setitem__((2, 0), rec["contact_mask"][2, 0] ^ 1), BEFORE),
            ("喊停以前机器人的接触", a, lambda rec: rec["cap_contact_force"].__setitem__(0, 9.0), BEFORE), ("喊停以前采样的随机流", a, meta(lambda m: m["samples"][0].update(noise="x")), BEFORE), ("继续以后第一次采样，记的真历史", a, meta(lambda m: first(m, "samples").update(hist="x")), BEFORE), ("继续以后第一次采样，随机流", a, meta(lambda m: first(m, "samples").update(noise="x")), RAND), ("继续以后第一次采样，任务步号", a, meta(lambda m: first(m, "samples").update(task=1)), BEFORE),
            ("记的滑了几步", a, meta(lambda m: m["coast"][0].update(n=m["coast"][0]["n"] + 1)), STOP), ("记的继续那一步", a, meta(lambda m: m["coast"][0].update(r=r + 1)), STOP), ("锁住以后的命令差 1e-6", a, lambda rec: rec["action_cmd"].__setitem__((r - 5, 1), rec["action_cmd"][r - 5, 1] + 1e-6), STOP),
            ("第一口第 1 步差末位", a, both(r, 0), CMD), ("第一口第 8 步差末位", a, both(r + 7, 2), CMD), ("第一口爪子那一维反了", a, both(r + 3, 6, lambda v: -v), CMD), ("只有实际发的差末位", a, cell("action_cmd", (r + 2, 1)), CMD), ("另存的整口差末位", a, cell("fed_action", (5, 1)), CMD), ("另存的整口少一步", a, lambda rec: rec.update(fed_action=rec["fed_action"][:-1]), CMD),
            ("短的那局，第一口最后一步差末位", short, both(ts + rj.HOLD + 5, 0), CMD), ("短的那局，说成做成了才结束", short, meta(lambda m: m.update(finish="done")), CMD), ("短的那局，另存的整口第 6 步差末位", short, cell("fed_action", (5, 0)), CMD),
            ("另存的五样里朝向差末位", a, cell("fed_objects", (1, 2, 4)), FEED), ("另存的五样里设施差末位", a, cell("fed_fixture", (0, 1)), FEED), ("另存的换成 float64", a, lambda rec: rec.update(fed_sites=rec["fed_sites"].astype(np.float64)), FEED), ("另存的少一样", a, lambda rec: rec.pop("fed_sites"), FEED), ("换的那一次，喂的摘要", a, meta(lambda m: first(m, "feeds").update(objects="x")), FEED), ("换没换记反了", a, meta(lambda m: first(m, "feeds").update(lent=False)), FEED), ("别的一次记成换了", a, meta(lambda m: m["feeds"][-1].update(lent=True)), FEED),
            ("最后一次采样喂的手", a, meta(lambda m: m["feeds"][-1].update(proprio="x")), OTHER), ("第一次采样喂的指令", a, meta(lambda m: m["feeds"][0].update(instruction="x")), OTHER), ("叫模型以前的真历史", a, meta(lambda m: first(m, "feeds").update(hist="x")), REAL), ("叫模型以后的真历史", a, meta(lambda m: first(m, "feeds").update({"hist after": "x"})), REAL), ("叫模型以前的当前状态", a, meta(lambda m: m["feeds"][1].update(now="x")), REAL), ("叫模型以后的当前状态", a, meta(lambda m: first(m, "feeds").update({"now after": "x"})), REAL), ("最后一次采样以前记的真历史", a, meta(lambda m: m["samples"][-1].update(hist="x")), REAL),
            ("后面有一次随机流不同", a, meta(lambda m: m["samples"][-3].update(noise="x")), RAND), ("后面有一次任务步号错了", a, meta(lambda m: m["samples"][-3].update(task=m["samples"][-3]["task"] + 1)), RAND),
            ("不换的，最后一个状态差末位", off, cell("state_eef_pos", (-1, 0)), SAME), ("不换的，0 变成 −0", off, cell("action_cmd", (t, 0), lambda v: -v), SAME), ("不换的，换成 float32", off, lambda rec: rec.update(cap_q=rec["cap_q"].astype(np.float32)), SAME), ("不换的，结束原因不同", off, meta(lambda m: m.update(finish="x")), SAME), ("不换的，多了没说过的一项", off, meta(lambda m: m.update(别的=1)), SAME), ("不换的，也存了整口", off, lambda rec: rec.update(fed_action=np.zeros((8, 7), np.float32)), FEED), ("不换的，记成换了", off, meta(lambda m: first(m, "feeds").update(lent=True)), FEED),
            ("停步的占位误填成 0", a, lambda rec: rec["action_policy"].__setitem__(t + 3, 0), "非有限数"), ("执行的步误填成 NaN", a, lambda rec: rec["action_policy"].__setitem__(-3, np.nan), "非有限数"), ("实发的命令里有 NaN", a, lambda rec: rec["action_cmd"].__setitem__((-3, 1), np.nan), "非有限数"), ("少一行", a, lambda rec: rec.update(held=rec["held"][:-1]), "长度"),
            ("采样的步", a, meta(lambda m: m["samples"][-1].update(step=m["samples"][-1]["step"] + 1)), "采样"), ("少记了一次喂的", a, meta(lambda m: m["feeds"].pop()), "采样"), ("谓词改了一步", a, lambda rec: rec["own"].__setitem__(-4, 1 - rec["own"][-4]), "自己前后"))


def data_fault(i):
    _, x, f, _ = data_faults()[i]
    rec = cs._copy(play(BACK if x["swap"] else OFF, x["instr"], x["episode"]))
    f(rec)
    return audit(x, rec)[0]


# ======================================================================
# 数法错了：手算的例子要看得出
# ======================================================================
sub = lambda name, make: lambda: mock.patch.object(rj, name, make(getattr(rj, name)))
filled = lambda items, v: [(k, s, v if x is None else x) for k, s, x in items]


def _one_side(real):
    """只有算下端点的时候当最差，算上端点的时候删掉。"""
    def f(items, pick):
        out, some = real(items, pick), [z for z in items if z[2] is not None]
        return dict(out, ci=[out["ci"][0], real(some, pick)["ci"][1]]) if out["ci"] and some else out
    return f


def _both_low(real):
    """两个端点都当负无穷：上端点应当是正无穷。"""
    def f(items, pick):
        out = real(items, pick)
        low = real(filled(items, -np.inf), pick)
        return dict(out, ci=low["ci"]) if out["ci"] else out
    return f


def _arms(change):
    """一个编号数错了：change(行) 原地改，再照改过的重算短了多少。"""
    def make(real):
        def f(k, e, new, old):
            return change(real(k, e, new, old), {BACK: new, **old})
        return f
    return sub("row", make)


def _flip(key):
    def f(r, recs):
        for x in r["arms"].values():
            x[key] = None if x[key] is None else -x[key]
        return r
    return f


def _along(way):
    """方向另取：way(拉回那支的手, t)。"""
    def f(r, recs):
        w = way(recs[PULL]["state_eef_pos"], r["t"])[:2]
        w = w / (np.hypot(*w) or 1)
        for x in r["arms"].values():
            if x["short"] is not None:
                x["short"] = float(1000 * np.subtract(x["spot"], r["arms"][FREE]["spot"]) @ w)
        return r
    return f


def _late_spot(r, recs):
    """取成那件事执行以后的位置。"""
    for w, x in r["arms"].items():
        if x["spot"] and r["what"]:
            i = (r["t"] + (rj.HOLD if w in (BACK, FRESH, PULL) else 0)) + x["wait"] + 1
            x["spot"] = (recs[w]["state_obj_pos"][i, 0] if r["what"] == "put" else recs[w]["state_eef_pos"][i])[:2].tolist()
    return _along(lambda P, t: P[t] - P[t - 1])(r, recs)


def _sieve(r, recs):
    """封的编号按新结果又筛了一遍。"""
    return dict(r, sealed=False, out="有一支没有那件事") if r["arms"][BACK]["why"] else r


def _zero(real):
    return lambda items, pick: (lambda y: dict(y, mid=y["mid"] or 0.0))(real(items, pick))


def _round(real):
    return lambda v, a, b: real(round(float(v), 2), a, b)


COUNT_FAULTS = (("最差的被删掉了", sub("two_ended", lambda real: lambda items, pick: real([z for z in items if z[2] is not None], pick))), ("最差的只在一头当最差", sub("two_ended", _one_side)), ("最差的两头都当负无穷", sub("two_ended", _both_low)), ("最差的罚了两次", sub("two_ended", lambda real: lambda items, pick: real([*items, *(z for z in items if z[2] is None)], pick))),
                ("无穷被当成空扔掉", sub("point", lambda real: lambda v, p: real(v[np.isfinite(v)], p) if np.isfinite(v).any() else real(v, p))), ("碰到无穷变成空的", sub("two_ended", lambda real: lambda items, pick: (lambda y: dict(y, ci=None) if y["ci"] and np.isinf(y["ci"]).any() else y)(real(items, pick)))), ("插值用到无穷，却报了有限的那个", sub("point", lambda real: lambda v, p: (lambda s, i: float(s[i + 1]) if np.isneginf(s[i]) and np.isfinite(s[i + 1]) else real(v, p))(np.sort(v), int(p * (len(v) - 1))))),
                ("碰线当成过", sub("inside", lambda real: lambda ci, size: ci is not None and bool(ci[0] >= -size and ci[1] <= size))), ("第一关、第二关的线对调", lambda: mock.patch.dict(rj.LINE, {"put": 4.07, "grab": 2.73})), ("只看了上面那条线", sub("inside", lambda real: lambda ci, size: ci is not None and bool(ci[1] < size))),
                ("方向反了", _arms(_flip("short"))), ("左右反了", _arms(_flip("side"))), ("方向用了停以后的", _arms(_along(lambda P, t: P[t + 13] - P[t]))), ("位置取成执行以后的", _arms(_late_spot)), ("封的编号按新结果又筛了一遍", _arms(_sieve)), ("掉过的没有查", lambda: mock.patch.object(ct, "DROP", 9.0)), ("走多少才封，线弄错", lambda: mock.patch.object(rj, "LEVEL", 3.5)),
                ("一对可比的都没有，补成 0", sub("two_ended", _zero)), ("预测取了整再判", sub("within", _round)), ("重抽表用错了维", lambda: mock.patch.object(ct, "times", lambda pick, k, real=ct.times: real(pick, 0))), ("第一口该有几步，都当成 8", sub("firsts", lambda real: lambda t: 8)))


def count_fault(i):
    with COUNT_FAULTS[i][1]():
        return counting()


def do(job):
    kind, x = job
    return {"clean": clean, "alone": alone, "count": counting, "line": cs.on_the_line, "run": run_fault, "data": data_fault, "wrong": count_fault, "grip": lambda _: other_grip()}[kind](x)


def items(jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。"""
    todo = [*(("clean", x) for x in IDS), ("alone", 0), ("count", 0), ("line", ON_LINE), ("grip", 0), *(("run", i) for i in range(len(RUN_FAULTS))), *(("data", i) for i in range(len(data_faults()))), *(("wrong", i) for i in range(len(COUNT_FAULTS)))]
    with Pool(jobs or min(14, os.cpu_count()), initializer=cs.asyn.syn._threads) as pool:
        got = pool.map(do, todo, chunksize=1)
    by = {}
    for (kind, _), y in zip(todo, got):
        by.setdefault(kind, []).append(y)
    out = []
    bad, went = [y for x, _ in by["clean"] for y in x], sum((c for _, c in by["clean"]), Counter())
    need = ("整局相同", "第 1 步就停的", "第一口不够 8 步的", "没有第二次采样的", "停着东西不动的", "第一口和 L 不同的", "滑了的", "当场锁的", *(f"和停末不同 {k}" for k in ("objects", "sites", "fixture", "proprio")))
    out.append(("换、不换各跑一遍，照正式的核法核", not bad and all(went[x] for x in need), f"{len(IDS)} 个编号；有问题的 {len(bad)} 个 {bad[:2] or ''}。走到过的：" + "，".join(f"{x} {went[x]}" for x in need)))
    for name, key, text in (("单独看那个子类", "alone", alone.__doc__), ("数法", "count", counting.__doc__)):
        out.append((name, not by[key][0], f"{text.strip()}有问题的 {len(by[key][0])} 个 {by[key][0][:3] or ''}"))
    hit, wrong, flip = by["line"][0]
    out.append(("第三关的下界正好等于 0", bool(hit and not wrong), f"正好等于线算没过。11 条各 100 局：压在线上的 {hit} 批，精确分数判反 {wrong} 批，浮点数判反 {flip} 批。前两关上下两头正好碰线的例子在上面“数法”里"))
    miss, told = [], []
    for (name, _, rules, where), res in zip(RUN_FAULTS, by["run"]):
        n = {r: sum(r in x for x in res) for r in rules}
        if not res or any(v < (len(res) if r == rules[0] else 1) for r, v in n.items()):      # 头一条，每个编号都要抓住；后面的至少抓住一个
            miss.append(f"{name}：{len(res)} 个编号，{n}")
        told.append(f"{name} → {' + '.join(sorted(set().union(*res))) or '没有'}")
    out.append(("跑的时候就弄错，记的和跑的一致", not miss and bool(by["grip"][0]), f"{len(RUN_FAULTS)} 种，该抓的那一条没抓住的 {miss or 0}。各由哪几条抓住：" + "；".join(told)))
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
    print(f"M 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    main()
