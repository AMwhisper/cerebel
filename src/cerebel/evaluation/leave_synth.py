"""放完先退开（S）的合成检查和假记录（设计见 docs/gen2/leave.md 第 6 节第 8、9 条和登记），不开仿真。

    python -m cerebel.evaluation.leave_synth
真的 runtime/leave.py、装配、传话、执行器、移位器、运行循环、逐步记录；场景和策略是假的。旧记录由 R 的接线（inflow_synth.play）现造。
Room    R 的假世界（inflow_synth.House）加三样：上层抽屉和酒架；够不着的高度；爪子张得慢。手横着走的时候，还贴着的酒瓶会被带歪
Goer    R 的假策略（inflow_synth.Walker）多会三句：打开上层抽屉、把碗放进上层抽屉、把酒瓶放到酒架
检查    clean 每一格每一支、甲的五格，照正式的核法核；edges 规矩边上的情形，该怎样都是手算的；chatter 随便乱说 600 局：抬高 0 和原来的中间层逐字节相同，开着的不违反几条不变的规矩；by_hand 两份统计程序在三种边上的情形，和手算的比
弄错    MUTANTS 把源码改一处再跑，记的和跑的一致；DATA_FAULTS 是记录被改了；pair_faults 是和旧记录比、两支之间比的。每种写明该由哪一条抓住，跑到报错的不算
"""
import importlib.util
import sys
import types
from collections import Counter
from functools import cache
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.config import Config
from cerebel.evaluation import inflow as nf
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation import inflow_synth as syn
from cerebel.evaluation import leave as lv
from cerebel.evaluation import leave_design as ld
from cerebel.evaluation import leave_stats as lt
from cerebel.evaluation.entry import Wide
from cerebel.evaluation.entry_rig import Waiting, assemble, drive
from cerebel.evaluation.inflow_synth import BOTTLE, BOWL, CHEESE, HOME, OBJECTS, PLATE, SITES, TEXTS
from cerebel.evaluation.inflow_synth import GOALS as OLD_GOALS
from cerebel.runtime.leave import LET, RISE

NOW, LEAVE, LET_GO, HALF = lt.NOW, lt.LEAVE, lt.LET_GO, lt.HALF
OPEN, INTO, RACK = TEXTS[3], TEXTS[4], TEXTS[10]
SHELF, STAND = "wooden_cabinet_1_top_region", "wine_rack_1_top_region"
GRIP = np.array([-0.05, -0.17, 1.05])                               # 上层抽屉的把手
MORE_AT = {SHELF: (0.0, -0.21, 1.060), STAND: (-0.27, -0.12, 0.990)}
GOALS = [{3: [["open", SHELF]], 4: [["in", BOWL, SHELF]], 10: [["on", BOTTLE, STAND]]}.get(k, g) for k, g in enumerate(OLD_GOALS)]
GOAL_OF = dict(zip(TEXTS, GOALS))
REGIONS = {**syn.REGIONS, INTO: dict(syn.REGIONS[INTO], pos_mean=(GRIP + [0.0, 0.01, 0.01]).tolist(), rms_radius=0.008)}      # 开完上层抽屉，手本来就在后一句的起始区域里


# ======================================================================
# 假世界
# ======================================================================
class Room(syn.House):
    """roof：手最高到哪（米）；cap：东西放下以后，手最多再升多少（米）；slow：爪子每步最多张开多少；blink：放这样东西的谓词每 9 步假一次，永远攒不满 10 步；sticky：手横着走的时候，离得近的酒瓶被带着走、带歪。"""

    def __init__(self, k=1, roof=None, cap=None, slow=None, sticky=False, blink=None, **kw):
        super().__init__(k, **kw)
        self.roof, self.cap, self.slow, self.sticky, self.blink, self.slid, self.tilt = roof, cap, slow, sticky, blink, 0.0, 0.0

    def reset(self, init=None, seed=None, fixtures=None):
        self.slid, self.tilt, self.dropped_once = 0.0, 0.0, False
        self.roof = None if self.cap else self.roof
        super().reset(init, seed, fixtures)
        for x, p in MORE_AT.items():
            self.site[SITES.index(x)] = np.array(p) + self.aside.get(x, (0, 0, 0))
        return self.state()

    def state(self):
        s = super().state()
        s["fixture_qpos"][0] = self.slid
        return s

    def flat(self):
        f = super().flat()
        f[10 + 7 * len(OBJECTS)] = self.slid
        return f

    def step(self, cmd):
        wide, p = self.wide, self.p.copy()
        super().step(cmd)
        if self.slow is not None and self.wide > wide:
            self.wide = min(self.wide, wide + self.slow)
        if self.cap and self.roof is None and self.dropped_once:
            self.roof = self.p[2] + self.cap
        if self.roof is not None and self.p[2] > self.roof:
            self.p[2], self.v[2] = self.roof, 0.0
        if np.linalg.norm(self.p - GRIP) < 0.045:
            self.slid = max(self.slid - 0.03, -0.15)
        b, go = self.at[BOTTLE], (self.p - p)[:2]
        if self.sticky and self.held is None and np.linalg.norm((self.p - b)[:2]) < 0.03 and 0 < self.p[2] - b[2] < 0.06 and np.linalg.norm(go) > 0.004:
            self.at[BOTTLE] = b + [*go, 0.0]
            self.tilt += 0.12
            self.quat[BOTTLE] = Rotation.from_rotvec([self.tilt, 0.0, 0.1 * self.tilt]).as_quat()
        return self.state()

    def land(self, o):
        for name, high in ((SHELF, 0.0), (STAND, 0.01)):
            q = self.site[SITES.index(name)]
            if np.hypot(*(self.at[o] - q)[:2]) < 0.045 and self.at[o][2] > q[2]:
                return np.array([*self.at[o][:2], q[2] + high])
        return super().land(o)

    def touch(self):
        super().touch()
        s, on = self.t - self.t0, []
        if np.linalg.norm(self.p - GRIP) < 0.045 or np.linalg.norm((self.p - self.site[SITES.index(SHELF)])[:2]) < 0.06 and self.p[2] < 1.13 and (self.seed + s) % 3:
            on.append(("gripper0_rightfinger", "wooden_cabinet_1_cabinet_top"))
        for a, b in on:
            self.touched.append((s - 1, *sorted((syn.BODIES.index(a), syn.BODIES.index(b)))))

    def check(self, goal):
        kind, *who = goal[0]
        if kind == "open":
            return bool(self.slid <= -0.12)
        if kind == "in":
            q = self.site[SITES.index(who[1])]
            return bool(self.t and self.held != who[0] and np.hypot(*(self.at[who[0]] - q)[:2]) < 0.04 and abs(self.at[who[0]][2] - q[2]) < 0.03)
        return bool(super().check(goal) and not (self.blink and who[0] == self.blink and (self.t - self.t0) % 9 == 0))

    try_check = check


class Goer(syn.Walker):
    JOBS = {**syn.Walker.JOBS, RACK: (BOTTLE, STAND), INTO: (BOWL, SHELF)}

    def __init__(self, off=0.0, **kw):
        super().__init__(**kw)
        self.off, self.there = off, 0                               # 拉开抽屉以后手停在多远：远了就不在后一句的起始区域里；到把手那里过了几口

    def spots(self, obs, text):
        if text in syn.Walker.JOBS:
            return super().spots(obs, text)
        o, name, to = obs["objects"][0, -1, :, :3].double().numpy(), *self.JOBS[text]
        old, seen = np.array(syn.OLD[name]), o[OBJECTS.index(name)]
        return [np.r_[old[:2] + self.eye * (seen[:2] - old[:2]), old[2]], np.array(MORE_AT[to])]

    def predict_action(self, obs, generator=None):
        text = TEXTS[round(float(obs["instruction"][0].flatten()[0]))]
        import torch
        if text in self.JOBS:
            h, (_, put) = obs["proprio"][0].double().numpy(), self.spots(obs, text)
            p, w = h[1, :3], h[1, 9] - h[1, 10]
            if w > 0.022 and w >= h[0, 9] - h[0, 10] and np.linalg.norm(p[:2] - put[:2]) < 0.05 and 0 < p[2] - put[2] < 0.09:      # 放好了：张着爪停在原处
                still = 0.3 * self.noise * torch.randn((8, 7), generator=generator)
                still[:, 6] = -1.0
                self.calls += 1
                return {"action": still[None].float()}
        if text != OPEN:
            return super().predict_action(obs, generator)
        self.calls += 1
        p, extra, out = obs["proprio"][0, 1, :3].double().numpy().copy(), self.noise * torch.randn((8, 7), generator=generator).double().numpy(), []
        self.there += np.linalg.norm(p - GRIP) < 0.025
        reached = np.linalg.norm(p - GRIP) < 0.05 or p[2] < 1.1
        for i in range(8):
            d = GRIP + ([self.off, 0, 0] if self.there > 1 or self.there and i > 1 else [0, 0, 0]) - p
            go = d if np.linalg.norm(d[:2]) < 0.02 or reached else np.r_[d[:2], 1.12 - p[2]]
            a = np.clip(np.r_[0.6 * go / 0.0135, np.zeros(3)] + extra[i, :6] * [1, 1, 1, 0.3, 0.3, 0.3], -0.95, 0.95)
            p = p + 0.0135 * a[:3]
            out.append(np.r_[a, -1.0 if self.calls > 5 else 1.0])
        return {"action": torch.tensor(np.array(out), dtype=torch.float32)[None]}


def kit_of(policy, regions=None):
    from dataclasses import replace
    return replace(syn.kit_of(policy), goals=GOAL_OF, regions=regions or REGIONS)


def room(t):
    """这个编号的世界：几支都一样。各种毛病照编号轮流。"""
    e, k = t["episode"] % 20, t["instr"]
    return Room(k, gain=(1.0, 0.92, 1.08)[e % 3], stay=(0.6, 0.5, 0.7)[e % 3], slick=e == 8, slips={5: 1, 6: 25}.get(e), stuck=e == 9, tip={2: (CHEESE, 40, None), 17: (PLATE, 60, 90)}.get(e), hand_moves=2e-5 if e % 4 == 1 else 0.0,
                cap={3: 0.07, 4: 0.07, 13: 0.07, 14: 0.035}.get(e), slow=0.003 if e % 2 else None, sticky=e % 5 != 1, blink={1: BOWL, 7: BOTTLE, 16: BOWL}.get(e))


def goer(t):
    e = t["episode"] % 20
    return Goer(early=e == 11, never=e == 12, eye=0.3 if e == 15 else 0.05, off=0.06 if e in (0, 7, 13) else 0.0)


# ======================================================================
# 假记录：接线、记录的写法都是真的
# ======================================================================
class Chat(syn.Loose):
    """照一张 {第几步: [话]} 说。"""


def plain_meta(t):
    return {"placed": None, "fixtures": "random", "start_desc": f"init_states[{t['start']}]", "memory": {}}


def play(t, world=None, policy=None, how=lv, regions=None):
    """清单里的一局。how：接线的模块，弄错的时候换成改过的。"""
    a, b = syn.arms()
    with a, b:
        w = world or room(t)
        scene = how.place(w, t, GOALS[t["instr"]])
        log = how.LeaveLog(scene, GOAL_OF)
        r, full = how.flow(scene, kit_of(policy or goer(t), regions), syn.book(), t, t["start"], log)
        return syn.saved(log, r, full, t, **(plain_meta(t) | {"placed": scene.scene.told}))


def play_old(t, world=None, policy=None):
    """R 关着的那一局怎么跑的：同一个世界、同一个策略，R 的接线。"""
    x = nd.task("calm", t["cell"], "off", t["episode"])
    a, b = syn.arms()
    with a, b:
        w = world or room(t)
        scene = nf.place(w, x, GOALS[x["instr"]])
        log = nf.FlowLog(scene, GOAL_OF)
        r, full = nf.flow(scene, kit_of(policy or goer(t)), syn.book(), x, x["start"], log)
        return syn.saved(log, r, full, x, **(plain_meta(x) | {"placed": scene.scene.told}))


@cache
def listed():
    return {(x["batch"], x["cell"], x["way"], x["episode"]): x for x in lt.registered()}


task_of = lambda x: ld.task(x["batch"], x["cell"], x["way"], x["episode"])


def line_of(batch, cell, way, e):
    """清单里的一项；编号不在里面的照样子补一个。"""
    x = next(v for (b, c, w, _), v in listed().items() if (b, c, w) == (batch, cell, way))
    return dict(x, episode=e, file=f"steps/{cell}_{way}_ep{e:03d}.npz", path=f"{batch}/steps/{cell}_{way}_ep{e:03d}.npz")


def audit(x, rec, regions=None):
    """一局照正式的核法核，喂的五样也核 → ({抓住的是哪几条}, 问题, 核了多少, Tale)。"""
    got = lt.one(rec, x, regions or REGIONS, lt.rules(), syn.fresh())
    bad, n = got["bad"], got["n"]
    if got["b"] is not None:
        d, many = lt.RULES.feeds(rec, got["b"], syn.VEC, None, Config(), lt.RULES.places())
        bad, n = bad + d, n + Counter({"采样": many})
    return {r for r, _ in bad}, bad, n, got["x"]


# ======================================================================
# 检查一：每一格、每一支，照正式的核法核
# ======================================================================
def quiet():
    import torch
    torch.set_num_threads(1)


def clean(e):
    """同一个编号：乙的六格各支，甲的五格，都照正式的核法核；两支之间、和旧记录也比；两份统计程序逐局比。→ (问题, 走到了哪些)。"""
    quiet()
    bad, went, rc = [], Counter(), recount()
    for cell in ld.CELLS:
        got = {}
        for way in ld.WAYS[ld.MAIN][cell]:
            x = line_of(ld.MAIN, cell, way, ld.FROM + e)
            rec = play(task_of(x))
            _, d, n, s = audit(x, rec)
            bad += [f"{x['path']}：{sorted(set(d))[:3]}"] if d else []
            if s is None:
                continue
            got[way], y = (rec, s), lt.arm(rec, x, s)
            R = rc.Run({k: v for k, v in rec.items() if k != "meta"}, cell, way, REGIONS)
            two = rc.plain(R.row())
            bad += [f"{x['path']}：两份程序不同 {lt.KEY_SAY[k]} {lt.wt.tame(y[k])} {v}" for k, v in zip(lt.KEYS, two) if not alike(lt.wt.tame(y[k]), v)] + [f"{x['path']}：重算的命令"] * (R.worst() > 1e-9)
            went.update({f"收尾：{y['finish']}": 1, f"{way} 整串真的成": y["true"], "移位": len(s.moves), "两份程序逐局相同": 1, "碰倒 末帧": y["bump"], "酒瓶倒了": not y["stand"], "后一句本来就在区里": y["home"], "离开过两次": len(y["leaves"]) > 1})
            for v in y["leaves"]:
                went.update({f"{way}：{v[1]}": 1, "先松手" if v[2] else "跳过松手": 1})
            for h in y["hands"]:
                went.update({"手碰着上层抽屉，报完成那一步": h[4], "手新碰上层抽屉": h[5] > 0})
            went.update({f"{k}，碰着酒瓶": bool(v and v[1]) for _, p in y["parts"] for k, v in zip(lt.PARTS, p)})
        for way, (rec, s) in got.items():
            if way == NOW or NOW not in got:
                continue
            d, _, whole = lt.twins(got[NOW][0], rec, got[NOW][1], s)
            bad += [f"{cell} {way} {e} 两支之间：{d[:3]}"] if d else []
            went.update({f"{way} {'整局相同' if whole else '到移位分开'}": 1})
    for cell, ways in ld.WAYS[ld.CHECK].items():
        for way in ways:
            x = line_of(ld.CHECK, cell, way, e)
            t = task_of(x)
            rec, old = play(t), play_old(t)
            _, d, _, s = audit(x, rec)
            was = None
            if cell == "chain_2_1" and way == LEAVE:
                was, more = lt.story(old, dict(x, way=NOW), REGIONS, lt.rules())
                d = d + more
            if was is not None and was.first is not None:
                d = d + lt.front(rec, old, was.first, "前段") + lt.should_differ(rec, old, was.first) + [("前段", "触发不在同一步")] * (s.first != was.first)
                went["甲：该动的，到移位以前和旧的相同"] += 1
            else:
                d = d + lt.as_old(rec, old)
                went[f"甲：{cell} {way} 整局和旧的相同"] += 1
            bad += [f"{x['path']}：{sorted(set(d))[:3]}"] if d else []
    return bad, went


def alike(x, y):
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(map(alike, x, y))
    return abs(x - y) < 1e-9 if type(x) is float and type(y) is float else type(x) is type(y) and x == y


@cache
def recount():
    """另写的那份脚本，照文件读进来。"""
    path = Path(__file__).resolve().parents[3] / "scripts/gen2_leave_recount.py"
    spec = importlib.util.spec_from_file_location("gen2_leave_recount", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ======================================================================
# 不照哪一格，随便怎么说走一局
# ======================================================================
def talk(plan, way=LEAVE, first="把酒瓶放到柜顶", regions=None, world=None, policy=None, limit=260, hook=None, how=lv, away=None, seed=5, old=False):
    """plan：{第几步: [话]}。old：中间层换成原来的（Wide），别的都一样。→ (记录, 中间层)。"""
    from dataclasses import replace
    a, b = syn.arms()
    with a, b:
        w = world or Room(1, plain=True)
        scene, kit = nf.Glide(w), kit_of(policy or Goer(noise=0.0, eye=0.0), regions)
        log = (nf.FlowLog if old else how.LeaveLog)(scene, GOAL_OF)
        tap = nf.wk.Tap(kit.policy)
        eye = nf.Eye(tap, nf.rows(scene.state_spec))
        state = scene.reset(0, seed=seed)
        rig = assemble(replace(kit, policy=tap), scene, syn.book(), lambda s: scene.check(kit.goals[s]), middle=Wide if old else how.middle(way, how.Seen, away), layer=Waiting)
        up = Chat(rig.words, plan, limit, hook, w)
        tap.mid = rig.mid
        if first:
            up.say(first)
        log.open_eye(eye, state)
        scene.glide_eye, scene.glide_script = eye, up
        out = drive(rig, up, scene, state, seed, log=log, on_step=up.press, max_steps=990)
        r = dict(out, told=nf.strip(up.told), heard=nf.strip(up.heard), feeds=tap.rows, calls=tap.calls, lines=list(eye.lines.values()), dropped=eye.lost, diary=None, slid=scene.glide_told(), limit=990, **({} if old else {"moves": rig.core.moves}))
        return syn.saved(log, r, {**nf.fed(tap), "follow_chunks": np.array(tap.chunks, np.float32).reshape(-1, 8, 7), **scene.glide_arrays()}, {"seed": seed}, placed=None), rig.mid


@cache
def done_at():
    """没有毛病的世界里，酒瓶放到柜顶在第几步报做完；那时手在哪。"""
    rec, _ = talk({}, limit=200)
    d = next(e["step"] for e in rec["meta"]["events"] if e["kind"] == "done")
    return d, rec["state_eef_pos"][d], rec["state_eef_quat"][d]


def told_at(rec, kind):
    return [e["step"] for e in rec["meta"]["events"] if e["kind"] == kind]


def region(p, q=None, radius=0.01):
    return {"pos_mean": np.asarray(p, float).tolist(), "rms_radius": radius, "quat_mean_xyzw": (REGIONS[OPEN]["quat_mean_xyzw"] if q is None else np.asarray(q).tolist())}


def derive(rec, plan, regions, way=LEAVE, first="把酒瓶放到柜顶", end=None):
    """没有取消的那些，核对那台状态机也能照说的话推一遍：推出来的和记的要一样 → 问题。"""
    stop = {k: v for k, v in plan.items() if v == ["停"]}
    plot = lt.RULES.Clock({"first": first, "when": {k: v[0] for k, v in plan.items() if v != ["停"]}, "late": {k: "停" for k in stop}, "end": -1})
    plot.tick = lambda s, was=plot.tick: ("说完", []) if s >= end else was(s)
    ways, _ = lt.rules()
    try:
        x = lt.Tale(rec, regions, plot, lt.RULES.places(), ways[way], ways[LEAVE])
    except lt.RULES.Unknown as e:
        return [f"推不下去：{e}"]
    keep = ("谁发的", "手和停住", "停住、移位的命令")
    return [y for y in lt.RULES.machine(lt.whole(rec), x) if y[0] in keep or y[1] in ("报的事", "抬手、起始区域、锁", "怎么结束的")] + lt.left(rec, x)


# ======================================================================
# 检查二：边上的情形，该怎样都是手算的
# ======================================================================
FIRE, STOVE, DISH = TEXTS[8], TEXTS[1], TEXTS[9]
SOFT = 1.5e-3                                                       # 假手有惯性：停下以后还会再漂一点（米）


def exact(leave=None):
    """能精确表示的数：抬高 0.125，高度 1.0，起始区域 1.125；开口 0.0625；差 0.015625 以内算到；至少升 0.0625。移位器、核对那边的 choose、另写的重算，三份都试。"""
    First = (leave or sys.modules["cerebel.runtime.leave"]).LeaveFirst
    Away_ = (leave or sys.modules["cerebel.runtime.leave"]).Away
    x = Away_(up=0.125, to=0.125, least=0.0625, near=0.015625, wide=0.0625, open_steps=3, steps=5)
    num = lt.Numbers(x.up, x.to, x.least, x.near, x.wide, 3, 5)
    up, down = (lambda v: float(np.nextafter(v, 9))), (lambda v: float(np.nextafter(v, -9)))
    at = lambda z, g=0.0625, xy=(0.5, 0.25): {"eef_pos": np.array([*xy, z]), "eef_quat": np.array([1.0, 0, 0, 0]), "gripper_qpos": np.array([g / 2, -g / 2])}
    T, Q, bad = [0.0, 0.0, 1.125], [1.0, 0, 0, 0], []

    def ok(what, got, want):
        if got != want:
            bad.append(f"{what}：该是 {want}，得 {got}")
    for what, z, want in (("正好差一个抬高", 1.0, None), ("高一点点", up(1.0), RISE), ("低一点点", down(1.0), None)):
        r = First(x)
        r.start(at(z), T, Q)
        ok(f"{what}，要不要离开", r.stage, want)
        ok(f"{what}，核对那边", lt.choose(None, False, z, T[2], False, num, num)[3], want is not None)
        ok(f"{what}，重算那边", hand_trip(z0=z, T=T[2], numbers=(0.125, 0.015625, 0.0625, 0.0625, 3, 5))["left"], want is not None)
    for what, g, want in (("开口正好够", 0.0625, RISE), ("开口差一点点", down(0.0625), LET)):
        r = First(x)
        r.start(at(1.5, g), T, Q)
        ok(what, r.stage, want)
        ok(f"{what}，重算那边", "松手" in hand_trip(z0=1.5, T=T[2], grip=g, numbers=(0.125, 0.015625, 0.0625, 0.0625, 3, 5))["legs"], want == LET)
    for what, z, over, stuck in (("正好升到差 near 以内", 1.609375, True, False), ("差一点点到", down(1.609375), False, False)):      # 从 1.5 起，1.5 + 0.125 − 0.015625
        r = First(x)
        r.start(at(1.5), T, Q)
        ok(f"{what}，没退开没有", r.blocked(at(z)) is not None, stuck)
        r.update(at(z))
        ok(what, r.stage is None, over)
    for what, z, stuck in (("满步数，正好升够", 1.5625, None), ("满步数，差一点点", down(1.5625), down(1.5625) - 1.5)):
        r = First(x)
        r.start(at(1.5), T, Q)
        for _ in range(4):
            r.update(at(1.5))
        ok(what, r.blocked(at(z)), stuck)
        t = hand_trip(z0=1.5, T=T[2], path=[1.5] * 4 + [z], numbers=(0.125, 0.015625, 0.0625, 0.0625, 3, 5))
        ok(f"{what}，重算那边", t["lost"], stuck is not None)
    for what, z, past in (("正好抬完才取消的", 1.609375, True), ("差一点点抬完", down(1.609375), False)):
        r = First(x)
        r.start(at(1.5), T, Q)
        r.start(at(z), T, Q)
        ok(f"{what}，又来一句", (r.past, r.stage, r.from_z), (past, None if past else RISE, 1.5))
        ok(f"{what}，核对那边", lt.choose(1.5, False, z, T[2], False, num, num), (1.5, True, False, False, True) if past else (1.5, False, True, True, False))
    # 抬 6 厘米那支照 10 厘米触发；只松手那支开口够就和没有一样，不看升了多少
    half, let = Away_(up=0.125, to=0.0625, least=0.0625, near=0.015625, wide=0.0625, open_steps=3, steps=5), Away_(up=0.125, to=0.0, least=0.0625, near=0.015625, wide=0.0625, open_steps=3, steps=5)
    for what, a, z, again, want in (("half 正好差一个抬高", half, 1.0, None, None), ("half 高一点点", half, up(1.0), None, RISE), ("half 正好抬完", half, 1.5, 1.546875, None), ("half 差一点点抬完", half, 1.5, down(1.546875), RISE), ("open 开口够", let, 1.5, None, None), ("open 又来一句，已经高了", let, 1.5, 1.75, None)):
        r = First(a)
        r.start(at(z), T, Q)
        if again:
            r.start(at(again), T, Q)
        ok(what, r.stage, want)
    r = First(let)
    r.start(at(1.5, 0.03), T, Q)
    r.start(at(1.75, 0.03), T, Q)
    ok("open 又来一句，已经高了，开口还不够：再松一次", r.stage, LET)
    # 抬高 0：什么都不记
    r = First(Away_(up=0.0, to=0.125, least=0.0625, near=0.015625, wide=0.0625, open_steps=3, steps=5))
    r.start(at(1.5, 0.01), T, Q)
    r.passed()
    ok("抬高 0", (r.stage, r.from_z, r.past, r.took), (None, None, False, {}))
    return bad


def hand_trip(z0, T, grip=0.0625, path=(), numbers=None):
    """另写的重算，单看一次移位：从高 z0 起，之后每一步的高是 path，数一时换成 numbers。"""
    rc = recount()
    n = 40
    P = np.tile([0.5, 0.25, z0], (n + 1, 1))
    for i, z in enumerate(path):
        P[i + 1:, 2] = z
    up, near, enough, wide, let, long = numbers
    r = object.__new__(rc.Run)
    r.way, r.regions, r.say, r.wait, r.T, r.done = "leave", {TEXTS[1]: {"pos_mean": [0.0, 0.0, T], "rms_radius": 0.01, "quat_mean_xyzw": [1.0, 0, 0, 0]}}, ("把酒瓶放到柜顶", "放到炉子"), 0, n, [0, None]
    r.P, r.Q, r.wide = P, np.tile([1.0, 0, 0, 0], (n + 1, 1)), np.full(n + 1, grip)
    with mock.patch.multiple(rc, TRIGGER=up, NEAR=near, ENOUGH=enough, WIDE=wide, LET=let, LONG=long), mock.patch.dict(rc.RAISE, {"leave": up}):
        return r.trip(1)


def edges(how=lv):
    """→ [哪一种情形：哪里不对]。"""
    quiet()
    d, p, q = done_at()
    bad, z = [], float(p[2])

    def ok(what, cond, more=""):
        if not cond:
            bad.append(f"{what} {more}")

    def say(plan, regions=None, **kw):
        rec, mid = talk(plan, regions=regions, how=how, **kw)
        return rec, rec["meta"]["moves"], mid
    phases = lambda r, a, b: [k for k, was in zip(r["leave_phase"][a:b].tolist(), [None, *r["leave_phase"][a:b - 1].tolist()]) if k != was]
    aim = lambda r, a, b: float((r["state_eef_pos"][a:b, 2] + 0.05 * r["action_cmd"][a:b, 2]).max())      # 第 a + 1 到 b 步，命令要去的高度最高到哪；手有惯性，会冲过一点，不看手
    toward = lambda r, a, b, goal: all(np.allclose(r["action_cmd"][i], lt.RULES.pull(goal, q, -1.0, r["state_eef_pos"][i], r["state_eef_quat"][i]), rtol=0, atol=1e-12) for i in range(a, b))      # 第 a + 1 到 b 步都朝这个位姿走
    TOP = z + 0.10 + 1e-9
    side = lambda r, a, b, at: float(np.linalg.norm(r["state_eef_pos"][a:b + 1, :2] - r["state_eef_pos"][at, :2], axis=1).max())
    # 从头到尾一次：开口够，跳过松手；直着升，水平和朝向锁在开始那一刻；升够了才横着走
    r, m, _ = say({d: ["放到炉子"]})
    n = m[0]["leave"]
    ok("一次离开", len(m) == 1 and m[0]["left"] and m[0]["z0"] == z and m[0]["open"] == 0 and 5 < n < 30 and m[0]["rise"] >= 0.095 and phases(r, d, d + n + 1) == [2, 0], m)
    ok("水平位置锁在开始那一刻", side(r, d, d + n, d) < SOFT and toward(r, d, d + n, np.r_[p[:2], z + 0.10]))
    ok("爪一直张着", (r["action_cmd"][d:d + n, 6] == -1).all() and (r["phase"][d:d + n] == -1).all() and r["phase"][d + n] >= 0)
    e = next(v for v in r["meta"]["events"] if v["kind"] == "reposition")
    ok("报的事多两段几步、升了多少", list(e["info"]["phase_steps"]) == ["open", "leave", "lift", "move_xy", "lower", "rotate"] and e["info"]["phase_steps"]["leave"] == n and e["info"]["rise"] == m[0]["rise"] and e["info"]["steps"] == sum(e["info"]["phase_steps"].values()) == e["step"] - d, e["info"])
    f = next(s for s in range(e["step"], len(r["follow_who"])) if r["follow_who"][s] == nf.POLICY)
    ok("抬的步不算进这句的步数；策略发第一步，两样都清了", f == e["step"] and not r["leave_known"][f] and not r["leave_past"][f] and r["leave_past"][f - 1] and r["leave_known"][f - 1] and e["instr_step"] == 0)
    ok("走过了：离开的步都还没有，下一步起有", not r["leave_past"][d:d + n].any() and r["leave_past"][d + n])
    bad += [f"一次离开，核对那边推的：{y}" for y in derive(r, {d: ["放到炉子"]}, REGIONS, end=260)[:2]]
    # 爪子张得慢：先松 15 步
    r, m, _ = say({d: ["放到炉子"]}, world=Room(1, plain=True, slow=0.003))
    ok("先松手 15 步，再往上", m[0]["open"] == 15 and phases(r, d, d + 16 + m[0]["leave"]) == [1, 2, 0] and toward(r, d, d + 15, p) and toward(r, d + 15, d + 15 + m[0]["leave"], np.r_[p[:2], z + 0.10]), m)
    # 够不着：满 30 步，升够 5 厘米照样走；升不到就没退开
    for roof, lost in ((z + 0.07, False), (z + 0.04, True)):
        r, m, mid = say({d: ["放到炉子"], d + 80: ["放到盘子"]}, world=Room(1, plain=True), hook=lambda s, up, mid, w, roof=roof: setattr(w, "roof", roof if s >= d else None))
        ok(f"只升得到 {1000 * (roof - z):.0f} 毫米", m[0]["leave"] == 30 and abs(m[0]["rise"] - (roof - z)) < 1e-9 and told_at(r, "handback")[:1] == [d + 30] * lost and bool(told_at(r, "reposition")) != lost, (m, r["meta"]["events"][-2:]))
        if lost:
            h, c = next(v for v in r["meta"]["events"] if v["kind"] == "handback"), r["meta"]["start_checks"][-1]
            ok("没退开：当步停住、锁住，交还的是正要做的那句", h["instruction"] == STOVE and h["info"] == {"why": "not_clear", "rise": m[0]["rise"]} and mid.core.locked and r["meta"]["lock"] == h["info"] and (r["follow_who"][d + 30:] == nf.INSIDE).all() and not r["leave_past"].any(), h)
            ok("没退开：不算移完，什么都不多记", not c["repositioned"] and set(c) == {"instruction", "step", "dist", "threshold", "ang_deg", "outside", "repositioned"}, c)
            ok("没退开：停在交还那一步的位姿，爪张着", np.allclose(r["action_cmd"][d + 30:, 6], -1) and np.linalg.norm(r["state_eef_pos"][-1] - r["state_eef_pos"][d + 30]) < SOFT)
            ok("没退开以后又说一句：再交还一次，不动，回话是现成的那两句", told_at(r, "handback") == [d + 30, d + 80] and r["meta"]["events"][-1]["info"] == {**h["info"], "dropped": DISH} and [v["text"] for v in r["meta"]["told"]][-2:] == ["手没有退开。锁住了，只能重来", "锁住了，只能重来"], [v["text"] for v in r["meta"]["told"]])
            bad += [f"没退开，核对那边推的：{y}" for y in derive(cut(r, d + 60), {d: ["放到炉子"]}, REGIONS, end=d + 60)[:2]]
    # 离开到一半取消，又来一句：高度不叠，从现在的水平位置接着往上，步数重数
    r, m, _ = say({d: ["放到炉子"], d + 4: ["取消"], d + 30: ["放到炉子"]})
    s = d + 30
    ok("离开到一半取消，又来一句", [v["left"] for v in m] == [True, True] and m[1]["z0"] == z and m[0]["leave"] == 4 and z + 0.02 < r["state_eef_pos"][s, 2] < z + 0.09 and aim(r, d, s + m[1]["leave"]) <= TOP and m[1]["rise"] >= 0.095 and toward(r, s, s + m[1]["leave"], np.r_[r["state_eef_pos"][s, :2], z + 0.10]), m)
    ok("取消以后停着的步，两样都留着", r["leave_known"][d + 5:s].all() and not r["leave_past"][d + 5:s].any() and (r["leave_z0"][d:s] == z).all())
    # 换去起始区域更高的：老抬升就够，不再加
    tall = {**REGIONS, FIRE: region([HOME[0], HOME[1], z + 0.15])}
    r, m, _ = say({d: ["放到炉子"], d + 4: ["取消"], d + 30: ["打开炉子"]}, tall)
    ok("离开到一半，换去更高的：照旧", [v["left"] for v in m] == [True, False] and not r["leave_phase"][s:].any() and (up_ := int((r["phase"][s:] == 0).sum())) > 5 and toward(r, s, s + up_, [*r["state_eef_pos"][s, :2], z + 0.15]) and told_at(r, "reposition"), m)
    # 换去已经在区里的：不移位，策略直接走，两样清掉
    here = {**REGIONS, FIRE: region(p + [0, 0, 0.05], radius=0.1)}
    r, m, _ = say({d: ["放到炉子"], d + 4: ["取消"], d + 30: ["打开炉子"]}, here)
    ok("离开到一半，换去已经在区里的：策略直接走", len(m) == 1 and r["follow_who"][s] == nf.POLICY and not r["leave_known"][s] and r["leave_known"][s - 1], m)
    # 老抬升抬到一半，换去更低的：从现在的水平位置升到记下的高度加 10 厘米，不倒回去
    r, m, _ = say({d: ["打开炉子"], d + 4: ["取消"], d + 30: ["放到炉子"]}, tall)
    ok("老抬升抬到一半，换去更低的", [v["left"] for v in m] == [False, True] and m[1]["z0"] == z and r["phase"][d:d + 4].tolist() == [0] * 4 and toward(r, s, s + m[1]["leave"], np.r_[r["state_eef_pos"][s, :2], z + 0.10]) and m[1]["rise"] >= 0.095, m)
    # 老四段走到横着走、走到了，策略还没动，再换去更低的：不再抬、不倒回去
    r, m, _ = say({d: ["打开炉子"], d + 25: ["取消"], d + 50: ["放到炉子"]}, tall)
    ok("老四段横着走到一半，换去更低的：不再抬", r["phase"][d + 24] == 1 and [v["left"] for v in m] == [False, False] and not r["leave_phase"].any() and r["leave_past"][d + 25:d + 51].all(), m)
    e = told_at(say({d: ["打开炉子"]}, tall)[0], "reposition")[0]
    r, m, _ = say({d: ["打开炉子"], e: ["放到炉子"]}, tall)
    away = np.linalg.norm(r["state_eef_pos"][e:told_at(r, "reposition")[1] + 1, :2] - p[:2], axis=1)      # 离放下酒瓶的地方多远
    ok("老四段走到了，策略还没动，换去更低的：不再抬、不倒回去", told_at(r, "reposition")[0] == e and [v["left"] for v in m] == [False, False] and not r["leave_phase"].any() and away.min() > away[0] - 0.01 and away[0] > 0.3, (m, away.min(), away[0]))
    # 离开走完、正在横着走的时候直接改口：也不再抬
    r, m, _ = say({d: ["放到炉子"], d + n + 6: ["放到盘子"]})
    ok("离开以后横着走，改口：不再抬", [v["left"] for v in m] == [True, False] and r["phase"][d + n + 5] == 1 and r["leave_z0"][d + n + 6] == z, m)
    bad += [f"横着走改口，核对那边推的：{y}" for y in derive(r, {d: ["放到炉子"], d + n + 6: ["放到盘子"]}, REGIONS, end=260)[:2]]
    # 离开到一半直接改口、停着换：高度不叠
    for what, plan in (("直接改口", {d: ["放到炉子"], d + 4: ["放到盘子"]}), ("停着换", {d: ["放到炉子"], d + 4: ["停"], d + 40: ["换成放到盘子"]})):
        r, m, _ = say(plan)
        ok(f"离开到一半{what}", [v["left"] for v in m] == [True, True] and m[1]["z0"] == z and aim(r, d, m[1]["step"] + m[1]["leave"]) <= TOP and m[1]["rise"] >= 0.095 and told_at(r, "reposition"), m)
        if what == "直接改口":                                      # 手里没有碗的换，核对那台状态机没有写，正式的格子里也没有
            bad += [f"离开到一半{what}，核对那边推的：{y}" for y in derive(r, plan, REGIONS, end=260)[:2]]
    # 离开到一半喊停又继续：接着原来那一段，目标不变，步数接着数
    plan = {d: ["放到炉子"], d + 4: ["停"], d + 40: ["继续"]}
    r, m, _ = say(plan)
    ok("离开到一半喊停又继续", len(m) == 1 and int((r["leave_phase"] == 2).sum()) == m[0]["leave"] and not r["leave_phase"][d + 4:d + 40].any() and r["leave_phase"][d + 40] == 2 and toward(r, d + 40, d + 36 + m[0]["leave"], np.r_[p[:2], z + 0.10]), m)
    bad += [f"离开到一半喊停，核对那边推的：{y}" for y in derive(r, plan, REGIONS, end=260)[:2]]
    # 策略动过一步以后再说一句：重新算
    e = told_at(say({d: ["打开炉子"]})[0], "reposition")[0]
    r, m, _ = say({d: ["打开炉子"], e + 3: ["放到盘子"]}, {**REGIONS, DISH: region([0.0, 0.1, 1.10])})
    ok("策略动过以后再说一句：高度重新记，照样离开", [v["left"] for v in m] == [True, True] and m[1]["z0"] == float(r["state_eef_pos"][e + 3, 2]) != z, m)
    # 放碗退开以后不再抬，后一句的起始区域低也一样；没退开的不算走过
    low = {**REGIONS, FIRE: region([HOME[0], HOME[1], 0.95])}
    r, m, _ = say({120: ["打开炉子"]}, low, first="放到炉子", limit=330)
    c = told_at(r, "clear")[0]
    ok("放碗退开以后不再抬", [v["left"] for v in m] == [False] and m[0]["z0"] is None and r["leave_past"][c] and float(r["state_eef_pos"][c, 2]) + 0.10 > 0.95, m)
    r, m, mid = say({120: ["打开炉子"]}, low, first="放到炉子", limit=330, world=Room(1, plain=True, stuck=True))
    ok("放碗没退开的，不算走过", told_at(r, "handback") and not mid.core.repositioner.past and not r["leave_past"].any() and m == [], m)
    # 四段当步全跳过：当步报一次 reposition，下一步进策略
    above = {**REGIONS, FIRE: region(p + [0, 0, 0.098], q)}      # 差 2 毫米到 10 厘米：还是要离开；升完四段都算到了
    r, m, _ = say({d: ["打开炉子"]}, above)
    e = next(v for v in r["meta"]["events"] if v["kind"] == "reposition")
    ok("四段当步全跳过", m[0]["left"] and e["step"] == d + m[0]["leave"] and set(list(e["info"]["phase_steps"].values())[2:]) == {0} and r["follow_who"][e["step"]] == nf.POLICY and not (r["phase"] >= 0).any(), e["info"])
    bad += [f"四段当步全跳过，核对那边推的：{y}" for y in derive(r, {d: ["打开炉子"]}, above, end=260)[:2]]
    # 同一步里又停又说
    for what, words in (("先停后说", ["停", "放到盘子"]), ("先说后停", ["放到盘子", "停"])):
        r, m, _ = say({d: ["放到炉子"], d + 4: words, d + 40: ["继续"]})
        ok(f"同一步里{what}：那句不算，继续以后接着原来的", len(m) == 1 and int((r["leave_phase"] == 2).sum()) == m[0]["leave"] and told_at(r, "reposition") and r["meta"]["start_checks"][-1]["instruction"] == STOVE, m)
    # 只松手、抬 6 厘米
    r, m, _ = say({d: ["放到炉子"]}, way=LET_GO, world=Room(1, plain=True, slow=0.003))
    e = next(v for v in r["meta"]["events"] if v["kind"] == "reposition")
    ok("只松手", m[0]["open"] == 15 and m[0]["leave"] == 0 and m[0]["rise"] is None and e["info"]["rise"] is None and list(e["info"]["phase_steps"].values())[:2] == [15, 0] and r["phase"][d + 15] >= 0, m)
    r, m, _ = say({d: ["放到炉子"]}, way=LET_GO)
    r0, m0, _ = say({d: ["放到炉子"]}, way=NOW)
    ok("只松手，开口够：和现在一样", not m[0]["left"] and all(lt.same(r[k], r0[k]) for k in r if k not in ("meta", *lt.HELD_COLS)) and r["meta"]["events"] == r0["meta"]["events"] and m0[0]["z0"] is None)
    r, m, _ = say({d: ["放到炉子"]}, way=HALF)
    ok("抬 6 厘米", m[0]["left"] and 0.055 <= m[0]["rise"] < 0.065 and toward(r, d, d + m[0]["leave"], np.r_[p[:2], z + 0.06]), m)
    return bad


def cut(rec, s):
    """只留前 s 步，改成在那一步说完。"""
    out = {k: v if k == "meta" else v for k, v in rec.items()}
    m = dict(rec["meta"], events=[e for e in rec["meta"]["events"] if e["step"] <= s], commands=[c for c in rec["meta"]["commands"] if c["step"] <= s])
    T = len(rec["action_cmd"])
    for k, v in rec.items():
        if k != "meta" and hasattr(v, "shape") and v.ndim:
            out[k] = v[:s] if len(v) == T else v[:s + 1] if len(v) == T + 1 else v
    return dict(out, meta=dict(m, steps=s, finish="说完"))


# ======================================================================
# 检查三：随便乱说
# ======================================================================
WORDS = (*syn.WORDS, "打开上层抽屉", "把碗放进上层抽屉", "把酒瓶放到酒架", "把酒瓶放到柜顶", "打开炉子")
SAID = ("events", "commands", "told", "heard", "samples", "feeds", "layer", "start_checks", "lifts", "lock", "finish", "lines", "marks", "card_log", "issued")


def chatter(i):
    """抬高 0 的和原来的中间层，什么都一样；开着的，几条不变的规矩一步都没有违反 → (问题, 走到了哪些)。"""
    quiet()
    g = np.random.default_rng([74, i])
    plan = {}
    for s in sorted(g.choice(np.arange(3, 590), 14, replace=False).tolist()):
        plan[s] = [WORDS[g.integers(len(WORDS))]] + ([WORDS[g.integers(len(WORDS))]] if g.random() < 0.15 else [])
    first = WORDS[g.integers(8)] if i % 5 else "把酒瓶放到柜顶"
    world = lambda: Room(1, plain=True, slow=0.003 if i % 3 == 0 else None, cap={1: 0.07, 2: 0.035}.get(i % 7), stuck=i % 11 == 3)
    go = lambda way, old=False: talk(plan, way, first, world=world(), policy=Goer(eye=0.0), limit=620, seed=i, old=old)[0]
    a, b, c = go(NOW, True), go(NOW), go(LEAVE)
    bad = [f"第 {i} 局，抬高 0 和原来的不同：{k}" for k in a if k != "meta" and not (k in b and lt.same(a[k], b[k]))] + [f"第 {i} 局，抬高 0 和原来的不同：{k}" for k in SAID if a["meta"].get(k) != b["meta"].get(k)]
    bad += [f"第 {i} 局，抬高 0 却记了"] * bool(b["leave_phase"].any() or b["leave_known"].any() or b["leave_past"].any())
    bad += [f"第 {i} 局，{x}" for x in never(c)]
    e = Counter(v["kind"] for v in c["meta"]["events"])
    m = c["meta"]["moves"]
    again = sum(x["left"] and y["left"] and x["z0"] == y["z0"] for x, y in zip(m, m[1:]))
    return bad, Counter({f"听到 {k}": v for k, v in e.items()}) + Counter({"离开": sum(v["left"] for v in m), "没离开的移位": sum(not v["left"] for v in m), "离开到一半又来一句，接着往上": again, "松手": sum(v["open"] > 0 for v in m), "没退开": sum(v["rise"] is not None and v["rise"] < 0.05 for v in m)})


def never(r):
    """开着的时候，一步都不许有的 → 问题。"""
    who, ph, old, z0, known, past = r["follow_who"], r["leave_phase"], r["phase"], r["leave_z0"], r["leave_known"], r["leave_past"]
    P, C, bad, base = r["state_eef_pos"], r["action_cmd"], [], None
    begun, run = {x["step"] for x in r["meta"]["moves"]}, 0         # 又来一句的，步数重新数
    for i in range(len(who)):
        if who[i] == nf.POLICY:
            base = None
            bad += ["策略发的步上记号没有清"] * bool(known[i] or past[i] or ph[i])
            continue
        if known[i]:
            base = z0[i] if base is None else base
            bad += ["策略没动，记下的高度变了"] * bool(z0[i] != base)
        if ph[i]:
            bad += ["走过了还在离开"] * bool(past[i]) + ["没有记高度就离开"] * bool(not known[i]) + ["命令去的地方比记下的高度加 10 厘米还高"] * bool(P[i, 2] + 0.05 * C[i, 2] > z0[i] + 0.10 + 1e-9) + ["爪没张"] * bool(C[i, 6] != -1)
        if old[i] >= 1:
            bad += ["竖直那段没走过就横着走了"] * bool(not past[i])
    for i, (k, was) in enumerate(zip(ph.tolist(), [0, *ph.tolist()])):
        run = run + 1 if k and k == was and i not in begun else int(k > 0)
        bad += ["一段走得太久"] * (run > {0: 0, 1: 15, 2: 30}[k])
    return sorted(set(bad))


# ======================================================================
# 检查四：两份统计程序在三种边上的情形。状态是写死的一段片子，手往哪走不看命令；该数出什么，都是手算的
# ======================================================================
class Film(Room):
    """每一行的状态照 rows 给：z、x 手的高和水平（米），g 开口，q 关节 4，tilt 酒瓶歪几度，slide 酒瓶挪了几毫米；shelf、glass：手碰着上层抽屉、酒瓶的是哪几步；won：每一句的谓词从第几步起成立。"""

    def __init__(self, rows, shelf, glass, won):
        super().__init__(8, plain=True)
        self.film, self.shelf, self.glass, self.won_ = rows, shelf, glass, won

    def reset(self, init=None, seed=None, fixtures=None):
        super().reset(init, seed, fixtures)
        self.put(0)
        return self.state()

    def hold(self, n):
        return self.state()

    def put(self, i):
        x, z, g, q, tilt, slide = self.film[min(i, len(self.film) - 1)]
        self.p, self.v, self.wide, self.R, self.q4 = np.array([x, 0.0, z]), np.zeros(3), g, Rotation.from_quat([1.0, 0, 0, 0]), q
        self.at[BOTTLE] = np.array([0.0, 0.0, 1.13]) + [0.001 * slide, 0, 0]
        self.quat[BOTTLE] = Rotation.from_rotvec([np.radians(tilt), 0, 0]).as_quat()

    def flat(self):
        f = super().flat()
        f[4] = self.q4
        return f

    def step(self, cmd):
        super().step(cmd)
        self.put(self.t - self.t0)
        return self.state()

    def touch(self):
        s = self.t - self.t0
        for steps, body in ((self.shelf, "wooden_cabinet_1_cabinet_top"), (self.glass, f"{BOTTLE}_main")):
            if s in steps:
                self.touched.append((s - 1, *sorted((syn.BODIES.index("gripper0_leftfinger"), syn.BODIES.index(body)))))

    def check(self, goal):
        k = {"on": 0, "turnon": 1}.get(goal[0][0])
        return bool(k is not None and self.won_[k] and self.t - self.t0 >= self.won_[k] and (k or goal[0][2] == lt.RULES.TOP))

    try_check = check


class Still:
    """什么都不做的策略，爪张着。"""

    def predict_action(self, obs, generator=None):
        import torch
        torch.randn((8, 7), generator=generator)
        out = torch.zeros((8, 7))
        out[:, 6] = -1.0
        return {"action": out[None]}


def film(head, tail, end=None):
    """head：前 13 行（X[0]～X[12]）里最后两行，前面的都照 X[0]。tail：之后每一行。"""
    first = (0.0, 1.150, 0.03, -1.0, 0.0, 0.0)
    return [first] * 11 + head + tail + [end or tail[-1]] * 80


# 三种情形。酒瓶那句的谓词第 3 步起成立，第 12 步报完成，当步说“打开炉子”；它的起始区域在 (0.2, 0, 1.10)，朝向和手一样。每一行：手的 x、高、开口，关节 4，酒瓶歪几度，挪几毫米
FIRE_AT = {**REGIONS, FIRE: {"pos_mean": [0.2, 0.0, 1.10], "rms_radius": 0.01, "quat_mean_xyzw": [1.0, 0, 0, 0]}}
_open = [(0.003, 1.202, 0.08, -0.45, 0.0, 0.0)] * 7 + [(0.007, 1.202, 0.08, -0.45, 0.0, 0.0)] + [(0.004, 1.202, 0.08, -0.45, 5.0, 2.0)] * 7      # X[13]～X[27]：松手 15 步，第 20 步偏得最远
_rise = lambda x: [(x, 1.250, 0.08, -0.60, 6.0, 2.5), (x, 1.296, 0.08, -0.70, 8.0, 3.0)]      # 升 50、96 毫米，第二步就到了
_over = [(0.2, 1.296, 0.08, -0.80, 20.0, 10.0), (0.2, 1.100, 0.08, -0.90, 20.0, 10.0)]      # 横着走一步到，下降一步到，朝向本来就对
_climb = [(0.001 * min(i, 6), 1.200 + 0.001 * i, 0.08, -0.40, 0.1 * i, 0.0) for i in range(1, 30)] + [(0.005, 1.240, 0.08, -0.33, 4.0, 1.0)]      # X[13]～X[42]：一步 1 毫米，最后一步到 40 毫米
HAND_MADE = {                                                       # 哪一种: (片子, 手碰着上层抽屉的步, 手碰着酒瓶的步, {哪一项: 手算的})
    "报完成当步就说下一句": (film([(0.0, 1.180, 0.08, -0.90, 0.0, 0.0), (0.0, 1.200, 0.05, -0.50, 0.0, 0.0)], _open + _rise(0.004) + _over), {11, 12, 13, 15, 16, 20, 31, 32, 34}, {12, 13, 14, 28, 30, 33},
             {"leaves": [[0, "差 5 毫米以内", 15, 2, 96.0, 7.0, 4.0, -0.50, -0.70]], "hands": [[0, True, True, False, True, 3]], "parts": [[0, [[15, 2, 5.0, 2.0], [2, 1, 3.0, 1.0], None, [1, 1, 12.0, 7.0]]]], "steps": 61, "back": True, "lost": 0, "finish": "剧本走完"}),
    "开口够，一上来就抬": (film([(0.0, 1.180, 0.05, -0.90, 0.0, 0.0), (0.0, 1.200, 0.08, -0.50, 1.0, 0.5)], _rise(0.002) + _over), {13, 16, 17}, {12, 14, 16},
             {"leaves": [[0, "差 5 毫米以内", 0, 2, 96.0, 2.0, 2.0, -0.50, -0.70]], "hands": [[0, True, True, False, False, 2]], "parts": [[0, [None, [2, 1, 7.0, 2.5], None, [1, 0, 12.0, 7.0]]]], "steps": 46, "back": True, "lost": 0, "finish": "剧本走完"}),
    "没退开，当步交还": (film([(0.0, 1.180, 0.08, -0.90, 0.0, 0.0), (0.0, 1.200, 0.08, -0.50, 0.0, 0.0)], _climb), {12, 40, 42, 43}, {13, 42, 43},
             {"leaves": [[0, "没退开", 0, 30, 40.0, 6.0, 5.0, -0.50, -0.33]], "hands": [[0, True, True, True, True, 2]], "parts": [[0, [None, [30, 2, 4.0, 1.0], None, None]]], "steps": 42, "back": False, "lost": 1, "finish": "handback:not_clear"})}
MISREAD = {                                                         # 读错一步的几种，两份各照自己的写法改一处：都要露出来
    "开始的位姿读早一步": (("stats", 'float(rec["flat"][a, 4]), None if', 'float(rec["flat"][a - 1, 4]), None if'), ("recount", 'float(self.d["flat"][a, 4]), None if', 'float(self.d["flat"][a - 1, 4]), None if')),
    "离开以后读早一步": (("stats", 'float(rec["flat"][n, 4])])', 'float(rec["flat"][n - 1, 4])])'), ("recount", 'float(self.d["flat"][b, 4])])', 'float(self.d["flat"][b - 1, 4])])')),
    "碰着的步号当成从 1 数": (("stats", "return set((S[hit] + 1).tolist())", "return set(S[hit].tolist())"), ("recount", "out.add(s + 1)", "out.add(s)")),
    "最后一步没有算在内": (("stats", "for n in range(d + 1, e + 1))", "for n in range(d + 1, e))"), ("recount", "for s in range(a + 1, b + 1))\n        steps", "for s in range(a + 1, b))\n        steps")),
    "这一段的头读晚一步": (("stats", "*swung(rec, s[0] - 1, s[-1])]", "*swung(rec, s[0], s[-1])]"), ("recount", "*self.swing(b - 1, c)]", "*self.swing(b, c)]"))}


def reread(which, a=None, b=None):
    """一份统计程序，照文件现读；给了 a、b 就改那一处，原文只许有一处。"""
    file = lt.__file__ if which == "stats" else Path(recount().__file__)
    text = Path(file).read_text()
    if a is not None:
        if text.count(a) != 1:
            raise RuntimeError(f"要改的那句有 {text.count(a)} 处：{a[:60]}")
        text = text.replace(a, b)
    m = types.ModuleType(f"读法_{which}")
    m.__file__ = str(file)
    with mock.patch.dict(sys.modules, {m.__name__: m}):
        exec(compile(text, f"<{which}>", "exec"), m.__dict__)
    return m


@cache
def filmed(kind):
    rows, shelf, glass, _ = HAND_MADE[kind]
    x = line_of(ld.MAIN, "top_8", LEAVE, 600)
    rec = play(task_of(x), Film(rows, shelf, glass, (3, 3)), Still(), regions=FIRE_AT)
    return x, rec


def counted(kind, stats, rc):
    """→ (leave_stats 数的那一行, 另写的那份数的那一行)，都是 {哪一项: 值}。"""
    x, rec = filmed(kind)
    tale, bad = stats.story(rec, x, FIRE_AT, stats.rules())
    if bad:
        raise RuntimeError(bad)
    a = stats.arm(rec, x, tale)
    R = rc.Run({k: v for k, v in rec.items() if k != "meta"}, "top_8", LEAVE, FIRE_AT)
    return a, dict(zip(stats.KEYS, R.row()))


def near(x, y):
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(map(near, x, y))
    return abs(x - y) < 1e-6 if isinstance(x, float) or isinstance(y, float) and y is not None and x is not None else x == y


def by_hand():
    """→ [哪里不对]。三种情形两份都要和手算的一样；每种读错，两份都至少在一种情形里露出来。"""
    quiet()
    bad = []
    for kind, (*_, want) in HAND_MADE.items():
        d = audit(*filmed(kind), FIRE_AT)[1]
        bad += [f"{kind}：正式的核法 {sorted(set(d))[:3]}"] if d else []
        for who, got in zip(("stats", "recount"), counted(kind, lt, recount())):
            bad += [f"{kind}，{who}：{lt.KEY_SAY[k]} 该是 {v}，数成 {got[k]}" for k, v in want.items() if not near(got[k], v)]
    for what, pair in MISREAD.items():
        for i, (which, a, b) in enumerate(pair):
            mods = [lt, recount()]
            mods[i] = reread(which, a, b)
            seen = any(not near(counted(kind, *mods)[i][k], v) for kind, (*_, want) in HAND_MADE.items() for k, v in want.items())
            bad += [] if seen else [f"{what}，{which} 改了没有露出来"]
    return bad


# ======================================================================
# 故意弄错一：源码改一处再跑，记的和跑的一致，正式的核法（或者边上的情形）要抓得住
# ======================================================================
SOURCE = {"layer": "cerebel.runtime.leave", "flow": "cerebel.evaluation.leave_flow", "wire": "cerebel.evaluation.leave"}


def broken(*pairs):
    """pairs：(哪个文件, 原文, 换成)。→ 接线的模块，里面用的是改过的那几份。每处原文只许有一处。"""
    made = {}
    for key, name in SOURCE.items():
        text = Path(importlib.util.find_spec(name).origin).read_text()
        for file, a, b in pairs:
            if file == key:
                if text.count(a) != 1:
                    raise RuntimeError(f"要改的那句有 {text.count(a)} 处：{a[:60]}")
                text = text.replace(a, b)
        m = made[name] = types.ModuleType(name)
        m.__file__ = str(name)
        with mock.patch.dict(sys.modules, {**made}):                # 后面的模块用的是前面改过的那一份
            exec(compile(text, f"<改过的 {name}>", "exec"), m.__dict__)
    wire = made[SOURCE["wire"]]
    wire.layer_module = made[SOURCE["layer"]]
    return wire


def trial(z, how=lv):
    """z：(批, 格, 支, 编号, 世界另给什么)。→ ({抓住的是哪几条}, 问题)。"""
    batch, cell, way, e, world = z
    x = line_of(batch, cell, way, e)
    rec = play(task_of(x), Room(x["scene"], **{"plain": True, **world}), Goer(noise=0.02), how)
    rules_, bad, *_ = audit(x, rec)
    return rules_, bad


TOP, SLOW, LOW, MID = (ld.MAIN, "top_1", LEAVE, 600, {}), (ld.MAIN, "top_1", LEAVE, 600, {"slow": 0.003}), (ld.MAIN, "top_1", LEAVE, 600, {"cap": 0.035}), (ld.MAIN, "top_1", LEAVE, 600, {"cap": 0.07})
BOWL_FIRST, SHUT = (ld.CHECK, "wait_1", LEAVE, 0, {}), (ld.MAIN, "top_1", NOW, 600, {})
EDGE = "边上的情形"
_past = ("layer", "        if self.phase > 0:\n            self.passed()\n", ""), ("layer", "        self.passed()\n        return not self._four(state)", "        return not self._four(state)")      # 走过了从来不记
MUTANTS = {
    "该抬没抬": ([("layer", "if self.from_z + x.up > target_pos[2]:", "if False:")], TOP, "离开"),
    "不该抬抬了": ([("layer", "if self.from_z + x.up > target_pos[2]:", "if self.from_z + x.up > target_pos[2] - 0.3:")], (ld.MAIN, "rack_1", LEAVE, 600, {}), "离开"),
    "放得低的也抬了：高度差漏了抬高": ([("layer", "if self.from_z + x.up > target_pos[2]:", "if True:")], (ld.MAIN, "rack_1", LEAVE, 600, {}), "离开"),
    "抬了两次": ([*_past], edges, EDGE),
    "半路又加 10 厘米": ([("layer", "if self.from_z is None:", "if True:")], edges, EDGE),
    "按此刻的高度越加越高": ([("layer", "return np.r_[p[:2], self.from_z + self.away.to if self.stage == RISE else p[2]], q", "return np.r_[p[:2], p[2] + self.away.to if self.stage == RISE else p[2]], q")], edges, EDGE),
    "倒回放下东西的地方": ([*_past, ("layer", "self.still = state[\"eef_pos\"].copy(), state[\"eef_quat\"].copy()", "self.still = getattr(self, 'still', None) or (state[\"eef_pos\"].copy(), state[\"eef_quat\"].copy())")], edges, EDGE),
    "水平没锁：一边升一边往目标走": ([("layer", "return np.r_[p[:2], self.from_z + self.away.to if", "return np.r_[np.asarray(self.goal[0], float)[:2] if self.stage == RISE else p[:2], self.from_z + self.away.to if")], TOP, "停住、移位的命令"),
    "朝向没锁": ([("layer", "else p[2]], q\n", "else p[2]], np.asarray(self.goal[1], float)\n")], TOP, "停住、移位的命令"),
    "爪没张": ([("layer", "return self.repositioner.action(self.state)", "return type(c := self.repositioner.action(self.state))(dpos=c.dpos, drot=c.drot, gripper=0.0)")], SLOW, "停住、移位的命令"),
    "没到 5 厘米照样走": ([("layer", "return up if over and up < self.away.least else None", "return None"), ("layer", "        if up < self.away.least:\n            raise", "        if False:\n            raise")], LOW, "离开"),
    "没退开却记成走过了": ([("layer", "        self.took[RISE] += 1\n        self.stage = None", "        self.took[RISE] += 1\n        self.stage, self.past = None, True")], edges, EDGE),
    "没退开却写成移完了": ([("layer", "        self.repositioning = self.picking = False\n", "        self.repositioning = self.picking = False\n        self.start_checks[-1]['repositioned'] = True\n")], LOW, "报的事"),
    "没退开报成移位做完": ([("layer", "return self._event(\"handback\", **self.lock)", "return self._event(\"reposition\", **self.lock)")], LOW, "收尾"),
    "没退开没有锁住": ([("layer", "self.locked, self.lock = True, {\"why\": \"not_clear\", \"rise\": rise}", "self.lock = {\"why\": \"not_clear\", \"rise\": rise}")], LOW, "报的事"),
    "松手少走一步": ([("flow", "open_steps=15", "open_steps=14")], SLOW, "离开"),
    "开口 6 厘米就不松手": ([("flow", "wide=0.07", "wide=0.06")], (ld.MAIN, "top_1", LEAVE, 600, {"slow": 0.0045}), "离开"),
    "往上少走一步": ([("flow", "steps=30)", "steps=29)")], MID, "离开"),
    "差 1 厘米就算到了": ([("flow", "near=0.005", "near=0.01")], TOP, "离开"),
    "抬了 11 厘米": ([("flow", "to=0.10,", "to=0.11,"), ("flow", "away.to <= away.up", "away.to")], TOP, "停住、移位的命令"),
    "记号没清": ([("layer", "                self.repositioner.forget()                          # 策略要发这一步\n", "                pass\n")], (ld.MAIN, "drawer_8", LEAVE, 600, {}), "离开"),
    "放碗以后没有记成走过了": ([("layer", "            self.repositioner.passed()\n        return super()._lifted()", "            pass\n        return super()._lifted()")], BOWL_FIRST, "离开"),
    "放碗以后又抬了一次": ([("layer", "            self.repositioner.passed()\n        return super()._lifted()", "            pass\n        return super()._lifted()")], edges, EDGE),
    "放碗没升够也算走过了": ([("layer", " and float(self.state[\"eef_pos\"][2]) - self.lifts[-1][\"z\"] >= x.least", "")], edges, EDGE),
    "抬的步数算进了这句": ([("layer", "        rep = self.repositioner\n", "        rep = self.repositioner\n        self.instr_step += rep.stage is not None\n")], TOP, "报的事"),
    "抬高 0 时没关掉": ([("layer", "if x.up > 0 and not self.past:", "if not self.past:"), ("layer", "self.past = self.away.up > 0", "self.past = True"), ("layer", "if self.from_z + x.up > target_pos[2]:", "if self.from_z + 0.1 > target_pos[2]:")], SHUT, "离开"),
    "升多少从此刻量，不从记下的高": ([("layer", "up = float(state[\"eef_pos\"][2]) - self.from_z", "up = float(state[\"eef_pos\"][2]) - float(self.still[0][2])")], edges, EDGE),
    "离开走完，四段还照开始那一刻的高": ([("layer", "        go = super().start(state, *self.goal)\n", "        go = super().start(state, *self.goal)\n        if self.took:\n            self.hold_z = max(self.still[0][2], self.goal[0][2])\n")], TOP, "停住、移位的命令"),
    "报的事没写升多少": ([("layer", "self.start_checks[-1][\"rise\"] = ev.info[\"rise\"] = rep.rise", "pass")], TOP, "报的事"),
    "没离开的也添两个 0": ([("layer", "self.goal, self.stage, self.took, self.rise = (target_pos, target_quat), None, {}, None", "self.goal, self.stage, self.took, self.rise = (target_pos, target_quat), None, {LET: 0, RISE: 0}, None")], BOWL_FIRST, "报的事"),
    "只松手的还去抬": ([("layer", "            if self.away.to:\n                self.stage = RISE\n                return False\n", "            self.stage = RISE\n            return False\n")], (ld.MAIN, "top_1", LET_GO, 600, {"slow": 0.003}), "离开"),
    "等着的那格少等一步": ([("wire", "self.cue += getattr(self.cell, \"pause\", 0)", "self.cue += max(getattr(self.cell, 'pause', 0) - 1, 0)")], (ld.MAIN, "pause_1", LEAVE, 600, {}), "谁发的"),
    "平移 0 的漏了一样": ([("wire", "ld.LOOSE[t[\"instr\"]]", "ld.LOOSE[t[\"instr\"]][1:]")], TOP, "摆场景"),
    "松手、往上记反了": ([("wire", "STAGE = {None: 0, LET: 1, RISE: 2}", "STAGE = {None: 0, LET: 2, RISE: 1}")], SLOW, "离开"),
    "旧的那一列没有记 −1": ([("wire", "\"hold\": 0, \"phase\": -1,", "\"hold\": 0, \"phase\": 0,")], TOP, "手和停住"),
    "z0 记成了此刻的高": ([("wire", "leave_z0=np.float64(r.from_z or 0.0)", "leave_z0=np.float64(r.from_z and inner.state[\"eef_pos\"][2] or 0.0)")], TOP, "离开"),
    "上层抽屉的谓词记错了列": ([("wire", "(ld.DRAWER, ld.IN_DRAWER, ld.RACK)", "(ld.IN_DRAWER, ld.DRAWER, ld.RACK)")], (ld.MAIN, "drawer_8", LEAVE, 600, {}), "收尾"),
}


def special():
    """要另外摆的几种 → [(名称, 抓住没有)]。"""
    quiet()
    out = []
    how = broken(("flow", "HALF: replace(AWAY, to=0.06)", "HALF: replace(AWAY, up=0.06, to=0.06)"))
    d, p, _ = done_at()
    near_ = {**REGIONS, STOVE: region([HOME[0], HOME[1], float(p[2]) + 0.08])}      # 手加 6 厘米不到、加 10 厘米超过
    a, b = (talk({d: ["放到炉子"]}, way=HALF, regions=near_, how=h)[0]["meta"]["moves"][0]["left"] for h in (lv, how))
    out.append(("抬 6 厘米那支照 6 厘米触发", a and not b))
    how = broken(("layer", "        super().reset(state, seed)\n        self.repositioner.forget()", "        super().reset(state, seed)"))
    left = []
    for h in (lv, how):                                             # 上一轮停在离开的半路，同一个中间层再来一轮，手从低处开始
        rec, mid = talk({d: ["放到炉子"], d + 4: ["取消"]}, how=h, limit=d + 20)
        mid.core.reset(mid.core.state, 0)
        left.append(mid.core.repositioner.from_z)
    out.append(("新的一轮没有清", left[0] is None and left[1] is not None))
    x = line_of(ld.MAIN, "top_8", LEAVE, 600)
    kind = "报完成当步就说下一句"
    rows, shelf, glass, _ = HAND_MADE[kind]
    how = broken(("wire", "far=max(x[\"far\"] or 0.0, off)", "far=off"))
    rec = play(task_of(x), Film(rows, shelf, glass, (3, 3)), Still(), how, FIRE_AT)
    out.append(("偏多少只记最后一步的", "离开" in audit(x, rec, FIRE_AT)[0]))
    how = broken(("wire", "            self._mark(ev)\n        return ev", "            pass\n        return ev"))
    marks = [play(task_of(line_of(*LOW[:4])), Room(1, plain=True, cap=0.035), Goer(noise=0.02), h)["meta"]["marks"][-1]["kind"] for h in (lv, how)]
    out.append(("没退开交还的那件没有记", marks[0] == "handback" != marks[1]))
    return out


def mutants(name):
    """→ (抓住没有, 哪几条抓住的)。没有改过的同一局要一条都不抓；跑到报错的不算抓住。"""
    quiet()
    pairs, z, rule = MUTANTS[name]
    base = z() if callable(z) else trial(z)[1]
    if base:
        return False, [f"没改过的就有问题：{base[:2]}"]
    how = broken(*pairs)
    try:
        if callable(z):
            return bool(z(how)), [rule]
        rules_, bad = trial(z, how)
    except Exception as e:
        return False, [f"跑到报错：{type(e).__name__} {str(e)[:80]}"]
    return bool(bad) and rule in rules_, sorted(rules_)


# ======================================================================
# 故意弄错二：记录被改了
# ======================================================================
nudge, meta, up = syn.nudge, syn.meta, syn.up
NAN = lambda v: np.nan
at = lambda key, value, n=1: lambda r: int(np.flatnonzero(r[key] == value)[n])      # 这一列等于某个数的第几个，在第几行


def put(key, where, col=(), how=up):
    """where(rec) 那一行，某一列改一下。"""
    def g(r):
        i = where(r) if col == () else (where(r), col)
        r[key][i] = how(r[key][i])
    return g


def move(**kw):
    """第一次移位那一行，记下来的某一项改掉。"""
    return meta(lambda m: m["moves"][0].update({k: v(m["moves"][0][k]) if callable(v) else v for k, v in kw.items()}))


GONE, UP_, OUT, OLD_UP = at("leave_phase", 1), at("leave_phase", 2), at("phase", 1), at("follow_who", nf.POLICY, 3)
A_, B_, C_, L_ = (ld.MAIN, "top_1", LEAVE), (ld.CHECK, "swap_9", LEAVE), (ld.MAIN, "top_1", NOW), (ld.MAIN, "drawer_8", LEAVE)
DATA_FAULTS = {
    "松手的命令差末位": (A_, put("action_cmd", GONE, 2), "停住、移位的命令"),
    "往上的命令差末位": (A_, put("action_cmd", UP_, 2), "停住、移位的命令"),
    "横着走的命令差末位": (A_, put("action_cmd", OUT, 0), "停住、移位的命令"),
    "停满的命令差末位": (B_, put("action_cmd", at("follow_who", nf.REST), 2), "停住、移位的命令"),
    "停住的命令差末位": (B_, put("action_cmd", at("follow_who", nf.OUTSIDE), 1), "停住、移位的命令"),
    "策略发的命令差末位": (A_, put("action_cmd", OLD_UP, 0), "实发的"),
    "在哪一段：松手记成往上": (A_, put("leave_phase", GONE, (), lambda v: 2), "离开"),
    "在哪一段：往上的最后一步没有记": (A_, put("leave_phase", lambda r: int(np.flatnonzero(r["leave_phase"] == 2)[-1]), (), lambda v: 0), "离开"),
    "z0 差末位": (A_, put("leave_z0", UP_), "离开"),
    "有没有 z0 记反": (A_, put("leave_known", UP_, (), lambda v: False), "离开"),
    "走过了早记一步": (A_, put("leave_past", lambda r: int(np.flatnonzero(r["leave_past"])[0]) - 1, (), lambda v: True), "离开"),
    "走过了没有清": (A_, put("leave_past", OLD_UP, (), lambda v: True), "离开"),
    "关着的那支记了 z0": (C_, put("leave_z0", OUT, (), lambda v: 1.2), "离开"),
    "旧的相，松手的步没有记 −1": (A_, put("phase", GONE, (), lambda v: 0), "手和停住"),
    "移位那一行：离开记成没离开": (A_, move(left=False), "离开"),
    "移位那一行：z0 差末位": (A_, move(z0=lambda v: float(up(v))), "离开"),
    "移位那一行：开口差末位": (A_, move(grip=lambda v: float(up(v))), "离开"),
    "移位那一行：松手少记一步": (A_, move(open=lambda v: v - 1), "离开"),
    "移位那一行：升多少差末位": (A_, move(rise=lambda v: float(up(v))), "离开"),
    "移位那一行：最远偏多少差末位": (A_, move(far=lambda v: float(up(v))), "离开"),
    "移位那一行：少了一次": (A_, meta(lambda m: m["moves"].pop()), "离开"),
    "报的事里两段几步记错": (A_, meta(lambda m: next(e for e in m["events"] if e["kind"] == "reposition")["info"]["phase_steps"].update(open=14)), "报的事"),
    "报的事里没有升多少": (A_, meta(lambda m: next(e for e in m["events"] if e["kind"] == "reposition")["info"].pop("rise")), "报的事"),
    "start_checks 里没有两段": (A_, meta(lambda m: m["start_checks"][-1]["phase_steps"].pop("leave")), "报的事"),
    "没离开的多了两段": (B_, meta(lambda m: m["start_checks"][-1]["phase_steps"].update(open=0, leave=0)), "报的事"),
    "说下一句晚了一步": (A_, meta(lambda m: m["commands"][1].update(step=m["commands"][1]["step"] + 1)), "报的事"),
    "回的话变了": (A_, meta(lambda m: m["told"][1].update(text="好")), "回的话"),
    "谁发的记错一步": (A_, put("follow_who", UP_, (), lambda v: nf.INSIDE), "谁发的"),
    "采样那一列错了一步": (A_, put("sampled", OLD_UP, (), lambda v: not v), "谁发的"),
    "策略发的步混进一个空值": (A_, put("action_policy", OLD_UP, 3, NAN), "空值"),
    "往上的那一行少一格空值": (A_, put("action_policy", UP_, 5, lambda v: 0.0), "空值"),
    "实发的命令里有空值": (A_, put("action_cmd", UP_, 1, NAN), "空值"),
    "状态里有坏数": (A_, nudge("state_site_pos", (50, 6, 0), NAN), "空值"),
    "控制器的点差 2e-9 毫米": (A_, nudge("follow_point", (7, 1), lambda v: v + 2e-12), "控制器的点"),
    "策略原来的有一步超过 1": (A_, put("follow_raw", OLD_UP, 4, lambda v: np.float32(1.01)), "策略原来的超过 ±1"),
    "喂的手差末位": (A_, nudge("follow_hand", (4, 1, 0)), "喂的五样"),
    "采样时的历史变了": (A_, meta(lambda m: m["samples"][4].update(hist="x")), "真的历史、当前状态"),
    "后一句的随机流不是这个种子的": (A_, meta(lambda m: m["samples"][-1].update(noise=m["samples"][-2]["noise"])), "随机流"),
    "平移 0 的记成了别的": (A_, meta(lambda m: m["placed"].update(beside={})), "摆场景"),
    "最后一句做完那一步记错": (A_, meta(lambda m: m.update(ended=m["ended"] + 1)), "停和滑"),
    "怎么结束的记错": (A_, meta(lambda m: m.update(finish="退出")), "收尾"),
    "上层抽屉的谓词从来没有成立": (L_, lambda r: r["leave_pred"].__setitem__((slice(None), 0), False), "收尾"),
    "少了一列": (A_, lambda r: r.pop("leave_past"), "长度"),
    "按步的列少一行": (A_, lambda r: r.__setitem__("leave_phase", r["leave_phase"][:-1]), "长度"),
}


@cache
def sound_one(batch, cell, way):
    x = line_of(batch, cell, way, 600 if batch == ld.MAIN else 0)
    return x, play(task_of(x), Room(x["scene"], plain=True, slow=0.003), Goer(noise=0.02))


def data_fault(name):
    quiet()
    key, change, rule = DATA_FAULTS[name]
    x, rec = sound_one(*key)
    if audit(x, syn.copied(rec))[1]:
        return False, ["没改过的就有问题"]
    r = syn.copied(rec)
    change(r)
    try:
        rules_, *_ = audit(x, r)
    except Exception as e:
        return False, [f"跑到报错：{type(e).__name__} {str(e)[:80]}"]
    return rule in rules_, sorted(rules_)


def pair_faults(_=None):
    """和旧记录比的、两支之间比的：没改过的都过，改一处都抓得住。→ [(名称, 对不对)]。"""
    quiet()
    num, out = lt.rules(), []
    x = line_of(ld.CHECK, "wait_1", LEAVE, 0)
    t = task_of(x)
    rec, old = play(t), play_old(t)

    def whole(change, side=0):
        a, b = syn.copied(rec), syn.copied(old)
        change((a, b)[side])
        return bool(lt.as_old(a, b))
    keep = lambda r: None
    out += [("不该动的，没改过的过", not whole(keep))]
    out += [(f"不该动的，{n}", whole(g, s)) for n, g, s in (("状态差末位", nudge("state_eef_quat", (3, 1)), 0), ("旧记录变了", nudge("flat", (3, 4)), 1), ("空值的行少一格", lambda r: r["action_policy"].__setitem__((int(np.flatnonzero(r["follow_who"])[0]), 2), 0), 0), ("少了一列", lambda r: r.pop("phase"), 0), ("旧记录也少了要比的列", lambda r: r.pop("sampled"), 1),
                                                       ("碰着什么少一行", lambda r: r.__setitem__("follow_cap_contact_step", r["follow_cap_contact_step"][:-1]), 0), ("回的话变了", meta(lambda m: m["told"][0].update(text="好")), 0), ("移位多记了两个 0", meta(lambda m: m["start_checks"][-1]["phase_steps"].update(open=0)), 0))]
    y = line_of(ld.CHECK, "chain_2_1", LEAVE, 0)
    new, was = play(task_of(y), Room(1, plain=True, slow=0.003), Goer()), play_old(task_of(y), Room(1, plain=True, slow=0.003), Goer())
    s = lt.story(was, dict(y, way=NOW), REGIONS, num)[0].first

    def front(change, side=0, s=s):
        a, b = syn.copied(new), syn.copied(was)
        change((a, b)[side])
        return bool(lt.front(a, b, s, "前段"))
    out += [("该动的，到移位以前没改过的过", s is not None and not front(keep) and not lt.should_differ(new, was, s)), ("该动的，X[s] 差末位", front(nudge("state_eef_pos", (s, 0)))), ("该动的，X[s + 1] 不同不算", not front(nudge("state_eef_pos", (s + 1, 0)))), ("该动的，第 s 步的命令差末位", front(nudge("action_cmd", (s - 1, 0)))), ("该动的，那一步其实没有不同", bool(lt.should_differ(was, was, s))),
            ("该动的，到移位以前碰着的不同", front(lambda r: r["contact_mask"].__setitem__((s - 1, 0), r["contact_mask"][s - 1, 0] ^ 1))), ("该动的，多比一步就不同", front(keep, s=s + 2))]
    R = {w: play(task_of(line_of(ld.MAIN, "top_1", w, 600)), Room(1, plain=True, slow=0.003), Goer()) for w in (NOW, LEAVE, LET_GO, HALF)}
    R["开口够"] = play(task_of(line_of(ld.MAIN, "top_1", LET_GO, 600)), Room(1, plain=True), Goer())
    R["开口够，现在"] = play(task_of(line_of(ld.MAIN, "top_1", NOW, 600)), Room(1, plain=True), Goer())
    X = {w: lt.story(r, line_of(ld.MAIN, "top_1", r["meta"]["way"], 600), REGIONS, num)[0] for w, r in R.items()}

    def pair(w, change=keep, base=NOW, side=1):
        a, b = syn.copied(R[base]), syn.copied(R[w])
        change((a, b)[side])
        return lt.twins(a, b, X[base], X[w])
    s = X[NOW].first
    out += [(f"两支之间，没改过的过：{w}", pair(w)[0] == [] and pair(w)[1:] == (s, False)) for w in (LEAVE, LET_GO, HALF)] + [("两支之间，只松手、开口够的整局相同", pair("开口够", base="开口够，现在")[0] == [] and pair("开口够", base="开口够，现在")[2] is True)]
    out += [(f"两支之间，{n}", bool(pair(LEAVE, g)[0])) for n, g in (("开局差末位", nudge("state_obj_pos", (0, 2, 1))), ("X[s] 差末位", nudge("state_obj_quat", (s, 1, 0))), ("第 s 步的命令差末位", nudge("action_cmd", (s - 1, 3))), ("种子不同", meta(lambda m: m.update(seed=1))), ("到移位以前报的事不同", meta(lambda m: m["events"].pop(0))))]
    out += [("两支之间，X[s + 1] 不同不算", not pair(LEAVE, nudge("state_eef_pos", (s + 1, 0)))[0]), ("两支之间，开口够的后半段差末位", bool(pair("开口够", nudge("state_eef_pos", (-1, 0)), "开口够，现在")[0])), ("两支之间，开口够的步数记错", bool(pair("开口够", meta(lambda m: m["moves"][0].update(open=1)), "开口够，现在")[0]))]
    return out


# ======================================================================
# 合起来
# ======================================================================
IDS = 40


def items(n_jobs=14, ids=IDS, talks=600):
    """→ [(名称, 过没过, 说明)]。"""
    from multiprocessing import Pool
    total = lambda R: sum((r for r in R), Counter())
    with Pool(n_jobs) as pool:
        A = pool.map_async(clean, range(ids), chunksize=1)
        E, X, H, S, P_ = (pool.apply_async(f) for f in (edges, exact, by_hand, special, pair_faults))
        C = pool.map_async(chatter, range(talks), chunksize=2)
        M, D = pool.map_async(mutants, MUTANTS, chunksize=1), pool.map_async(data_fault, DATA_FAULTS, chunksize=1)
        A, C, M, D, E, X, H, S, P_ = (v.get() for v in (A, C, M, D, E, X, H, S, P_))
    flat = lambda R: [y for x in R for y in x]
    a, went = flat(x for x, _ in A), total(x for _, x in A)
    need = [*(f"leave：{k}" for k in lt.KINDS), "half：差 5 毫米以内", "open：None", "先松手", "跳过松手", "离开过两次", "后一句本来就在区里", "手碰着上层抽屉，报完成那一步", "手新碰上层抽屉", "松手，碰着酒瓶", "往上，碰着酒瓶", "横着走，碰着酒瓶", "leave 整局相同", "open 整局相同", "leave 到移位分开", "half 到移位分开", "收尾：剧本走完", "收尾：handback:timeout", "收尾：handback:not_clear", "甲：该动的，到移位以前和旧的相同",
            *(f"甲：{c} {w} 整局和旧的相同" for c, ws in ld.WAYS[ld.CHECK].items() for w in ws), "两份程序逐局相同"]
    c, heard_ = flat(x for x, _ in C), total(x for _, x in C)
    lack = [w for w in need if not went[w]] + [w for w in ("听到 refused", "听到 paused", "听到 unpaused", "听到 cancelled", "听到 handback", "听到 clear", "离开", "松手", "没退开", "离开到一半又来一句，接着往上") if not heard_[w]]
    miss = lambda T, R: [k for k, (ok, _) in zip(T, R) if not ok]
    told = lambda T, R: "；".join(f"{k} → {' + '.join(map(str, r))}" for k, (_, r) in zip(T, R))
    return [("乙六格各支、甲五格，照正式的核法核；和旧接线造的旧记录比，两支之间比，两份统计程序逐局比", not a and not lack, f"{ids} 个编号；问题 {a[:3] or 0}；没走到的 {lack or '没有'}；走到了：{dict(went)}"),
            ("随便乱说：抬高 0 和原来的中间层逐字节相同；开着的，不重复离开、不叠着抬、没往上不横着走", not c, f"{talks} 局；问题 {c[:3] or 0}；{dict(heard_)}"),
            ("“正好”的边，用能精确表示的数：移位器、核对那边、另写的重算，三份都对", not X, f"不对的 {X[:4] or 0}"),
            ("边上的情形，该怎样都是手算的：取消、改口、停、继续、换去高的低的、已经在区里、四段全跳过、没退开", not E, f"不对的 {E[:4] or 0}"),
            ("取值时刻：三种边上的情形，两份统计程序都和手算的一样；读错一步的，两份都露得出来", not H, f"{len(HAND_MADE)} 种情形、{len(MISREAD)} 种读错 × 两份；不对的 {H[:4] or 0}"),
            ("故意弄错一：源码改一处再跑，该抓的那一条都抓住", not miss(MUTANTS, M) and all(ok for _, ok in S), f"{len(MUTANTS) + len(S)} 种，没抓住的 {miss(MUTANTS, M) + [k for k, ok in S if not ok] or 0}。{told(MUTANTS, M)}；{'；'.join(k for k, _ in S)} → 另外摆的"),
            ("故意弄错二：记录被改了，该抓的那一条都抓住", not miss(DATA_FAULTS, D), f"{len(DATA_FAULTS)} 种，没抓住的 {miss(DATA_FAULTS, D) or 0}。{told(DATA_FAULTS, D)}"),
            ("和旧记录比的、两支之间比的：没改过的都过，改一处都抓得住", all(ok for _, ok in P_), f"{len(P_)} 种，不对的 {[k for k, ok in P_ if not ok] or 0}")]


def main():
    res = items()
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in res))
    if not all(ok for _, ok, _ in res):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
