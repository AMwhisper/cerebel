"""看一眼肘（T）的合成检查和假记录（设计见 docs/gen2/elbow.md 第 7 节第 8、9 条和登记），不开仿真。

    python -m cerebel.evaluation.elbow_synth
真的 runtime/glance.py、slack.py、装配、传话、执行器、移位器、运行循环、逐步记录；场景和策略是假的。旧记录由 S 的接线（leave_synth.play）现造。
Limb    S 的假世界（leave_synth.Room）加一条会翻的肘：放下东西以后越往上抬，余量越变；抬到 9 厘米以上变得快，里外两头都会翻；翻到外侧的，手横着走不动
检查    clean 六格各四支、甲那几批，照正式的核法核，几支之间、和旧记录、岔口表、两份统计程序都比；exact 正好的边；edges 规矩边上的情形，该怎样都是手算的；chatter 随便乱说 600 局；by_hand 两份统计程序在五种边上的情形，和手算的比；proposals 提议哪一支的各种组合
弄错    MUTANTS 把源码改一处再跑，记的和跑的一致；DATA_FAULTS 是记录被改了；pair_faults 是和旧记录比、几支之间比的。每种写明该由哪一条抓住，跑到报错的不算
"""
import importlib.util
import sys
import types
from collections import Counter
from functools import cache
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.config import Config
from cerebel.evaluation import elbow as eb
from cerebel.evaluation import elbow_design as ed
from cerebel.evaluation import elbow_stats as et
from cerebel.evaluation import inflow as nf
from cerebel.evaluation import inflow_synth as syn
from cerebel.evaluation import leave as lv
from cerebel.evaluation import leave_design as ld
from cerebel.evaluation import leave_synth as ss
from cerebel.evaluation.entry import Wide
from cerebel.evaluation.entry_rig import Waiting, assemble, drive
from cerebel.evaluation.leave_synth import FIRE, GOAL_OF, GOALS, HOME, STOVE, region
from cerebel.runtime.leave import RISE

NOW, LEAVE, EARLY, LOOK, BLIND = et.NOW, et.LEAVE, et.EARLY, et.LOOK, et.BLIND
FAR, JOINT = -0.467, "robot0_joint4"
REGIONS = {**ss.REGIONS, FIRE: dict(ss.REGIONS[FIRE], pos_mean=[*ss.REGIONS[FIRE]["pos_mean"][:2], 1.155])}      # 打开炉子的起始区域放低一点：放碗进抽屉以后也要离开，而且升够 8 厘米时还比它低，早走以后要先抬


# ======================================================================
# 假世界
# ======================================================================
class Joint(syn.Body):
    """scene.physics 多一样：按名字读关节。"""
    data = property(lambda self: types.SimpleNamespace(get_joint_qpos=lambda name: {JOINT: self.w.q4}[name]))


class Jointed:
    """加在 S 的假世界上：关节 4 放进展平状态的第 4 列，也能按名字读到。"""
    q4 = 0.0

    def reset(self, init=None, seed=None, fixtures=None):
        state = super().reset(init, seed, fixtures)
        self.body = Joint(self)
        return state

    def flat(self):
        f = super().flat()
        f[4] = self.q4
        return f


class Limb(Jointed, ss.Room):
    """bend0：放下东西时肘的余量，正的在里侧，越抬越小；负的在外侧，越抬越大；给一串就是每放下一次换一个。leap：往上抬到一半忽然跳一截。dial(世界) → 余量：另外给，不照这里的规矩。jam：翻到外侧横着走不动。"""
    bend0, leap, dial, jam, fine = 1.2, False, None, True, None

    def reset(self, init=None, seed=None, fixtures=None):
        self.puts = 0                                               # 放下过几次又拿起来了
        self.bend, self.climb, self.let = self.fresh, 0.0, None
        super().reset(init, seed, fixtures)
        if self.dial:
            self.bend = self.dial(self)
        return self.state()

    q4 = property(lambda self: FAR - self.bend)

    @property
    def fresh(self):
        """刚放下的时候余量多少。"""
        b = self.bend0
        return b[min(self.puts, len(b) - 1)] if isinstance(b, tuple) else b

    def step(self, cmd):
        was = self.p.copy()
        super().step(cmd)
        if self.held is not None or cmd[6] >= 0 or not (self.dropped_once or self.slid <= -0.12):
            self.puts += self.let is not None
            self.bend, self.climb, self.let = self.fresh, 0.0, None
        else:
            self.let = self.p[:2].copy() if self.let is None else self.let
            if self.leap and 0.05 < self.climb < 0.08:
                self.p[2] += 0.05
                self.leap = False
            up = float(self.p[2] - was[2])
            if up > 0:
                self.climb += up
                self.bend -= np.sign(self.fresh) * (2.0 if self.climb < 0.09 else 40.0) * up
        if self.dial:
            self.bend = self.dial(self)
        elif self.jam and self.bend < 0 and self.let is not None and np.linalg.norm(self.p[:2] - self.let) > 0.02:
            self.p[:2], self.v[:2] = was[:2], 0.0
        return self.state()


BENDS = (0.30, -0.30, 0.20, 0.42, 1.2, -0.25, 0.60)                 # 升够 8 厘米那一刻，五档都有；接着抬以后翻的、不翻的都有


def limb(t):
    """这个编号的世界：几支都一样。毛病照 S 的轮流，肘另外轮。"""
    w, e = ss.room(t), t["episode"]
    w.__class__ = Limb
    w.bend0, w.leap = BENDS[(e + t["instr"]) % len(BENDS)], e % 20 == 10
    if t["cell"] == "drawer_8":                                     # 开完抽屉那次另给一个：够的才走得到后面；那次就要离开的几号，一半给抬到头会翻回里侧的
        w.bend0 = (-0.30 if e in (0, 7, 13) else 1.6), w.bend0
    return w


# ======================================================================
# 假记录：接线、记录的写法都是真的
# ======================================================================
def play(t, world=None, policy=None, how=eb, regions=None):
    """清单里的一局。how：接线的模块，弄错的时候换成改过的。"""
    a, b = syn.arms()
    with a, b:
        scene = how.place(world or limb(t), t, GOALS[t["instr"]])
        log = how.ElbowLog(scene, GOAL_OF)
        r, full = how.flow(scene, ss.kit_of(policy or ss.goer(t), regions or REGIONS), syn.book(), t, t["start"], log)
        return syn.saved(log, r, full, t, **(ss.plain_meta(t) | {"placed": scene.scene.told}))


def play_old(t, world=None, policy=None):
    """S 的那一局怎么跑的：同一个世界、同一个策略，S 的接线。"""
    x = ld.task(ld.MAIN, t["cell"], NOW if t["way"] == NOW else LEAVE, t["episode"])
    return ss.play(x, world or limb(t), policy or ss.goer(t), regions=REGIONS)


task_of = lambda x: ed.task(x["batch"], x["cell"], x["way"], x["episode"])


@cache
def listed():
    return {(x["batch"], x["cell"], x["way"]): x for x in et.registered()}


def line_of(batch, cell, way, e):
    """清单里的一项；编号不在里面的照样子补一个。"""
    x, file = listed()[batch, cell, way], f"steps/{cell}_{way}_ep{e:03d}.npz"
    return dict(x, episode=e, file=file, path=f"{batch}/{file}", seed=x["seed"] - x["episode"] + e, old=x["old"] and f"{et.OLD}/steps/{cell}_{NOW if way == NOW else LEAVE}_ep{e:03d}.npz")


def audit(x, rec, regions=None, num=None):
    """一局照正式的核法核，喂的五样也核 → ({抓住的是哪几条}, 问题, 核了多少, Tale)。"""
    got = et.one(rec, x, regions or REGIONS, num or et.rules(), syn.fresh())
    bad, n = got["bad"], got["n"]
    if got["b"] is not None:
        d, many = et.RULES.feeds(rec, got["b"], syn.VEC, None, Config(), et.RULES.places())
        bad, n = bad + d, n + Counter({"采样": many})
    return {r for r, _ in bad}, bad, n, got["x"]


@cache
def recount():
    """另写的那份脚本，照文件读进来。"""
    spec = importlib.util.spec_from_file_location("gen2_elbow_recount", Path(__file__).resolve().parents[3] / "scripts/gen2_elbow_recount.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def alike(x, y):
    """两份程序的一个数、一行、一张小表一不一样。"""
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all(alike(x[k], y[k]) for k in x)
    return ss.alike(x, y) if not isinstance(x, list) or not isinstance(y, list) else len(x) == len(y) and all(map(alike, x, y))


quiet = ss.quiet


# ======================================================================
# 检查一：每一格、每一支，照正式的核法核
# ======================================================================
def four(cell, e, world=None, policy=None, how=eb, regions=None, num=None, arms=et.ARMS):
    """乙一个编号的几支，两份程序都数 → {记录、Tale、清单、行、岔口…}，和问题。"""
    bad, rc, out = [], recount(), {k: {} for k in ("rec", "tale", "line", "arm", "two", "run")}
    for way in arms:
        x = line_of(et.MAIN, cell, way, e)
        t = task_of(x)
        rec = play(t, world and world(way), policy and policy(), how, regions)
        _, d, n, s = audit(x, rec, regions, num)
        bad += [f"{x['path']}：{sorted(set(d))[:3]}"] if d else []
        if s is None:
            continue
        R = rc.Run({k: v for k, v in rec.items() if k != "meta"}, cell, way, regions or REGIONS)
        y, two = et.arm(rec, x, s), et.wt.tame(rc.plain(R.row()))
        bad += [f"{x['path']}：两份程序不同 {et.KEY_SAY[k]} {et.wt.tame(y[k])} {v}" for k, v in zip(et.KEYS, two, strict=True) if not alike(et.wt.tame(y[k]), v)] + [f"{x['path']}：重算的命令"] * (R.worst() > 1e-9)
        for k, v in zip(out, (rec, s, x, y, two, R)):
            out[k][way] = v
    return out, bad


def forks_of(q, e, regions=None):
    """岔口：两份程序各写一行 → (这边的, 另写的)。"""
    rc, plain = recount(), lambda v: (et.wt.tame(v[0]), v[1])
    from cerebel.evaluation import align_design as ad
    return plain(et.fork(q["line"], q["rec"], q["tale"], q["arm"], regions or REGIONS)), plain(rc.plain(rc.forked(q["run"][LEAVE], q["run"][EARLY], q["two"], e, ad.STARTS)))


def clean(e):
    """同一个编号：乙的六格四支，甲那几批，都照正式的核法核；几支之间、和旧记录也比；两份统计程序逐局比。→ (问题, 走到了哪些)。"""
    quiet()
    bad, went = [], Counter()
    for cell in ed.CELLS:
        q, d = four(cell, e)
        bad += d
        if len(q["arm"]) < 4:
            continue
        for way, y in q["arm"].items():
            went.update({f"收尾：{y['finish']}": 1, "两份程序逐局相同": 1, f"{way} 整串真的成": y["true"], f"{way} 手回得来": y["back"], "离开过两次": len(y["leaves"]) > 1})
            went.update(Counter(f"{way}：{v[1]}" for v in y["leaves"]))
            went.update({"早走以后先抬": sum(v[1] > 0 for v in y["after"]), "早走以后横着走不满 5 步": sum(v[4] is None for v in y["after"]), "早走以后里到外": sum(v[5] > 0 for v in y["after"])})
        d, n = et.ways({w: et.bare(r) for w, r in q["rec"].items()}, q["tale"])
        bad += [f"{cell} {e} 几支之间：{d[:3]}"] if d else []
        went.update(n)
        a, b = forks_of(q, e)
        bad += [f"{cell} {e} 岔口两份不同：{[k for k in a[0] if not alike(a[0][k], b[0][k])] if a[0] and b[0] else (a, b)}"] if not alike(list(a), list(b)) else []
        went[f"岔口：{a[1] or '收了'}"] += 1
        if a[0]:
            went.update({f"档：{a[0]['档']}": 1, f"岔口在第 {a[0]['第几次交接']} 次交接": 1, "手：" + {(1, 1): "两支都", (0, 0): "都没", (1, 0): "只有马上走", (0, 1): "只有接着抬"}[a[0]["马上走"]["回来"], a[0]["接着抬"]["回来"]]: 1})
    for cell, way in ed.IDS[et.CHECK]:
        x = line_of(et.CHECK, cell, way, 600 + e)
        t, num = task_of(x), et.rules()
        rec, old = play(t), play_old(t)
        _, d, _, s = audit(x, rec)
        if s is None:
            bad.append(f"{x['path']}：{d[:3]}")
            continue
        more, n, kind = et.against_old(rec, s, x, old, REGIONS, num)
        bad += [f"{x['path']}：{sorted(set(d + more))[:3]}"] if d + more else []
        went.update({k: v for k, v in n.items()} | {f"甲 {cell} {way}：{kind}": 1})
    return bad, went


# ======================================================================
# 不照哪一格，随便怎么说走一局
# ======================================================================
class Flaky(eb.ArmSlack):
    """读不读得到每一步都可能变：照世界的 fine[第几步]。"""

    def slack_added(self, state):
        s, w = super().slack_added(state), self.slack_scene
        return s if w.fine is None else dict(s, arm_slack_ok=bool(w.fine[w.t - w.t0]))


def talk(plan, way=LOOK, first="把酒瓶放到柜顶", regions=None, world=None, policy=None, limit=260, hook=None, how=eb, seed=5, base=None):
    """plan：{第几步: [话]}。base：对照用别的接线，s = S 的那一支（同名的 now、leave），old = 原来的中间层。→ (记录, 中间层)。"""
    from dataclasses import replace
    a, b = syn.arms()
    with a, b:
        w = world or Limb(1, plain=True)
        scene, kit = nf.Glide(w if base else how.Counted(Flaky(w, how.READABLE[way]))), ss.kit_of(policy or ss.Goer(noise=0.0, eye=0.0), regions or REGIONS)
        log = {None: how.ElbowLog, "s": lv.LeaveLog, "old": nf.FlowLog}[base](scene, GOAL_OF)
        tap = nf.wk.Tap(kit.policy)
        eye = nf.Eye(tap, nf.rows(scene.state_spec))
        state = scene.reset(0, seed=seed)
        rig = assemble(replace(kit, policy=tap), scene, syn.book(), lambda s: scene.check(kit.goals[s]), middle={None: lambda: how.middle(way, how.Seen), "s": lambda: lv.middle(way, lv.Seen), "old": lambda: Wide}[base](), layer=Waiting)
        up = ss.Chat(rig.words, plan, limit, hook, w)
        tap.mid = rig.mid
        if first:
            up.say(first)
        log.open_eye(eye, state)
        scene.glide_eye, scene.glide_script = eye, up
        out = drive(rig, up, scene, state, seed, log=log, on_step=up.press, max_steps=990)
        r = dict(out, told=nf.strip(up.told), heard=nf.strip(up.heard), feeds=tap.rows, calls=tap.calls, lines=list(eye.lines.values()), dropped=eye.lost, diary=None, slid=scene.glide_told(), limit=990, **({} if base == "old" else {"moves": rig.core.moves}))
        return syn.saved(log, r, {**nf.fed(tap), "follow_chunks": np.array(tap.chunks, np.float32).reshape(-1, 8, 7), **scene.glide_arrays()}, {"seed": seed}, placed=None), rig.mid


def derive(rec, plan, regions, way=LOOK, first="把酒瓶放到柜顶", end=260):
    """没有取消的那些，核对那台状态机也能照说的话推一遍：推出来的和记的要一样 → 问题。"""
    stop = {k: v for k, v in plan.items() if v == ["停"]}
    plot = et.RULES.Clock({"first": first, "when": {k: v[0] for k, v in plan.items() if v != ["停"]}, "late": {k: "停" for k in stop}, "end": -1})
    plot.tick = lambda s, was=plot.tick: ("说完", []) if s >= end else was(s)
    try:
        x = et.Tale(rec, regions, plot, et.RULES.places(), way, et.rules())
    except et.RULES.Unknown as e:
        return [f"推不下去：{e}"]
    keep = ("谁发的", "手和停住", "停住、移位的命令")
    return [y for y in et.RULES.machine(et.st.whole(rec), x) if y[0] in keep or y[1] in ("报的事", "抬手、起始区域、锁", "怎么结束的")] + et.left(rec, x) + et.elbow(rec, x)


# ======================================================================
# 检查二：正好的边，用能精确表示的数
# ======================================================================
def exact(how=None):
    """观察高度换成 0.0625（比 0.05 高、比 0.095 低），起头高 1.0；余量那边直接把 0.1 给进状态。移位器、核对那边、另写的重算，三份都试。正式的 0.080 不动。"""
    from cerebel.runtime import glance as gl
    from cerebel.runtime.leave import Away
    m, bad = how or gl, []
    up, down = (lambda v: float(np.nextafter(v, 9))), (lambda v: float(np.nextafter(v, -9)))
    away, T, Q = Away(up=0.10, to=0.10, least=0.05, near=0.005, wide=0.07, open_steps=15, steps=30), [0.0, 0.0, 0.9], [1.0, 0, 0, 0]
    look, early = m.Look(at=0.0625, need=0.1), m.Look(at=0.0625, need=None)
    at = lambda z, **kw: {"eef_pos": np.array([0.5, 0.25, z]), "eef_quat": np.array([1.0, 0, 0, 0]), "gripper_qpos": np.array([0.04, -0.04]), **kw}
    slack = lambda v, ok=True: {"arm_slack": v, "arm_slack_ok": ok}

    def ok(what, got, want):
        if got != want:
            bad.append(f"{what}：该是 {want}，得 {got}")

    eye_ = lambda r: r.glance or dict.fromkeys(("step", "rise", "slack", "ok", "go"), "没有看")

    def go(cfg, *states):
        r = m.GlanceFirst(away, cfg)
        r.start(at(1.0, **slack(0.5)), T, Q)
        for s in states:
            r.update(s)
        return r
    # 高度：正好 1.0625 就看，小一个浮点数不看
    for what, z, seen in (("正好升够", 1.0625, True), ("差一点点", down(1.0625), False)):
        for name, cfg, why in (("看一眼", look, m.SPARE), ("够就走", early, m.RISEN)):
            r = go(cfg, at(z, **slack(0.5)))
            ok(f"{what}，{name}", (r.glance is not None, r.stage, r.why, r.past), (seen, None if seen else RISE, why if seen else None, seen))
        ok(f"{what}，核对那边", checked(z, 0.5)[0], seen)
        ok(f"{what}，重算那边", counted_climb([z], [0.5])["eye"] is not None, seen)
    # 余量：正好 0.1 算够，小一个浮点数不够；缺的、读不到的、坏数、不是数的都不够
    for what, s, go_, wrote in (("余量正好在线上", slack(0.1), True, (0.1, True)), ("差一点点", slack(down(0.1)), False, (down(0.1), True)), ("多一点点", slack(up(0.1)), True, (up(0.1), True)), ("翻过去了", slack(-0.3), False, (-0.3, True)), ("标着读不到", slack(0.5, False), False, (0.5, False)), ("空值", slack(float("nan")), False, (None, True)), ("正无穷", slack(float("inf")), False, (None, True)), ("负无穷", slack(float("-inf")), False, (None, True)),
                                ("缺余量", {"arm_slack_ok": True}, False, (None, True)), ("缺读得到没有", {"arm_slack": 0.5}, False, (0.5, None)), ("两个都缺", {}, False, (None, None)), ("余量是 None", slack(None), False, (None, True)), ("读得到没有不是真假", slack(0.5, "是"), False, (0.5, None)), ("numpy 的数", slack(np.float64(0.5), np.bool_(True)), True, (0.5, True))):
        r = go(look, at(1.0625, **s))
        ok(what, (eye_(r)["go"], r.stage is None, (eye_(r)["slack"], eye_(r)["ok"])), (go_, go_, wrote))
        r = go(early, at(1.0625, **s))
        ok(f"{what}，够就走那支不看", (r.glance, r.stage), ({"step": None, "rise": 0.0625, "slack": None, "ok": None, "go": True}, None))
    for what, v, readable, want in (("余量正好在线上", 0.1, True, True), ("差一点点", down(0.1), True, False), ("标着读不到", 0.5, False, False), ("正无穷", float("inf"), True, False), ("空值", float("nan"), True, False)):
        ok(f"{what}，核对那边", checked(1.0625, v, readable)[1], want)
        if readable:
            ok(f"{what}，重算那边", counted_climb([1.0625], [v])["eye"]["go"], want)
    # 只看一次：不够以后再够，不再看；还没升够的时候够，升够那一步不够，不走
    r = go(look, at(1.03, **slack(0.5)), at(1.07, **slack(0.05)), at(1.08, **slack(0.5)))
    ok("只看升够的那一步", (eye_(r)["rise"], eye_(r)["go"], r.stage), (1.07 - 1.0, False, RISE))
    ok("只看升够的那一步，重算那边", (lambda x: (x["eye"]["nth"], x["eye"]["go"], x["why"]))(counted_climb([1.03, 1.07, 1.08], [0.5, 0.05, 0.5])), (2, False, None))
    # 本来就在这一步走完：照 S，那一眼照记
    for what, path, why in (("同一步升到 9.5 厘米", [1.03, 1.096], m.NEAR), ("第 30 步才升够", [1.03] * 29 + [1.07], m.FULL), ("第 30 步升到 9.5 厘米：记差 5 毫米以内", [1.03] * 29 + [1.096], m.NEAR)):
        for v in (0.5, 0.05):
            r = go(look, *(at(z, **slack(v)) for z in path))
            ok(f"{what}，余量 {v}", (r.why, eye_(r)["go"], r.stage, r.took[RISE], r.past), (why, v > 0.1, None, len(path), True))
            x = counted_climb(path, [v] * len(path))
            ok(f"{what}，余量 {v}，重算那边", (x["why"], x["eye"]["go"], x["eye"]["own"]), (et.WHY[why], v > 0.1, True))
    # 看一眼不许把那一眼用掉的地方：blocked 只算
    r = go(look)
    ok("blocked 不用掉那一眼", (r.blocked(at(1.07, **slack(0.5))), r.glance), (None, None))
    # 开始一次就是新的一次
    r = go(look, at(1.07, **slack(0.05)))
    r.start(at(1.07, **slack(0.5)), T, Q)
    ok("重新开始移位，那一眼没有用过", (r.glance, r.why, r.stage, r.from_z), (None, None, RISE, 1.0))
    r.update(at(1.071, **slack(0.5)))
    ok("一上来就升够的，走完头一步就看", (eye_(r)["go"], r.took[RISE], r.why), (True, 1, m.SPARE))
    return bad


def small_num(readable=True):
    n = et.rules()
    return n._replace(at=0.0625, eyes={**n.eyes, LOOK: et.Sight(0.0625, 0.1, readable)})


def checked(z, slack, readable=True):
    """核对那边，单看一步：从 1.0 往上，走完这一步高 z、余量 slack → (看没看, 走不走)。"""
    x = object.__new__(et.Tale)
    n = small_num(readable)
    x.eye_sight, x.eye_at, x.eye_slack, x.eye_looks, x.eye_row, x.moves = n.eyes[LOOK], n.at, np.array([0.0, slack]), [], None, [{}]
    x.P, x.z0_, x.x, x.Q = np.array([[0.5, 0.25, 1.0], [0.5, 0.25, z]]), 1.0, n.ways[LOOK], np.tile([1.0, 0, 0, 0], (2, 1))
    x.mover = et.st.Before(0, x.P[0], x.Q[0], 1.0, x.x, False)
    x.moves[0].update(far=None)
    x.regions, x.say_, x.checks, x.past = {STOVE: {"pos_mean": [0.0, 0.0, 0.9], "quat_mean_xyzw": [1.0, 0, 0, 0]}}, STOVE, [{}], False
    x.apart(1)
    return bool(x.eye_looks), bool(x.eye_looks and x.eye_looks[0]["went"])


def counted_climb(path, slack, way=LOOK):
    """另写的重算，单看往上那一段：从 1.0 起，每一步的高是 path，余量是 slack。"""
    rc = recount()
    r = object.__new__(rc.Run)
    r.way, r.T = way, len(path)
    r.P, r.Q, r.slack = np.array([[0.5, 0.25, z] for z in (1.0, *path)]), np.tile([1.0, 0, 0, 0], (len(path) + 1, 1)), np.array([0.0, *slack])
    x = {"start": 0, "go": [], "legs": {}, "eye": None, "rise": None, "why": None}
    with mock.patch.object(rc, "AT", 0.0625):
        r.climb(x, 0, r.P[0])
    return x


# ======================================================================
# 检查三：边上的情形，该怎样都是手算的
# ======================================================================
def edges(how=eb):
    """→ [哪一种情形：哪里不对]。"""
    quiet()
    d, p, q = ss.done_at()
    bad, z = [], float(p[2])

    def ok(what, cond, more=""):
        if not cond:
            bad.append(f"{what} {more}")

    def world(dial, **kw):
        w = Limb(1, plain=True, **{k: v for k, v in kw.items() if k != "leap"})
        w.dial, w.leap = dial, kw.get("leap", False)
        return w

    def say(plan, dial=lambda w: 0.5, regions=None, way=LOOK, base=None, hook=None, **kw):
        rec, mid = talk(plan, way, regions=regions, how=how, world=world(dial, **kw), base=base, hook=hook)
        return rec, rec["meta"]["moves"], mid
    G = lambda v: v.get("glance") or dict.fromkeys(("step", "rise", "slack", "ok", "go"), -1)      # 没有看的，哪一项都对不上
    kids = lambda r, kind: [dict(e, info={"glance": None, **(e["info"] or {})}) for e in r["meta"]["events"] if e["kind"] == kind]
    line = lambda r, a, b, goal: all(np.allclose(r["action_cmd"][i], et.RULES.pull(goal, q, -1.0, r["state_eef_pos"][i], r["state_eef_quat"][i]), rtol=0, atol=1e-12) for i in range(a, b))      # 第 a + 1 到 b 步都朝这个位姿走
    high = lambda r, s: float(r["state_eef_pos"][s, 2]) - z
    plan = {d: ["放到炉子"]}
    home = REGIONS[STOVE]["pos_mean"]
    # 够：在第一次升够 8 厘米那一步走完，下一步就横着走，保持那一刻的高度
    r, m, _ = say(plan)
    n, g = m[0]["leave"], G(m[0])
    t = d + n
    ok("够：当步走完", m[0]["left"] and high(r, t) >= 0.08 > high(r, t - 1) and g == {"step": t, "rise": high(r, t), "slack": 0.5, "ok": True, "go": True} and m[0]["why"] == "spare" and m[0]["rise"] == g["rise"], m)
    ok("够：下一步横着走，不再往上", r["leave_phase"][d:t].tolist() == [2] * n and not r["leave_phase"][t:].any() and r["phase"][t] == 1 and line(r, t, t + 3, [*home[:2], z + high(r, t)]))
    ok("够：算走过了，从下一步起", not r["leave_past"][d:t].any() and r["leave_past"][t])
    e = kids(r, "reposition")[0]
    ok("够：报的事和 start_checks 多那一眼，别的照 S", e["info"]["glance"] == g == r["meta"]["start_checks"][-1].get("glance") and "why" not in e["info"] and e["info"]["phase_steps"]["leave"] == n and e["info"]["rise"] == g["rise"] and e["info"]["steps"] == sum(e["info"]["phase_steps"].values()), e["info"])
    ok("够：只在那一步读", np.flatnonzero(r["elbow_reads"]).tolist() == [t - 1])
    bad += [f"够，核对那边推的：{y}" for y in derive(r, plan, REGIONS)[:2]]
    # 够 8 就走：一样的步，不读那两个数
    r1, m1, _ = say(plan, lambda w: -0.4, way=EARLY)
    ok("够 8 就走：余量是负的也走，一次都不读", m1[0]["leave"] == n and m1[0]["why"] == "risen" and m1[0]["glance"] == {"step": t, "rise": g["rise"], "slack": None, "ok": None, "go": True} and not r1["elbow_reads"].any(), m1)
    bad += [f"够 8 就走，核对那边推的：{y}" for y in derive(r1, plan, REGIONS, EARLY)[:2]]
    # 不够的几种：和 S 逐字节相同，只看一眼
    for what, dial in (("一直不够", lambda w: 0.05), ("翻过去了", lambda w: -0.2), ("那一刻不够，下一步就够", lambda w: 0.05 if w.t - w.t0 <= t else 0.5), ("还没升够时够，升够那一步不够", lambda w: 0.5 if w.t - w.t0 < t else 0.05)):
        r, m, _ = say(plan, dial)
        was, _ = talk(plan, LEAVE, world=world(dial), base="s")
        ok(f"{what}：照 S", m[0]["why"] == "near" and G(m[0])["go"] is False and G(m[0])["step"] == t and np.flatnonzero(r["elbow_reads"]).tolist() == [t - 1] and as_s(r, was) == [], (m, as_s(r, was)[:3]))
        bad += [f"{what}，核对那边推的：{y}" for y in derive(r, plan, REGIONS)[:2]]
    # 本来就在同一步走完：照 S
    for v in (0.5, 0.05):
        r, m, _ = say(plan, lambda w, v=v: v, leap=True)
        s_, _ = talk(plan, LEAVE, world=world(lambda w: v, leap=True), base="s")
        ok(f"同一步里升到 9.5 厘米，余量 {v}", m[0]["rise"] >= 0.095 and m[0]["why"] == "near" and G(m[0])["rise"] == m[0]["rise"] and G(m[0])["go"] == (v > 0.1) and as_s(r, s_) == [], m)
        roof = lambda s, up_, mid, w: setattr(w, "roof", z + 0.0785 if d <= s < d + 29 else None)
        r, m, _ = say(plan, lambda w, v=v: v, hook=roof)
        s_, _ = talk(plan, LEAVE, world=world(lambda w: v), base="s", hook=roof)
        ok(f"第 30 步才第一次升够，余量 {v}", m[0]["leave"] == 30 and m[0]["why"] == "steps" and G(m[0])["step"] == d + 30 and 0.08 <= m[0]["rise"] < 0.095 and as_s(r, s_) == [], m)
    # 早走时还比起始区域低：先抬到那么高，再横着走。走过了从那一眼起就算
    tall = {**REGIONS, FIRE: region([HOME[0], HOME[1], z + 0.099], q)}
    r, m, _ = say({d: ["打开炉子"]}, regions=tall)
    k = d + m[0]["leave"]
    ok("早走时还比起始区域低", m[0]["why"] == "spare" and z + 0.099 - r["state_eef_pos"][k, 2] > 0.005 and r["phase"][k] == 0 and line(r, k, k + 1, [*r["state_eef_pos"][k, :2], z + 0.099]) and r["leave_past"][k] and 1 in r["phase"][k:].tolist(), m)
    bad += [f"早走时还比起始区域低，核对那边推的：{y}" for y in derive(r, {d: ["打开炉子"]}, tall)[:2]]
    # 看过、不够、接着抬，取消，又来一句：重新看，走完头一步就看；头一次的那一眼只写在自己那一行
    late = lambda w: 0.05 if w.t - w.t0 < t + 20 else 0.5
    r, m, _ = say({d: ["放到炉子"], t + 1: ["取消"], t + 30: ["放到炉子"]}, late)
    c = r["meta"]["start_checks"]
    ok("看了不够、取消、又来一句：重新看", [v["left"] for v in m] == [True, True] and G(m[0])["go"] is False and m[0]["why"] is None and m[1]["leave"] == 1 and m[1]["why"] == "spare" and G(m[1])["step"] == t + 31 and 0.08 <= high(r, t + 30) < 0.095, m)
    ok("没走完的那次，start_checks 不写", "glance" not in c[-2] and c[-1].get("glance") == m[1]["glance"] and [e["info"]["glance"] for e in r["meta"]["events"] if "glance" in (e["info"] or {})] == [m[1]["glance"]], c)
    # 看过以后喊停、继续：不再看
    plan2 = {d: ["放到炉子"], t + 1: ["停"], t + 30: ["继续"]}
    r, m, _ = say(plan2, late)
    ok("看过以后喊停又继续：不再看", len(m) == 1 and m[0]["why"] == "near" and G(m[0])["step"] == t and np.flatnonzero(r["elbow_reads"]).tolist() == [t - 1], m)
    bad += [f"看过以后喊停，核对那边推的：{y}" for y in derive(r, plan2, REGIONS)[:2]]
    # 看过、不够，直接改口：也是新的一次
    plan3 = {d: ["放到炉子"], t + 1: ["放到盘子"]}
    r, m, _ = say(plan3, lambda w: 0.05 if w.t - w.t0 <= t else 0.5)
    ok("看了不够、直接改口：重新看", [v["left"] for v in m] == [True, True] and m[1]["leave"] == 1 and G(m[1])["go"] and m[1]["z0"] == z, m)
    bad += [f"直接改口，核对那边推的：{y}" for y in derive(r, plan3, REGIONS)[:2]]
    # 看了够、横着走的时候取消，换去更低的：不再抬，不倒回去
    low = {**REGIONS, FIRE: region([HOME[0], HOME[1], 0.95], q)}
    r, m, _ = say({d: ["放到炉子"], t + 6: ["取消"], t + 30: ["打开炉子"]}, regions=low)
    gone = np.linalg.norm(r["state_eef_pos"][t + 30:, :2] - p[:2], axis=1)
    ok("看了够、横着走时取消、换去更低的：不再抬，不倒回去", [v["left"] for v in m] == [True, False] and not r["leave_phase"][t:].any() and m[1]["glance"] is None and m[1]["why"] is None and gone.min() > gone[0] - 0.01, m)
    # 看过以后手掉下去，最后没退开：交还那件事不变，那一眼只写在自己那一行
    fall = lambda s, up_, mid, w: setattr(w, "roof", z + 0.03 if s >= t else None)
    r, m, mid = say(plan, lambda w: 0.05, hook=fall)
    h = kids(r, "handback")[0]
    ok("看过以后没退开", m[0]["why"] == "stuck" and G(m[0])["go"] is False and h["info"] == {"glance": None, "why": "not_clear", "rise": m[0]["rise"]} and mid.core.locked and "glance" not in r["meta"]["start_checks"][-1] and "rise" not in r["meta"]["start_checks"][-1], (m, h))
    bad += [f"看过以后没退开，核对那边推的：{y}" for y in derive(ss.cut(r, d + 60) | {k: r[k][:d + 61] for k in et.ROWS}, plan, REGIONS, end=d + 60)[:2]]
    # 四段当步全跳过
    above = {**REGIONS, FIRE: region(r["state_eef_pos"][t] + [0, 0, 0.002], q)}
    r, m, _ = say({d: ["打开炉子"]}, regions=above)
    e = kids(r, "reposition")[0]
    ok("早走以后四段当步全跳过", m[0]["why"] == "spare" and e["step"] == t and G(e["info"])["step"] == t and not (r["phase"][d:] >= 0).any() and r["follow_who"][t] == nf.POLICY, e)
    bad += [f"四段当步全跳过，核对那边推的：{y}" for y in derive(r, {d: ["打开炉子"]}, above)[:2]]
    # 没有离开的移位：一个字段都不多
    far_up = {**REGIONS, FIRE: region([HOME[0], HOME[1], z + 0.15], q)}
    r, m, _ = say({d: ["打开炉子"]}, regions=far_up)
    ok("没有离开的移位：什么都不多", m[0]["left"] is False and m[0]["glance"] is None and "glance" not in next(e for e in r["meta"]["events"] if e["kind"] == "reposition")["info"] and not r["elbow_reads"].any(), m)
    # 读不到的：数照记，照 S
    r, m, _ = say(plan, way=BLIND)
    was, _ = talk(plan, LEAVE, world=world(lambda w: 0.5), base="s")
    ok("一直读不到：照 S", m[0]["glance"] == {"step": t, "rise": g["rise"], "slack": 0.5, "ok": False, "go": False} and as_s(r, was) == [] and G(kids(r, "reposition")[0]["info"])["ok"] is False, m)
    # 数读了几次的字典：怎么拿都数得到，记录那样拿不算
    s = how.Watched({"arm_slack": 1.0, "arm_slack_ok": True, "x": 2}, [0])
    for what, f, many in (("别的键", lambda: (s["x"], s.get("x"), list(s), "x" in s), 0), ("[]", lambda: s["arm_slack"], 1), ("get", lambda: s.get("arm_slack_ok"), 1), ("dict()", lambda: dict(s), 2), ("{**}", lambda: {**s}, 2), ("copy", lambda: s.copy(), 2), ("values", lambda: list(s.values()), 2), ("items", lambda: list(s.items()), 2), ("quietly", lambda: s.quietly() == {"arm_slack": 1.0, "arm_slack_ok": True, "x": 2} or 1 / 0, 0)):
        s.book[0] = 0
        f()
        ok(f"会数数的字典：{what}", s.book[0] == many, s.book[0])
    return bad


def as_s(rec, was):
    """去掉新加的，和 S 的接线跑出来的逐字节相同 → 不同的。"""
    a, b = et.bare(rec), et.bare(was)
    return [k for k in sorted(set(a) | set(b)) if k != "meta" and not (k in a and k in b and et.same(a[k], b[k]))] + [k for k in (*ss.SAID, "moves") if a["meta"].get(k) != b["meta"].get(k)]


# ======================================================================
# 检查四：随便乱说
# ======================================================================
def chatter(i):
    """抬高 0 的和原来的中间层、那一眼不设的和 S、读不到的和 S，什么都一样；看一眼、够 8 就走的，从每一步的状态另推一遍 → (问题, 走到了哪些)。"""
    quiet()
    g = np.random.default_rng([75, i])
    plan = {}
    for s in sorted(g.choice(np.arange(3, 590), 14, replace=False).tolist()):
        plan[s] = [ss.WORDS[g.integers(len(ss.WORDS))]] + ([ss.WORDS[g.integers(len(ss.WORDS))]] if g.random() < 0.15 else [])
    first = ss.WORDS[g.integers(8)] if i % 5 else "把酒瓶放到柜顶"
    bend, fine = np.where(g.random(1200) < 0.5, g.uniform(-0.4, 0.1, 1200), g.uniform(0.1, 0.5, 1200)), g.random(1200) > 0.3      # 三成的步读不到

    def world():
        w = Limb(1, plain=True, slow=0.003 if i % 3 == 0 else None, cap={1: 0.07, 2: 0.035, 3: 0.088}.get(i % 7), stuck=i % 11 == 3)
        w.dial, w.fine = lambda w: float(bend[w.t - w.t0]), fine
        return w
    go = lambda way, base=None: talk(plan, way, first, world=world(), policy=ss.Goer(eye=0.0), limit=620, seed=i, base=base)[0]
    old, s = go(NOW, "old"), go(LEAVE, "s")
    a, b, c, e, x = (go(w) for w in (NOW, LEAVE, LOOK, EARLY, BLIND))
    bad = [f"第 {i} 局，抬高 0 和原来的不同：{k}" for k in old if k != "meta" and not (k in a and et.same(old[k], a[k]))] + [f"第 {i} 局，抬高 0 和原来的不同：{k}" for k in ss.SAID if old["meta"].get(k) != a["meta"].get(k)]
    bad += [f"第 {i} 局，那一眼不设和 S 不同：{k}" for k in as_s(b, s)] + [f"第 {i} 局，那一眼不设却记了、读了"] * bool(b["elbow_reads"].any() or a["elbow_reads"].any() or any(v["glance"] for r in (a, b) for v in r["meta"]["moves"]))
    seen = Counter()
    for way, r in ((LOOK, c), (EARLY, e)):
        d, n = judge(r, way)
        bad += [f"第 {i} 局 {way}：{y}" for y in d + ss.never(r)]
        seen += n
    x_ok = x["state_arm_slack_ok"]                                  # 这个世界里读得到没有是乱给的，读不到那支另外走一局全读不到的
    w = world()
    w.fine = np.zeros(1200, bool)
    z = talk(plan, BLIND, first, world=w, policy=ss.Goer(eye=0.0), limit=620, seed=i)[0]
    bad += [f"第 {i} 局，读不到和 S 不同：{k}" for k in as_s(z, s)] + [f"第 {i} 局，读不到却走了"] * any(v["glance"] and v["glance"]["go"] for v in z["meta"]["moves"])
    return bad, seen + Counter({f"听到 {v['kind']}": 1 for v in c["meta"]["events"]}) + Counter({"有读不到的步": bool((~x_ok).any())})


def judge(r, way):
    """不看移位器的记号，从每一步的状态、在哪一段另推：每次离开，走完第几步该到头、为什么，那一眼看出什么；和实际的比 → (问题, 各种几次)。"""
    P, ph, S, ok, bad, n = r["state_eef_pos"][:, 2], r["leave_phase"], r["state_arm_slack"], r["state_arm_slack_ok"], [], Counter()
    M, reads = r["meta"]["moves"], np.zeros(len(ph), bool)
    for k, v in enumerate(M):
        end = M[k + 1]["step"] if k + 1 < len(M) else len(ph)
        steps = [s for s in range(v["step"] + 1, end + 1) if ph[s - 1] == 2]
        why = eye = None
        for i, s in enumerate(steps, 1):
            if why:
                bad.append("该走完了还在往上")
                break
            z = float(P[s]) - v["z0"]
            own = "near" if z >= 0.10 - 0.005 else "steps" if i == 30 else None
            if eye is None and z >= 0.08:
                go = way == EARLY or bool(ok[s] and S[s] >= 0.1)
                eye = {"step": s, "rise": z, "slack": None if way == EARLY else float(S[s]), "ok": None if way == EARLY else bool(ok[s]), "go": go}
                reads[s - 1] = way == LOOK
                own = own or ("risen" if way == EARLY else "spare") * go or None
            why = "stuck" if own and z < 0.05 else own
        bad += ["那一眼记的和另推的不同"] * (v["glance"] != eye) + ["为什么走完记的和另推的不同"] * (v["why"] != why)
        n.update({f"{way}：{why}": bool(steps), f"{way} 看了": eye is not None, f"{way} 看了、没走完": eye is not None and why is None, "看了，读不到": bool(eye and eye["ok"] is False)})
    return bad + ["在不该读的步读了，或者该读的没有读"] * (not et.same(r["elbow_reads"] > 0, reads)), n


# ======================================================================
# 检查五：两份统计程序在五种边上的情形。状态是写死的一段片子，手往哪走不看命令；该数出什么，都是手算的
# ======================================================================
class Reel(Jointed, ss.Film):
    """S 的片子，加能按名字读的关节 4；谓词按种类给：won = {种类: 从第几步起成立}。"""

    def check(self, goal):
        k = self.won_.get(goal[0][0])
        return bool(k and self.t - self.t0 >= k and (goal[0][0] != "on" or goal[0][2] == et.RULES.TOP))

    try_check = check


FAR_AWAY = (0.2, 0.0)
OPEN_, HIGH_ = {"on": 3, "turnon": 3}, {"open": 3, "in": 3, "turnon": 3}
row = lambda x, z, slack, tilt=0.0, slide=0.0: (x, z, 0.08, FAR - slack, tilt, slide)      # 手的 x、高，余量，酒瓶歪几度、挪几毫米；开口都够
_front = [row(0.0, 1.180, 0.433), row(0.0, 1.200, 0.333, 1.0, 0.5)]  # X[11]、X[12]
_rise = [row(0.002, 1.250, 0.233, 6.0, 2.5), row(0.002, 1.282, 0.133, 8.0, 3.0)]      # X[13]、X[14]：升 50、82 毫米，第 14 步升够，余量 0.133
_walk = [row(x, z, m, 8.0, 3.0) for x, z, m in ((0.04, 1.290, 0.083), (0.08, 1.285, 0.050), (0.12, 1.283, 0.030), (0.16, 1.283, 0.020), (0.19, 1.283, -0.030), (0.20, 1.283, 0.010), (0.20, 1.100, 0.040))]      # X[15]～X[21]：横着走 6 步，第 5 步翻到外侧，第 6 步翻回来；降一步到
_more = [row(0.004, 1.296, -0.020, 9.0, 3.5), row(0.20, 1.296, -0.040, 20.0, 9.0), row(0.20, 1.100, -0.050, 20.0, 9.0)]      # 接着抬：X[15] 升 96 毫米，横着走一步到，降一步到
LOW_AT = {**REGIONS, FIRE: {"pos_mean": [0.2, 0.0, 1.10], "rms_radius": 0.01, "quat_mean_xyzw": [1.0, 0, 0, 0]}}
TALL_AT = {**REGIONS, FIRE: {"pos_mean": [0.2, 0.0, 1.290], "rms_radius": 0.01, "quat_mean_xyzw": [1.0, 0, 0, 0]}}      # 比那一刻的手高 8 毫米
IN_AT = {**LOW_AT, ss.INTO: {"pos_mean": [0.0, 0.0, 1.200], "rms_radius": 0.02, "quat_mean_xyzw": [1.0, 0, 0, 0]}}      # 开完抽屉手就在区里
_climb = [row(0.0, 1.294, 0.10, 8.0, 3.0), row(0.20, 1.294, 0.05, 8.0, 3.0)]      # 早走以后先抬一步（1.294 离 1.290 不到 5 毫米），再横着走一步；不用降


def _reel(tail, head=_front, wait=0):
    """X[0]～X[10] 照第一行；wait：X[12] 以后先停几行。"""
    return ss.film(head, [head[-1]] * wait + tail)


# 哪一种: (格, 起始区域, 谓词, {支: 片子}, {支: {哪一项: 手算的}}, 岔口, 最多几步)
_spare = lambda j, a, why, looks: {"leaves": [[j, why, 0, 2, 82.0, 2.0, 2.0, -0.80, -0.60]], "looks": looks, "after": [[j, 0, 8.0, -0.03, False, 1, 1, True]], "back": j == 0, "lost": 0, "finish": "剧本走完"}
_kept = lambda j: {"leaves": [[j, "差 5 毫米以内", 0, 3, 96.0, 4.0, 4.0, -0.80, -0.447]], "looks": [], "after": [], "lost": 0, "finish": "剧本走完"}
HAND_MADE = {
    "开口够，一上来就抬": ("top_8", LOW_AT, OPEN_, {LEAVE: _reel(_rise + _more), EARLY: _reel(_rise + _walk), LOOK: _reel(_rise + _walk)},
                  {LOOK: _spare(0, 12, "看了够", [[0, 14, 2, 82.0, 0.133, True, True]]) | {"steps": 51, "parts": [[0, [None, [2, 0, 7.0, 2.5], None, [6, 0, 0.0, 0.0]]]]}, EARLY: _spare(0, 12, "够 8 就走", [[0, 14, 2, 82.0, None, None, True]]) | {"steps": 51}, LEAVE: _kept(0) | {"steps": 47}},
                  {"第几次交接": 1, "s": 12, "t": 14, "升": 0.082, "余量": 0.133, "档": "0.1～0.2", "接着抬": {"移位结束": 17, "为什么走完": "差 5 毫米以内", "离起始区域": 0.0, "回来": True, "歪": 20.0, "以后又离开": 0}, "马上走": {"移位结束": 21, "为什么走完": "够 8 就走", "离起始区域": 0.0, "回来": True, "歪": 8.0}}, None),
    "早走时比起始区域低，下一步先抬": ("top_8", TALL_AT, OPEN_, {LEAVE: _reel(_rise + [row(0.004, 1.296, -0.020), row(0.20, 1.296, -0.040), row(0.20, 1.290, -0.050)]), EARLY: _reel(_rise + _climb), LOOK: _reel(_rise + _climb)},
                        {LOOK: {"leaves": [[0, "看了够", 0, 2, 82.0, 2.0, 2.0, -0.80, -0.60]], "after": [[0, 1, 12.0, 0.05, None, 0, 0, True]], "parts": [[0, [None, [2, 0, 7.0, 2.5], [1, 0, 0.0, 0.0], [1, 0, 0.0, 0.0]]]], "back": True, "steps": 46}},
                        {"第几次交接": 1, "s": 12, "t": 14, "接着抬": {"移位结束": 17}, "马上走": {"移位结束": 16, "离起始区域": 0.004, "回来": True}}, None),
    "抽屉格，那一眼在第二次交接": ("drawer_8", IN_AT, HIGH_, {LEAVE: _reel(_rise + _more, wait=10), EARLY: _reel(_rise + _walk, wait=10), LOOK: _reel(_rise + _walk, wait=10)},
                      {LOOK: _spare(1, 22, "看了够", [[1, 24, 2, 82.0, 0.133, True, True]]) | {"back": False, "home": True, "steps": 61}, LEAVE: _kept(1) | {"back": False, "steps": 57}},
                      {"第几次交接": 2, "s": 22, "t": 24, "指令": "turn on the stove", "接着抬": {"移位结束": 27, "回来": True, "酒瓶在": "不适用", "歪": "不适用"}, "马上走": {"移位结束": 31, "回来": True, "酒瓶在": "不适用", "歪": "不适用"}}, None),
    "那一眼和 S 走完在同一步": ("top_8", LOW_AT, OPEN_, dict.fromkeys((LEAVE, EARLY, LOOK), _reel([_rise[0], row(0.002, 1.296, 0.133), row(0.20, 1.296, 0.10), row(0.20, 1.100, 0.10)])),
                     {LOOK: {"leaves": [[0, "差 5 毫米以内", 0, 2, 96.0, 2.0, 2.0, -0.80, -0.60]], "looks": [[0, 14, 2, 96.0, 0.133, True, True]], "after": [], "steps": 46}, EARLY: {"leaves": [[0, "差 5 毫米以内", 0, 2, 96.0, 2.0, 2.0, -0.80, -0.60]], "looks": [[0, 14, 2, 96.0, None, None, True]], "after": []}}, "S 在同一步自己走完", None),
    "看完当步记录就完了": ("top_8", LOW_AT, OPEN_, dict.fromkeys((LEAVE, EARLY, LOOK), _reel(_rise)),
                  {LOOK: {"leaves": [[0, "看了够", 0, 2, 82.0, 2.0, 2.0, -0.80, -0.60]], "looks": [[0, 14, 2, 82.0, 0.133, True, True]], "after": [[0, 0, 0.0, 0.133, None, 0, 0, True]], "back": False, "steps": 14, "finish": "max_total_steps"}, LEAVE: {"leaves": [[0, None, 0, 2, None, 2.0, 2.0, -0.80, None]], "looks": [], "after": [], "steps": 14}}, "没有下一步", 14)}
MISREAD = {                                                         # 读错一步的几种，两份各照自己的写法改一处：都要露出来
    "余量读早一步": (("stats", "y, m = self.eye_sight, float(self.eye_slack[s])", "y, m = self.eye_sight, float(self.eye_slack[s - 1])"), ("recount", '"slack": float(self.slack[s]), "go"', '"slack": float(self.slack[s - 1]), "go"')),
    "那一眼的步号少一": (("stats", '"start": self.mover.s, "step": s,', '"start": self.mover.s, "step": s - 1,'), ("recount", 'x["eye"] = {"step": s,', 'x["eye"] = {"step": s - 1,')),
    "早走以后从下一行数起": (("stats", 'z, m = rec["state_eef_pos"][t:e + 1, 2]', 'z, m = rec["state_eef_pos"][min(t + 1, e):e + 1, 2]'), ("recount", 'z, m, walk = self.P[t:e + 1, 2]', 'z, m, walk = self.P[min(t + 1, e):e + 1, 2]')),
    "第 5 步数成第 4 步": (("stats", "x.eye_slack[flat[FIFTH - 1]]", "x.eye_slack[flat[FIFTH - 2]]"), ("recount", "self.slack[walk[0] + 4]", "self.slack[walk[0] + 3]")),
    "移位结束少一步": (("stats", "for s in range(v[\"step\"] + 1, upto + 1) if own[s - 1] or old[s - 1] >= 0)", "for s in range(v[\"step\"] + 1, upto + 1) if s < upto and (own[s] or old[s] >= 0))"), ("recount", '"移位结束": y["end"],', '"移位结束": y["end"] - 1,')),
    "岔口拿错了交接": (("stats", "return next(j for j, c in enumerate(x.checks) if c[\"step\"] == v[\"step\"])", "return 0"), ("recount", '"第几次交接": x["n"],', '"第几次交接": 1,'))}


def reread(which, a=None, b=None):
    """一份统计程序，照文件现读；给了 a、b 就改那一处，原文只许有一处。"""
    file = et.__file__ if which == "stats" else recount().__file__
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
    """→ {支: (清单里那一项, 记录)}。"""
    cell, regions, won, films, _, _, most = HAND_MADE[kind]
    out = {}
    for way, rows in films.items():
        x = line_of(et.MAIN, cell, way, 0)
        with mock.patch.object(ed, "MOST", most or ed.MOST):
            out[way] = x, play(task_of(x), Reel(rows, set(), set(), won), ss.Still(), regions=regions)
    return out


def number(kind):
    n, most = et.rules(), HAND_MADE[kind][-1]
    return n if most is None else n._replace(script=dict(n.script, most=most))


def counted(kind, stats, rc):
    """两份各数一遍 → [({支: {哪一项: 值}}, 岔口一行或者没收的原因)]，次序是 stats、recount。"""
    cell, regions, most = HAND_MADE[kind][0], HAND_MADE[kind][1], HAND_MADE[kind][-1]
    F = filmed(kind)
    X, A, L, R = {}, {}, {w: x for w, (x, _) in F.items()}, {w: r for w, (_, r) in F.items()}
    for w, (x, rec) in F.items():
        X[w], bad = stats.story(rec, x, regions, number(kind))
        if bad:
            raise RuntimeError(bad)
        A[w] = stats.arm(rec, x, X[w])
    a = stats.fork(L, R, X, A, regions)
    with mock.patch.object(rc, "CAP", most or rc.CAP):
        runs = {w: rc.Run({k: v for k, v in rec.items() if k != "meta"}, cell, w, regions) for w, rec in R.items()}
        two = {w: r.row() for w, r in runs.items()}
        b = rc.forked(runs[LEAVE], runs[EARLY], two, 0, 50)
    return (A, a[0] or a[1]), ({w: dict(zip(rc.NAMES, v)) for w, v in two.items()}, b[0] or b[1])


def off(kind, got, names):
    """和手算的比 → [哪里不一样]。names：哪一项叫什么。"""
    _, _, _, _, want, fork, _ = HAND_MADE[kind]
    rows, f = got
    bad = [f"{w} {et.KEY_SAY[k]} 该是 {v}，数成 {rows[w][names(k)]}" for w, W in want.items() for k, v in W.items() if not ss.near(rows[w][names(k)], v)]
    if isinstance(fork, str) or isinstance(f, str):
        return bad + [f"岔口该是 {fork}，数成 {f}"] * (f != fork)
    for k, v in fork.items():
        bad += [f"岔口 {k} {y} 该是 {u}，数成 {f[k][y]}" for y, u in v.items() if not ss.near(f[k][y], u)] if isinstance(v, dict) else [f"岔口 {k} 该是 {v}，数成 {f[k]}"] * (not ss.near(f[k], v))
    return bad


def by_hand():
    """→ [哪里不对]。五种情形两份都要和手算的一样；每种读错，两份都至少在一种情形里露出来。"""
    quiet()
    bad, names = [], (lambda k: k, lambda k: et.KEY_SAY[k])
    for kind in HAND_MADE:
        for x, rec in filmed(kind).values():
            d = audit(x, rec, HAND_MADE[kind][1], number(kind))[1]
            bad += [f"{kind} {x['way']}：正式的核法 {sorted(set(d))[:3]}"] if d else []
        for who, got, name in zip(("stats", "recount"), counted(kind, et, recount()), names):
            bad += [f"{kind}，{who}：{y}" for y in off(kind, got, name)]
    for what, pair in MISREAD.items():
        for i, (which, a, b) in enumerate(pair):
            mods = [et, recount()]
            mods[i] = reread(which, a, b)
            seen = False
            for kind in HAND_MADE:
                try:
                    seen = seen or bool(off(kind, counted(kind, *mods)[i], names[i]))
                except (ValueError, KeyError, IndexError, StopIteration):      # 跑到报错的不算露出来
                    pass
            bad += [] if seen else [f"{what}，{which} 改了没有露出来"]
    return bad


# (看一眼的五条全过, 第六条, 够 8 就走的五条全过, 看一眼碰停点, 够 8 就走碰停点) → 提议哪一支。照设计第 5 节手写
T_, F_ = True, False
PROPOSALS = {**{(F_, a, b, c, d): None for a in (T_, F_) for b in (T_, F_) for c in (T_, F_) for d in (T_, F_)},      # 前五条没有全过：都不提议
             (T_, T_, T_, F_, F_): LOOK, (T_, T_, T_, F_, T_): LOOK, (T_, T_, F_, F_, F_): LOOK, (T_, T_, F_, F_, T_): LOOK,      # 第六条也过：看一眼
             (T_, T_, T_, T_, F_): None, (T_, T_, T_, T_, T_): None, (T_, T_, F_, T_, F_): None, (T_, T_, F_, T_, T_): None,      # 它碰了停点：不提议，也不换
             (T_, F_, T_, F_, F_): EARLY, (T_, F_, T_, T_, F_): EARLY, (T_, F_, T_, F_, T_): None, (T_, F_, T_, T_, T_): None,      # 第六条没过、备的五条全过：够 8 就走；它碰了停点就不提议
             (T_, F_, F_, F_, F_): LOOK, (T_, F_, F_, F_, T_): LOOK, (T_, F_, F_, T_, F_): None, (T_, F_, F_, T_, T_): None}      # 备的没有全过：还是看一眼


def proposals():
    """两份程序的提议，32 种组合都和手写的一样 → 不对的。"""
    rc, bad = recount(), []
    for (five, six, other, halt, halt2), want in PROPOSALS.items():
        ok = {**dict.fromkeys(rc.FIVE, True), "二": five, "六": six, "七": False}
        got = et.propose(five, six, other, halt, halt2)[0], rc.chosen(ok, {**dict.fromkeys(rc.FIVE, True), "四": other}, {"look": ["x"] * halt, "early": ["x"] * halt2})
        bad += [f"{(five, six, other, halt, halt2)} 该是 {want}，得 {got}"] * (got != (want, want))
    return bad + ["组合没有列全"] * (len(PROPOSALS) != 32)


# ======================================================================
# 故意弄错一：源码改一处再跑，记的和跑的一致，正式的核法（或者边上的情形）要抓得住
# ======================================================================
SOURCE = {"layer": "cerebel.runtime.glance", "robot": "cerebel.envs.libero.slack", "flow": "cerebel.evaluation.elbow_flow", "wire": "cerebel.evaluation.elbow"}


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


def trial(z, how=eb):
    """z：(格, 支, 余量, 世界另给什么, 起始区域)。→ ({抓住的是哪几条}, 问题)。"""
    cell, way, bend, world, regions = z
    x = line_of(et.CHECK if way == BLIND else et.MAIN, cell, way, 0)
    w = Limb(x["scene"], **{"plain": True, **{k: v for k, v in world.items() if k not in ("dial", "off")}})
    w.bend0, w.dial, w.jam = bend, world.get("dial"), False
    rec = play(task_of(x), w, ss.Goer(noise=0.02, off=world.get("off", 0.0)), how, regions)
    rules_, bad, *_ = audit(x, rec, regions)
    return rules_, bad


def tall_fire():
    """打开炉子的起始区域比放下酒瓶的手高 9.9 厘米：早走以后要先抬。"""
    return {**REGIONS, FIRE: region([HOME[0], HOME[1], float(ss.done_at()[1][2]) + 0.097])}


late_ = lambda w: 0.05 if w.climb < 0.088 else 0.5                  # 升够那一刻不够，再升一点就够
early_ = lambda w: 0.5 if w.climb < 0.078 else 0.05                 # 还没升够时够
SPARED, NOT_YET, SOON, THIN, RUSH = ("top_1", LOOK, 1.2, {}, None), ("top_1", LOOK, 1.2, {"dial": late_}, None), ("top_1", LOOK, 1.2, {"dial": early_}, None), ("top_1", LOOK, 0.20, {}, None), ("top_1", EARLY, 0.20, {}, None)
TWO, UNREAD, OUTSIDE = ("drawer_8", LOOK, 1.6, {"off": 0.06}, None), ("top_1", BLIND, 1.2, {}, None), ("top_1", LOOK, -0.30, {}, None)
EDGE, EXACT = "边上的情形", "正好的边"
_look = "if self.look.at is not None and self.glance is None and up >= self.look.at:"
_go = "\"go\": bool(ok and slack is not None and slack >= self.look.need)}"
_exact = lambda how=eb: exact(getattr(how, "layer_module", None))
MUTANTS = {
    "每一步都看": ([("layer", _look, "if self.look.at is not None and up >= self.look.at:")], NOT_YET, "那一眼"),
    "看了两眼": ([("layer", _look, "if self.look.at is not None and (self.glance is None or not self.glance['go'] and self.took[RISE] < 12) and up >= self.look.at:")], NOT_YET, "那一眼"),
    "不等升够就看": ([("layer", _look, "if self.look.at is not None and self.glance is None and up >= 0.05:")], SPARED, "那一眼"),
    "看了上一步的余量": ([("layer", "        up, over = self._risen(state)\n", "        up, over = self._risen(state)\n        state, self.was_ = {**state, **{k: v for k, v in getattr(self, 'was_', state).items() if k.startswith('arm_')}}, state\n")], SOON, "那一眼"),
    "看了下一步的余量": ([("layer", _look, "self.wait_ = getattr(self, 'wait_', 0) + (up >= (self.look.at or 9))\n        if self.look.at is not None and self.glance is None and self.wait_ > 1:")], NOT_YET, "那一眼"),
    "余量的正负号反了，机器人那边": ([("robot", "FAR - float(", "-FAR + float(")], SPARED, "肘的两个数"),
    "余量的正负号反了，中间层": ([("layer", "slack >= self.look.need)}", "-slack >= self.look.need)}")], SPARED, "那一眼"),
    "-0.467 用成了精算的": ([("robot", "FAR, JOINT = -0.467,", "FAR, JOINT = -0.46700242,")], SPARED, "肘的两个数"),
    "从此刻的高度量": ([("layer", "        up, over = self._risen(state)\n", "        up, over = self._risen(state)\n        mine = float(state['eef_pos'][2] - self.still[0][2])\n"), ("layer", "self.glance is None and up >= self.look.at:", "self.glance is None and mine >= self.look.at:")], edges, EDGE),
    "高度正好在线上的当成不够": ([("layer", "and up >= self.look.at:", "and up > self.look.at:")], _exact, EXACT),
    "余量正好在线上的当成不够": ([("layer", "slack >= self.look.need)}", "slack > self.look.need)}")], _exact, EXACT),
    "读不到的当成够": ([("layer", _go, "\"go\": bool(slack is not None and slack >= self.look.need)}")], UNREAD, "那一眼"),
    "正无穷当成够": ([("layer", "and math.isfinite(v) else None", "and v == v else None")], _exact, EXACT),
    "缺一个数当成够": ([("layer", _go, "\"go\": bool(ok is not False and (slack is None or slack >= self.look.need))}")], _exact, EXACT),
    "早走了却没记成走过了": ([("layer", "                self.passed()\n", "")], ("top_8", LOOK, 1.2, {}, "高"), "离开"),
    "早走的记成了满 30 步": ([("layer", "self.why = RISEN if self.look.need is None else SPARE", "self.why = FULL")], SPARED, "那一眼"),
    "够 8 就走那支也读了肘": ([("layer", "            return {\"step\": None, \"rise\": up, \"slack\": None, \"ok\": None, \"go\": True}", "            state['arm_slack']\n            return {\"step\": None, \"rise\": up, \"slack\": None, \"ok\": None, \"go\": True}")], RUSH, "读了几次"),
    "够 8 就走那支也看肘": ([("flow", "EARLY: Look(at=0.080, need=None), LOOK", "EARLY: GLANCE, LOOK"), ("flow", "EARLY: (True, False)", "EARLY: (True, True)")], RUSH, "那一眼"),
    "看一眼那支没看肘": ([("flow", "LOOK: GLANCE, BLIND", "LOOK: Look(at=0.080, need=None), BLIND"), ("flow", "LOOK: (True, True)", "LOOK: (True, False)")], THIN, "那一眼"),
    "选了什么记反了": ([("wire", "glance=None if r.glance is None else dict(r.glance))", "glance=None if r.glance is None else dict(r.glance, go=not r.glance['go']))")], SPARED, "那一眼"),
    "报的事里选了什么记反了": ([("layer", "ev.info[\"glance\"] = dict(g), dict(g)", "ev.info[\"glance\"] = dict(g), dict(g, go=not g['go'])")], SPARED, "报的事"),
    "早走以后还往上抬": ([("layer", "                return not self._four(state)", "                over_ = not self._four(state)\n                self.hold_z += 0.02\n                return over_")], SPARED, "停住、移位的命令"),
    "早走以后停了一步才走": ([("layer", "            if self.glance[\"go\"] and not over:\n", "            if self.glance[\"go\"] and not over and self.took[RISE] > 12:\n")], SPARED, "那一眼"),
    "上一次离开看过，下一次就不看了": ([("layer", "        self.glance = self.why = None\n", "        self.why = None\n")], TWO, "那一眼"),
    "余量进了策略的输入": ([("wire", "    def _begin(self, text):\n        n = len(self.moves)\n", "    def policy_obs(self):\n        o = super().policy_obs()\n        o[\"proprio\"][:, 0] += float(self.state[\"arm_slack\"])\n        return o\n\n    def _begin(self, text):\n        n = len(self.moves)\n")], SPARED, "喂的五样"),
    "线划成 0.2": ([("flow", "GLANCE = Look(at=None, need=None), Look(at=0.080, need=0.1)", "GLANCE = Look(at=None, need=None), Look(at=0.080, need=0.2)")], ("top_1", LOOK, 1.2, {"dial": lambda w: 0.15}, None), "那一眼"),
    "7 厘米就看": ([("flow", "GLANCE = Look(at=None, need=None), Look(at=0.080, need=0.1)", "GLANCE = Look(at=None, need=None), Look(at=0.070, need=0.1)")], SPARED, "那一眼"),
    "读不到那支标成了读得到": ([("flow", "READABLE = {w: w != BLIND for w in LOOKS}", "READABLE = {w: True for w in LOOKS}")], UNREAD, "肘的两个数"),
    "那一眼没有写进报的事": ([("layer", "self.start_checks[-1][\"glance\"], ev.info[\"glance\"] = dict(g), dict(g)", "pass")], SPARED, "报的事"),
    "没看过的也多一项": ([("layer", "if ev is not None and ev.kind == \"reposition\" and g is not None:", "if ev is not None and ev.kind == \"reposition\":\n            g = g or {}")], ("top_1", LEAVE, 1.2, {}, None), "报的事"),
    "为什么走完写进了报的事": ([("layer", "self.start_checks[-1][\"glance\"], ev.info[\"glance\"] = dict(g), dict(g)", "self.start_checks[-1][\"glance\"], ev.info[\"glance\"], ev.info[\"why\"] = dict(g), dict(g), self.repositioner.why")], SPARED, "报的事"),
    "没走完的也写进了 start_checks": ([("layer", "            g[\"step\"] = self.step\n", "            g[\"step\"] = self.step\n            self.start_checks[-1][\"glance\"] = dict(g)\n")], edges, EDGE),
    "停了又继续，再看一眼": ([("wire", "        was = self.leave_stage\n        ev = super().observe(state)\n        if was is not None:\n            r = self.repositioner\n", "        was = self.leave_stage\n        if was is not None:\n            if self.step - getattr(self, 'last_', self.step) > 3:\n                self.repositioner.glance = None\n            self.last_ = self.step\n        ev = super().observe(state)\n        if was is not None:\n            r = self.repositioner\n")], edges, EDGE),
    "落稳的 hold 没加那两个键": ([("robot", "return self.slack_added(self.slack_scene.hold(n))", "return self.slack_scene.hold(n)")], SPARED, "长度"),
    "读数那一列记晚一步": ([("wire", "self._add(elbow_reads=np.int16(n - self.seen_reads))", "self._add(elbow_reads=np.int16(getattr(self, 'old_', 0)))\n        self.old_ = n - self.seen_reads")], SPARED, "读了几次"),
}


def mutants(name):
    """→ (抓住没有, 哪几条抓住的)。没有改过的同一局要一条都不抓；跑到报错的不算抓住。"""
    quiet()
    pairs, z, rule = MUTANTS[name]
    if not callable(z) and z[-1] == "高":
        z = (*z[:-1], tall_fire())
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
A_, B_, C_ = (et.MAIN, "top_1", LOOK), (et.MAIN, "top_1", EARLY), (et.CHECK, "top_1", BLIND)
flip_ = lambda v: not v


def eye(**kw):
    """第一次移位那一眼里的某一项改掉。"""
    return meta(lambda m: m["moves"][0]["glance"].update({k: v(m["moves"][0]["glance"][k]) if callable(v) else v for k, v in kw.items()}))


told_eye = lambda **kw: meta(lambda m: next(e for e in m["events"] if e["kind"] == "reposition")["info"]["glance"].update(kw))
DATA_FAULTS = {
    **{f"S 的：{k}": v for k, v in ss.DATA_FAULTS.items() if v[0] in (ss.A_, ss.C_, ss.L_)},      # S 那些改法，照这次的核法也要抓得住
    "那一眼：第几步差一": (A_, eye(step=lambda v: v + 1), "那一眼"),
    "那一眼：升多少差末位": (A_, eye(rise=lambda v: float(up(v))), "那一眼"),
    "那一眼：余量差末位": (A_, eye(slack=lambda v: float(up(v))), "那一眼"),
    "那一眼：读得到记成读不到": (A_, eye(ok=flip_), "那一眼"),
    "那一眼：选了什么记反": (A_, eye(go=flip_), "那一眼"),
    "那一眼：整个没有记": (A_, meta(lambda m: m["moves"][0].update(glance=None)), "那一眼"),
    "为什么走完：看了够记成满步数": (A_, meta(lambda m: m["moves"][0].update(why="steps")), "那一眼"),
    "为什么走完：没有这一项": (A_, meta(lambda m: m["moves"][0].pop("why")), "那一眼"),
    "够 8 就走那支，余量没有空着": (B_, eye(slack=0.5), "那一眼"),
    "报的事里余量变了": (A_, told_eye(slack=0.2), "报的事"),
    "报的事里没有那一眼": (A_, meta(lambda m: next(e for e in m["events"] if e["kind"] == "reposition")["info"].pop("glance")), "报的事"),
    "start_checks 里没有那一眼": (A_, meta(lambda m: m["start_checks"][-1].pop("glance")), "报的事"),
    "余量那一列差末位": (A_, nudge("state_arm_slack", 40), "肘的两个数"),
    "余量那一列，开局那一行差末位": (A_, nudge("state_arm_slack", 0), "肘的两个数"),
    "读得到那一列有一行反了": (A_, lambda r: r["state_arm_slack_ok"].__setitem__(7, False), "肘的两个数"),
    "读不到那支有一行读得到": (C_, lambda r: r["state_arm_slack_ok"].__setitem__(7, True), "肘的两个数"),
    "仿真里的关节 4 变了": (A_, nudge("flat", (40, 4)), "肘的两个数"),
    "多读了一次": (A_, lambda r: r["elbow_reads"].__setitem__(3, 1), "读了几次"),
    "那一步没有读": (A_, lambda r: r["elbow_reads"].fill(0), "读了几次"),
    "够 8 就走那支读过一次": (B_, lambda r: r["elbow_reads"].__setitem__(-1, 1), "读了几次"),
    "余量那一列少一行": (A_, lambda r: r.__setitem__("state_arm_slack", r["state_arm_slack"][:-1]), "长度"),
    "没有记读了几次": (A_, lambda r: r.pop("elbow_reads"), "长度"),
    "余量那一列有空值": (A_, nudge("state_arm_slack", 9, lambda v: np.nan), "空值"),
}


@cache
def sound_one(batch, cell, way):
    x = line_of(batch, cell, way, 0)
    return x, play(task_of(x), Limb(x["scene"], plain=True, slow=0.003), ss.Goer(noise=0.02))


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
    """和旧记录比的、几支之间比的：没改过的都过，改一处都抓得住。→ [(名称, 对不对)]。"""
    quiet()
    num, out = et.rules(), []
    room = lambda bend: (lambda w: (setattr(w, "bend0", bend), w)[1])(Limb(1, plain=True, slow=0.003))
    X = {w: line_of(et.CHECK, "top_1", w, 600) for w in (LEAVE, BLIND, LOOK, EARLY)}
    R = {w: play(task_of(x), room(1.2), ss.Goer()) for w, x in X.items()}
    S = {w: et.story(R[w], X[w], REGIONS, num)[0] for w in X}
    old = play_old(task_of(X[LEAVE]), room(1.2), ss.Goer())
    t = S[LOOK].eye_looks[0]["step"]
    keep = lambda r: None

    def past(w, change=keep, side=0):
        a, b = syn.copied(R[w]), syn.copied(old)
        change((a, b)[side])
        return bool(et.against_old(a, S[w], X[w], b, REGIONS, num)[0])
    out += [(f"和旧记录，没改过的过：{w}", not past(w)) for w in X]
    out += [(f"和旧记录，{n}", past(w, g, s)) for n, w, g, s in (("退开：状态差末位", LEAVE, nudge("state_eef_quat", (3, 1)), 0), ("退开：最后一步的命令差末位", LEAVE, nudge("action_cmd", (-1, 0)), 0), ("退开：报的事变了", LEAVE, meta(lambda m: m["events"].pop()), 0), ("读不到：旧记录变了", BLIND, nudge("flat", (3, 4)), 1), ("读不到：少了一列", BLIND, lambda r: r.pop("phase"), 0),
                                                       ("看一眼：X[t] 差末位", LOOK, nudge("state_eef_pos", (t, 0)), 0), ("看一眼：第 t 步的命令差末位", LOOK, nudge("action_cmd", (t - 1, 0)), 0), ("看一眼：到那时为止采样不同", LOOK, meta(lambda m: m["samples"][0].update(hist="x")), 0), ("看一眼：第 t + 1 步的命令其实没变", LOOK, lambda r: r["action_cmd"].__setitem__(t, old["action_cmd"][t]), 0))]
    out += [("和旧记录，看一眼：X[t + 1] 不同不算", not past(LOOK, nudge("state_eef_pos", (t + 1, 0)))), ("和旧记录，该走的没有走", bool(et.against_old(R[LEAVE], S[LEAVE], dict(X[LEAVE], way=LOOK), old, REGIONS, num)[0])), ("和旧记录，不该走的走了", bool(et.against_old(R[LOOK], S[LOOK], dict(X[LOOK], way=LEAVE), old, REGIONS, num)[0]))]
    for name, cell, bend, want in (("够的", "top_1", 1.2, "够 8 就走"), ("不够的", "top_1", 0.20, "退开"), ("离开两次的", "drawer_8", (1.6, -0.30), None)):
        make = lambda way, cell=cell, bend=bend: (lambda w: (setattr(w, "bend0", bend), w)[1])(Limb(ed.CELLS[cell].scene, plain=True, slow=0.003))
        q, d = four(cell, 0, make, lambda: ss.Goer(off=0.06))
        Q = {w: et.bare(r) for w, r in q["rec"].items()}

        def between(w=None, change=keep, Q=Q, q=q):
            V = {k: syn.copied(r) if k == w else r for k, r in Q.items()}
            if w:
                change(V[w])
            return et.ways(V, q["tale"])
        bad, n = between()
        g = q["tale"][LOOK].eye_looks[0]
        out.append((f"几支之间，{name}，没改过的过", not d and not bad and (n["看一眼 离开过两次以上"] == 1 if want is None else n[f"看一眼 整局同{want}"] == 1)))
        twin = EARLY if g["went"] else LEAVE
        out += [(f"几支之间，{name}，{k}", bool(between(w, f)[0])) for k, w, f in (("开局差末位", LOOK, nudge("state_obj_pos", (0, 2, 1))), ("那一眼看的状态差末位", LEAVE, nudge("state_obj_quat", (g["step"], 1, 0))), ("那一步的命令差末位", EARLY, nudge("action_cmd", (g["step"] - 1, 3))), ("整局的最后一步差末位", LOOK if want else NOW, nudge("state_eef_pos", (-1 if want else 0, 0))), ("该一样的那支报的事不同", LOOK if want else LEAVE, meta(lambda m: m["events"][0].update(step=1))))]
        out.append((f"几支之间，{name}，岔开以后不同不算", not between({EARLY: LEAVE, LEAVE: EARLY}[twin], nudge("state_eef_pos", (g["step"] + 1, 0)))[0]))
        out.append((f"几支之间，{name}，两支换了", bool(et.ways({**Q, LEAVE: Q[EARLY], EARLY: Q[LEAVE]}, q["tale"])[0])))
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
        E, X, H, P_, W = (pool.apply_async(f) for f in (edges, exact, by_hand, pair_faults, proposals))
        C = pool.map_async(chatter, range(talks), chunksize=2)
        M, D = pool.map_async(mutants, MUTANTS, chunksize=1), pool.map_async(data_fault, DATA_FAULTS, chunksize=1)
        A, C, M, D, E, X, H, P_, W = (v.get() for v in (A, C, M, D, E, X, H, P_, W))
    flat = lambda R: [y for x in R for y in x]
    a, went = flat(x for x, _ in A), total(x for _, x in A)
    need = [f"{LOOK}：{et.WHY[k]}" for k in (et.SPARE, et.NEAR, et.FULL, et.STUCK)] + [f"{EARLY}：{et.WHY[et.RISEN]}", "离开过两次", "早走以后先抬", "早走以后里到外", "收尾：剧本走完", "收尾：handback:timeout", "收尾：handback:not_clear", "两份程序逐局相同", "没有离开、整局同现在", "看一眼 整局同退开", "看一眼 整局同够 8 就走", "看一眼 整局同两支", "看一眼 离开过两次以上",
             "岔口：收了", *(f"岔口：{k}" for k in et.LACK[:3]), *(f"档：{b}" for b in et.BINS), "岔口在第 1 次交接", "岔口在第 2 次交接", "手：两支都", "手：只有马上走", "手：只有接着抬", *(f"甲 整局 {w}" for w in (NOW, LEAVE, BLIND, LOOK)), "甲 该动 look", "甲 该动 early"]
    c, heard_ = flat(x for x, _ in C), total(x for _, x in C)
    lack = [w for w in need if not went[w]] + [w for w in ("听到 paused", "听到 unpaused", "听到 cancelled", "听到 handback", "look：spare", "look：near", "look：steps", "look：stuck", "early：risen", "look 看了、没走完", "看了，读不到") if not heard_[w]]
    miss = lambda T, R: [k for k, (ok, _) in zip(T, R) if not ok]
    told = lambda T, R: "；".join(f"{k} → {' + '.join(map(str, r))}" for k, (_, r) in zip(T, R))
    return [("乙六格四支、甲那几批，照正式的核法核；几支之间、和旧接线造的旧记录比，岔口表、两份统计程序逐局比", not a and not lack, f"{ids} 个编号；问题 {a[:3] or 0}；没走到的 {lack or '没有'}；走到了：{dict(went)}"),
            ("随便乱说：抬高 0 和原来的、那一眼不设和 S、一直读不到和 S，逐字节相同；看一眼、够 8 就走的，从状态另推都对", not c, f"{talks} 局；问题 {c[:3] or 0}；{dict(heard_)}"),
            ("“正好”的边，用能精确表示的数，和缺的、读不到的、坏的数：移位器、核对那边、另写的重算，三份都对", not X, f"不对的 {X[:4] or 0}"),
            ("边上的情形，该怎样都是手算的：只看一眼、同一步走完、第 30 步、先抬、取消、改口、停、继续、换去更低的、没退开、全跳过", not E, f"不对的 {E[:4] or 0}"),
            ("取值时刻：五种边上的情形，两份统计程序和岔口都和手算的一样；读错一步的，两份都露得出来", not H, f"{len(HAND_MADE)} 种情形、{len(MISREAD)} 种读错 × 两份；不对的 {H[:4] or 0}"),
            ("提议哪一支：32 种组合，两份程序都和手写的一样", not W, f"不对的 {W[:4] or 0}"),
            ("故意弄错一：源码改一处再跑，该抓的那一条都抓住", not miss(MUTANTS, M), f"{len(MUTANTS)} 种，没抓住的 {miss(MUTANTS, M) or 0}。{told(MUTANTS, M)}"),
            ("故意弄错二：记录被改了，该抓的那一条都抓住", not miss(DATA_FAULTS, D), f"{len(DATA_FAULTS)} 种，没抓住的 {miss(DATA_FAULTS, D) or 0}。{told(DATA_FAULTS, D)}"),
            ("和旧记录比的、几支之间比的：没改过的都过，改一处都抓得住", all(ok for _, ok in P_), f"{len(P_)} 种，不对的 {[k for k, ok in P_ if not ok] or 0}")]


def main():
    res = items()
    print("\n".join(f"{'过' if ok else '没过'} {name}" + ("" if ok else f"：{text}") for name, ok, text in res))
    if not all(ok for _, ok, _ in res):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
