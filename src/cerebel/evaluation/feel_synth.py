"""继续时把手感还回去（I）的合成检查和假记录（设计见 docs/gen2/resume_feel.md 第 6 节第 8 条和登记），不开仿真。

    python -m cerebel.evaluation.feel_synth
真的 GiveBack、Pausable、Cerebel、HoldMiddle、运行循环和记录的写法；场景和策略是假的。停的时候手指真的弹回去、手漂开几毫米、东西自己滑一点：不然换没换看不出来，门槛 0 也不会触发。
写法同 stopgo_synth：每条检查 → 问题列表（CHECKS），先在真代码上应当一个问题都没有；再把每条规矩故意弄错一次（FAULTS），同一批检查应当查得出，跑到报错的不算。
"""
import json
import os
import tempfile
from collections import Counter
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np

from cerebel.config import Config
from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
from cerebel.evaluation import feel as fl
from cerebel.evaluation import feel_design as fd
from cerebel.evaluation import feel_replay as fr
from cerebel.evaluation import feel_stats as fs
from cerebel.evaluation import pause_synth as ps
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import redirect_stats as rs
from cerebel.evaluation import stopgo as sg
from cerebel.evaluation import stopgo_b as sb
from cerebel.evaluation import stopgo_b_design as gd
from cerebel.evaluation import stopgo_b_synth as sy
from cerebel.evaluation import stopgo_synth as syn
from cerebel.evaluation.edge_synth import fresh as fresh_of
from cerebel.evaluation.handoff import Kit
from cerebel.evaluation.redirect_design import SOURCES
from cerebel.protocols import PolicyAction
from cerebel.runtime import Cerebel, StallDetector
from cerebel.runtime.pause import Pausable

PLATE_AT = 3                                                        # 假场景里盘子是第几样东西（同 specs.OBJECTS 的次序，自检里核）
VEC = {t: np.full(512, float(i), np.float32) for i, t in enumerate(ps.TEXTS)}      # 每句指令的向量各不相同：换了话看得出来


def say(bad, tag=""):
    return lambda cond, what: None if cond else bad.append(f"{tag}{what}")


# ======================================================================
# 假场景
# ======================================================================
class Scene(ps.FakeScene):
    """推的时候一根手指被顶弯，停下松了劲就弹回去，不再往前推就一直直着；手停着也慢慢漂；东西一直滑一点。#6：往前（+y）的命令够大，顶着的盘子才跟着走、才算有进展。"""

    def reset(self, init=None, seed=None, fixtures=None):
        self.bend, self.slip, self.plate, self.odd = 0.0, 0.0, 0.0, False
        return super().reset(init, seed, fixtures)

    def _state(self):
        s = super()._state()
        s["gripper_qpos"] = s["gripper_qpos"] + np.array([self.bend, 0.0])
        s["obj_pos"] = s["obj_pos"] + np.array([0.0, self.slip, 0.0])
        s["obj_pos"][PLATE_AT, 1] += self.plate
        s["site_pos"] = s["site_pos"] + self.slip
        s["fixture_qpos"] = s["fixture_qpos"] + self.slip
        return s

    def step(self, cmd):
        stop, x, on = cmd[6] == 0, self.x, self.at_plate()
        push = cmd[1] > 0.5
        if self.hold and not self.since and not stop:               # 继续以后的第一步：命令的尾数是单数还是双数
            self.odd = int(abs(cmd[0]) * 1e6) % 2 == 1
        first = on and self.x < self.from_ + 4                      # 刚碰上的那几步总会顶弯；以后要往前推才顶得弯
        self.bend = max(0.0, self.bend - 0.002) if stop or not on else min(0.0058, self.bend + 0.002) if push or first else self.bend
        self.slip += 0.0001 if stop else 0.0003
        self.plate += 0.003 if on and push and not stop else 0.0
        out = super().step(cmd)
        if self.k == fd.PUSH and not stop and on and not push:      # 顶着却没往前推：几乎没有进展
            self.x = x + 0.05
        return out

    def at_plate(self):
        return self.k == fd.PUSH and self.from_ <= self.x < self.till

    from_, till = 1e9, 1e9


class Policy:
    """动作 = 随机流里取的小数；看到手指顶弯着就往前推，没顶弯就不推、往上抬一点。"""

    def __init__(self, scene, n):
        self.scene, self.n = scene, n

    def predict_action(self, obs, generator=None):
        import torch
        a = 0.2 * torch.randn((1, self.n, 7), generator=generator)
        bent = float(obs["proprio"][0, -1, -2] + obs["proprio"][0, -1, -1])      # 两根手指对称的部分抵掉，剩下顶弯的
        a[0, :, 1] += 1.0 if bent > 0.003 else 0.0
        a[0, :, 2] += 0.0 if bent > 0.003 else 0.03
        a[0, :, 0] += float(obs["proprio"][0].sum()) * 0.001 + float(obs["fixture"][0].sum() + obs["objects"][0, :, :, 1].sum()) * 0.01      # 物体、设施也看：换错了那边的，动作会变
        a[0, :, -1] = torch.tensor([self.scene.grip_of(self.scene.x + i) for i in range(self.n)])
        return {"action": a}


class Follow:
    """离线重算假记录时代替场景：假策略要的爪子剧本，照记录里真发过的给；没发过的那几步随便给，那几步不比。"""
    x = 0

    def __init__(self, rec):
        t, T, self.out = rec["meta"]["t"], len(rec["action_cmd"]), []
        for i in np.flatnonzero(rec["sampled"]).tolist():
            stop = t if i < t else T
            self.out += [float(v) for v in rec["fed_action"][:, 6]] if i == t + fd.HOLD else [float(rec["action_policy"][j, 6]) if j < stop else 0.0 for j in range(i, i + fd.CHUNK)]

    def grip_of(self, _):
        return self.out.pop(0)


def kit_of(scene):
    import torch
    cfg = Config()
    return Kit(Policy(scene, cfg.n_action_steps), cfg, lambda s: torch.from_numpy(VEC[s].copy()), None, dict(zip(ps.TEXTS, ps.GOALS)), {}, LIBERO_OSC_ACTIONS)


def scene_of(k, e, need=None):
    """按 (指令, 编号) 编的剧本：要走多远才成立；#6 从哪儿起顶着盘子。都是轨迹的函数，所以几支到停点为止相同。"""
    r = np.random.default_rng([281, k, e])
    need = need or (r.uniform(20, 330) if k == fd.PUSH else r.uniform(60, 330))
    push = lambda s: (np.array([0.0003, 0, 0.0002]) if s.hold > 0 and s.since == 0 else np.zeros(3), np.array([0, 0, 0.0002]) if s.hold > 0 and s.since == 0 else np.zeros(3))
    fussy = r.random() < 0.15                                       # 有几局停过以后做不做得成，看第一步命令的尾数：C、E 各有输赢
    s = Scene(k, lambda s: s.x >= need and not (fussy and s.odd), push=push, touch=lambda s: [(ps.L, f"{fd.PLATE}_main")] if s.at_plate() and s.bend > 0 else [(ps.PALM, "wooden_cabinet_1_cabinet_top")] if s.x < 5 else [])
    s.from_, s.till = r.uniform(3, 90), 1e9 if r.random() < 0.8 else r.uniform(60, 200)
    return s


def play(task, scene=None, cls=fl.GiveBack):
    """→ 一个假记录，走真的 run_basic。"""
    scene = scene or scene_of(task["instr"], task["episode"])
    log = ps.SynLog(scene)
    r, full = fl.run(scene, kit_of(scene), task, ps.TEXTS[scene.k], ps.GOALS, None, log=log, cls=cls)
    rec = {**log.arrays({**task, **{a: b for a, b in r.items() if a not in task}}), **full}
    return dict(rec, meta=json.loads(str(rec["meta"])))


def play_old(task, scene):
    """旧的那一批怎么跑的：原来的 Pausable，不记喂了什么。"""
    log = ps.SynLog(scene)
    rec = log.arrays({**task, **{a: b for a, b in sg.run_basic(scene, kit_of(scene), task, ps.TEXTS[scene.k], ps.GOALS, None, log=log).items() if a not in task}})
    return dict(rec, meta=json.loads(str(rec["meta"])))


def task_of(arm, t, k=fd.PUSH, e=0, **more):
    return fd._task(arm, k, e, t, **more)


@cache
def fresh():
    class Fresh(dict):
        def __missing__(self, seed):
            self[seed] = fresh_of(seed)
            return self[seed]
    return Fresh()


# ======================================================================
# 一个停点，几支都走
# ======================================================================
def arms(scene, t, k=fd.PUSH, e=0):
    return {w: play(task_of(w, t, k, e), scene()) for w in "ACDE"}


def feeds(rec, at=...):
    return fr.feeds_check(rec, VEC[ps.TEXTS[rec["meta"]["instr"]]], None, Config(), at)


def group(R):
    """同编号的几支照正式的核法核一遍；停点照记录里的，不查随机表。"""
    t, k = R["A"]["meta"]["t"], R["A"]["meta"]["instr"]
    U = np.zeros((len(fd.CAPS), fd.MANY))
    U[k, R["A"]["meta"]["episode"]] = (t - 0.5) / fd.CAPS[k]
    return fs.group_check(R, U, True, fresh())[1] + [f"{w} {x}" for w, r in R.items() for x in feeds(r)]


def stopping():
    """停、继续：第 1 步就停、停在一块的各处、t 是 8 的倍数、停在快到上限的时候。换过的正好是继续以后那一次；喂的和另拼的逐位相同；真的历史没有变；E 的手感真的不一样；停完以前 E 和 C 逐位相同；D 和 A 在 8 的倍数整条相同。"""
    bad = []
    for t in (1, 2, 7, 8, 33, 40, 100, 173, 180):
        for k in (fd.PUSH, 5):
            if t > fd.CAPS[k]:
                continue
            def make(k=k):
                s = scene_of(k, 3, need=1e9)
                s.from_ = 1.0
                return s
            R = arms(make, t, k)
            ok = say(bad, f"#{k} 第 {t} 步停：")
            x = group(R if k == fd.PUSH else {w: r for w, r in R.items() if w != "D"})
            ok(not x, f"{x[:3]}")
            e, c = R["E"]["meta"], R["C"]["meta"]
            ok([y["step"] for y in e["feeds"] if y["lent"]] == [t + fd.HOLD + 1] and e["stops"][0]["used"] and not any(y["lent"] for w in "ACD" for y in R[w]["meta"]["feeds"]), f"换过的 {[y['step'] for y in e['feeds'] if y['lent']]}")
            ok(e["stops"][0]["mm"] > 0 and c["stops"][0]["mm"] > 0 and (t < 5 or R["E"]["fed_proprio"].tobytes() != R["C"]["fed_proprio"].tobytes()), "停的时候手没有变：这个假场景看不出换没换")
            ok(all(y["hist"] == rs.history_digest(R["E"], y["step"]) for y in e["samples"]), "真的历史被改过")
            ok(all(R["E"][f"fed_{y}"].tobytes() == R["C"][f"fed_{y}"][[-1, -1]].tobytes() for y in ("objects", "sites", "fixture")), "物体、设施不是两份现在的")
            if k == fd.PUSH and t >= 8:                             # 顶着盘子停的：现在的继续不往前推，还了手感就推
                a = {w: fs.row_of(R)["chunk"][w][1] for w in "CDE"}
                ok(a["E"] > 300 > 100 > a["C"] and abs(a["D"] - a["E"]) < 60, f"第一口往前 {a}")
    return bad


def limits():
    """挪太多：直线、转角各超一次，都不换，整条和 C 一样；门槛正好等于算出来的那个数，照换；小一点点，不换；门槛 0 不换。"""
    bad = []
    make = lambda: scene_of(fd.PUSH, 3, need=1e9)
    c = play(task_of("C", 33), make())
    row = play(task_of("E", 33), make())["meta"]["stops"][0]
    far, turn = row["mm"] / 1000, row["deg"]
    far = next(x for x in (far, np.nextafter(far, 1), np.nextafter(far, 0)) if 1000 * float(x) == row["mm"])
    exact = float(np.linalg.norm(c["state_eef_pos"][33 + fd.HOLD] - c["state_eef_pos"][33]))
    say(bad)(abs(exact - far) < 1e-15, "手挪了多少，记的和另算的不同")
    for name, kw, used in (("正好等于", {"far": exact}, True), ("小一点点", {"far": float(np.nextafter(exact, 0))}, False), ("门槛 0", {"far": 0.0}, False), ("转角正好等于", {"turn": turn}, True), ("转角小一点点", {"turn": float(np.nextafter(turn, 0))}, False)):
        cls = type("G", (fl.GiveBack,), {"turn": kw.get("turn", fd.TURN)})
        e = play(task_of("E", 33, **({"far": kw["far"]} if "far" in kw else {})), make(), cls)
        s = e["meta"]["stops"][0]
        say(bad, f"{name}：")(s["used"] == used and s["why"] == (None if used else fs.FAR) and any(x["lent"] for x in e["meta"]["feeds"]) == used, f"{s}")
        if not used:
            say(bad, f"{name}：")(not fs.alike(e, c), f"没有换，却和 C 不同 {fs.alike(e, c)}")
        x = feeds(e, 33 + fd.HOLD if used else None)
        say(bad, f"{name}：")(not x, f"{x[:2]}")
    return bad


# ======================================================================
# 连着说几句
# ======================================================================
def talk(words, n=260, far=fd.FAR, on=True, reset=None):
    """words：{第几步做完以后: [(哪种话, 说什么)]}。reset：第几步做完以后重置，从头再走一遍。→ [(每段的逐步 State, 每次采样记下的)], 停那一层"""
    scene = scene_of(fd.PUSH, 3, need=1e9)
    scene.from_ = 1.0
    kit, ctl = kit_of(scene), scene.control_spec
    tap = fl.Tap(kit.policy, lambda step: False)
    inner = Cerebel(tap, kit.cfg, kit.encode, lambda s: False, stall=StallDetector(), max_instr_steps=10 ** 6)
    mid = tap.mid = fl.GiveBack(inner, max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit, spec=scene.state_spec, atoms=kit.goals)
    mid.on, mid.far, out = on, far, []

    def begin():
        out.append(([scene.reset()], []))
        tap.rows = out[-1][1]
        mid.reset(out[-1][0][0], 7)
        mid.set_instruction(ps.TEXTS[1])
    begin()
    adapter, k = ControlAdapter(LIBERO_OSC_ACTIONS, ctl), 0
    for i in range(1, n + 1):
        S, k = out[-1][0], k + 1
        cmd = mid.act()
        assert isinstance(cmd, PolicyAction) or mid.own
        cmd = adapter(cmd, S[-1])
        mid.sent(cmd)
        S.append(scene.step(cmd))
        mid.observe(S[-1])
        while mid.more() is not None:
            pass
        for kind, text in words.get(i, ()):
            mid.set_instruction(text) if kind == "say" else mid.command(kind, text)
        if i == reset:
            begin()
    return out, mid


P, G, X, C = ("pause", None), ("unpause", None), ("switch", ps.TEXTS[2]), ("cancel", None)
NEW = ("say", ps.TEXTS[3])
TALKS = (                                                           # (名字, 说什么, {第几步以后的那次采样: 手该是第几步停的}, 每次停为什么没换)
    ("停、继续", {20: [P], 100: [G]}, {100: 20}, [None]), ("停着又说停，不覆盖", {20: [P], 50: [P], 100: [G]}, {100: 20}, [None]), ("继续一步又停，重新存", {20: [P], 100: [G], 101: [P], 181: [G]}, {100: 20, 181: 101}, [None, None]),
    ("同一步说继续又说停", {20: [P], 100: [G, P], 160: [G]}, {160: 20}, [None]), ("停不满就说继续，等满了才动", {20: [P], 25: [G]}, {40: 20}, [None]), ("停、换话", {20: [P], 100: [X]}, {}, ["换了话"]), ("换不成，仍然停着，再继续", {20: [P], 60: [("switch", "没有这句")], 100: [G]}, {100: 20}, [None]),
    ("停、换话、再停、继续", {20: [P], 100: [X], 130: [P], 210: [G]}, {210: 130}, ["换了话", None]), ("停、取消、再说新的", {20: [P], 60: [C], 70: [NEW]}, {}, ["取消了"]), ("取消以后又停、继续，没有活", {20: [P], 60: [C], 70: [P], 100: [G]}, {}, ["取消了", "停的时候不在照策略做"]),
    ("停、取消、说新的、停、继续", {20: [P], 60: [C], 70: [NEW], 90: [P], 150: [G]}, {150: 90}, ["取消了", None]), ("第 1 步就停", {1: [P], 81: [G]}, {81: 1}, [None]), ("t 是 8 的倍数", {8: [P], 88: [G]}, {88: 8}, [None]), ("停两次，都继续", {30: [P], 110: [G], 150: [P], 230: [G]}, {110: 30, 230: 150}, [None, None]))


def words():
    """连着说：停着又停、继续一步又停、同一步继续又停、换话、换不成、取消、再说新的、第 1 步就停。换过的正好是那几次，喂的和另拼的逐位相同，别的采样全是真的；存着的用完、换了、取消了就没有了。重置以后从头来，不带旧的。"""
    bad = []
    for name, w, want, why in TALKS:
        for far in (fd.FAR, 0.0):                                   # 挪太多的那一支：一次都不换
            (seg,), mid = talk(w, far=far)
            hold(say(bad, f"{name}{'（门槛 0）' if not far else ''}："), seg, want if far else {}, mid, [x if far or x else fs.FAR for x in why])
        (seg,), mid = talk(w, on=False)
        hold(say(bad, f"{name}（开关关着）："), seg, {}, mid, [x or fs.OFF for x in why])
    segs, mid = talk({20: [P]}, n=200, reset=60)                    # 停着的时候重置
    hold(say(bad, "停着重置，旧的那段："), segs[0], {}, None, None)
    hold(say(bad, "停着重置，新的那段："), segs[1], {}, mid, [])
    segs, mid = talk({20: [P], 100: [G], 130: [P]}, n=300, reset=150)
    hold(say(bad, "继续过、又停着重置，新的那段："), segs[1], {}, mid, [])
    return bad


def hold(ok, seg, want, mid, why):
    """一段：每次采样喂的和另拼的比；want：{第几步以后的采样: 手是第几步停的}。"""
    S, rows = seg
    row = lambda i: S[max(i, 0)]
    for x in rows:
        s = x["step"] - 1
        t = want.get(s)
        frames = [row(s - 1), row(s)] if t is None else [{**row(s), **{k: row(j)[k] for k in fr.HANDS}} for j in (t - 1, t)]
        vec = next((v for v in VEC.values() if x["instruction"] == fl.digest(np.tile(v, (2, 1)))), None)
        ok(vec is not None, f"第 {s} 步以后采样，指令向量不对")
        if vec is None:
            return
        o = fr.fed(frames, vec, None, Config())
        d = [k for k in o if x[k] != fl.digest(o[k])]
        ok(not d and x["lent"] == (t is not None), f"第 {s} 步以后采样，{'该换' if t is not None else '不该换'}，不同的 {d}")
    ok(set(want) <= {x["step"] - 1 for x in rows}, f"该换的 {sorted(want)} 没有采到")
    if mid is not None:
        ok([x["why"] for x in mid.stops] == why, f"每次停为什么没换 {[x['why'] for x in mid.stops]}，应为 {why}")
        ok([x["used"] for x in mid.stops] == [x is None for x in why], f"换没换 {[x['used'] for x in mid.stops]}")
        ok(mid.lend is None and mid.kept is None, "还留着旧的两帧")


# ======================================================================
# 拿起、停住、放、抬手、移位、开炉子：整串
# ======================================================================
def soft(world):
    """给整串的假场景也加上：手指被顶弯、停下弹回去，手停着漂开一点，别的东西滑一点。"""
    cls = type(world)

    class Soft(cls):
        ease = slide = 0.0

        def _state(self):
            s = super()._state()
            s["gripper_qpos"] = s["gripper_qpos"] + np.array([0.004 * (1 - self.ease), 0.0])
            s["eef_pos"] = s["eef_pos"] + np.array([0.0, 0.0, 0.002 * self.ease])
            s["obj_pos"][1:, 1] += self.slide
            return s

        def step(self, cmd):
            self.ease = min(1.0, self.ease + 0.1) if cmd[6] == 0 else max(0.0, self.ease - 0.05)
            self.slide += 0.0002
            return super().step(cmd)
    world.__class__ = Soft
    return world


def chain(k, e):
    """整串里停一次、再继续 → (记录, 每次采样记下的, 停那一层)。"""
    w = soft(sy.chain_world(k, e))
    kit = base.kit_of(w)
    kit.policy = tap = fl.Tap(syn.Still(w, kit.cfg.n_action_steps))
    kit.regions = {**kit.regions, pd.STOVE: sy.REGION}

    def layer(ex, **kw):
        tap.mid = fl.GiveBack(ex, **kw)
        tap.mid.on = True
        return tap.mid
    task, log = gd._chain("C", k, e, gd.stops("chain")[gd.key(k, e)]), sy.ChainLog(w)
    with mock.patch.object(sg, "Pausable", layer):
        rec = log.record(dict(task, **sb.run_chain(w, kit, task, None, log)))
    return rec, tap.rows, tap.mid


def stages(n=26):
    """整串里停在各个阶段：照策略做的时候停，继续以后第一口换；停着等、停满、抬手、移位的时候停，一次都不换；没拿稳、交还了的也不换。喂的和另拼的逐位相同。"""
    bad, went = [], Counter()
    for k in SOURCES:
        for e in range(n):
            rec, rows, mid = chain(k, e)
            ok, t, m = say(bad, f"整串 {k} 的 {e} 号："), rec["meta"]["t"], rec["meta"]
            on = any(x["kind"] == "unpaused" for x in m["layer"])
            if not mid.stops:                                       # 还没到停点就结束了
                went["没停成"] += 1
                continue
            phase = mid.stops[0]["phase"]
            want = t + fd.HOLD if on and phase == "act" else None
            went[phase if on else "交还"] += 1
            for x in rows:
                s = x["step"] - 1
                at = lambda i, rec=rec: {y: rec[f"state_{y}"][max(i, 0)] for y in (*fr.HANDS, *fr.THINGS)}
                frames = [at(s - 1), at(s)] if s != want else [{**at(s), **{y: at(j)[y] for y in fr.HANDS}} for j in (t - 1, t)]
                o = fr.fed(frames, np.zeros(512, np.float32), None, Config())
                d = [y for y in o if x[y] != fl.digest(o[y])]
                ok(not d and x["lent"] == (s == want), f"停在 {phase}，第 {s} 步以后采样，不同的 {d}，换了 {x['lent']}")
            ok(want is None or want in {x["step"] - 1 for x in rows}, f"停在 {phase}，继续以后没有采样")
            ok(all(y["hist"] == rs.history_digest(rec, y["step"]) for y in m["samples"]), "真的历史被改过")
            ok(mid.kept is None and mid.lend is None and mid.stops[0]["used"] == (want is not None), f"停在 {phase}，继续了 {on}：{mid.stops}")
    lack = {"act", "wait", "rest", "lift", "reposition", "交还"} - set(went)
    say(bad)(not lack, f"没走到 {lack}：{dict(went)}")
    return bad


# ======================================================================
# 数法
# ======================================================================
def toy(T=200, t=20, arm="C", ok=None, up=None, touch=(), q=None, plate=0.002):
    """手写的一个记录：只有数法要的几列。ok：谓词从第几个环境步起成立。up：{第几步: 手比平时高多少}。touch：碰着盘子的步。"""
    z = np.full(T + 1, 1.0)
    for s, v in (up or {}).items():
        z[s:] = 1.0 + v
    P = np.zeros((T + 1, 3))
    P[:, 2], P[:, 1] = z, 0.003 * np.arange(T + 1)
    obj = np.zeros((T + 1, 4, 3))
    obj[:, PLATE_AT, 1] = plate * np.arange(T + 1)
    own = np.zeros(T, np.int8)
    own[t: t + fd.HOLD] = -1 if arm in "CE" else 0
    if ok is not None:
        own[ok - 1:] = 1
    task = np.cumsum(own != -1)
    names = ["gripper0_finger", f"{fd.PLATE}_main", "table", "robot0_link7"]
    rows = sorted({(s - 1, 0, 1) for s in touch} | {(s, 0, 2) for s in range(T)} | {(s, 1, 3) for s in range(0, T, 7)})
    return {"own": own, "task": task, "state_eef_pos": P, "state_obj_pos": obj, "state_gripper_qpos": np.zeros((T + 1, 2)) if q is None else q, "cap_bodies": np.array(names), "cap_contact_step": np.array([r[0] for r in rows]), "cap_contact_body": np.array([r[1:] for r in rows], np.int16),
            "meta": {"t": t, "arm": arm, "first": None if ok is None else int(task[ok - 1]), "state_objects": ["a", "b", "c", fd.PLATE]}}


def counting():
    """数法的手算例子：手抬离（截止用逐步记录里的行，不是任务步）、手指走回一半、碰没碰、第一口走了多少。"""
    bad = []
    a, L = 100, lambda ok=None, up=None, touch=(), T=200: fs.lifted(toy(ok=ok, up=up, touch=touch, T=T), 100)
    ok = say(bad, "手抬离：")
    ok(L(up={120: 0.031}) == "抬离" and L(up={120: 0.0299}) == "都没有", "3 厘米的线")
    ok(L(up={160: 0.05}) == "抬离" and L(up={161: 0.05}) == "都没有", "60 步以内")
    ok(L(up={101: 0.05}) == "抬离" and fs.lifted(toy(up={101: 0.05, 103: 0.0}), a) == "都没有", "最近三步要都在继续以后")
    ok(L(up={120: 0.05}, touch=range(100, 161)) == "都没有" and L(up={120: 0.05}, touch=range(100, 123)) == "抬离" and L(up={120: 0.05}, touch=(158,)) == "抬离", "这一步和前两步都没碰着")
    ok(L(ok=130, up={129: 0.05}) == "抬离" and L(ok=130, up={130: 0.05}) == "先做成" and L(ok=161) == "都没有" and L(T=159) == "提早结束", "做成以后不算，提早结束的分开")
    r = toy(ok=150, up={140: 0.05})                                 # 任务步是 70：直接拿它比，第 101 步以后就全没有了
    ok(r["meta"]["first"] == 70 and fs.done_row(r) == 150 and fs.lifted(r, a) == "抬离", "截止要用逐步记录里的那一行")
    ok = say(bad, "手指：")
    q = np.zeros((201, 2))
    q[:, 0], q[20:, 1] = 0.02, -0.02
    q[21:101, 1] = -0.026
    ok(fs.bent_again(toy(q=q)) == 1, "继续以后第一步就回来")
    q[101:, 1] = np.where(np.arange(101, 201) < 130, -0.0231, -0.0229)
    ok(fs.bent_again(toy(q=q)) == 30 and fs.bent_again(toy(q=q, ok=130)) == "没有" and fs.bent_again(toy(q=q, ok=131)) == 30, "走回一半，第一次做成以前")
    q[21:, 1] = -0.0209
    ok(fs.bent_again(toy(q=q)) == "没弹开", "不到 1 毫米不算")
    ok = say(bad, "别的：")
    ok(fs.touching(toy(touch=(20, 33))) == {20, 33} and fs.touching(toy()) == set(), "碰没碰盘子：碰别的、别的部位碰盘子都不算")
    x, y = fs.went(toy(), 100), fs.went(toy(T=105), 100)
    ok(x["n"] == 8 and abs(x["hand"] - 24) < 1e-9 and abs(x["plate"] - 16) < 1e-9 and y["n"] == 5 and abs(y["hand"] - 15) < 1e-9, f"{x}，{y}")
    ok(fs.slid(toy())[1] == fd.PLATE and abs(fs.slid(toy())[0] - 160) < 1e-9, "东西挪了多少")
    # 判据的手算例子：#6 的 60 个接触组、每个起点至少 1 个，E 全成、C 全不成
    row = lambda k, e, c, d, touch=True: {"instr": k, "episode": e, "start": e % fd.STARTS, "alive": True, "touch": touch and k == fd.PUSH, "success": {"A": True, "C": c, "D": True, "E": d}}
    R = [row(fd.PUSH, e, e % 4 != 0, True) for e in range(200)] + [row(fd.PUSH, e, True, False, False) for e in range(200, 260)] + [row(k, e, e % 10 != 0, e % 10 != 0) for k in fd.REST for e in range(50)]
    p = fs.picks()
    c, g, z = fs.contrast(R, "E", "C", p, [fd.PUSH], fs.contact), fs.contrast(R, "E", "C", p, [fd.PUSH]), fs.contrast(R, "E", "C", p, fd.REST)
    ok((c["n"], c["won"], c["lost"], c["exact"]) == (200, 50, 0, [1, 4]) and c["ci"][0] > 0 and g["exact"] == [-1, 26] and z["exact"] == [0, 1] and z["ci"] == [0.0, 0.0] and len(z["each"]) == 10, f"{c['exact']}，{g['exact']}，{z['exact']}")
    ok(fs.contrast(R, "E", "C", p, [fd.PUSH], lambda r: False) is None, "一对都没有的，不算")
    return bad


CHECKS = (("停、继续", stopping), ("挪太多", limits), ("连着说几句", words), ("整串里停在各个阶段", stages), ("数法", counting))


# ======================================================================
# 每条规矩故意弄错一次
# ======================================================================
def _lend(f):
    """继续以后，把要喂的两帧改掉。f(停那一层, 停以前的两帧, 现在的) → 两帧。"""
    def make(real):
        def unpause(self):
            kept = self.kept
            real(self)
            if self.lend is not None:
                self.lend = f(self, kept, fl.frame(self.core.hist.frames[-1]))
        return unpause
    return make


def _twice(real):
    """换了两口。"""
    def look(self):
        keep = self.lend
        out = real(self)
        if keep is not None and not getattr(self, "again", False):
            self.lend, self.again = keep, True
        return out
    return look


def _dirty(real):
    """把真的历史也改了。"""
    def unpause(self):
        real(self)
        if self.lend is not None:
            self.core.hist.frames.clear()
            self.core.hist.frames.extend(self.lend)
    return unpause


def _stale(real):
    """旧的两帧留到下一次停：存过就不再重新存。"""
    def pause(self, voided):
        old = getattr(self, "first", None)
        real(self, voided)
        if self.kept is not None:
            self.first = old or self.kept
            self.kept = self.first
    return pause


def _switch_too(real):
    """换成了别的话，第一口也换。"""
    def switch(self, text, voided):
        kept = self.kept
        real(self, text, voided)
        if kept is not None and self.mode == "run":
            now = fl.frame(self.core.hist.frames[-1])
            self.lend = [{**now, **{k: f[k] for k in fl.HAND}} for f in kept]
    return switch


def _keeps_after_reset(real):
    def reset(self, state, seed):
        kept = self.kept
        real(self, state, seed)
        if kept is not None:
            self.lend = kept
    return reset


def _careless(real):
    """挪太多还换。"""
    def unpause(self):
        keep, self.far, self.turn = (self.far, self.turn), 1e9, 1e9
        try:
            real(self)
        finally:
            self.far, self.turn = keep
    return unpause


def _strict(real):
    """正好等于门槛的，也当成挪太多。"""
    def unpause(self):
        keep, self.far, self.turn = (self.far, self.turn), float(np.nextafter(self.far, -1)), float(np.nextafter(self.turn, -1))
        try:
            real(self)
        finally:
            self.far, self.turn = keep
    return unpause


class Any:
    """和哪个阶段比都相等。"""

    def __eq__(self, x):
        return True

    __hash__ = None


def _task_steps(real):
    """数抬离时，截止直接拿 first（任务步）。"""
    def lifted(r, a):
        with mock.patch.object(fs, "done_row", lambda r: r["meta"]["first"]):
            return real(r, a)
    return lifted


swap = lambda name, make: lambda: mock.patch.object(fl.GiveBack, name, make(getattr(fl.GiveBack, name)))
FAULTS = (                                                          # (弄错的规矩, 怎么弄错)
    ("物体也换成停以前的", swap("_unpause", _lend(lambda m, kept, now: kept))), ("手的读数没有换", swap("_unpause", _lend(lambda m, kept, now: [now, now]))), ("只换了手指", swap("_unpause", _lend(lambda m, kept, now: [{**now, "gripper_qpos": f["gripper_qpos"]} for f in kept]))), ("换了不止一口", swap("look", _twice)),
    ("停在移位、抬手、停着等时也换", lambda: mock.patch.object(fl, "ACT", Any())), ("两帧次序反了", swap("_unpause", _lend(lambda m, kept, now: m.lend[::-1]))), ("把真的历史也改了", swap("_unpause", _dirty)), ("旧的两帧留到下一次停", swap("_pause", _stale)), ("换了话也换第一口", swap("_switch", _switch_too)), ("重置以后还留着", swap("reset", _keeps_after_reset)),
    ("挪太多还换", swap("_unpause", _careless)), ("正好等于门槛也不换", swap("_unpause", _strict)), ("数抬离时把任务步当成了环境步", lambda: mock.patch.object(fs, "lifted", _task_steps(fs.lifted))))


def caught(i):
    """弄错第 i 种 → {哪条检查: (问题几个, 第一个)}。跑到报错的单列，不算查出。"""
    out, broke = {}, []
    with FAULTS[i][1]():
        for name, f in CHECKS:
            try:
                bad = f(8) if f is stages else f()
            except Exception as e:
                broke.append(f"{name}：{type(e).__name__}：{e}")
                continue
            if bad and not (f is stages and len(bad) == 1 and "没走到" in bad[0]):
                out[name] = (len(bad), str(bad[0])[:200])
    return out, broke


def run_check(name):
    return name, dict(CHECKS)[name]()


def items(jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。"""
    with Pool(jobs or min(14, os.cpu_count()), initializer=syn._threads) as pool:
        a, b = pool.imap(run_check, [n for n, _ in CHECKS], chunksize=1), pool.imap(caught, range(len(FAULTS)), chunksize=1)
        checks, faults = dict(a), list(b)
    out = [(name, not checks[name], f"{(f.__doc__ or '').split(chr(10))[0].strip()}有问题的 {len(checks[name])} 个 {checks[name][:2] or ''}") for name, f in CHECKS]
    missed = [FAULTS[i][0] for i, (x, _) in enumerate(faults) if not x]
    out.append(("每条规矩故意弄错一次，都查得出", not missed, f"{len(FAULTS)} 种，没查出的 {len(missed)} 种 {missed or ''}。各由哪条查出：" + "；".join(f"{FAULTS[i][0]} → {'、'.join(x) or '没有'}{'（另有报错）' if e else ''}" for i, (x, e) in enumerate(faults))))
    return out


def main():
    res = items()
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"I 的合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    from cerebel.envs.libero.specs import OBJECTS
    assert OBJECTS[PLATE_AT] == fd.PLATE and Pausable.__name__ == "Pausable" and Path(tempfile.gettempdir()).exists()
    main()
