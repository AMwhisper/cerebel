"""停、继续、换、取消 · 甲的合成检查（设计见 docs/gen2/stop_go.md 第 8 节第 1 条），不开仿真。假状态，真执行器：Cerebel、HoldMiddle、SkillMiddle、SlotMiddle 外面套 Pausable。

    python -m cerebel.evaluation.stopgo_synth
假场景沿用 adopt_synth、memory_synth 的，改了一处：这一层自己发停住命令的那些步，剧本的钟也停（手照样听命令）。所以停过再继续，剧本接着原来的地方走，好和"另写的时间线"比。
时间线（flow_line、pair_line）不看执行器：照剧本推算每一步该在哪个阶段、手是什么状态、什么时候报什么、哪几件做完、哪几件没做。
每条检查写成"→ 问题列表"的函数（CHECKS）。items() 先用在真代码上，应当一个问题都没有；再把每种规矩故意弄错一次（FAULTS），同一批检查应当查得出，并写明是哪几条查出来的。
"""
import json
import os
import tempfile
import types
from contextlib import contextmanager
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter
from cerebel.evaluation import adopt_synth as ad
from cerebel.evaluation import edge_synth as es
from cerebel.evaluation import memory_synth as ms
from cerebel.evaluation import pause_synth as ps
from cerebel.evaluation import pickwait as pw
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import pickwait_synth as base
from cerebel.evaluation import refuse_synth as rf
from cerebel.evaluation import retreat_synth as rs
from cerebel.evaluation import stopgo as sg
from cerebel.evaluation.adopt_synth import PLATE, TOP, X
from cerebel.evaluation.edge_synth import WITH, WITHOUT
from cerebel.evaluation.memory_design import BOWL, ORDER, STOVE
from cerebel.evaluation.redirect_design import TEXT
from cerebel.evaluation.stopgo_design import BEFORE
from cerebel.protocols import CONTINUE, Command, EefDelta
from cerebel.runtime import Repositioner, StallDetector, loop, pause, pickwait, run_episode, skills
from cerebel.runtime.cards import CardStore
from cerebel.runtime.pause import Pausable
from cerebel.runtime.pickwait import HoldMiddle, SlotMiddle
from cerebel.runtime.skills import SkillMiddle, run_skill_episode

STAY, GO, SWAP, DROP = "pause", "unpause", "switch", "cancel"
FIRE = pd.STOVE                                                     # 打开炉子
ON, F0, PICKED, ASKED, CLOSE_AT, OPEN_AT, PLACED, LIT = X.steps, 20, 30, 100, 15, 125, 120, 260      # 抬手几步；剧本：抓到、报拿稳、答话、第一次合爪、第一次张爪、碗放到了、炉子开了
REST, HOLD10 = 60, 10
QUESTION = pd.QUESTION


# ======================================================================
# 假场景、假策略、照剧本说话
# ======================================================================
class Still:
    """照样从随机流里取数，可是手不动：停过再继续，位置和没停过时一样。爪子照剧本。"""

    def __init__(self, world, n):
        self.world, self.n, self.calls = world, n, []

    def predict_action(self, obs, generator=None):
        import torch
        self.calls.append(self.world.t)
        a = torch.randn((1, self.n, 7), generator=generator) * 0
        a[0, :, -1] = torch.tensor([self.world.sc.grip(self.world.t + i + 1) for i in range(self.n)])
        return {"action": a}


class World(rs.World):
    """frozen()：这一步是不是由外面那层停着 → 剧本的钟不走。during(k)：停的第 k 步，碗高和开度改成什么。slow()：为真时手起步慢（停过以后又从静止起步）。more：另加的几句指令 → 剧本第几步成立。"""

    def __init__(self, sc, lid=None, during=None, more=None):
        super().__init__(sc, lid)
        self.more = more or {}
        self.during, self.frozen, self.slow, self.k, self.run = during, lambda: False, lambda: False, 0, 0

    def _state(self):
        s = super()._state()
        if self.k and self.during:
            up, w = self.during(self.k)
            s["obj_pos"][0, 2], s["gripper_qpos"] = self.sc.z0 + up, np.array([w / 2, -w / 2])
        return s

    def step(self, cmd):
        z = self.p[2]
        if self.frozen():
            self.k, self.run = self.k + 1, 0
            self.cmds.append(np.array(cmd))
            self.p = self.p + np.clip(cmd[:3], -1, 1) * 0.05
            self.R = Rotation.from_rotvec(np.asarray(cmd[3:6], float) * 0.5) * self.R
            return self._state()
        if self.during is not None and self.k:
            self.k = 0
        out = super().step(cmd)
        if self.slow():                                             # 前 3 步不动，之后每步 3.2 毫米：20 步够 5 厘米，中间停过、只剩几步就不够
            self.run += 1
            self.p[2] = min(self.p[2], z + (0.0032 if self.run > 3 else 0.0))
            out = self._state()
        return out

    def check(self, goal):
        return bool(self.more[goal](self.t)) if isinstance(goal, str) else super().check(goal)


def script(up=None, wide=None, grip=None, preds=None, z0=0.9, opens=OPEN_AT):
    return base.Script(up=up, wide=wide, grip=grip or (lambda t: 1.0 if CLOSE_AT <= t < opens else -1.0), preds={5: base.late(PLACED), 8: base.late(LIT), **(preds or {})}, z0=z0)


@cache
def cards(root):
    """教过的口令和卡片在哪。只教一次，由 items() 在开进程之前教好，别的进程只读：几个进程同时写同一张卡片会互相踩。"""
    up, store = Path(root) / "upper.json", Path(root) / "cards"
    return (up, store) if up.exists() else es.teach(Path(root))


def shot(m):
    """执行器和里面每一层此刻的每一项。"""
    out = {}
    while m is not None:
        out.update({f"{type(m).__name__}.{k}": rf.freeze(v) for k, v in vars(m).items() if k not in ("inner", "policy", "encode", "is_done", "_ask", "_inner_done", "cfg", "name_emb", "store", "check")})
        m = vars(m).get("inner")
    return out


MAY = {"state", "hist", "step"}                                     # 停着时只许这三样变


class Run:
    """says = {剧本第几步之后: [说什么]}；after = {收到什么事: 接着说什么}；stops = {第几个环境步之后: [(四种话, 换成什么)]}；press 同 stops，但在那一步走到一半时喊（环境动了，结果还没交给执行器）。
    暂停的时候，says 等到没停了再说（now=True 的照说，用来试按钟点来的旧回答）。"""

    def __init__(self, way, says, after=None, stops=None, press=None, until=340, root=None, sc=None, lid=None, during=None, slow=False, lift=X, freeze=False, stale=False, wrap=True, region=ad.LOW, regions=None, carrier=TEXT[1], limits=None, more=None, guard=False):
        self.guard = guard                                          # Pausable 的开关：没停的时候也看手里有什么
        self.way, self.world = way, World(sc or script(), lid, during, more)
        kit = base.kit_of(self.world)
        kit.goals.update({k: k for k in more or {}})
        kit.policy = Still(self.world, kit.cfg.n_action_steps)
        self.kit, w = kit, self.world
        kw = {} if limits is None else {"limits": limits}
        self.inner = inner = pw.Recorded(kit.policy, kit.cfg, kit.encode, lambda t: w.check(kit.goals[t]), stall=StallDetector(), start_regions={**kit.regions, FIRE: region, **(regions or {})}, repositioner=Repositioner(), done_hold=10,
                                         pick=pd.PICK, carrier=carrier, i_obj=0, places=TEXT.values(), max_pos=0.05, max_rot=0.5, lift_off=lift, **kw)
        if more:
            inner.codes = (*pw.CODES, *more)                        # 另加的几句，记录里也要认得
        self.ex = inner if way == "明说" else SlotMiddle(inner, CardStore(cards(root)[1]), kit.goals)
        w.slow = lambda: slow and inner.lifting is not None
        self.go(says, after, stops, press, until, freeze, stale, wrap, kit.action_spec)

    def go(self, says, after, stops, press, until, freeze, stale, wrap, spec, seed=7):
        w, inner, after, stops, press = self.world, self.inner, after or {}, stops or {}, press or {}
        self.mid = mid = Pausable(self.ex, max_pos=0.05, max_rot=0.5, atoms=self.kit.goals, guard=self.guard) if wrap else self.ex
        own = lambda: wrap and mid.own
        w.frozen = own
        adapter, todo = ControlAdapter(spec, w.control_spec), sorted((s, i, x) for s, xs in says.items() for i, x in enumerate(xs))
        self.events, self.rows, self.p, self.bad, self.high, frozen = [], [], [], [], [], None
        state = w.reset()
        mid.reset(state, seed)
        self.p.append(w.p.copy())
        self.high.append(state["obj_pos"][0, 2])

        def tell(t, ev):
            while ev is not None:
                self.events.append((t, ev))
                if ev.kind in after and after[ev.kind] is not None:
                    say(t, after[ev.kind])
                ev = mid.more() if wrap else None

        def say(t, x):
            mid.set_instruction(x)
            r = mid.take_report()
            if r is not None:
                self.events.append((t, r))
        for t in range(until + 1):
            if t:
                snap = shot(self.ex) if freeze and frozen is None and (mid._asked or mid.mode != "run") else frozen      # 就要停了：停之前照一张
                cmd = adapter(mid.act(), inner.state)
                (mid if wrap else inner).sent(cmd)
                state = w.step(cmd)
                for k, x in press.get(t, ()):
                    mid.command(k, x)
                ev = mid.observe(state)
                if freeze and own():
                    frozen = snap
                    self.bad += [f"第 {t} 步停着，里面变了：{k}" for k in rf.changed(snap, shot(self.ex)) if k.split(".")[1] not in MAY]
                    if self.ex.status().step != t or inner.state is not state or inner.hist.frames[-1] is not state:
                        self.bad.append(f"第 {t} 步停着，状态、历史、总步数没有跟上")
                elif freeze:
                    frozen = None
                self.rows.append({**({"own": True, **mid.now} if own() else {"own": False, "held": mid.now["held"] if wrap else 0, **inner.now}), "hand": inner.hand})
                self.p.append(w.p.copy())
                self.high.append(state["obj_pos"][0, 2])
                tell(t, ev)
            while todo and (w.t >= todo[0][0]) and (stale or not wrap or mid.mode != "paused"):
                say(t, todo.pop(0)[2])
            for k, x in stops.get(t, ()):
                mid.command(k, x)
        self.cmds, self.calls = np.array(w.cmds), self.kit.policy.calls

    def seen(self, *kinds):
        """[(第几步发生, 哪种, 理由)]"""
        return [(e.step, e.kind, (e.info or {}).get("why")) for _, e in self.events if not kinds or e.kind in kinds]

    def one(self, kind, i=0):
        got = [e for _, e in self.events if e.kind == kind]
        return got[i] if -len(got) <= i < len(got) else types.SimpleNamespace(step=None, instruction=None, info={})

    def quiet(self, a, b=None):
        """第 a 步之后：一直停在原地，爪子没有发过张，没有采样，没有移位。"""
        rows, cmds = self.rows[a:b], self.cmds[a:b]
        return len(rows) > 0 and all(r["own"] or r["hold"] for r in rows) and not (cmds[:, -1] < 0).any() and np.abs(cmds[:, :6]).max() < 1e-9 and np.abs(np.array(self.p[a:b]) - self.p[a]).max() < 1e-9

    def moved(self, a):
        """第 a 步之后有没有移位。"""
        return any(not r["own"] and r["phase"] >= 0 for r in self.rows[a:])


SAYS = {"明说": {0: [pd.PICK], ASKED: [TOP]}, "照卡片": {0: [WITH], ASKED: ["柜顶"]}}
AFTER = {"明说": {"ready": FIRE}, "照卡片": {}}


def flow(way, root, **kw):
    kw.setdefault("sc", script(opens=OPEN_AT if way == "明说" else 10 ** 9))      # 照卡片的那一份从头到尾不张爪：放好那一步才算松手
    return Run(way, kw.pop("says", SAYS[way]), kw.pop("after", AFTER[way]), root=root, **kw)


@cache
def moves():
    """移位走几步：由几何算。手停在 (0.1, 0)，抬了 6 厘米；目标 (0.6, 0.1, 0.8)，朝向差 0.6 弧度。每步最多 5 厘米、0.5 弧度，差 5 毫米、2 度以内算到。"""
    def steps(d, most, tol):
        n = 0
        while d >= tol:
            d, n = d - min(d, most), n + 1
        return n
    return steps(np.hypot(0.5, 0.1), 0.05, 0.005) + steps(1.06 - 0.8, 0.05, 0.005) + steps(0.6, 0.5, np.radians(2))


class Line:
    """时间线：在第 t 步停、停了 n 步，之后剧本第几步发生什么。只照剧本和设计第 4、5 节推算。t = None：没停过。"""

    def __init__(self, way, t=None, n=0, opens=None):
        late = lambda start, true: (lambda d: t + HOLD10 if t is not None and d - HOLD10 < t < d and self.act(t, d) else d)(max(start, true - 1) + HOLD10)      # 连续 10 步：中途停过，从 0 数
        self.way, self.asked = way, ASKED if t is None or not F0 <= t < ASKED else max(ASKED, t + n + 1)      # 拿起后停着等的那段钟照走；答话等到没停了再说
        self.act = lambda t, d: True
        self.placed = late(self.asked, PLACED)
        self.rested = self.placed + REST
        k = 0 if t is None or not self.rested <= t < self.rested + ON else t - self.rested
        self.lifted = self.rested + k + ON                           # 抬手停过，重新给满
        self.there = self.lifted + moves()
        self.lit = late(self.there, LIT)
        self.opens = min(max(opens or 10 ** 9, self.asked + 1), self.placed)      # 只在放的时候数
        self.shut = opens is None                                    # 剧本从头到尾不张爪：开炉子的第一步就发合爪

    def phase(self, s):
        """剧本第 s 步之后在哪个阶段、在做哪句。"""
        for end, what in ((F0, ("act", pd.PICK)), (self.asked, ("wait", pd.PICK)), (self.placed, ("act", TOP)), (self.rested, ("rest", TOP)), (self.lifted, ("lift", FIRE)), (self.there, ("reposition", FIRE)), (self.lit, ("act", FIRE))):
            if s < end:
                return what
        return "none", None

    def hand(self, s):
        return "empty" if s < CLOSE_AT else "maybe" if s < F0 else "caught" if s < self.opens else "loose" if s < self.lifted else "unknown" if self.shut and s > self.there else "empty"

    def work(self, s):
        """手上的活：做完的、没做的。"""
        k, _ = self.phase(s)
        if k == "none":
            return [], []
        card = [pd.PICK, QUESTION if s < self.asked else TOP, FIRE]
        done = 0 if s < PICKED else 1 if s < self.placed else 2
        if self.way == "照卡片":
            return card[:done], card[done:]
        return {"act": ([], [self.phase(s)[1]]), "wait": ([pd.PICK], []) if done else ([], [pd.PICK]), "rest": ([TOP], []), "lift": ([], [FIRE]), "reposition": ([], [FIRE])}[k]

    def marks(self):
        return [(PICKED, "picked"), (self.placed, "done"), (self.rested, "ready"), (self.there, "reposition"), (self.lit, "done")]

    def rows(self, until, cut=None):
        """每一步发动作之前：（在哪个阶段，抬的第几步，采没采样）。cut：在这一步之后继续过，剩下的动作扔掉。"""
        out, since = [], 0
        for s in range(until):
            k, _ = self.phase(s)
            since = since + 1 if k == "act" and s and self.phase(s - 1) == self.phase(s) and s != cut else 0
            lift = 0 if k != "lift" else s - self.rested + 1 if cut is None or s < cut or cut < self.rested else s - cut + 1
            out.append((k, lift, k == "act" and since % 8 == 0))
        return out


def row_of(r):
    k = "wait" if r["hold"] == 1 else "lift" if r.get("lift") else "still" if r["hold"] == -1 else "reposition" if r["phase"] >= 0 else "act"
    return k, r.get("lift", 0), r["sampled"]


# ======================================================================
# 1 每一步都试一次停、继续
# ======================================================================
@cache
def plain(way, root):
    """不套这一层，从头到尾。"""
    return flow(way, root, wrap=False)


def flow_faults(way, root, t, n, press=False):
    """第 t 步之后停（press：第 t 步走到一半时喊停），停 n 步继续。"""
    says = {"press" if press else "stops": {t: [(STAY, None)]}, "stops" if press else "press": {}}
    says["stops"] = {**says["stops"], t + n: [*says["stops"].get(t + n, []), (GO, None)]}
    x, line, tag = flow(way, root, freeze=True, until=340 + n, **says), Line(way, t, n, OPEN_AT if way == "明说" else None), f"{way}，第 {t} 步停 {n} 步"
    bad, ok = list(x.bad), lambda cond, what: None if cond else bad.append(what)
    k, doing = line.phase(t)
    waiting, none = k == "wait", k == "none"
    ev = x.one("paused")
    stage = {"caught": "maybe"}.get(line.hand(t), line.hand(t))
    ok((ev.step, ev.instruction, ev.info.get("doing"), ev.info.get("phase"), ev.info.get("hand"), ev.info.get("caught")) == (t, doing, doing, k, stage, {"maybe": False, "caught": True}.get(line.hand(t))), f"停下时报的 {ev.step} {ev.info}，应为 {k} {doing} {line.hand(t)}")
    own = [r["own"] for r in x.rows]
    ok(own == [not waiting and t <= i < (t + n if not none else 10 ** 9) for i in range(len(own))], "哪几步由外面这层停住")
    if not waiting:
        seg = slice(t, t + n)
        ok(np.abs(x.cmds[seg]).max() < 1e-9 and (x.cmds[seg, -1] == 0).all(), "停住的命令：爪子 0，手不动")
        ok(x.inner.hand == x.rows[-1]["hand"] and all(r["hand"] == line.hand(t) for r in x.rows[seg]), "停着时手的阶段变了")
    if none:                                                        # 没有活：回一句，仍然停着
        r = x.one("refused")
        ok((r.step, r.info.get("why")) == (t + n, "no_work") and not x.seen("unpaused") and x.mid.mode == "paused" and x.quiet(t), "没有停着的活")
        return [f"{tag}：{b}" for b in bad]
    go = x.one("unpaused")
    ok((go.step, go.instruction, go.info.get("steps"), go.info.get("switched")) == (t + n, doing, n, None) and len(x.seen("unpaused", "paused")) == 2, f"继续时报的 {go.step} {go.info.get('steps')}")
    # 去掉停的那一段，和时间线比
    left = [r for r in x.rows if not r["own"]]
    want = [("still" if a in ("rest", "none") else a, b, c) for a, b, c in line.rows(len(left), None if waiting else t)]
    got = [row_of(r) for r in left]
    ok(got == want, f"去掉停的那段，第 {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)} 步起和时间线不同")
    env = lambda s: s if waiting or s <= t else s + n
    marks = [(m["step"], m["kind"]) for m in x.inner.marks if m["kind"] != "stalled"]      # 假策略不动手，会报停滞：和没停过的比，见下
    ok(marks == [(env(s), what) for s, what in line.marks()], f"里面报的事 {marks}，应为 {[(env(s), w) for s, w in line.marks()]}")
    ok([r["hand"] for r in left] == [line.hand(s) for s in range(1, len(left) + 1)], "手的阶段和时间线不同")
    noise = [s["noise"] for s in x.inner.samples]
    ok(x.inner.n == 2 and len(x.inner.lifts) == 1 and len(noise) == sum(r[2] for r in want), "动作阶段、抬手、采样的次数")
    if waiting:                                                     # 和不停时一样
        y = plain(way, root) if line.asked == ASKED else flow(way, root, wrap=False, says={**SAYS[way], ASKED: [], line.asked: SAYS[way][ASKED]})
        m = min(len(x.cmds), len(y.cmds))
        ok(x.cmds[:m].tobytes() == y.cmds[:m].tobytes() and x.inner.samples == y.inner.samples and x.inner.marks == y.inner.marks and [{**r, "held": 0} for r in x.rows[:m]] == y.rows[:m], "停着等的那段：和没停过时不同")
        ok([r["held"] for r in x.rows[t:t + n]] == list(range(1, n + 1)), "停着等的那段：停的第几步没有记")
    else:
        y, i = plain(way, root), sum(s["step"] <= t for s in x.inner.samples)
        ok(x.inner.samples[:i] == y.inner.samples[:i], "停之前就不同")
        ok(x.cmds[:t].tobytes() == y.cmds[:t].tobytes(), "停之前的命令不同")
        # 随机流接着用：同一个动作阶段里，停不停，第几次采样用的数一样
        split = lambda z: [[s["noise"] for s in z.inner.samples if s["instr"] == c] for c in (0, 2, 4)]
        ok(all(a[: len(b)] == b[: len(a)] for a, b in zip(split(x), split(y))), "随机流被动过")
    return [f"{tag}：{b}" for b in bad]


PAIR = {"刚开始": 0}


class PairLine:
    """「教一次」和裸的 Cerebel：两条原子指令，各做满 12 步谓词变真，连续 10 步报完成；中间移位。停过的那条，连续成立从 0 数。"""

    def __init__(self, t=None):
        d1 = 12 + HOLD10 - 1
        self.one = t + HOLD10 if t is not None and 12 <= t < d1 else d1
        self.there = self.one + 20                                  # 两条的起始区域隔 1 米，每步 5 厘米
        d2 = self.there + 12 + HOLD10 - 1
        self.two = t + HOLD10 if t is not None and self.there + 12 <= t < d2 else d2

    def phase(self, s):
        return ("act", BOWL) if s < self.one else ("reposition", STOVE) if s < self.there else ("act", STOVE) if s < self.two else ("none", None)


class Pair:
    """what = "教一次"（SkillMiddle 照卡片做两件）或 "裸的"（Cerebel，上层收到做完就说下一句）。"""

    def __init__(self, what, root, stops=None, press=None, until=90, wrap=True, freeze=False, says=None, seed=5):
        w = self.world = ms.World()
        self.inner = inner = ms.middle(w)
        self.samples, real = [], inner.policy.predict_action

        def predict(obs, generator=None):
            self.samples.append((inner.step, pw.digest(generator.get_state().numpy())))
            return real(obs, generator)
        inner.policy.predict_action = predict
        self.ex = inner if what == "裸的" else SkillMiddle(inner, w.check, rf.skill_cards(Path(root) / f"pair{os.getpid()}") if not (Path(root) / f"pair{os.getpid()}").exists() else CardStore(Path(root) / f"pair{os.getpid()}/cards"), ORDER["A"])
        self.mid = mid = Pausable(self.ex, max_pos=0.05, max_rot=0.5, atoms=ORDER["A"]) if wrap else self.ex
        adapter, stops, press, says = ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS), stops or {}, press or {}, says or {}
        self.events, self.own, self.bad, self.x, snap, state = [], [], [], [], None, w.state()
        mid.reset(state, seed)
        mid.set_instruction(BOWL if what == "裸的" else "rule-1")
        own = lambda: wrap and mid.own
        for t in range(1, until + 1):
            if what == "教一次" and mid.idle:                          # 循环到这里就结束了
                break
            before = shot(self.ex) if freeze and snap is None and (mid._asked or mid.mode != "run") else snap
            cmd = adapter(mid.act(), state)
            if wrap:
                mid.sent(cmd)
            state = w.step(cmd, inner.instruction, inner.repositioning or own())
            for k, y in press.get(t, ()):
                mid.command(k, y)
            ev = mid.observe(state)
            if freeze and own():
                snap = before
                self.bad += [f"第 {t} 步停着，里面变了：{k}" for k in rf.changed(before, shot(self.ex)) if k.split(".")[1] not in MAY]
                if inner.step != t or inner.state is not state or inner.hist.frames[-1] is not state:
                    self.bad.append(f"第 {t} 步停着，状态、历史、总步数没有跟上")
            else:
                snap = None
            self.own.append(own())
            self.x.append(w.x)
            while ev is not None:
                self.events.append((t, ev))
                if what == "裸的" and ev.kind == "done" and ev.instruction == BOWL:
                    mid.set_instruction(STOVE)
                ev = mid.more() if wrap else None
            for y in says.get(t, ()):
                mid.set_instruction(y)
                r = mid.take_report()
                self.events += [(t, r)] if r is not None else []
            for k, y in stops.get(t, ()):
                mid.command(k, y)
        self.cmds = np.array(w.cmds)

    one = Run.one
    seen = Run.seen


def pair_faults(what, root, t, n, press=False):
    says = {"press" if press else "stops": {t: [(STAY, None)]}}
    says["stops"] = {**says.get("stops", {}), t + n: [(GO, None)]}
    x, line, tag = Pair(what, root, freeze=True, until=90 + n, **says), PairLine(t), f"{what}，第 {t} 步停 {n} 步"
    bad, ok = list(x.bad), lambda cond, w: None if cond else bad.append(w)
    k, doing = line.phase(t)
    p, go = x.one("paused"), x.one("unpaused")
    ok((p.step, p.info.get("phase"), p.info.get("doing"), p.info.get("hand"), p.info.get("caught")) == (t, k, doing, "unknown", None), f"停下时报的 {p.step} {p.info}")
    ok(np.abs(x.cmds[t:t + n]).max() < 1e-9 and all(x.own[t:t + n]) and not any(x.own[:t]), "停住的命令")
    if k == "none":
        r = x.one("refused")
        ok((r.step, r.info.get("why")) == (t + n, "no_work") and all(x.own[t:]) and not x.mid.idle, "没有停着的活")
        return [f"{tag}：{b}" for b in bad]
    ok((go.step, go.info.get("steps")) == (t + n, n) and not any(x.own[t + n:line.two + n]), "继续")
    env = lambda s: s if s <= t else s + n
    done = [(e.step, e.kind) for _, e in x.events if e.kind in ("done", "handback", "timeout") and e.step <= env(line.two)]
    want = [(env(line.two), "done")] if what == "教一次" else [(env(line.one), "done"), (env(line.two), "done")]
    ok(done == want, f"报完成 {done}，应为 {want}")
    y = Pair(what, root, wrap=False)
    calls = [s - n * (s > t) for s, _ in x.samples if s < env(line.two)]
    act = [s for s in range(line.two) if line.phase(s)[0] == "act"]
    since, expect = 0, []
    for s in act:                                                   # 每段从头 8 步采一次；继续以后重新算
        since = 0 if s in (0, line.there) or s == t else since + 1
        expect += [s] if since % 8 == 0 else []
    ok(calls == expect, f"采样的步 {calls}，应为 {expect}")
    m = min(len(x.samples), len(y.samples))
    ok([h for _, h in x.samples[:m]] == [h for _, h in y.samples[:m]], "随机流被动过")
    ok(x.inner.instr_step - (len(x.own) - env(line.two)) * (what == "裸的") == line.two - line.there, "步数接着算")
    return [f"{tag}：{b}" for b in bad]


LAST = {"明说": 300, "照卡片": 300, "教一次": PairLine().two, "裸的": 70}      # 试到第几步：都过了最后一件做完；「教一次」做完循环就结束，试到那一步为止


def every_step(root, few=False):
    """每一步都停一次。few：故意弄错时少跑几步，只看查不查得出。"""
    jobs = [(way, root, t, n, press) for way in LAST for n, press in ((20, False), (80, True)) for t in range(1, LAST[way] + 1)]
    if few:
        jobs = [j for j in jobs if j[3] == 20 and (j[2] % 12 == 1 or j[2] in (24, 60, 122, 199, 208)) or j[3] == 80 and j[2] in (5, 129, 150)]
    return jobs


def stop_anywhere(root, few=True, waiting=None):
    bad = []
    for way, r, t, n, press in every_step(root, few):
        if waiting is None or waiting == (way in SAYS and F0 <= t < ASKED):
            bad += (flow_faults if way in SAYS else pair_faults)(way, r, t, n, press)
            if bad:                                                 # 查出一处就够了
                break
    return bad


def one_stop(job):
    way = job[0]
    try:
        return job, (flow_faults if way in SAYS else pair_faults)(*job)
    except Exception as e:                                          # 报错也算问题
        return job, [f"{job}：报错 {type(e).__name__} {e}"]


# ======================================================================
# 2 抬手停过
# ======================================================================
S0 = Line("明说").rested                                             # 没停过时，第 189 步停满


def lifting(root):
    bad = []
    for way in SAYS:
        for k in (1, 10, 19):
            x = flow(way, root, stops={S0 + k: [(STAY, None)], S0 + k + 20: [(GO, None)]}, slow=True, until=400)
            y, z = x.inner.lifts, np.array(x.p)[:, 2]
            high = z[S0] + X.up
            bad += [] if len(y) == 1 and (y[0]["step"], y[0]["z"]) == (S0, z[S0]) and y[0]["rise"] is not None and abs(y[0]["rise"] - (z[S0 + k + 20 + ON] - z[S0])) < 1e-12 and y[0]["rise"] >= 0.05 and not x.inner.locked and x.moved(S0) else [f"{way}：抬到第 {k} 步停过，{y}，锁 {x.inner.locked}"]
            bad += [] if z.max() <= high + 1e-9 else [f"{way}：抬到第 {k} 步停过，目标又加高了"]
            lifts = [r["lift"] for r in x.rows if not r["own"] and r["lift"]]
            bad += [] if lifts == [*range(1, k + 1), *range(1, ON + 1)] else [f"{way}：抬到第 {k} 步停过，步数 {lifts}"]
        # 一度过线又落回来：不算退开。中途停下时，换、取消都按"还没退开"
        over = (S0, lambda t: 0.06 if t < S0 + ON else 0.03)
        x = flow(way, root, lid=over, until=S0 + 60)
        bad += [] if x.inner.locked and x.inner.hand == "loose" and (S0 + ON, "handback", "not_clear") in x.seen() and not x.moved(S0) else [f"{way}：过线又落回来，当成退开了"]
        x = flow(way, root, stops={S0 + 10: [(STAY, None), ], S0 + 11: [(SWAP, PLATE)], S0 + 40: [(DROP, None)]}, says={**SAYS[way], S0 + 11: []}, until=S0 + 100)
        rise = x.p[S0 + 10][2] - x.p[S0][2]
        bad += [] if rise > 0.05 and x.seen("refused") == [(S0 + 30, "refused", "in_bowl")] and x.one("cancelled").info.get("why") == "not_clear" and x.inner.locked and x.quiet(S0 + 10) else [f"{way}：抬到一半已经过线（{100 * rise:.1f} 厘米）就停：{x.seen()}"]
    return bad


# ======================================================================
# 3 手的四种状态：换、取消
# ======================================================================
def change(way, root, t, word, **kw):
    """第 t 步停，随即说换；第 t + 20 步才查。"""
    return flow(way, root, stops={t: [(STAY, None)], t + 1: [(SWAP, word)]}, until=kw.pop("until", t + 140), says=kw.pop("says", {k: v for k, v in SAYS[way].items() if k <= t}), **kw)


def table(root):
    """第 5 节的表，逐格。"""
    bad = []
    never = 10 ** 9
    for way in SAYS:
        ok = lambda cond, what, way=way: None if cond else bad.append(f"{way}：{what}")
        other = {"明说": PLATE, "照卡片": "盘子"}[way]
        # 空着：第一次合爪以前；抬完验过以后
        for t, word in ((10, FIRE), (S0 + ON + 5, PLATE)):
            x = change(way, root, t, word)
            first = next((r for r in x.rows[t + 20:] if not r["own"]), {"phase": -1})
            ok(x.one("unpaused").info.get("switched") == word and first["phase"] >= 0 and x.inner.text == word, f"空着（第 {t} 步）换：{x.seen()}")
            x = flow(way, root, stops={t: [(DROP, None)]}, until=t + 200, says={k: v for k, v in SAYS[way].items() if k <= t})
            ok(x.one("cancelled").info.get("locked") is False and x.quiet(t) and x.seen("cancelled")[1:] == [], f"空着（第 {t} 步）取消：{x.seen()}")
            x.mid.set_instruction(FIRE)
            ok(x.mid.take_report() is None and x.mid.mode == "run", f"空着（第 {t} 步）取消以后说新话")
        # 没抓到：第一次合爪起，到抓到的前一步
        for t in (CLOSE_AT, F0 - 1):
            for word in (FIRE, other, WITHOUT, "冰箱"):
                x = change(way, root, t, word)
                ok(x.seen("refused") == [(t + 20, "refused", "hand_full")] and not x.seen("unpaused") and x.quiet(t), f"没抓到（第 {t} 步）换成 {word}：{x.seen()}")
            x = flow(way, root, stops={t: [(DROP, None)]}, until=t + 60, says={0: SAYS[way][0]})
            ok(x.one("cancelled").info.get("why") == "maybe_held" and x.one("cancelled").info.get("locked") and len(x.seen("cancelled", "handback")) == 1 and x.quiet(t), f"没抓到（第 {t} 步）取消：{x.seen()}")
            ok(after_lock(x, "maybe_held"), f"没抓到（第 {t} 步）取消以后再说")
            x = flow(way, root, stops={t: [(STAY, None)], t + 20: [(GO, None)]}, until=120)
            ok(x.inner.f == F0 + 20 and x.one("unpaused").step == t + 20, f"没抓到（第 {t} 步）停过再继续：照样抓到，{x.inner.f}")
        # 抓到以后：停着等（头 10 步里、之后），正在放
        for t in (F0, F0 + 3, 60, 110):
            x = change(way, root, t, other, sc=script(preds={5: lambda t: False, 9: base.late(130)}, opens=never), until=190)
            go = x.one("unpaused")
            ok(go.info.get("switched") == other and go.step == t + 20 and x.inner.text == PLATE and x.inner.held is False and not any(r["phase"] >= 0 for r in x.rows if not r["own"]) and not (x.cmds[:t + 20, -1] < 0)[CLOSE_AT:].any() and (PLATE, "done") in [(m["text"], m["kind"]) for m in x.inner.marks], f"抓到以后（第 {t} 步）换成放盘子：{x.seen()}")
            if way == "照卡片":
                ok(x.ex.place == "盘子" and [m["text"] for m in x.inner.marks if m["kind"] == "done"] == [PLATE], f"第 {t} 步换地方：卡片没有接着做 {x.ex.issued}")
            for word in (FIRE, WITHOUT, pd.PICK, "冰箱"):
                x = change(way, root, t, word)
                ok(x.seen("refused") == [(t + 20, "refused", "hand_full")] and x.mid.mode == "paused" and x.quiet(t), f"抓到以后（第 {t} 步）换成 {word}：{x.seen()}")
            x = flow(way, root, stops={t: [(DROP, None)]}, until=t + 60, says={k: v for k, v in SAYS[way].items() if k <= t})
            c = [(e.step, e.info["secure"], e.info["locked"]) for _, e in x.events if e.kind == "cancelled"]
            ok(c == [(t, None, False), (t + 10, True, False)] and x.quiet(t) and x.inner.held and not x.inner.locked, f"抓到以后（第 {t} 步）取消：{c}")
            for word in (FIRE, WITHOUT, "冰箱", pd.PICK):
                x.mid.set_instruction(word)
                r = x.mid.take_report()
                ok(r is not None and (r.kind, r.info["why"]) == ("refused", "hand_full") and x.mid.mode == "still", f"抓到以后（第 {t} 步）取消，再说 {word}")
            for word in (PLATE, other):                             # 整句；照卡片的，卡片已经取消，也可以只说地方
                x = flow(way, root, stops={t: [(DROP, None)]}, until=t + 120, says={k: v for k, v in SAYS[way].items() if k <= t}, sc=script(preds={5: lambda t: False, 9: base.late(0)}, opens=never))
                n0 = len(x.rows)
                x.mid.set_instruction(word)
                drive_on(x, 60)
                late = x.rows[n0:]
                ok(x.inner.text == PLATE and not any(r["own"] or r["phase"] >= 0 for r in late) and (x.cmds[n0:n0 + 10, -1] > 0).all() and (PLATE, "done") in [(m["text"], m["kind"]) for m in x.inner.marks] and (way == "明说" or x.ex.plan is None), f"抓到以后（第 {t} 步）取消，再说 {word}：先移位了，或者没做成")
        # 取消以后还没查完十步，就说放哪儿：先不放行；查完了，后来又滑了，也不放行
        x = flow(way, root, stops={60: [(DROP, None)]}, says={0: SAYS[way][0]}, until=65)
        x.mid.set_instruction(PLATE)
        r = x.mid.take_report()
        ok(r is not None and r.info["why"] == "hand_full", "取消以后还没查完就说放哪儿")
        x = flow(way, root, stops={60: [(DROP, None)]}, says={0: SAYS[way][0]}, until=90, during=lambda k: (0.05 if k < 25 else 0.0, 0.01))
        x.mid.set_instruction(PLATE)
        r = x.mid.take_report()
        ok(x.seen("cancelled")[-1][0] == 70 and r is not None and r.info["why"] == "hand_full" and not x.inner.locked, "取消、查过拿稳，后来又滑了，再说放哪儿")
        # 取消以后没拿稳：报，锁
        x = flow(way, root, stops={60: [(DROP, None)]}, says={0: SAYS[way][0]}, until=100, during=lambda k: (0.05 if k != 7 else 0.0, 0.01))
        h = x.one("handback")
        ok((h.step, h.info.get("why"), h.info.get("window")) == (70, "unsure", "paused") and x.inner.locked and len(x.seen("cancelled")) == 1 and after_lock(x, "unsure"), f"取消以后十步里有一步不稳：{x.seen()}")
        # 松过手：先张后合；一条张爪都没发过就报放好；停满；抬手
        blink = script(grip=lambda t: -1.0 if t < CLOSE_AT or t == 112 else 1.0)
        for name, t, kw in (("先张又合", 116, {"sc": blink}), ("放好那一步、从没张过爪", PLACED + 9, {"sc": script(opens=never)}), ("停满到一半", PLACED + 40, {"sc": script(opens=never)}), ("停满最后一步", S0 - 1, {}), ("刚要抬", S0, {}), ("抬到第 10 步", S0 + 10, {})):
            for word in (FIRE, other, WITHOUT, "冰箱"):
                x = change(way, root, t, word, **kw)
                ok(x.seen("refused") == [(t + 20, "refused", "in_bowl")] and x.mid.mode == "paused" and x.quiet(t), f"松过手（{name}）换成 {word}：{x.seen()}")
            x = flow(way, root, stops={t: [(DROP, None)]}, until=t + 60, says={k: v for k, v in SAYS[way].items() if k <= t}, **kw)
            ok(x.one("cancelled").info.get("why") == "not_clear" and x.inner.lock == {"why": "not_clear", "rise": None} and x.quiet(t) and after_lock(x, "not_clear"), f"松过手（{name}）取消：{x.seen()}")
            x = flow(way, root, stops={t: [(STAY, None)], t + 5: [(DROP, None)]}, until=t + 60, says={k: v for k, v in SAYS[way].items() if k <= t}, **kw)
            ok(x.one("cancelled").step == t + 5 and x.inner.locked and x.quiet(t) and after_lock(x, "not_clear"), f"松过手（{name}）停了再取消：{x.seen()}")
        # 没有张过爪、报放好那一步停：0 不算张爪，所以手的状态靠"报放好"
        x = flow(way, root, stops={PLACED + 9: [(STAY, None)]}, until=260, sc=script(opens=never), says={k: v for k, v in SAYS[way].items()})
        ok(x.one("paused").info.get("hand") == "loose" and x.inner.hand == "loose" and not (x.cmds[CLOSE_AT:, -1] < 0).any(), "报放好那一步停：手的状态")
        # 放好以后没抬过，又去拿：到再一次发合爪以前，还按"没退开"算；发了合爪就是新的一轮
        again = script(grip=lambda t: 1.0 if CLOSE_AT <= t < OPEN_AT or t >= 280 else -1.0, up=lambda t: 0.05 if F0 <= t < OPEN_AT or t >= 290 else 0.0)
        for t, stage, why in ((S0 + 10, "loose", "not_clear"), (279, "loose", "not_clear"), (281, "maybe", "maybe_held"), (292, "caught", None)):
            x = flow(way, root, sc=again, after={"ready": pd.PICK} if way == "明说" else {}, says=SAYS[way] if way == "明说" else {0: [WITHOUT], ASKED: ["柜顶"], S0: [WITHOUT]}, regions={TEXT[1]: rs.far(0.9), PLATE: rs.far(0.9)}, stops={t: [(DROP, None)]}, until=t + 30)
            ok(x.moved(S0) and x.rows[t - 1]["hand"] == stage and (x.one("cancelled").info.get("why"), x.inner.locked) == (why, why is not None) and x.quiet(t), f"没抬过又去拿，第 {t} 步取消：{x.rows[t - 1]['hand']} {x.one('cancelled').info}")
        # 没停过的时候照旧：这一层不加保护（已知的缺口，这份不修）
        x = flow(way, root, says={**SAYS[way], PLACED + 20: [PLATE]}, after={}, until=S0 + 40)
        ok(x.moved(S0) and not x.inner.lifts, "没停过时，放好以后换别的：应当照旧直接移位")
    return bad


def drive_on(x, n):
    """接着走 n 步。"""
    adapter, w = ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS), x.world
    for _ in range(n):
        cmd = adapter(x.mid.act(), x.inner.state)
        x.mid.sent(cmd)
        ev = x.mid.observe(w.step(cmd))
        x.rows.append({**({"own": True, **x.mid.now} if x.mid.own else {"own": False, "held": x.mid.now["held"], **x.inner.now}), "hand": x.inner.hand})
        x.p.append(w.p.copy())
        while ev is not None:
            x.events.append((x.mid.step, ev))
            ev = x.mid.more()
    x.cmds = np.array(w.cmds)


def after_lock(x, why):
    """锁住以后：说什么、停、继续、换、取消都解不开，每句话当场再交还一次，手一直不动，不报错；reset 才解开。"""
    good, n0 = x.inner.locked, len(x.rows)
    rise = x.inner.lock["rise"]
    for word in (FIRE, PLATE, pd.PICK, WITH, WITHOUT, "冰箱", FIRE):
        if x.way == "明说" and word in (WITH, WITHOUT, "冰箱"):
            continue                                                # 裸的 HoldMiddle 不认技能名，锁着时照样当一句话交还
        x.mid.set_instruction(word)
        r = x.mid.take_report()
        good &= r is not None and r.kind == "handback" and (r.info["why"], r.info["rise"], r.info["dropped"]) == (why, rise, word) and x.mid.mode == "still"
        drive_on(x, 3)
    for k, word in ((STAY, None), (GO, None), (SWAP, PLATE), (SWAP, FIRE), (DROP, None), (STAY, None), (DROP, None)):
        x.mid.command(k, word)
        drive_on(x, 25)
        good &= x.inner.locked and x.inner.lock["why"] == why
    return bool(good and not any(e.kind == "unpaused" and e.step >= n0 for _, e in x.events) and x.quiet(n0))


# ======================================================================
# 4 拿没拿稳
# ======================================================================
def grip_checks(root):
    bad = []
    never = 10 ** 9
    for way in SAYS:
        ok = lambda cond, what, way=way: None if cond else bad.append(f"{way}：{what}")
        till = lambda t, way=way: {k: v for k, v in SAYS[way].items() if k <= t}
        # 正在放，停着时掉了、滑了、合到底：第 10 步报
        for name, during in (("掉了", lambda k: (0.05 if k < 5 else 0.0, 0.01)), ("滑到不够高", lambda k: (0.05 if k < 5 else 0.0149, 0.01)), ("合到底", lambda k: (0.05, 0.01 if k < 5 else 0.001))):
            x = flow(way, root, stops={110: [(STAY, None)], 150: [(GO, None)]}, says=till(110), during=during, until=220)
            h = x.one("handback")
            ok((h.step, h.info.get("why"), h.info.get("window"), h.info.get("stopped_at")) == (124, "unsure", "paused", F0) and x.inner.locked and x.seen("refused") == [(150, "refused", "no_work")] and x.quiet(110), f"停着时{name}：{x.seen()}")
            if way == "照卡片":
                ok(h.instruction == WITH and h.info.get("place") == "柜顶" and x.ex.plan is None, "整张卡片交还")
        # 只坏 9 步又好了：不报；坏的还在最后 10 步里就继续 → 报；等稳满 10 步再继续 → 接着做
        nine = lambda k: (0.0 if 5 <= k < 14 else 0.05, 0.01)
        x = flow(way, root, stops={110: [(STAY, None)], 131: [(GO, None)]}, says=till(110), during=nine, until=220)
        ok(x.seen("handback") == [(131, "handback", "unsure")] and not x.seen("unpaused") and x.inner.locked, f"继续时最后 10 步不全稳：{x.seen()}")
        x = flow(way, root, stops={110: [(STAY, None)], 134: [(GO, None)]}, says=till(110), during=nine, until=300)
        ok(not x.seen("handback") and x.one("unpaused").step == 134 and (TOP, "done") in [(m["text"], m["kind"]) for m in x.inner.marks], f"稳满 10 步再继续：{x.seen()}")
        # 停的那一刻就不稳：不当成掉了，照样继续、放成；不许换；取消就查，不稳就锁
        low = lambda **k: script(up=lambda t: 0.0 if t < F0 else 0.05 if t < 112 else 0.01, opens=never, **k)
        x = flow(way, root, stops={114: [(STAY, None)], 194: [(GO, None)]}, says=till(114), sc=low(), until=300)
        ok(not x.seen("handback") and x.one("unpaused").step == 194 and (PLACED + 9 + 80, "done") in [(m["step"], m["kind"]) for m in x.inner.marks], f"快放到时碗低，停过再继续：{x.seen()}")
        x = change(way, root, 114, {"明说": PLATE, "照卡片": "盘子"}[way], sc=low())
        ok(x.seen("refused") == [(134, "refused", "hand_full")], f"快放到时碗低，换：{x.seen()}")
        x = change(way, root, 114, {"明说": PLATE, "照卡片": "盘子"}[way], sc=low(), during=lambda k: (0.05, 0.01))
        ok(x.seen("refused") == [(134, "refused", "hand_full")], f"停的那一刻碗低，之后才高起来，换：{x.seen()}")
        x = flow(way, root, stops={114: [(DROP, None)]}, says=till(114), sc=low(), until=180)
        ok(x.seen("handback") == [(124, "handback", "unsure")] and x.inner.locked, f"快放到时碗低，取消：{x.seen()}")
        # 手已经张开、碗在柜顶（查起来是稳的）：不拿它说掉没掉，也不许换
        x = flow(way, root, stops={150: [(STAY, None)], 200: [(GO, None)]}, says=till(150), during=lambda k: (0.05 if k < 10 else 0.0, 0.01), until=300)
        ok(x.inner.secure(x.inner.state) and not x.seen("handback") and x.one("unpaused").step == 200, f"碗在柜顶、手张着，停的时候碗又低了：{x.seen()}")
        # 拿起后停着等：里面自己查、自己报，不锁
        x = flow(way, root, stops={50: [(STAY, None)], 90: [(GO, None)]}, says={0: SAYS[way][0]}, sc=script(up=lambda t: 0.05 if F0 <= t < 60 else 0.0), until=140)
        ok(x.seen("handback") == [(69, "handback", "unsure")] and x.one("handback").info.get("window") == "middle" and not x.inner.locked and x.seen("refused") == [(90, "refused", "no_work")] and x.quiet(50), f"停着等的时候掉了：{x.seen()}")
        x = flow(way, root, stops={22: [(STAY, None)]}, says={0: SAYS[way][0]}, sc=script(up=lambda t: 0.05 if F0 <= t != 25 else 0.0), until=80)
        ok(x.seen("handback") == [(30, "handback", "unsure")] and x.one("handback").info.get("window") == "first" and not x.inner.locked and x.quiet(22), f"头 10 步里停、没把握：{x.seen()}")
        x = change(way, root, 60, {"明说": PLATE, "照卡片": "盘子"}[way], sc=script(up=lambda t: 0.05 if F0 <= t != 75 else 0.0), until=90)
        ok(x.seen("refused") == [(80, "refused", "hand_full")] and x.inner.waiting, f"停着等时换，最后 10 步有一步不稳：{x.seen()}")
        # 没拿起过就直接说放：没有起始高度，不查，不报错
        for t, k in ((3, STAY), (40, STAY), (40, DROP), (PLACED + 20, STAY)):
            x = flow(way, root, says={0: [TOP]}, after={}, stops={t: [(k, None)], t + 30: [(GO, None)]}, until=300)
            ok(x.inner.z0 is None and not x.seen("handback") and (bool(x.seen("unpaused")) if k == STAY else x.inner.locked), f"没拿就放，第 {t} 步{k}：{x.seen()}")
        # 拿起超时交还以后（可能碰着碗）：停、换、取消
        x = flow(way, root, says={0: SAYS[way][0]}, sc=script(up=lambda t: 0.0), limits={"pick": 40, "place": 240, "other": 300}, stops={60: [(STAY, None)], 61: [(SWAP, FIRE)], 90: [(DROP, None)]}, until=160)
        ok(x.seen("refused") == [(80, "refused", "hand_full")] and x.one("cancelled").info.get("why") == "maybe_held" and after_lock(x, "maybe_held"), f"没拿起来以后：{x.seen()}")
    return bad


# ======================================================================
# 5 撞上了：谁先谁后
# ======================================================================
def order(root):
    bad = []
    for way in SAYS:
        ok = lambda cond, what, way=way: None if cond else bad.append(f"{way}：{what}")
        line, till = Line(way), lambda t, way=way: {k: v for k, v in SAYS[way].items() if k <= t}
        # 停令和做完、停满（自动换下一件）、抬完、移位完落在同一步：先结清，刚换上的一个动作都不发
        for t, kinds in ((line.placed, ["done"]), (line.rested, ["ready"]), (line.lifted, []), (line.there, ["reposition"]), (line.lit, ["done"]), (PICKED, ["picked"])):
            for press in (False, True):
                x = flow(way, root, **{"press" if press else "stops": {t: [(STAY, None)]}}, until=t + 30)
                k, doing = line.phase(t)
                p = x.one("paused")
                ok([m["kind"] for m in x.inner.marks if m["step"] == t] == kinds and (p.step, p.info.get("phase"), p.info.get("doing")) == (t, k, doing) and (x.quiet(t)), f"停令和 {kinds or '抬完'} 同一步（{'走到一半喊' if press else '走完喊'}）：{x.seen()}")
        x = flow(way, root, stops={line.rested: [(DROP, None)]}, until=line.rested + 100)
        c = x.one("cancelled")
        ok((c.info.get("finished"), c.info.get("undone")) == tuple(line.work(line.rested)) and x.quiet(line.rested), f"取消和自动换下一件同一步：{c.info}")
        # 同一步来几句：取消 > 停 > 换 > 继续，先后随便
        for words, want in (((GO, SWAP, STAY, DROP), DROP), ((GO, SWAP, STAY), STAY), ((GO, SWAP), SWAP), ((STAY, GO), STAY), ((STAY, SWAP), STAY)):
            for seq in (words, words[::-1]):
                x = flow(way, root, stops={10: [(STAY, None)], 40: [(w, FIRE if w == SWAP else None) for w in seq]}, says=till(10), until=45)
                got = {DROP: x.mid.mode == "still" and x.one("cancelled").step == 40, STAY: x.mid.mode == "paused" and x.one("paused", 1).info.get("already") is True and not x.seen("unpaused"), SWAP: x.one("unpaused").info.get("switched") == FIRE}[want]
                ok(got and sum(e.kind in ("cancelled", "unpaused") or e.kind == "paused" and e.step == 40 for _, e in x.events) == 1, f"同一步 {seq}：{x.seen()}")
        x = flow(way, root, stops={10: [(STAY, None), (GO, None)]}, says=till(10), until=60)
        ok(x.mid.mode == "paused" and x.one("paused").info.get("voided") == [GO] and x.quiet(10), "没停时同一步说停和继续：停")
        # 没停的时候说继续、说换：没有停着的活，什么都不变
        for k in (GO, SWAP):
            x, y = flow(way, root, stops={50: [(k, FIRE)], 110: [(k, FIRE)]}), plain(way, root)
            ok(x.seen("refused") == [(50, "refused", "no_work"), (110, "refused", "no_work")] and x.cmds.tobytes() == y.cmds.tobytes() and x.inner.marks == y.inner.marks, f"没停时说 {k}")
        # 最少停满 20 步
        for d in (1, 19, 20, 33):
            for k, word in ((GO, None), (SWAP, FIRE)):
                x = flow(way, root, stops={10: [(STAY, None)], 10 + d: [(k, word)]}, says=till(10), until=60)
                go = x.one("unpaused")
                ok(go.step == 10 + max(20, d) and go.info.get("steps") == max(20, d), f"第 {d} 步说 {k}：第 {go.step} 步才做")
        # 没满时又说停：前面那句作废，锁的位姿不换
        for k, word in ((GO, None), (SWAP, FIRE)):
            x = flow(way, root, stops={10: [(STAY, None)], 15: [(k, word)], 18: [(STAY, None)]}, says=till(10), until=90)
            ok(not x.seen("unpaused") and x.one("paused", 1).info.get("voided") == [k] and x.quiet(10), f"说了 {k} 又说停：{x.seen()}")
        x = flow(way, root, stops={10: [(STAY, None)], 40: [(STAY, None)]}, says=till(10), until=60)
        ok(x.one("paused", 1).info.get("already") is True and len(x.seen()) == 2, "停着又说停")
        # 先继续、又换：只算换；换不成也不照继续动
        x = flow(way, root, stops={110: [(STAY, None)], 115: [(GO, None)], 118: [(SWAP, FIRE)]}, says=till(110), until=200)
        ok(x.seen("refused") == [(130, "refused", "hand_full")] and x.one("refused").info.get("voided") == [GO] and not x.seen("unpaused") and x.quiet(110), f"先继续、又说换不成的换：{x.seen()}")
        x = flow(way, root, stops={10: [(STAY, None)], 15: [(GO, None)], 18: [(SWAP, FIRE)]}, says=till(10), until=60)
        ok(x.one("unpaused").info.get("switched") == FIRE, "先继续、又换")
        # 停着时按钟点来的旧回答：在暂停，什么都不变，解开以后也不补发
        for t, words in ((60, SAYS[way][ASKED]), (110, [FIRE]), (150, [FIRE, PLATE])):
            x = flow(way, root, stops={t: [(STAY, None)], t + 40: [(GO, None)]}, says={**till(t), t: [*till(t).get(t, [])], **({t + 10: words} if t == 60 else {})}, stale=True, until=t + 60) if t == 60 else speak(way, root, t, words, till(t))
            y = flow(way, root, stops={t: [(STAY, None)], t + 40: [(GO, None)]}, says=till(t), until=t + 60)
            ok(len(x.seen("refused")) == len(words) and all(w == "paused" for *_, w in x.seen("refused")) and x.cmds.tobytes() == y.cmds.tobytes() and x.inner.marks == y.inner.marks and not rf.changed(slim(x), slim(y)), f"停着时（第 {t} 步）来了旧回答 {words}：{x.seen()}")
        # 停着时不认识的话：换不了，手上的活不变
        x = change(way, root, 10, "冰箱")
        ok(x.seen("refused") == [(30, "refused", "unknown_skill")] and x.mid.mode == "paused" and (way == "明说" or x.ex.plan is not None and x.ex.name == WITH), f"换成不认识的：{x.seen()}")
        # 又停又继续很多次：不重置步数、随机流
        x = flow(way, root, stops={t: [(STAY, None)] if i % 2 == 0 else [(GO, None)] for i, t in enumerate(range(101, 101 + 21 * 12, 21))}, until=560)
        noise = lambda z: [y["noise"] for y in z.inner.samples if y["instr"] == pd.CODES.index(TOP)]
        a, b = noise(x), noise(plain(way, root))
        ok([k for _, k, _ in x.seen("paused", "unpaused", "refused")] == ["paused", "unpaused"] * 6 and x.inner.n == 2 and len(x.inner.lifts) == 1 and not x.inner.locked and x.moved(0) and len(a) > len(b) > 0 and a[: len(b)] == b, f"反复停、继续：{x.seen()}")
    # 步数上限接着算：放的那句只给 60 步，第 110 步停过 50 步，仍在剧本第 160 步超时
    x = flow("明说", root, says=SAYS["明说"], sc=script(preds={5: lambda t: False}), limits={"pick": 300, "place": 60, "other": 300}, stops={110: [(STAY, None)], 160: [(GO, None)]}, until=260)
    if x.one("handback").step != 210 or x.one("handback").info.get("why") != "timeout":
        bad.append(f"步数上限没有接着算：{x.seen()}")
    # 停住以后手被推开：朝锁住的位姿纠正，再说停也不换位姿
    x = shoved(root)
    bad += x
    return bad


def slim(x):
    return {k: v for k, v in shot(x.ex).items() if not (isinstance(v, int) and not isinstance(v, bool) and v > 10 ** 9) and k.split(".")[1] not in ("log", "issued")}


def speak(way, root, t, words, says):
    """停着的时候，在停的第 10、11 步各说一句普通的下指令。"""
    class Late(Run):
        def go(self, says, after, stops, press, until, *a, **k):
            real = Pausable.act
            left = list(words)

            def act(mid):
                if mid.mode == "paused" and mid.held in (10, 11) and left:
                    mid.set_instruction(left.pop(0))
                    r = mid.take_report()
                    self.events += [(mid.step, r)] if r is not None else []
                return real(mid)
            with mock.patch.object(Pausable, "act", act):
                super().go(says, after, stops, press, until, *a, **k)
    return Late(way, says, AFTER[way], stops={t: [(STAY, None)], t + 40: [(GO, None)]}, root=root, sc=script(opens=OPEN_AT if way == "明说" else 10 ** 9), until=t + 60)


def shoved(root):
    """停着的时候手被推开 8 厘米、转了 0.7 弧度：命令另算；第 10 步又说停，位姿不换。"""
    bad = []
    x = flow("明说", root, stops={10: [(STAY, None)]}, says={0: [pd.PICK]}, until=10)
    w, mid, p0, R0, ad_ = x.world, x.mid, x.p[10].copy(), x.world.R, ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS)
    turn = Rotation.from_rotvec([0.0, 0.7, 0.0])
    for i in range(1, 31):
        cmd = ad_(mid.act(), x.inner.state)
        p, R = x.inner.state["eef_pos"], Rotation.from_quat(x.inner.state["eef_quat"])
        dp, dr = p0 - p, (R0 * R.inv()).as_rotvec()
        cap = lambda v, m: v * min(1.0, m / max(np.linalg.norm(v), 1e-12))
        want = np.r_[cap(dp, 0.05) / 0.05, cap(dr, 0.5) / 0.5, 0.0]
        if np.abs(cmd - want).max() > 1e-9 or cmd[-1] != 0:
            bad.append(f"停住的命令和另算的不同（停的第 {i} 步）")
            break
        mid.sent(cmd)
        state = w.step(cmd)
        if i in (3, 12):
            w.p, w.R = w.p + [0.08, 0, 0], turn * w.R
            state = w._state()
        mid.observe(state)
        if i == 13:
            mid.pause()
    if np.abs(w.p - p0).max() > 1e-6:
        bad.append("推开以后没有回到锁住的位姿")
    return bad


# ======================================================================
# 6 取消：做完的、没做的；之后 100 步；四种执行器
# ======================================================================
def dropped(root, few=True):
    """每一步都取消一次。"""
    bad = []
    for way in SAYS:
        line = Line(way, opens=OPEN_AT if way == "明说" else None)
        for t in range(1, 301, 14 if few else 1):
            bad += drop_faults(way, root, t, line)
    # 停满、抬手的途中已经排了一句：一起取消，报在没做的里面，之后不冒出来
    for way in SAYS:
        for queued, seq in ((PLATE, [PLATE]), *(((WITHOUT, [pd.PICK, QUESTION]),) if way == "照卡片" else ())):
            for t, fin in ((PLACED + 30, [TOP]), (S0 + 10, [])):
                x = flow(way, root, says={**SAYS[way], t - 5: [queued]}, stops={t: [(STAY, None)], t + 30: [(DROP, None)]}, until=t + 130)
                c = x.one("cancelled")
                bad += [] if (c.info.get("finished"), c.info.get("undone")) == (fin, seq) and x.inner.pending is None and x.quiet(t) and x.inner.locked and x.inner.n == 1 + (t > S0) else [f"{way}，第 {t} 步取消，已经排了 {queued}：{c.info}"]
    for what in ("教一次", "裸的"):
        for t in range(1, LAST[what] + 1, 5 if few else 1):
            bad += drop_faults(what, root, t)
    return bad


def drop_faults(way, root, t, line=None):
    bad, ok = [], lambda cond, what: None if cond else bad.append(f"{way}，第 {t} 步取消：{what}")
    if way in SAYS:
        line = line or Line(way, opens=OPEN_AT if way == "明说" else None)
        x = flow(way, root, stops={t: [(DROP, None)]}, until=t + 110, stale=False, says={k: v for k, v in SAYS[way].items() if k <= t})
        c, hand = x.one("cancelled"), line.hand(t)
        fin, und = line.work(t)
        ok((c.step, c.info.get("finished"), c.info.get("undone")) == (t, fin, und), f"做完的、没做的 {c.info.get('finished')} {c.info.get('undone')}，应为 {fin} {und}")
        ok((c.info.get("locked"), c.info.get("why")) == {"empty": (False, None), "unknown": (False, None), "caught": (False, None), "maybe": (True, "maybe_held"), "loose": (True, "not_clear")}[hand], f"锁没锁 {c.info.get('locked')} {c.info.get('why')}")
        rest = [(e.step, e.kind) for _, e in x.events if e.step > t]
        ok(rest == ([(t + 10, "cancelled")] if hand == "caught" else []), f"之后还报了 {rest}")
        ok(x.quiet(t) and all(r["own"] for r in x.rows[t:]) and not x.mid.idle and x.mid.step == t + 110, "之后 110 步没有一直停住")
        ok(x.inner.pending is None and x.inner.rest == 0 and x.inner.lifting is None and x.ex.where()["phase"] == "none" and (way == "明说" or x.ex.plan is None), "活没有清干净")
        return bad
    x, line = Pair(way, root, stops={t: [(DROP, None)]}, until=t + 110), PairLine()
    c, (k, doing) = x.one("cancelled"), line.phase(t)
    second = t >= line.one
    want = ([], []) if k == "none" else ([], [doing]) if way == "裸的" else ([BOWL] if second else [], [STOVE] if second else [BOWL, STOVE])
    ok((c.step, c.info.get("finished"), c.info.get("undone"), c.info.get("hand"), c.info.get("locked")) == (t, *want, "unknown", False), f"{c.step} {c.info}，应为 {want}")
    ok(all(x.own[t:]) and np.abs(x.cmds[t:]).max() < 1e-9 and not [e for _, e in x.events if e.step > t] and not x.mid.idle, "之后没有一直停住")
    if way == "教一次":                                              # 不认识的话：仍然停着；再说新话：照现在的规矩，做好过的那件跳过
        x.mid.set_instruction("冰箱")
        r = x.mid.take_report()
        ok(r is not None and r.kind == "refused" and x.mid.mode == "still" and not x.mid.idle, "取消以后说不认识的")
    x.mid.set_instruction(STOVE)
    ok(x.mid.take_report() is None and x.mid.mode == "run" and x.inner.instruction == STOVE and x.ex.where()["phase"] in ("act", "reposition") if way == "教一次" else x.mid.mode == "run", "取消以后说新话")
    return bad


class Loud:
    """按钟点说话的上层：talk = {第几步: Command 或 [Command]}；reply(ev) → 收到事怎么回。记下收到的每件事。"""

    def __init__(self, first, talk=None, reply=None):
        self.first, self.talk, self.reply, self.trace, self.got = first, talk or {}, reply or (lambda e: CONTINUE), [], []

    def start(self, task):
        self.got = []
        return Command("instruct", self.first)

    def on_event(self, ev):
        self.got.append((ev.step, ev.kind, (ev.info or {}).get("why")))
        return self.reply(ev)

    def on_tick(self, step):
        return self.talk.get(step, CONTINUE)


def through(what, root, planner, stops=None, wrap=True, until=400, which=None, seed=7):
    """经过真的运行循环。stops：直接叫（从 env_step 里，像有人按按钮）。"""
    stops = stops or {}
    if what in SAYS:
        x = flow(what, root, until=0, says={}, wrap=wrap)
        w, inner, mid, spec, ld = x.world, x.inner, x.mid, x.kit.action_spec, run_skill_episode
        w.reset()
        state, step = w._state(), lambda c: w.step(c)
    else:
        w = ms.World()
        inner = ms.middle(w)
        x = Pair(what, root, until=0)
        ex = inner if what == "裸的" else SkillMiddle(inner, w.check, x.ex.store, ORDER["A"])
        mid = Pausable(ex, max_pos=0.05, max_rot=0.5, atoms=ORDER["A"]) if wrap else ex
        spec, ld, state = LIBERO_OSC_ACTIONS, run_episode if what == "裸的" else run_skill_episode, w.state()
        step = lambda c: w.step(c, inner.instruction, inner.repositioning or wrap and mid.own)
    n = [0]

    def env_step(cmd):
        n[0] += 1
        who = mid if hasattr(mid, "sent") else inner
        if hasattr(who, "sent"):
            who.sent(cmd)
        out = step(cmd)
        for k, y in stops.get(n[0], ()):
            mid.command(k, y)
        return out
    out = (which or ld)(planner, mid, "说", state, seed, env_step, adapter=ControlAdapter(spec, LIBERO_OSC_ACTIONS), tick_every=1, max_total_steps=until)
    return out, mid, inner, np.array(w.cmds)


def loops(root):
    """两个运行循环：四种命令转得到；从外面喊停也告诉上层；取消以后走得满 100 步；报的事不丢、不重复；结束前把剩的报完，不多走一步；没套就报错。"""
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    kinds = lambda o: [(e["step"], e["kind"]) for e in o["events"]]
    say = lambda k, x=None: Command(k, x)
    first = {"明说": pd.PICK, "照卡片": WITH, "教一次": "rule-1", "裸的": BOWL}
    for what in first:
        # 上层用命令停、继续；没有别的事报的时候，下一步就告诉上层
        p = Loud(first[what], {10: say(STAY), 40: say(GO)}, lambda e: say("instruct", STOVE) if what == "裸的" and e.kind == "done" and e.instruction == BOWL else CONTINUE)
        o, mid, inner, cmds = through(what, root, p, until=60)
        ok([k for k in kinds(o) if k[1] in ("paused", "unpaused")] == [(10, "paused"), (40, "unpaused")] and np.abs(cmds[10:40]).max() < 1e-9 and [g[:2] for g in p.got] == kinds(o), f"{what}，上层用命令停、继续：{kinds(o)}")
        # 从外面直接喊停：也告诉上层
        p = Loud(first[what])
        o, mid, inner, cmds = through(what, root, p, {12: [(STAY, None)]}, until=60)
        ok(p.got == [(12, "paused", None)] and o["steps"] == 60 and np.abs(cmds[12:]).max() < 1e-9 and o["finish"] == "max_total_steps", f"{what}，从外面喊停：{p.got}")
        # 取消以后再走 100 步，再说新话
        p = Loud(first[what], {150: say("instruct", STOVE if what in ("教一次", "裸的") else FIRE)})
        o, mid, inner, cmds = through(what, root, p, {10: [(DROP, None)]}, until=170)
        ok(kinds(o)[0] == (10, "cancelled") and o["steps"] == 170 and np.abs(cmds[10:150]).max() < 1e-9 and np.abs(cmds[150:]).max() > 1e-3 and mid.mode == "run", f"{what}，取消以后：{kinds(o)[:3]} {o['steps']} {o['finish']}")
        # 最后一步才喊的：不多走一步，也报出来
        for k, want in ((STAY, "paused"), (DROP, "cancelled")):
            p = Loud(first[what])
            o, mid, inner, cmds = through(what, root, p, {12: [(k, None)]}, until=12)
            ok(kinds(o) == [(12, want)] and o["steps"] == 12 == len(cmds), f"{what}，到上限那一步喊 {k}：{kinds(o)} {o['steps']}")
        p = Loud(first[what], {12: Command("finish", reason="够了")})
        o, *_ = through(what, root, p, {12: [(STAY, None)]})
        ok(kinds(o) == [(12, "paused")] and (o["finish"], o["steps"]) == ("够了", 12), f"{what}，上层结束那一步喊停：{kinds(o)}")
        # 没套：两个循环都明确报错
        for k in (STAY, GO, SWAP, DROP):
            for which in (run_episode, run_skill_episode):
                if what == "裸的" and which is run_skill_episode or what != "裸的" and which is run_episode and what == "教一次":
                    continue
                try:
                    through(what, root, Loud(first[what], {5: say(k, FIRE)}), wrap=False, which=which, until=20)
                    bad.append(f"{what}，没套就收到 {k}：没有报错")
                except RuntimeError as e:
                    ok("Pausable" in str(e), f"{what}，没套就收到 {k}：{e}")
                except Exception as e:
                    bad.append(f"{what}，没套就收到 {k}：{type(e).__name__}")
    # 执行器空着那一步（全做完了）喊停：不提前结束；没喊停就照旧结束
    end = through("教一次", root, Loud("rule-1"))[0]
    o, mid, *_ = through("教一次", root, Loud("rule-1"), {end["steps"]: [(STAY, None)]}, until=end["steps"] + 50)
    ok(end["finish"] == "idle" and o["finish"] == "max_total_steps" and [k for _, k in kinds(o)] == ["done", "paused"], f"做完那一步喊停：{o['finish']} {kinds(o)}")
    # 换成一件已经全做好的：当场报做完，不报错
    o, mid, *_ = through("教一次", root, Loud("rule-1"), {end["steps"]: [(STAY, None)], end["steps"] + 25: [(SWAP, "rule-1")]}, until=end["steps"] + 90)
    ok([k for _, k in kinds(o)] == ["done", "paused", "unpaused", "done"] and o["finish"] == "idle", f"换成已经做好的：{o['finish']} {kinds(o)}")
    # run_episode 不取当场的回话：下一步从队里报；在同一步里反复重说也不会打转
    p = Loud(BOWL, {20: say("instruct", STOVE)}, lambda e: say("instruct", STOVE) if e.kind == "refused" and e.step < 26 else CONTINUE)
    o, *_ = through("裸的", root, p, {10: [(STAY, None)]}, until=40)
    ok([g for g in p.got if g[1] == "refused"] == [(s, "refused", "paused") for s in range(20, 27)], f"run_episode，停着时反复下指令：{p.got}")
    o, *_ = through("裸的", root, Loud(BOWL, {20: say("instruct", STOVE)}), {10: [(STAY, None)]}, until=20)
    ok(kinds(o) == [(10, "paused"), (20, "refused")], f"run_episode，最后一步得到的回话：{kinds(o)}")
    # 一步里两件事：停着等的时候，刚报"停下"，里面也报拿稳
    for what in SAYS:
        p = Loud(first[what])
        o, *_ = through(what, root, p, {PICKED - 1: [(STAY, None)]}, until=60)
        ok(sorted(g[:2] for g in p.got) == sorted([(PICKED - 1, "paused"), (PICKED, "picked" if what == "明说" else "ask")]), f"{what}，一步里两件事：{p.got}")
        # 每步只取一件的循环：没取完的往后排，不丢、不重复
        x = flow(what, root, until=PICKED - 1, stops={PICKED - 1: [(STAY, None)]}, says={0: SAYS[what][0]})
        adapter, got = ControlAdapter(LIBERO_OSC_ACTIONS, LIBERO_OSC_ACTIONS), []
        for i in range(30):
            cmd = adapter(x.mid.act(), x.inner.state)
            x.mid.sent(cmd)
            ev = x.mid.observe(x.world.step(cmd))
            got += [ev.kind] if ev is not None else []
            if i == 0:
                x.mid.pause()
            if i == 1:
                x.mid.cancel()
        ok(sorted(got) == sorted(["picked" if what == "明说" else "ask", "paused", "paused", "cancelled", "cancelled"]), f"{what}，每步只取一件：{got}")
    return bad


# ======================================================================
# 7 报的事里带的数；套上不喊停；锁原来那条路；和 F 对得上
# ======================================================================
def report(root):
    bad, ok = [], lambda cond, what: None if cond else bad.append(what)
    x = flow("照卡片", root, stops={110: [(STAY, None)]}, until=112)
    s = {k: v.copy() for k, v in x.inner.state.items()}
    s["obj_pos"][2] += [0.03, 0.04, 0.0]
    s["obj_quat"][1] = Rotation.from_rotvec([0, 0, np.radians(30)]).as_quat()
    s["fixture_qpos"][0], s["fixture_qpos"][3] = 0.12, -0.5
    x.mid.unpause()
    for i in range(20):
        x.mid.act()
        x.mid.observe(s)
    go = next((y for y in x.mid.log if y["kind"] == "unpaused"), {"info": {}})["info"]
    ok(go.get("steps") == 20 and np.allclose(list(go["moved"].values()), [0, 0, 0.05, 0]) and np.allclose(list(go["turned"].values()), [0, 30, 0, 0], atol=1e-6) and np.allclose(list(go["joints"].values()), [0.12, 0, 0, -0.5]), f"停的时候每样东西动了多少：{go}")
    named = Pausable(x.ex, max_pos=0.05, max_rot=0.5, spec=ps.SPEC)
    named.at, named.core.state = s, s
    ok(list(named._moved()["moved"]) == list(ps.SPEC.objects) and list(named._moved()["joints"]) == list(ps.SPEC.joints), "按名字报")
    p = x.one("paused").info
    ok((p.get("doing"), p.get("phase"), p.get("skill"), p.get("already")) == (TOP, "act", WITH, False), f"停下时报的：{p}")
    ok(json.dumps([vars(e) for _, e in x.events]) is not None, "写不进 JSON")
    return bad


def wrapped(root, few=True):
    """套上、一直不喊停：随机的剧本和话，和不套时逐步相同，连里面的每一项也相同。"""
    bad = []
    g = np.random.default_rng(20270301)
    for i in range(12 if few else 120):
        way = ("明说", "照卡片")[i % 2]
        sc = script(up=lambda t, a=int(g.integers(16, 40)), b=int(g.integers(60, 400)): 0.05 if a <= t < b else 0.0, preds={5: base.late(int(g.integers(100, 180))), 9: base.late(int(g.integers(100, 300))), 8: base.late(int(g.integers(0, 300)))}, opens=int(g.integers(100, 200)))
        words = {"明说": [TOP, PLATE, FIRE, pd.PICK], "照卡片": ["柜顶", "盘子", FIRE, PLATE, WITH, WITHOUT, "冰箱"]}[way]
        says = {**{int(t): [words[int(g.integers(len(words)))]] for t in sorted(g.choice(np.arange(20, 500), 6, replace=False))}, 0: SAYS[way][0], 100: SAYS[way][ASKED]}
        lid = (int(g.integers(100, 300)), lambda t, v=float(g.uniform(0, 0.08)): v) if i % 3 == 0 else None
        a, b = (flow(way, root, sc=sc, says=says, after={"ready": FIRE} if i % 4 < 2 else {}, lid=lid, until=560, wrap=w) for w in (True, False))
        same = a.cmds.tobytes() == b.cmds.tobytes() and a.rows == b.rows and [(t, vars(e)) for t, e in a.events] == [(t, vars(e)) for t, e in b.events] and a.inner.marks == b.inner.marks and a.inner.samples == b.inner.samples and a.calls == b.calls and rf.same_ids(shot(a.ex), shot(b.ex))
        bad += [] if same and not a.mid.log else [f"套上不喊停：第 {i} 个剧本不同"]
    for what in ("教一次", "裸的"):
        a, b = Pair(what, root), Pair(what, root, wrap=False)
        n = len(b.cmds)
        bad += [] if a.cmds[:n].tobytes() == b.cmds.tobytes() and a.samples[: len(b.samples)] == b.samples and [vars(e) for t, e in a.events if t <= n] == [vars(e) for _, e in b.events] else [f"套上不喊停：{what} 不同"]
        r = Loud("rule-1" if what == "教一次" else BOWL, reply=lambda e: Command("instruct", STOVE) if e.kind == "done" and e.instruction == BOWL else Command("finish", reason="完") if e.kind == "done" else CONTINUE)
        (o, *_, c), (q, *_, d) = through(what, root, r), through(what, root, r, wrap=False)
        bad += [] if json.dumps(o) == json.dumps(q) and c.tobytes() == d.tobytes() else [f"套上不喊停，经过运行循环：{what} 不同"]
    return bad


def old_lock(root):
    """原来"没退开"那条路：锁住以后报的事，和改之前的代码逐字段相同。"""
    bad = []
    old = ad.before(BEFORE)[0]
    mem = cards(root)
    for way, first in es.WAYS:
        for words in ((FIRE, pd.PICK), (PLATE, FIRE), *(((WITH, "冰箱"),) if first else ())):
            said = {**(first or ad.BASIC), es.STOPPED + 5: words[0], es.STOPPED + 9: words[1]}
            a, b = (ad.Drive(said, lid=es.LOW_LID, slot=mem if first else None, code=c, until=280) for c in (pw, old))
            bad += [] if es.alike(a, b) and a.inner.locked and a.inner.lock["rise"] == a.inner.lifts[-1]["rise"] else [f"{way}，锁住以后说 {words}：和改之前不同"]
    return bad


def like_f(root):
    """和 F 的"停后重算"：同一个假场景，两套接线，记录逐位相同。"""
    bad = []
    for i, (t, first) in enumerate(((1, 60), (7, 40), (8, 30), (33, 50), (100, 10 ** 6), (299, 10 ** 6))):
        def make(first=first):
            return ps.FakeScene(1, lambda s: s.x >= first, push=lambda s: (np.array([0.004, 0, 0]) if s.hold == 5 else np.zeros(3), np.array([0, 0.05, 0]) if s.hold == 7 else np.zeros(3)))
        a, b = ps.play(make(), "C", t, seed=i)[0], basic(make(), t, i)
        d = [k for k in a if k != "meta" and not (k in b and a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes())] + [k for k in a["meta"] if a["meta"][k] != b["meta"].get(k)]
        bad += [] if not d and set(b) == set(a) and [y["kind"] for y in b["meta"]["layer"]] == ["paused", "unpaused"] else [f"第 {t} 步停：和 F 的不同 {d}"]
    return bad


def basic(scene, t, seed):
    import torch
    cfg = ps.Config()
    pol = ps.FakePolicy(scene, cfg.n_action_steps)
    kit = ps.Kit(pol, cfg, lambda s: torch.zeros(512), None, dict(zip(ps.TEXTS, ps.GOALS)), {}, LIBERO_OSC_ACTIONS)
    log, task = ps.SynLog(scene), {"arm": "C", "instr": scene.k, "seed": seed, "t": t, "episode": 0, "start": 0}
    rec = log.arrays({**task, **sg.run_basic(scene, kit, task, ps.TEXTS[scene.k], ps.GOALS, None, log=log, wrap=pause.Pausable)})
    return dict(rec, meta=json.loads(str(rec["meta"])))


CHECKS = (("每一步停、继续", lambda r: stop_anywhere(r, True, False)), ("拿起后停着等的那段", lambda r: stop_anywhere(r, True, True)), ("抬手停过", lifting), ("手的四种状态", table), ("拿没拿稳", grip_checks), ("撞上谁先谁后", order), ("取消以后", dropped), ("经过运行循环", loops), ("报的数", report), ("套上不喊停", wrapped), ("原来的锁", old_lock), ("和 F 对得上", like_f))


# ======================================================================
# 每种规矩故意弄错一次
# ======================================================================
def _swap(cls, name, make):
    return lambda: mock.patch.object(cls, name, make(getattr(cls, name)))


@contextmanager
def _all(*patches):
    with patches[0]():
        if len(patches) == 1:
            yield
        else:
            with _all(*patches[1:]):
                yield


def _then(f):
    """原来的做完再做 f(self)。"""
    def make(real):
        def new(self, *a, **k):
            out = real(self, *a, **k)
            f(self)
            return out
        return new
    return make


def _set(**kw):
    return _then(lambda self: [setattr(self, k, v) for k, v in kw.items()])


P, H = Pausable, HoldMiddle


def _observe_inside(real):
    def observe(self, state):
        if self.own:
            self.ex.observe(state)
            self.core.step -= 1
        return real(self, state)
    return observe


def _grip(g):
    def make(real):
        def act(self):
            c = real(self)
            return EefDelta(c.dpos, c.drot, g) if self.own else c
        return act
    return make


def _no_wait_exception(real):
    def act(self):
        out = real(self)
        if self.mode == "paused" and not self.own:
            self.own = True
            self.now["own"] = True
            return EefDelta(np.zeros(3), np.zeros(3), 0.0)
        return out
    return act


def _boundary_priority(real):
    def boundary(self):
        rank = {"unpause": 0, "switch": 1, "pause": 2, "cancel": 3}
        for one in sorted(self._asked, key=lambda x: rank[x[0]])[:1]:
            self._asked.clear()
            self._asked.append(one)
        return real(self)
    return boundary


def _keep_want(real):
    def pause_(self, voided):
        self._want = [(k, None) for k in voided if k == "unpause"]
        return real(self, voided)
    return pause_


def _fall_back(real):
    def switch(self, text, voided):
        n = len(self.log)
        real(self, text, voided)
        if voided and self.log[n:] and self.log[-1]["kind"] == "refused":
            self._unpause()
    return switch


def _plain_switches(real):
    def say(self, text, mode="new"):
        if self.mode == "paused":
            self.switch(text)
            return
        return real(self, text, mode)
    return say


def _early(real):
    """喊停当场就处理，不等这一步结清。"""
    def pause_(self):
        real(self)
        if self.mode == "run":
            self._boundary()
            self.own = True
    return pause_


def _reissue(real):
    def unpause(self):
        doing = self.ex.where()["doing"]
        real(self)
        if self.mode == "run" and doing is not None and self.core.repositioning is False and getattr(self.core, "lifting", None) is None and not getattr(self.core, "waiting", False) and not getattr(self.core, "rest", 0):
            self.core.gen.manual_seed(1)
    return unpause


def _backward(real):
    def sent(self, cmd):
        was = self.hand
        real(self, cmd)
        if was == "loose" and self.hold is None and cmd[-1] > 0 and self.f is not None:
            self.hand = "caught"
    return sent


def _late_hand(real):
    def observe(self, state):
        was = self.hand
        out = real(self, state)
        if self.hand == "loose" and was == "caught" and self.cmd is not None and self.cmd[-1] > 0:
            self.hand = "caught"
        return out
    return observe


def _rest_clears(real):
    def rested(self):
        out = real(self)
        if self.rest == 0:
            self.hand = "empty"
        return out
    return rested


def _half_way(real):
    def lifted(self):
        if self.state["eef_pos"][2] - self.lifts[-1]["z"] >= self.lift_off.least:
            self.hand = "empty"
        return real(self)
    return lifted


def _not_yet(real):
    """抓到的那一步还算没抓到。"""
    def observe(self, state):
        was = self.waiting
        out = real(self, state)
        self.hand = "maybe" if self.waiting and not was else "caught" if self.waiting else self.hand
        return out
    return observe


def _zero_counts(real):
    def sent(self, cmd):
        if self.own and self.hand is not None and self.hand.text in self.hand.places:
            self.hand.hand = "loose"
        return real(self, cmd)
    return sent


def _cannot_patch(stage):
    def make(real):
        def cannot(self, text):
            h = self.hand
            if h is not None and h.hand == stage:
                keep, h.hand = h.hand, "empty"
                try:
                    return real(self, text)
                finally:
                    h.hand = keep
            return real(self, text)
        return cannot
    return make


def _loose_ok(real):
    """抓到以后不看最后 10 步、也不看停的那一刻。"""
    def cannot(self, text):
        return None if self._holding() and self.ex.place_of(text) is not None else real(self, text)
    return cannot


def _forget_sure(real):
    def cannot(self, text):
        self.sure = True
        return real(self, text)
    return cannot


def _always_watch(real):
    def pause_(self, voided):
        real(self, voided)
        self.watch = self.watch or self._holding() and self.hand.held and self.ex.where()["phase"] == "act"
    return pause_


def _no_check(real):
    def look(self, state):
        self.watch = False
        return real(self, state)
    return look


def _quick(real):
    """不稳一步就报。"""
    def look(self, state):
        h = self.hand
        if self.watch and self._holding() and not h.secure(state):
            self.watch = False
            return self._logged(self.ex.lose())
        return real(self, state)
    return look


def _no_lock(real):
    def lose(self):
        ev = real(self)
        self.locked, self.lock = False, None
        return ev
    return lose


def _cancel_no_lock(stage):
    def make(real):
        def lock_up(self, why):
            if why != stage:
                real(self, why)
        return lock_up
    return make


def _upgrade(real):
    """没抓到时取消，也去查 10 步，拿稳了就不锁。"""
    def cancel(self, voided):
        if self.hand is not None and self.hand.hand == "maybe":
            self.hand.hand = "caught"
        return real(self, voided)
    return cancel


def _no_probe(real):
    def cancel(self, voided):
        real(self, voided)
        self.probe = False
    return cancel


def _forget_held(real):
    def cancel(self):
        real(self)
        self.held = False
    return cancel


def _drop_held_later(real):
    """十步查过了，可是没有把"手里有碗"记回去。"""
    def look(self, state):
        ev = real(self, state)
        if ev is not None and ev.kind == "cancelled":
            self.hand.held = False
        return ev
    return look


def _any_word(real):
    def say(self, text, mode="new"):
        if self.mode == "still" and self._holding() and not self.hand.locked and self.ex.place_of(text) is None and not self.probe:
            self.ex.set_instruction(text)
            self._report, self.mode = self.ex.take_report(), "run"
            return
        return real(self, text, mode)
    return say


def _half_cancel(real):
    """只停住，不清排队的和停满的。"""
    def cancel(self):
        keep = self.rest, self.pending, self.lifting
        real(self)
        self.rest, self.pending, self.lifting = keep
    return cancel


def _only_last(real):
    def tell(self, ev):
        self._queue.clear()
        self._out.clear()
        real(self, ev)
    return tell


def _twice(real):
    def tell(self, ev):
        real(self, ev)
        self._queue.append(ev)
    return tell


def _silent(kind):
    def make(real):
        def tell(self, ev):
            self._logged(ev) if ev.kind == kind else real(self, ev)
        return tell
    return make


def _unlock(real):
    def cancel(self, voided):
        if self.hand is not None and self.hand.locked and self.mode != "run":
            self.hand.locked = False
        return real(self, voided)
    return cancel


def _old_reply(real):
    """第 118 行的旧写法：去读上一次抬了多高。"""
    def say(self, text, mode="new"):
        if self.locked:
            self._report = self._event("handback", why="not_clear", rise=self.lifts[-1]["rise"], dropped=text)
            return
        return real(self, text, mode)
    return say


def _resend(real):
    """停着时被挡住的话，解开以后补发。"""
    def say(self, text, mode="new"):
        real(self, text, mode)
        if self.mode == "paused":
            self.kept = text
    return say


def _send_kept(real):
    def go(self, *a):
        real(self, *a)
        if getattr(self, "kept", None):
            text, self.kept = self.kept, None
            self.ex.set_instruction(text)
    return go


def _blind(real):
    """换之前不查认不认识。"""
    def cannot(self, text):
        no = real(self, text)
        return None if no is not None and no[0] == "unknown_skill" else no
    return cannot


def _wait_lock(real):
    def waited(self, state):
        ev = real(self, state)
        if ev is not None and ev.kind == "handback":
            self.lock_up("unsure")
        return ev
    return waited


def _anytime(real):
    """没停的时候也能换。"""
    def boundary(self):
        for k, x in list(self._asked):
            if k == "switch" and self.mode == "run":
                self._asked.clear()
                self.ex.set_instruction(x)
                return
        return real(self)
    return boundary


def _again_up(real):
    def relift(self):
        real(self)
        p0, q0, g = self.hold
        self.hold = self.state["eef_pos"] + np.array([0, 0, self.lift_off.up]), q0, g
        self.lifts.append(dict(self.lifts[-1], step=self.step, z=float(self.state["eef_pos"][2])))
    return relift


def _region(real):
    """继续时当成重新下达：查起始区域，步数从 0 数。"""
    def unpause(self):
        w = self.ex.where()
        real(self)
        if self.mode == "run" and w["phase"] == "act":
            self.core.instr_step = 0
    return unpause


def _ignore(real):
    return lambda self, *a, **k: None


def _repose(real):
    def pause_(self, voided):
        self.pose = None if self.mode == "paused" else self.pose
        real(self, voided)
        self._lock_pose()
    return pause_


FAULTS = (                                                          # (弄错的规矩, 怎么弄错)
    ("停着时里面的 observe 也在走", (_swap(P, "observe", _observe_inside),)), ("停着时不更新观测历史", (_swap(P, "observe", lambda real: lambda self, s: _no_hist(real, self, s)),)), ("停着时爪子发合", (_swap(P, "act", _grip(1.0)),)), ("停着时爪子发张", (_swap(P, "act", _grip(-1.0)),)),
    ("停着又说停，锁的位姿换了", (_swap(P, "_pause", _repose),)), ("停着等的那段也由外面发命令", (_swap(P, "act", _no_wait_exception),)), ("喊停当场处理，不等这一步结清", (_swap(P, "pause", _early),)),
    ("不等停满 20 步", (lambda: mock.patch.object(P, "reset", _set(least=0)(P.reset)),)), ("后来的停不作废前面的继续", (_swap(P, "_pause", _keep_want),)), ("换不成，退回去照继续动", (_swap(P, "_switch", _fall_back),)), ("几句一起来，先后倒过来", (_swap(P, "_boundary", _boundary_priority),)),
    ("停着时普通的下指令也算换", (_swap(P, "set_instruction", _plain_switches),)), ("停着时被挡住的话，解开以后补发", (_swap(P, "set_instruction", _resend), _swap(P, "_go", _send_kept))), ("没停的时候也能换", (_swap(P, "_boundary", _anytime),)), ("换之前不查认不认识", (_swap(P, "_cannot", _blind),)),
    ("继续时不扔剩下的动作", (_swap(P, "_unpause", lambda real: lambda self: _keep_queue(real, self)),)), ("继续时连续成立不清零", (_swap(P, "_unpause", lambda real: lambda self: _keep_count(real, self)),)), ("继续时重设随机流", (_swap(P, "_unpause", _reissue),)), ("继续时步数从 0 数", (_swap(P, "_unpause", _region),)),
    ("抬手停过，步数不重给", (_swap(H, "relift", _ignore),)), ("抬手停过，又加 6 厘米", (_swap(H, "relift", _again_up),)),
    ("先张又合，退回到拿着", (_swap(H, "sent", _backward),)), ("报放好不算松过手", (_swap(H, "observe", _late_hand),)), ("停满就算退开", (_swap(H, "_rested", _rest_clears),)), ("抬到一半过线就算退开", (_swap(H, "_lifted", _half_way),)), ("抓到的那一步算没抓到", (_swap(H, "observe", _not_yet),)), ("停着时发的 0 也算张爪", (_swap(P, "sent", _zero_counts),)),
    ("没抓到也许换", (_swap(P, "_cannot", _cannot_patch("maybe")),)), ("松过手也许换", (_swap(P, "_cannot", _cannot_patch("loose")),)), ("抓到以后什么都许换", (_swap(P, "_cannot", _cannot_patch("caught")),)), ("换的时候不看最后 10 步", (_swap(P, "_cannot", _loose_ok),)), ("停的那一刻不稳，也许换", (_swap(P, "_cannot", _forget_sure),)),
    ("停的那一刻不稳，也当成掉了", (_swap(P, "_pause", _always_watch),)), ("停着时掉了不报", (_swap(P, "_look", _no_check),)), ("不稳一步就报", (_swap(P, "_look", _quick),)), ("继续时不看最后 10 步", (_swap(P, "_steady", lambda real: lambda self: self.watch or real(self)),)), ("没拿稳不锁", (_swap(H, "lose", _no_lock),)), ("停着等时里面报的没拿稳也锁", (_swap(H, "_waited", _wait_lock),)),
    ("松过手，取消不锁", (_swap(H, "lock_up", _cancel_no_lock("not_clear")),)), ("没抓到，取消不锁", (_swap(H, "lock_up", _cancel_no_lock("maybe_held")),)), ("没抓到时取消，查 10 步就升成抓到", (_swap(P, "_cancel", _upgrade),)), ("取消以后不再查 10 步", (_swap(P, "_cancel", _no_probe),)), ("取消把手里有碗也清了", (_swap(H, "cancel", _forget_held), _swap(P, "_look", _drop_held_later))), ("取消以后拿着碗也接别的话", (_swap(P, "set_instruction", _any_word),)), ("取消不清排队的", (_swap(H, "cancel", _half_cancel),)),
    ("取消能解开锁", (_swap(P, "_cancel", _unlock),)), ("锁着时去读上一次抬了多高", (_swap(H, "set_instruction", _old_reply),)), ("停着、取消以后报空着", (lambda: mock.patch.object(P, "idle", property(lambda self: getattr(self.ex, "idle", False))),)),
    ("一步里几件事，只留最后一件", (_swap(P, "_tell", _only_last),)), ("同一件事报两遍", (_swap(P, "_tell", _twice),)), ("从外面喊停不告诉上层", (_swap(P, "_tell", _silent("paused")),)), ("结束时不把剩的报完", (lambda: mock.patch.object(loop, "leftover", lambda mid: []), lambda: mock.patch.object(skills, "leftover", lambda mid: []))),
    ("没套这一层，把四种话当成指令", (lambda: mock.patch.object(loop, "forward", lambda mid, c: mid.set_instruction(c.instruction or "")), lambda: mock.patch.object(skills, "forward", lambda mid, c: mid.set_instruction(c.instruction or "")))),
    ("做完的、没做的只报正在做的那句", (_swap(SlotMiddle, "work", lambda real: lambda self: self.inner.work()), _swap(SkillMiddle, "work", lambda real: lambda self: {"finished": [], "undone": [self.inner.instruction] if self.where()["doing"] else []}))),
)


def _no_hist(real, self, s):
    keep = self.core.hist.push
    self.core.hist.push = (lambda x: None) if self.own else keep
    try:
        return real(self, s)
    finally:
        del self.core.hist.push


def _keep_queue(real, self):
    q = list(self.core.queue)
    real(self)
    if self.mode == "run":
        self.core.queue.extend(q)


def _keep_count(real, self):
    n = self.core.done_count
    real(self)
    if self.mode == "run":
        self.core.done_count = n


def caught(job):
    """弄错第 i 种 → {哪条检查: 问题几个}。"""
    i, root = job
    out = {}
    with _all(*FAULTS[i][1]):
        plain.cache_clear()
        for name, f in CHECKS:
            try:
                bad = f(root)
            except Exception as e:                                  # 弄错以后跑到报错，也是查出来了
                bad = [f"报错 {type(e).__name__}"]
            if bad:
                out[name] = (len(bad), bad[0])
    plain.cache_clear()
    return out


def run_check(job):
    """真代码。取消、套上不喊停两条，先跑和弄错时一样的那份，再跑全的。"""
    name, root = job
    return name, dict(CHECKS)[name](root) + ({"取消以后": dropped, "套上不喊停": wrapped}[name](root, False) if name in ("取消以后", "套上不喊停") else [])


# ======================================================================
def items(tmp, jobs=None):
    """→ [(名称, 过不过, 看到了什么)]。tmp：可以随便写的空目录。"""
    root = str(Path(tmp) / "sys")
    Path(root).mkdir()
    es.teach(Path(root))
    ad.before(BEFORE)
    out, n = [], jobs or min(14, os.cpu_count())
    with Pool(n, initializer=_threads) as pool:
        every = every_step(root)
        a = pool.imap_unordered(one_stop, every, chunksize=8)
        b = pool.imap_unordered(run_check, [(c, root) for c, _ in CHECKS], chunksize=1)
        c = pool.imap(caught, [(i, root) for i in range(len(FAULTS))], chunksize=1)
        got, checks, faults = dict(a), dict(b), list(c)
    inside = lambda j: j[0] in SAYS and F0 <= j[2] < ASKED
    names = {"明说": "HoldMiddle", "照卡片": "SlotMiddle", "教一次": "SkillMiddle", "裸的": "Cerebel"}

    def add(name, bad, text):
        out.append((name, not bad, text + f"。有问题的 {len(bad)} 个 {bad[:2] or ''}"))
    for title, pick, tell in (("每一步都试一次停、继续（里面自己停着等的那段另查）", lambda j: not inside(j), "停的时候里面除了状态、历史、总步数每一项都不变，爪子发 0，手不动；继续以后每一步的阶段、采样、报的事、手的状态都和另写的时间线相同；手上没有活的，回一句，仍然停着"),
                              ("拿起后停着等的那段：每一步都试一次，和不停时一样", inside, "命令、采样、报的事、每一步的阶段和没停过的逐位相同；钟点到了的答话，等继续以后再说")):
        js = [j for j in every if pick(j)]
        count = "，".join(f"{names[w]} {sum(j[0] == w for j in js)}" for w in names if any(j[0] == w for j in js))
        add(title, [y for j in js for y in got[j]] + checks[CHECKS[title.startswith("拿起后")][0]], f"共 {len(js):,} 次（{count}），停 20 步的走完那一步才喊，停 80 步的走到一半就喊。{tell}")
    say = {"抬手停过": "停在抬手的第 1、10、19 步，手起步慢：继续以后重新给满 20 步，目标不变，净升高从原起点算，只记一次，不误锁；一度过线又落回来不算退开；抬到一半过了线就停，不许换，取消就锁",
           "手的四种状态": "空着、没抓到、抓到以后、松过手，每格的换和取消；没抓到停在抓到的前一步；松过手的试了先张又合、从没张过爪就报放好、停满、抬手；拿着碗取消以后再说放哪儿，不先移位；锁住以后说什么都再交还一次，停、继续、换、取消都解不开",
           "拿没拿稳": "停着时掉了、滑了、合到底；坏 9 步又好；停的那一刻就低；碗在柜顶手已张开；停着等时掉了；头 10 步里停；没拿就放；没拿起来以后",
           "撞上谁先谁后": "停令和做完、停满、自动换下一件、抬完、移位完、报拿稳落在同一步；同一步来几句，先后随便；最少 20 步；后来的停作废前面的；先继续又换不成；停着时来了旧回答；没停时说继续和换；反复停和继续；停住的命令另算",
           "取消以后": "四种执行器，每一步都取消一次：做完的、没做的和时间线相同，该锁的锁，之后 110 步一直停住，不报空着、不报做完，排队的不冒出来；再说新话",
           "经过运行循环": "两个循环，四种执行器：上层用命令、从外面直接喊；取消以后走得满；到上限、上层结束、做完空着那一步才喊的也报出来，不多走一步；一步里两件事都报到、只报一次；没套就收到四种命令，都报错",
           "报的数": "每样东西挪了多少、转了多少、抽屉和旋钮变了多少；停下时报的各项；都能写进 JSON", "套上不喊停": "120 个随机剧本，明说、照卡片，另有「教一次」和裸的：命令、事件、采样、里面的每一项都和不套时相同",
           "原来的锁": f"没退开锁住以后再说各种话，和改之前（{BEFORE}）的代码逐字段相同", "和 F 对得上": "同一个假场景，停在 6 个不同的步，走真接口的记录和 F 的「停后重算」逐位相同"}
    for name, _ in CHECKS[2:]:
        add(name, checks[name], say[name])
    missed = [FAULTS[i][0] for i, x in enumerate(faults) if not x]
    out.append(("每种规矩故意弄错一次，都查得出", not missed, f"{len(FAULTS)} 种，没查出的 {len(missed)} 种 {missed or ''}。各由哪条查出：" + "；".join(f"{FAULTS[i][0]} → {'、'.join(x) or '没有'}" for i, x in enumerate(faults))))
    return out


def _threads():
    import torch
    torch.set_num_threads(1)


def main():
    with tempfile.TemporaryDirectory() as d:
        res = items(d)
    for name, ok, text in res:
        print("过" if ok else "没过", name, "——", text)
    assert all(ok for _, ok, _ in res)
    print(f"合成检查 {len(res)} 项全过")


if __name__ == "__main__":
    assert pickwait.WINDOW == HOLD10 and pickwait.REST == REST and rs.S == S0
    main()
