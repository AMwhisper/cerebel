"""接进流程（R）的接线：把 runtime/follow.py 套进新入口（乙），和放进旧的几条接线里核（甲）；说话的剧本，滑的那一层，多记的几列（设计见 docs/gen2/in_flow.md 和登记）。旧文件一个不改，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = again(scene, kit, 教过的目录, 时刻表, init, seed, log)        # 甲 off：照旧记录的时刻表重放，关着
    r, full = single(scene, kit, task, text, goals, init, log)             # 甲 single：P 的接线，外面那层换成新的；scene 是 P 的 place 包好的
    r, full = apart(scene, kit, task, text, goals, init, fixtures, log)    # 甲 apart：gen2_feel 的接线，不在表里的
    r, full = flow(scene, kit, 教过的目录, task, init, log)                  # 乙：两支只差外面套哪一层；scene 是这里的 place 包好的

一步里的先后：处理上一步结清以后收到的话 → 中间层出命令 → 要滑的先平移 → 执行 → 读状态 → 中间层记账、看拿没拿起来、看门、认 → 报的事交给剧本，剧本当步说话 → 记完 → 剧本按停。
Eye     每一步看清：这一步的命令是谁发的，第几句，用的是第几口的第几个，扔掉的是哪几个，这一句的几个记号。两支一样看，不进中间层
          合、张都只看策略发的；真的拿起来 = 这一步是策略发的，爪子 > 0，要抓的比这一句第一次叫策略以前高 LIFT 以上，两指还隔着 GRIP 以上，第一次成立的那一步；拿稳了（held）再说的新句，不算又拿起来一次
Script  Relay 的子类，只多两样：到时候说下一句、按停；交还、被拒当步结束，最后一句报做完以后再走 TAIL 步结束
Glide   包在摆场景的外面：该滑的那几步先平移一段再执行；平移前后各记一份整个仿真状态；每一步第一个小拍以前读控制器用的那个点，不另外 forward
"""
from dataclasses import replace

import numpy as np

from cerebel.evaluation import again as ag
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import feel as fl
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation import walk as wk
from cerebel.evaluation.cap import LightArm
from cerebel.evaluation.entry import Wide
from cerebel.evaluation.entry_b import Timed
from cerebel.evaluation.entry_rig import Waiting, assemble, drive
from cerebel.evaluation.follow_flow import SAID, layer, rows
from cerebel.evaluation.pause import PauseLog
from cerebel.evaluation.pickwait_design import STOVE, STOVE_GOAL
from cerebel.evaluation.stopgo import SwapLog
from cerebel.protocols import Command
from cerebel.runtime.follow import GOAL, Follow
from cerebel.runtime.pause import PAUSED
from cerebel.upper.relay import Relay

WHO = ("策略", "停住", "没有活停住", "移位", "停着等", "停满", "抬手", "里面停住")      # follow_who 存它在这里的下标；前三样之外都是中间层自己发的
POLICY, OUTSIDE, STILL, MOVE, WAITED, REST, LIFTING, INSIDE = range(8)
PREDS = (*SAID.values(), STOVE)                                     # follow_pred 每一列是哪一句的谓词
CHUNK = 8
TOUCH = ("cap_contact_step", "cap_contact_body", "cap_contact_subs", "cap_bodies")      # 手臂记录里只留碰着什么的几样
ACCOUNT, NOW_ONLY = ("u", "a", "B", "w", "S"), ("o", "aim", "away", "seen")      # 每步记的账；后几样只在账是当前这句的时候才有
WHY = ("不滑", "开局就摆好了", "滑满了", "没拿稳", "没停成", "没拿起来", "合过爪了", "张过爪了", "回合结束了")


def who(mid, action):
    """这一步的命令是谁发的；出了命令、还没执行的时候看。"""
    c = mid.core
    if action is not None:
        return POLICY
    if mid.own:
        return OUTSIDE if mid.now["mode"] == PAUSED else STILL
    if c.hold is None:
        return MOVE
    return WAITED if c.waiting else REST if c.rest else LIFTING if c.lifting is not None else INSIDE


class Eye:
    def __init__(self, tap, table):
        self.tap, self.table = tap, table

    def start(self, state):
        self.step, self.state, self.lines = 0, state, {}            # 走完几步；最新的真状态；第几句 → 这一句的记号
        self.k, self.left, self.lost, self.by, self.at = -1, 0, [], None, None      # 第几口；手上还剩几个；扔掉的；这一步谁发的；这一步的爪子命令

    def drop(self, step):
        """手上那一口剩下的不要了。step：走完第几步以后扔的。"""
        self.lost.append([self.k, CHUNK - self.left, CHUNK - 1, step])
        self.left = 0

    def before(self, mid, action, cmd):
        """→ 这一步要记的几样。"""
        c = mid.core
        self.by, self.at, self.n, fresh = who(mid, action), float(cmd[-1]), getattr(c, "n", 0), len(self.tap.chunks) > self.k + 1
        if self.left and (fresh or self.by != POLICY and not c.queue):
            self.drop(self.step)
        if fresh:
            self.k, self.left = self.k + 1, CHUNK
        i = CHUNK - self.left
        if self.by == POLICY:
            self.left -= 1
            if self.n not in self.lines:
                row = self.table.get(c.instruction)
                self.lines[self.n] = {"n": self.n, "text": getattr(c, "text", c.instruction), "from": self.step + 1, "thing": None if row is None else row.thing, "low": None if row is None else float(self.state["obj_pos"][row.thing][2]), "held": bool(getattr(c, "held", False)), "took": 0, **dict.fromkeys(("near", "shut", "open", "lift", "let"))}
                self.close_by()
        if len(c.queue) != self.left:
            raise RuntimeError(f"第 {self.step + 1} 步，手上还剩 {len(c.queue)} 个动作，该剩 {self.left} 个")
        mine = self.by == POLICY
        return {"follow_who": np.int8(self.by), "follow_policy": mine, "follow_raw": self.tap.chunks[self.k][i].copy() if mine else np.zeros(CHUNK - 1, np.float32), "follow_chunk": np.int16(self.k if mine else 0), "follow_index": np.int8(i if mine else 0)}

    def close_by(self):
        x = self.lines[self.n]
        if x["thing"] is not None and x["near"] is None and np.linalg.norm(self.state["eef_pos"] - self.state["obj_pos"][x["thing"]]) < nd.CLOSE_BY:
            x["near"] = self.step

    def after(self, mid, state):
        """这一步走完、中间层也看过以后。"""
        self.step, self.state, x = self.step + 1, state, self.lines.get(self.n)
        if self.by == POLICY:
            x["took"] += 1
            q = state["gripper_qpos"]
            if self.at > 0 and x["shut"] is None:
                x["shut"] = self.step
            if self.at < 0 and x["open"] is None:
                x["open"] = self.step
            if self.at < 0 and x["lift"] is not None and x["let"] is None:
                x["let"] = self.step
            if x["lift"] is None and not x["held"] and x["thing"] is not None and self.at > 0 and float(state["obj_pos"][x["thing"]][2]) - x["low"] > ad.LIFT and q[0] - q[1] >= ad.GRIP_MIN:
                x["lift"] = self.step
        if x is not None:
            self.close_by()
        if self.left and not mid.core.queue:
            self.drop(self.step)


# ======================================================================
# 多记的几列
# ======================================================================
class Notes:
    """加在两种逐步记录上。book：有账的才记账。"""
    eye = book = None

    def open_eye(self, eye, state):
        self.eye = eye
        eye.start(state)

    def note_before(self, mid, action, cmd):
        self.book = getattr(mid, "book", None)
        self._add(**self.eye.before(mid, action, cmd))

    def note_after(self, mid, state):
        self.eye.after(mid, state)
        b = self.book
        if b is not None:
            self._add(follow_book=b.live, follow_door=bool(b.live and b.door), follow_new=np.int8(b.new if b.live else 0), **{f"follow_{c}": getattr(b, c).copy() for c in ACCOUNT}, **{f"follow_{c}": getattr(b, c).copy() if b.live else np.zeros(2) for c in NOW_ONLY})


class FlowLog(Notes, SwapLog):
    """新入口的逐步记录，另加 follow_ 那几列，和每一步六句话各自的谓词。"""

    def __init__(self, scene, goals):
        super().__init__(scene, STOVE_GOAL)
        self.wanted = [goals[x] for x in PREDS]

    def start(self, state):
        super().start(state)
        self.arm = LightArm(self.scene.physics)                     # 手臂和爪子碰着什么；仿真是 reset 时新建的，落稳以后才挂上
        self.arm.attach()

    def arrays(self, meta):
        return {**super().arrays(meta), **{f"follow_{k}": v for k, v in self.arm.finish().items() if k in TOUCH}}

    def before_layer(self, mid, inner, action, cmd):
        self.mid = mid
        super().before_layer(mid, inner, action, cmd)
        self.note_before(mid, action, cmd)

    def after_step(self, state, count):
        super().after_step(state, count)
        self._add(follow_pred=np.array([bool(self.scene.check(g)) for g in self.wanted]))
        self.note_after(self.mid, state)


class BasicLog(Notes, PauseLog):
    """run_basic 那条路的逐步记录，另加 follow_ 那几列。mid 由接线放进来。"""
    mid = None

    def before_step(self, now, action, cmd):
        super().before_step(now, action, cmd)
        self.note_before(self.mid, action, cmd)

    def after_step(self, state, now, task, count):
        super().after_step(state, now, task, count)
        self.note_after(self.mid, state)


# ======================================================================
# 滑
# ======================================================================
class Glide:
    """slide：inflow_design 里那一格的 Slide，没有就只看点。vector：整段 (x, y)，米。自己的东西都带 glide_ 开头，不挡住里面场景的。"""

    def __init__(self, scene, slide=None, vector=None):
        self.scene, self.glide_slide, self.glide_eye, self.glide_script = scene, slide, None, None
        self.glide_name = None if slide is None else nd.moved(slide)
        self.glide_piece = None if slide is None else np.array([vector[0], vector[1], 0.0]) / nd.PIECES

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def reset(self, init=None, seed=None, fixtures=None):
        state = self.scene.reset(init, seed=seed, fixtures=fixtures)
        self.glide_went, self.glide_rows, self.glide_hits, self.glide_points, self.glide_fresh = [], [], [], [], False
        self.glide_watch()
        return state

    def glide_watch(self):
        ph = self.scene.physics
        sim, one = ph.sim, ph.sim.step
        site = sim.model.site_name2id(ph.arm_controller().eef_name)

        def step(*a, **kw):
            if self.glide_fresh:
                self.glide_fresh = False
                self.glide_points.append(np.array(sim.data.site_xpos[site]))
            return one(*a, **kw)
        sim.step = step

    def glide_due(self):
        """马上要走的这一步该不该滑。"""
        x, eye = self.glide_slide, self.glide_eye
        if x is None or x.when == "start":
            return False
        s, first = eye.step + 1, None
        if x.when == "wait":
            first = None if self.glide_script.f is None else self.glide_script.f + nd.AFTER_STOP
        elif x.when == "stop":
            first = None if self.glide_script.pressed is None else self.glide_script.pressed + nd.AFTER_STOP
        elif x.when == "lift":
            L = eye.lines.get(0, {}).get("lift")
            first = None if L is None else L + nd.AFTER_LIFT
        return first is not None and first < s <= first + nd.PIECES and self.glide_mark() is None

    def glide_mark(self):
        """发过什么就不再滑：第几步发的。发的那一步照样滑，下一步起不滑。"""
        x = self.glide_slide
        return None if not x.ends else self.glide_eye.lines.get(x.line, {}).get({"close": "shut", "let": "let", "open": "open"}[x.ends])

    def step(self, cmd):
        self.glide_went.append(self.glide_due())
        if self.glide_went[-1]:
            ph = self.scene.physics
            before = ph.flat_state()
            ph.translate_object(self.glide_name, self.glide_piece)
            self.glide_rows.append((len(self.glide_went), before, ph.flat_state()))
            self.glide_hits.append(sorted(ph.contacts_of(self.glide_name) - {"table"}))
        self.glide_fresh = True
        return self.scene.step(cmd)

    # ---------------- 记 ----------------
    def glide_why(self):
        x, up = self.glide_slide, self.glide_script
        if x is None:
            return WHY[0]
        if x.when == "start":
            return WHY[1]
        if len(self.glide_rows) == nd.PIECES:
            return WHY[2]
        if x.when == "wait" and up.f is None:
            return WHY[3]
        if x.when == "stop" and up.pressed is None:
            return WHY[4]
        if x.when == "lift" and self.glide_eye.lines.get(0, {}).get("lift") is None:
            return WHY[5]
        return WHY[8] if self.glide_mark() is None else WHY[6] if x.ends == "close" else WHY[7]

    def glide_arrays(self):
        n = len(self.glide_rows)
        flat = [np.array([r[i] for r in self.glide_rows], float) if n else np.zeros((0, len(self.scene.physics.flat_state()))) for i in (1, 2)]
        return {"follow_point": np.array(self.glide_points), "follow_slide": np.array(self.glide_went, bool), "follow_slide_step": np.array([r[0] for r in self.glide_rows], np.int16), "follow_slide_before": flat[0], "follow_slide_after": flat[1]}

    def glide_told(self):
        return {"what": self.glide_name, "when": self.glide_slide and self.glide_slide.when, "piece": None if self.glide_piece is None else self.glide_piece.tolist(), "pieces": len(self.glide_rows), "why": self.glide_why(), "hits": self.glide_hits}


# ======================================================================
# 说话的剧本
# ======================================================================
class Script(Relay):
    """说什么、什么时候说，都照这一格的剧本。话走传话那条路，不直接叫中间层；按停也是说"停"。"""

    def __init__(self, words, cell, eye, **kw):
        super().__init__(words, **kw)
        self.cell, self.eye = cell, eye
        self.f = self.pressed = self.end = None                     # 开始停住等的那一步（报拿稳时才知道）；第几步结清以后按的停；最后一句第几步报做完
        self.over = False                                           # 已经说了结束：记完以后不再按停
        self.left, self.last, self.cue, self.made = list(cell.say[1:]), cell.say[0], None, 0      # 还没说的；最近说的；这一步该说下一句了；报过几次做完
        self.say(cell.say[0])                                       # 开局以前排好

    def due(self, step):
        """这一步结清时该说的话。"""
        if self.pressed is not None and step == self.pressed + nd.HOLD:
            return self.cell.then
        if self.left and (self.cue == step or self.last == nd.PICK and self.f is not None and step == self.f + nd.WAIT):
            self.last = self.left.pop(0)
            return self.last
        return None

    def on_event(self, ev):
        out, info = super().on_event(ev), ev.info or {}
        if ev.kind == "picked":
            self.f = info["stopped_at"]
        elif ev.kind == "done":
            self.made += 1
            if not self.left:
                self.end = ev.step
            elif not self.last.startswith("放到"):                  # 不是放碗的：报做完就说下一句；放碗的等退开
                self.cue = ev.step
        elif ev.kind == "clear":
            self.cue = ev.step
        elif ev.kind in ("handback", "refused"):
            self.over = True
            return Command("finish", reason=f"{ev.kind}:{info.get('why')}" + (f":{info['window']}" if info.get("window") else ""))
        return out

    def on_tick(self, step):
        if self.end is not None and step >= self.end + nd.TAIL:
            self.over = True
            return Command("finish", reason="剧本走完")
        x = self.due(step)
        if x is not None:
            self.say(x)
        return super().on_tick(step)

    def press(self, step, now=None):
        """记完以后：该按停了没有。那一句已经报过做完的不按。"""
        c, x = self.cell.stop, self.eye.lines
        if not c or self.over or self.pressed is not None or self.made:
            return
        a, b = x.get(0, {}), x.get(1, {})
        if c == "far" and a.get("took") == nd.FAR_STEPS or c == "swap" and b.get("took") == nd.SWAP_STEPS or c == "near" and a.get("near") is not None and step == a["near"] + nd.NEAR_AFTER or c == "held" and a.get("lift") is not None and step == a["lift"] + nd.HELD_AFTER:
            self.pressed = step
            self.say("停")


# ======================================================================
# 乙，和甲 off
# ======================================================================
strip = lambda xs: [{k: v for k, v in x.items() if k != "t"} for x in xs]      # 几点几分每次不同，不记


def fed(tap):
    """每次采样喂的手、四样东西、标记点。"""
    return {k.replace("fed_", "follow_"): v for k, v in tap.arrays().items()}


def place(scene, t, goal, vec=None):
    """照清单里的一项把场景包好：开局照 N 的手续（没挪的也平移 0、落稳），外面再包滑的那一层。"""
    c = nd.CELLS[t["batch"]][t["cell"]]
    return Glide(wk.place(scene, t, goal), c.slide, vec)


def talk(scene, kit, root, upper, layer_, init, seed, limit, log):
    """装起来，走一轮。upper(rig, eye) → 上层。"""
    tap = wk.Tap(kit.policy)
    eye = Eye(tap, rows(scene.state_spec))
    state = scene.reset(init, seed=seed)
    rig = assemble(replace(kit, policy=tap), scene, root, lambda s: scene.check(kit.goals[s]), middle=Wide, layer=layer_)
    tap.mid, up = rig.mid, upper(rig, eye)
    log.open_eye(eye, state)
    scene.glide_eye, scene.glide_script = eye, up
    late = {int(k): [v] for k, v in up.late.items()} if hasattr(up, "late") else None
    out = drive(rig, up, scene, state, seed, log=log, late=late, on_step=getattr(up, "press", None), max_steps=limit)
    more = {"f": rig.core.f, "z0": rig.core.z0, "told": strip(up.told), "heard": strip(up.heard), "limit": limit, "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps}
    mine = {"feeds": tap.rows, "calls": tap.calls, "lines": list(eye.lines.values()), "dropped": eye.lost, "diary": rig.mid.book.diary if hasattr(rig.mid, "book") else None, "slid": scene.glide_told()}
    return dict(out, **more, **mine), {**fed(tap), "follow_chunks": np.array(tap.chunks, np.float32).reshape(-1, CHUNK, 7), **scene.glide_arrays()}


def again(scene, kit, root, times, init, seed, log):
    """照旧记录的时刻表，关着重放一遍（同 entry_b.replay）。scene：外面包一层什么都不滑的 Glide。"""
    def upper(rig, eye):
        up = Timed(rig.words, {**{int(k): [v] for k, v in times["when"].items()}, times["end"]: ["退出"]})
        up.late = times["late"]
        up.say(times["first"])
        return up
    return talk(scene, kit, root, upper, Waiting, init, seed, 1000 - scene.settle_steps, log)


def flow(scene, kit, root, t, init, log):
    c, box = nd.CELLS[t["batch"]][t["cell"]], {}

    def upper(rig, eye):
        box["up"] = Script(rig.words, c, eye)
        return box["up"]
    r, full = talk(scene, kit, root, upper, layer(kit, scene) if t["way"] == nd.ON else Waiting, init, t["seed"], nd.MOST, log)
    up = box["up"]
    return dict(r, pressed=up.pressed, picked_from=up.f, ended=up.end), full


# ======================================================================
# 甲 single、apart：新的这层放进旧的接线，旧接线要的几样说法在这里转一下
# ======================================================================
class Bench(Follow):
    """从头到尾一句话的旧接线：开局时把记录的那几样也开起来。log、eye 由接线放进来。"""

    def fit(self, log, eye):
        self.log_, self.eye, log.mid, eye.tap.mid = log, eye, self, self
        return self

    def reset(self, state, seed):
        super().reset(state, seed)
        self.log_.open_eye(self.eye, state)


class Single(Bench):
    """again.run 要的：P 那几列、第几步换、门和认。都从新的账里抄，不另算。"""

    def reset(self, state, seed):
        super().reset(state, seed)
        r = self.first
        self.kept, self.used = [], []
        self.starts = [(state["obj_pos"][r.thing, :2] - np.asarray(r.old[0])).tolist(), (state[r.goal[0]][r.goal[1][0], :2] - np.asarray(r.old[1])).tolist()]      # 开局两样各偏多少，只给 P 的 meta 用

    def view(self):
        out = super().view()
        self.used.append(np.array(self.book.goals))
        return out

    def observe(self, state):
        ev, b = super().observe(state), self.book
        self.kept.append((b.u, b.a, b.B, b.w, b.S, b.over is not None, b.door, bool(b.new), b.seen, b.aim, b.away))
        return ev

    def arrays(self):
        names = ("walk_u", "walk_a", "walk_B", "walk_w", "walk_S", "walk_over", "again_open", "again_new", "again_seen", "again_aim", "again_goal")
        return {"walk_raw": np.array(self.log_.rows["follow_raw"]), **{k: np.array(v) for k, v in zip(names, zip(*self.kept))}, "again_used": np.array(self.used)}

    def facts(self, what):
        return [x for x in self.book.diary if x["what"] == what]

    def told(self):
        L = self.book.lifted
        later = [] if L is None else [self.kept[L - 1][-1].tolist(), *(x["off"] for x in self.facts("learn") if x["which"] == GOAL)]      # 拿起来那一刻量的，和以后每次认的
        return {"on": True, "D1": self.starts[0], "D2": [self.starts[1], *later], "changed": L, "over": self.book.over}

    def heard(self):
        name = {"一开始就近": ag.AT_ONCE}
        return {"shut": [[x["which"], x["step"], name.get(x["why"], x["why"])] for x in self.facts("shut")], "news": [[x["which"], x["step"], x["off"]] for x in self.facts("learn")]}


class Apart(Bench):
    """feel.run 要的几样：从来不停，都是空的。"""
    lent, on, far, turn = False, False, fl.FAR, fl.TURN

    def reset(self, state, seed):
        super().reset(state, seed)
        self.stops = []


def bench(run, cls, scene, kit, t, text, goals, init, fixtures, log):
    """走旧的一条接线，只把外面那层换成新的。"""
    tap, box = wk.Tap(kit.policy), {}

    def make(inner, on=None, thing=None, goal=None, old=None, **kw):
        mid = box["mid"] = layer(kit, scene, cls)(inner, **kw).fit(log, Eye(tap, rows(scene.state_spec)))
        mid.first = mid.table.get(text)
        if thing is not None and (mid.first.thing, mid.first.goal, mid.first.old) != (thing, (goal[0], tuple(goal[1])), old):
            raise RuntimeError("表里那一行和 P 的不一样")
        return mid
    r, full = run(scene, replace(kit, policy=tap), t, text, goals, init, fixtures, log, make)
    return dict(r, dropped=log.eye.lost, diary=box["mid"].book.diary, lines=list(log.eye.lines.values())), full, tap


def single(scene, kit, t, text, goals, init, log):
    """P 的 again.run。scene 是 again.place 包好的。"""
    return bench(ag.run, Single, scene, kit, t, text, goals, init, None, log)[:2]


def apart(scene, kit, t, text, goals, init, fixtures, log):
    """gen2_feel 的 feel.run。scene：外面包一层什么都不滑的 Glide。"""
    r, full, tap = bench(fl.run, Apart, scene, kit, t, text, goals, init, fixtures, log)
    return dict(r, calls=tap.calls), {**full, **fed(tap), "follow_chunks": np.stack(tap.chunks), "follow_point": np.array(scene.glide_points)}


if __name__ == "__main__":
    from cerebel.evaluation import inflow_synth
    inflow_synth.main()
