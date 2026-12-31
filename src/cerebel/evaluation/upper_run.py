"""上层直接指挥（U）跑一局：谁说话、怎么收尾、记什么（设计见 docs/gen2/upper_direct.md 第 4 节和登记）。场景由调用方给，本模块不载入 LIBERO。

    r, arrays = play(scene, kit, 教过的目录, task, init, goals, outlet)      # task：upper_plan 里的一局；goals：11 条指令的谓词，按编号；outlet：真叫模型的出口，不联网的不用给
    np.savez_compressed(path, **arrays)

谁说话
  Reader   照剧本：报完成说下一句，放碗的等手退开了再说；交还、被拒就结束。“拿起碗，放到…”= 两句挨着说
  Played   上层指挥（director.Director），加一个剧本里的人（Person）。结束：它说做完了、做不到、等人而没有人答；锁住、次数用满、连不上、不合格式两次、同一句超时两次；谁也不会再叫它了。各记各的名字
一步里的先后（on_tick）：到顶没有 → 收尾 → 剧本里的人说话 → 收答复、补按停、该问就问（turn）→ 该不该结束 → 传话那一层
收尾（Ender）  结束的那一步起不再问、不再说，外面的问题作废；先等停满、抬手走完，再由外面那层按一次“停”（早就停着的不重新锁，还记着“继续”“换”的撤掉），再走 TAIL 步
到顶     走满 MOST 步还没结束的，当步停住，照样收尾
老的     照 scripts/chat_upper.py 的做法装（最早的中间层、LLMPlanner、提示词 v2、最多 4 张画面），等回话时仿真停着；结束以后由这里照同一个公式另发 TAIL 步停住，爪子 0
记什么   新的走 T 的逐步记录（elbow.ElbowLog），另加 upper_pred：11 条指令各自的谓词，T + 1 行，第 0 行是开局；老的走 StepLog，同样加这一列
         asks 每次问的一行，voiced 给人听的，halts 人一开口按的停，spoken 剧本里的人什么时候说的，over 为什么、第几步结束的，still 从第几步起停在原地
         clock 分段记时：重来落稳、走一步、画图、采样、等模型、排队
"""
import json
import time
from dataclasses import asdict, replace

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.control import ControlAdapter
from cerebel.envs.libero.steplog import StepLog
from cerebel.evaluation import align as al
from cerebel.evaluation import elbow as eb
from cerebel.evaluation import elbow_design as ed
from cerebel.evaluation import inflow as nf
from cerebel.evaluation import inflow_design as nd
from cerebel.evaluation import leave as lv
from cerebel.evaluation import upper_flow as uf
from cerebel.evaluation import upper_plan as plan
from cerebel.evaluation import walk as wk
from cerebel.evaluation.entry_design import OTHERS
from cerebel.evaluation.entry_rig import Waiting, drive
from cerebel.evaluation.follow_flow import rows
from cerebel.evaluation.pickwait_design import PICK, STOVE
from cerebel.evaluation.redirect import limited
from cerebel.evaluation.redirect_design import DONE_HOLD, GOAL, TEXT
from cerebel.protocols import CONTINUE, Command, EefDelta, PolicyAction
from cerebel.runtime import TICK_EVERY, Cerebel, Repositioner, StallDetector, run_episode
from cerebel.upper import LLMPlanner
from cerebel.upper.clients import ScriptedClient
from cerebel.upper.director import CAUGHT, COMMA, EMPTY, LIFT, PAUSED, REST, RUN, Director
from cerebel.upper.eyes import Eyes
from cerebel.upper.relay import Relay

TEXTS = [{**OTHERS, **TEXT, 8: STOVE}[k] for k in range(11)]        # 11 条整句，按编号；upper_pred 的列
CAP, NOBODY = "cap", "nobody"                                       # 到顶；没有人再叫它了
CEILING = plan.HORIZON - 10                                         # 收尾也走不到的上限：环境的上限减去落稳的步数


# ======================================================================
# 收尾
# ======================================================================
class Ender:
    """加在 Relay 的子类前面。over：{"why", "step"}；still：从第几步起停在原地。"""
    over = still = None

    def end(self, why, step):
        if self.over is None:
            self.over = {"why": why, "step": step}
            self.hush()

    def hush(self):
        """不再说：没轮到的、先记着的都不要了。"""
        with self._key:
            self._line.clear()
            self._s = replace(self._s, early=None)

    def closing(self, step):
        """收尾的一步 → 命令；没在收尾 → 空。"""
        if self.over is None and step >= plan.MOST:
            self.end(CAP, step)
        if self.over is None:
            return None
        with self._key:
            self._step = step
            self._settle(step)
        x = self.look()
        if self.still is None and not (x.mode == RUN and x.phase in (REST, LIFT)):
            if x.mode == RUN or x.pending:
                self.mid.pause()
            self.still = step
        return Command("finish", reason=self.over["why"]) if self.still is not None and step >= self.still + plan.TAIL else CONTINUE


class Reader(Ender, Relay):
    def __init__(self, words, say, **kw):
        super().__init__(words, **kw)
        self.left, self.cue = list(say), None                       # 还没说的；该在哪一步说下一句
        self._next()                                                # 开局以前排好

    def _next(self):
        for one in self.left.pop(0).split(COMMA):
            self.say(one)

    def on_event(self, ev):
        out = super().on_event(ev)
        if self.over is None and ev.kind in ("handback", "refused"):
            self.end(f"{ev.kind}:{(ev.info or {}).get('why')}", ev.step)
        elif self.over is None and ev.kind == "done" and not self.left:
            self.end("script", ev.step)
        elif ev.kind == "done" and not self._placed or ev.kind == "clear":      # 放碗的等手退开
            self.cue = ev.step
        return out

    def on_tick(self, step):
        c = self.closing(step)
        if c is not None:
            return c
        if self.cue == step and self.left:
            self._next()
        return super().on_tick(step)


# ======================================================================
# 剧本里的人
# ======================================================================
class Person:
    """照清单里的一局说话。spoken：[{"what": 插话、第二句、回答, "step"}]。"""

    def __init__(self, t):
        self.t, self.x, self.spoken = t, plan.TALKS[t["talk"]] if t.get("talk") else None, []
        self.at = {}                                                # 该在哪一步说第二句、回答

    def said(self, what):
        return any(v["what"] == what for v in self.spoken)

    def say(self, up, step, what, text):
        self.spoken.append({"what": what, "step": step})
        up.hear(text)

    def waiting(self):
        """还有说好了时间要说的话。"""
        return bool(self.at)

    def tick(self, up, step):
        for what, s in list(self.at.items()):
            if step >= s:
                del self.at[what]
                self.say(up, step, what, self.t["cut"][1] if what == "second" else self.t["words"][1])
        x = self.x
        if x is None or x.when == plan.DONE or self.said("cut"):
            return
        text, took = up.took(step)
        if text == TEXT_OF[x.when] and took == x.step and (not x.empty or up.look().hand == EMPTY):      # 不知道的（先做过别的整句、合过爪）不算空着
            self.say(up, step, "cut", self.t["cut"][0])
            if self.t["cut"][1] is not None:
                self.at["second"] = step + plan.LATER

    def taken(self, up, a, step):
        """上层的一条答复刚收下 → 人接着说了话，或者打算答它：先不结束。"""
        if self.x is not None and self.x.when == plan.DONE and a["state"] == "done" and not self.said("cut"):
            self.say(up, step, "cut", self.t["cut"][0])
            return True
        x = up.look()
        if self.t["words"][1] is not None and a["asks"] == "place" and x.picked and x.hand == CAUGHT and not self.said("answer"):
            self.at["answer"] = step + plan.ANSWER
        return bool(self.at)


TEXT_OF = {plan.PICKING: PICK, plan.PUTTING: TEXT[1], plan.BOTTLING: OTHERS[2], plan.FIRING: STOVE}


class Played(Ender, Director):
    """eye：inflow.Eye，数那一段里策略实发了几步。"""

    def __init__(self, words, desk, frames, person, eye, **kw):
        super().__init__(words, uf.SAID, desk, frames, **kw)
        self.person, self.eye = person, eye

    def took(self, step):
        """刚走完的这一步在哪一段 → (那一句, 策略实发了几步，连这一步)。"""
        e = self.eye
        x = e.lines.get(getattr(e, "n", None))
        return (None, 0) if x is None else (x["text"], x["took"] + int(e.step < step and e.by == nf.POLICY))

    def hush(self):
        super().hush()
        with self._key:
            self.want = self.owed = False
            if self.out_q is not None:                              # 外面的问题作废；已经拿到、还没走足步数的，照样记下，好重放
                row, self.out_q = self.asks[self.out_q.no], None
                r = self.desk.fetch(float("inf"))
                row.update(fate="dropped", why="over", **({} if r is None else {"raw": r.raw, "error": r.error, **r.more}))

    def _taken(self, a, step):
        if self.over is None and not self.person.taken(self, a, step) and a["state"] != "working":
            self.end(a["state"], step)

    def alone(self):
        """手上没有活、没有话排着、没有问题在外面、也没有要问的，人也没有说好了时间要说的话。"""
        x = self.look()
        busy = x.mode == RUN and x.phase != "none" or x.mode == PAUSED and x.pending or x.checking
        return not (busy or self.want or self.out_q is not None or self._line or self._pend or self._word is not None or self._s.early is not None or self.person.waiting())

    def on_tick(self, step):
        c = self.closing(step)
        if c is not None:
            return c
        with self._key:
            self._step = max(self._step, step)
        self.person.tick(self, step)
        self.turn(step)
        if self.stuck is not None:
            self.end(self.stuck, step)
        elif self.alone():
            self.end(NOBODY, step)
        c = self.closing(step)
        return Relay.on_tick(self, step) if c is None else c


class Parrot:
    """假上层：照剧本，报完成说下一句，都做完说做完了；交还说做不到。只看问话的文字。"""
    BAD = ("超时，没做成", "没拿起来", "没拿稳", "手没有退开")

    def __init__(self, say):
        self.left = list(say)

    def __call__(self, q):
        news = [x for w, x in q.news if w == "下"]
        if any(x.startswith(self.BAD) for x in news):
            return self.answer("", "cannot")
        return self.answer(self.left.pop(0), "working") if self.left else self.answer("", "done")

    @staticmethod
    def answer(say, state, asks="nothing", to="好"):
        return json.dumps({"say": say, "state": state, "asks": asks, "to_person": to}, ensure_ascii=False)


# ======================================================================
# 记
# ======================================================================
class Clock:
    """包在真场景外面，量几样各用了多少秒。自己的东西带 clock_ 开头。"""

    def __init__(self, scene):
        self.clock_scene, self.clock_spent = scene, {"reset": 0.0, "step": 0.0, "render": 0.0}

    def __getattr__(self, name):
        if name.startswith("clock_"):
            raise AttributeError(name)
        return getattr(self.clock_scene, name)

    def _timed(self, what, f, *a, **kw):
        t = time.monotonic()
        try:
            return f(*a, **kw)
        finally:
            self.clock_spent[what] += time.monotonic() - t

    def reset(self, *a, **kw):
        return self._timed("reset", self.clock_scene.reset, *a, **kw)

    def hold(self, n):
        return self._timed("reset", self.clock_scene.hold, n)

    def step(self, cmd):
        return self._timed("step", self.clock_scene.step, cmd)

    def render(self, *a, **kw):
        return self._timed("render", self.clock_scene.render, *a, **kw)


class Sampler:
    """包在策略外面，量采样用了多少秒。动作搬回来才算完。"""

    def __init__(self, policy):
        self.policy, self.spent = policy, 0.0

    def predict_action(self, obs, generator=None):
        t = time.monotonic()
        out = self.policy.predict_action(obs, generator=generator)
        out["action"].detach().cpu()
        self.spent += time.monotonic() - t
        return out


class Preds:
    """加在逐步记录上：upper_pred。"""

    def watch(self, scene, goals):
        self.eleven = lambda: np.array([bool(scene.check(g)) for g in goals])
        return self

    def start(self, state):
        super().start(state)
        self._add(upper_pred=self.eleven())


class UpperLog(Preds, eb.ElbowLog):
    def after_step(self, state, count):
        super().after_step(state, count)
        self._add(upper_pred=self.eleven())


class OldLog(Preds, StepLog):
    """老的那支。"""

    def after_step(self, state):
        self.after(state, self.scene.check(self.goal))
        self._add(upper_pred=self.eleven())


plain = lambda x: json.loads(json.dumps(x, ensure_ascii=False, default=lambda v: v.item()))


# ======================================================================
# 新的装配：off、script、new、假上层，和对 T、R 旧记录的
# ======================================================================
def placed(scene, t, goals):
    """场景外面包哪几层。对旧记录的照它们原来的摆法，别的不另外平移东西。报肘的那层一律换成只兜住读肘那一下的。"""
    s = eb.Counted(uf.SoftSlack(scene))
    if t["kind"] == "jia":
        return nf.Glide(al.Placed(s, ed.LOOSE[t["instr"]], None, (), goals[t["instr"]]))
    if t["kind"] == "yi":
        return nf.Glide(wk.place(s, t, goals[t["instr"]]), nd.CELLS["calm"][t["cell"]].slide, None)
    return nf.Glide(s)


def desk_of(t, outlet, asks):
    """这一局的上层怎么叫：重放、假的，还是真的。"""
    if asks is not None:
        return uf.Canned(asks)
    if t["arm"] == plan.FAKE:
        return uf.Fake(Parrot(t["say"]), t["L"])
    return uf.Live(outlet, t["path"])


def speaker(t, rig, eye, scene, outlet, asks):
    """这一局谁说话。"""
    if t["kind"] == "jia":
        return lv.Script(rig.words, ed.CELLS[t["cell"]], eye)
    if t["kind"] == "yi":
        return nf.Script(rig.words, nd.CELLS["calm"][t["cell"]], eye)
    if t["arm"] in (plan.OFF, plan.SCRIPT):
        up = Reader(rig.words, t["say"])
    else:
        up = Played(rig.words, desk_of(t, outlet, asks), uf.Frames(scene), Person(t), eye)
        up.hear(t["words"][0])
    up.look = lambda: uf.look_of(rig)
    return up


def play_new(scene, kit, root, t, init, goals, outlet=None, asks=None, log=None, speak=speaker, most=None):
    """→ (可以写进 JSON 的结果, 逐步、逐次采样的数组, 逐步记录)。speak：合成检查用来换人。"""
    clock, sampler = Clock(scene), Sampler(kit.policy)
    sc = placed(clock, t, goals)
    log = (log or UpperLog)(sc, kit.goals).watch(sc, goals)
    tap = wk.Tap(sampler)
    eye = nf.Eye(tap, rows(sc.state_spec))
    state = sc.reset(init, seed=t["seed"])
    rig, fit = uf.assemble(replace(kit, policy=tap), sc, root, lambda s: sc.check(kit.goals[s]), state.quietly(), look=t["look"], cls=eb.Seen, layer=Waiting)
    tap.mid, up = rig.mid, speak(t, rig, eye, sc, outlet, asks)
    log.open_eye(eye, state)
    sc.glide_eye, sc.glide_script = eye, up
    frames = getattr(up, "frames", None)
    if frames is not None:
        frames.tick(0)

    def after(step, now):
        if hasattr(up, "press"):
            up.press(step, now)
        if frames is not None:
            frames.tick(step)
    old = t["kind"] in ("jia", "yi")
    out = drive(rig, up, sc, state, t["seed"], log=log, on_step=after, max_steps=most or (ed.MOST if old else CEILING))
    r = {**out, "f": rig.core.f, "z0": rig.core.z0, "told": nf.strip(up.told), "heard": nf.strip(up.heard), "limit": ed.MOST if old else plan.MOST, "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps,
         "feeds": tap.rows, "calls": tap.calls, "lines": list(eye.lines.values()), "dropped": eye.lost, "diary": None, "slid": sc.glide_told(), "moves": rig.core.moves, "fit": fit, "slack_failed": sc.slack_failed, "placed": getattr(sc.scene, "told", None)}
    if old:
        r.update(pressed=up.pressed, picked_from=up.f, ended=up.end)
    else:
        r.update(over=up.over, still=up.still)
    if isinstance(up, Director):
        desk = up.desk
        r.update(asks=up.asks, voiced=up.voiced, halts=up.halts, own=sorted(up.own), spoken=up.person.spoken if hasattr(up, "person") else [], system=up.system)
        clock.clock_spent.update(model=getattr(desk, "spent", 0.0), queue=sum(a.get("waited") or 0.0 for a in up.asks))
    r["clock"] = {**clock.clock_spent, "sample": sampler.spent}
    fed = nf.fed(tap) or {f"follow_{k}": np.zeros((0, 2), np.float32) for k in ("hand", "things", "sites")}      # 一次都没采样的局（比如一开始就连不上）
    return plain(r), {**fed, "follow_chunks": np.array(tap.chunks, np.float32).reshape(-1, nf.CHUNK, 7), **sc.glide_arrays()}, log


# ======================================================================
# 老的那支
# ======================================================================
class FakeOldSeat(uf.OldSeat):
    """假的：照一张固定计划答（clients.ScriptedClient），画面照样算校验值。"""

    def __init__(self, say):
        self.client, self.quality, self.asks, self.spent, self.name = ScriptedClient(say), uf.QUALITY, [], 0.0, "fake"

    def decide(self, system, history, message, schema):
        from cerebel.upper.director import seal
        raw, usage = self.client.decide(system, history, message, schema)
        self.asks.append({"no": len(self.asks), "text": message["text"], "history": len(history), "images": [seal(uf.encode_jpeg(v, self.quality)) for v in message["images"]], "raw": raw, "error": None})
        return raw, usage


def whole(say):
    """短句 → 老的中间层认的整句。先拿起再放的，老的一口气做。"""
    from cerebel.evaluation.entry_rig import SAY
    return [SAY[x.split(COMMA)[-1]] for x in say]


def play_old(scene, kit, t, init, goals, outlet=None, seat=None):
    """→ (结果, 空的, 逐步记录)。"""
    clock, sampler = Clock(scene), Sampler(kit.policy)
    seat = seat or (FakeOldSeat(whole(t["say"])) if t["kind"] == "speed" else uf.OldSeat(outlet, t["path"]))
    log = OldLog(clock, GOAL[1]).watch(clock, goals)
    state = clock.reset(init, seed=t["seed"])
    mid = Cerebel(sampler, kit.cfg, encode=kit.encode, is_done=lambda s: clock.check(kit.goals[s]), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, start_regions=kit.regions, repositioner=Repositioner(), done_hold=DONE_HOLD, check_first=True)
    eyes = Eyes(clock, (uf.CAMERA,), uf.SIZE, uf.EVERY)
    eyes.tick(0)
    up = LLMPlanner(seat, [x for x in TEXTS if x in kit.goals], perceive=eyes.recent, n_frames=4, prompt="v2")
    ctl = clock.control_spec
    adapter, now = ControlAdapter(kit.action_spec, ctl), {"state": state}

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return adapter(cmd, s)

    def env_step(cmd):
        log.before(now["action"] if now["action"] is not None else np.full(7, np.nan, np.float32), cmd)
        now["state"] = clock.step(cmd)
        return now["state"]

    def after(ev, cmds):
        log.after_step(now["state"])
        eyes.tick(mid.step)
    log.start(state)
    out = run_episode(up, mid, t["words"][0], state, t["seed"], env_step, adapter=adapt, tick_every=TICK_EVERY, max_total_steps=plan.MOST, on_step=after)
    s = now["state"]                                                # 停在原地：位置、朝向锁在结束那一刻，爪子冻住
    p0, q0 = s["eef_pos"].copy(), s["eef_quat"].copy()
    for _ in range(plan.TAIL):
        s = now["state"]
        turn = (Rotation.from_quat(q0) * Rotation.from_quat(s["eef_quat"]).inv()).as_rotvec()
        env_step(adapt(EefDelta(dpos=limited(p0 - s["eef_pos"], ctl.pos_scale * ctl.limit), drot=limited(turn, ctl.rot_scale * ctl.limit), gripper=0.0), s))
        log.after_step(now["state"])
    steps = out["steps"]
    r = {**out, "steps": steps + plan.TAIL, "over": {"why": CAP if out["finish"] == "max_total_steps" else out["finish"], "step": steps}, "still": steps, "limit": plan.MOST, "trace": up.trace, "calls": [{k: v for k, v in c.items() if k != "seconds"} for c in up.calls], "asks": seat.asks, "start_checks": mid.status().start_checks,
         "control": adapter.pop_stats(), "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps, "clock": {**clock.clock_spent, "sample": sampler.spent, "model": seat.spent, "queue": sum(a.get("waited") or 0.0 for a in seat.asks)}}
    return plain(r), {}, log


def play(scene, kit, root, t, init, goals, outlet=None, asks=None):
    """清单里的一局 → (结果, 数组, 逐步记录)。"""
    return play_old(scene, kit, t, init, goals, outlet) if t.get("arm") == plan.OLD else play_new(scene, kit, root, t, init, goals, outlet, asks)


if __name__ == "__main__":
    assert [whole(g.say) for g in (plan.GOALS["G1"], plan.GOALS["G7"])] == [[OTHERS[2], TEXT[1]], [TEXT[1], STOVE]] and asdict(uf.Look(RUN, 0, "none", "empty", *(False,) * 7))["phase"] == "none"
    from cerebel.evaluation import upper_synth
    upper_synth.main()
