"""拿起、停住、等着，再接着做（设计见 docs/gen2/pick_wait.md 第 3 节）：中间层的子类 HoldMiddle，和照"带空位的卡片"做的执行器 SlotMiddle。

    inner = HoldMiddle(policy, cfg, encode, is_done, ..., pick="拿起碗", carrier="put the bowl on the stove", i_obj=0, places={...}, max_pos=0.05, max_rot=0.5)
    mid = SlotMiddle(inner, CardStore(目录), atoms)
    out = run_skill_episode(planner, mid, task, state, seed, env_step, adapter=..., tick_every=1)      # 循环用 skills.py 里现成的

HoldMiddle 不改 Cerebel 的任何判断（完成、超时、移位、停滞），只加这些：
  没有事做就停住   锁在停下那一刻的位姿：记下 p₀、R₀，每步用最新实测的 p、R，在世界系里发 p₀ − p 和 log(R₀Rᵀ)，各按模长限到控制规格的单步量程。
                   停住时不调用策略、不取噪声、不攒完成步数；状态和观测历史照常更新
  拿起（pick）     给策略的那句话叫载体（carrier）。触发步 f = 首个"这一步实际发出的夹爪命令 > 0，并且碗心比下达时高出 LIFT 以上"的步，不晚于 limits["pick"]。
                   f 那一步就停住，合着爪。拿起时不问任何完成谓词
  拿稳             f 之后每步都查 secure：两指开度 ≥ GRIP_MIN，并且碗心比下达时高出 LIFT_MIN 以上
                     头一窗  第 f+1 … f+WINDOW 步都满足 → 报 picked，记下 held（手里有碗）；否则第 f+WINDOW 步报没把握
                     中途    第 f+WINDOW+1 步起，连续 WINDOW 步不满足 → 当步报没把握
                     末一窗  接到下一句时，最后 WINDOW 步都满足才往下做；否则当步报没把握
                   没把握（handback，why = unsure，window = first / middle / last）：停在原地，合着爪，不移位，不自己恢复
  手里有碗         下达下一句时不查起始区域，不移位；没有时照旧
  报完成之后       张开爪停住，held 清掉。places 里的（放下的那些）要停满 rest 步才接下一件：停满报 ready；没停满就来的下一句先记着，停满那一步自己开始
  超时、没拿起来   当步停住，合着爪（说不准手里有没有），报 handback（why = timeout / not_picked）
  随机流           第 n 个动作阶段（从 0 数）开始时重设为回合种子 + n × SEED_STEP；问答和卡片名不算阶段
环境真正收到的命令由接线告诉它：env_step 里先 mid.sent(cmd) 再 scene.step(cmd)。
控制器的一个性质：转动命令恰好全 0 时，它沿用上一次的朝向目标（robosuite osc.py）。停住的第一步 R 就是 R₀，会碰上；和"提起碗后换去向"的手写保持一样，照旧。

SlotMiddle：收到原子指令或 pick 原样转交；收到技能名，查卡片（cards.py 的格式 2），一步步下达
  拿稳了 → 问（ask，带问题、能选的地方、停住的步）→ 停着等。等的时候收到：
    列表里的地方      → 往下做；末一窗没过就交还
    别的口令或指令    → refused（hand_full）：手里有碗，不动，接着等
    不认识的地方      → 再问一次（ask，why = not_in_list），不动
  放好 → 停满 → 自己接下一件，不再问上层。最后一件报完成 → done；任何一件交还 → 整件交还
  没有在等空位、但手里有碗时收到技能名，同样 refused（hand_full）
"""
import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.protocols import EefDelta, Event
from cerebel.runtime.cards import CardError
from cerebel.runtime.middle import Cerebel

LIFT, LIFT_MIN, GRIP_MIN, WINDOW = 0.03, 0.015, 0.002, 10           # 触发的高度、拿稳的高度和开度（米）；一窗几步
REST, SEED_STEP = 60, 1_000_000
LIMITS = {"pick": 300, "place": 240, "other": 300}                  # 每种动作最多几步
CLOSE, OPEN = 1.0, -1.0


def limited(v, most):
    n = np.linalg.norm(v)
    return v if n <= most else v * most / n


class HoldMiddle(Cerebel):
    def __init__(self, *args, pick, carrier, i_obj, places, max_pos, max_rot, limits=LIMITS, rest=REST, **kw):
        super().__init__(*args, **kw)
        self.pick, self.carrier, self.i_obj, self.places, self.max_pos, self.max_rot, self.limits, self.rest_steps = pick, carrier, i_obj, frozenset(places), max_pos, max_rot, limits, rest
        self._ask, self.is_done = self.is_done, lambda t: False if self.picking else self._ask(t)

    def reset(self, state, seed):
        super().reset(state, seed)
        self.seed, self.n, self.text = seed, -1, None               # 第几个动作阶段；正在做的（pick 或原子指令）
        self.hold = None                                            # 停住时 (p₀, R₀ 的四元数, 夹爪)
        self.picking = self.waiting = self.held = False             # 正在拿；拿起后停着等；手里有碗
        self.f = self.z0 = self.pending = self._report = self.cmd = None
        self.ok, self.bad, self.rest = [], 0, 0

    @property
    def idle(self):
        """还没有接到过指令。接到之后永远不空：没有事做就停住。"""
        return self.n < 0

    def take_report(self):
        r, self._report = self._report, None
        return r

    def sent(self, cmd):
        """这一步实际发给环境的命令（适配之后）。"""
        self.cmd = np.array(cmd, dtype=np.float64)

    # ---------------- 下达 ----------------
    def set_instruction(self, text, mode="new"):
        self._report = None
        if mode != "new":
            raise ValueError(f"只能以 new 下达，收到 {mode}")
        if self.rest:
            self.pending = text                                     # 还没停满：停满那一步再开始
        elif self.waiting and not (self.held and len(self.ok) >= WINDOW and all(self.ok[-WINDOW:])):
            self._report = self._unsure("last" if self.held else "first")
        else:
            self._begin(text)

    def _begin(self, text):
        self.n += 1
        self.text, self.picking = text, text == self.pick
        say = self.carrier if self.picking else text
        self.max_instr_steps = self.limits["pick" if self.picking else "place" if text in self.places else "other"]
        regions = self.start_regions
        if self.held or (regions is not None and say not in regions):      # 手里有碗：不查起始区域，也就不移位；没有起始区域的载体也查不了
            self.start_regions = None
        super().set_instruction(say, "new")
        self.start_regions = regions
        self.gen.manual_seed(self.seed + self.n * SEED_STEP)
        self.hold, self.waiting = None, False
        if self.picking:
            self.f, self.z0, self.ok, self.bad = None, float(self.state["obj_pos"][self.i_obj][2]), [], 0

    # ---------------- 发动作 ----------------
    def act(self):
        if self.hold is None:
            return super().act()
        p0, q0, grip = self.hold
        turn = (Rotation.from_quat(q0) * Rotation.from_quat(self.state["eef_quat"]).inv()).as_rotvec()
        return EefDelta(dpos=limited(p0 - self.state["eef_pos"], self.max_pos), drot=limited(turn, self.max_rot), gripper=grip)

    def _stop(self, grip):
        self.hold = (self.state["eef_pos"].copy(), self.state["eef_quat"].copy(), grip)
        self.queue.clear()

    # ---------------- 看结果 ----------------
    def secure(self, state):
        q = state["gripper_qpos"]
        return bool(q[0] - q[1] >= GRIP_MIN and float(state["obj_pos"][self.i_obj][2]) - self.z0 > LIFT_MIN)

    def observe(self, state):
        if self.hold is not None:
            self.hist.push(state)
            self.state = state
            self.step += 1
            return self._waited(state) if self.waiting else self._rested() if self.rest else None
        ev = super().observe(state)
        if self.picking:
            if self.cmd[-1] > 0 and float(state["obj_pos"][self.i_obj][2]) - self.z0 > LIFT:
                self.f, self.picking, self.waiting = self.step, False, True
                self._stop(CLOSE)
                return None
            if ev is not None and ev.kind == "timeout":
                self.picking = False
                self._stop(CLOSE)
                return self._event("handback", why="not_picked")
        elif ev is not None and ev.kind == "timeout":
            self._stop(CLOSE)
            return self._event("handback", why="timeout", which=[self.text])
        elif ev is not None and ev.kind == "done":
            self._stop(OPEN)
            self.held, self.rest = False, self.rest_steps if self.text in self.places else 0
        return ev

    def _waited(self, state):
        self.ok.append(self.secure(state))
        self.bad = 0 if self.ok[-1] else self.bad + 1
        k = len(self.ok)
        if k == WINDOW:
            if not all(self.ok):
                return self._unsure("first")
            self.held, self.bad = True, 0
            return self._event("picked", stopped_at=self.f)
        return self._unsure("middle") if k > WINDOW and self.bad >= WINDOW else None

    def _unsure(self, window):
        self.waiting = self.held = False                            # 停在原地，合着爪；之后怎么办由上层定
        return self._event("handback", why="unsure", window=window, stopped_at=self.f)

    def _rested(self):
        self.rest -= 1
        if self.rest:
            return None
        nxt, self.pending = self.pending, None
        ev = self._event("ready", then=nxt)
        if nxt is not None:
            self._begin(nxt)
        return ev

    def _event(self, kind, **info):
        return Event(kind, self.text, self.step, self.instr_step, 0, info)


class SlotMiddle:
    """满足 cerebel.protocols.MiddleLayer，另有 idle 和 take_report()，与 skills.SkillMiddle 相同。"""

    def __init__(self, inner, store, atoms):
        self.inner, self.store, self.atoms = inner, store, frozenset(atoms)

    @property
    def step(self):
        return self.inner.step

    @property
    def idle(self):
        return self.inner.idle

    def status(self):
        return self.inner.status()

    def reset(self, state, seed):
        self.inner.reset(state, seed)
        self.log, self.issued, self._report = [], [], None          # 每个决定；下给中间层的 [步, 内容]
        self._clear()

    def _clear(self):
        self.plan, self.name, self.i, self.asking, self.place, self.finished = None, None, 0, False, None, []

    def take_report(self):
        r, self._report = self._report, None
        return r

    def act(self):
        return self.inner.act()

    # ---------------- 下达 ----------------
    def set_instruction(self, text, mode="new"):
        self._report = None
        if self.asking:
            self._answer(text)
        elif text in self.atoms or text == self.inner.pick:
            self._clear()
            self._issue(text)
        elif self.inner.held or self.inner.waiting:
            self._report = self._full(text)
        else:
            if mode != "new":
                raise ValueError(f"技能只能以 new 下达，收到 {mode}")
            self._clear()
            self.name = text
            try:
                plan = self.store.resolve_slots(text, self.atoms)
            except CardError as e:
                self._report = self._say("refused", why=e.kind, text=e.text)
                return
            self.plan, self.name, self.inner.carrier = plan, plan.name, plan.carrier
            self._log("accept", skill=plan.name, version=plan.version, cards=plan.cards)
            self._issue(self.inner.pick)

    def _issue(self, text):
        self.issued.append([self.step, text])
        self.inner.set_instruction(text)
        r = self.inner.take_report()
        self._report = r if r is None or self.plan is None else self._handback(r)

    def _known(self, text):
        """是不是别的口令、指令。"""
        if text in self.atoms or text == self.inner.pick:
            return True
        try:
            self.store.get(text)
        except CardError as e:
            return e.kind != "unknown_skill"
        return True

    def _full(self, text):
        return self._say("refused", name=self.name or text, why="hand_full", text=f"手里有碗，先放下再说“{text}”")

    def _answer(self, text):
        do = self.plan.options.get(text)
        if do is not None:
            self.asking, self.place = False, text
            self._log("answer", place=text, do=do)
            self._issue(do)
        elif self._known(text):
            self._report = self._full(text)
        else:
            self._report = self._question(why="not_in_list", heard=text)

    def _question(self, **info):
        return self._say("ask", question=self.plan.question, options=list(self.plan.options), stopped_at=self.inner.f, **info)

    # ---------------- 看结果 ----------------
    def observe(self, state):
        ev = self.inner.observe(state)
        if self.plan is None or ev is None:
            return ev
        self._log(ev.kind, which=ev.instruction, instr_step=ev.instr_step, info=ev.info)
        if ev.kind == "handback":
            return self._handback(ev)
        if ev.kind == "picked":
            self.asking = True
            return self._question()
        if ev.kind == "done":
            self.finished.append(ev.instruction)
            if self.i == len(self.plan.then):
                r = self._say("done", why="complete")
                self.plan = None
                return r
            if not self.inner.rest:                                 # 不用停满的那种：马上接下一件
                return self._next()
        return self._next() if ev.kind == "ready" else None

    def _next(self):
        self.i += 1
        self._issue(self.plan.then[self.i - 1])
        return self.take_report()

    def _handback(self, ev):
        r = self._say("handback", **ev.info)
        self.plan, self.asking = None, False
        return r

    def _log(self, what, **kw):
        self.log.append({"step": self.step, "what": what, **kw})

    def _say(self, kind, name=None, **info):
        info = {**info, "place": self.place, "finished": list(self.finished), "version": self.plan.version if self.plan else None}
        self._log(kind, **info)
        return Event(kind, name or self.name, self.step, 0, 0, info)


if __name__ == "__main__":
    from cerebel.evaluation import pickwait_synth
    pickwait_synth.main()
