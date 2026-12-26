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
  放完先抬手       可选（lift_off，默认 None = 关，关着时和没有它完全一样；由来见 docs/gen2/retreat.md）。范围、抬多高都写在传进来的 LiftOff 里，这里只比对指令的文字，不认物体
                     什么时候  刚报完成的那句在 after 里，接着开始的这句在 before 里，而且查过起始区域要移位。"刚报完成的那句"在下一句开始时就清掉；拿起不算，也不会触发
                     抬        作废刚启动的移位，改成停住：参照 = 此刻实测的位姿，高度加 up，爪张着，走 steps 步。不采样，不问完成谓词，不算进这句的步数；随机流在这句开始时已经重设好
                     抬完      净升高 = 实测手心高度的差。≥ least：用此刻的位姿重新启动移位器（不重启，它会按抬之前的高度平移，等于没抬），不再查起始区域。不到：停住，爪张着，交还（why = not_clear），不移位
                     又来一句  抬的途中先记着，抬完按那一句重新查要不要移位，不再抬第二次；没退开照样交还，记着的那句不做（事件里带 dropped）
                     没退开以后  锁住（locked），新一轮 reset 才解开：手指可能还在碗里。再来任何一句都停在原地、爪张着，当场再交还一次（还是 not_clear，dropped = 那一句），
                               不移位、不抬、不采样、不取随机数、不换阶段。也不再抬一次：每次都按当下高度加 up，连说会越抬越高。别的交还原因（没拿起来、没把握、超时）不锁
环境真正收到的命令由接线告诉它：env_step 里先 mid.sent(cmd) 再 scene.step(cmd)。
控制器的一个性质：转动命令恰好全 0 时，它沿用上一次的朝向目标（robosuite osc.py）。停住的第一步 R 就是 R₀，会碰上；和"提起碗后换去向"的手写保持一样，照旧。

SlotMiddle：收到原子指令或 pick 原样转交；收到技能名，查卡片（cards.py 的格式 2），一步步下达
  拿稳了 → 问（ask，带问题、能选的地方、停住的步）→ 停着等。等的时候收到：
    列表里的地方      → 往下做；末一窗没过就交还
    别的口令或指令    → refused（hand_full）：手里有碗，不动，接着等
    不认识的地方      → 再问一次（ask，why = not_in_list），不动
  放好 → 停满 → 自己接下一件，不再问上层。最后一件报完成 → done；任何一件交还 → 整件交还
  没有在等空位、但手里有碗时收到技能名，同样 refused（hand_full）
  收到做不了的技能名（不认识、卡片坏了、版本不对、缺要用的指令）→ refused。先查，查得过才换：手上有活时，计划、名字、载体、排队的那句、内层的一切都不动，接着做；
    回的拒绝只说被拒的那句，不带正在做的卡片的版本、地方和做完了哪几件（手里有碗时的 hand_full 也一样；正在等空位的照旧）
  内层因为没退开锁住以后，收到什么都交还（not_clear）：先于查卡片，所以不认识的名字也一样，计划和载体都不改
  停满时报的 ready 如果带着 then，说明内层已经自己接上了停的时候排队的那句：手里有计划时只记进日志，不当成"上一件停满了"，也不报给上层
"""
from dataclasses import dataclass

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


@dataclass(frozen=True)
class LiftOff:
    """放完先抬手的配置。没有默认值：抬多高、对哪几句生效，都由流程配置写明。"""
    after: frozenset                                                # 刚做完的是这几句里的一句
    before: frozenset                                               # 接着做的是这几句里的一句
    up: float                                                       # 抬多高（米）
    least: float                                                    # 至少净升多少才算退开（米）
    steps: int                                                      # 走几步

    def __post_init__(self):
        if isinstance(self.after, str) or isinstance(self.before, str):
            raise ValueError("after、before 要给一组指令，不是一句")
        object.__setattr__(self, "after", frozenset(self.after))
        object.__setattr__(self, "before", frozenset(self.before))
        if not (0 < self.least <= self.up and self.steps >= 1):
            raise ValueError(f"要 0 < least ≤ up，steps ≥ 1：{self}")


class HoldMiddle(Cerebel):
    def __init__(self, *args, pick, carrier, i_obj, places, max_pos, max_rot, limits=LIMITS, rest=REST, lift_off=None, **kw):
        super().__init__(*args, **kw)
        self.lift_off = lift_off
        self.pick, self.carrier, self.i_obj, self.places, self.max_pos, self.max_rot, self.limits, self.rest_steps = pick, carrier, i_obj, frozenset(places), max_pos, max_rot, limits, rest
        self._ask, self.is_done = self.is_done, lambda t: False if self.picking else self._ask(t)

    def reset(self, state, seed):
        super().reset(state, seed)
        self.seed, self.n, self.text = seed, -1, None               # 第几个动作阶段；正在做的（pick 或原子指令）
        self.hold = None                                            # 停住时 (p₀, R₀ 的四元数, 夹爪)
        self.picking = self.waiting = self.held = False             # 正在拿；拿起后停着等；手里有碗
        self.f = self.z0 = self.pending = self._report = self.cmd = None
        self.ok, self.bad, self.rest = [], 0, 0
        self.last_done = self.lifting = None                        # 刚报完成、下一句还没开始的那句；放完先抬手：正在抬时已经走了几步
        self.lifts = []                                             # 每次抬的起点那步、当时的手心高度、净升高（米）
        self.locked = False                                         # 没退开交还过：这一轮不再动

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
        if self.locked:
            self._report = self._event("handback", why="not_clear", rise=self.lifts[-1]["rise"], dropped=text)
        elif self.rest or self.lifting is not None:
            self.pending = text                                     # 还没停满、还没抬完：到那一步再开始
        elif self.waiting and not (self.held and len(self.ok) >= WINDOW and all(self.ok[-WINDOW:])):
            self._report = self._unsure("last" if self.held else "first")
        else:
            self._begin(text)

    def _begin(self, text):
        last, self.last_done = self.last_done, None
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
        x = self.lift_off
        if x is not None and self.repositioning and not self.picking and last in x.after and text in x.before:
            p = self.state["eef_pos"]
            self.repositioning, self.lifting = False, 0
            self.hold = (p + np.array([0.0, 0.0, x.up]), self.state["eef_quat"].copy(), OPEN)
            self.lifts.append({"step": self.step, "z": float(p[2]), "rise": None})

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
            return self._waited(state) if self.waiting else self._rested() if self.rest else self._lifted() if self.lifting is not None else None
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
            self.last_done = self.text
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

    def _lifted(self):
        self.lifting += 1
        if self.lifting < self.lift_off.steps:
            return None
        x, self.lifting = self.lifts[-1], None
        nxt, self.pending = self.pending, None
        x["rise"] = float(self.state["eef_pos"][2]) - x["z"]
        if x["rise"] < self.lift_off.least:
            self.locked = True
            self._stop(OPEN)
            return self._event("handback", why="not_clear", rise=x["rise"], **({} if nxt is None else {"dropped": nxt}))
        if nxt is not None:
            self._begin(nxt)
            return None
        self.hold, r = None, self.start_regions[self.instruction]
        self.repositioning = self.repositioner.start(self.state, r["pos_mean"], r["quat_mean_xyzw"])
        return None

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
        self.back = None                                            # 这张卡片整件交还时报的那件事

    def take_report(self):
        r, self._report = self._report, None
        return r

    def act(self):
        return self.inner.act()

    # ---------------- 下达 ----------------
    def set_instruction(self, text, mode="new"):
        self._report = None
        if self.inner.locked:                                       # 没退开：先于一切，什么都不查、不改，只再交还一次
            self.inner.set_instruction(text)
            r, first = self.inner.take_report(), self.back
            if first is not None:                                   # 是照卡片做的时候锁住的：名字、放在哪、做完了哪几件都和第一次交还时一样
                info = {**first.info, **r.info}
                self._log("handback", **info)
                r = Event("handback", first.instruction, self.step, 0, 0, info)
            self._report = r
        elif self.asking:
            self._answer(text)
        elif text in self.atoms or text == self.inner.pick:
            self._clear()
            self._issue(text)
        elif self.inner.held or self.inner.waiting:
            self._report = self._refuse(text, "hand_full", self._put_down(text)) if self._busy() else self._full(text)
        else:
            if mode != "new":
                raise ValueError(f"技能只能以 new 下达，收到 {mode}")
            try:
                plan = self.store.resolve_slots(text, self.atoms)   # 先查，查得过才换
            except CardError as e:
                if not self._busy():
                    self._clear()
                    self.name = text
                self._report = self._refuse(text, e.kind, e.text)
                return
            self._clear()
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

    def _busy(self):
        """手上有没有活：照着卡片做，或者内层在做、停着等、停着还没停满、抬着手。只是停在那里不算。"""
        m = self.inner
        return self.plan is not None or not m.idle and (m.hold is None or m.waiting or m.rest > 0 or m.lifting is not None)

    def _refuse(self, text, why, words):
        """只说被拒的那句，什么都不改。"""
        info = {"why": why, "text": words, "place": None, "finished": [], "version": None}
        self._log("refused", **info)
        return Event("refused", text, self.step, 0, 0, info)

    @staticmethod
    def _put_down(text):
        return f"手里有碗，先放下再说“{text}”"

    def _full(self, text):
        return self._say("refused", name=self.name or text, why="hand_full", text=self._put_down(text))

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
        return self._next() if ev.kind == "ready" and ev.info["then"] is None else None      # 带着 then 的是旧任务停满了，内层已经接上了排队的那句

    def _next(self):
        self.i += 1
        self._issue(self.plan.then[self.i - 1])
        return self.take_report()

    def _handback(self, ev):
        r = self._say("handback", **ev.info)
        self.plan, self.asking, self.back = None, False, r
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
