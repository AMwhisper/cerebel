"""执行器：在现有中间层外面包一层（设计见 docs/gen2/skill_memory.md 第 3 节）。收到原子指令原样转交；收到技能名，查卡片，一步步下达，最后只报一次。

    mid = SkillMiddle(Cerebel(...), check, CardStore(目录), atoms)      # check：原子指令 → 完成谓词此刻的真假；atoms：会做的原子指令
    out = run_skill_episode(planner, mid, task, state, seed, env_step, adapter=...)

现有中间层的判断一条都不改：完成（谓词连续几步）、超时、移位、停滞都由它自己报，执行器只决定下一件下达什么、什么时候停。

收到技能名的那一步
  卡片查不到、版本对不上、缺要用的技能、绕圈引用、内容不对 → 报 refused，不发动作。先查，查得过才换：手上有活时（在照卡片做，或者直接下的原子指令还没报完成、超时），
    计划、排队的、盯着的、计时、idle、随机流都不动，接着做；回的拒绝只说被拒的那句。手上没活的，报过之后空着
  "使它成立"的：这一回合里报过完成、此刻谓词也为真 → 跳过，从下一步起就盯着它。只有此刻为真、没报过完成的，不算，照做
  "这次要做一遍"的：照做。它的完成要有这次下达以后的证据：从下达那一刻起，谓词至少有一次是假的，在那之后的连续成立才算
  都已经做好 → 当步再查一遍，直接报完成，不发动作
之后每一步，前面的优先
  1 盯着的那件连续 LOST_HOLD 步不成立（移位时也查）→ 停下，交还（lost）
  2 正在做的这件报完成，还有没做的 → 开始盯着它，同一步下达下一件
  3 最后一件报完成 → 当步再查一遍，都成立报 done；有一件此刻不成立 → 交还（not_true）
  4 超时：must 停下交还；any 且手已经空了并且安全离开 → 改做另一件，否则停下交还；unknown → 只问（ask）
  5 停滞、移位：只记进 log
改做另一件：在还没做、也没超时过的里面挑第一件；没有可挑的就停下交还。换出去的那件排到最后，另一件做完后按第 2 条再下达它。每次超时都少一件可挑，不会来回转。
"手已经空了并且安全离开"由外面给（hand_clear），不给就记"未知"，当作没离开。
交给上层的事件（protocols.Event，instruction = 技能名）：done、handback（info.why：lost / not_true / timeout）、refused（info.why：CardError 的 kind）、ask。
报过之后执行器就空着（idle），上层要再下达才会动。
"""
from dataclasses import asdict

from cerebel.protocols import STOP_KINDS, Event
from cerebel.runtime.cards import ACHIEVE, ANY, ASK, REDO, CardError
from cerebel.runtime.loop import TICK_EVERY, forward, leftover, told

LOST_HOLD = 10                                                      # 盯着的那件连续几步不成立算丢了


class SkillMiddle:
    """满足 cerebel.protocols.MiddleLayer，另有 idle（没有在做的事）和 take_report()（下达当时就有的结果）。"""

    def __init__(self, inner, check, store, atoms, hand_clear=None, lost_hold=LOST_HOLD):
        self.inner, self.check, self.store, self.atoms, self.hand_clear, self.lost_hold = inner, check, store, frozenset(atoms), hand_clear, lost_hold
        self._inner_done = inner.is_done
        inner.is_done = self._is_done                               # 只为"这次要做一遍"加一道门，别的情况原样返回

    # ---------------- 协议 ----------------
    @property
    def step(self):
        return self.inner.step

    def status(self):
        return self.inner.status()

    def reset(self, state, seed):
        self.inner.reset(state, seed)
        self.reported = set()                                       # 这一回合里报过完成的原子指令
        self.log, self.issued = [], []                              # 每个决定；下给中间层的原子指令 [步, 指令, 方式]
        self.idle, self._report, self.state = True, None, state
        self.direct = False                                         # 上层直接下的原子指令，还没报完成或超时
        self._clear()

    def _clear(self):
        self.plan, self.cur, self.fresh = None, None, True
        self.todo, self.watch, self.late = [], {}, set()

    def set_instruction(self, text, mode="new"):
        if text in self.atoms:
            self._clear()
            self.idle, self._report, self.direct = False, None, True
            self._issue(text, mode)
            return
        if mode != "new":
            raise ValueError(f"技能只能以 new 下达，收到 {mode}")
        try:
            plan = self.store.resolve(text, self.atoms)             # 先查，查得过才换
        except CardError as e:
            self._report = self._refuse(text, e)
            return
        self._clear()
        self.idle, self._report, self.direct = False, None, False
        self.t0, self.name = self.step, text
        self.skipped, self.finished = [], []
        self.plan = plan
        self._log("accept", skill=plan.name, version=plan.version, cards=plan.cards, order=plan.order)
        for i, s in enumerate(plan.steps):
            if s.mode == ACHIEVE and s.do in self.reported and self.check(s.do):
                self.skipped.append(s.do)
                self.watch[i] = 0                                   # 从下一步起盯着
                self._log("skip", which=s.do)
            else:
                self.todo.append(i)
        if self.todo:
            self._start(self.todo[0])
        else:
            self._report = self._close()

    def take_report(self):
        """下达的那一刻就有的结果（不能做、都已经做好），取一次就清掉。"""
        r, self._report = self._report, None
        return r

    def act(self):
        if self.idle:
            raise RuntimeError("执行器空着：没有在做的指令")
        return self.inner.act()

    def observe(self, state):
        self.state = state
        if self.cur is not None and self.plan.steps[self.cur].mode == REDO and not self.fresh:
            self.fresh = not self.check(self.plan.steps[self.cur].do)      # 下达以后谓词假过一次，之后的成立才算证据
        ev = self.inner.observe(state)
        if ev is not None and ev.kind == "done":
            self.reported.add(ev.instruction)
        if self.plan is None:
            self.direct = self.direct and (ev is None or ev.kind not in ("done", "timeout"))
            return ev                                               # 原子指令：原样交给上层
        for i in self.watch:
            self.watch[i] = 0 if self.check(self.plan.steps[i].do) else self.watch[i] + 1
        lost = [self.plan.steps[i].do for i, n in self.watch.items() if n >= self.lost_hold]
        if lost:
            return self._end("handback", why="lost", which=lost, together=None if ev is None else ev.kind)
        if ev is None:
            return None
        self._log(ev.kind, which=ev.instruction, instr_step=ev.instr_step, info=ev.info)
        if ev.kind == "done":
            self.todo.remove(self.cur)
            self.finished.append(ev.instruction)
            self.watch[self.cur] = 0
            if self.todo:
                self._start(self.todo[0])
                return None
            return self._close()
        return self._timeout() if ev.kind == "timeout" else None

    # ---------------- 决定 ----------------
    def _is_done(self, text):
        return self._inner_done(text) and self.fresh                # fresh 只在做"这次要做一遍"的那件时才可能是假的

    def _issue(self, text, mode="new"):
        self.issued.append([self.step, text, mode])
        self.inner.set_instruction(text, mode)

    def _start(self, i):
        s = self.plan.steps[i]
        self.cur = i
        self.fresh = s.mode != REDO or not self.check(s.do)
        self._log("start", which=s.do)
        self._issue(s.do)

    def _close(self):
        """做完了：当步再查一遍。"""
        off = [s.do for s in self.plan.steps if not self.check(s.do)]
        return self._end("handback", why="not_true", which=off) if off else self._end("done", why="complete")

    def _timeout(self):
        s = self.plan.steps[self.cur]
        if self.plan.order == ASK:
            return self._end("ask", why="order", which=[s.do], text=f"“{s.say}”超时了，能不能先做另一件？")
        hand = None
        if self.plan.order == ANY:
            hand = self.hand_clear(self.state) if self.hand_clear is not None else None
            self.late.add(self.cur)
            other = [i for i in self.todo if i not in self.late]
            if hand is True and other:
                self.todo.remove(self.cur)
                self.todo.append(self.cur)
                self.todo.remove(other[0])
                self.todo.insert(0, other[0])
                self._log("switch", which=self.plan.steps[other[0]].do)
                self._start(other[0])
                return None
        return self._end("handback", why="timeout", which=[s.do], hand={None: "未知", True: "空了并且离开了", False: "没有离开"}[hand])

    # ---------------- 给停、继续、换、取消那一层用的（runtime/pause.py） ----------------
    def where(self):
        """正在做哪句、在哪个阶段。直接下的指令报完成、超时以后，手上就没有活了。"""
        busy = not self.idle and (self.plan is not None or self.direct)
        return {"doing": self.inner.instruction if busy else None, "phase": "none" if not busy else "reposition" if self.inner.repositioning else "act", "skill": self.name if busy and self.plan is not None else None}

    def work(self):
        """手上的活里做完的、没做的；照卡片做的另报跳过的。"""
        if self.where()["phase"] == "none":
            return {"finished": [], "undone": []}
        if self.plan is None:
            return {"finished": [], "undone": [self.inner.instruction]}
        return {"finished": list(self.finished), "undone": [self.plan.steps[i].do for i in self.todo], "skipped": list(self.skipped)}

    def can(self, text):
        """→ None = 会做；不会做 → CardError。"""
        if text in self.atoms:
            return None
        try:
            self.store.resolve(text, self.atoms)
        except CardError as e:
            return e

    def cancel(self):
        """手上的活都不要了，空着。报过完成的（reported）留着。"""
        self._log("cancelled", **self.work())
        self.idle, self.direct, self._report = True, False, None
        self._clear()

    def _log(self, what, **kw):
        self.log.append({"step": self.step, "what": what, **kw})

    def _refuse(self, text, e):
        """不能做：只说被拒的那句。手上有活的，什么都不改；没活的，报过之后空着。"""
        info = {"why": e.kind, "text": e.text, "skipped": [], "finished": [], "version": None}
        self._log("refused", **info)
        if self.plan is None and not self.direct:
            self.idle, self.t0, self.name, self.skipped, self.finished = True, self.step, text, [], []
            self._clear()
        return Event("refused", text, self.step, 0, 0, info)

    def _end(self, kind, **info):
        info = {**info, "skipped": list(self.skipped), "finished": list(self.finished), "version": self.plan.version if self.plan else None}
        self._log(kind, **info)
        self.idle = True
        self._clear()
        return Event(kind, self.name, self.step, self.step - self.t0, 0, info)


def run_skill_episode(planner, mid, task, state, seed, env_step, *, adapter, tick_every=TICK_EVERY, max_total_steps=None, on_step=None):
    """与 runtime.loop.run_episode 相同的循环，只多两件事：下达当时就有结果的（不认识、都已经做好）立刻交给上层，不先走一步；
    执行器空着而上层又没有下达新的，就以 "idle" 结束。只发原子指令时，与 run_episode 逐步相同（tests/test_skill_memory.py 核对）。
    停、继续、换、取消，和 run_episode 一样转给 Pausable。"""
    mid.reset(state, seed)
    events, commands, finish = [], [], None

    def apply(cmd, issued):
        nonlocal finish
        for _ in range(100):
            if cmd.kind == "continue":
                return
            commands.append({"step": mid.step, **asdict(cmd)})
            if cmd.kind == "finish":
                finish = cmd.reason
                return
            if cmd.kind in STOP_KINDS:
                forward(mid, cmd)
            else:
                mid.set_instruction(cmd.instruction, mode=cmd.mode)
            ev = mid.take_report()
            if ev is None:
                return
            events.append(ev)
            cmd = planner.on_event(ev)
            issued.append(cmd)
        raise RuntimeError("上层在同一步里反复下达做不了的指令")

    apply(planner.start(task), [])
    while finish is None:
        if mid.idle:
            finish = "idle"
            break
        state = env_step(adapter(mid.act(), state))
        ev = mid.observe(state)
        issued = []
        for e in told(mid, ev):
            events.append(e)
            issued.append(planner.on_event(e))
            apply(issued[-1], issued)
            if finish is not None:
                break
        if finish is None and tick_every and mid.step % tick_every == 0:
            issued.append(planner.on_tick(mid.step))
            apply(issued[-1], issued)
        if on_step is not None:
            on_step(ev, [c for c in issued if c.kind != "continue"])
        if finish is None and max_total_steps is not None and mid.step >= max_total_steps:
            finish = "max_total_steps"
    events += leftover(mid)
    return {"events": [asdict(e) for e in events], "commands": commands, "finish": finish, "steps": mid.step}


if __name__ == "__main__":
    from cerebel.evaluation import memory_synth
    memory_synth.main()
