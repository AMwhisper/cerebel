"""停、继续、换、取消 · 乙的接线（设计见 docs/gen2/stop_go.md 第 9～16 节和"乙"那一节）。场景由调用方给，本模块不载入 LIBERO。

    run_chain(scene, kit, task, init, log)      # 整串：拿起 → 说放哪儿 → 放 → 停满 → 抬手 → 移位 → 开炉子。照 stopgo.run_flow，上层换成 LiveClock，配置用现在采用的 pickwait_flow.FLOW
基本指令的 A、C、D 都用 stopgo.run_basic。

LiveClock  脚本上层，只数没停的步。WaitPlanner 按绝对的步数说话，暂停时钟还在走，停着时说的话会被挡掉、以后也不补，所以不能用。
  停没停    看那一步的 mid.now["mode"]，由接线每步告诉它（went）。拿起后停着等的那段，暂停时是里面自己发命令，不能看是谁发的
  说放哪儿  从停住那一步 f 往后，没停的步满 wait。f 是开始停住的那步（picked 里的 stopped_at），不是报拿稳的那步
  结束      最后一件报完成以后，没停的步满 tail；交还、拒绝，当步结束
  取消以后  旧答话、后面的打算、结束的计时全撤掉，一句话都不说；再报什么都只记下来，走满 watch 步结束
每一步的先后：里面的事和上层的回话先结清（循环做的），记录写完，再喊停、继续、取消。正好该说的话先说、先接下，再停。上层这一步已经说结束了，就什么都不喊。
"""
from cerebel.evaluation.pickwait_design import PICK, STOVE_GOAL
from cerebel.evaluation.pickwait_flow import FLOW
from cerebel.evaluation.redirect_design import GOAL, TEXT
from cerebel.evaluation.stopgo import run_flow
from cerebel.evaluation.stopgo_b_design import HOLD, WATCH
from cerebel.protocols import CONTINUE, Command
from cerebel.runtime.pause import PAUSED


class LiveClock:
    """要配 run_skill_episode 的 tick_every = 1 用。trace 的写法同 WaitPlanner。"""

    def __init__(self, first, place, then, wait, tail, watch=WATCH):
        self.first, self.place, self.then, self.wait, self.tail, self.watch = first, place, tuple(then), wait, tail, watch

    def start(self, task):
        self.live, self.todo, self.trace = [], list(self.then), []      # 每一步是不是没停；放好以后还要说的
        self.f = self.said = self.end = self.cut = self.over = None      # 开始停住的步；说放哪儿的步；最后一件报完成的步；取消的步；怎么结束的
        return self._say(0, self.first)

    def went(self, paused):
        self.live.append(not paused)

    def since(self, k):
        """第 k 步以后，没停的走了几步。"""
        return sum(self.live[k:])

    def drop(self):
        """取消了：全撤掉。"""
        self.cut, self.todo, self.f, self.end = len(self.live), [], None, None

    def _say(self, step, text):
        self.trace.append({"step": step, "what": "say", "text": text})
        return Command("instruct", text)

    def _finish(self, reason):
        self.over = reason
        return Command("finish", reason=reason)

    def on_event(self, ev):
        info = ev.info or {}
        self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
        if self.cut is not None:
            return CONTINUE
        if ev.kind == "picked":
            self.f = info["stopped_at"]
        elif ev.kind == "ready" and self.todo:
            return self._say(ev.step, self.todo.pop(0))
        elif ev.kind == "done" and not self.todo:
            self.end = ev.step
        elif ev.kind in ("handback", "refused"):
            return self._finish(f"{ev.kind}:{info.get('why')}" + (f":{info['window']}" if "window" in info else ""))
        return CONTINUE

    def on_tick(self, step):
        if self.cut is not None:
            return self._finish("watched") if step >= self.cut + self.watch else CONTINUE
        if self.end is not None and self.since(self.end) >= self.tail:
            return self._finish("plan_complete")
        if self.f is not None and self.said is None and self.since(self.f) >= self.wait:
            self.said = step
            return self._say(step, self.place)
        return CONTINUE


def run_chain(scene, kit, task, init, log=None, clock=LiveClock, flow=FLOW):
    """整串的一个回合 → 同 run_flow 的结果，另加：final 结束以后再问一次场景（碗在不在说的地方，炉子开没开）；lock 锁没锁、为什么。clock：合成检查用来换成故意写错的。flow：换一份流程配置（新入口的核对用）。"""
    up = clock(PICK, TEXT[task["target"]], task["then"], task["wait"], task["tail"])
    left, seen = {"A": [], "C": ["pause", "unpause"], "X": ["cancel"]}[task["arm"]], {}

    def press(mid):
        seen["mid"] = mid
        if up.over is not None or not left:
            return
        if left[0] != "unpause" and mid.step == task["t"]:
            mid.command(left.pop(0))
            if task["arm"] == "X":
                up.drop()
        elif left[0] == "unpause" and mid.mode == PAUSED and mid.held == HOLD:
            mid.command(left.pop(0))

    out = run_flow(scene, kit, task, init, log, upper=up, press=press, **flow)
    inner = seen["mid"].hand
    return dict(out, final={"bowl": bool(scene.check(GOAL[task["target"]])), "stove": bool(scene.check(STOVE_GOAL))}, lock=inner.lock if inner.locked else None)


if __name__ == "__main__":
    from cerebel.evaluation import stopgo_b_synth
    stopgo_b_synth.main()
