"""脚本上层：先说一句，等中间层停住，按规定的时刻回话（设计见 docs/gen2/pick_wait.md 第 4 节）。只依赖 protocols。

    planner = WaitPlanner("拿起碗", [(80, "put the bowl on the plate")], then=["turn on the stove"], tail=20)      # 明说
    planner = WaitPlanner(book.lookup("备餐"), [(80, "盘子")], tail=20)                                              # 照卡片：放好之后的由中间层自己接

时刻都从停住算起：中间层报 picked（明说）或 ask（照卡片）时带着停住的那一步 stopped_at，回话的步 = stopped_at + 规定的步数，不为了等别的事往后拖。
  picked、ask（不带 why）   记下停住的步，到点依次说 answers 里的话
  ask（why = not_in_list）、refused（why = hand_full）   没有动：接着按时刻说下一句；没有下一句了就结束
  done                      还有 then 里的：等中间层报 ready（已经停满）就说下一件；没有了：再等 tail 步，结束（plan_complete）
  handback、别的 refused    当步结束，写明原因，不自己恢复
要配 run_skill_episode 的 tick_every = 1 用：每一步都要看时刻。
"""
from cerebel.protocols import CONTINUE, Command


class WaitPlanner:
    def __init__(self, first, answers, then=(), tail=20):
        self.first, self.answers, self.then, self.tail = first, tuple(answers), tuple(then), tail

    def _instruct(self, step, text):
        self.trace.append({"step": step, "what": "say", "text": text})
        return Command("instruct", text)

    def start(self, task):
        self.left, self.after, self.f, self.end, self.trace = list(self.answers), list(self.then), None, None, []
        return Command("finish", reason="unknown_phrase") if self.first is None else self._instruct(0, self.first)

    def on_event(self, ev):
        self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
        info = ev.info or {}
        why = info.get("why")
        if ev.kind == "picked" or ev.kind == "ask" and why is None:
            self.f = info["stopped_at"]
        elif (ev.kind, why) in (("ask", "not_in_list"), ("refused", "hand_full")):
            return CONTINUE if self.left else Command("finish", reason=f"{ev.kind}:{why}")
        elif ev.kind in ("handback", "refused"):
            return Command("finish", reason=f"{ev.kind}:{why}" + (f":{info['window']}" if "window" in info else ""))
        elif ev.kind == "done" and not self.after:
            self.end = ev.step + self.tail
        elif ev.kind == "ready" and self.after:
            return self._instruct(ev.step, self.after.pop(0))
        return CONTINUE

    def on_tick(self, step):
        if self.end is not None and step >= self.end:
            return Command("finish", reason="plan_complete")
        if self.f is not None and self.left and step >= self.f + self.left[0][0]:
            return self._instruct(step, self.left.pop(0)[1])
        return CONTINUE


if __name__ == "__main__":
    from cerebel.protocols import Event
    p = WaitPlanner("拿起", [(20, "甲")], then=["乙"], tail=3)
    assert p.start("t").instruction == "拿起"
    assert p.on_event(Event("picked", "拿起", 40, 40, 0, {"stopped_at": 30})).kind == p.on_tick(49).kind == "continue"
    assert p.on_tick(50).instruction == "甲" and p.on_tick(51).kind == "continue"
    assert p.on_event(Event("done", "甲", 90, 40, 0)).kind == "continue" and p.on_event(Event("ready", "甲", 150, 40, 0, {})).instruction == "乙"
    assert p.on_event(Event("done", "乙", 200, 40, 0, {})).kind == p.on_tick(202).kind == "continue" and p.on_tick(203).reason == "plan_complete"
    p.start("t")
    assert p.on_event(Event("handback", "拿起", 40, 40, 0, {"why": "unsure", "window": "first"})).reason == "handback:unsure:first"
    print("定时回话的上层自检通过")
