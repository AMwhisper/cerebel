"""新入口 · 甲的接线（设计见 docs/gen2/new_entry.md 第 5 节）。场景由调用方给，本模块不载入 LIBERO。

    run_next(scene, kit, task, init, log)      # 拿起 → 说放哪儿 → 停满那一步说下一句 → 移位走完再走 10 步。两支走同一条接线，都套 Pausable，只差两个开关
    run_same(scene, kit, task, init, log)      # 第 6 节第 3 条：新配置，放完接开炉子，别的都同 G 乙"不停"那支（stopgo_b.run_chain）

NextClock  脚本上层
  说放哪儿    停住那一步 f 往后满 wait 步（f 是开始停住的那步，不是报拿稳的那步）
  说下一句    收到 ready（停满）那一步。新配置里这时正要抬手，中间层先记着，退开以后才开始
  结束        下一句作好决定、移位也走完了（不用移位的：作决定那一步），再走 tail 步。交还、被拒：当步结束，不说第二遍
"""
from cerebel.evaluation.entry_design import WIDE
from cerebel.evaluation.entry_flow import ENTRY
from cerebel.evaluation.pickwait import Recorded
from cerebel.evaluation.pickwait_design import PICK
from cerebel.evaluation.pickwait_flow import FLOW
from cerebel.evaluation.redirect_design import TEXT
from cerebel.evaluation.stopgo import run_flow
from cerebel.evaluation.stopgo_b import run_chain
from cerebel.protocols import CONTINUE, Command
from cerebel.runtime.pickwait import ACT

FLAGS = {"old": {**FLOW, "guard": False}, "new": ENTRY}


class Wide(Recorded):
    """记录里认得更多句；动作和 Recorded 一样。"""
    codes = WIDE


class NextClock:
    """要配 run_skill_episode 的 tick_every = 1 用。trace 的写法同 WaitPlanner。"""

    def __init__(self, first, place, then, wait, tail):
        self.first, self.place, self.then, self.wait, self.tail = first, place, then, wait, tail

    def start(self, task):
        self.trace, self.f, self.said, self.told, self.end = [], None, None, None, None      # 停住的步；说放哪儿、说下一句的步；移位走完（或者决定不移）的步
        return self._say(0, self.first)

    def went(self, paused):
        """这个实验从不喊停。"""
        if paused:
            raise RuntimeError("没有喊停，却停着")

    def _say(self, step, text):
        self.trace.append({"step": step, "what": "say", "text": text})
        return Command("instruct", text)

    def on_event(self, ev):
        info = ev.info or {}
        self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
        if ev.kind == "picked" and self.f is None:
            self.f = info["stopped_at"]
        elif ev.kind == "ready" and self.told is None:
            self.told = ev.step
            return self._say(ev.step, self.then)
        elif ev.kind in ("handback", "refused"):
            return Command("finish", reason=f"{ev.kind}:{info.get('why')}" + (f":{info['window']}" if "window" in info else ""))
        return CONTINUE

    def on_tick(self, step):
        if self.end is not None and step >= self.end + self.tail:
            return Command("finish", reason="plan_complete")
        if self.f is not None and self.said is None and step >= self.f + self.wait:
            self.said = step
            return self._say(step, self.place)
        return CONTINUE


def run_next(scene, kit, task, init, log=None, clock=NextClock, flags=FLAGS):
    """→ 同 run_flow 的结果，另加 end：下一句移位走完（或者决定不移）的步，没走到为空。clock、flags：合成检查用来换成故意写错的。"""
    up = clock(PICK, TEXT[task["target"]], task["then"][0], task["wait"], task["tail"])

    def press(mid):
        if up.end is None and mid.core.n == 2 and mid.ex.where()["phase"] == ACT:      # 第三件（下一句）已经开始，不在移位
            up.end = mid.step
    return dict(run_flow(scene, kit, task, init, log, upper=up, press=press, middle=Wide, **flags[task["arm"]]), end=up.end)


def run_same(scene, kit, task, init, log=None):
    return run_chain(scene, kit, dict(task, arm="A"), init, log, flow=ENTRY)


if __name__ == "__main__":
    from cerebel.evaluation import entry_synth
    entry_synth.main()
