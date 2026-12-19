"""写死的上层 ScriptedPlanner：每个任务一张固定的计划，满足 cerebel.protocols.Planner。"""
from cerebel.protocols import CONTINUE, Command


class ScriptedPlanner:
    """写死的上层：每个任务一张固定的计划 [(指令, 前置条件或 None), ...]。将来换成大模型时保持 start / on_event / on_tick。

    done      → 计划的下一步（没有了就 finish("plan_complete")）；插入的指令完成后回到被打断的指令（resume）
    stalled   → on_stall="report"：只记录，不采取行动；on_stall="retry"：重新下达同一条，最多 max_retries 次，之后判失败
    timeout   → on_timeout="finish"（默认）：finish("timeout")；on_timeout="reissue"：以 new 模式重新下达同一条（新的步数预算，
                切换时照常检查起始区域），最多 max_reissues 次（done 之后重新计数），再次 timeout 才判失败；
                与 LLMPlanner 里"timeout 后重选同一条"的映射相同
    on_tick   → check 不为 None 时检查当前计划步骤的前置条件（check(谓词) → bool 是上层的感知，v0 用仿真谓词）；
                不成立就插入 restore 表里能恢复它的指令，完成后回到原指令；每个回合最多插入 max_inserts 次。
                正在执行插入的指令时不检查。
    trace 记录上层的每个决定（阶段开始 / 完成、插入、回到原指令、前置条件不成立、停滞报告、结束），供分析用。
    """

    def __init__(self, plans, on_stall="report", max_retries=1, check=None, restore=(), max_inserts=2,
                 on_timeout="finish", max_reissues=1):
        assert on_stall in ("report", "retry"), on_stall
        assert on_timeout in ("finish", "reissue"), on_timeout
        self.plans, self.on_stall, self.max_retries = plans, on_stall, max_retries
        self.on_timeout, self.max_reissues = on_timeout, max_reissues
        self.check, self.restore, self.max_inserts = check, list(restore), max_inserts

    def _log(self, step, what, **kw):
        self.trace.append({"step": step, "what": what, **kw})

    def start(self, task):
        self.plan = [(p, None) if isinstance(p, str) else tuple(p) for p in self.plans[task]]
        self.stage, self.retries, self.inserts, self.reissues = 0, 0, 0, 0
        self.stack = []                                     # 被插入的指令打断的计划指令
        self.current = self.plan[0][0]
        self.trace = []
        self._log(0, "stage_start", stage=0, instruction=self.current)
        return Command("instruct", self.current)

    @property
    def inserted(self):
        """当前在执行的是不是插入的指令。"""
        return bool(self.stack)

    def on_event(self, ev):
        if ev.kind == "done":
            self.retries = 0
            self.reissues = 0
            if self.stack:                                  # 插入的指令完成 → 回到被打断的指令
                self.current = self.stack.pop()
                self._log(ev.step, "resume", stage=self.stage, instruction=self.current)
                return Command("instruct", self.current, mode="resume")
            self._log(ev.step, "stage_done", stage=self.stage, instruction=self.current)
            self.stage += 1
            if self.stage == len(self.plan):
                self._log(ev.step, "finish", reason="plan_complete")
                return Command("finish", reason="plan_complete")
            self.current = self.plan[self.stage][0]
            self._log(ev.step, "stage_start", stage=self.stage, instruction=self.current)
            return Command("instruct", self.current)
        if ev.kind == "reposition":                         # 中间层移到了起始区域：只记录
            self._log(ev.step, "reposition", stage=self.stage, instruction=ev.instruction,
                      dist=ev.info["dist"], dist_after=ev.info["dist_after"], steps=ev.info["steps"])
            return CONTINUE
        if ev.kind == "stalled":
            if self.on_stall == "report":
                self._log(ev.step, "stalled", stage=self.stage, instruction=ev.instruction, action="none")
                return CONTINUE
            if self.retries < self.max_retries:
                self.retries += 1
                self._log(ev.step, "stalled", stage=self.stage, instruction=ev.instruction, action="retry")
                return Command("instruct", self.current, mode="retry")
        if ev.kind == "timeout" and self.on_timeout == "reissue" and self.reissues < self.max_reissues:
            self.reissues += 1                              # 超时后重新下达同一条（new：新的步数预算）
            self._log(ev.step, "timeout", stage=self.stage, instruction=ev.instruction, action="reissue")
            return Command("instruct", self.current, mode="new", reason="reissue")
        self._log(ev.step, "finish", reason=ev.kind)
        return Command("finish", reason=ev.kind)

    def on_tick(self, step):
        if self.check is None or self.stack:                # 不监控；或正在执行插入的指令（它没有前置条件）
            return CONTINUE
        pre = self.plan[self.stage][1]
        if pre is None or self.check(pre):
            return CONTINUE
        act = self.inserts < self.max_inserts
        fix = next((t for p, t in self.restore if p == pre), None) if act else None
        self._log(step, "precondition_false", stage=self.stage, precondition=pre, inserted=fix)
        if fix is None:                                     # 插入次数用完（或没有能恢复它的指令）：只记录
            return CONTINUE
        self.inserts += 1
        self.stack.append(self.current)
        self.current = fix
        return Command("instruct", fix, reason="precondition")
