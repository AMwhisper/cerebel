"""大模型上层 LLMPlanner：实现 runtime 的 start / on_event / on_tick，把目标、事件和上层自己的画面交给大模型，
把它的回答变成 Command。与具体模型无关：模型由 client 注入（clients.py），画面由 perceive 注入。

    planner = LLMPlanner(client, skills, perceive=eyes.recent, prompt="v2")   # 提示词版本必须写明
    run_episode(planner, mid, goal, state, seed, env_step, ...)
    python -m cerebel.upper                             # 自检：不联网、不需要 LIBERO

问大模型的时机（同步调用：仿真在等待回复时暂停，测的是决策质量，不含延迟）：
  start       回合开始：目标 + 当前画面 → 第一条指令
  done        当前指令的完成判断成立（v0 由中间层的 is_done 用仿真谓词判断）
  stalled     中间层停滞
  timeout     当前指令用完步数预算
  patrol      巡检：有指令在执行时，每 patrol_every 次 on_tick 问一次（默认 0 = 不巡检；on_tick 每秒一次）
  reposition  只记录、不问：这是中间层自己的移位
上层只看到目标文字、技能库、事件和画面；看不到计划、动作和中间层的数值状态（与 runtime 的接口约定一致）。

大模型的回答（JSON，用结构化输出约束）：
  decision     instruct / continue / finish / cannot
  instruction  instruct 时为技能库里的一条，其余为空字符串
  reason       一句理由，写进日志
映射成 Command：
  instruct  → Command("instruct", 指令, mode)：stalled 后重选正在执行的那条 → retry（不重置步数）；
              其余 → new（timeout 后重选同一条也是 new，拿到新的步数预算）；巡检时重选正在执行的那条 → 当作 continue
  continue  → CONTINUE；只在有指令在执行时合法（start、done、timeout 之后没有可继续的）
  finish    → Command("finish", reason="upper_finish")：上层认为目标已达成
  cannot    → Command("finish", reason="upper_cannot")：上层认为技能库做不到
保护：
  - 回答不合法（不是 JSON、字段不对、指令不在技能库、此时不能 continue）：带着错误说明重问一次，
    仍不合法就结束（upper_invalid）；
  - API 出错（客户端内部已重试过）：结束（upper_error），不再问；
  - 每回合最多 max_calls 次调用、最多下达 max_instructions 条指令，超了就结束（upper_budget）。
提示词（SYSTEM_PROMPTS，LLMPlanner(..., prompt="v1" | "v2")，必须写明，没有默认值）：
  v1  最初的版本
  v2  在 v1 上改三处，全部通用：(1) stalled / timeout 表示这条技能的完成检查没有通过，凭画面判断已完成时必须在理由里
      明说在推翻这个信号、看到了什么；(2) finish 前用当前这一帧逐项核对目标里的每个子目标，理由里逐项写出；
      (3) 不要为了挪机械臂或挪物体，调用与目标无关、会移动其他物体的技能
日志：
  calls  每次调用：触发、步数、发给模型的文字、图像张数、原始回答、解析结果、错误、token、耗时（不存图像本身）
  trace  每个决定 {"step", "what", ...}，what ∈ instruct / continue / finish / reposition
"""
import json
import time

from cerebel.protocols import CONTINUE, Command

DECISIONS = ("instruct", "continue", "finish", "cannot")

SYSTEM_PROMPT_V1 = """You are the high-level planner of a robot arm working in a tabletop kitchen scene.
You do not control the arm's motion. A lower-level controller executes one atomic skill at a time,
chosen by you from a fixed skill library, and reports events back to you.

Skill library (use the exact text):
{skills}

Events from the controller:
- done: the current skill's completion check passed.
- stalled: the arm and all objects have barely moved for about 2 seconds; the skill may still recover by itself.
- timeout: the current skill used up its step budget without completing.

With every message you also get recent images from the robot's cameras, oldest first; the last image is the current moment.

Reply with exactly one decision:
- instruct: start one skill (put its exact text in "instruction"). Choosing the skill that is already running
  after "stalled" restarts it with the remaining step budget; after "timeout" it starts over with a new budget.
- continue: let the current skill keep running. Only valid while a skill is running.
- finish: the goal has been achieved. Check the images before you claim this.
- cannot: the goal cannot be achieved with the skills in the library.
Leave "instruction" empty unless the decision is instruct. Give one short sentence in "reason".
Issue one skill at a time, and only skills from the library."""

SYSTEM_PROMPT_V2 = """You are the high-level planner of a robot arm working in a tabletop kitchen scene.
You do not control the arm's motion. A lower-level controller executes one atomic skill at a time,
chosen by you from a fixed skill library, and reports events back to you.

Skill library (use the exact text):
{skills}

Events from the controller:
- done: the current skill's completion check passed.
- stalled: the arm and all objects have barely moved for about 2 seconds; the skill may still recover by itself.
- timeout: the current skill used up its step budget without completing.
After stalled or timeout, the skill's completion check has not passed. If the images make you believe that the skill's
result has been achieved anyway, you may act on that, but your reason must say explicitly that you are overriding
the failed completion check, and what you see in the images that shows the result.

With every message you also get recent images from the robot's cameras, oldest first; the last image is the current moment.

Reply with exactly one decision:
- instruct: start one skill (put its exact text in "instruction"). Choosing the skill that is already running
  after "stalled" restarts it with the remaining step budget; after "timeout" it starts over with a new budget.
  Do not use a skill that is unrelated to the goal and moves other objects just to move the arm or an object out of the way.
- continue: let the current skill keep running. Only valid while a skill is running.
- finish: the goal has been achieved. Before you claim this, check every sub-goal of the goal, one by one, in the
  last image (the current moment), not from memory or from earlier images; in "reason", name each sub-goal and
  what the last image shows for it.
- cannot: the goal cannot be achieved with the skills in the library.
Leave "instruction" empty unless the decision is instruct. Give one short sentence in "reason"
(for finish, one short clause per sub-goal).
Issue one skill at a time, and only skills from the library."""

SYSTEM_PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2}


def decision_schema(skills):
    """结构化输出的 JSON schema：决定只能是四种之一，指令只能是技能库里的一条或空字符串。"""
    return {"type": "object",
            "properties": {"decision": {"type": "string", "enum": list(DECISIONS)},
                           "instruction": {"type": "string", "enum": list(skills) + [""]},
                           "reason": {"type": "string"}},
            "required": ["decision", "instruction", "reason"],
            "additionalProperties": False}


class LLMPlanner:
    def __init__(self, client, skills, perceive, *, prompt, n_frames=4, patrol_every=0, max_calls=20, max_instructions=8):
        """client.decide(...) 见 clients.py；skills 是技能库（中间层会的原子指令原文）；
        perceive(n) → 最近 n 帧画面（RGB，最后一帧是当下）；prompt：SYSTEM_PROMPTS 的键，必须写明（没有默认值）。"""
        assert prompt in SYSTEM_PROMPTS, f"未知的提示词版本 {prompt!r}，可选 {sorted(SYSTEM_PROMPTS)}"
        self.client, self.skills, self.perceive = client, list(skills), perceive
        self.n_frames, self.patrol_every = n_frames, patrol_every
        self.max_calls, self.max_instructions = max_calls, max_instructions
        self.system = SYSTEM_PROMPTS[prompt].format(skills="\n".join(f"- {s}" for s in self.skills))
        self.schema = decision_schema(self.skills)
        self.goal, self.current, self.running = None, None, False   # 目标、最近下达的指令、它是否还在执行
        self.n_instr, self.ticks = 0, 0                             # 已下达的指令数、on_tick 次数
        self.history, self.calls, self.trace = [], [], []           # 对话（纯文字）、调用日志、决定日志

    # ---------------- runtime 的三个方法 ----------------
    def start(self, task):
        self.goal = task
        return self._decide("start", 0, "The episode just started.")

    def on_event(self, ev):
        if ev.kind == "reposition":                                 # 中间层自己的移位：只记录
            self._log(ev.step, "reposition", instruction=ev.instruction)
            return CONTINUE
        if ev.kind in ("done", "timeout"):                          # 这条指令结束了，没有可"继续"的
            self.running = False
        note = {"done": f'The skill "{ev.instruction}" reported done after {ev.instr_step} steps.',
                "stalled": f'The skill "{ev.instruction}" is stalled after {ev.instr_step} steps.',
                "timeout": f'The skill "{ev.instruction}" timed out after {ev.instr_step} steps without completing.',
                }.get(ev.kind)
        if note is None:                                            # 不认识的事件：不猜，结束
            return self._finish(ev.step, "upper_error", f"unknown event {ev.kind}")
        return self._decide(ev.kind, ev.step, note)

    def on_tick(self, step):
        self.ticks += 1
        if not self.patrol_every or not self.running or self.ticks % self.patrol_every:
            return CONTINUE
        return self._decide("patrol", step, f'Routine check while "{self.current}" is running.')

    # ---------------- 内部 ----------------
    def _decide(self, trigger, step, note):
        if len(self.calls) >= self.max_calls:
            return self._finish(step, "upper_budget", f"used all {self.max_calls} calls")
        images = self.perceive(self.n_frames)
        text = (f"Goal: {self.goal}\nTrigger: {trigger}\n{note}\n"
                f"Currently running: {self.current if self.running else 'nothing'}\n"
                f"Images: {len(images)}, oldest first; the last one is now.")
        ans, err, api = self._ask(trigger, step, text, images)
        if not api and err is None:
            err = self._check(ans)
        if not api and err is not None:                             # 不合法：带着错误说明重问一次
            ans, err, api = self._ask(trigger, step, f"{text}\nYour previous reply was invalid: {err} Reply again.", images)
            if not api and err is None:
                err = self._check(ans)
            if not api and err is not None:
                return self._finish(step, "upper_invalid", err)
        if api:
            return self._finish(step, "upper_error", err)
        return self._apply(trigger, step, ans)

    def _ask(self, trigger, step, text, images):
        """调用一次模型。返回 (解析结果, 错误说明, 是否 API 出错)。"""
        t0 = time.time()
        raw, usage, ans, err, api = None, {}, None, None, False
        try:
            raw, usage = self.client.decide(self.system, self.history, {"text": text, "images": images}, self.schema)
        except Exception as e:                                      # 网络、鉴权、限流等（客户端内部已重试）
            err, api = f"{type(e).__name__}: {e}", True
        if not api:
            try:
                ans = json.loads(raw)
            except (TypeError, ValueError) as e:
                err = f"the reply is not valid JSON ({e})."
        self.calls.append({"step": step, "trigger": trigger, "text": text, "n_images": len(images), "raw": raw,
                           "parsed": ans, "error": err, "api_error": api, "usage": usage,
                           "seconds": round(time.time() - t0, 2)})
        if not api:                                                 # 写进对话历史（以前的画面不再重发）
            self.history += [{"role": "user", "text": f"{text}\n[{len(images)} image(s) attached]"},
                             {"role": "assistant", "text": raw or ""}]
        return ans, err, api

    def _check(self, ans):
        """检查回答；合法返回 None，否则返回给模型看的错误说明（英文）。结构化输出一般已保证，这里兜底。"""
        if not isinstance(ans, dict) or not all(k in ans for k in ("decision", "instruction", "reason")):
            return 'the reply must be a JSON object with "decision", "instruction" and "reason".'
        d, instr = ans["decision"], ans["instruction"]
        if d not in DECISIONS:
            return f'unknown decision "{d}".'
        if d == "instruct" and instr not in self.skills:
            return f'"{instr}" is not a skill in the library.'
        if d == "continue" and not self.running:
            return "continue is only valid while a skill is running, and nothing is running now."
        return None

    def _apply(self, trigger, step, ans):
        d, instr, reason = ans["decision"], ans["instruction"], ans["reason"]
        if d == "continue" or (d == "instruct" and trigger == "patrol" and instr == self.current):
            self._log(step, "continue", trigger=trigger, reason=reason)
            return CONTINUE
        if d in ("finish", "cannot"):
            return self._finish(step, f"upper_{d}", reason)
        if self.n_instr >= self.max_instructions:
            return self._finish(step, "upper_budget", f"already issued {self.max_instructions} instructions")
        mode = "retry" if trigger == "stalled" and instr == self.current else "new"
        self.n_instr += 1
        self.current, self.running = instr, True
        self._log(step, "instruct", trigger=trigger, instruction=instr, mode=mode, reason=reason)
        return Command("instruct", instr, mode=mode, reason=f"upper_{trigger}")

    def _finish(self, step, code, why):
        self.running = False
        self._log(step, "finish", reason=code, why=why)
        return Command("finish", reason=code)

    def _log(self, step, what, **kw):
        self.trace.append({"step": step, "what": what, **kw})


def _selftest():
    import numpy as np
    from cerebel.protocols import Event
    from cerebel.upper.clients import ReplayClient, ScriptedClient

    A, B = "open the middle drawer of the cabinet", "turn on the stove"
    skills = [A, B, "put the bowl on the stove"]
    eye = lambda n: [np.zeros((4, 4, 3), np.uint8)] * min(n, 2)    # 假画面
    ev = lambda kind, instr, step=10: Event(kind, instr, step, step, 0)
    j = lambda d, i="", r="x": json.dumps({"decision": d, "instruction": i, "reason": r})

    # 1. ScriptedClient：决定与 ScriptedPlanner（stalled 只报告）相同；reposition 不调用模型
    p = LLMPlanner(ScriptedClient([A, B]), skills, eye, prompt="v1")
    c = p.start("goal")
    assert (c.kind, c.instruction, c.mode) == ("instruct", A, "new"), c
    assert p.on_event(ev("stalled", A)).kind == "continue"
    c = p.on_event(ev("done", A))
    assert (c.kind, c.instruction, c.mode) == ("instruct", B, "new"), c
    assert p.on_event(ev("reposition", B)).kind == "continue"
    c = p.on_event(ev("done", B))
    assert (c.kind, c.reason) == ("finish", "upper_finish") and len(p.calls) == 4, (c, len(p.calls))
    assert len(p.history) == 8 and "Trigger: done" in p.history[-2]["text"]

    # 2. 指令不在技能库 → 带错误说明重问一次 → 合法
    p = LLMPlanner(ReplayClient([j("instruct", "fly away"), j("instruct", A)]), skills, eye, prompt="v1")
    c = p.start("goal")
    assert c.instruction == A and len(p.calls) == 2 and "invalid" in p.calls[1]["text"]

    # 3. 两次都不合法 → upper_invalid
    p = LLMPlanner(ReplayClient(["not json", j("instruct", "fly away")]), skills, eye, prompt="v1")
    assert p.start("goal").reason == "upper_invalid"

    # 4. stalled 后重选同一条 → retry；done 之后 continue 不合法 → 重问 → finish
    p = LLMPlanner(ReplayClient([j("instruct", A), j("instruct", A), j("continue"), j("finish")]), skills, eye, prompt="v1")
    p.start("goal")
    assert p.on_event(ev("stalled", A)).mode == "retry"
    c = p.on_event(ev("done", A))
    assert (c.kind, c.reason) == ("finish", "upper_finish") and len(p.calls) == 4

    # 5. timeout 后重选同一条 → new（新的步数预算）
    p = LLMPlanner(ReplayClient([j("instruct", A), j("instruct", A)]), skills, eye, prompt="v1")
    p.start("goal")
    assert p.on_event(ev("timeout", A)).mode == "new"

    # 6. API 出错 → upper_error（不重问）；调用次数、指令条数用满 → upper_budget
    p = LLMPlanner(ReplayClient([RuntimeError("boom")]), skills, eye, prompt="v1")
    assert p.start("goal").reason == "upper_error" and len(p.calls) == 1
    p = LLMPlanner(ReplayClient([j("instruct", A)]), skills, eye, prompt="v1", max_calls=1)
    p.start("goal")
    assert p.on_event(ev("stalled", A)).reason == "upper_budget"
    p = LLMPlanner(ReplayClient([j("instruct", A), j("instruct", B)]), skills, eye, prompt="v1", max_instructions=1)
    p.start("goal")
    assert p.on_event(ev("done", A)).reason == "upper_budget"

    # 7. 巡检：没有指令在执行时不问；patrol_every=2 时每 2 次 on_tick 问一次；巡检时重选同一条 = continue
    p = LLMPlanner(ReplayClient([j("instruct", A), j("instruct", A)]), skills, eye, prompt="v1", patrol_every=2)
    assert p.on_tick(20).kind == "continue" and len(p.calls) == 0
    p.start("goal")
    assert p.on_tick(40).kind == "continue" and len(p.calls) == 2 and p.trace[-1]["what"] == "continue"
    assert p.on_tick(60).kind == "continue" and len(p.calls) == 2

    # 8. 不认识的事件 → upper_error
    p = LLMPlanner(ScriptedClient([A]), skills, eye, prompt="v1")
    p.start("goal")
    assert p.on_event(ev("exploded", A)).reason == "upper_error"

    # 9. 提示词版本必须写明；v2 只改提示词，技能库照样填进去，映射与 v1 相同
    try:
        LLMPlanner(ScriptedClient([A]), skills, eye)
        raise AssertionError("没写提示词版本却构造成功了")
    except TypeError:
        pass
    assert LLMPlanner(ScriptedClient([A]), skills, eye, prompt="v1").system == SYSTEM_PROMPT_V1.format(skills="\n".join(f"- {s}" for s in skills))
    p = LLMPlanner(ReplayClient([j("instruct", A), j("instruct", A)]), skills, eye, prompt="v2")
    assert p.system != LLMPlanner(ScriptedClient([A]), skills, eye, prompt="v1").system and all(f"- {s}" in p.system for s in skills)
    assert "{" not in p.system and "overriding" in p.system
    p.start("goal")
    assert p.on_event(ev("timeout", A)).mode == "new"
    print("LLMPlanner 自检通过（9 组）")


if __name__ == "__main__":
    _selftest()
