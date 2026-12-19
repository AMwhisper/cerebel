"""运行一个回合：把上层、中间层和环境连起来（同步锁步：每一步执行动作 → 报告事件 → 上层回复）。"""
from dataclasses import asdict

TICK_EVERY = 20            # 上层慢环的周期：每 20 步（20 Hz 下 1 秒）调用一次 on_tick


def run_episode(planner, mid, task, state, seed, env_step, *, adapter, tick_every=TICK_EVERY, max_total_steps=None,
                on_step=None):
    """一个回合：上层下达指令 → 中间层逐步执行并报告事件 → 上层回复，直到上层结束。

    每一步：中间层给出动作命令 → 控制适配层换成环境的控制命令（adapter(命令, 状态)，见 cerebel.control）→ env_step →
    有事件就交给上层（on_event）→ 每 tick_every 步调用一次上层的 on_tick → on_step(事件或 None, 本步上层发出的
    非 continue 命令)。env_step(控制命令) → 新状态。
    状态只有一个来源，就是环境：循环自己持有环境最新返回的那一份，交给中间层（observe）和适配层。
    max_total_steps：整个回合的步数上限（保护环境自身的上限，如 LIBERO 的 1000 步），到了就结束。
    返回 {"events": 事件, "commands": 上层的命令（含发出时的步数）, "finish": 结束原因, "steps": 总步数}。
    """
    mid.reset(state, seed)
    events, commands, finish = [], [], None

    def apply(cmd):
        nonlocal finish
        if cmd.kind == "continue":
            return
        commands.append({"step": mid.step, **asdict(cmd)})
        if cmd.kind == "finish":
            finish = cmd.reason
        else:
            mid.set_instruction(cmd.instruction, mode=cmd.mode)

    apply(planner.start(task))
    while finish is None:
        state = env_step(adapter(mid.act(), state))
        ev = mid.observe(state)
        issued = []
        if ev is not None:
            events.append(ev)
            issued.append(planner.on_event(ev))
            apply(issued[-1])
        if finish is None and tick_every and mid.step % tick_every == 0:
            issued.append(planner.on_tick(mid.step))
            apply(issued[-1])
        if on_step is not None:
            on_step(ev, [c for c in issued if c.kind != "continue"])
        if finish is None and max_total_steps is not None and mid.step >= max_total_steps:
            finish = "max_total_steps"
    return {"events": [asdict(e) for e in events], "commands": commands, "finish": finish, "steps": mid.step}
