"""运行一个回合：把上层、中间层和环境连起来（同步锁步：每一步执行动作 → 报告事件 → 上层回复）。"""
from dataclasses import asdict

from cerebel.protocols import STOP_KINDS

TICK_EVERY = 20            # 上层慢环的周期：每 20 步（20 Hz 下 1 秒）调用一次 on_tick


def forward(mid, cmd):
    """停、继续、换、取消，转给套在外面的那一层（runtime/pause.py）。没套就报错，不能悄悄当成一条指令。"""
    if not hasattr(mid, "command"):
        raise RuntimeError(f"收到 {cmd.kind}，可是执行器外面没有套 runtime/pause.py 的 Pausable")
    mid.command(cmd.kind, cmd.instruction)


def told(mid, ev):
    """这一步要报的事，一件一件来：先是 observe 给的，套了 Pausable 的再加它队里剩的。没套的最多一件，和原来一样。"""
    more = getattr(mid, "more", lambda: None)
    while ev is not None:
        yield ev
        ev = more()


def leftover(mid):
    """回合结束时还没报的。"""
    return mid.drain() if hasattr(mid, "drain") else []


def run_episode(planner, mid, task, state, seed, env_step, *, adapter, tick_every=TICK_EVERY, max_total_steps=None,
                on_step=None):
    """一个回合：上层下达指令 → 中间层逐步执行并报告事件 → 上层回复，直到上层结束。

    每一步：中间层给出动作命令 → 控制适配层换成环境的控制命令（adapter(命令, 状态)，见 cerebel.control）→ env_step →
    有事件就交给上层（on_event）→ 每 tick_every 步调用一次上层的 on_tick → on_step(事件或 None, 本步上层发出的
    非 continue 命令)。env_step(控制命令) → 新状态。
    状态只有一个来源，就是环境：循环自己持有环境最新返回的那一份，交给中间层（observe）和适配层。
    max_total_steps：整个回合的步数上限（保护环境自身的上限，如 LIBERO 的 1000 步），到了就结束。
    上层的停、继续、换、取消（protocols.STOP_KINDS）转给 Pausable；它没报完的，回合结束时补进 events，不多走一步，也不再问上层。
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
        elif cmd.kind in STOP_KINDS:
            forward(mid, cmd)
        else:
            mid.set_instruction(cmd.instruction, mode=cmd.mode)

    apply(planner.start(task))
    while finish is None:
        state = env_step(adapter(mid.act(), state))
        ev = mid.observe(state)
        issued = []
        for e in told(mid, ev):
            events.append(e)
            issued.append(planner.on_event(e))
            apply(issued[-1])
            if finish is not None:
                break
        if finish is None and tick_every and mid.step % tick_every == 0:
            issued.append(planner.on_tick(mid.step))
            apply(issued[-1])
        if on_step is not None:
            on_step(ev, [c for c in issued if c.kind != "continue"])
        if finish is None and max_total_steps is not None and mid.step >= max_total_steps:
            finish = "max_total_steps"
    events += leftover(mid)
    return {"events": [asdict(e) for e in events], "commands": commands, "finish": finish, "steps": mid.step}
