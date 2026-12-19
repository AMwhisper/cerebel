"""Cerebel 运行时：上层与中间层之间的事件接口，以及把两者和环境连起来跑一个回合的循环。

    上层 Planner                       中间层 Cerebel                         环境
    start(task) ── Command ──▶ set_instruction(text, mode)
                               act() ──────────── 动作 ───────────────▶ step(action)
                               observe(state) ◀── 数值状态（快感知 + 本体）──┘
    on_event(Event) ◀── 事件 ── done / stalled / timeout / reposition（每一步检查；没有事件时不打扰上层）
    on_tick(step)   ◀── 每 tick_every 步一次：上层的慢环（约 1 Hz），用上层自己的感知检查世界（如前置条件）
         └── Command：continue（不采取行动）/ instruct（新指令、重新下达、回到被打断的指令）/ finish（结束）

接口按"将来接大模型"设计：
  - 上层只看到事件（Event）和自己的感知，回复命令（Command），不接触动作和中间层的数值状态。
    将来换成大模型时，事件和 on_tick 就是它收到的消息，Command 就是它的回复；现在用 ScriptedPlanner 写死。
  - 中间层只对当前原子指令负责：执行它，并报告完成 / 停滞 / 超时。整个任务是否完成由上层决定。
  - 完成判断由外部注入（is_done）：v0 用 LIBERO 的 BDDL 谓词（仿真真值），将来可换成视觉判断。
  - 上层的感知（ScriptedPlanner 的 check，用来判断前置条件）也由外部注入：v0 同样用仿真谓词（真值），将来换成视觉判断。
  - 指令文本 → 向量由外部注入（encode）：v0 查 checkpoint 里的 CLIP 向量表，将来可直接用 CLIP 编码任意措辞。

中间层的规则：
  - 切换指令时丢弃动作队列里剩下的动作；观测历史始终保留（不重新用第一帧填充）。
  - 起始区域（给了 start_regions 时）：切换到下一条新指令前，检查末端离该指令起始位置均值的距离；
    超过 max(region_k × rms 半径, region_min) 且给了 repositioner 时，先用固定的 OSC 动作把末端移到起始区域
    （Repositioner：夹爪张开，抬升 → 水平移动 → 下降 → 调整朝向，不学习），完成后报告 reposition 事件，再开始执行指令。
    移位的步数不计入这条指令的步数。回合的第一条指令不检查（Cerebel(check_first=True) 时也检查，交互模式用）。
  - done 消抖（done_hold）：完成谓词连续成立 done_hold 步才报告 done（默认 1 = 第一次成立就报告，与之前完全相同）。
    谓词中途变假，计数清零。作用：物体刚放上去还在晃时不急着交接（C3 的酒瓶放上酒架后又掉下来）。
  - 观测变换（obs_transform）：只改变策略看到的观测，不改变完成判断、停滞检测、起始区域检查用的真实状态。
    签名 obs_transform(state, instruction) → state，必须返回新字典、不改原状态。默认 None（不变换）。
    v0 只用于诊断实验（如把旋钮置 0，检验 C2 失败是否因为旋钮超出训练范围），不是修复手段。
  - timeout：一条指令执行满 max_instr_steps 步。重新下达（retry）、被打断后回来（resume）都不重置这条指令的计数。
  - stalled：报告一次后停滞检测从当前状态重新计时（仍然不动时每 W 步再报告一次）。
  - 同一步里同时满足时，done 优先于 timeout，timeout 优先于 stalled。

包的结构（2026-12 由 runtime.py 拆成包，公开的名字不变，都可以从 cerebel.runtime 导入）：
  stall.py       StallDetector 与停滞检测的默认参数
  reposition.py  Repositioner（移到起始区域）
  middle.py      中间层 Cerebel
  scripted.py    写死的上层 ScriptedPlanner
  loop.py        run_episode
  __main__.py    自检：python -m cerebel.runtime
Event、Command、CONTINUE 定义在 cerebel.protocols（上层、中间层、环境之间的接口），这里重新导出。
"""
from cerebel.protocols import CONTINUE, Command, Event  # noqa: F401
from cerebel.runtime.stall import (STALL_DIST, STALL_JOINT_TOL, STALL_OBJ_TOL, STALL_WINDOW,  # noqa: F401
                                   StallDetector, motion_range)
from cerebel.runtime.reposition import Repositioner, angle_between  # noqa: F401
from cerebel.runtime.middle import DONE_HOLD, MAX_INSTR_STEPS, REGION_K, REGION_MIN, Cerebel  # noqa: F401
from cerebel.runtime.scripted import ScriptedPlanner  # noqa: F401
from cerebel.runtime.loop import TICK_EVERY, run_episode  # noqa: F401
