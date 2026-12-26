# 运行时、事件接口与停滞检测

## 运行时与任务链（`cerebel.runtime`、`scripts/run_chain.py`）

**默认中间层：`runs/libero/names_aug_objaug/ep0100.pt`（A′ + 物体增强，2026-12-16 定）**。依据见"物体状态增强"：C3"酒瓶在酒架上"49/50，
C1、C2、任务 3 无回退，C4 46/50。脚本的 `--ckpt` 默认值仍是 `names/ep0100.pt`（为了复现下文的旧结果），用默认中间层时要显式给 `--ckpt`。
- 已知局限：#6"把盘子推到炉灶前"确认变差（两种子合并 71.5% 对 A′ 84.5%，p = 1e-5），原因待查。
- 待验证的假设（只记录，还没做实验）：#6 的目标区域 `main_table_stove_front_region` 不在观测里（见"相关性的粒度"的缺口），
  策略可能借无关物体（碗、酒瓶）的位置当参照；物体增强把它们挪到各处，打乱了这个参照。

```bash
python -u scripts/calibrate_stall.py               # 停滞检测在 550 段示教上的误报（约 15 秒）
python -m cerebel.runtime                          # 自检：假环境 + 假策略，检查事件、交接与上层逻辑
python -u scripts/run_chain.py                     # A：stalled 只报告（默认），names/ep0100.pt，50 回合（约 2.5 分钟）
python -u scripts/run_chain.py --preconditions     # B：A + 上层每 20 步检查前置条件
python -u scripts/run_chain.py --on_stall retry    # 最早的一版：stalled 后重新下达一次
python -u scripts/run_chain.py --chain C3 --reposition --on_timeout reissue   # "聪明的脚本"：timeout 后以 new 模式重下同一条一次
python -u scripts/run_chain.py --chain C1 --reposition   # 组合任务 C1 / C2 / C3 / C4；切换指令时不在起始区域就先移位
python -u scripts/run_chain.py --done_hold 1             # 关掉 done 消抖（谓词第一次成立就交接）
python -u scripts/run_chain.py --chain C2 --reposition --zero_knob   # 诊断：放碗时策略看到的炉灶旋钮置 0
python -u scripts/run_chain.py --chain C1 --reposition --reset_unmoved   # 诊断：每条指令训练中没动过的关节，策略看到训练值
python -u scripts/run_chain.py --chain C3 --reposition --reset_unmoved_objects [pos|rot]   # 诊断：训练中没被移动过的物体，策略看到本回合第一帧的位姿
python -u scripts/run_chain.py ... --compare_to <另一次的 results.json>   # 逐回合对照
python -u scripts/route_metrics.py --demos | --chains <results.json ...> | --table <模型目录 ...>   # 路线统计、C3 汇总表
python -u scripts/sensitivity_objects.py [--summary_only]                # 无关物体的敏感性（只做前向；--summary_only 从 .npz 重新出表）
python scripts/c3_world.py <run_chain 结果目录 ...> [--episodes]         # C3 第二步：按酒瓶实际高度分组、失败分类
python -u scripts/traj_classify.py [--selftest | --validate_only]        # C3 第二步轨迹归类（全部约 2 分钟，只验证约 20 秒）
```

默认输出目录 `<ckpt 目录>/chain[_C1]_<名字>_n<回合>_s<种子>_<report|retry>[_reissue][_precond][_repo][_hold<N>][_zeroknob][_resetunmoved][_resetobjs[_pos|_rot]]/`
（`_hold<N>` 只在 N ≠ 1 时出现），已有 `results.json` 时拒绝覆盖。
**默认：stalled 只报告（report-only）；`run_chain.py` 的 done 消抖默认 10 步（`runtime` 库默认 1）；
前置条件监控（`--preconditions`）与移位（`--reposition`）保留，默认关闭。**
**注意：下文"任务链评估结果"和"技能串联"里加消抖之前的结果都是 `done_hold = 1`，现在复现要加 `--done_hold 1`。**

### 事件接口（`cerebel.runtime`）

- 上层有三个方法：`start(task)`、`on_event(Event)`、`on_tick(step)`，都返回 `Command`：
  `continue`（不采取行动）/ `instruct`（`mode`：`new` 新指令、`retry` 重新下达当前指令、`resume` 回到被插入指令打断的指令）/ `finish`。
  上层只看到事件和自己的感知，不接触动作和中间层的数值状态；将来换成大模型时保持这三个方法。
- 中间层的 done / stalled / timeout 是对单条技能的自评，整个任务是否完成由上层最终判断（设计决定见"上层（大模型）"一节开头）。
- `on_tick` 是上层的慢环：`run_episode` 每 `TICK_EVERY = 20` 步（1 秒，按回合总步数）调用一次。
- `ScriptedPlanner`（`cerebel.upper.scripted`）：每个任务一张计划 `[(指令, 前置条件或 None)]`。
  - done → 计划的下一步；插入的指令完成后 resume 原指令。
  - stalled → `on_stall="report"`（默认）只记录、不采取行动；`"retry"` 重新下达一次，再次 stalled 判失败。
  - timeout → 判失败（默认，`on_timeout="finish"`）；`on_timeout="reissue"`（`run_chain.py --on_timeout reissue`）：以 new 模式
    重新下达同一条一次（新的 300 步预算，切换时照常检查起始区域、可能移位），再次 timeout 才判失败；done 之后重新计数。
    与 `LLMPlanner` 里"timeout 后重选同一条"的映射相同，是大模型上层的对照。回合总步数仍受 1000 步上限限制。
  - 前置条件（传入 `check` 时）：每次 `on_tick` 检查当前计划步骤的前置条件，不成立就插入 `restore` 表里能恢复它的指令，
    完成后回到原指令；每个回合最多插入 `max_inserts = 2` 次；正在执行插入的指令时不检查。
  - **前置条件的判断（上层的感知 `check`）在 v0 里用仿真谓词（真值）**，这一档以后会换成视觉判断（与完成判断 `is_done` 一样）。
  - `trace` 记录上层的每个决定（阶段开始 / 完成、插入、回到原指令、前置条件不成立、停滞报告、结束）。
- 中间层 `Cerebel`：`reset(state, seed)`、`set_instruction(text, mode)`、`act() → 动作命令`（策略的 `PolicyAction`，移位时
  `EefDelta`；由控制适配层换成环境命令）、`observe(state) → Event 或 None`、`status() → MiddleStatus`（记录用的快照）。
  完成判断 `is_done(text)` 与指令编码 `encode(text)` 由外部注入（v0：LIBERO BDDL 谓词；checkpoint 里的 CLIP 向量表，按文本查）。
  `cerebel.runtime` 不依赖 LIBERO 和训练数据（观测函数在 `cerebel.obs`，`tests/test_layering.py` 检查）。
- 事件：`done`（当前指令的完成谓词成立，谓词来自 `instruction_specs`）、`stalled`（停滞检测；报告一次后从当前状态重新计时）、
  `timeout`（一条指令满 300 步；retry、resume 都不重置计数，所以每条指令的步数预算与单独评估相同）、
  `reposition`（移到起始区域完成，`info` 里有移位前后的距离、朝向误差、各相步数；上层只记录）。
  同一步同时满足时 done > timeout > stalled。
- 起始区域（`Cerebel(start_regions=..., repositioner=...)`）：切换到下一条新指令时（回合的第一条不算；`check_first=True` 时也算，
  交互模式用），记录末端离该指令起始位置均值的距离
  （`start_checks`）；距离 > max(`REGION_K` = 3 × rms 半径, `REGION_MIN` = 3 厘米) 且给了 `repositioner` 时，先执行 `Repositioner`
  的固定动作，完成后报告 `reposition`，再开始执行指令。移位期间不检查完成、停滞、超时，步数不计入指令的 300 步。
- 交接：切换指令时丢弃剩余的动作块；观测历史始终保留（不重新用第一帧填充）。
- done 消抖（`Cerebel(done_hold=N)`）：完成谓词连续成立 N 步才报告 done，中途变假就清零；库默认 1（第一次成立就报告）。
- 观测变换（`Cerebel(obs_transform=f)`，`f(state, instruction) → 新 state`）：只改变策略看到的观测（对历史里每一帧按当前指令变换，
  历史里存的仍是真实状态）；完成判断、停滞检测、起始区域检查都用真实状态。没有变换时与 `ObsHistory.obs` 逐位相同。只用于诊断。
- `run_episode(planner, mid, task, state, seed, env_step, *, adapter, tick_every, max_total_steps, on_step)`：每一步
  `state = env_step(adapter(mid.act(), state))` → `mid.observe(state)` → 有事件就交给 `on_event` → 每 20 步调用 `on_tick` →
  `on_step`；返回事件、上层命令、结束原因、总步数。循环持有环境最新返回的状态（见"分层与接口"）。

### 拿起、停住的中间层（`runtime/pickwait.py`），和"放完先抬手"的开关

`HoldMiddle` 是 `Cerebel` 的子类，只给「拿起、停住、等我说放哪儿」这条流程用（由来见 [gen2/pick_wait.md](gen2/pick_wait.md)）：没有事做就停住，拿起后停着等下一句，
放好以后停满 60 步再接下一件。它不改默认的 `Cerebel`、`Repositioner`、控制器和上层。

**放完先抬手**（2026-12-26 采用，由来和数字见 [gen2/retreat.md](gen2/retreat.md)）：放好碗、停满以后，下一句要移位时，先把手竖直抬高一点，再移位，免得收手时把碗带下来。

- **开关**：`HoldMiddle(lift_off=None)`，默认关，关着时和没有它完全一样。打开要给一份 `LiftOff(after, before, up, least, steps)`：刚做完的是哪几句、接着做的是哪几句、抬多高、至少升多少、走几步。
  中间层只比对指令的文字，不认物体；没有默认值，数都写在流程配置里。
- **现在采用的配置**：`evaluation/pickwait_flow.py` 的 `FLOW`，抬 6 厘米、走 20 步、至少净升 5 厘米。新入口用 `run_pickwait(..., **FLOW)`；不给就是关着，旧批次照旧能复现。
- **范围**：刚做完的是碗放炉子、放柜顶、放盘子，下一句是打开炉子，而且要移位。三样缺一样就照旧。酒瓶、抽屉、酒架、奶酪没有测过，不打开；"拿起碗"之前也不抬。
- **怎么做**：记下那一刻实测的位姿，高度加 6 厘米，爪张着走 20 步；第 20 步净升高 ≥ 5 厘米，就用当时的位姿重新启动移位器（不重启，手会降回原来的高度）。
  不到 5 厘米：停住，爪张着，交还（`handback`，`why = not_clear`），不移位。
- **没退开以后锁住这一轮**（`HoldMiddle.locked`）：手指可能还在碗里，所以再来任何一句都停在原地，当场再交还一次，理由还是 `not_clear`，`dropped` 写明是哪一句。换说"拿起碗"、说技能名、说不认识的名字都一样，
  不移位、不抬、不换阶段。只有新一轮 `reset` 才解开。也不再抬一次：每次都按当下高度加 6 厘米，连说会越抬越高。别的交还原因（没拿起来、没把握拿稳、超时）不锁。
  上层收到 `not_clear` 就该结束这一轮（`WaitPlanner` 就是这样），不要在同一步里反复重发：运行循环里有 100 次上限，超过会报错。
- **抬的途中又来一句**：先记着，抬满以后按那一句重新查要不要移位，不再抬第二次。没退开的照样交还，记着的那句不做，事件里带 `dropped`。
- **代价**：从停满到移位走完，柜顶每次约多 25 步（1.25 秒），炉子和盘子约多 15 步（0.75 秒）。这 20 步不算进下一句的步数上限，但算进整回合的上限。
- **记录**：打开时逐步记录多一列 `lift`（抬的第几步），结果多 `lifts`（每次的起点、净升高）和 `lift_off`（用的配置）。离线核对用 `retreat_stats.self_check(adopt_stats.as_e(记录), 起始区域)`；
  C 的 `pickwait_stats.self_check` 不认识抬的那几步，不能用来核打开了的批次。
- 技能卡片里没有这一条，格式和校验值都没变：卡片说做什么，怎么撤手归中间层。
- **停着的时候又说一个技能名**（照卡片做，放好以后的 60 步里）：先记着，停满后从"拿起碗"做起。停满时内层报的 `ready` 带着 `then`，说明它已经自己接上了排队的那句；
  `SlotMiddle` 手里有计划时只把它记进日志，不当成新计划的进度，也不报给上层。`then` 为空的照旧接下一件；没有计划、直接说原子指令的，`ready` 照旧报给上层。
- **说一句做不了的，不动手上的活**（2026-12-26 改，由来见 [gen2/pause.md](gen2/pause.md) 第 11、12 节）：不认识的名字、卡片坏了、版本不对、缺要用的指令，执行器先查，查得过才换。
  手上有活时照旧回一句 `refused`，但计划、排队的那句、载体、计时、随机流都不变，接着做；回的只说被拒的那句，不带正在做的卡片的版本、放在哪、做完了哪几件。手里有碗时的 `hand_full` 也只说被拒的那句。
  手上没活时和以前一样。正在问放哪儿，照旧再问一次；没退开锁住，照旧再交还。「教一次」的执行器 `runtime/skills.py`（`SkillMiddle`）同样：盯着的、`idle` 也不变；直接下的原子指令，报完成或超时之前都算手上有活。
  这里只保证执行器不丢计划：脚本上层（`WaitPlanner`、`PhrasePlanner`）收到这类拒绝会结束这一轮，那是上层的规矩，没有动。

### 停、继续、换、取消（`runtime/pause.py`），默认不装

`Pausable` 套在执行器外面：`Cerebel`、`HoldMiddle`、`SkillMiddle`、`SlotMiddle` 都能套。不套就和现在完全一样；**现在没有任何流程或入口装了它**（由来、细节、核对见 [gen2/stop_go.md](gen2/stop_go.md)）。

```python
mid = Pausable(执行器, max_pos=0.05, max_rot=0.5, spec=scene.state_spec, atoms=会做的指令)   # Cerebel、HoldMiddle 必须给 atoms，不给就在构造时报错；另两种自己知道
run_skill_episode(planner, mid, ...)      # run_episode 也行；接线里把 inner.sent(cmd) 换成 mid.sent(cmd)
mid.pause(); mid.unpause(); mid.switch("盘子"); mid.cancel()      # 直接叫，像有人按按钮
Command("pause")、Command("unpause")、Command("switch", "盘子")、Command("cancel")      # 上层用命令
```

- **停**：什么时候说都停，下一步就停在原地。锁住停的那一刻实测的位姿，爪子发 0。里面除了最新的状态、观测历史、总步数，全都冻住。
  例外是拿起后停着等的那段：里面本来就停着，照旧让它自己合着爪、自己查、自己报。
- **继续**：最少停满 20 步才做。照策略做的，扔掉剩下的动作重新算，连续成立从 0 数，步数上限接着算；移位、停满接着走；抬手目标不变，步数重新给满 20 步。不查起始区域，不重置随机流。
- **换**：只在暂停时有效，也等满 20 步。能换就结束暂停、换过去；不能就回一句，仍然停着，手上的活不变。
- **取消**：当场停住，手上的活和排队的都不要了，报做完的、没做的。之后一直停在原地，说了能做的新话才动。
  从第一次取消到真正接上新活，都是同一次取消。这中间再说取消（插了停也一样），只回一句已经取消（`already = True`）：锁的位姿、报过的清单、正在查的 10 步都不重来。
- 同一步里来了几句：取消 > 停 > 换 > 继续。停着的时候普通的下指令不算换，回一句"在暂停"，以后也不补发。
  连说两次换，后一句生效。被盖掉的写在那件事的 `voided` 里，只写是哪种话（如 `switch`），同一种只写一次。
- **说的话先当整句。**已知的整句（会做的指令里有的，和"拿起"那句）只看它自己，哪怕卡片里正好有个地方也叫这个名字：是"放到哪儿"那三句就只做这一句，卡片不要了；不是就照"手里有碗"拒绝，什么都不变。不是整句的，才查卡片里的地方名，能换就接着做这张卡片。
- **"放到哪儿"**看最后要做的那句：卡片里的地方名，填的不是那三句之一，停着换、取消以后说，都照"手里有碗"拒绝。卡片换成整句以后，卡片就没了，再单说地方名不认。
- **别的线程也可以按停**：`pause`、`unpause`、`switch`、`cancel`（和 `command`）随时能叫，不用等策略算完。正在算的那一步拦不住，下一步一定停。别的方法只许循环那条线程叫。
- 不要混：`continue` 是不采取行动，`mode="resume"` 是回到被打断的指令，都不是这里的继续。没套这一层却收到四种命令，两个循环都报错。
- 能停和接得上是两回事：接不上的，继续时如实说。

**手的状态**（只有 `HoldMiddle` 知道；别的执行器报"不知道"，换和取消照现在的规矩）。看里面实际发给环境的每一条爪子命令：照策略做、移位、执行器自己停住时发的都算，只有这一层停住时发的 0 不算。主路是拿起、放、停满、抬手、开炉子：

| 状态 `hand` | 从哪到哪 | 换 | 取消 |
|---|---|---|---|
| `empty` 空着 | 拿起时第一次发合爪以前；抬手的最后一步验过够 5 厘米以后 | 照现在的规矩 | 停下，不锁 |
| `maybe` 可能拿着，没抓到 | 第一次发合爪起，到抓到的那一步 | 不换 | 停下，锁住 |
| `maybe`、`caught` 抓到以后 | 抓到的那一步起，到放的时候第一次发张爪或者报放好 | 最后 10 步都拿稳、停的那一刻也稳才换，只换成"放到哪儿" | 停下，再查 10 步：都稳就不锁，之后只接"放到哪儿"；不是就报没拿稳，锁住 |
| `loose` 松过手，没退开 | 上面那一刻起，到抬手的最后一步验过。停满、抬到一半都还算 | 不换 | 停下，锁住 |
| `unknown` 不知道 | 空着的时候做开炉子、开抽屉、放酒瓶这类整句，第一次发合爪起；到下一次拿或放发合爪为止 | 照现在的规矩 | 停下，不锁 |

主路以外：
- 手里可能有东西（没抓到、抓到以后），又接了别的活（再拿一次，或者不是"放到哪儿"的整句）：接了以后第一次发张爪，或者那句报做完，就是 `loose`。
- 没拿就直接放：发合爪以前状态不变，发了合爪算没抓到，之后张爪或者报放好算 `loose`。原来就是 `loose` 的一直是。
- 一次爪都没合过就超时：执行器自己合着爪停住，从那条合爪起，拿和放算没抓到，别的整句算不知道。
- `loose` 只有两条出路：抬手验过够高，或者下一次拿发合爪。

- **停着时没拿稳**：抓到以后、报过拿稳、停的那一刻也稳的，才一直查。连续 10 步不稳，或者继续时最后 10 步不全稳，就交还（`handback`，`why = unsure`，`window = paused`），这件活作废，锁住。停的那一刻就不稳的，照样能继续，只是不许换：快放到的时候碗本来就低。
- **锁**：还是 `HoldMiddle.locked` 那一把，原因和净升高记在 `HoldMiddle.lock` 上（`not_clear`、`maybe_held`、`unsure`；没抬过的净升高为空）。锁住以后说什么都再交还一次（停着的时候说，回的是"在暂停"），停、继续、换、取消都解不开，新一轮 `reset` 才解开。拿起后停着等时里面自己报的没拿稳，照旧不锁。
- **报的事**：`paused`、`unpaused`、`cancelled`、`refused`、`handback`，各带什么写在模块开头。`unpaused` 报停的时候每样东西挪了多少，只报数，不据此拒绝。
- **还没有的**：大模型上层收到这些事件会直接结束这一轮，接大模型之前要先教。暂停一结束就回到现在的规矩：没停过时放好以后换别的口令，只有接着开炉子才会先抬手，别的可能带到碗。
- **限制，用之前要知道**
  - 取消以后，里层的 `status()` 还是旧的那句，可能还写着在移位。手上还有没有活，看外面这一层。
  - 没停的时候照卡片回答，走的是另一条路：先查卡片里的名字。地方名和整句同名、填的又是别的句子时，同一句话停着说和没停时说，做的可能不是同一件事。起地方名时不要用整句。
  - 取消以后，上层自己要把排着的旧答话撤掉。这一层分不清哪句是旧的，旧回答会被当成新活接走。
  - 手上没有活、可是松过手还没退开时取消，也会锁一整轮。没拿就直接放、一次爪都没合过就报放好，也算松过手，哪怕手离碗还远。
  - 没有抬手那一步的流程：放好以后一直算松过手，到下一次拿发合爪为止。这段不能换，取消就锁。
  - 手里是酒瓶这类东西：报"不知道"，不加保护。换活照现在的规矩会先张爪移位，东西可能掉。"不知道"只是报得对，不等于换起来安全。
  - 从别的线程按停，正好碰上 `reset`，或者还没 `reset` 就按，那一下会丢。

### 停滞检测（`StallDetector`，校准脚本 `scripts/calibrate_stall.py`）

规则：最近 W 步（W+1 个状态）内末端移动范围 < D，且每个物体移动范围 < 1 厘米、每个设施关节 max − min < 0.01（米 / 弧度）。
移动范围 = 位置包围盒的对角线长度；所有物体、所有关节同一规则。指令开始、重新下达、报告过一次停滞后，都要满 W 步才可能（再次）触发。
在 550 段示教上逐帧运行（每段从第一帧开始，与运行时一致；示教都是成功的，任何触发都是误报），有误报的片段数：

| W \ D | 0.5 厘米 | 1 厘米 | 2 厘米 | 零误报的最大 D |
|---|---|---|---|---|
| 20 步 | 1 | 2 | 21 | 0.35 厘米 |
| 40 步 | 0 | 0 | 0 | 3.74 厘米 |
| 60 步 | 0 | 0 | 0 | 8.27 厘米 |

- 默认 **W = 40 步（2 秒）、D = 2 厘米**：误报为 0 的组合里 W 最小、再取 D 最大。用 `StallDetector.push` 原样复核：0 段触发。
- 去掉物体与关节条件、只看末端时，W = 40、D = 2 厘米有 13 段误报（W = 20 时 94 段）：这两个条件是必要的。
- W = 20 的误报主要在"把酒瓶放到酒架"（D = 2 厘米的 21 段里有 11 段）。
- **示教上零误报不等于策略回合上零误报**，见下面的任务链结果。

