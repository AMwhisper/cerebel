# 目录结构与脚本用途

## 目录结构

```
cerebel/
├── pyproject.toml           # 包、依赖（宽松的下限）、ruff 设置
├── environment.yml          # 锁定的环境（conda + pip，精确版本，见"环境"）
├── requirements.lock.txt    # 锁定的 pip 包（与 environment.yml 同一组）
├── src/cerebel/
│   ├── config.py            # 超参数；ROOT = 项目根目录（可用 CEREBEL_ROOT 覆盖），数据路径基于它（REGIONS_PATH 等），不依赖当前工作目录
│   ├── protocols.py         # 接口（只依赖 numpy）：State / StateSpec / ControlSpec、动作命令 PolicyAction / EefDelta / EefTarget、Event / Command、MiddleStatus；Scene / Planner / MiddleLayer 协议（见"分层与接口"）
│   ├── control.py           # 控制适配层 ControlAdapter：中间层的动作命令 → 环境的控制命令；LIBERO_OSC_ACTIONS（增量动作）、EEF_TARGET_ACTIONS（基座系目标）
│   ├── actions.py           # 动作表示的换算（只依赖 numpy）：增量 → 控制器目标（OSC_POSE 的公式）、世界系 ↔ 基座系、四元数 / 轴角 / 6D、10 维目标标签
│   ├── demogen/             # 示教生成 v2（见"示教生成 v2"）：design.py（冻结的设计：事件、过渡窗口、偏移轨迹）、stats.py（P1 的统计）、sources.py（来源示教，P3）、labels.py（命令与两种标签）、replay.py（闭环重放与筛选，P2、P4；P2.6-C 的截段起点与完整快照；P4b 的逐步决定命令的重放；G1 的接触边界 k）、fidelity.py（P2.5 忠实度对照）、onestep.py（P2.6 第二轮的单步检验）、pause.py（P4b 的暂停式推进）、fixaug.py（反事实设施增强 A′ 的核心，augment_fixtures.py 与 G2 的设施增强 F 共用）、objaug.py（物体状态增强的核心，augment_objects.py 与 G2 的物体增强 B 共用）、exposure.py（理论采样下的期望暴露，G3a 审计与 G3b 共用，只依赖 numpy）、sampler.py（G3b 的抽签规则：配置表、共同随机数、样本键，训练入口 --mix 与 g3b 核对共用，只依赖 numpy）
│   ├── provenance.py        # 训练产物的来源信息（只用标准库）：git 提交号、未提交改动的 diff 与哈希、environment.yml 的哈希、命令行；数据文件的哈希、划分清单的哈希
│   ├── runtime/             # 运行时：中间层与运行循环（不依赖上层）；公开名字都从 cerebel.runtime 导入；python -m cerebel.runtime 自检
│   │   ├── middle.py        # 中间层 Cerebel（满足 MiddleLayer：act → 动作命令、observe → 事件、status() 快照、check_first）
│   │   ├── cards.py         # 技能卡片：存、读、核、引用、念出来（教一次，留得住；不从 __init__ 导出）
│   │   ├── skills.py        # 执行器 SkillMiddle（包在 Cerebel 外面）与兼容循环 run_skill_episode（不从 __init__ 导出）
│   │   ├── pickwait.py      # 拿起、停住、等着，再接着做：HoldMiddle（Cerebel 的子类）、SlotMiddle（照带空位的卡片做）、LiftOff（放完先抬手的配置，默认不用）；不从 __init__ 导出
│   │   ├── pause.py         # 停、继续、换、取消：套在执行器外面的一层 Pausable，默认不装，现在没有入口用它；不从 __init__ 导出（设计见 gen2/stop_go.md）
│   │   ├── follow.py        # 边走边对，每一步重新量：套在执行器外面的一层 Follow（Pausable 的子类）和只算账的 Ledger，不认物体、不认句子，表和数由外面给；默认不装，没有入口用它；不从 __init__ 导出（设计见 gen2/in_flow.md）
│   │   ├── leave.py         # 放完先退开：移位器的子类 LeaveFirst（横着走以前先松手、直着往上离开）和中间层的子类 LeaveMiddle（什么时候算走过了、没退开当步交还），不认物体、不认句子，数由外面给；默认不装，没有入口用它；不从 __init__ 导出（设计见 gen2/leave.md）
│   │   ├── glance.py        # 看一眼肘：LeaveFirst 的子类 GlanceFirst（往上抬第一次升够时看一次余量，够就走）和 LeaveMiddle 的子类 GlanceMiddle（报的事多那一眼），不认物体、不认句子、不认是哪台臂，数由外面给；默认不装，没有入口用它；不从 __init__ 导出（设计见 gen2/elbow.md）
│   │   ├── stall.py         # StallDetector 与停滞检测的默认参数
│   │   ├── reposition.py    # Repositioner：移到起始区域的固定末端增量动作（EefDelta，米 / 弧度）
│   │   └── loop.py          # run_episode：上层、中间层、控制适配层、环境的同步循环；循环持有环境最新返回的状态
│   ├── upper/               # 上层（满足 Planner）：scripted.py（写死的 ScriptedPlanner：前置条件、超时后重下）、LLMPlanner、模型客户端（OpenAI / 脚本 / 回放）、eyes.py（Eyes：上层的画面）、phrases.py（口令 → 技能名，只说口令的上层；不从 __init__ 导出）、waiting.py（按规定时刻回话的脚本上层 WaitPlanner；不从 __init__ 导出）、relay.py（新入口的传话上层 Relay：把人打的字变成命令；不从 __init__ 导出）、director.py（上层模型坐到打字的人的位置上，Relay 的子类 Director：什么时候问、能说哪几句、旧主意不算数、人一开口手先停；提示词 v3；不从 __init__ 导出）；python -m cerebel.upper 自检
│   ├── obs/
│   │   └── libero_goal.py   # 观测定义（运行时与训练数据共用）：四元数→6D、72 维 build_obs、token_specs / split_obs / token_obs、ObsHistory、元素名字、mean_quat
│   ├── perception/          # 快感知的第一小块（V，只量，默认没有入口用）：place.py（换算、有效、什么时候找、手上的数、管道，只用 numpy）、look.py（两个认名字的、SAM 2.1，另起进程）；配套的有 envs/libero/camera.py（拍一张，只读）、evaluation/plate{_design,,_stats,_synth}.py、scripts/gen2_plate.py 和另写的重算 gen2_plate_recount.py（设计见 gen2/plate.md）
│   │                        #   照眼睛走（W，手真的照着走，默认没有入口用）另加 still.py（脚印、相容、写死的钟）；配套的有 evaluation/see{_design,,_stats,_synth}.py、scripts/gen2_see.py 和另写的重算 gen2_see_recount.py（设计见 gen2/see.md）
│   │                        #   认整个形状（X，W 的第二版，默认没有入口用）另加 shape.py（拿开局看全的整个形状去对，只用 numpy）、shape_look.py（V 的眼睛各写一个子类）；配套的有 evaluation/shape_{design,run,stats,synth}.py、shape_table.json、scripts/gen2_shape.py 和另写的重算 gen2_shape_recount.py（设计见 gen2/shape.md）
│   │                        #   碗也靠看（Y，默认没有入口用）另加 pair.py（去掉手自己的点、对、参考点、歪、拿在手里怎么补，只用 numpy）、pair_look.py（一个进程看两样）；配套的有 evaluation/pair_{design,run,stats,synth}.py、pair_table.json（方向）、pair_hand.json（手的外框）、pair_places.json（从示教量的三张表）、scripts/gen2_pair.py 和另写的重算 gen2_pair_recount.py（设计见 gen2/pair.md）
│   │                        #   碗也靠看第二版（Y2，默认没有入口用）只给 pair.py、pair_look.py、pair_run.py 各加默认关着的开关；evaluation/pair2_own.py 把 Y 的模块另载一份、换掉写死的几处，pair2_{design,run,stats,synth}.py 照它来，方向在 pair2_table.json，入口 scripts/gen2_pair2.py 和另写的重算 gen2_pair2_recount.py（设计见 gen2/pair2.md）
│   ├── interface/           # 导出 ModalitySpec
│   │   └── modality.py      # ModalitySpec（含 normalize / min_range / norm_dims）+ 各模态 tokenizer（lowdim / image / set）→ token 序列与 padding mask
│   ├── policies/
│   │   ├── loading.py       # build_policy（训练与评估共用，结构一致）、load_policy（按 checkpoint 重建并载入 EMA 权重）
│   │   ├── normalizer.py    # 按键 MinMax 到 [-1, 1]（按特征维，set 元素共享），常数维度居中，可选 min_range，随 state_dict 保存（策略自带的归一化器）
│   │   ├── schedule.py      # 学习率：cosine_lr 与 LambdaLR 的构造（train_libero.py 的两条路径与 g3b 的学习率核对共用）
│   │   └── diffusion/       # 导出 TransformerDiffusionPolicy、EMA
│   │       ├── policy.py    # TransformerDiffusionPolicy（compute_loss / predict_action）、EMA、AdamW 分组
│   │       ├── transformer.py   # 去噪器 ε_θ：编码器（观测自注意力）+ 解码器（动作自注意力、对观测交叉注意力）
│   │       ├── scheduler.py # 余弦 DDPM 调度（训练）+ DDIM 采样（推理）
│   │       └── unet.py      # 1D 条件 U-Net（从 mini_dp 复制，条件维度是参数；Push-T 遗留，见"Push-T 基线"）
│   ├── data/
│   │   ├── libero_goal.py   # 训练数据：任务 3 切分、窗口切分、LiberoGoalTokenDataset（token 接口）、反事实变体的读取；观测函数取自 cerebel.obs，任务常量取自 envs.libero.specs
│   │   ├── demogen_mix.py   # G3b 新采样路径（train_libero.py --mix）：采样表、按样本键取数的 MixTrainDataset、主进程的 MixSampler、DataLoader 构造、按规则的归一化统计量与记录项
│   │   └── pusht.py         # Push-T zarr 数据集（回合边缘重复首/末帧填充；Push-T 遗留）
│   ├── evaluation/          # 评估：可以依赖训练数据和环境的对象表；中间层和上层不依赖它
│   │   ├── chains.py        # CHAINS（任务 3、C1~C4）、RESTORE、episode_key、stage_stats、intervened
│   │   ├── diagnostics.py   # 诊断用的观测变换及其数据规则（--zero_knob、--reset_unmoved、--reset_unmoved_objects）
│   │   ├── metrics.py       # 按状态的成功（HIGH_Z、STATE_CHECKS）、上层宣布完成的分类（finish_class）、推翻中间层信号的统计（overrides）
│   │   ├── contacts.py      # 接触记录的整理（第一次接触、部件）、早接触门槛 EARLY
│   │   ├── failures.py      # C3 第二步的逐回合统计与失败分类（c3_world、traj_classify 共用）
│   │   ├── follow.py        # 位置扰动下的指标（只用 numpy）：保持率、位置响应 G / S / E_follow / e_⊥、McNemar 与聚类符号翻转、配对聚类自助法；实验 3c 的报告；
│   │   │                    #   按表示分流（delta / delta_abs / target）、缺配原因、0.5 毫米参照的方向核对
│   │   ├── place_labels.py  # 逐步记录的标签（只用 numpy）：拿着、持物段、脱手、掉落、放稳（二代 V2.1）
│   │   ├── confirm_rules.py # 放稳确认的三条规则：只收可观测量，不导入标签模块（二代 V2.1）
│   │   ├── confirm_score.py # 放稳确认：两个查谓词的对照（特权量）、稳定区间评分、配对差与区间
│   │   ├── seal.py          # 测试半边的封存：load_record、open_test_half
│   │   ├── confirm_online.py # 规则乙的在线写法（只收目标名字、两个位置、夹爪命令），连续几步由中间层的 done_hold 数
│   │   ├── handoff_design.py # 小闭环"放碗后换指令"写死的数：链、支、种子、批次、门槛
│   │   ├── handoff.py       # 小闭环的接线：StageMiddle（换段时 done_hold 改回 10、重设随机流）、ChainLog、run_chain
│   │   ├── handoff_stats.py # 小闭环的逐位比较、机制计数、整簇重抽与符号翻转、报表（只用 numpy）
│   │   ├── handoff_extra.py # 小闭环在基线批之后补的报表和核对，只作诊断：失败分类、移位没到位、同一时点几何；同一步交接、噪声诊断前缀、起点（只用 numpy）
│   │   ├── jam_stats.py     # 移位卡住的诊断：清单、肘部几何 q₄*、接触归类、逐位核对、时序与末段、预测与报表（只用 numpy）
│   │   ├── handoff_synth.py # 小闭环的合成核对：python -m cerebel.evaluation.handoff_synth --n 24000 --jobs 24
│   │   ├── batch.py         # 2026-12-26 之后的二代新入口共用的跑批：核提交、分进程、续跑、写完才改名、载入登记的模型
│   │   ├── memory_design.py # 教一次，留得住：写死的数、三关的清单（设计见 gen2/skill_memory.md）
│   │   ├── memory_expect.py # 从明说脚本的逐步记录独立推算该跳过哪件、第几步停、为什么停；不导入执行器
│   │   ├── memory_run.py    # 一个回合的接线：明说脚本（run_episode）、照记忆做（执行器 + 口令），逐步记录 MemoryLog
│   │   ├── memory_stats.py  # 做对的三条、整簇重抽、逐位比较、预测（只用 numpy）
│   │   ├── memory_synth.py  # 第一关的合成检查：python -m cerebel.evaluation.memory_synth
│   │   ├── redirect_design.py # 提起碗后换去向：写死的数、B0 / B1 / B2 的清单（设计见 gen2/redirect.md）
│   │   ├── redirect.py      # RedirectMiddle（触发、手写保持、换句，不改 Cerebel）、逐步记录 RedirectLog、run_redirect
│   │   ├── redirect_stats.py # 离线的触发、到达 / 接续 / 放稳、保持判据、正式批统计、记录自洽（只用 numpy）
│   │   ├── redirect_report.py # 正式批的报表：逐回合诊断、逐格、成对、分层、预测判定（只用 numpy）
│   │   ├── redirect_synth.py # 合成的边界例子和接线核对、报表的手算例子、假批次：python -m cerebel.evaluation.redirect_synth
│   │   ├── pickwait_design.py # 拿起、停住、等我说放哪儿：写死的数、各批清单（设计见 gen2/pick_wait.md）
│   │   ├── pickwait.py      # 一个回合的接线：明说（HoldMiddle）、照卡片（SlotMiddle），逐步记录 PickLog、run_pickwait
│   │   ├── pickwait_flow.py # 现在采用的流程配置 FLOW：放完先抬手的范围和数；新入口用 run_pickwait(..., **FLOW)
│   │   ├── pickwait_stats.py # 离线重算触发、三个窗口、停点，停住的命令，到达 / 接续 / 在位 / 整串，逐位比较（只用 numpy，不导入中间层）
│   │   ├── pickwait_report.py # 主数、三个差值、门槛、预测、各张表（只用 numpy）
│   │   ├── pickwait_synth.py # 第一关的合成检查、假批次：python -m cerebel.evaluation.pickwait_synth
│   │   ├── cap_design.py    # 移位时给“保持朝向”的力气封顶：写死的数、各批清单（设计见 gen2/reposition_cap.md）
│   │   ├── cap.py           # 移位器的子类 CapRepositioner（封顶 3 度 / 松开）、一条链的接线 run_chain、轻的手臂记录 LightArm、末步力矩拆分
│   │   ├── cap_stats.py     # 从 State 重算移位每一步、逐位比较、选谁、两条判据、报表（只用 numpy，不导入移位器）
│   │   ├── cap_synth.py     # 合成检查、假批次：python -m cerebel.evaluation.cap_synth
│   │   ├── retreat_design.py # 放完先抬手，再移位：写死的数、各批清单（设计见 gen2/retreat.md）
│   │   ├── retreat.py       # 中间层的子类 RetreatMiddle（退开 / 多等）、逐步记录 RetreatLog、run_retreat、离线算手指离碗沿多高 Clearance
│   │   ├── retreat_stats.py # 从 State 重算插的步和移位、逐位比较、每个回合一行、配对差、两条判据、预测（只用 numpy，不导入中间层）
│   │   ├── retreat_report.py # 各张表和按设计怎么读（只用 numpy）
│   │   ├── retreat_synth.py # 合成检查、假批次：python -m cerebel.evaluation.retreat_synth
│   │   ├── adopt_design.py  # 把“放完先抬手”写进流程：与哪些旧记录比，105 回合的清单
│   │   ├── adopt_stats.py   # 新旧记录从头到尾逐位比；打开抬手的记录换成 E 的列名，好离线重算（只用 numpy）
│   │   ├── adopt_synth.py   # 合成检查，对照改之前的代码和 E 的中间层：python -m cerebel.evaluation.adopt_synth
│   │   ├── edge_synth.py    # 两处边角的合成检查：没退开以后锁住；旧任务的“停满了”不算新任务的进度。同样的检查也用在改之前的代码上：python -m cerebel.evaluation.edge_synth
│   │   ├── refuse_synth.py  # 听不懂、不能做的话，不动手上的活：两个执行器的合成检查，同一份也用在改之前的代码上：python -m cerebel.evaluation.refuse_synth（设计见 gen2/pause.md 第 12 节）
│   │   ├── pause_design.py  # 随时停、随时续的主实验：写死的数、四支、停点的公式、各批清单（设计见 gen2/pause.md 第 1～10 节）
│   │   ├── pause_table.json # 停点的随机表，11 × 100，等于 default_rng(20270101).random((11, 100))
│   │   ├── pause.py         # 中间层的子类 PauseMiddle（停、停后接着做、停后重算、不停只重算）、逐步记录 PauseLog、run_pause
│   │   ├── pause_stats.py   # 记录的自洽、四支互相核对、停住的命令从 State 重算、每个回合一行、配对差、判据、预测（只用 numpy，不导入中间层）
│   │   ├── pause_report.py  # 各张表和按设计怎么读（只用 numpy）
│   │   ├── pause_synth.py   # 合成检查、假批次：python -m cerebel.evaluation.pause_synth
│   │   ├── stopgo_design.py # 停、继续、换、取消 · 核对清单：「教一次」25、套了不喊停 30、F 的停后重算 110、真仿真里换 30（设计见 gen2/stop_go.md）
│   │   ├── stopgo_stats.py  # 新旧记录逐位比，和故意改坏一处；照规矩另推每一步手的状态；逐条核一个"换"的回合（只用 numpy）
│   │   ├── stopgo.py        # 接线：run_pickwait、run_pause 外面套上 Pausable，照抄那两个函数，不改它们
│   │   ├── stopgo_synth.py  # 合成检查：四种执行器每一步都停一次，手的四种状态，撞上谁先谁后，每种规矩故意弄错一次：python -m cerebel.evaluation.stopgo_synth
│   │   ├── stopgo_fix_synth.py # 补一、补二的合成检查：重复取消、放到哪儿、整句撞上地方名、会做的清单、手的状态（逐格和随机）、别的线程、连说两次换，每条规矩故意弄错一次
│   │   ├── stopgo_b_design.py # 停、继续、换、取消 · 乙：上限、种子、停点、分母、各批清单（设计见 gen2/stop_go.md 第 9～16 节）
│   │   ├── stopgo_b_table.json # 乙的停点随机表：基本指令 11 × 100、整串 3 × 100
│   │   ├── stopgo_b.py      # 乙的接线：只数没停的步的脚本上层 LiveClock、整串 run_chain
│   │   ├── stopgo_b_stats.py # 乙的核对（整串照剧情一步步另推）、配对差、判据、预测、报表（只用 numpy，不导入中间层）
│   │   ├── stopgo_b_synth.py # 乙的合成检查、假记录，每条规矩故意弄错一次：python -m cerebel.evaluation.stopgo_b_synth
│   │   ├── entry_flow.py    # 新入口用的配置 ENTRY：放完一律退开、没停的时候也看手里有什么，两个开关都开；现在采用的 pickwait_flow.FLOW 不动（设计见 gen2/new_entry.md）
│   │   ├── entry_design.py  # 新入口 · 甲：种子、下一句的次序、判据的线、各批清单，认得更多句的编号表 WIDE
│   │   ├── entry.py         # 新入口 · 甲的接线：脚本上层 NextClock，两支同一条接线只差两个开关（run_next）；新配置接开炉子（run_same）
│   │   ├── entry_stats.py   # 新入口 · 甲的核对（每个回合照剧情一步步另推，两支互相比）、数法、判据、预测、报表（只用 numpy，不导入中间层）
│   │   ├── entry_synth.py   # 新入口 · 甲的合成检查、假记录，每条规矩故意弄错一次：python -m cerebel.evaluation.entry_synth
│   │   ├── entry_rig.py     # 新入口的装配：拿起停住的执行器 + 卡片 + 停继续换取消 + 两条规矩，启动时查；词表；走一轮 drive。以后的新入口都用它
│   │   ├── entry_b_design.py # 新入口 · 乙：重放 135 个、插话 30 个的清单，从旧记录推时刻表
│   │   ├── entry_b.py       # 新入口 · 乙：同一张时刻表走新入口的装配和传话
│   │   ├── entry_b_script.py # 新入口 · 乙：真的打字走一遍的剧本，和照着剧本打字的人
│   │   ├── entry_b_stats.py # 新入口 · 乙：重放、插话逐位比，打字那一遍、真的按 Ctrl+C 那三次怎么核（只用 numpy，不导入中间层）
│   │   ├── entry_b_synth.py # 新入口 · 乙的合成检查、假批次，每条规矩故意弄错一次：python -m cerebel.evaluation.entry_b_synth
│   │   ├── entry_b_quit.py  # 新入口 · 乙：按 Ctrl+C 怎么退的合成检查，一步里每一处都能按、能说；真信号的几样单独开进程、限时；由 entry_b_synth 叫
│   │   ├── feel_design.py   # 继续时把手感还回去（I）：种子、停点的随机表（feel_table.json）、各批清单、判据的线
│   │   ├── feel.py          # I 的接线：Pausable 的实验用子类 GiveBack（继续以后第一口喂停以前的手、现在的物体），默认关，没有别处用；策略外面只记东西的一层壳
│   │   ├── feel_replay.py   # I：从逐步记录另拼每次该喂的五样，和真喂的逐位比；E 的第一口离线重算
│   │   ├── feel_stats.py    # I 的核对、数法、判据、预测、报表（只用 numpy，不导入中间层）
│   │   ├── feel_synth.py    # I 的合成检查、假记录，每条规矩故意弄错一次：python -m cerebel.evaluation.feel_synth
│   │   ├── align_design.py  # 对准（J）：两个老地方、种子、挪动方向的表（align_table.json）、三种场景 × 三种做法的清单、判据的线（设计见 gen2/align.md）
│   │   ├── align.py         # J 的接线：Pausable 的实验用子类 Align（停两次、把手平移过去、喂的还是老样子），默认照现在走，没有别处用；摆场景的外壳 Placed；策略外面只记东西的一层壳
│   │   ├── align_replay.py  # J：从逐步记录另拼每次该喂的五样，和真喂的逐位比；老地方从 48 条示教另算
│   │   ├── align_stats.py   # J 的核对（停在哪几步、每次挪手的账都照设计从记录另推；起点照登记的 j 和 j 的补充各核一遍；每条核了多少都数）、几个 G、数法、判据、预测、报表（只用 numpy，不导入中间层）
│   │   ├── align_synth.py   # J 的合成检查、假世界、假记录，起点规则的完整例子，每条规矩故意弄错一次：python -m cerebel.evaluation.align_synth
│   │   ├── blur_design.py   # 看偏（K）：偏的方向的表（blur_table.json）、三种场景 × 哪些看偏 × 几毫米的清单，都是跑批这边用的（设计见 gen2/blur.md）
│   │   ├── blur.py          # K 的接线：J 的 Align 的实验用子类 Blur，量偏差、拼给模型都改用看偏的一份，没有别处用
│   │   ├── blur_stats.py    # K 的核对（清单从设计原文里读，偏多少照公式重新生成，该停在哪、该挪多少照设计另推）、七项判据、手偏的比例、预测、报表（只用 numpy，不导入中间层）
│   │   ├── blur_synth.py    # K 的合成检查、假记录，跑的时候弄错、记录被改了各试一遍：python -m cerebel.evaluation.blur_synth
│   │   ├── coast_design.py  # 顺着停（L）：滑、锁的几条线，各批清单（照旧记录的 plan.json），旧记录的封存清单，都是跑批这边用的（设计见 gen2/coast.md）；coast_ids.json 是登记时写死的 735 个、50 个停点
│   │   ├── coast.py         # L 的接线：只管“滑、锁”的部件 Coast，套在 Pausable（甲）、K 的 Blur（乙）外面，关着和原来的逐位相同，没有别处用
│   │   ├── coast_stats.py   # L 的核对（清单从设计原文和旧记录推，滑几步、锁在哪、发什么命令照记录另推）、四条判据、预测、报表（只用 numpy，不导入中间层）
│   │   ├── coast_synth.py   # L 的合成检查：手有惯性的假世界，跑的时候弄错、记录被改了、数法错了各试一遍：python -m cerebel.evaluation.coast_synth
│   │   ├── rejoin_design.py # 接回去（M）：各批清单（照 L 的 plan.json），旧记录的封存清单，都是跑批这边用的（设计见 gen2/rejoin.md）；rejoin_ids.json 是登记时写死的 192 个放手、171 个合爪
│   │   ├── rejoin.py        # M 的接线：L 的 CoastPause 的实验用子类 Rejoin，继续以后第一次采样喂停点那两帧，别的一样不改；关着就是 L 的，逐位相同，没有别处用
│   │   ├── rejoin_stats.py  # M 的核对（第一口喂的、发的，真的历史，都从记录另推）、两头当最差的区间、三关、预测、报表（只用 numpy，不导入中间层）
│   │   ├── rejoin_synth.py  # M 的合成检查：停着的时候什么都在慢慢变的假世界，跑的时候弄错、记录被改了、数法错了各试一遍：python -m cerebel.evaluation.rejoin_synth
│   │   ├── walk_design.py   # 边走边对（N）：每步多发多少、账怎么记的几个数，挪的方向的表（walk_table.json，每格 400 个），四批清单，旧记录的封存清单，都是跑批这边用的（设计见 gen2/walk.md）
│   │   ├── walk.py          # N 的接线：Pausable 的实验用子类 Walk，不停，每步在策略的命令上多加一点，喂给模型的手减掉账；关着就是原来的，逐位相同，没有别处用
│   │   ├── walk_stats.py    # N 的核对（清单从设计原文读，每一列照登记的次序重算，喂的五样另拼）、事件和接触的数法、四条判据（精确分数）、预测、报表（只用 numpy，不导入中间层）
│   │   ├── walk_synth.py    # N 的合成检查：手的脾气差一点、会碰着东西的假世界，把接线的源码改一处再跑、记录被改了、数法错了各试一遍：python -m cerebel.evaluation.walk_synth
│   │   ├── again_design.py  # 半路又挪（P）：多近就不再量、动多少才算动、分几步滑完，四批清单，旧记录的三份封存清单，都是跑批这边用的（设计见 gen2/again.md）
│   │   ├── again.py         # P 的接线：N 的 Walk 的实验用子类 Follow，每一步重新量；Slide 包在场景外面，半路把一样东西滑开 5 厘米，另记控制器用的那个点；没有别处用
│   │   ├── again_stats.py   # P 的核对（清单从设计原文读，账、门、认、滑哪几步都从记录另推，和 N 的原位逐位比到分开为止）、数法、五条判据（精确分数）、预测、报表（只用 numpy，不导入中间层）
│   │   ├── again_synth.py   # P 的合成检查：能滑、手会被挡住的假世界，边上的情形照剧本手算，把接线的源码改一处再跑、记录被改了、数法错了各试一遍：python -m cerebel.evaluation.again_synth
│   │   ├── late_design.py   # 看得晚、看得抖（Q）：几支各晚几步、抖几毫米、推不推，抖的种子，拿着的两条线，三批清单，旧记录的四份封存清单，都是跑批这边用的（设计见 gen2/late.md）
│   │   ├── late.py          # Q 的接线：P 的 Follow 的实验用子类 Late，环境给的状态先换成看到的再交给它，手里拿着的可以随手推；Watch 包在最外面，照真的场景每一步另读一次成立没有；没有别处用
│   │   ├── late_stats.py    # Q 的核对（清单从设计原文读，看到的、账、门、认、拿着、推到哪儿都另推，和准的逐位比到分开为止）、数法、主判三条、高档三关、第五条（精确分数）、预测、报表（只用 numpy，不导入中间层）
│   │   ├── late_synth.py    # Q 的合成检查：边上的情形照剧本手算，抖也由剧本给；把接线的源码改一处再跑、记录被改了、数法错了各试一遍：python -m cerebel.evaluation.late_synth
│   │   ├── follow_flow.py   # 新入口开着“边走边对，每一步重新量”（R）时用的表和数、怎么装、装的时候查什么：layer(kit, scene) 交给 entry_rig.assemble 的 layer；默认不装，没有别处用
│   │   ├── inflow_design.py # 接进流程（R）：每一格的剧本、什么时候停和滑、五批清单、旧记录的五份封存清单，都是跑批这边用的（设计见 gen2/in_flow.md）
│   │   ├── inflow.py        # R 的接线：说话的剧本（Script）、滑的那一层（Glide）、看这一步是谁发的（Eye）、多记的几列；甲把新的那层放进 P、gen2_feel、旧入口的接线里
│   │   ├── inflow_stats.py  # R 的核对（清单从设计原文读；照新入口的规矩另写的一台状态机 Story，从状态、整口动作、说的话正着推；账另推）、数法、七条和第六条、预测、报表；不导入中间层，转动用 scipy
│   │   ├── inflow_synth.py  # R 的合成检查：接口照真的来的假世界，旧记录由旧的接线造；边上的情形照手算、随便乱说、源码改一处再跑、记录被改了：python -m cerebel.evaluation.inflow_synth
│   │   ├── leave_flow.py    # 放完先退开（S）四支的数（现在、退开、只松手、抬 6 厘米）、怎么装、装的时候查什么：middle(支) 交给 entry_rig.assemble 的 middle；默认不装，没有别处用
│   │   ├── leave_design.py  # S：每一格的剧本、两批清单、开局平移 0 的是哪几样、封存清单，都是跑批这边用的（设计见 gen2/leave.md）
│   │   ├── leave.py         # S 的接线：只多记东西的中间层（Seen）、多记的几列（LeaveLog）、有一格要等 80 步的剧本；说话、看谁发的、摆场景照 R
│   │   ├── leave_stats.py   # S 的核对（清单、规矩里的数从设计原文和登记读；R 那台状态机的一份拷贝，移位照登记另写）、数法、五条、预测、报表；不导入中间层，转动用 scipy
│   │   ├── leave_synth.py   # S 的合成检查：R 的假世界加抽屉、酒架、够不着；边上的情形和取值时刻照手算，随便乱说，源码改一处再跑，记录被改了：python -m cerebel.evaluation.leave_synth
│   │   ├── elbow_flow.py    # 看一眼肘（T）五支的数（现在、退开、够 8 就走、看一眼、读不到肘）、怎么装、装的时候查什么：middle(支) 交给 entry_rig.assemble 的 middle；默认不装，没有别处用
│   │   ├── elbow_design.py  # T：两批清单、种子、旧记录的封存清单，都是跑批这边用的；格子和剧本照 S（设计见 gen2/elbow.md）
│   │   ├── elbow.py         # T 的接线：会数数的状态（中间层读了那两个数几次）、只多记东西的中间层、多记的几列；剧本、摆场景照 S
│   │   ├── elbow_stats.py   # T 的核对（清单、那一眼的数从设计原文和登记读；S 那台状态机的子类，往上那一段照登记另写）、数法、七条、提议哪一支、岔口表、预测、报表；不导入中间层
│   │   ├── elbow_synth.py   # T 的合成检查：S 的假世界加一条会翻的肘；正好的边、边上的情形、取值时刻都照手算，随便乱说，源码改一处再跑，记录被改了：python -m cerebel.evaluation.elbow_synth
│   │   ├── upper_flow.py    # 上层直接指挥（U）的装配（看一眼默认关，核四样，不对就退回去）、只兜住读肘那一下的 SoftSlack、给上层看的样子 look_of、画面、怎么叫模型（真的、假的、重放、另开线程）、唯一的出口 Outlet、几个进程共用的账 Till（设计见 gen2/upper_direct.md）
│   │   ├── upper_plan.py    # U：八个目标、四种说法、八种插话、各段的清单和分组，都是跑批这边用的
│   │   ├── upper_run.py     # U 跑一局：照剧本的 Reader、上层指挥的 Played 和剧本里的人 Person、收尾；老的那支照 chat_upper.py 装；多记的几列、分段记时
│   │   ├── upper_stats.py   # U 的核对（清单从设计原文和登记读；T 那台状态机往上接停、继续、换、取消、传话和上层那一层）、喊得住、插话算不算应对、五条、停点、提议、每一关、预测、报表；不导入中间层、上层
│   │   ├── upper_synth.py   # U 的合成检查：随便乱说、对准了撞、重来和退出、真线程慢服务器、请求体、账、手算例，源码改一处再跑：python -m cerebel.evaluation.upper_synth
│   │   ├── upper_fix_plan.py # 补停、继续、取消（U 补）写死的清单：870 局重放、16 次问话、A、B、C 的起点和候补（设计见 gen2/upper_fix.md）
│   │   ├── upper_fix_synth.py # U 补在假世界里撞的五组、丁组 31 条、真线程 6 种、故意弄错 18 种
│   │   ├── upper_fix_rules.py # U 补查规矩的那份：只看记录和先后，不导入 director，也不导入 upper_stats
│   │   ├── upper_fix_run.py  # U 补跑一局：重放、存整份请求、照登记的时候说话
│   │   ├── upper_fix_stats.py # U 补的核对、判据三到五怎么数、补哪几局
│   │   └── d5.py            # 示教生成 v2 · E1 的判定与汇总（只用 numpy）：D5 四级判定、原位非劣的配对聚类自助法（分数精确）、S_irr 汇总、两个 2×2、暂停扩量规则的表、扇区与 d_sup
│   └── envs/
│       ├── libero/          # LIBERO-Goal 环境：Scene 协议的实现；唯一 import LIBERO / robosuite / MuJoCo 的地方（按需载入）
│       │   ├── scene.py     # LiberoGoalScene（reset / step / state / render / check、state_spec / control_spec、horizon）、read_state、逐步摘要 CEREBEL_TRACE
│       │   ├── specs.py     # 物体 / 标记点 / 设施关节的名字与顺序、任务 3 的切分常量、11 条原子指令的完成谓词（instruction_specs）
│       │   ├── fixtures.py  # 设施摆放：从示教的 model_file 读出、放回
│       │   ├── slack.py     # 手臂离伸直还差多少（肘的余量），由机器人这边报：包在场景外面，状态多两个键；只有 T 用，默认不装；不载入 LIBERO
│       │   ├── physics.py   # LIBERO / MuJoCo 专用离线工具的入口（scene.physics）：提取、增强、接触统计用
│       │   ├── probes.py    # 评估方的只读记录：机械臂–设施接触、把手、目标抽屉、路线几何、抓取判断
│       │   ├── steplog.py   # 逐步记录器（默认关，eval_libero.py --record_steps）：State、三层命令、接触掩码、判谓词那一刻的几何，每回合一个 npz
│       │   ├── armlog.py    # 手臂的子步记录器（移位卡住的诊断用）：关节、控制器目标、裁剪前后的力矩、限位的约束行、机器人的全部接触（只读）
│       │   └── substeps.py  # 子步接触记录器（默认关）：每个策略步 25 个子步上的接触对、穿透深度、TCP 与物体位姿（只读 sim.data）
│       └── render.py        # VideoRecorder：经 Scene.render 录视频，多相机拼接，叠加文字（指令、步数、谓词等）
├── scripts/
│   ├── extract_states.py    # 回放原始示教（先按 model_file 恢复设施摆放），提取物体/设施/本体状态
│   ├── verify_extraction.py # 用独立来源验证提取结果：与旧数据对照、标记点与 XML 直接计算的位置对照、末端与原记录对照
│   ├── verify_eef_targets.py    # 核对末端目标标签：逐步与 robosuite 控制器自己的 set_goal 比较（全部示教）
│   ├── compute_split_points.py  # 用上层抽屉 open 谓词算任务 3 切分点，写入 split_frame 属性
│   ├── check_libero_scene.py    # 检查 LiberoGoalScene：状态一致性、目标谓词、切分点对照
│   ├── encode_instructions.py   # 预计算 CLIP 指令编码 + 同义改写 + 元素名字编码 → instruction_embeddings.pt
│   ├── render_demo.py       # 回放示教并录视频，叠加指令、抽屉拉开量、谓词状态（切分点优先用 split_frame）
│   ├── analyze_states.py    # 数据统计（回合长度、物体位移、倾斜角、设施关节）
│   ├── train_libero.py      # LIBERO-Goal 训练（token 接口；按指令统计验证 loss；不做环境评估）；--mix C1…C6 开启 G3b 的新采样路径（不给时旧路径逐位不变）
│   ├── eval_libero.py       # 在 LIBERO 环境中逐条指令评估 checkpoint：成功率、平均步数、11×11 混淆矩阵、视频、JSON；补录用的 --episode_list、--extend、--record_steps（默认关，二代 V2.1）
│   ├── gen2_record.py       # 二代 V2.1 补录：作业清单、并发运行、完整性与试跑核对、开发半边的标签
│   ├── gen2_confirm.py      # 二代 V2.1 放稳确认：开发半边复现与演练（rehearse）；打开测试半边的唯一入口（open，核对判据文件后只能跑一次）
│   ├── gen2_handoff.py      # 二代小闭环：run / verify check、baseline、formal；正式批和噪声诊断默认拒绝运行
│   ├── gen2_jam.py          # 移位卡住的诊断：list / recorder（核记录器）/ run（原样重现 53 个回合）/ verify（先核再出表）
│   ├── gen2_memory.py       # 教一次，留得住：gate1 / run、verify script / teach / run old / expect / run、verify memory
│   ├── gen2_redirect.py     # 提起碗后换去向：map / run、verify b0 / run、verify b1 / run、verify b2；正式批 b2 默认拒绝运行，要加批准参数
│   ├── gen2_pickwait.py     # 拿起、停住、等我说放哪儿：text / gate1 / teach / run、verify b2、memory、wait、card；前一步没过就拒绝
│   ├── gen2_cap.py          # 移位封顶：synth / run、verify same、probe、first、formal；前一步没过、首批没选出来、换了提交都拒绝
│   ├── gen2_retreat.py      # 放完先抬手：synth / run、verify old、main；前一步没过、之后改过代码都拒绝
│   ├── gen2_adopt.py        # 把“放完先抬手”写进流程的核对：synth / teach / run / verify；有一条不过就停；--out 换输出目录，改过中间层以后重做同一套核对用
│   ├── gen2_refuse.py       # 听不懂的话不动手上的活：synth / run、verify memory（「教一次」抽过的 25 回合，与旧记录逐位比）；流程那 105 回合用 gen2_adopt.py --out
│   ├── gen2_pause.py        # 随时停、随时续的主实验：synth / run、verify old / run a / stops / run bcd / verify main；前一步没过、之后改过代码、四支不在同一个提交上都拒绝
│   ├── gen2_stopgo.py       # 停、继续、换、取消 · 甲、补一、补二的核对：synth / verify flow / run、verify memory、wrap、same、swap / twin 和以前那次逐位比，--out 换输出目录；只核对不对，不报成功率；没有乙的入口
│   ├── gen2_stopgo_b.py     # 停、继续、换、取消 · 乙：synth / run a → alive basic → run cd → run flow → alive chain → run flow_c → run drop → verify；核对没全过不出表
│   ├── gen2_stopgo_b_recount.py # 乙：另写的一份重算，不导入 cerebel，从原始记录重算报表里的每一个数
│   ├── gen2_entry.py        # 新入口 · 甲：synth / run same → verify same → run top、side → verify main；核对没全过不出表
│   ├── gen2_entry_recount.py # 新入口 · 甲：另写的一份重算，不导入 cerebel，从原始记录重算报表里的每一个数
│   ├── chat_entry.py        # 新入口：在终端打字，手在动的时候也能说停、取消；不联网，不调用大模型（用法见 runtime.md）
│   ├── chat_model.py        # 平时用的入口，用平常的话指挥：上层模型听懂了一句句指挥新的中间层，手在动的时候也能说；联网叫模型，每发一次记在 runs/interactive/till，两条停线用 --calls、--usd 改，停住了查清以后用 --lift 放开；看一眼肘默认开着，--no_look 关掉；--fake 不联网（用法见 runtime.md）
│   ├── gen2_entry_b.py      # 新入口 · 乙：synth / run replay、cut → typed（另开 chat_entry.py 喂字）→ strike（真的给它发 Ctrl+C）→ verify；核对没全过不出表
│   ├── gen2_entry_b_recount.py # 新入口 · 乙：另写的一份重算，不导入 cerebel
│   ├── gen2_feel.py         # 继续时把手感还回去（I）：synth / run old、a → alive → run cde、zero → replay → verify；核对没全过不出表
│   ├── gen2_feel_recount.py # I：另写的一份重算，不导入 cerebel
│   ├── gen2_align.py        # 对准（J）：synth / run old、here、moved → verify；核对没全过不出表
│   ├── gen2_align_recount.py # J：另写的一份重算（报表的数、逐局的步号、逐对的共同步），不导入 cerebel
│   ├── gen2_blur.py         # 看偏（K）：synth / run zero、here、moved → verify；偏 0 的和 J 有一个数不同就停，核对没全过不出表
│   ├── gen2_blur_recount.py # K：另写的一份重算（报表的数、逐局的步号和想挪多少），不导入 cerebel
│   ├── gen2_coast.py        # 顺着停（L）：synth / run off、one、two → verify one、all；关着的和旧记录有一个数不同就停，甲没过不跑乙
│   ├── gen2_coast_recount.py # L：另写的一份重算（报表的数、逐局的步号、走多远、放在哪），不导入 cerebel
│   ├── gen2_rejoin.py       # 接回去（M）：synth / run off、one → verify；不换第一口的和 L 有一个数不同就停，核对没全过不出表
│   ├── gen2_rejoin_recount.py # M：另写的一份重算（报表的数、五支逐局放在哪、短多少、为什么用不上），不导入 cerebel
│   ├── gen2_walk.py         # 边走边对（N）：synth / run off、again、align、walk → replay → verify；关着的、对准重跑的和旧记录有一个数不同就停，核对没全过不出表；replay 把控制器目标粗查过了线的几局照记录的命令回放（补充）
│   ├── gen2_walk_recount.py # N：另写的一份重算（报表的数、逐局的步号、账、碰着什么、每一对的 G），不导入 cerebel
│   ├── gen2_again.py        # 半路又挪（P）：synth / run plain、still、main、late → verify；不滑的两批逐局核过、和 N 有一个数不同就停，核对没全过不出表
│   ├── gen2_again_recount.py # P：另写的一份重算（报表的数、逐局的步号、门、滑了几段、还差多少、碰着什么，N、J 的旧记录也数），不导入 cerebel
│   ├── gen2_late.py         # 看得晚、看得抖（Q）：synth / run zero、low、rest → verify；零误差的一批和 P 有一个数不同就停，核对没全过不出表
│   ├── gen2_late_recount.py # Q：另写的一份重算（报表的数、逐局的账、门、认、响应、推的、碰着什么，准和外面的参照也数），转动自己写，不导入 cerebel
│   ├── gen2_inflow.py       # 接进流程（R）：synth / run off、single、apart、calm、moved → verify；甲三批和旧记录有一个数不同就停，核对没全过不出表
│   ├── gen2_inflow_recount.py # R：另写的一份重算（报表的数、逐局的每一项，停住和移位的命令），转动自己写，不导入 cerebel
│   ├── gen2_leave.py        # 放完先退开（S）：synth / run check、main → verify；甲和 R 的旧记录有一个数不同就停，核对没全过不出表
│   ├── gen2_leave_recount.py # S：另写的一份重算，每一段移位从状态自己推，转动自己写，不导入 cerebel
│   ├── gen2_elbow.py        # 看一眼肘（T）：synth / run check、main → verify；甲和 S 的旧记录有一个数不同就停，核对没全过不出表；另出一份岔口表 forks.json
│   ├── gen2_elbow_recount.py # T：另写的一份重算，那一眼、每一段移位、岔口表都从状态自己推，不导入 cerebel
│   ├── gen2_upper.py        # 上层直接指挥（U）：synth / speed / run（一段一段）/ probe / gate 1、2、3 / verify / till；分三关花钱，哪一关没过就停，核对没全过不出表
│   ├── gen2_upper_recount.py # U：另写的一份重算（逐局的每一项、报表的数、停住的命令、账），不导入 cerebel
│   ├── gen2_upper_fix.py    # 补停、继续、取消（U 补）：seal / pace / yi / replay / check / dry / probe / ding / dee / report / till；小补的 again / same / threads，照平时的入口走一遍 entry，平时那本账 ledger；前一步没过不往下
│   ├── calibrate_stall.py   # 在 550 段示教上校准停滞检测（W × D 网格的误报段数）
│   ├── run_upper.py         # 大模型上层接入：上层看画面、收事件、从技能库里选指令，中间层执行；场景、起点、种子、中间层设置与 run_chain 相同
│   ├── chat_upper.py        # 交互模式：终端里输入自然语言目标，上层（GPT）指挥中间层执行；场景状态在目标之间保留，实时窗口，/reset /state；记录在 runs/interactive/；调大了 1000 步上限，只用于演示
│   ├── run_chain.py         # 任务链评估：写死的上层给出两条指令（任务 3、C1~C4），中间层依次执行；stalled 处理、前置条件监控、起始区域移位、done 消抖、诊断用观测变换（关节 / 物体）、逐回合对照；评估方逐步记录末端轨迹、机械臂–设施接触、设施关节与物体位姿
│   ├── route_metrics.py     # 路线统计（只读）：示教与链式评估第一次碰柜子的步数、贴近柜面时的高度与偏航；多个模型的 C3 汇总表；接触与几何的计算在 envs/libero/probes.py
│   ├── sensitivity_objects.py  # 敏感性分析（只做前向）："打开中层抽屉"的示教观测里只改一个无关物体，预测动作变多少
│   ├── c3_world.py          # C3 第二步逐回合分析（只读，需要 run_chain 的 world 记录）：按酒瓶实际高度分组、失败分类（实现在 evaluation.failures）
│   ├── traj_classify.py     # C3 第二步轨迹归类（只读，GPU 子序列 DTW）：回放里有没有一段像某条训练指令的示教；验证 V1~V4、敏感性
│   ├── compute_start_regions.py  # 每条指令的起始区域（训练片段第一帧的末端位置与朝向）→ start_regions.json
│   ├── augment_fixtures.py  # A′ 反事实增强：只改示教里没动过的设施关节，逐帧设状态重读，检查接触与目标谓词
│   ├── augment_objects.py   # 物体状态增强：只改片段里没被移动过的一个物体（投放 / 其他技能终态 + 物理放稳），逐帧检查接触、支撑与目标谓词
│   ├── augment_object_states.py  # 物体增强的第一版（开环重放原动作，输出 LIBERO 格式），只作参考；流水线用 augment_objects.py（开环重放会累积误差）
│   ├── filter_object_variants.py  # 从物体变体文件里删掉一类变体（留一法），其余原样复制并逐个核对
│   ├── train_pusht.py       # Push-T 训练（warm-up + 余弦学习率、EMA、梯度裁剪、可选环境评估；Push-T 遗留）
│   ├── demogen.py           # 示教生成 v2 的各阶段（p1 / p3 / p2 / p25 / p26 / p26b / p26c / p4 / p4b / g1 / g2a / g2b / g0c / g2d / g2f / g2o / g3a / g3b / t / e / e0）→ runs/demogen/<阶段>/（g2a → g2_audit/，g2b → g2_bowl/，g0c → g2_proxy/，g2d → g2_dual/，g2f → g2_fix/，g2o → g2_obj/，g3a → g3a/，g3b → g3b/，t → t/：T 正式训练的 18 个运行目录、逐轮核对、验收与报告，断电恢复的记录在 t/recovery/；
│   │                        #   e：E1 的作业清单 → e1/plan.json（--outdir 写新版清单，如 e1_v2/），评估队列 run / check / repair（--dir 作业目录），
│   │                        #   analyze（E1 的齐全与对齐核对、D5、G_rel 诊断与报告 → <目录>/analysis/）；e0 → e0/：用旧模型验证评估管线）
│   ├── eval_ckpt.py         # 用更多回合单独评估 Push-T checkpoint（从同目录导入 train_pusht，脚本之间仅剩的一处导入；Push-T 遗留）
│   └── refactor/            # 结构重构的核对工具（见"重构核对工具"）：run_golden.sh、check_golden.sh、trace_diff.py、train_smoke.sh、train_trace_diff.py
├── tests/                   # 单元测试：python tests/<文件>.py 或 pytest tests/
│   ├── test_smoke.py                # Transformer 扩散策略（合成数据）+ Push-T 加载器
│   ├── test_scheduler_reference.py  # 新调度器与参考实现对照（调度数组逐位一致 + 三项数学自检）
│   ├── test_libero_token.py         # LIBERO token 接口：置换不变、过拟合、指令向量、划分、噪声、名字、归一化
│   ├── test_libero_eval_obs.py      # 评估路径的观测与数据集样本逐位相同（逐帧回放验证集，需要 LIBERO 环境）
│   ├── test_augment_fixtures.py     # A′ 增强：不改时逐位相同、XML 独立核对、完整重读、三种拒绝、旋钮变体接收
│   ├── test_augment_objects.py      # 物体增强：不换时逐位相同、S2 换算与 XML 核对、完整重读、五种拒绝、变体读取与合并
│   ├── test_layering.py             # 分层：核心模块不载入 LIBERO / 训练数据 / ROS（每个模块在新进程里单独导入）
│   ├── test_protocols.py            # LiberoGoalScene 满足 Scene 协议：规格、state() 只读、render 与旧写法逐像素相同、horizon
│   ├── test_control.py              # 控制适配层：透传逐位不变、末端增量换算、尺度 / 夹爪换算、超出范围只统计、频率不同报错、目标位姿换算
│   ├── test_actions.py              # 动作表示：与 robosuite 约定的公式、旋转全零沿用上一步、基座系的一般齐次变换、10 维标签
│   ├── test_provenance.py           # 来源信息：干净 / 未暂存 / 已暂存 / 未跟踪 / 不是仓库，diff 原文能反向应用；load_policy 兼容新旧 checkpoint；数据文件哈希、划分清单
│   ├── test_follow.py               # 位置扰动下的指标：G / S / E 的计算、无关物体、保持率、McNemar 与符号翻转、配对聚类自助法、确定性检查；
│   │                                #   按表示分流与合成反例（漏配、重号、零分母、未闭合、方向不一致）
│   ├── test_d5.py                   # E1 的判定与汇总：R_paired 与非劣的边界、严格下界、四级判定的优先次序、共用重抽、S_irr 缺格、2×2、暂停规则、扇区
│   ├── test_substeps.py             # 按控制模式保持（scene.hold）、子步记录器：开关不改变轨迹、记录的步号与类别（需要 LIBERO）
│   ├── test_handoff.py              # 小闭环：规则乙在线写法的隔离、换段后 done_hold 是 10、随机流、第 300 步、统计与报表、入口的拒绝（合成数据）
│   ├── test_handoff_extra.py        # 小闭环补的报表和核对：每一类、每条核对，包括故意改坏一处（合成数据）
│   ├── test_handoff_scene.py        # 小闭环在真场景上的接线：移位、逐步记录自洽、开关记录器与重跑逐位相同（需要 LIBERO）
│   ├── test_jam.py                  # 移位卡住的诊断：几何、归类、每条核对（故意改坏一处）、时序与末段、预测、限位行（合成记录与单关节小模型）
│   ├── test_skill_memory.py         # 教一次，留得住：设计原文不变、第一关、独立推算的边界、逐位比较（故意弄错一处）、评分、拒绝运行
│   ├── test_redirect.py             # 提起碗后换去向：设计原文不变、清单、合成边界例子、自洽和前缀核对（故意弄错一处）、正式批拒绝、报表在假批次上走完和该停就停
│   ├── test_pickwait.py             # 拿起、停住、等我说放哪儿：设计原文不变、第一关、念出来与设计相同、评分和门槛的边界、自洽和比较（故意弄错一处）、报表在假批次上走完和该停就停
│   ├── test_cap.py                  # 移位封顶：设计原文不变、清单、合成检查、核对（故意弄错一处）、预测的边界、正式批报表在假批次上走完和该停就停、拒绝运行
│   ├── test_retreat.py              # 放完先抬手：设计原文不变、清单、合成检查、核对（故意弄错一处）、丢在移位和判据的边界、报表在假批次上走完和该停就停、拒绝运行
│   ├── test_adopt.py                # 把“放完先抬手”写进流程：清单、默认关、合成检查、逐位比较（故意弄错一处）、核对在假批次上走完和该停就停、拒绝运行
│   ├── test_edge.py                 # 「拿起、停住」的两处边角：合成检查、改之前的代码都查得出、锁住的核对（故意弄错一处）、关着时不会锁
│   ├── test_refuse.py               # 听不懂的话不动手上的活：设计原文不变、合成检查、“每一项都不变”漏不掉、25 回合的比法（故意弄错一处）、拒绝运行
│   ├── test_pause.py                # 随时停、随时续的主实验：随机表、清单、停点、合成检查（故意弄错一处）、与旧记录的核对、报表在假批次上走完和该停就停、拒绝运行、预测的边界
│   ├── test_stopgo.py               # 停、继续、换、取消 · 甲、补一、补二：设计原文不变、两份合成检查（含故意弄错）、每一步都试到了、清单、逐位比查得出每一种不同、拒绝运行、没有装进别处
│   ├── test_stopgo_b.py             # 停、继续、换、取消 · 乙：清单、合成检查、假批次从头走完、弄错一处就停、次序不对就拒绝、重算脚本不导入 cerebel
│   ├── test_entry.py                # 新入口 · 甲：设计原文不变、清单、两个开关默认关、合成检查、假批次从头走完、弄错一处就停、次序不对就拒绝
│   ├── test_entry_b.py              # 新入口 · 乙：补充原文不变、清单、剧本、合成检查、假批次、弄错一处就停、次序不对就拒绝、谁导入谁
│   ├── test_demogen.py              # 示教生成 v2：窗口长度、偏移轨迹、事件与过渡窗口、P1 统计；真实数据上的 β 与 P3 计数
│   ├── test_mix_sampler.py          # G3b 第 1 关：采样器的合成小例（回退不对称、B 关、丢尾跨 epoch、长度与变体数不等；手写键、闭式期望、Bernstein 模拟）
│   ├── test_config.py               # config.ROOT：默认是项目根目录，CEREBEL_ROOT 可以覆盖
│   └── reference/ddpm_minidp.py     # mini_dp 的 DDPM 调度器，仅作对照，不改
├── test/                    # 探索与验证脚本（不是单元测试）
├── runs/                    # checkpoint 与日志，不进 git
│   ├── pusht/               # Push-T 基线：kp/、img/ 的 checkpoint 与训练/评估日志（见下文"Push-T 基线"）
│   ├── libero/              # LIBERO-Goal 训练（每个实验一个子目录）
│   └── demogen/             # 示教生成 v2 各阶段的报告（p1、p3、……：report.md、results.json）
├── data/                    # 不进 git
│   ├── LIBERO-datasets/libero_goal/*.hdf5   # 原始示教（HuggingFace: yifengzhu-hf/LIBERO-datasets）
│   ├── cerebel/libero_goal_states.hdf5      # extract_states.py 的输出（任务 3 另有 split_frame 属性）
│   ├── cerebel/libero_goal_states_v1_fixed_placement.hdf5  # 旧数据（设施摆放错误，见下文），仅作对照
│   ├── cerebel/instruction_embeddings.pt    # encode_instructions.py 的输出
│   ├── cerebel/start_regions.json           # compute_start_regions.py 的输出（runtime 的起始区域检查与移位用）
│   ├── cerebel/libero_goal_states_aug.hdf5  # augment_fixtures.py 的输出（只有训练集片段的变体）+ 同名 _stats.json
│   ├── cerebel/libero_goal_states_objaug.hdf5  # augment_objects.py 的输出（只有训练集片段的物体变体）+ 同名 _stats.json
│   ├── cerebel/demogen/                     # 示教生成 v2 生成的数据（P4 起）
│   └── pusht/pusht/pusht_cchi_v7_replay.zarr  # Push-T 示教（Diffusion Policy 发布的数据）
└── third_party/             # 官方仓库，仅作参考，不进 git：LIBERO、diffusion_policy（Push-T 环境评估时加入 PYTHONPATH）
```

