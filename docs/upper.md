# 上层规划、交互模式、任务完成裁决

**平时用 `scripts/chat_model.py`（2027-01-01 起）**：用平常的话说，手在动的时候也能改口、喊停。要联网，要 `OPENAI_API_KEY`，一个目标大约 3～4 次、5～7 美分。用法、账、限制见[运行时](runtime.md)里“平时用的入口”。不想联网的用 `chat_entry.py`。本页下面写的 `run_upper.py`、`chat_upper.py` 是老的两个，留着，没有改。

## 上层（大模型）（`cerebel.upper`、`scripts/run_upper.py`）

**设计决定：上层是任务完成的最终裁判（完成标准 B，2026-12-16 定）**
- 上层凭视觉对任务完成与否做最终判断；中间层的 done / timeout（以及 stalled）是对单条技能的自评，供上层参考。
  上层推翻中间层信号的次数与理由作为数据记录（`cerebel.evaluation.metrics.overrides`）。
- 理由：LIBERO 的谓词只是评估用的尺子，真实系统里没有 BDDL，完成只能由上层判断。这与 runtime 的接口约定一致
  （`cerebel.runtime` 的模块说明："中间层只对当前原子指令负责……整个任务是否完成由上层决定"）。
- 评估同时报两个指标：LIBERO 谓词成功率（主指标，保证可比）与按状态的成功率（第二指标）。
  按状态的规则只用于评估、不进入系统；定义写死，以后不再调整：C3 的酒瓶高度 > 1.10 米算在架上，其余子目标仍用谓词（`cerebel.evaluation.metrics.STATE_CHECKS`）。
- 放弃的选项：
  - A（上层信中间层的信号）：浪费上层的视觉，会漏掉 C2 ep 48 这类情况（两条技能都报了 done，结束时炉灶其实是灭的，只有看画面才知道）。
  - C（另写按物体的完成规则）：违背通用性原则。

```bash
python -m cerebel.upper                                              # 自检：不联网、不需要 LIBERO（9 组）
python -u scripts/run_upper.py --client scripted --chain C1 --reposition --episodes 50 --video_every 10 \
    --compare_to runs/libero/names/chain_C1_ep0100_n50_s0_report_repo_hold10/results.json   # 管线核对（不联网）
export OPENAI_API_KEY=...                                            # 只从环境变量读，不写进代码、不提交
# 2026-12-16 起 --prompt 默认 v2；用下面几行复现之前的上层结果时要加 --prompt v1
python -u scripts/run_upper.py --chain C1 --reposition --episodes 5                        # 接 GPT，先跑 5 回合看费用和日志
python -u scripts/run_upper.py --ckpt runs/libero/names_aug/ep0100.pt --chain C1 --reposition --episodes 50
python -u scripts/run_upper.py --chain C3 --reposition --episodes 5 --goal "Put the bottle away on the rack, then pull out the middle drawer."
python -u scripts/run_upper.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --seed 100 --chain C3 --reposition --episodes 50 --prompt v2   # 提示词 v2
python -u scripts/chat_upper.py                                      # 交互模式（见下面"交互模式"）
```

**结构**
- `LLMPlanner`（`upper/planner.py`）实现 runtime 的 `start / on_event / on_tick`，接口与 `ScriptedPlanner` 相同。上层只看到目标文字、
  技能库（checkpoint 会的全部原子指令）、事件和自己的画面；看不到计划、动作和中间层的数值状态。
- 问模型的时机：回合开始（start）、done、stalled、timeout，以及可选的巡检（`--patrol_every`，每 N 次 on_tick 问一次，默认关）；
  reposition 只记录、不问。同步调用：仿真在等回复时暂停，测的是决策质量，不含延迟。
- 回答是结构化输出的 JSON：`decision` ∈ instruct / continue / finish / cannot，`instruction`（技能库原文或空），`reason`（一句）。
  映射：stalled 后重选正在执行的那条 → retry（不重置步数）；其余 instruct → new（timeout 后重选同一条也是 new，拿到新的步数预算）；
  巡检时重选同一条 = continue；finish → `upper_finish`，cannot → `upper_cannot`。
- 保护：回答不合法（不是 JSON、字段不对、指令不在技能库、此时不能 continue）带着错误说明重问一次，仍不合法 → `upper_invalid`；
  API 出错（客户端已按 `max_retries` 重试）→ `upper_error`；每回合最多 20 次调用、8 条指令 → `upper_budget`。
- 客户端（`upper/clients.py`）：`OpenAIClient`（Responses API，画面以 JPEG 图片发送，可设推理强度；默认模型名 `gpt-6.3-astra`，以官方文档为准）、
  `ScriptedClient`（不联网，决定与 `ScriptedPlanner`（stalled 只报告）相同）、`ReplayClient`（自检）。
- 画面（`cerebel.upper.eyes.Eyes`）：`--cams` 默认正面 agentview，384 像素；每 10 步存一帧，每次调用送最近 4 帧，最后一帧是调用时现渲染的。
  渲染只读仿真，不影响行为。
- 与 `run_chain.py` 相同：场景、起点、回合种子、中间层构造（停滞检测、done 消抖默认 10、起始区域与移位）；成功按仿真真值判断。
  另外统计"上层自己宣布的结局 × 真值"。费用按 `--price_in 8 / --price_out 40`（美元 / 百万 token）估算，以官方价格为准。
- 输出 `<ckpt 目录>/upper_<链>_<名字>_n<回合>_s<种子>_<模型或 scripted>[_<推理强度>][_prompt<版本>][_<相机>][_repo][_hold<N>][_goal]/`，
  `results.json` 里有每次调用的文字、原始回答、解析结果、token、耗时（不存图像）。
- 默认目标文字（`DEFAULT_GOALS`）有 C1~C4，任务 3 用 LIBERO 自己的任务描述；`--goal` 可以换一种说法。
- 提示词（`planner.SYSTEM_PROMPTS`，`--prompt`，`run_upper.py` 默认 v2；`LLMPlanner(prompt=...)` 没有默认值，必须写明）：v1 是最初的版本；v2 在 v1 上改三处，全部通用：
  (1) stalled / timeout 表示这条技能的完成检查没有通过，凭画面判断已完成时必须在理由里明说在推翻这个信号、看到了什么；
  (2) finish 前用当前这一帧逐项核对目标里的每个子目标，理由里逐项写出；(3) 不要为了挪机械臂或挪物体，调用与目标无关、会移动其他物体的技能。
  v2 的输出目录多一个 `_promptv2`（v1 不加，与旧目录一致；脚本客户端不用提示词，也不加）。
  **复现之前的上层结果（第 1~4 步、C1 的各次运行、种子 100 的 v1）要加 `--prompt v1`。**
- 结束状态（评估方，上层看不到）：每个回合的 `end` 里有全部物体的位置与朝向（xyzw）、设施关节；`state_success` = "按状态的成功"：
  "put the wine bottle on the rack"以酒瓶高度 > 1.10 米（`cerebel.evaluation.metrics.HIGH_Z`）算完成，其余指令仍用完成谓词。基准成功率（谓词）照旧是主指标。
- 上层宣布完成（`upper_finish`）的回合按两个标准分类（`finish_class`）：两个标准都成功 / 只按状态成功（标准不一致）/ 都失败（真看错）；
  只按谓词成功单列，至今没有出现。
- 上层推翻中间层信号的记录（`overrides`）：
  - timeout / stalled 后改下别的技能：既包括"凭画面判断已完成"，也包括"调换顺序"；理由里明说推翻的单独计数；
  - timeout / stalled 后直接宣布完成；
  - 重新下达本回合已报过 done 的技能。
  在已有结果上核对：种子 100 的 C3 为 38 / 11 / 1，推翻 11 次（v2 全部明说）；种子 0 的 C2 ep 48 记为"重新下达已报过 done 的技能"。

**老的交互模式**（`scripts/chat_upper.py`）：在终端里输入自然语言目标，上层（GPT）选择技能、指挥中间层在 LIBERO-Goal 里执行。只用于演示，不做真值评估。

```bash
python -u scripts/chat_upper.py                         # 默认中间层（A′ + 物体增强）、gpt-6.3-astra、提示词 v2、实时窗口
python -u scripts/chat_upper.py --no_show               # 没有显示器（如 SSH 登录）时不开窗口，只存视频
python -u scripts/chat_upper.py --task_id 3 --init 7    # 用第 3 个任务的第 7 个官方初始状态作为起始场景（10 个任务的场景布局相同）
```

- 用法：直接输入目标（中文、英文都可以），回车执行；执行完可以接着输入下一个，场景状态保留（抽屉开着就一直开着）。
  - `/reset [n]`：回到第 n 个官方初始状态（不给 n 就沿用当前的），换一个种子（设施摆放随之变化），并清空会话上下文；
  - `/state`：打印仿真真值（已成立的技能谓词、设施关节），只用于调试，上层看不到；
  - `/help`；`/quit` 或 Ctrl+D 退出；执行中按 Ctrl+C 中断当前目标，场景停在中断时的状态，可以接着输入。
- 与 `run_upper.py` 的区别：
  - 没有固定的任务链，也不做真值评估；上层仍是 `LLMPlanner`，中间层仍是 `Cerebel`。
  - 每个目标新建一个 `LLMPlanner` 和一个中间层实例（中间层的内部状态清空），仿真状态在目标之间延续。
  - 每个目标的第一条指令也检查起始区域，不在区域内就先移位（`Cerebel(check_first=True)`）：机械臂停在上一个目标结束的地方，
    不像评估回合那样从初始姿态开始。默认开移位，`--no_reposition` 关。
  - 发给上层的目标文字后面附上本次会话之前的几个目标和上层的结局（`--context`，默认 5 个，0 = 不附），
    方便说"再开一次""换成另一个抽屉"之类的话。
  - 调大 LIBERO 的 1000 步上限（`--horizon`，默认 100000），方便连续下很多个目标；单个目标最多 `--max_goal_steps`（默认 1500）步。
    这与官方评估不同，结果不能与评估比较。
  - 种子：每个目标的扩散采样种子 = `--seed` × 1000 + 目标序号；每次 `/reset` 的种子 = `--seed` + 1000 × reset 次数。
- 窗口：正面 + 腕部相机，叠加目标、当前技能、步数、事件和上层的决定；等待输入时也处理窗口事件，不会出现"未响应"；
  关掉窗口后不再显示，视频照常保存；没有 `DISPLAY` 时自动关闭。中文用 PIL 加系统里的中文字体（如 `fonts-noto-cjk`）显示，
  找不到字体就把非 ASCII 字符换成 `?`；视频叠字只能画 ASCII，中文目标在视频里写成 `goal #k`。
- 记录：`runs/interactive/<时间>/session.jsonl` 每个目标一行（用户原话、发给上层的目标、结局与理由、步数、种子、上层的决定、
  每次调用、费用、视频路径），随时可以中途查看；`videos/goal<k>.mp4` 每个目标一段视频。
- 其余与 `run_upper.py` 相同：API key 只从 `OPENAI_API_KEY` 读；费用按 `--price_in 8 / --price_out 40` 估算；画面设置
  （`--cams`、`--size`、`--frame_every`、`--n_frames`）、`--done_hold`、`--max_steps` 的默认值也相同。

