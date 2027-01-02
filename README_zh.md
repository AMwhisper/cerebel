# Cerebel

**中文** | [English](README.md)

**Cerebel 是分层机器人控制系统的中间层**，名字取自小脑（cerebellum）。
它结合语言指令、场景的数值状态和机器人自身的本体状态，生成协调的动作。

[安装](#安装) · [训练与评估](#训练与评估) · [第二代研究路线](#第二代研究路线) ·
[当前进度](docs/current.md) · [文档索引](docs/README.md)

## 当前架构

收到“打开上层抽屉并把碗放进去”的任务后，上层依次下达“打开上层抽屉”和“把碗放进去”两条指令。
Cerebel 执行每条指令，报告完成、停滞等事件。上层最终判断**整个任务**是否完成。

```mermaid
flowchart LR
    P["上层规划器"] -->|指令| M["中间层 Cerebel"]
    M -->|事件| P
    M -->|动作| A["控制适配层"]
    A --> S["仿真环境"]
    S -->|数值状态| M
```

上层多模态模型可以查看相机画面。**中间层不接收原始图像。**
快感知借鉴背侧视觉通路引导动作的功能，持续提供运动所需的空间信息。
当前由仿真环境直接提供这些数值。
[第一次离线测试](docs/gen2/plate.md)里，未经本项目微调的预训练看图模型，在照旧记录重画的画面上按名字找到盘子，再跟住它。
359 回合里有 355 回合，从拿起碗到不再更新盘子的位置，每一步的读数至多旧 4 步，水平误差不超过 1 厘米。
常规跟踪每帧耗时中位约 16 毫秒（RTX 4090，不含拍照、传图、首找与重找）。
机械臂还没有照这些读数走。
设计目标是以至少 10 Hz 更新位姿。
上层可每秒检查一次进展，两次检查之间也能响应事件。

### 设计原则

- **统一表示。** 所有物体共用一种位姿格式，避免针对特定物体或基准写专用规则。
- **模块可替换。** 上层、中间层和环境通过明确的协议通信，可分别更换。
- **保留语言信息。** 用预训练文本编码器表示指令，检验同义改写后技能能否迁移。
- **缩短反馈路径。** 将来力觉、触觉等接触传感器直接接入中间层。

### 环境与模型

- [LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO) 的 10 个任务共用一个厨房场景。
  机械臂在 robosuite 和 MuJoCo 中以 20 Hz 运行。
- 同一个 Transformer 扩散策略执行 **11 条指令**。抽屉任务在仿真首次判定上层抽屉已打开时切成两段。
  其他指令可以覆盖一次完整的抓取、搬运和放置。[观测与任务切分](docs/observations.md)
- 策略使用冻结的 CLIP 文本向量、按集合处理的物体和标记点、设施关节值及本体状态。
  训练数据来自逐帧恢复的示教，并通过改变与任务无关的设施关节或物体状态进行增强。
  [数据流水线](docs/data.md)
- 指令可以来自脚本规划器、终端里打的字，或通过 OpenAI API 接入的多模态模型。模型可查看正面相机画面，
  根据中间层事件选择下一条指令。[上层规划](docs/upper.md)

### 分层与接口

[Scene、Planner 和 MiddleLayer](src/cerebel/protocols.py) 定义环境、上层和中间层的通信协议。
运行循环持有环境最新返回的状态。[控制适配层](src/cerebel/control.py) 将动作转换成环境要求的控制格式，
遇到不支持的组合会报错。[分层测试](tests/test_layering.py) 保证核心模块独立于 LIBERO、训练数据和 ROS。

## 第二代研究路线

一代策略能执行“把碗放到炉灶上”，但听不懂“先拿起碗，等我说放哪儿”，东西挪开几厘米也多半做不成。
我们先用生成的示教扩充训练，想让策略自己跟上挪开的东西，[没有达到事先定的标准](docs/demogen/eval.md)。
二代因此不急着重新训练，先在同一个策略外面加规则和记忆，一项一项验证。

**以下结果截至 2026 年 12 月 29 日，全部来自仿真。没有特别说明的，物体位置都是真值，没有延迟。**
每项实验的判据和预测都在开跑前写定，结果从原始记录独立复算过。
完整记录见[当前进度](docs/current.md)和[文档索引](docs/README.md)。

### 东西挪开了，手跟得上吗

策略的参数不变。中间层量出东西偏了多少，把手的路线改过去，策略看到的仍是它熟悉的位置。
下表取自四条指令：碗放炉灶、酒瓶放柜顶、奶酪放进碗里、碗放盘子。
要抓的挪开用前三条，目的地挪开用后两条。挪开和滑开都是水平 5 厘米。

| 情形 | 对照 | 加上修正 |
|---|---|---|
| 什么都没挪 | 1,376/1,600（86%） | 1,472/1,600（92%） |
| 开始前，要抓的挪开 | 151/598（25%） | 493/598（82%） |
| 开始前，目的地挪开 | 70/400（18%） | 349/400（87%） |
| 去抓的路上，要抓的滑开 | 145/598（24%） | 505/598（84%） |
| 拿着走的路上，目的地滑开 | 73/400（18%） | 360/400（90%） |

- 前三行比较默认做法和[边走边对](docs/gen2/walk.md)，后者在起步和拿起时各量一次位置。
  后两行比较边走边对和[每一步重新量](docs/gen2/again.md)。
- 什么都没挪时多做成的，主要来自奶酪放进碗里。
- 滑得越晚越难跟上。最难的一档是碗放盘子，只做成 111/200。
- 位置看偏 10 毫米仍能达标，15 毫米不行。这是在先停下再[对准](docs/gen2/align.md)的早期版本上[测的](docs/gen2/blur.md)。
- 每一步重新量，在两档[延迟和抖动](docs/gen2/late.md)下也达标。和同一做法看准确、不晚的位置相比，
  晚 0.1 秒、每个方向抖 2 毫米（标准差）时，什么都没挪的做成率变化 −1.1 个百分点，半路滑开 +1.0 个。
  晚 0.2 秒、抖 5 毫米时是 −2.4 和 −1.4 个，前一个的 95% 区间下端是 −4.4，线是 −5，已经很近。
- 在[等人说放哪儿、换地方、停下再继续、连着做两条](docs/gen2/in_flow.md)的测试里，安排东西挪开 5 厘米的五组，
  打开修正后完成率高了 38.5～62.3 个百分点；没安排挪动的高 3.9 个。有一条标准没达到：
  到结束时别的东西被碰开或碰歪的回合，估计多 1.25 个百分点（95% 区间 −0.23～+2.81），事先定的是上端要低于 +2。
- 路上有没有障碍，现在还不检查。
- **修正这一层目前只是候选，默认流程没有启用。**

### 拿着等、随时停、教一次记得住

| 能力 | 结果 |
|---|---|
| [拿起来等着](docs/gen2/pick_wait.md) | 先说“拿起碗”，停住等 4 秒，再说放哪儿。200 次拿起里，有 167 次放炉灶、柜顶、盘子都能做成 |
| [停下再继续](docs/gen2/stop_go.md) | 11 条指令，做到一半停 4 秒再继续。967 次里做成 793 次，同一批不停的做成 807 次 |
| [教一次，重启还记得](docs/gen2/skill_memory.md) | 放碗和开炉灶谁先谁后，照教的来。两种顺序各做 200 回合，同一编号两种都做对的有 188 个 |
| [放完先抬手](docs/gen2/retreat.md) | 碗放到柜顶以后再去开炉灶，整串做成从 338/400 升到 352/400 |
| [判断碗放稳了](docs/gen2/confirm_results.md) | 只看观测，不问仿真。首次报“放稳”的时机比原来准，接进任务链以后[没看出差别](docs/gen2/handoff.md) |

没达到标准的也留有记录，没有采用：[移位时少用力](docs/gen2/reposition_cap.md)、
[继续时还原手感](docs/gen2/resume_feel.md)、[顺着滑停](docs/gen2/coast.md)和[接回原来的动作](docs/gen2/rejoin.md)。

### 技能学习的架构设想

上层给出目标和对象，保留最终验收和接管权。中间层根据快感知提供的数值状态和本体反馈，
判断单项技能的效果，选择继续、切换、结束或请求接管。实线部分大多已有手写规则的第一版。
虚线表示从示教和练习中学习的路径，这部分和请求接管都还没有开始。

```mermaid
flowchart TB
    D["完整任务示教"] -.-> F
    P["上层规划器"] -->|目标与对象| C
    subgraph B["拟议的中间层"]
        F["发现并验证候选技能"] -.-> L["技能库"]
        L --> C["选择或切换技能"]
        C --> E["闭环执行技能"]
        H["评估效果与失败风险"] --> C
    end
    O["场景数值与本体反馈"] --> C
    O --> E
    O --> H
    H -->|报告进展或请求接管| P
    E --> A["控制适配层与机器人"]
    A -. 练习结果 .-> C
```

### 还要验证什么

酒瓶放到柜顶以后接着放碗，手还没退开就往回走。报过“酒瓶放好”的 553 回合里，251 回合到结束时酒瓶已经不算在柜顶了，
开不开修正都有这种情况。后来[试过先松手、直着抬起来再走](docs/gen2/leave.md)，四种连着做的任务一共配了 800 对：
结束时酒瓶还在柜顶的从 373 回合多到 681 回合，整串做成的从 239 回合多到 410 回合；
移位后距下一句起点不足 30 毫米的从 438 回合变为 426 回合，没达到预定的改善标准。
接着[又加了一眼](docs/gen2/elbow.md)：手升够 8 厘米时，看一次肘离完全伸直还差多少，还有 0.1 弧度以上就马上走，已经伸过头或者不够的接着抬。
还是这四种任务，换了新的随机种子，和默认流程又配了 800 对：
整串做成的从 248 回合多到 670 回合，结束时酒瓶还在柜顶的从 363 回合多到 700 回合；
移位后距下一句起点不足 30 毫米的有 702 回合，默认流程是 470 回合，
一律 8 厘米就走是 581 回合，一律接着抬是 441 回合。预定的标准都达到了。
这只是仿真里一个模型的结果，默认流程暂时不变。
位置一抖，中间层自带的停滞检测就不报了：
照准确的位置、用同一条规则算出来停住过的，它一局都没报。要靠它以前，得先单独验证。

- **V2.0 · 判断技能效果。** 碗是否拿稳、是否放稳，已有只看观测的手写规则。
  抽屉是否打开、整条指令是否完成，目前仍由仿真信号判断。
- **V2.1 · 学会何时切换技能。** 还没开始。计划冻结运动策略，从拉抽屉的同一状态出发，
  比较立即转去放碗和再拉几步后放碗。若最佳时机随可见状态稳定变化且简单规则解释不了，
  再让中间层学着选择。固定的开度阈值已够用，就不必学。
- **V2.2 · 发现并复用基础动作。** 借现有的整条指令，已能在拿稳时停住并换去向，
  但策略还没有独立的“拿起”。自动寻找重复片段还没开始，计划分段时不给任务编号或阶段标签，
  与等长切分、事件切分做同条件对照。
- **V2.3 · 学会请求接管。** 还没开始。先预测风险并照常执行，查明哪些本可成功的回合会被提前打断。
  启用接管后，在相同接管预算下比较独立成功率、不必要的接管次数和节省的步数。
- **V2.4 · 从没放准的经历中学习。** 还没开始。先确认落点可控、变化足够且策略能接收明确的放置目标，
  再把受控释放后的稳定落点作为训练副本的新目标，原任务仍记失败。
- **V2.5 · 保存和调用技能。** 教过的顺序已能存成卡片，重启后照着做。目前靠填表来教，
  还没有接大模型，也不保存练习得来的新动作。

### 两项独立的验收演示

1. **复用动作：仿真里做到了基本版。** 只说“拿起碗”，拿稳后停 1、4 或 10 秒，
   再从同一持稳状态分别放到炉灶、柜顶和盘子。三个去向都做成的，每档在 164–168/200。
   等待时长是固定的，还没有随机。
2. **内化组合：还没做。** 重启后只说一次“把碗收进上层抽屉”。分别从抽屉已开和关闭的状态开始，
   途中上层不给提示。超出能力时请求接管，接管单独计数。目前做到的是更短的组合：放碗和开炉灶。

两项分别通过后，再用新提取的技能替换原有的放碗步骤，重测整条任务链。
后续还会把酒瓶示教中的两种抓法分别接到酒架和柜顶，检验何时需要保留不同抓法。

动作发现借鉴 [BUDS](https://arxiv.org/abs/2109.13841) 和 [CompILE](https://arxiv.org/abs/1812.01483)。
目标重标记借鉴 [HER](https://arxiv.org/abs/1707.01495)，采用更接近
[GCSL](https://arxiv.org/abs/1912.06088) 的监督学习思路。

## 安装

环境已锁定：`environment.yml`（conda：Python 3.10.22 + 精确版本的 pip 包）和 `requirements.lock.txt`（同一组 pip 包），代码就是在这些版本上核对的。

```bash
conda env create -n cerebel -f environment.yml   # Python 3.10.22 + 全部 pip 包，版本精确
conda activate cerebel
pip install -e . --no-deps                       # 可编辑安装 cerebel 自己；版本以锁文件为准
```

- 不用 conda 时：在 Python 3.10 环境里 `pip install -r requirements.lock.txt && pip install -e . --no-deps`。
- PyTorch 2.10.0 来自 PyPI，Linux 版自带 CUDA 12.8，不需要额外的源。别的 CUDA 版本（`--index-url https://download.pytorch.org/whl/cuXXX`）是另一份构建，不保证逐位复现结果。
- `pyproject.toml` 里的依赖只写宽松的下限（`pip install -e ".[libero,train,upper,dev]"`），供在别的环境里使用 cerebel；精确版本以锁文件为准。
- 数据路径相对于项目根目录；要换根目录，设环境变量 `CEREBEL_ROOT`。
- 重建之后用 `python -m cerebel.runtime`、`pytest tests/` 和下面的核对工具（`run_golden.sh` / `train_smoke.sh`，与在已知正常的环境里录的参考对比）检查环境。

说明：
- `robosuite WARNING: No private macro file found`、`Local assets not found. Downloading...` 可忽略；第一次导入 LIBERO 可能在终端询问数据集路径，直接回车即可。
- 输出重定向到文件时用 `python -u`，否则日志被缓冲。
- 大模型上层只从环境变量 `OPENAI_API_KEY` 读 key，不要写进代码或提交。
- pytest 启动时如果报第三方插件的错误，加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。

## 数据流水线

```bash
# LIBERO 官方下载脚本里的 utexas Box 链接已失效，需用 HuggingFace 镜像
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets

python scripts/extract_states.py         # 逐帧回放示教，提取物体 / 设施 / 本体状态
python scripts/compute_split_points.py   # 复合任务的切分点（上层抽屉 open 谓词第一次成立）
python scripts/encode_instructions.py    # CLIP 指令编码、同义改写、元素名字编码
python scripts/compute_start_regions.py  # 每条指令的起始区域（切换技能前移位用）
python -u scripts/augment_fixtures.py    # 设施关节的反事实增强
python -u scripts/augment_objects.py     # 物体状态增强
python -m cerebel.data.libero_goal       # 数据集自检
```

如果保留了旧版固定设施位置的数据，可用以下命令对照录制时的 XML 和机器人状态检查两版提取结果。
首次安装可跳过这项比较。

```bash
python scripts/verify_extraction.py --old data/cerebel/libero_goal_states_v1_fixed_placement.hdf5
```

LIBERO 原始 hdf5 **不含物体位姿**，只有图像和机器人状态；物体与设施状态要逐帧设置仿真状态后读取（开环执行示教动作会累积误差）。设施（柜子、炉灶、酒架）的摆放也不在仿真状态里，每条示教录制时的位置只记在它的 `model_file` 里，回放前必须先恢复。

## 训练与评估

```bash
python -u scripts/train_libero.py --out runs/libero/names_aug_objaug --object_names \
    --aug data/cerebel/libero_goal_states_aug.hdf5 data/cerebel/libero_goal_states_objaug.hdf5
python -u scripts/eval_libero.py --ckpt runs/libero/names_aug_objaug/ep0100.pt   # 逐条指令评估：成功率、混淆矩阵、视频
```

## 任务链与大模型上层

```bash
python -m cerebel.runtime                # 运行时自检（假环境 + 假策略）
python -u scripts/run_chain.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition   # 写死的上层依次下达两条指令
python -u scripts/chat_entry.py          # 用固定的说法打字指挥，手在动的时候也能说停；不联网，不用大模型（--no_show 不开窗口）

export OPENAI_API_KEY=...
python -u scripts/chat_model.py          # 平时用的入口：用平常的话说要做什么，手在动的时候也能说；要联网叫大模型（--no_show 不开窗口）
python -m cerebel.upper                  # 上层自检（不联网）
python -u scripts/run_upper.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition --episodes 5
python -u scripts/chat_upper.py          # 老的交互模式：输入一个目标，等它做完（--no_show 不开窗口）
```

`--reposition`：切换技能时先把机械臂移到下一个技能的起始区域。交互模式里场景状态在目标之间保留，命令有 `/reset [n]`、`/state`、`/help`、`/quit`；它调大了 LIBERO 的步数上限，只用于演示。

平时用 `chat_model.py`。中文、英文随时都能打字。你一开口手先停，大模型想明白你的意思，再一句一句指挥机械臂。停、取消、继续、重来、退出不经过大模型，当场管用。
它要联网，要设 `OPENAI_API_KEY`。一个目标大约叫 3～4 次、5～7 美分，记在 `runs/interactive/till` 这本账上，累计到 1,500 次或者 20 美元就不再叫，先到哪条算哪条（`--calls`、`--usd` 改这两条）。停住了它会说该怎么办，细节见[运行时文档](docs/runtime.md)。

不想联网就用 `chat_entry.py`，它不调用大模型。手在动的时候也能打字：停、取消、继续、换个地方。拿起碗以后它会停住，问你放哪儿。
它只认固定的一组说法，[说法和限制](docs/runtime.md)写在运行时文档里。

## 观测与动作

72 维观测（`cerebel.obs.libero_goal.build_obs`）对所有物体使用同一种格式：

| 下标 | 内容 |
|---|---|
| 0–35 | 4 个物体，物体 i 占 [9i, 9i+9)：位置 3 + 6D 朝向 6 |
| 36–56 | 7 个标记点位置：柜顶、上/中/下抽屉区域、炉灶加热区、炉灶本体、酒架 |
| 57–60 | 设施关节：上抽屉、中抽屉、下抽屉、旋钮 |
| 61–63 | 末端位置 |
| 64–69 | 末端 6D 朝向 |
| 70–71 | 夹爪两指位置 |

- **6D 朝向** = 旋转矩阵前两列，连续且唯一（四元数有 ±q 双重覆盖与跳变）。
- **策略输入。** 72 维数值描述物体、标记点、设施关节和本体状态。语言向量单独输入。
  同一集合内的元素共享归一化统计量。
- **默认增量动作**（`eef_delta`，7 维）包括位置增量、轴角表示的旋转增量和夹爪命令（−1 张开，+1 闭合）。
- **末端目标位姿**（`--action_space eef_target`，10 维）包括基座系下的位置、6D 朝向和夹爪命令。
  用 `scripts/eval_libero.py` 评估这种模型时需指定 `--control absolute`。[控制约定](docs/architecture.md)

## 目录结构

```
cerebel/
├── src/cerebel/
│   ├── protocols.py        # 数据类型与协议：Scene、Planner、MiddleLayer
│   ├── control.py          # 控制适配层：动作命令 → 环境控制命令
│   ├── runtime/            # 中间层 Cerebel、停滞检测、移位、运行循环；拿起停住、技能卡片、停 / 继续 / 换 / 取消
│   ├── upper/              # 上层：写死的 ScriptedPlanner、大模型 LLMPlanner、模型客户端、上层的画面、打字入口的传话层
│   ├── obs/                # 观测定义（运行时与训练数据共用）
│   ├── policies/           # Transformer 扩散策略及其归一化器；按 checkpoint 重建策略
│   ├── data/               # 训练数据集（LIBERO-Goal；Push-T 为遗留部分）
│   ├── demogen/            # 示教生成、重放与验证
│   ├── evaluation/         # 任务链定义、诊断用的观测变换、评估指标、失败分类；二代各实验的接线、统计与核对
│   ├── interface/          # 任意传感器模态 → token
│   └── envs/
│       ├── libero/         # LIBERO-Goal 场景（Scene 的实现）、对象表、设施摆放、离线工具入口
│       └── render.py       # 录视频
├── scripts/                # 数据流水线、训练、评估、任务链、大模型上层、交互模式、分析；gen2_*.py 是二代各实验；refactor/ 是改代码时的核对工具
├── docs/                   # 架构、实验与核对记录
├── tests/                  # 单元测试：python tests/<文件>.py 或 pytest tests/
├── runs/                   # checkpoint 与日志，不进 git
├── data/                   # 不进 git
└── third_party/            # 官方仓库，仅作参考，不进 git
```

## 测试与核对

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/      # 单元测试（部分需要 LIBERO 和数据）
scripts/refactor/run_golden.sh <目录>               # 改代码时：逐步摘要（动作与状态的哈希），与改动前对比
scripts/refactor/train_smoke.sh <目录>              # 改代码时：短训练的逐步 loss 与权重摘要，与改动前对比
python -m ruff check .                              # 静态检查（只用 pyflakes 规则：未定义的名字、没用到的导入等；不做格式化）
```

## Push-T（遗留部分）

Push-T 的部分——`cerebel/data/pusht.py`、`cerebel/policies/diffusion/unet.py`、`scripts/train_pusht.py`、`scripts/eval_ckpt.py`——只为复现 Transformer 扩散策略的早期结果保留，不在主线上。

## 其他研究方向

- 将 ROS 2 桥接放在独立进程，保持核心模块独立于 ROS。
- 比较只提供上层指定的操作对象和目标位置与提供全部物体的效果。
- 测试同义指令和训练中未出现的技能与物体组合。
- 测试一直在动的物体、朝向误差，以及真实的位姿跟踪器。
