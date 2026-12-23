# Cerebel

**中文** | [English](README.md)

**Cerebel 是分层机器人控制系统的中间层**，名字取自小脑（cerebellum）。
它结合语言指令、场景的数值状态和机器人自身的本体状态，生成协调的动作。

[安装](#安装) · [训练与评估](#训练与评估) · [技能学习](#技能学习的架构设想) · [文档索引](docs/README.md)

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
当前由仿真环境直接提供这些数值。设计目标是以至少 10 Hz 更新位姿。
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
- 上层可用脚本规划器或通过 OpenAI API 接入的多模态模型。后者可查看正面相机画面，
  根据中间层事件选择下一条指令。[上层规划](docs/upper.md)

### 分层与接口

[Scene、Planner 和 MiddleLayer](src/cerebel/protocols.py) 定义环境、上层和中间层的通信协议。
运行循环持有环境最新返回的状态。[控制适配层](src/cerebel/control.py) 将动作转换成环境要求的控制格式，
遇到不支持的组合会报错。[分层测试](tests/test_layering.py) 保证核心模块独立于 LIBERO、训练数据和 ROS。

## 技能学习的架构设想

**以下是待验证的研究方案。** 现有策略会执行“把酒瓶放到酒架上”，但无法单独调用“先拿起酒瓶，等我指定去向”。
中间层能否从完整示教中自己找出这样的动作，再把它用到其他任务里？

```mermaid
flowchart TB
    D["完整任务示教"] --> F["发现并验证候选技能"]
    P["上层规划器"] -->|目标与对象| C
    subgraph B["拟议的中间层"]
        L["已验证的技能库"] --> C["选择或切换技能"]
        C --> E["闭环执行技能"]
    end
    F --> L
    O["场景数值与本体反馈"] --> C
    O --> E
    E --> A["控制适配层与机器人"]
    A -. 练习结果 .-> C
```

**从完整示教中发现动作。** 比较多条轨迹里夹爪与物体的相对运动，逐级合并相邻片段，
寻找反复出现的关系变化。分段时不提供任务编号和阶段标签。
中间层要学会判断每个候选动作何时可以开始、如何根据反馈执行、何时结束。
从新起点独立验证效果后，才登记为技能。组合策略可以根据“持稳物体”等期望效果和当前状态选技能，
之后再为技能取名。

**检验能否复用。** 先不告诉中层目的地，让候选技能拿起碗并自行结束。
确认碗已离开支撑面且仍被持稳后，从同一交接状态分别尝试放到盘子上和炉灶上。
将结果与等长切分、按夹爪开合等事件切分的方法比较。
酒瓶示教中出现了两种抓法。让每种抓法分别接上“放到酒架”和“放到柜顶”，再判断一种抓法能否兼顾两个去向。

**把上层教过的动作组合练成复合技能。** 上层先示范如何组织任务。练习时冻结基础动作策略，
让中间层学习何时切换。例如在相同状态下，比较立即去放碗和再拉一段抽屉后去放碗的成功率。
重启后，上层只给一次完整目标，测试中途不再指挥，并与条件脚本、等量追加模仿作对照。
上层保留最终验收和接管权。接管单独计数，不能算作独立成功。

**从没放准的轨迹中学习。** 对受控释放但偏离目标的片段，保留原任务失败记录，
另用实际稳定落点作为训练目标。排除意外脱手和碰撞弹跳等情况。
执行时中层只拿到期望目标和当时已经观测到的信息。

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

export OPENAI_API_KEY=...
python -m cerebel.upper                  # 上层自检（不联网）
python -u scripts/run_upper.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition --episodes 5
python -u scripts/chat_upper.py          # 交互模式：在终端输入目标，上层选择技能、指挥机械臂（--no_show 不开窗口）
```

`--reposition`：切换技能时先把机械臂移到下一个技能的起始区域。交互模式里场景状态在目标之间保留，命令有 `/reset [n]`、`/state`、`/help`、`/quit`；它调大了 LIBERO 的步数上限，只用于演示。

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
│   ├── runtime/            # 中间层 Cerebel、停滞检测、移位、运行循环
│   ├── upper/              # 上层：写死的 ScriptedPlanner、大模型 LLMPlanner、模型客户端、上层的画面
│   ├── obs/                # 观测定义（运行时与训练数据共用）
│   ├── policies/           # Transformer 扩散策略及其归一化器；按 checkpoint 重建策略
│   ├── data/               # 训练数据集（LIBERO-Goal；Push-T 为遗留部分）
│   ├── demogen/            # 示教生成、重放与验证
│   ├── evaluation/         # 任务链定义、诊断用的观测变换、评估指标、失败分类
│   ├── interface/          # 任意传感器模态 → token
│   └── envs/
│       ├── libero/         # LIBERO-Goal 场景（Scene 的实现）、对象表、设施摆放、离线工具入口
│       └── render.py       # 录视频
├── scripts/                # 数据流水线、训练、评估、任务链、大模型上层、交互模式、分析；refactor/ 是改代码时的核对工具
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

## 下一步

- ROS2 传输层：核心不依赖 ROS，桥接放在单独的进程里。
- 实验方向：中间层只拿上层指定的"操作对象"与"目标位置" vs. 拿全部物体；感知噪声的鲁棒性；同义改写的指令；训练中没出现过的技能-对象组合。
