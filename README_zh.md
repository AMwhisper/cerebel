# Cerebel

**中文** | [English](README.md)

**Cerebel** 是分层机器人控制系统的**中间层**，名字取自小脑（cerebellum）：把上层的意图转成协调、精确的动作。

```
上层：多模态大模型（慢，约 1 Hz）   —— 理解任务、拆分子任务、选择技能、判断整个任务是否完成
   │  原子指令（语言）
   ▼
中间层 Cerebel（本项目）           —— 原子指令 + 物体 / 设施的数值状态 + 本体状态 → 动作
   ▲  物体 / 设施的数值状态
   │
快感知：位姿跟踪器（快，10 Hz 以上）—— 持续报告物体位姿（仿真中用真值代替）
```

中间层**不处理原始图像**，只接收"语言指令 + 数值状态 + 本体传感器"；图像交给上层。

## 设计原则

- **通用性优先于单个基准的成功率。**不为特定物体或特定仿真做手工特化。所有物体用同一种表示格式，任何能输出物体位姿的感知模块都能直接接入。
- **接口清晰、模块可替换。**上层、中间层、环境通过固定的协议连接，用户可以自由选择上层模型，也可以换一个仿真或真机。
- **语言用预训练编码器，而不是可学习的编号表。**中间层要能理解措辞不同但意思相近的指令。
- **接触类传感器（触觉、力觉）将来直接接入中间层**，不经过上层；语义类传感器（视觉、语音）交给上层。

## 现在用的环境与模型

- **仿真**：[LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO)（10 个任务共用一个厨房场景），robosuite + MuJoCo，末端增量控制（OSC），20 Hz。
- **中间层**：Transformer 扩散策略，token 接口——物体和设施标记点是集合模态（与顺序无关），设施关节与本体是低维模态，指令是冻结的 CLIP 文本向量。会 11 条原子指令（复合任务"打开上层抽屉并把碗放进去"拆成两条）。
- **快感知**：暂时用仿真真值。
- **上层**：写死的计划（评估用），或者通过 OpenAI API 接入的大模型（看正面相机画面、收中间层的事件、从技能库里选指令，并对整个任务是否完成做最终判断）。
- **训练数据**：从 LIBERO 示教逐帧回放出物体与设施状态；另有反事实数据增强（改动与任务无关的设施关节或物体），让技能不依赖与任务无关的状态。

## 分层与接口

```
上层 Planner ── 指令 ──▶ 中间层 MiddleLayer ── 动作命令 ──▶ 控制适配层 ──▶ 环境 Scene
     ▲                       │     ▲                                          │
     └──────── 事件 ─────────┘     └────────── 状态（环境最新返回的）◀────────┘
```

- `cerebel/protocols.py`（只依赖 numpy）定义数据类型（状态、状态规格、控制规格、动作命令、事件与命令）和三个协议：`Scene`（环境）、`Planner`（上层）、`MiddleLayer`（中间层）。满足协议的实现可以直接替换。
- `cerebel/control.py`：控制适配层，把中间层的动作命令换成环境的控制命令（尺度、夹爪约定；不支持的组合明确报错，超出范围的命令只统计不截断）。
- 状态只有一个来源，就是环境：运行循环持有环境最新返回的状态。
- 依赖规则由测试强制（`tests/test_layering.py`）：协议、控制适配层、运行时、上层都不依赖 LIBERO、训练数据和 ROS；LIBERO 只出现在 `cerebel/envs/libero/`，并且按需载入。以后接 ROS2 只作为可替换的传输层，不进入核心。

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
python scripts/verify_extraction.py      # 用独立来源（XML 文本、原始记录）验证提取结果
python scripts/compute_split_points.py   # 复合任务的切分点（上层抽屉 open 谓词第一次成立）
python scripts/encode_instructions.py    # CLIP 指令编码、同义改写、元素名字编码
python scripts/compute_start_regions.py  # 每条指令的起始区域（切换技能前移位用）
python -u scripts/augment_fixtures.py    # 设施关节的反事实增强
python -u scripts/augment_objects.py     # 物体状态增强
python -m cerebel.data.libero_goal       # 数据集自检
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
- **token 接口**：72 维切成 objects（集合）、sites（集合）、fixture、proprio、instruction；按特征维归一化，集合里的元素共享统计量。
- **动作**（7 维）：Δ位置 3 + Δ朝向（轴角）3 + 夹爪 1（-1 张开，+1 闭合），是增量而非绝对位置。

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
│   ├── evaluation/         # 任务链定义、诊断用的观测变换、评估指标、失败分类
│   ├── interface/          # 任意传感器模态 → token
│   └── envs/
│       ├── libero/         # LIBERO-Goal 场景（Scene 的实现）、对象表、设施摆放、离线工具入口
│       └── render.py       # 录视频
├── scripts/                # 数据流水线、训练、评估、任务链、大模型上层、交互模式、分析；refactor/ 是改代码时的核对工具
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
