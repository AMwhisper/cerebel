# Cerebel

**中文** | [English](README.md)

**Cerebel** 是分层机器人控制系统的**中间层**，名字取自小脑（cerebellum）：把上层的意图转成协调、精确的动作。

```
上层：多模态大模型（慢，约 1 Hz）   —— 理解任务、拆分子任务、选择目标、判断是否完成
   │  原子指令（语言）+ 目标
   ▼
快感知：位姿跟踪器（快，10 Hz 以上）—— 持续报告目标物体位姿（仿真中用真值代替）
   │  物体 / 设施的数值状态
   ▼
中间层 Cerebel（本项目）           —— 原子指令 + 数值状态 + 本体状态 → 动作
   │
   ▼
机器人
```

中间层**不处理原始图像**，只接收"语言指令 + 数值状态 + 本体传感器"。

## 设计原则

- **通用性优先于单个基准的成功率。**不为特定物体或特定仿真做手工特化。所有物体用同一种表示格式，任何能输出物体位姿的感知模块都能直接接入。
- **接口清晰、模块可替换。**上层、快感知、中间层通过固定接口连接。长期目标是开放、无垄断的机器人生态，用户可以自由选择上层模型。
- **语言用预训练编码器，而不是可学习的编号表。**中间层要能理解措辞不同但意思相近的指令。
- **接触类传感器（触觉、力觉）将来直接接入中间层**，不经过上层；语义类传感器（视觉、语音）交给上层。

## 当前进度

目前基于 **LIBERO-Goal**（10 个任务共用同一场景），动作模型为扩散策略（DDPM + 1D 条件 U-Net）。

- [x] 环境、场景探索、数据下载与回放提取、数据统计
- [x] 72 维通用观测、任务 3 切分、窗口数据集，打包为 `src/cerebel/`
- [ ] 预先计算 11 条指令的 CLIP 文本编码（512 维，冻结）
- [ ] `policy.py`：FiLM 条件 = 扩散步 256 + 观测 2×72 + 指令 512
- [ ] `train.py`、`evaluate.py`（评估时在环境中实时构建同样的 72 维观测）
- [ ] 复合任务链测试：上层给出两条原子指令，中间层依次执行任务 3

## 安装

```bash
conda create -n cerebel python=3.10
conda activate cerebel
# 安装 PyTorch、h5py、numpy 以及 LIBERO（参考 third_party/LIBERO 或官方仓库）
pip install -e .          # 可编辑安装，修改代码后无需重新安装
```

说明：
- `robosuite WARNING: No private macro file found`、`Local assets not found. Downloading...` 可忽略。
- 第一次导入 LIBERO 可能在终端询问数据集路径，直接回车即可。
- 输出重定向到文件时用 `python -u`，否则日志被缓冲。

## 数据流水线

```bash
# LIBERO 官方下载脚本里的 utexas Box 链接已失效，需用 HuggingFace 镜像
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets

python scripts/extract_states.py   # 约 500 条示教，逐帧 set_init_state 后读取物体/设施/本体状态
python scripts/analyze_states.py   # 统计：回合长度、物体位移、倾斜角、设施关节
python -m cerebel.data.libero_goal # 数据集自检
```

LIBERO 原始 hdf5 **不含物体位姿**，只有图像和机器人状态，物体与设施状态需要逐帧设置 79 维仿真 `states` 后读取（开环执行示教动作会累积误差）。正确的训练配对是 `states[t]` ↔ `actions[t]`，错开对齐后 10 个任务的末端位置偏差均在 0.47~0.76 毫米。

## 观测与动作

72 维观测（`cerebel.data.libero_goal.build_obs`）对所有物体使用同一种格式：

| 下标 | 内容 |
|---|---|
| 0–35 | 4 个物体，物体 i 占 [9i, 9i+9)：位置 3 + 6D 朝向 6 |
| 36–56 | 7 个标记点位置：柜顶、上/中/下抽屉区域、炉灶加热区、炉灶本体、酒架 |
| 57–60 | 设施关节：上抽屉、中抽屉、下抽屉、旋钮 |
| 61–63 | 末端位置 |
| 64–69 | 末端 6D 朝向 |
| 70–71 | 夹爪两指位置（约 0~0.04，0.04 为完全张开） |

- **6D 朝向** = 旋转矩阵前两列，连续且唯一（四元数有 ±q 双重覆盖与跳变）。物体倾斜很大（99 分位：碗 27°、奶酪 36°、酒瓶 66°），不能只用 yaw。
- **归一化**：MinMax 到 [-1, 1]；范围 < 1e-4 的维度视为常数。
- **动作**（7 维，OSC 控制器）：Δ位置 3 + Δ朝向（轴角）3 + 夹爪 1（-1 张开，+1 闭合）。注意是**增量**而非绝对位置。

## 指令

任务 3 "open the top drawer and put the bowl inside" 是复合任务，在上抽屉首次达到该回合最终拉开量 90% 时切成两段："open the top drawer of the cabinet" 与 "put the bowl in the top drawer of the cabinet"。

结果：**11 条原子指令、550 个片段、59878 个训练窗口。**

## 目录结构

```
cerebel/
├── pyproject.toml
├── src/cerebel/
│   ├── config.py              # 超参数；数据路径基于项目根目录
│   ├── interface/modality.py  # ModalitySpec：任意传感器模态 → token
│   ├── policies/diffusion/
│   │   ├── policy.py          # Transformer 扩散策略、EMA
│   │   ├── transformer.py     # Transformer 去噪器
│   │   ├── scheduler.py       # 余弦 DDPM 调度（训练）+ DDIM 采样（推理）
│   │   └── unet.py            # 1D 条件 U-Net
│   └── data/
│       ├── libero_goal.py     # 72 维观测、四元数→6D、任务 3 切分、窗口数据集
│       ├── pusht.py           # Push-T 数据集
│       └── normalizer.py      # 按键 MinMax 归一化
├── scripts/
│   ├── extract_states.py      # 回放原始示教，提取物体/设施/本体状态
│   ├── analyze_states.py      # 数据统计
│   ├── train_pusht.py         # 在 Push-T 上训练 Transformer 扩散策略
│   └── eval_ckpt.py           # 用更多回合评估 Push-T checkpoint
├── tests/                     # 单元测试：python tests/<文件>.py
├── test/                      # 探索与验证脚本
├── runs/                      # checkpoint 与日志，不进 git（runs/pusht/：Push-T 基线）
├── data/                      # 不进 git
└── third_party/               # LIBERO、diffusion_policy 官方仓库，仅作参考，不进 git
```

## 待做的实验

- **方案 A vs. B**：给中间层全部物体 vs. 只给上层指定的"操作对象"与"目标位置"两个槽位——检验分层分工是否可行。
- **感知噪声**：给真值位姿加噪声，包括模拟对称物体朝向的随机跳变——检验对感知误差的鲁棒性。
- **同义改写的指令**——检验语言泛化。
- **训练中未出现的技能-对象组合**（如"把奶酪放到炉灶上"）——检验技能复用。
