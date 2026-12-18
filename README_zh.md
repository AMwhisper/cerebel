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

## 现在有什么

基于 **LIBERO-Goal**（10 个任务共用同一场景）：

- **数据**：原始示教不含物体位姿，逐帧回放仿真状态提取物体、设施与本体状态；回放前按每条示教的 `model_file` 恢复设施摆放，并用独立来源验证。
- **中间层**：Transformer 扩散策略 + token 接口。物体与标记点是集合模态（打乱顺序不影响输出），设施关节、本体是低维模态，指令是冻结的 CLIP 文本向量。会 11 条原子指令。
- **运行时**：上层与中间层之间的事件接口（`done` / `stalled` / `timeout` / `reposition`），停滞检测，完成消抖，切换技能前先把机械臂移到该技能的起始区域。
- **数据增强**：设施关节的反事实增强（A′）和物体状态增强，让技能不依赖与任务无关的状态（例如炉灶开着时照样能放碗）。
- **大模型上层**：GPT 看正面相机画面、收中间层的事件、从技能库里选指令，并对整个任务是否完成做最终判断；另有终端里的交互模式。

## 主要结果

**中间层**（默认中间层是"A′ + 物体增强"）：

| 中间层 | 单条指令平均（11 条） | 炉灶开着时放碗（C2 第二步） | 炉灶开着时开中层抽屉（C4 第二步） | 酒瓶在架上时开中层抽屉（C3 第二步） |
|---|---|---|---|---|
| 基线（元素带名字） | 87.9% | 1/49 | 0/49 | 56/62 |
| A′（设施增强） | 85.9% | 98/100 | 47/50 | 25/56 |
| **A′ + 物体增强（默认）** | **86.5%** | **96/100** | **46/50** | **49/50** |

- 单条指令：两个训练种子，每条指令各 50 回合。C2、C3 的第二步用两个训练种子（基线的 C2 只有种子 0）；C4 只用种子 0。C3 按第二步开始时酒瓶的实际高度分组。
- 技能只在训练时的起始区域附近有效：不先移位时，组合任务的第二个技能全部失败。
- 前一个技能改变了无关的设施或物体状态（炉灶开着、酒瓶在架上），后一个技能就会失效；反事实增强解决了这个问题，而且删掉"酒瓶在架上"这类变体后仍然有效（能从相似的状态泛化）。

**大模型上层**（GPT-6.3 Astra，提示词 v1，默认中间层，每条链 50 回合，按 LIBERO 谓词判成功）：

| 链 | 脚本（超时即结束） | 脚本（超时后重下一次） | GPT |
|---|---|---|---|
| C2 打开炉灶 → 把碗放到炉灶上 | 47/50 | 49/50 | 50/50 |
| C3 把酒瓶放到酒架上 → 打开中层抽屉 | 23/50 | 28/50 | 25/50 |
| C4 打开炉灶 → 打开中层抽屉 | 46/50 | 49/50 | 49/50 |

- GPT 比"超时即结束"的脚本多救回的回合，几乎都能由"超时后重下一次"这条规则得到；和这条规则比，没有可测出的差别。
- 换一种说法描述目标，第一条指令 40/40 选对；技能库做不到的目标（打开下层抽屉）10/10 回答 `cannot`。
- **完成标准**：上层凭画面做任务完成的最终判断，中间层的 `done` / `timeout` 只是对单条技能的自评。C3 里酒瓶常斜躺在酒架上，画面上看是"在架上"，LIBERO 的 `on` 谓词却不成立，所以评估同时报两个指标：谓词成功率（主指标）与按状态的成功率（第二指标）。例如种子 100 上 C3 为 38/50（谓词）与 49/50（按状态）。
- 提示词 v2（推翻中间层的信号时要明说、宣布完成前逐项核对子目标）让理由更透明，但决定与 v1 几乎逐个相同。费用约每回合 0.04 美元。

**已知局限**

- "把盘子推到炉灶前"在加物体增强后变差（71.5% 对 84.5%，各 400 回合），原因待查。
- 酒瓶常斜靠在酒架上（倾斜 59~74°），谓词不成立：中间层的放置精度不够。
- 只有一个正面相机：收尾时子目标常被机械臂挡住，上层无法用当前画面核对。

完整的实验记录（方法、对照、逐回合分析）在 [CLAUDE.md](CLAUDE.md)（中文）。

## 安装

```bash
conda create -n cerebel python=3.10
conda activate cerebel
# PyTorch、numpy、scipy、h5py、imageio、opencv-python，以及 LIBERO（含 robosuite、MuJoCo；参考官方仓库）
pip install transformers   # 计算 CLIP 指令编码
pip install openai pillow  # 大模型上层与交互模式（可选）
pip install -e .           # 可编辑安装，修改代码后无需重新安装
```

说明：
- `robosuite WARNING: No private macro file found`、`Local assets not found. Downloading...` 可忽略。
- 第一次导入 LIBERO 可能在终端询问数据集路径，直接回车即可。
- 输出重定向到文件时用 `python -u`，否则日志被缓冲。
- 大模型上层只从环境变量 `OPENAI_API_KEY` 读 key，不要写进代码或提交。
- pytest 启动时如果报第三方插件的错误，加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。

## 数据流水线

```bash
# LIBERO 官方下载脚本里的 utexas Box 链接已失效，需用 HuggingFace 镜像
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets

python scripts/extract_states.py         # 逐帧回放约 500 条示教，提取物体 / 设施 / 本体状态
python scripts/verify_extraction.py      # 用独立来源（XML 文本、原始记录）验证提取结果
python scripts/compute_split_points.py   # 任务 3 的切分点（上层抽屉 open 谓词第一次成立）
python scripts/encode_instructions.py    # CLIP 指令编码、同义改写、元素名字编码
python scripts/compute_start_regions.py  # 每条指令的起始区域（移位用）
python -u scripts/augment_fixtures.py    # A′：设施关节的反事实增强（约 2 分钟）
python -u scripts/augment_objects.py     # 物体状态增强（约 6 分钟）
python -m cerebel.data.libero_goal       # 数据集自检
```

LIBERO 原始 hdf5 **不含物体位姿**，只有图像和机器人状态。物体与设施状态要逐帧设置 79 维仿真 `states` 后读取（开环执行示教动作会累积误差）。设施（柜子、炉灶、酒架）的摆放不在 `states` 里，每条示教录制时的位置只记在它的 `model_file` 里，回放前必须先恢复。正确的训练配对是 `states[t]` ↔ `actions[t]`。

## 训练与评估

```bash
# 默认中间层：元素带名字 + A′ + 物体增强
python -u scripts/train_libero.py --out runs/libero/names_aug_objaug --object_names \
    --aug data/cerebel/libero_goal_states_aug.hdf5 data/cerebel/libero_goal_states_objaug.hdf5

# 逐条指令在 LIBERO 里评估：成功率、11×11 混淆矩阵、视频
python -u scripts/eval_libero.py --ckpt runs/libero/names_aug_objaug/ep0100.pt
```

100 个 epoch 在 RTX 4090 上约 22 分钟。

## 任务链

写死的上层依次下达两条原子指令，中间层执行：

```bash
python -m cerebel.runtime                # 自检（假环境 + 假策略）
python -u scripts/run_chain.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition
python -u scripts/run_chain.py ... --on_timeout reissue   # 超时后重下一次（大模型上层的对照）
```

链有任务 3（打开上层抽屉 → 把碗放进去）和 C1~C4。`--reposition` 在切换技能时先把机械臂移到下一个技能的起始区域。

## 大模型上层

```bash
export OPENAI_API_KEY=...
python -m cerebel.upper                  # 自检（不联网）
python -u scripts/run_upper.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition --episodes 50
```

上层只看到目标文字、技能库、中间层的事件和自己的画面，看不到计划、动作和数值状态。回答是结构化的 JSON：`instruct` / `continue` / `finish` / `cannot`。汇总里会报两种成功率、上层宣布完成的回合按两个标准的分类，以及上层推翻中间层信号的次数与理由。

### 交互模式

```bash
python -u scripts/chat_upper.py              # 实时窗口（正面 + 腕部相机）
python -u scripts/chat_upper.py --no_show    # 没有显示器时只存视频
```

在终端里用中文或英文输入目标，上层选择技能、指挥机械臂；执行完可以接着输入下一个，场景状态会保留。命令：`/reset [n]` 回到第 n 个官方初始状态，`/state` 打印仿真真值，`/help`，`/quit`；执行中按 Ctrl+C 中断当前目标。每个目标的决定、调用和费用记在 `runs/interactive/<时间>/session.jsonl`，视频在同目录的 `videos/`。交互模式调大了 LIBERO 的 1000 步上限，只用于演示，结果不能与官方评估比较。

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
- **token 接口**：72 维观测切成 objects（集合，4×9）、sites（集合，7×3）、fixture（4）、proprio（11）、instruction（CLIP 512 维）。按特征维 MinMax 归一化到 [-1, 1]，集合里的元素共享统计量；指令向量不归一化。可选给每个元素拼上名字的 CLIP 向量（`--object_names`）。
- **动作**（7 维，OSC 控制器）：Δ位置 3 + Δ朝向（轴角）3 + 夹爪 1（-1 张开，+1 闭合）。注意是**增量**而非绝对位置。

## 指令

任务 3 "open the top drawer and put the bowl inside" 是复合任务，在上层抽屉的 open 谓词第一次成立的那一帧切成两段："open the top drawer of the cabinet" 与 "put the bowl in the top drawer of the cabinet"。这样训练数据里"打开上层抽屉"结束的位置，与运行时完成判断放行的时刻是同一个定义。

结果：**11 条原子指令、550 个片段、59878 个训练窗口。**指令用冻结的 CLIP 文本向量；11 条指令之间最相似的一对（打开中层 / 上层抽屉）余弦相似度 0.987，所以现在的上层只从这 11 条标准指令里选。

## 目录结构

```
cerebel/
├── src/cerebel/
│   ├── config.py              # 超参数；数据路径基于项目根目录
│   ├── runtime.py             # 上层 ↔ 中间层的事件接口、中间层 Cerebel、停滞检测、移位、写死的上层
│   ├── upper/                 # 大模型上层 LLMPlanner 与模型客户端（OpenAI / 脚本 / 回放）
│   ├── interface/modality.py  # ModalitySpec：任意传感器模态 → token
│   ├── policies/diffusion/    # Transformer 扩散策略、去噪器、DDPM / DDIM 调度、1D U-Net
│   ├── data/                  # LIBERO-Goal 观测与 token 数据集、Push-T 数据集、归一化
│   └── envs/                  # 实时场景（读状态、BDDL 谓词、设施摆放）、录视频
├── scripts/                   # 数据流水线、训练、评估、任务链、大模型上层、交互模式、分析
├── tests/                     # 单元测试：python tests/<文件>.py 或 pytest tests/
├── test/                      # 探索与验证脚本
├── runs/                      # checkpoint 与日志，不进 git
├── data/                      # 不进 git
└── third_party/               # LIBERO、diffusion_policy 官方仓库，仅作参考，不进 git
```

`policies/diffusion` 也在 Push-T 上验证过（每个 checkpoint 200 回合：关键点版本成功率 25.0~31.5%，图像版本 45.5~55.5%）。

## 下一步

- **中间层放置精度**：酒瓶常斜靠在酒架上，谓词不成立。
- **单相机遮挡**：需要第二视角，或"退开"之类的技能。
- **"把盘子推到炉灶前"变差的原因**：目标区域不在观测里，策略可能借无关物体的位置当参照（待验证）。
- **方案 A vs. B**：给中间层全部物体 vs. 只给上层指定的"操作对象"与"目标位置"——检验分层分工是否可行。
- **感知噪声**：给真值位姿加噪声，包括模拟对称物体朝向的随机跳变。
- **语言与组合泛化**：同义改写的指令；训练中未出现的技能-对象组合（如"把奶酪放到炉灶上"）。
