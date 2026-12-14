# Cerebel：分层机器人控制系统的中间层

## 项目定位

Cerebel 是一个分层机器人控制系统的**中间层**，名字取自小脑（cerebellum）：把上层的意图转成协调、精确的动作。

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

**中间层不处理原始图像**，只接收"语言指令 + 数值状态 + 本体传感器"。

### 设计原则（重要，修改代码时必须遵守）

- **通用性优先于单个基准的成功率。**不为特定物体或特定仿真做手工特化。所有物体用同一种表示格式，
  任何能输出物体位姿的感知模块都应能直接接入。不要引入"按物体对称性选择不同表示"这类依赖先验知识的设计。
- **接口清晰、模块可替换。**上层、快感知、中间层通过固定接口连接。长期目标是开放、无垄断的机器人生态，
  用户可以自由选择上层模型。
- **语言用预训练编码器，而不是可学习的编号表。**中间层必须能理解措辞不同但意思相近的指令（上层生成的指令不会与训练数据一字不差）。
- **接触类传感器（触觉、力觉）将来直接接入中间层**，不经过上层；语义类传感器（视觉、语音）交给上层。

## 环境

- conda 环境 `cerebel`（Python 3.10，Ubuntu，RTX 4090）。不要用 `lerobot`、`fetch`、`py3.8` 等其他环境。
- 代码是可编辑安装的包：`pip install -e .`（`pyproject.toml` 指向 `src/`）。修改代码后无需重新安装。
- 包内模块用 `python -m cerebel.<模块>` 运行；导入写 `from cerebel.xxx import ...`。
- 可忽略的输出：`robosuite WARNING: No private macro file found`、`Local assets not found. Downloading...`。
- 第一次导入 LIBERO 可能在终端询问数据集路径，直接回车即可。
- 输出重定向到文件时用 `python -u`，否则日志被缓冲。
- 跑 pytest 要加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`：PYTHONPATH 里 ROS Humble 的 launch_testing 插件缺 `lark`，会让 pytest 启动失败。

## 目录结构

```
cerebel/
├── pyproject.toml
├── src/cerebel/
│   ├── config.py            # 超参数；ROOT = 项目根目录，数据路径基于它，不依赖当前工作目录
│   ├── interface/           # 导出 ModalitySpec
│   │   └── modality.py      # ModalitySpec + 各模态 tokenizer（lowdim / image / set）→ token 序列与 padding mask
│   ├── policies/diffusion/  # 导出 TransformerDiffusionPolicy、EMA
│   │   ├── policy.py        # TransformerDiffusionPolicy（compute_loss / predict_action）、EMA、AdamW 分组
│   │   ├── transformer.py   # 去噪器 ε_θ：编码器（观测自注意力）+ 解码器（动作自注意力、对观测交叉注意力）
│   │   ├── scheduler.py     # 余弦 DDPM 调度（训练）+ DDIM 采样（推理）
│   │   └── unet.py          # 1D 条件 U-Net（从 mini_dp 复制，条件维度是参数）
│   └── data/
│       ├── libero_goal.py   # 72 维观测、四元数→6D、任务 3 切分、窗口数据集
│       ├── pusht.py         # Push-T zarr 数据集（回合边缘重复首/末帧填充）
│       └── normalizer.py    # 按键 MinMax 到 [-1, 1]，随 state_dict 保存
├── scripts/
│   ├── extract_states.py    # 回放原始示教，提取物体/设施/本体状态
│   ├── analyze_states.py    # 数据统计（回合长度、物体位移、倾斜角、设施关节）
│   ├── train_pusht.py       # Push-T 训练（warm-up + 余弦学习率、EMA、梯度裁剪、可选环境评估）
│   └── eval_ckpt.py         # 用更多回合单独评估 Push-T checkpoint（从同目录导入 train_pusht）
├── tests/                   # 单元测试：python tests/<文件>.py 或 pytest tests/
│   ├── test_smoke.py                # Transformer 扩散策略（合成数据）+ Push-T 加载器
│   ├── test_scheduler_reference.py  # 新调度器与参考实现对照（调度数组逐位一致 + 三项数学自检）
│   └── reference/ddpm_minidp.py     # mini_dp 的 DDPM 调度器，仅作对照，不改
├── test/                    # 探索与验证脚本（不是单元测试）
├── runs/                    # checkpoint 与日志，不进 git
│   └── pusht/               # Push-T 基线：kp/、img/ 的 checkpoint 与训练/评估日志（见下文"Push-T 基线"）
├── data/                    # 不进 git
│   ├── LIBERO-datasets/libero_goal/*.hdf5   # 原始示教（HuggingFace: yifengzhu-hf/LIBERO-datasets）
│   ├── cerebel/libero_goal_states.hdf5      # extract_states.py 的输出
│   └── pusht/pusht/pusht_cchi_v7_replay.zarr  # Push-T 示教（Diffusion Policy 发布的数据）
└── third_party/             # 官方仓库，仅作参考，不进 git：LIBERO、diffusion_policy（Push-T 环境评估时加入 PYTHONPATH）
```

## 数据流水线

```bash
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets
python scripts/extract_states.py      # 约 500 条示教，逐帧 set_init_state 后读取状态
python scripts/analyze_states.py
python -m cerebel.data.libero_goal    # 数据集自检
```

LIBERO 官方下载脚本里的 utexas Box 链接已失效，必须用 HuggingFace 镜像。

## 关于 LIBERO 数据的已验证事实

- **原始 hdf5 不含物体位姿**：`obs/` 只有图像和机器人状态，物体与设施状态必须通过回放 `states` 提取。
- **`states`（79 维）**= time 1 + qpos 41（机械臂 7 + 夹爪 2 + 4 个自由物体×7 + 设施关节 4）+ qvel 37（7 + 2 + 4×6 + 4）。
- **时间对齐**：原始文件的 `obs[t]` 等于 `states[t+1]`（动作执行后的状态）。**正确的训练配对是 `states[t]` ↔ `actions[t]`**，
  已通过"设置 states[t]、执行 actions[t]、与 states[t+1] 比较"验证（残差约为单步运动的 1/10）。
  `extract_states.py` 的一致性检查已按此错开一步比较，10 个任务的末端位置偏差均在 0.47~0.76 毫米。
- **不能开环复现轨迹**：从初始状态依次执行示教动作会累积误差（控制器内部状态未恢复、版本差异）。逐帧设置状态则无误差累积。
- 数据由 LIBERO 早期版本录制（`env_args` 中的 bddl 路径以 `chiliocosm/` 开头）。

### 场景（LIBERO-Goal，10 个任务共用同一场景）

- 可移动物体（顺序固定）：`akita_black_bowl_1`、`cream_cheese_1`、`wine_bottle_1`、`plate_1`
- 设施：`wooden_cabinet_1`、`flat_stove_1`、`wine_rack_1`
- 设施关节（顺序固定）：上 / 中 / 下抽屉 `wooden_cabinet_1_{top,middle,bottom}_level`，范围 [-0.16, 0.01] 米，**负值为拉开**；
  炉灶旋钮 `flat_stove_1_button`，范围 [-0.005, 2.1] 弧度。
- 抽屉区域标记点随各自抽屉移动（拉开中层抽屉 0.16 → `middle_region` 沿 y 移动 0.16，其他不动）。
- 刚体位置是坐标系原点（柜子的各刚体都在同一点），**语义位置要用标记点**。
- 四元数为 **xyzw** 顺序（robosuite 约定）。

## 72 维观测布局（`data.libero_goal.build_obs`）

| 下标 | 内容 |
|---|---|
| 0–35 | 4 个物体，物体 i 占 [9i, 9i+9)：位置 3 + 6D 朝向 6 |
| 36–56 | 7 个标记点位置：柜顶、上/中/下抽屉区域、炉灶加热区、炉灶本体、酒架 |
| 57–60 | 设施关节：上抽屉、中抽屉、下抽屉、旋钮 |
| 61–63 | 末端位置 |
| 64–69 | 末端 6D 朝向 |
| 70–71 | 夹爪两指位置（约 0~0.04，0.04 为完全张开） |

- **6D 朝向** = 旋转矩阵前两列，连续且唯一（四元数有 ±q 双重覆盖与跳变）。已与 SciPy 对比验证（误差 1e-16）。
- 选择 6D 的依据：物体倾斜很大（碗 99 分位 27°、奶酪 36°、酒瓶 66°），不能只用 yaw；且不做物体特化。
- **归一化**：MinMax 到 [-1, 1]；范围 < 1e-4 的维度视为常数（当前数据集中 18 维），扩展为 ±1 避免放大浮点抖动。
- 动作 7 维：Δ位置 3 + Δ朝向（轴角）3 + 夹爪 1（-1 张开，+1 闭合），OSC 控制器。注意这是**增量**，与 Push-T 的绝对位置不同。

## 指令与任务切分

任务 3 "open the top drawer and put the bowl inside" 是复合任务，在**上抽屉首次达到该回合最终拉开量 90%** 时切成两段：
"open the top drawer of the cabinet" 与 "put the bowl in the top drawer of the cabinet"。
切分点平均在回合 29% 处（范围 19%~34%），切分时抽屉拉开约 14.4 厘米，夹爪是张开的（示教者用手指勾住把手拉，并未夹紧）。

结果：**11 条原子指令、550 个片段、59878 个训练窗口**。注意"开上抽屉"（2585 个窗口，约 59 步）比"开中抽屉"（6677 个窗口，约 141 步）短得多，两者示教风格差异大。

## Push-T 基线（Transformer 扩散策略）

`policies/diffusion` 的 Transformer 扩散策略在 Push-T 上的验证结果（合并进 `src/` 之前在 sandbox 中训练）。
用 `scripts/eval_ckpt.py` 评估 EMA 权重，每个 checkpoint **200 回合**（环境种子 100000~100199，采样种子默认 0）；
env = 每回合最大覆盖率的均值，成功率 ± 标准误 √(p(1-p)/n)。checkpoint 与日志在 `runs/pusht/`（不进 git）。

| 观测 | checkpoint | env | 成功率 |
|---|---|---|---|
| 关键点（9 个，set）+ agent_pos | `kp/ep0175` | 0.792 | 31.5% ± 3.3% |
| | `kp/ep0275` | 0.755 | 28.5% ± 3.2% |
| | `kp/ep0300` | 0.752 | 25.0% ± 3.1% |
| 图像 96×96 + agent_pos | `img/ep0200` | 0.908 | 45.5% ± 3.5% |
| | `img/ep0275` | 0.910 | 52.0% ± 3.5% |
| | `img/ep0300` | 0.896 | 55.5% ± 3.5% |

- 两个版本训练设置相同：300 epoch、batch 64、lr 1e-4（warm-up 1000 步 + 余弦衰减）、d=256、编码器 2 层 / 解码器 6 层、
  dropout 0.1、T=16 / To=2 / Ta=8、DDIM 10 步；图像版本开了 bf16（`--amp`），关键点版本没有。
- 合并进 `src/` 后用新包重跑 `kp/ep0300` 的 200 回合评估，结果完全一致（0.752 / 25.0%）。
- `runs/pusht/pusht_tdp/` 是更早一次图像训练，67 个 epoch 后中断，不是基线。

## 来自 mini_dp 的经验（同样适用于本项目）

- 不用训练 loss 选模型，看评估成功率（mini_dp 中 loss 持续下降但成功率约 2 万步后饱和）。
- 对比实验：只改一个变量，两边都用足够多的回合（≥200）并固定随机种子；扩散采样本身有随机性。
- 每个实验用新的 `output_dir`，不覆盖基线结果。
- 改了训练相关代码后先做过拟合测试（少量样本能否背下来）。
- 示教结尾的填充方式可能导致策略"停住不动"（mini_dp 中未验证的假设）。

## 代码约定

- 注释和 docstring 用中文，关键公式写在 docstring 里。
- 每个模块提供 `if __name__ == "__main__":` 自检。
- 原始数据只存原始量（四元数等），表示转换放在 `data/libero_goal.py`，方便更换表示而无需重新回放。
- `data/`、`outputs*/`、`runs/`、`third_party/`、`*.log`、`*.pt` 不进 git。

## 当前进度与下一步

- [x] 环境、场景探索、数据下载与回放提取、数据统计
- [x] 72 维通用观测、任务 3 切分、窗口数据集，打包为 `src/cerebel/`
- [ ] 预先计算 11 条指令的 CLIP 文本编码（512 维，冻结，训练时查表）
- [ ] `policy.py`：FiLM 条件 = 扩散步 256 + 观测 2×72 + 指令 512
- [ ] `train.py`、`evaluate.py`（评估需在环境中实时构建同样的 72 维观测，复用 extract_states 的读取逻辑）
- [ ] 复合任务链测试：上层给出两条原子指令，中间层依次执行任务 3

## 待做的实验（按设计原则排序）

- 方案 A（给全部物体）vs 方案 B（只给上层指定的"操作对象"与"目标位置"两个槽位）——检验分层分工是否可行
- 给真值位姿加噪声，包括模拟对称物体朝向的随机跳变——检验中间层对感知误差的鲁棒性
- 措辞不同的指令（同义改写）——检验语言泛化
- 训练中未出现的技能-对象组合（如"把奶酪放到炉灶上"）——检验技能复用