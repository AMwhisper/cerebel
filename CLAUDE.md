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

- conda 环境 `cerebel`（Python 3.10.22，Ubuntu，RTX 4090，驱动 580）。不要用 `lerobot`、`fetch`、`py3.8` 等其他环境。
- 代码是可编辑安装的包：`pip install -e .`（`pyproject.toml` 指向 `src/`）。修改代码后无需重新安装。
- 包内模块用 `python -m cerebel.<模块>` 运行；导入写 `from cerebel.xxx import ...`。
- 可忽略的输出：`robosuite WARNING: No private macro file found`、`Local assets not found. Downloading...`。
- 第一次导入 LIBERO 可能在终端询问数据集路径，直接回车即可。
- 输出重定向到文件时用 `python -u`，否则日志被缓冲。
- pytest 直接跑即可（`python -m pytest tests/`）。以前要加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`：终端自动 source 了 ROS Humble，
  PYTHONPATH 里 launch_testing 的 pytest 插件缺 `lark`，pytest 启动失败。现在 `~/.bashrc` 不自动 source ROS
  （2026-12-19 确认；需要 ROS 时在终端里手动 source），新开的终端激活 cerebel 后 PYTHONPATH 为空，不再需要这个变量
  （不加它跑 pytest，55 项通过）。
  旧写法仍然可用；在 source 过 ROS 的终端里仍要加。下文命令里的 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 保持原样。
- cerebel 环境设了 `PYTHONNOUSERSITE=1`（`conda env config vars set PYTHONNOUSERSITE=1 -n cerebel`，激活时生效）：
  看不到 `~/.local` 里的用户级包。
- **版本已锁定**（2026-12-19）：`environment.yml`（`conda env export --no-builds`，去掉 prefix 行）与 `requirements.lock.txt`
  （`PYTHONNOUSERSITE=1 pip freeze --all`）是同一组 179 个 pip 包，都去掉了 cerebel 自己、lerobot、opencv-python-headless；
  pip、wheel 由 conda 装。`pyproject.toml` 的依赖只写宽松的下限（核心 + 可选的 libero / train / upper / pusht / dev），精确版本以锁文件为准。
- opencv：opencv-python-headless 只有 lerobot 声明依赖（pipdeptree 查过），cerebel 不用 lerobot；robosuite、hf_libero 依赖 opencv-python。
  两个包往同一个 `cv2/` 目录写文件，所以锁文件只留 opencv-python（5.1.0.95）。现在的 `cerebel` 环境里 lerobot 和 headless 还在，没有动。
- torch 2.10.0 来自 PyPI：Linux 版自带 CUDA 12.8（依赖 15 个 nvidia-* 包），不需要 download.pytorch.org 的源；
  要别的 CUDA 版本时换成 `--index-url https://download.pytorch.org/whl/cuXXX`，那是另一份构建，不保证逐位相同。
- `~/.local` 里有用户级的包（mcap、mcap-ros2-support、zstandard，给 ROS 用的）；环境设了 `PYTHONNOUSERSITE=1`，激活后看不到它们。锁文件不含它们，cerebel 也不用。
- `CEREBEL_ROOT`：设了（非空）就用它作项目根目录 `config.ROOT`，否则是 `src/` 的上一级（默认不变，`tests/test_config.py`）。
  只影响由 `config.ROOT` 推出的路径；很多脚本的默认参数是相对当前目录的 `data/...`、`runs/...`，脚本仍要在项目根目录运行。
- 静态检查：`python -m ruff check .`（`pyproject.toml` 里规则只选 F，即 pyflakes：未定义的名字、没用到的导入 / 变量等；
  排除 third_party、runs、data、tests/reference）。不用 `ruff format`，不改代码风格。

**按锁文件重建环境**（不做 Docker）
```bash
conda env create -n cerebel -f environment.yml      # Python 3.10.22 + 全部 pip 包（版本与 requirements.lock.txt 相同）
conda env config vars set PYTHONNOUSERSITE=1 -n cerebel   # 不让 ~/.local 里的用户级包混进来（重新激活后生效）
conda activate cerebel
pip install -e . --no-deps                          # 只装 cerebel 自己，不让 pip 改依赖
# 不用 conda 时：Python 3.10 环境里 pip install -r requirements.lock.txt && pip install -e . --no-deps
```
重建后核对（新环境的 python 记为 `$PY`；不激活环境直接用 `$PY` 时，conda 的环境变量不生效，要自己设 `PYTHONNOUSERSITE=1`）：
```bash
$PY -m pip freeze --all      # 去掉 cerebel、pip、wheel 后应与 requirements.lock.txt 逐行相同（包名的 - / _ 写法可能不同）
$PY -m pip check             # 无报错
$PY -m cerebel.runtime && $PY -m cerebel.upper && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest tests/
PYTHON=$PY scripts/refactor/run_golden.sh runs/refactor_golden/<名字> && PYTHON=$PY scripts/refactor/check_golden.sh runs/refactor_golden/ref runs/refactor_golden/<名字>
PYTHON=$PY scripts/refactor/train_smoke.sh runs/refactor_golden/train_<名字> && $PY scripts/refactor/train_trace_diff.py runs/refactor_golden/train_ref runs/refactor_golden/train_<名字>
```
- 2026-12-19 按上面的步骤新建 `cerebel_rebuild`（`PYTHONNOUSERSITE=1`）：freeze 与锁文件逐行相同，`pip check` 通过；
  pytest 55 项、自检、脚本导入、ruff 都通过；摘要 10 组与 `ref` 逐步相同、训练冒烟与 `train_ref` 逐位相同
  （参考是重构前的代码在原环境里录的）。说明库版本相同时，换一个新建的环境结果不变。核对完已删除这个环境。
- LIBERO 的资源在 `~/.cache/libero/assets`，新环境第一次导入时找到已有的就不再下载。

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
│   ├── demogen/             # 示教生成 v2（见"示教生成 v2"）：design.py（冻结的设计：事件、过渡窗口、偏移轨迹）、stats.py（P1 的统计）、sources.py（来源示教，P3）、labels.py（命令与两种标签）、replay.py（闭环重放与筛选，P2、P4；P2.6-C 的截段起点与完整快照；P4b 的逐步决定命令的重放；G1 的接触边界 k）、fidelity.py（P2.5 忠实度对照）、onestep.py（P2.6 第二轮的单步检验）、pause.py（P4b 的暂停式推进）
│   ├── provenance.py        # 训练产物的来源信息（只用标准库）：git 提交号、未提交改动的 diff 与哈希、environment.yml 的哈希、命令行；数据文件的哈希、划分清单的哈希
│   ├── runtime/             # 运行时：中间层与运行循环（不依赖上层）；公开名字都从 cerebel.runtime 导入；python -m cerebel.runtime 自检
│   │   ├── middle.py        # 中间层 Cerebel（满足 MiddleLayer：act → 动作命令、observe → 事件、status() 快照、check_first）
│   │   ├── stall.py         # StallDetector 与停滞检测的默认参数
│   │   ├── reposition.py    # Repositioner：移到起始区域的固定末端增量动作（EefDelta，米 / 弧度）
│   │   └── loop.py          # run_episode：上层、中间层、控制适配层、环境的同步循环；循环持有环境最新返回的状态
│   ├── upper/               # 上层（满足 Planner）：scripted.py（写死的 ScriptedPlanner：前置条件、超时后重下）、LLMPlanner、模型客户端（OpenAI / 脚本 / 回放）、eyes.py（Eyes：上层的画面）；python -m cerebel.upper 自检
│   ├── obs/
│   │   └── libero_goal.py   # 观测定义（运行时与训练数据共用）：四元数→6D、72 维 build_obs、token_specs / split_obs / token_obs、ObsHistory、元素名字、mean_quat
│   ├── interface/           # 导出 ModalitySpec
│   │   └── modality.py      # ModalitySpec（含 normalize / min_range / norm_dims）+ 各模态 tokenizer（lowdim / image / set）→ token 序列与 padding mask
│   ├── policies/
│   │   ├── loading.py       # build_policy（训练与评估共用，结构一致）、load_policy（按 checkpoint 重建并载入 EMA 权重）
│   │   ├── normalizer.py    # 按键 MinMax 到 [-1, 1]（按特征维，set 元素共享），常数维度居中，可选 min_range，随 state_dict 保存（策略自带的归一化器）
│   │   └── diffusion/       # 导出 TransformerDiffusionPolicy、EMA
│   │       ├── policy.py    # TransformerDiffusionPolicy（compute_loss / predict_action）、EMA、AdamW 分组
│   │       ├── transformer.py   # 去噪器 ε_θ：编码器（观测自注意力）+ 解码器（动作自注意力、对观测交叉注意力）
│   │       ├── scheduler.py # 余弦 DDPM 调度（训练）+ DDIM 采样（推理）
│   │       └── unet.py      # 1D 条件 U-Net（从 mini_dp 复制，条件维度是参数；Push-T 遗留，见"Push-T 基线"）
│   ├── data/
│   │   ├── libero_goal.py   # 训练数据：任务 3 切分、窗口切分、LiberoGoalTokenDataset（token 接口）、反事实变体的读取；观测函数取自 cerebel.obs，任务常量取自 envs.libero.specs
│   │   └── pusht.py         # Push-T zarr 数据集（回合边缘重复首/末帧填充；Push-T 遗留）
│   ├── evaluation/          # 评估：可以依赖训练数据和环境的对象表；中间层和上层不依赖它
│   │   ├── chains.py        # CHAINS（任务 3、C1~C4）、RESTORE、episode_key、stage_stats、intervened
│   │   ├── diagnostics.py   # 诊断用的观测变换及其数据规则（--zero_knob、--reset_unmoved、--reset_unmoved_objects）
│   │   ├── metrics.py       # 按状态的成功（HIGH_Z、STATE_CHECKS）、上层宣布完成的分类（finish_class）、推翻中间层信号的统计（overrides）
│   │   ├── contacts.py      # 接触记录的整理（第一次接触、部件）、早接触门槛 EARLY
│   │   ├── failures.py      # C3 第二步的逐回合统计与失败分类（c3_world、traj_classify 共用）
│   │   └── follow.py        # 位置扰动下的指标（只用 numpy）：保持率、位置响应 G / S / E_follow / e_⊥、McNemar 与聚类符号翻转、配对聚类自助法；实验 3c 的报告
│   └── envs/
│       ├── libero/          # LIBERO-Goal 环境：Scene 协议的实现；唯一 import LIBERO / robosuite / MuJoCo 的地方（按需载入）
│       │   ├── scene.py     # LiberoGoalScene（reset / step / state / render / check、state_spec / control_spec、horizon）、read_state、逐步摘要 CEREBEL_TRACE
│       │   ├── specs.py     # 物体 / 标记点 / 设施关节的名字与顺序、任务 3 的切分常量、11 条原子指令的完成谓词（instruction_specs）
│       │   ├── fixtures.py  # 设施摆放：从示教的 model_file 读出、放回
│       │   ├── physics.py   # LIBERO / MuJoCo 专用离线工具的入口（scene.physics）：提取、增强、接触统计用
│       │   ├── probes.py    # 评估方的只读记录：机械臂–设施接触、把手、目标抽屉、路线几何、抓取判断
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
│   ├── train_libero.py      # LIBERO-Goal 训练（token 接口；按指令统计验证 loss；不做环境评估）
│   ├── eval_libero.py       # 在 LIBERO 环境中逐条指令评估 checkpoint：成功率、平均步数、11×11 混淆矩阵、视频、JSON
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
│   ├── demogen.py           # 示教生成 v2 的各阶段（p1 / p3 / p2 / p25 / p26 / p26b / p26c / p4 / p4b / g1 / g2a）→ runs/demogen/<阶段>/（g2a → runs/demogen/g2_audit/）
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
│   ├── test_follow.py               # 位置扰动下的指标：G / S / E 的计算、无关物体、保持率、McNemar 与符号翻转、配对聚类自助法、确定性检查
│   ├── test_substeps.py             # 按控制模式保持（scene.hold）、子步记录器：开关不改变轨迹、记录的步号与类别（需要 LIBERO）
│   ├── test_demogen.py              # 示教生成 v2：窗口长度、偏移轨迹、事件与过渡窗口、P1 统计；真实数据上的 β 与 P3 计数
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

## 分层与接口（2026-12 结构重构第 1、2 阶段）

目标：分层清楚、方便打包、方便适配不同的仿真环境；以后接 ROS2 只作为可替换的传输层之一，不进入核心。

```
上层 Planner ── Command ──▶ 中间层 MiddleLayer ── 动作命令 ──▶ 控制适配层 ──▶ 环境 Scene
     ▲                          │    ▲                                              │
     └────────── Event ─────────┘    └────────── State（环境最新返回的状态）◀───────┘
运行循环 cerebel.runtime.run_episode 把四者连起来；评估（cerebel.evaluation）在循环外读记录。
```

**数据类型**（`cerebel/protocols.py`，只依赖 numpy）
- `State`：环境 → 中间层的数值状态。固定的键 `obj_pos`、`obj_quat`（xyzw）、`site_pos`、`fixture_qpos`、`eef_pos`、`eef_quat`、
  `gripper_qpos`，单位米 / 弧度；可以有额外的键（以后的力、触觉），中间层用哪些由策略的 `ModalitySpec` 决定。
- `StateSpec`：物体、标记点、关节的名字与顺序、关节类型、坐标系（现在一律世界系）、机器人基座位姿
  （只记录，为以后的基座坐标系、跨机械臂留位置）。
- `ControlSpec`：控制规格——`kind`（`eef_delta`：归一化的末端增量；`eef_target`：末端目标位姿）、`dim`、`pos_scale` / `rot_scale`
  （命令 1.0 对应的米 / 弧度）、`rot_frame`（eef_delta：增量所在的坐标系；eef_target：目标位姿所在的坐标系）、`gripper`（张开, 闭合）、
  `hz`、`limit`（每维的取值范围，超出由环境截断）、`rot_repr`（`axis_angle` / `rot6d`）。环境的控制空间和策略的动作空间都用它描述。
- `StateSpec.tcp_offset`（xyzw）：控制器跟踪的 TCP 朝向相对于 `eef_quat` 那个刚体的固定旋转（`eef_pos` 已经是 TCP 的位置），
  对应真实机械臂控制器里配置的 TCP 偏移；LIBERO 的 Panda 是绕 z 轴 −90°（`specs.TCP_OFFSET_QUAT`，见"EefTarget 第 1 步"）。
- 动作命令：`PolicyAction`（策略动作空间里的向量）、`EefDelta`（米 / 轴角弧度 / 夹爪 [-1 张开, +1 闭合]，带 `frame`）、
  `EefTarget`（末端目标位姿：位置米、朝向 xyzw、夹爪，基座系，末端的约定与 State 相同）。
- **`EefTarget` 采用机器人基座系（`frame = "base"`）**：2026-12-19 定。理由：对接真实机械臂与 ROS2 时的通行约定
  （机械臂控制器、MoveIt 等都以基座系给目标）。`EefTarget.frame` 默认 `base`，其他坐标系由适配层报错。环境接受基座系目标
  （`LiberoGoalScene(control="absolute")`），基座 → 世界、手部刚体 → TCP 的换算都在环境里（见"EefTarget 第 1 步"）。
  - 核对（2026-12-19，三个独立来源一致）：LIBERO-Goal 的基座 `robot0_base` 是世界的直接子刚体，位置 (−0.66, 0, 0.912) 米、
    朝向为单位四元数（与世界系平行）；4 个任务 × 3 个种子 reset 后的 `data.xpos / xquat`、只用 `model.body_pos / body_quat` 算出的位姿、
    50 条示教 `model_file` XML 里记录的位姿，与 `StateSpec` 完全相同。每回合固定（reset 只随机放设施，不动基座）。
  - OSC_POSE 的事实（robosuite 1.4，`robosuite/controllers/osc.py` 的 `set_goal`、`utils/control_utils.py` 的
    `set_goal_position / set_goal_orientation`、`controllers/config/osc_pose.json`；LIBERO 用默认配置，
    `libero/libero/envs/env_wrapper.py` 里 `load_controller_config(default_controller="OSC_POSE")`）：
    - 增量模式（`control_delta: true`，示教 `env_args` 里也是这个配置）：动作先截断到 [-1, 1]，再线性缩放到 ±0.05 米 / ±0.5 弧度
      （`base_controller.scale_action`）；目标位置 = **当前实际末端位置** + Δ，目标朝向 = R(Δ轴角) · **当前实际末端朝向**
      （世界系左乘）。都相对当前实际位姿，不是相对上一步的目标；旋转增量恰好全为 0 时目标朝向不更新（沿用上一步的目标）。
      位姿都是世界系（`site_xpos / site_xmat`，末端标记点 `gripper0_grip_site`）。目标在每个策略步（20 Hz）设一次，之后的仿真子步只跑控制器；
      没有插值器（`interpolation: null`），也没有位置 / 朝向限幅（`position_limits / orientation_limits: null`）。
    - 绝对模式：`control_delta: false`。输入 [世界系位置 3, 世界系朝向轴角 3]（+ 夹爪 1），不缩放、不截断。LIBERO 的 `ControlEnv`
      没有开放这个参数；可选的开法：构造环境前改 `load_controller_config` 的结果，或者改 `robot.controller_config["control_delta"]`
      后 reset（控制器在每次 `robot.reset` 时按这个配置重建，`robosuite/robots/robot.py`）。
  - 示教 hdf5 里可用来核对的量：`obs/ee_pos`（世界系，3）、`obs/ee_ori`（轴角，3）、`obs/ee_states`（= ee_pos + ee_ori）、
    `obs/joint_states`（7）、`obs/gripper_states`（2）、`robot_states`（9 = 夹爪 2 + 末端位置 3 + 末端四元数 xyzw 4）、`actions`、`states`；
    `obs[t]` 是执行动作 t 之后的量（见"关于 LIBERO 数据的已验证事实"）。**没有记录控制器的目标位姿**，要从动作和当时的实际位姿按上面的公式重算。
- `Event`、`Command`、`CONTINUE`：上层与中间层之间的消息（字段见"事件接口"）；`MiddleStatus`：中间层的状态快照。

**三个协议**（`typing.Protocol`，结构化类型：满足就能替换，不需要继承）
- `Scene`（环境）：`name`、`state_spec`、`control_spec`、`cameras`、`capabilities`（可选的能力报告，现在为空）；
  `reset(init, seed, **options)`、`step(command)`、只读的 `state()`、`skill_goals()`、`check(goal)`（评估用的真值，真实环境可以没有）、
  `render(camera, size)`、`close()`。步数上限由环境实现管理（LIBERO：`horizon`，含落稳的 10 步），超过后 `step` 抛异常
  （robosuite 的 `ValueError`），不静默继续。实现：`cerebel.envs.libero.LiberoGoalScene`；LIBERO 专用的部分
  （设施摆放、`set_state`、`physics`）不属于协议。
- `Planner`（上层）：`start(task)`、`on_event(ev)`、`on_tick(step)` → `Command`，以及 `trace`。实现：`ScriptedPlanner`、`LLMPlanner`（都在 `cerebel.upper`）。
- `MiddleLayer`（中间层）：`reset`、`set_instruction`、`act() → 动作命令`、`observe(state) → Event 或 None`、`status() → MiddleStatus`、
  `step`。实现：`Cerebel`。

**控制适配层**（`cerebel/control.py`，`ControlAdapter(策略的规格, 环境的规格, 环境的状态规格)`）
- `PolicyAction`：两个规格完全相同时原样返回同一个数组（不做任何运算，逐位不变）；只有尺度不同的末端增量空间之间按尺度换算；
  增量动作 → 目标位姿环境：用当前状态换算成基座系目标（`cerebel.actions.delta_target`，旋转全零沿用上一次的目标）；
  10 维 6D 目标动作（`EEF_TARGET_ACTIONS`）→ 解码成目标位姿。
- `EefDelta`：增量环境换算成 `[dpos / pos_scale, drot / rot_scale, 夹爪]`；目标位姿环境用当前状态换算成目标。
- `EefTarget`：必须在基座系；目标位姿环境直接给；增量环境还没有实现，报错。
- 夹爪约定不同：线性映射（张开对张开、闭合对闭合）；控制频率不同、其他坐标系、其他控制方式：报错（还没实现）。
- 适配层有状态（上一次给出的目标朝向），每回合 `reset()` 或新建。
- 超出 [-limit, limit] 的命令：适配层不截断，只统计（命令数、超出的命令数、最大绝对值），运行入口写进每个回合记录的 `control` 字段。
- `LIBERO_OSC_ACTIONS`：增量动作的空间（旧 checkpoint 没有记录动作空间，按它处理）；`EEF_TARGET_ACTIONS`：基座系 10 维目标动作。
  新训练的 checkpoint 记录 `action_space`，`policies.loading.policy_action_spec` 据此给适配层。

**状态只有一个来源：环境。**运行循环持有环境最新返回的状态，交给中间层（`observe`）和适配层；运行入口的记录也用这一份
（或 `Scene.state()`）。中间层不对外提供状态，记录要用的中间层信息取 `status()` 快照。

**完成标准**：上层是任务完成的最终裁判，中间层的 done / timeout 只是对单条技能的自评（设计决定见"上层（大模型）"一节开头）。

**依赖规则**（`tests/test_layering.py` 强制：每个模块在新进程里单独导入，检查载入了哪些模块）
- `protocols`、`control`：只依赖 numpy / typing，连 torch、scipy 都不载入。
- `provenance`（训练产物的来源信息）：只用标准库，连 numpy 都不载入。
- `runtime`、`upper`（含 `eyes`）、`obs`、`policies`（`loading`、`normalizer`）：可以用 torch，不载入 LIBERO / robosuite / MuJoCo / h5py / rclpy、
  训练数据 `cerebel.data`、环境 `cerebel.envs`。策略不依赖任何数据模块：归一化器是策略自己的（`policies/normalizer.py`）。
- `runtime` 只有中间层和运行循环，不载入上层 `cerebel.upper`；写死的上层 `upper.scripted` 只依赖 protocols，连 torch 都不载入。
  （`python -m cerebel.runtime` 的自检用 ScriptedPlanner 驱动循环，自检脚本可以同时用两层。）
- `cerebel.envs.libero`：导入包不载入 LIBERO（场景按需加载，PEP 562），整个包不依赖 `cerebel.data`。
- `cerebel.data.libero_goal`：从 `envs.libero.specs` 取任务常量，但不载入 LIBERO。
- `evaluation` 的 chains / metrics / contacts / failures：不载入 LIBERO，可以离线分析已有结果。
- 运行入口（run_chain、run_upper、chat_upper、eval_libero）之间不互相 import，共享的代码在包里；脚本里不直接碰 LIBERO 内部
  （`scene.env.env`、控制器、`sim.render` 等），LIBERO / MuJoCo 专用的离线工具经 `scene.physics`。
  分析脚本之间也不互相 import（共享的放进 `evaluation`、`obs`）；唯一的例外是 Push-T 遗留的 `eval_ckpt.py` → `train_pusht.py`。

第 2 阶段（2026-12-19）删除了兼容层（`cerebel.envs.libero_goal`，以及 `cerebel.data.libero_goal` 重新导出的观测函数和任务常量），
旧的导入路径不再可用。

## 重构核对工具（`scripts/refactor/`）

改代码时证明"默认设置下逐回合不变"的工具。结构重构第 1 阶段（C0~C5b）、第 2 阶段（D1~D5）的每个提交都用它们核对，
两个阶段最后的完整验收都是 8 组各 50 回合逐回合相同、训练冒烟逐位相同。

```bash
CEREBEL_TRACE=/tmp/a.trace python -u scripts/run_chain.py ...                        # 逐步摘要（默认关）
python scripts/refactor/trace_diff.py <参考.trace> <新.trace> [...]                   # 逐步对比，报告第一处不同
scripts/refactor/run_golden.sh runs/refactor_golden/<名字>                            # 录 10 组短运行的摘要
scripts/refactor/check_golden.sh runs/refactor_golden/ref runs/refactor_golden/<名字>   # 逐组对比
scripts/refactor/train_smoke.sh runs/refactor_golden/<训练名字>                       # 训练冒烟（300 步，两组）
python scripts/refactor/train_trace_diff.py runs/refactor_golden/train_ref runs/refactor_golden/<训练名字>   # 默认逐位比较
```

- 逐步摘要：设置 `CEREBEL_TRACE=<文件>` 后，`LiberoGoalScene` 的 reset / step 每一步追加一行：送进环境的动作（float64）与之后
  读出的状态的 sha256 前 16 位（dtype、形状、字节都算进去）。不设时什么都不做。`trace_diff.py` 报告第一处不同在第几个回合、
  第几步、是动作还是状态。
- `run_golden.sh` 的 10 组：run_chain 的 C1~C4、C3 超时后重下、任务 3、两种诊断用观测变换（`--reset_unmoved`、
  `--reset_unmoved_objects`），run_upper 脚本客户端 C1，eval 三条指令（#0、#4、#6）。Python 默认用当前环境的 `python`，
  也可以用环境变量 `PYTHON` 指定。
- `train_smoke.sh`：固定种子训练 300 步，不加增强、加 A′ + 物体变体两组；`train_libero.py --max_steps --loss_trace` 记下
  10 个归一化缓冲区、每步 loss、验证 loss、最终 policy / EMA 权重的摘要。`train_trace_diff.py` 默认逐位比较，
  `--rtol / --atol` 可改成容差。
- 逐回合对照：`run_chain.py`、`run_upper.py`、`eval_libero.py` 都有 `--compare_to <另一次的 results.json>`。
- 确定性（这台机器、这个环境）：摘要两次录制逐位相同；GPU 上的训练冒烟也逐位确定。
- 参考：`runs/refactor_golden/ref`（摘要）与 `train_ref`（训练冒烟），用重构前的代码录制；不进 git，仓库外另有备份。

**以后改动时的核对流程**
1. 改之前在当前提交上录参考：`run_golden.sh`，涉及训练时再跑 `train_smoke.sh`。
2. 每个提交之后重录并对比（`check_golden.sh`、`train_trace_diff.py`），默认要求逐步、逐位相同。
3. 只改结构的提交（搬代码、改接口）再加一项：两次短运行的 results.json 去掉输出路径和耗时后，逐字段相同。
4. 有意改变行为的提交：摘要必然不同，改用 50 回合的 `--compare_to` 逐回合对照，把不同的回合和原因写清楚。

## 数据流水线

```bash
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets
python scripts/extract_states.py      # 约 500 条示教：按 model_file 恢复设施摆放，再逐帧 set_init_state 后读取状态
python scripts/verify_extraction.py --old <旧数据>  # 独立来源验证（见"设施摆放"）
python scripts/compute_split_points.py  # 任务 3 切分点 → libero_goal_states.hdf5 的 split_frame 属性
python scripts/check_libero_scene.py  # 场景适配检查（--skip_basic 跳过检查 1、2）
python scripts/encode_instructions.py # CLIP 指令 / 改写 / 元素名字编码
python scripts/compute_start_regions.py  # 每条指令的起始区域 → start_regions.json（只用训练集片段）
python -u scripts/augment_fixtures.py    # A′ 反事实增强 → libero_goal_states_aug.hdf5（只用训练集片段，约 2 分钟）
python -u scripts/augment_objects.py     # 物体状态增强 → libero_goal_states_objaug.hdf5（只用训练集片段，约 6 分钟）
python scripts/filter_object_variants.py --out data/cerebel/libero_goal_states_objaug_loo_combo.hdf5 --instructions "open the middle drawer of the cabinet"   # 留一法：组合
python scripts/filter_object_variants.py --out data/cerebel/libero_goal_states_objaug_loo_state.hdf5   # 留一法：状态
python scripts/analyze_states.py
python -m cerebel.data.libero_goal    # 数据集自检（含 token 接口）
```

LIBERO 官方下载脚本里的 utexas Box 链接已失效，必须用 HuggingFace 镜像。

**重新提取任务 3 后必须重跑 `compute_split_points.py`**：`extract_states.py` 重新处理某个任务时会删掉整个组，
`split_frame` 属性随之丢失，`load_segments` 会静默退回旧的 90% 规则。

## 关于 LIBERO 数据的已验证事实

- **原始 hdf5 不含物体位姿**：`obs/` 只有图像和机器人状态，物体与设施状态必须通过回放 `states` 提取。
- **`states`（79 维）**= time 1 + qpos 41（机械臂 7 + 夹爪 2 + 4 个自由物体×7 + 设施关节 4）+ qvel 37（7 + 2 + 4×6 + 4）。
- **时间对齐**：原始文件的 `obs[t]` 等于 `states[t+1]`（动作执行后的状态）。**正确的训练配对是 `states[t]` ↔ `actions[t]`**，
  已通过"设置 states[t]、执行 actions[t]、与 states[t+1] 比较"验证（残差约为单步运动的 1/10）。
  `extract_states.py` 的一致性检查已按此错开一步比较，10 个任务的末端位置偏差均在 0.47~0.76 毫米。
- **不能开环复现轨迹**：从初始状态依次执行示教动作会累积误差（控制器内部状态未恢复、版本差异）。逐帧设置状态则无误差累积。
- 数据由 LIBERO 早期版本录制（`env_args` 中的 bddl 路径以 `chiliocosm/` 开头）。

### 设施摆放（重要）

- **设施（柜子、炉灶、酒架）的摆放不在 `states` 里。**LIBERO 每次 `env.reset()` 都在 BDDL 给定的区域内随机放置它们
  （x、y 各约 ±1 厘米，改的是根刚体 `*_main` 的 `model.body_pos / body_quat`），`set_init_state` 只设置 qpos/qvel，不会恢复。
  录制时的实际位置只记在每条示教的 `model_file`（MuJoCo XML，`data/demo_k` 的属性）里。
- **回放示教之前必须先按该示教的 `model_file` 恢复设施摆放**（`LiberoGoalScene.use_demo_fixtures`，
  或 `apply_fixture_placement(env, demo_fixture_placement(env, model_file))`），再 `set_state`。
  `extract_states.py`、`compute_split_points.py`、`check_libero_scene.py`、`render_demo.py`、`test_libero_eval_obs.py` 都这样做。
- **v1 数据（`libero_goal_states_v1_fixed_placement.hdf5`）没有这一步**：每个任务只 `seed(0)` + 一次 reset，
  全部 500 条示教用的是同一个摆放（静态标记点在所有示教之间完全不变）。与录制时的真实位置相比，
  设施根刚体平均偏 12 毫米、最大 25 毫米；标记点每条示教的平均偏差为 12.4 毫米（最差的示教 21.6 毫米）。
  这就是 v1 里 18 个"常数维度"的来源。
- 重新提取（v2）的验证（`scripts/verify_extraction.py`）：
  - 来自 states 的量（物体位姿、设施关节、末端、夹爪）和动作与 v1 逐位相同；
  - `site_pos` 与直接从 XML 文本算出的位置（沿刚体链组合 pos/quat，抽屉区域加滑动关节位移，不经过 LIBERO/MuJoCo）
    一致到 0.0000 毫米；静态标记点在不同示教之间的 xy 极差约 20 毫米（v1 为 0）；
  - 末端与原文件 `obs/ee_pos`（错开一步）的偏差最大 0.761 毫米，与 v1 相同。
- 设施位置不影响 open 谓词（只看抽屉关节）：v2 的 50 个 `split_frame` 与 v1 完全相同。
- v2 中剩下的常数维度只有 **7 个：7 个标记点的 z 坐标**（设施只在桌面上平移）。

### 场景（LIBERO-Goal，10 个任务共用同一场景）

- 可移动物体（顺序固定）：`akita_black_bowl_1`、`cream_cheese_1`、`wine_bottle_1`、`plate_1`
- 设施：`wooden_cabinet_1`、`flat_stove_1`、`wine_rack_1`
- 设施关节（顺序固定）：上 / 中 / 下抽屉 `wooden_cabinet_1_{top,middle,bottom}_level`，范围 [-0.16, 0.01] 米，**负值为拉开**；
  炉灶旋钮 `flat_stove_1_button`，范围 [-0.005, 2.1] 弧度。
- 抽屉区域标记点随各自抽屉移动（拉开中层抽屉 0.16 → `middle_region` 沿 y 移动 0.16，其他不动）。
- 刚体位置是坐标系原点（柜子的各刚体都在同一点），**语义位置要用标记点**。
- 四元数为 **xyzw** 顺序（robosuite 约定）。

### 实时场景与完成判断（`envs/libero/scene.py`）

- `read_state()`（`envs/libero/scene.py`）是唯一的状态读法：运行时的 `LiberoGoalScene.step` / `reset`，以及 `extract_states.py`
  提取训练数据（经 `LiberoGoalScene.set_state`）都用它；物体、标记点、关节顺序与 72 维布局一致。
- 完成判断 `check(predicates)` 直接调用 LIBERO 的 BDDL 谓词实现（`_eval_predicate`），不手写阈值，成功的定义与官方基准一致。
- **任务 3 的 BDDL 目标只有 `['in', 碗, 上层抽屉区域]`，没有 open。**拆出来的"打开上层抽屉"用显式的
  `OPEN_TOP_DRAWER = [['open', 'wooden_cabinet_1_top_region']]`（仿照任务 0 的写法），判断仍由 LIBERO 的 open 实现完成。
- LIBERO 判断抽屉"打开"的门槛约为**拉开 14 厘米**（完全拉开 16 厘米），上、中层一致。
- **`check()` 遇到空谓词列表会报错**：`all([])` 恒为真，曾导致检查结果完全失真（什么都没检查却判成完成）。
- `scripts/check_libero_scene.py`（v2 数据）的检查 1、2 已全部通过：状态一致性 7 项差异均为 0；10 个任务的目标谓词均正确
  （示教第一帧为假、最后一帧为真）。注意检查 1 两边用的是同一套读取代码，只能证明一致，不能证明正确（见"验证原则"）。
- **LIBERO 环境累计 1000 步后必须 `env.reset()`**：`ControlEnv` 的 `horizon=1000`、`ignore_done=False`，
  只有 reset 才清零步数，否则之后的 `step` 会报错。`LiberoGoalScene.reset()` 每个回合都先 `env.reset()`
  （`hard_reset=True` 会重建仿真，所以不要长期持有旧的 `env.env.sim`；`VideoRecorder` 每帧重新取）。
- **每个评估回合用自己的种子**：reset 用全局 numpy 随机数放置设施，不设种子时回合结果取决于之前跑过什么
  （同一回合单独跑和接在别的指令后面跑，结果不同）。`reset(flat_state, seed=...)` 先 `env.seed(seed)`。
- 从示教中间的状态开始（如 split_frame）时还要恢复该示教的设施摆放（`reset(..., fixtures=...)`）：
  随机摆放下手指与抽屉把手最深穿透 11 毫米（50 条中 13 条超过 2 毫米），恢复后最深 0.18 毫米。
- `try_check(predicates)`：谓词引用了本任务 BDDL 没定义的物体或区域时返回 None（LIBERO 抛 `KeyError`）。
  实际上 LIBERO-Goal 每个任务的 BDDL 都定义了全部区域，11 条指令的谓词在任何场景里都能计算。
- **"保持"按控制模式执行**（2026-12-19，示教生成 v2 · P0）：`hold(n)` 执行 n 步不动、夹爪张开——增量模式发 NOOP（与以前的
  `step(NOOP)` 逐位相同），绝对模式发 `_hold` 的保持目标（robosuite 的世界系命令，直接给 `env.step`，不再做基座 → 世界变换）。
  落稳步数是参数：`reset(..., settle=None)`（None = 构造时的 `settle_steps`，默认 10）、`choose_displacement(..., settle=10, reset_settle=None)`；
  两种模式相同。以前挪动物体后用 `scene.step(NOOP)` 落稳，绝对模式下 NOOP 被当成"基座原点、零朝向"的目标位姿，末端被拉走约 32 厘米。
- **子步接触记录器**（`LiberoGoalScene(..., substeps=True)` 或环境变量 `CEREBEL_SUBSTEPS=1`；`envs/libero/substeps.py`）：
  挂在 `sim.step` 上，每个子步在 mj_step 之前读 sim.data（robosuite 刚 forward 过，接触表与位姿是同一时刻），记接触对（按刚体归类：
  arm、palm（夹爪的手掌）、finger_l、finger_r、各物体、各设施、table、world）、穿透深度 max(0, −dist)、grip site（TCP）与物体位姿；每次 reset 清空并重新挂上。
  只读，开、关逐位相同。`substeps.forces = True`（默认关）另记手指接触的法向力（`mujoco.mj_contactForce`，只读）。

## 72 维观测布局（`obs.libero_goal.build_obs`）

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
- **归一化**（`CerebelDataset` 的 72 维逐维版本）：MinMax 到 [-1, 1]；范围 < 1e-4 的维度视为常数（v2 数据中 7 维：标记点 z；v1 为 18 维），
  扩展为 ±1 避免放大浮点抖动。token 接口的归一化不同，见下文"token 接口"。
- 动作 7 维：Δ位置 3 + Δ朝向（轴角）3 + 夹爪 1（-1 张开，+1 闭合），OSC 控制器。注意这是**增量**，与 Push-T 的绝对位置不同。

## 指令与任务切分

任务 3 "open the top drawer and put the bowl inside" 是复合任务，在**上层抽屉 open 谓词第一次成立的帧**切成两段：
"open the top drawer of the cabinet" 与 "put the bowl in the top drawer of the cabinet"。
这样训练数据里"打开上层抽屉"结束的位置，与运行时完成判断放行的时刻是同一个定义。

- 切分点由 `scripts/compute_split_points.py` 写入 `libero_goal_states.hdf5` 中每条示教的 `split_frame` 属性；
  `load_segments` 优先读它，没有该属性时才退回旧规则（`find_split`）。
- 原规则"上抽屉首次达到该回合最终拉开量 90%"只是碰巧接近 LIBERO 的 14 厘米门槛，仍有 7/50 条切早 1~3 帧。
- 切分点平均在回合 29% 处（范围 19%~34%），切分时抽屉拉开约 14.3 厘米，夹爪是张开的（示教者用手指勾住把手拉，并未夹紧）。

结果：**11 条原子指令、550 个片段、59878 个训练窗口**。注意"开上抽屉"（2581 个窗口，约 59 步）比"开中抽屉"（6677 个窗口，约 141 步）短得多，两者示教风格差异大。

## 指令编码（CLIP，`scripts/encode_instructions.py`）

- 模型 `openai/clip-vit-base-patch32`，文本向量 L2 归一化（512 维），输出 `data/cerebel/instruction_embeddings.pt`：
  `"train"`（11 条训练指令）、`"paraphrase"`（每条 2 个同义改写，只用于测试，绝不进训练）、`"names"`（11 个元素名字）。
  重新运行脚本时训练指令向量逐位不变（加入 `"names"` 后已验证）。
- 11 条指令两两余弦相似度 0.651~0.987；最相似的是"打开中层抽屉"与"打开上层抽屉"（0.987）。
- 同义改写最近邻正确 20/22。认错的两条：
  - "pull open the uppermost drawer" → 被认成打开中层抽屉（细粒度空间指代弱）
  - "drop the cheese in the bowl" → 被认成把碗放到盘子上（类似词袋，分不清角色关系）
- 元素名字之间最相似的是 "middle drawer" 与 "bottom drawer"（0.955）。
- **结论：v0 上层只能从 11 条标准指令中选择。**后续实验：给物体/部件 token 加角色标签
  （操作对象 / 目标位置 / 其他），由上层指定，"其他"的嵌入初始化为零以保持向后兼容。

## token 接口（LIBERO-Goal 接入 Transformer 扩散策略）

`LiberoGoalTokenDataset`（`data/libero_goal.py`）的样本格式与 `PushTDataset` 完全一致：
`{"obs": {模态名: [To, ...]}, "action": [T, 7]}`，全是原始量，归一化在策略内部完成（`policy.fit_normalizer(ds.stats())`）。
各模态由 72 维观测切出（`split_obs`），72 维布局仍是唯一的定义；模态定义在 `token_specs(cfg, object_names)`
（这几个函数在 `cerebel.obs.libero_goal`，运行时与训练数据共用）。

| 模态 | 类型 | 形状 | 内容 |
|---|---|---|---|
| objects | set | (4, 9) | 每个物体：位置 3 + 6D 朝向 6（`--object_names` 时再拼名字向量 512） |
| sites | set | (7, 3) | 每个标记点：位置 3（`--object_names` 时再拼名字向量 512） |
| fixture | lowdim | (4,) | 上/中/下抽屉 + 旋钮 |
| proprio | lowdim | (11,) | 末端位置 3 + 末端 6D 6 + 夹爪 2 |
| instruction | lowdim | (512,) | 该窗口指令的 CLIP 向量，在 To 帧上重复；不归一化 |

- **归一化**（`LinearNormalizer`）：按特征维统计，set 模态所有元素共享统计量（置换不变、元素个数可变）；
  instruction 与名字向量不归一化（名字部分由 `ModalitySpec.norm_dims` 跳过）；
  objects、sites、proprio、fixture 设 `min_range=0.01`：范围小于它的维度以中点为中心、按 0.01 缩放。
  当前数据里只影响下层抽屉（全数据集只动了 1.66 毫米，否则抖动会被放大到整个 [-1, 1]，现在跨度约 0.33）。
  没设 min_range 的键（action、Push-T 的全部键）沿用常数规则：范围 < 1e-4 视为常数，映射到约 0。
  Push-T 的归一化统计量与修改前逐位相同。
- **训练/验证划分**：每个来源任务随机留 2 条示教（种子 42），任务 3 以整条示教为单位留出 → 11 条指令各 2 条验证示教；
  训练 57497 个窗口、验证 2381 个。归一化统计量只来自训练集。
- **`--state_noise`（米，默认 0）**：只在训练集，给物体位置、标记点位置、末端位置加独立高斯噪声（每帧、每元素、每坐标独立），
  加在归一化之前。朝向、设施关节、夹爪、动作不加。
- **`--object_names`（默认关闭）**：objects / sites 的每个元素在位姿后拼上名字的 CLIP 向量（同一个模型，
  名字见 `OBJECT_NAMES` / `SITE_NAMES`：black bowl、cream cheese、wine bottle、plate；cabinet top、top drawer、
  middle drawer、bottom drawer、stove burner、stove、wine rack）。名字与位姿在同一个元素里，打乱元素顺序时一起移动。
- **set 模态没有元素身份。**不开 `--object_names` 时，碗和奶酪的 token 只有位姿不同，策略只能靠位置区分物体；
  在布局固定的 LIBERO-Goal 里可能走"记位置"的捷径（记住"初始在某处的那个就是碗"），换布局或换物体就会失效。
  `--object_names` 是检验这一点的对照设置，更进一步是上面的角色标签实验。

### 训练（`scripts/train_libero.py`）

```bash
mkdir -p runs/libero
nohup python -u scripts/train_libero.py --out runs/libero/base > runs/libero/base.log 2>&1 &                    # 基线：不加名字
nohup python -u scripts/train_libero.py --out runs/libero/names --object_names > runs/libero/names.log 2>&1 &    # 对照：加物体名字
python -u scripts/train_libero.py --out runs/libero/noise5mm --state_noise 0.005                                 # 位置加 5 毫米噪声
nohup python -u scripts/train_libero.py --out runs/libero/names_aug --object_names --aug data/cerebel/libero_goal_states_aug.hdf5 > runs/libero/names_aug.log 2>&1 &   # A′ 反事实增强
nohup python -u scripts/train_libero.py --out runs/libero/names_s1 --object_names --seed 1 > runs/libero/names_s1.log 2>&1 &                     # 种子 1（见"C3 第二步"）
nohup python -u scripts/train_libero.py --out runs/libero/names_aug_s1 --object_names --aug data/cerebel/libero_goal_states_aug.hdf5 --seed 1 > runs/libero/names_aug_s1.log 2>&1 &
nohup python -u scripts/train_libero.py --out runs/libero/names_objaug --object_names --aug data/cerebel/libero_goal_states_objaug.hdf5 > runs/libero/names_objaug.log 2>&1 &   # 物体增强（加 --seed 1 → names_objaug_s1）
nohup python -u scripts/train_libero.py --out runs/libero/names_aug_objaug --object_names --aug data/cerebel/libero_goal_states_aug.hdf5 data/cerebel/libero_goal_states_objaug.hdf5 > runs/libero/names_aug_objaug.log 2>&1 &   # A′ + 物体（加 --seed 1 → names_aug_objaug_s1）
# 留一法：物体变体文件换成 libero_goal_states_objaug_loo_{combo,state}.hdf5 → runs/libero/names_aug_objaug_loo{combo,state}[_s1]
```

`runs/libero/{base,names}_v1_fixed_placement/` 是用 v1 数据（设施摆放错误）训练、完成 58 个 epoch 后停止的两组，不是基线；它们的原始日志被误覆盖，`runs/libero/*_v1_fixed_placement.log` 是从 checkpoint 里的验证 loss 重建的摘要。

**长期保留的对照模型：`runs/libero/names/`（names，种子 0）与 `runs/libero/names_s1/`（names，种子 1）。不得删除或覆盖。**
- names 种子 0（`ep0100.pt`）：目前唯一明显跟随被操作物体观测位置的模型（实验 3c：G_cmd 0.378，其余 7 个模型 ≤ 0.046）；
  诊断 1 里它也借无关物体（碗、酒瓶）的位置当参照。重新训练不保证得到同样的模型。
- names_s1 一并保留：与 names 种子 0 构成"同配置、不同种子"的对照（实验 3c 的 G_cmd 0.03 对 0.38）。
- `runs/` 不进 git。**备份**（2026-12-19）：`~/cerebel_backups/control_models_20261219/`，两个目录完整复制（`cp -a`；names 861 个文件、
  names_s1 193 个），另加训练日志 `names.log`、`names_s1.log`；备份已设为只读。注意备份与 `runs/` 在同一块磁盘上，防误删、误覆盖，不防磁盘损坏。
- SHA-256 清单：备份目录里的 `SHA256SUMS`，全部 1056 个文件，路径相对 `runs/libero/`（`cd runs/libero && sha256sum -c <清单>` 核对）；
  清单本身的 SHA-256 为 `fbb9326005576eaf09dadbcb99a5e9bafe5d59adb109633a39a906518f5d6cba`。复制前后源目录的清单不变，
  复制后在备份处重算，1056 个逐个一致。清单是 2026-12-19 的快照：以后的评估结果还会写进这两个目录，checkpoint 不会再变。
- 训练时的 git 提交号：checkpoint（`args` 等字段）和训练日志里都没有记录（2026-12-19 起训练的 checkpoint 有，见下面的"来源信息"）。
- 主要文件的 SHA-256（`latest.pt` 与 `ep0100.pt` 字节不同，都保留）：

  | 文件 | SHA-256 |
  |---|---|
  | `names/ep0100.pt` | `9d8c9a5e8042a50aa0e9d9f5d740a8d9f06a2d0c18e4e56330e49de3556969bc` |
  | `names/latest.pt` | `84dd8717eaf71c5d17eb08d165ac941fe6e13ff5e5d7a2937683098325780e7b` |
  | `names.log`（训练日志） | `7a297466fd079f6626d6051fa681bd63b80c72f8f250c53159a60dec40536a72` |
  | `names_s1/ep0100.pt` | `12039bb5cbccfcb167bd687181fb4ff5c13e58631c486711bd46170e29a9a4da` |
  | `names_s1/latest.pt` | `3d3bdeb3a12baa8b9973eb91a3350375e1c50e93df50f9865037394c94109b6c` |
  | `names_s1.log`（训练日志） | `a1cc598f116a67b3b7fef99b70e96bfd1a571df43cc0339987edcb0bb5d0feb8` |

- 默认超参数与 Push-T 相同（batch 64、lr 1e-4、warm-up 1000 + 余弦、d=256、编码器 2 / 解码器 6、dropout 0.1、
  T=16 / To=2 / Ta=8、DDIM 10），`--epochs 100`、`--seed 0`；8.90M 参数（`--object_names` 9.17M）；
  RTX 4090 上约 13 秒 / epoch（898 步），100 epoch 约 22 分钟；两组同时跑约 15 秒 / epoch。
- 每 10 个 epoch 保存 `ep*.pt`，每个 epoch 覆盖 `latest.pt`；`--out` 里已有 checkpoint 时拒绝运行。
  checkpoint 额外保存指令表 `instructions`、`instruction_embeddings`（[11, 512]）、`embedding_model`、
  `val_loss_per_instr`；开 `--object_names` 时还有 `element_names`、`name_embeddings`。
  评估时用 `cerebel.policies.loading.load_policy(路径, 设备)`：按 checkpoint 里的参数调同一个 `build_policy` 重建结构，
  再 `load_state_dict(ck["ema"])`（归一化器可直接载入）。
- **来源信息**（`cerebel/provenance.py`，2026-12-19 起）：训练开始时写进日志（开头几行"来源：……"），并存进每个 checkpoint 的 `provenance`。
  只用标准库、不消耗随机数，不改变训练的数值（训练冒烟逐位相同、golden 10 组逐步相同）。字段：
  - `git_commit`：代码所在 git 仓库的 HEAD 提交号。
  - `git_dirty`：已跟踪的文件相对 HEAD 有没有改动（已暂存 + 未暂存，即 `git diff HEAD` 非空）。
  - `git_diff_sha256`、`git_diff_file`：有改动时，`git diff HEAD --binary` 原文（字节）的 SHA-256；原文另存为运行目录里的 `git_diff.patch`。
  - `git_untracked`：未跟踪、也没被 `.gitignore` 忽略的文件，只记路径。新加的、还没 `git add` 的源文件不在 diff 里，要靠这一项发现。
  - `environment_yml_sha256`：仓库里 `environment.yml`（锁文件）的 SHA-256；只说明锁文件是哪一版，不核对实际环境。
  - `command`：完整命令行 `[解释器, *sys.argv]`（shell 的重定向看不到）；`cwd`：当时的当前目录；`started_at`：开始时间。
  - 拿不到的项为 None（不是 git 仓库、还没有提交、没有 environment.yml）。
  - 恢复训练时的代码：`git checkout <git_commit>`，再 `git apply <运行目录>/git_diff.patch`；`git_untracked` 里的文件内容没有记录。
  - 旧 checkpoint 没有 `provenance`，`load_policy` 不读它，照常加载（`tests/test_provenance.py`）。Push-T 的 `train_pusht.py` 是遗留，没有加。
  - **数据版本** `provenance["data"]`（2026-12-19 起；读完数据之后补上，日志里是"数据：……"几行；不改变训练的数值：
    golden 10 组逐步相同、训练冒烟两组逐位相同）：
    - `files`：训练实际读取的每个数据文件（`LiberoGoalTokenDataset.data_files()`：提取文件、每份 `--aug` 变体文件、指令 / 名字向量文件），
      记角色、绝对路径、字节数、完整内容的 SHA-256。现有 4 个文件共 163 MB，全部哈希约 0.1 秒，所以训练开始时直接算
      （超过 30 秒才改成"生成数据时写清单、训练时核验"）。
    - `split_manifest_sha256`、`split_manifest_file`：训练 / 验证划分清单原文（UTF-8 字节）的 SHA-256，原文另存为运行目录里的
      `split_manifest.tsv`（`cerebel.data.libero_goal.split_manifest`）。每个片段一行：split、task_id、任务名、demo_id、起点帧、
      指令编号、指令文本；(task_id, demo_id) 是原始示教的唯一标识，任务 3 的一条示教占两行。行按 (split, task_id, 示教编号, 起点帧) 排序，
      与片段顺序无关；同一条示教同时出现在训练和验证里、或片段重复时报错。
    - `generation_config`、`source_demo_ids`：预留给示教生成（生成数据进入训练时再填），现在为 None。`hash_seconds`：哈希用的时间。
    - 现有数据的版本（2026-12-19，Python 的 hashlib 与 `sha256sum` 两边算的相同）：

      | 文件（`data/cerebel/`） | SHA-256 |
      |---|---|
      | `libero_goal_states.hdf5` | `3980378d414bac15db6960ad8788082a4b7e3e0028c886c569c432cf3204f690` |
      | `libero_goal_states_aug.hdf5` | `bbe1b6b796022d0bf427605a8cfa19f2310f0a30db9da0ce4c3fc87bac110951` |
      | `libero_goal_states_objaug.hdf5` | `ac71cb28465f7137a705932a2002d5965b913715124b801e3c6a8c4b86e91bc2` |
      | `instruction_embeddings.pt` | `2cb77612956d573d188c8e58f8785ede5c743ddf6660575f0d6d0007abbd4903` |
      | 划分清单（默认划分：528 个训练片段、22 个验证片段） | `bba639e3db39fd0b09acd6aa9df8b4656d2a6d63898d26b9f9d9f44c11239416` |
- 验证 loss 按指令分别统计，固定随机种子（每个 epoch 同样的扩散噪声和步数，曲线之间可比）；
  每个 epoch 打印总体均值、11 条指令的平均值和最差 3 条（`#编号`，编号表在日志开头）。
- **这一版没有环境评估**，验证 loss 只用来确认训练正常。
- **`--aug <变体文件> [...]`（A′ / 物体增强，默认不用；可以给多个文件，每个片段的变体合在一起）**：`LiberoGoalTokenDataset(aug_path=...)`
  （一个路径或路径列表）只对训练集生效。每次取样本时，从该窗口所属片段的原片段和它的 K 个变体里均匀随机挑一个（`torch.randint`，每个 DataLoader worker 不同），取同一位置的窗口；动作永远来自原片段。
  数据集长度、窗口、训练步数与不加增强时完全相同，变体不拼进数据集；验证集只用原片段，验证 loss 与基线直接可比。
  变体观测 = 原片段原始量换上变体给出的原始量（A′：`site_pos`、`fixture_qpos`；物体增强：`obj_pos`、`obj_quat`）再走 `build_obs`
  （`variant_obs`；变体里出现别的字段就报错）；`load_variants` 按（任务, 示教, 起点）
  对上训练集片段，划分参数必须与数据集相同，对不上就报错（不会混进验证示教）。不给 `aug_path` 时不消耗随机数，样本与之前逐位相同。
  - 1969 个变体，526/528 个训练片段有变体（每个 0~6 个），按窗口平均取到原片段的概率 0.23。
  - 归一化统计量只用原片段（`stats()`，2026-12-16 起；之前包含变体，但 A′ 的变体都在原数据范围内，改动前后 10 个缓冲区相同）。
    加不加增强（A′、物体、两者合并），10 个缓冲区都与 `runs/libero/names` 基线逐位相同。
  - 冒烟（各 1 个 epoch，`--object_names`）：不加增强时第 0 个 epoch 与 `runs/libero/names` 基线的第 0 个 epoch 逐字相同
    （train 0.3408，val 0.1179）；加增强 train 0.3416，val 0.1186；速度相同（两组同时跑约 15 秒 / epoch）。

### 测试结果（`tests/test_libero_token.py`）

- 打乱 objects / sites 元素顺序：预测动作最大差异 1.4e-6（两种设置都通过）；对照：物体平移 5 厘米差异约 0.1，
  只交换碗和奶酪的名字向量差异 6e-3（名字确实被用到）。
- 32 个样本过拟合 3000 步：loss 0.85 → 0.041，EMA 采样动作与示教平均误差约 0.056（归一化单位），两种设置相近。
- 样本中的 instruction 向量与 `instruction_embeddings.pt` 逐位相同。

## 环境评估（`scripts/eval_libero.py`）

```bash
python -u scripts/eval_libero.py --ckpt runs/libero/base/ep0100.pt                         # 每条指令 50 回合，前 2 回合录视频
python -u scripts/eval_libero.py --ckpt runs/libero/base/ep0100.pt --episodes 2 --videos 1 # 快速跑通
python -u scripts/eval_libero.py --ckpt ... --instr 3,4                                    # 只评估部分指令
```

- **观测与训练数据走同一个函数**：`ObsHistory`（`obs/libero_goal.py`）→ `stack_states` → `build_obs` → `token_obs`，
  数据集的 `__getitem__` 也调用 `token_obs`。`tests/test_libero_eval_obs.py` 逐帧回放验证集全部 22 个片段，
  2381 个窗口在两种设置下都与数据集样本逐位相同。指令向量和名字向量取自 checkpoint（按文本查，不按位置）。
- **回合**：起始状态 → `env.reset()` → 10 步"不动"落稳；观测历史用第一帧填满；每次预测一个动作块、执行前 Ta 步；
  每步后检查当前指令的完成谓词，成立即成功；上限 300 步。
- **起始状态**：9 条原子任务和"打开上层抽屉"用 `scene.init_states`（官方 50 个），设施按回合种子随机摆放；
  "把碗放进上层抽屉"用任务 3 的 50 条示教在 `split_frame` 时刻的状态，并恢复该示教的设施摆放
  （其中 48 条来自训练示教，结果 JSON 里逐回合注明 train / val）。
- **种子**：回合种子 = `--seed` + 1000 × 指令编号 + 回合号，同时决定设施摆放和扩散采样噪声。
  已验证：同一回合单独跑、重复跑、接在其他指令后面跑，结果完全相同。
- **混淆矩阵**：回合结束时检查全部 11 条指令的谓词，记录"开始时为假、结束时为真"的；行 = 下达的指令，列 = 实际达成的。
- 输出：每条指令成功率 ± 标准误、成功回合平均步数、混淆矩阵；`<ckpt 目录>/eval_<名字>_n<回合>_s<种子>/results.json`
  与 `videos/`（画面叠加指令、步数、谓词状态、最终结果）。已有 `results.json` 时拒绝覆盖。
- 速度：2 回合 × 11 条指令（全部录视频）约 100 秒；50 回合 × 11 条指令约 15 分钟（两组同时跑，每条指令 57~115 秒）。

### 基线结果（v2 数据，`ep0100.pt`，每条指令 50 回合，种子 0）

结果在 `runs/libero/{base,names}/eval_ep0100_n50_s0/`，日志 `runs/libero/eval_{base,names}_ep0100.log`。
两组的回合种子相同（起始状态、设施摆放相同）。最终验证 loss：base 0.0427，names 0.0416。步数 = 成功回合的平均步数。

| # | 指令 | base | 成功率 | 步数 | names | 成功率 | 步数 |
|---|---|---|---|---|---|---|---|
| 0 | 打开中层抽屉 | 49/50 | 98% ± 2.0% | 131 | 47/50 | 94% ± 3.4% | 132 |
| 1 | 把碗放到炉灶上 | 49/50 | 98% ± 2.0% | 87 | 50/50 | 100% ± 0.0% | 87 |
| 2 | 把酒瓶放到柜顶 | 47/50 | 94% ± 3.4% | 91 | 45/50 | 90% ± 4.2% | 92 |
| 3 | 打开上层抽屉 | 41/50 | 82% ± 5.4% | 77 | 45/50 | 90% ± 4.2% | 62 |
| 4 | 把碗放进上层抽屉 | 44/50 | 88% ± 4.6% | 120 | 44/50 | 88% ± 4.6% | 121 |
| 5 | 把碗放到柜顶 | 48/50 | 96% ± 2.8% | 84 | 48/50 | 96% ± 2.8% | 81 |
| 6 | 把盘子推到炉灶前 | 43/50 | 86% ± 4.9% | 137 | 45/50 | 90% ± 4.2% | 145 |
| 7 | 把奶酪放进碗里 | 37/50 | 74% ± 6.2% | 94 | 34/50 | 68% ± 6.6% | 108 |
| 8 | 打开炉灶 | 50/50 | 100% ± 0.0% | 79 | 49/50 | 98% ± 2.0% | 78 |
| 9 | 把碗放到盘子上 | 48/50 | 96% ± 2.8% | 77 | 48/50 | 96% ± 2.8% | 78 |
| 10 | 把酒瓶放到酒架上 | 36/50 | 72% ± 6.3% | 141 | 34/50 | 68% ± 6.6% | 150 |
| | **11 条平均** | 492/550 | **89.5%** | | 489/550 | **88.9%** | |

- **加名字没有可测出的差别**：总体差 0.6 个百分点，差值的标准误约 1.9 个百分点；单条指令最大差别（#3：41 对 45）也在噪声内。
  LIBERO-Goal 的布局固定，靠位置就能区分物体，所以这组对照**不能**说明策略没走"记位置"的捷径；要检验需要换布局评估
  （如交换碗和奶酪的初始位置）。
- 最弱的两条：#7 奶酪放进碗（74% / 68%）、#10 酒瓶放到酒架（72% / 68%），与验证 loss 最差的几条（#4、#10、#7）一致。
- 失败全部是跑满 300 步超时，没有提前结束的。
- 混淆矩阵几乎全在对角线上。names 有 2 次做成了别的任务：#3"打开上层抽屉"拉开了中层抽屉（两条指令 CLIP 相似度 0.987），
  #2"把酒瓶放到柜顶"把酒瓶放到了酒架上。
- **#4 行 #3 列的记录（base 2 次、names 1 次）是评估流程造成的，不是认错指令**：50 个 `split_frame` 起点中有 3 个
  （demo_9、demo_35、demo_40）在 10 步落稳时抽屉被推回 2~8 毫米、低于 open 门槛，回合开始时 open 为假，
  策略之后把抽屉拉开就记成"达成 #3"。这些记录全部来自 demo_35、demo_40。也就是说 #4 有 3/50 的回合开始时抽屉并未达到"打开"。
- 视频只录每条指令的前 2 回合，失败回合大多没有视频。

### 位置扰动下的指标（定位与定义，2026-12-19）

**定位**：G 是目标位置响应的**诊断指标**；真实位置扰动下的任务表现是**最终性能指标**。

**保持率**（逐回合配对；N = 有效配对回合数，N_b = 基线成功数，N_p = 扰动成功数，N_11 = 两边都成功的回合数）
- R_rel = N_p / N_b：与历史实验兼容（实验 3、"G 的有效性检验"里的"保持率"就是它）；"基线失败、扰动成功"的回合也算在分子里。
- R_paired = N_11 / N_b：原本成功的回合有多少被保住。
- S_pert = N_p / N：扰动下的绝对成功率。

**位置响应**（全部逐回合计算再汇总；按事件对齐——事件 = 第一次下"闭合夹爪"命令的那一步（`eval_libero.py --record_events`）；只取水平分量。
δp_o = 被扰动物体的观测偏移，δp_cmd = 扰动回合与配对基线回合在事件时刻的命令目标位置之差）
- G_rel = δp_cmdᵀδp_o / |δp_o|²，扰动的是被操作物体：期望约 1（实验 3c 的 G_cmd 就是它）。
- E_follow = |δp_cmd − δp_o| / |δp_o|：期望约 0。
- G_irr：公式同 G_rel，扰动的是无关物体（有符号的投影增益）：期望约 0。
- S_irr = |δp_cmd| / |δp_o|，扰动的是无关物体（无方向）：期望约 0。
- 无关物体每次只扰动一个，并排除任务所依赖的物体（目标谓词里出现的物体，如"把奶酪放进碗里"中的碗）。
- S_irr 与 e_⊥（δp 垂直于偏移方向的分量）是无方向指标，配套报告 0.5 毫米微小扰动下的闭环响应（同一批回合、同一物体，偏移换成 0.5 毫米），
  以及零扰动的确定性检查（见"验证原则"的统计规则）。

**实现**（`cerebel.evaluation.follow`，只读 results.json、只用 numpy；`tests/test_follow.py`）
- `python -m cerebel.evaluation.follow pair <基线 results.json> <扰动 results.json> [--ref <0.5 毫米参照>] [--repeat <再跑一次的基线>]`：
  一个模型、一条指令的全部指标（保持率与 McNemar、聚类符号翻转；G、S 的均值与配对聚类自助法区间；‖δp_cmd‖、e_⊥ 的毫米数；
  参照与确定性检查并列报告）。扰动的物体等于事件记录里的被操作物体时记为 G_rel，否则记为 G_irr / S_irr；
  无关物体在目标谓词里时报错。
- `python -m cerebel.evaluation.follow exp3c`：实验 3c 的报告。原先的临时分析脚本整理进包里：对已有的 results.json，
  逐配对的 3,000 行、33,000 个值，均值 / 中位，2000 次重抽的簇，10 个模型的自助分布都与原脚本逐位相同；
  报告的前五节与原脚本的输出逐字相同。之后加了保持率、‖δp_cmd‖ 与零扰动检查（names_aug_objaug 的 3c 基线对实验 3 基线，结局与步数 300/300 相同），
  以及附加对照（eeft）的区间（与"实验 3c"一节记录的相同）。
- 跑法（`eval_libero.py`，都加 `--record_events <被操作物体>`）：被操作物体 `--displace obs_demo | obs | real --displace_object <被操作物体>`；
  无关物体 `--displace obs --displace_object <无关物体>`；0.5 毫米参照 `--displace obs --displace_scale 0.0005`；
  零扰动检查 = 同样的命令不加扰动再跑一次。这几种跑法用 2 回合的短运行走通过（只核对管线，不是实验结果）。
- 偏移的记录精度：`--displace obs / real` 是完整精度；`obs_demo` 按 0.01 毫米舍入（2~3 厘米时相对误差 < 0.04%）。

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

### 任务链评估结果（`names/ep0100.pt`，任务 3，50 回合，种子 0）

起点是任务 3 的官方 50 个初始状态；回合种子与 `eval_libero.py` 里 #3 相同（`--seed` + 3000 + 回合号），
同一回合的起始状态、设施摆放、扩散噪声都与单独评估 #3 相同。最终成功用任务 3 的完整 BDDL 目标（只有 `in(碗, 上层抽屉区域)`）。
计划：`("open the top drawer of the cabinet", 无)`、`("put the bowl in the top drawer of the cabinet", [['open', 'wooden_cabinet_1_top_region']])`。
视频每 10 个回合录 1 个，失败的全部录（每个回合都渲染，结束后只保存需要的）。三组只有上层对事件的处理不同：

| 设置 | 目录（`runs/libero/names/` 下，日志为同名 `.log`） | 整条链 | 阶段 1 | 阶段 2 |
|---|---|---|---|---|
| retry：stalled 后重新下达一次 | `chain_ep0100_n50_s0/` | 38/50 = 76.0% ± 6.0% | 42/50 | 38/42 |
| **A：stalled 只报告** | `chain_ep0100_n50_s0_report/` | **41/50 = 82.0% ± 5.4%** | 45/50 | 41/45 |
| B：A + 前置条件监控 | `chain_ep0100_n50_s0_report_precond/` | 40/50 = 80.0% ± 5.7% | 45/50 | 40/45 |
| 单独评估 | `eval_ep0100_n50_s0/` | #3 × #4 = 0.90 × 0.88 = **79.2%** | #3：45/50 | #4：44/50 |

成功回合的平均步数：阶段 1 为 61.6（A、B，与单独评估 #3 相同），阶段 2 为 133.1（A）、132.2（B，从阶段开始算，含插入的指令）。

**逐回合核对**
- 新代码按 retry 设置重跑，50 个回合与最早一次逐回合完全相同（事件、步数、结局）。
- A：阶段 1 的全部 50 个回合与单独评估 #3 同种子回合一致；retry 设置下没有触发 stalled 的 41 个回合与 A 完全相同；
  ep 10、25、39 恢复成功（其余回合结局不变）。
- B：没有插入的 45 个回合与 A 完全相同；结局变化只有 ep 25（A 成功 → B 失败）。

**retry 设置：重新下达同一条指令有害**
- 阶段 1 有 7 个回合触发 stalled（都在第 64~71 步；看过视频的 ep 10 是夹爪停在把手附近不拉）。其中 4 个（ep 1、31、42、44）
  单独评估里也失败，重新下达没有救回来；3 个（ep 10、25、39）单独评估里停顿 40 步以上后自己恢复、能完成，
  在 retry 下失败（ep 10 重新下达后机器人离开把手、去了奶酪那边）。11 次 stalled 里重新下达后完成 0 次。
- 策略回合里有示教中没有的长停顿（超过 2 秒后还能恢复）；"重新下达同一条指令"对策略来说只是换了一组随机数
  （观测和指令都没变），不提供新信息。**所以 stalled 现在默认只报告（A）。**
- 适用范围：这条教训来自基线中间层（`names/ep0100.pt`）、任务 3、**停滞时**重下且**不重置步数**（retry 模式）。
  默认中间层 + GPT 上层（见"上层测试"）在**超时后**以 new 模式重下（拿到新的 300 步预算）救回了 7 个回合，两者不矛盾。

**A：stalled 只报告**
- 阶段 1 与单独评估 #3 完全相同（90%）；阶段 2 为 91.1%（单独评估 #4 为 88%，后者从示教的 `split_frame` 状态开始），交接正常。
  整条链 82.0%，与乘积 79.2% 相当（在误差范围内）。stalled 13 次（9 个回合）只作记录。
- 阶段 2 的 4 次失败都是超时；交接时上层抽屉拉开 14.4 厘米（14.0~14.9）。

**抽屉被推回**（评估方逐步记录阶段 2 里上层抽屉 open 谓词由真变假；上层和中间层看不到这项记录；
"夹爪里有碗"用 robosuite 的 `_check_grasp`：两侧指垫都接触到碗；回放 2 条示教时只在放碗阶段成立、抓住时碗被抬起）
- A 中 5 个回合（ep 0、17、25、33、41）。首次都在阶段 2 的第 89~132 步，当时拉开 13.8~14.0 厘米：
  只是滑到 open 门槛（约 14 厘米）下面一点。交接时抽屉本来就只拉开 14.0~14.9 厘米，几乎贴着门槛。
  首次滑过门槛时碗在夹爪里的是 ep 0、17、33。
- 其中 ep 17、25 最低只到 13.7、13.2 厘米，照样成功；ep 33 最低 12.2 厘米，失败；
  ep 0、41 后来被真正推回（最低 2.7、3.7 厘米），失败（即 retry 设置下那 2 次"抽屉被推回"的失败）。

**B：前置条件监控**（插入都发生在"推回"之后的下一次 tick）

| 回合 | A 结局 | B 插入时：步数、拉开量、碗在夹爪里 | 插入的"打开抽屉" | B 结局 |
|---|---|---|---|---|
| ep 0 | 失败（超时） | 第 160 步，9.4 厘米，否；第 280 步，13.9 厘米，否 | 第 203 步完成；第二次超时（第 580 步） | 失败 |
| ep 17 | 成功（197 步） | 第 160 步，13.7 厘米，是 | 第 258 步完成 | 成功（259 步） |
| ep 25 | 成功（333 步） | 第 240 步，13.4 厘米，否 | 超时（第 540 步） | **失败** |
| ep 33 | 失败（超时） | 第 180 步，13.1 厘米，是 | 第 233 步完成 | 失败（放碗超时，结束时碗在夹爪里、在抽屉上方 15 厘米） |
| ep 41 | 失败（超时） | 第 180 步，11.7 厘米，否 | 超时（第 480 步；执行时抽屉反被推到全关，第 216 步） | 失败 |

- 5 个回合插入 6 次，插入的"打开抽屉"完成 3 次、超时 3 次。没有救回任何失败回合，并把 ep 25 从成功变成失败：
  整条链 82.0% → 80.0%（差 1 个回合）。
- 原有 2 次"抽屉被推回"的失败在 B 里仍然失败：ep 0 第一次插入后重新拉开了抽屉，回到放碗后又滑到门槛下，
  第二次插入的"打开抽屉"超时，结束时抽屉 12.2 厘米；ep 41 插入后执行"打开抽屉"时把抽屉推到全关，之后超时。
- 可能的原因：
  1. 前置条件用 open 谓词，门槛约 14 厘米，而交接时抽屉只拉开 14.0~14.9 厘米：放碗时稍微一碰就滑到门槛以下。
     所以监控在轻微滑动上触发（5 个回合首次都只差 0~2 毫米），而不是只在真正推回时触发。
  2. 插入的"打开抽屉"从训练里没有的状态开始（手在碗附近，甚至拿着碗）；"打开抽屉"的示教都从初始姿态开始。
- 速度：每组 50 回合约 2.5 分钟（每回合 2~7 秒，含两路相机渲染）。

### 第 2 步结论

- **A 组 82.0% ≈ 单独评估之积 79.2%**：阶段 1 与单独评估 #3 逐回合相同，阶段 2 为 91.1%（单独评估 #4 为 88%），交接没有损失；
  最早的 76.0% 来自"stalled 后重新下达"。所以默认改为 stalled 只报告；前置条件监控保留，默认关闭。
- **前置条件监控的抖动**：交接时抽屉拉开 14.0~14.9 厘米，贴着 open 门槛（约 14 厘米），毫米级的滑动就会触发。
  待办：完成判断与前置条件判断要用不同的阈值（迟滞）；前置条件最好按功能由上层判断（如"抽屉开到能放进碗"），而不是复用完成谓词。
- **插入的技能从训练里没见过的起始状态出发**（手在碗附近，甚至拿着碗），6 次中 3 次超时（3a 的结果说明了同一件事：技能离开训练的起始区域就失效）。
- 阶段 2 的"抽屉被推回"发生在放碗反复失败期间，可能是放碗失败的结果而不是原因（未验证）。

### 技能串联（3a：任意两个原子技能，`--chain C1|C2|C3`，`--reposition`）

**起始区域**（`scripts/compute_start_regions.py` → `data/cerebel/start_regions.json`，只用训练集片段）：每条指令片段第一帧
（任务 3 第二段为 `split_frame`）的末端位置均值、各维标准差，以及朝向均值（四元数特征向量平均，xyzw）。
- 10 条从回合开头出发的指令都在初始姿态附近：各维标准差 0.6~1.2 厘米，rms 半径 1.4~1.6 厘米，朝向离散约 2°；
  "把碗放进上层抽屉"从切分时刻出发（手在把手处）：rms 半径 1.9 厘米，朝向离散 6.7°。
- 阈值：距离 > max(3 × rms 半径, 3 厘米)，rms 半径 = √(σx² + σy² + σz²)（把"3 倍标准差"化成一个标量）。
  实际阈值 4.1~4.9 厘米（"把碗放进上层抽屉"为 5.8 厘米）。

**移位**（`Repositioner`，固定的末端增量动作，不学习）：夹爪张开；抬升到 max(当前高度, 起始均值高度) → 水平移到均值的 xy →
下降到均值高度（只在比它高时）→ 转到均值朝向，前三相保持开始时的朝向。每步位置增量 = 误差（最多 5 厘米，即 OSC 动作 1.0），
旋转增量 = 轴角误差（最多 0.5 弧度）；每相在误差 < 0.5 厘米（朝向 < 2°）或满 60 步后结束。输出末端增量 `EefDelta`（米 / 弧度），
由控制适配层按环境的控制规格换算（LIBERO 的 OSC_POSE：动作 1.0 = 5 厘米 / 0.5 弧度，旋转增量在世界坐标系左乘）。
- 每步增量最初设成 1 厘米：OSC 的目标是"当前位置 + 增量"，实际只走约 0.3 厘米/步，各相都用满 60 步，所以改成满量程。
- 已知局限：OSC 只控制末端、不控制关节构型。在示教末帧上离线试验（60 个起点）：从"打开中层抽屉"结束处出发只有 5/15 到达
  （手伸得远，往回收时肘关节被拉直到限位 -4°，奇异位形，收不回来），"打开上层抽屉" 12/15，另外两种 15/15；
  试过水平移动时同时转向、减速、多抬高 10 厘米、先转朝向，都没有根本改善（4~8/15）。
  **但在策略的结束姿态上（下面 130 次移位）一次都没有卡住，全部到达起始区域。**

**回归**：任务 3 的链开启移位（report-only）：阶段 2 开始时离起始区域平均 1.4 厘米（0.1~3.3），阈值 5.8 厘米，移位 0 次；
50 个回合与 A 组逐回合完全相同（`chain_ep0100_n50_s0_report_repo/`）。

**组合任务**（`names/ep0100.pt`，50 回合，report-only；起点是第一条指令所属任务的官方初始状态，种子与单独评估里第一条指令相同，
三个组合的阶段 1 都与单独评估 50/50 逐回合一致；最终成功 = 两条指令的完成谓词在结束时同时成立；
结果在 `runs/libero/names/chain_C{1,2,3}_ep0100_n50_s0_report[_repo]/`，日志为同名 `.log`）：

| 组合 | 阶段 2 开始时离起始区域 | 不移位：整条链 / 阶段 2 | 移位：整条链 / 阶段 2 | 单独评估之积 |
|---|---|---|---|---|
| C1 打开中层抽屉 → 打开炉灶 | 28.7 厘米（26.4~31.5） | 0/50 / 0/47 | **40/50 = 80.0%** / 40/47 | 0.94 × 0.98 = 92.1% |
| C2 打开炉灶 → 把碗放到炉灶上 | 39.1 厘米（36.6~40.4） | 0/50 / 0/49 | 1/50 = 2.0% / 1/49 | 0.98 × 1.00 = 98.0% |
| C3 酒瓶放到酒架 → 打开中层抽屉 | 26.6 厘米（20.7~31.7） | 0/50 / 0/34 | **17/50 = 34.0%** / 30/34 | 0.68 × 0.94 = 63.9% |

- 移位 C1 47 次、C2 49 次、C3 34 次，全部到达起始区域（移位后平均 0.8 / 0.6 / 0.3 厘米，朝向误差约 1.8°）；
  平均 70 / 66 / 63 步（全部 54~103 步）；切换时朝向平均差 105° / 38° / 98°。移位后第一条指令的谓词：C1、C2 都没有被破坏。
- **不移位时第二个技能全部失败**（都是超时）：从上一个技能的结束姿态（离起始区域 20~40 厘米）出发，三个组合的阶段 2 都是 0 成功。
  技能只在训练时的起始区域附近有效。
- 移位后：C1 阶段 2 为 85.1%（单独评估 98%），C3 阶段 2 为 88.2%（单独评估 94%）。阶段 2 失败的回合在切换时离起始区域
  与成功的回合没有差别（C1 失败 7 回合 27.1~30.4 厘米，C3 失败 4 回合 21.8~28.1 厘米；移位后都在 1 厘米以内）。
- **C3 的损失主要在第一个技能的结果没保持住**：两个阶段都完成、但结束时酒瓶已不在酒架上的有 13 回合。不一定是移位造成的：
  不移位时进入阶段 2 的 34 回合，到结束时也只有 15 回合酒瓶还在酒架上（移位时 18）。完成谓词第一次成立就交接，酒瓶可能还没放稳
  （单独评估在第一次成立时就结束回合，看不到这一点）。**已用 done 消抖验证，见下面"消抖与旋钮诊断"。**
- **C2 移位后仍然只有 1/49**：阶段 2 的起点除了末端位置，炉灶旋钮的状态也不同——训练数据里"把碗放到炉灶上"所有帧的旋钮都是
  0.000 弧度（炉灶关着），"打开炉灶"之后是 0.71~0.93 弧度。可能是设施关节观测超出了这条指令见过的范围。
  看过视频的 ep 0：移位后机器人去了碗那边，但到超时也没有把碗放上去。**已用旋钮置 0 的诊断验证，见下。**

**消抖与旋钮诊断**（`names/ep0100.pt`，50 回合，report-only，种子同上；结果在 `runs/libero/names/` 下对应目录，这几次没有单独的日志）

| 设置 | 目录 | 整条链 | 阶段 1 | 阶段 2 | 对照 |
|---|---|---|---|---|---|
| 任务 3，`done_hold=1`（新代码回归） | `chain_regress_hold1/` | 41/50 | 45/50 | 41/45 | 与 A 组 50/50 逐回合相同 |
| 任务 3，`done_hold=10` | `chain_ep0100_n50_s0_report_hold10/` | 42/50 = 84.0% | 45/50 | 42/45 | A 组 41/50 |
| C3 + 移位，`done_hold=10` | `chain_C3_ep0100_n50_s0_report_repo_hold10/` | **29/50 = 58.0%** | 33/50 | 29/33 | `done_hold=1` 时 17/50；乘积 63.9% |
| C2 + 移位 + 旋钮置 0 | `chain_C2_ep0100_n50_s0_report_repo_zeroknob/` | **47/50 = 94.0%** | 49/50 | 47/49 | 不置 0 时 1/50；乘积 98.0% |

- **C3：酒瓶确实是"刚放上去还没稳"就交接了。**酒瓶放上酒架的谓词成立过的 34 个回合里，21 个在第一次成立后没能连续保持 10 步（闪烁）。
  消抖后两个阶段都完成、但结束时酒瓶已不在酒架上的回合从 13 降到 0；结局变化 15 个失败 → 成功、3 个成功 → 失败（ep 5、30、43）。
  代价：ep 39 的谓词一直没稳住 10 步，阶段 1 没报 done（33/50，单独评估 34/50）。
  同一设置重跑一次（`chain_C3_hold10_recheck/`）50 个回合完全相同，阶段 1 按"谓词第一次成立的那一步"与单独评估 50/50 一致。
- **任务 3：消抖没有可测出的影响**（41 → 42/50）。打开抽屉的谓词不闪烁：45 个阶段 1 完成全部恰好在单独评估成功步数的 9 步之后。
  结局变化的 5 个回合（ep 0、33、41 失败 → 成功；ep 9、32 成功 → 失败）来自交接晚 9 步后采样序列不同，在噪声范围内。
  这次运行的 `results.json` 里 `stage1_matches = 5` 是旧的比较方法（比 done 的步数，消抖后必然差 9 步），不是不一致。
- **C2：旋钮就是原因。**只把策略看到的旋钮置 0（完成判断、评估仍用真实状态），阶段 2 从 1/49 回到 47/49（单独评估 100%），
  失败的 2 个回合（ep 35、39）都是超时。这是诊断，不是修复：策略依赖一个与"放碗"无关的设施状态，
  训练里没见过的组合（炉灶开着时放碗）就会失效。这与"方案 A（给全部物体）vs 方案 B（只给相关槽位）"直接相关。

**没动过的关节换成训练值（`--reset_unmoved`，`--zero_knob` 的推广）**：启动时从训练片段（与训练相同的划分）算出每条指令
"从来没动过的关节"——每个训练片段里变化范围都小于 5 毫米（滑动关节）/ 0.05 弧度（转动关节，类型从 MuJoCo 模型读）——
以及它们在训练数据里的取值（所有帧的均值）；执行该指令时策略看到的这些关节换成训练值，完成判断与评估仍用真实状态。
不针对具体关节，规则完全来自数据。结果在 `runs/libero/names/chain_C{1,2}_ep0100_n50_s0_report_repo_resetunmoved/`（日志同名 `.log`），
`--reposition --done_hold 1`，与不加诊断的同设置对比：

| 组合 | 被换的关节（阶段 2 的指令） | 不换：整条链 / 阶段 2 | 换成训练值：整条链 / 阶段 2 | 单独评估之积 |
|---|---|---|---|---|
| C1 打开中层抽屉 → 打开炉灶 | 三个抽屉（中层抽屉此时是拉开的） | 40/50 / 40/47 | **48/50 = 96.0%** / **48/48** | 92.1% |
| C2 打开炉灶 → 把碗放到炉灶上 | 三个抽屉 + 旋钮（旋钮此时是开的） | 1/50 / 1/49 | **47/50 = 94.0%** / **47/49** | 98.0% |

- **问题是系统性的，不是 C2 独有**：训练数据里除了"把碗放进上层抽屉"（上层抽屉开着），所有片段第一帧的 4 个设施关节都是 0，
  而且非目标关节在片段内几乎不动。任何改变了设施的技能后面接别的技能，后一个技能都会看到没见过的设施状态。
  C1 阶段 2 原来的 85%（单独评估 98%）也是这个原因：看到中层抽屉开着。
- C2 与 `--zero_knob` 的结果 50/50 逐回合相同（两个阶段都没动抽屉，抽屉的真实值就是 0）。
- C1 阶段 1 不再与单独评估逐回合相同（28/50）："打开中层抽屉"的训练数据里上层抽屉最多被碰动 1.7 毫米，训练值是均值 0.39 毫米，
  与真实值的微小差别让扩散采样走了不同的轨迹；阶段 1 48/50（单独评估 47/50，失败回合 ep 11、40 两边都有）。
- 这仍是诊断：真实系统里"没动过的关节"是训练集的统计，换值等于让策略忽略这些关节的真实状态。正式修复见"下一步"里的 A′
  （逐帧设状态生成反事实数据，让策略自己学会不依赖无关状态）。

**C4（反向的 C1：打开炉灶 → 打开中层抽屉）**（2026-12-16；`--chain C4 --reposition`，hold 10，50 回合，场景与起点用"turn on the stove"
所属任务的官方初始状态）。起因：接 GPT 上层（`scripts/run_upper.py`，中间层 names）的 C1 ep 3 里，上层在"打开中层抽屉"第一次 stalled
时改去开炉灶，之后回头拉抽屉七八次都失败；推测与 C2 是同一个问题、方向相反——"打开中层抽屉"的训练数据里炉灶都是关的。
预测与判据事先定下（阶段 2 对同一模型单独评估 #0，Fisher 双侧 p < 0.05）：names 显著更低；names + `--reset_unmoved`、A′、A′ + 物体都不显著更低。
结果在各模型目录的 `chain_C4_ep0100_n50_s0_report_repo_hold10[_resetunmoved]/`，日志同名 `.log`。

| 组 | 阶段 1 | 阶段 2 | 整条链 | 单独评估 #0 | p | 阶段 1 核对 |
|---|---|---|---|---|---|---|
| names | 49/50 | **0/49** | 0/50 | 47/50 | 5e-25（显著更低） | 50/50 |
| names + `--reset_unmoved` | 49/50 | 47/49 | 46/50 | 47/50 | 1 | 50/50 |
| A′（names_aug） | 50/50 | 47/50 | 47/50 | 49/50 | 0.62 | 50/50 |
| A′ + 物体（names_aug_objaug） | 50/50 | 46/50 | 46/50 | 49/50 | 0.36 | 50/50 |

- **三条预测都成立，推测得到支持**：炉灶开着时，基线"打开中层抽屉"0/49；只把策略看到的没动过的关节换成训练值就回到 47/49；
  A′（"打开中层抽屉 × 旋钮"的变体 96/96 被接受）和 A′ + 物体都不受影响。阶段 2 开始时旋钮 0.29~1.62 弧度（中位约 1.3），炉灶确实开着。
- 失败分类（`c3_world.episode` 的规则，有优先级）：names 49 个失败里拉开不足 13、中层抽屉处没拉开 26、离开柜子 10、**停在上层抽屉 0**、早接触 0——
  与 GPT 上层那次"卡在上层把手上"的症状不同：这里策略到了中层把手，但拉不开或只拉开一部分。其余三组共失败 9 个，也没有停在上层抽屉。
- 不按优先级的核对（只读已有记录，阶段 2 策略在动的步）：names 49 个失败里碰中层把手 ≥ 20 步的 39 个，碰上层把手 ≥ 20 步的 3 个，
  这 3 个同时也碰中层把手 ≥ 20 步；两者都不到 20 步的 10 个。碰过上层把手（≥ 1 步）的 16 个，多数只有 1~16 步。
  优先级只把 3 个"也在上层把手上停留过"的回合归进了中层，结论不变。

### 相关性的粒度（3b 设计"相关物体列表"接口时要用）

从 MuJoCo 运动链（标记点 → 所在刚体 → 链上的关节；关节 → 所在刚体 → 根刚体）可以统一推出"谓词参数 → 相关 token"，不用手写表。
这与 LIBERO 自己判断 open 时用的 `object_sites_dict[区域].joints` 一致。

| 谓词参数 | 相关 token |
|---|---|
| 可动物体（如 `akita_black_bowl_1`） | 该物体 |
| 区域 / 标记点（如 `flat_stove_1_cook_region`） | 该标记点 + 它运动链上的关节 |
| 整个设施（如 `flat_stove_1`） | 根刚体是它的全部标记点与关节 |

- 抽屉区域的运动链上正好是各自的抽屉关节；`flat_stove_1_cook_region` 挂在 `flat_stove_1_burner` 上，链上没有关节；
  旋钮关节 `flat_stove_1_button` 在另一个刚体 `flat_stove_1_button` 上。
- **粒度必须是部件级**：按上表，"把碗放到炉灶上"`on(碗, flat_stove_1_cook_region)` 的相关 token 是 {碗, cook_region}，旋钮不在里面；
  如果上层只给到整个设施（"炉灶"），旋钮就算相关，C2 的问题不会消失。BDDL 的参数恰好是部件级，
  所以"用 BDDL 模拟完美上层"比大模型自然给出的列表更精确——3b 的接口必须允许部件级（区域、标记点、关节）。
- 缺口："把盘子推到炉灶前"的目标 `main_table_stove_front_region` 是桌面上的区域，不在 7 个标记点里，这条指令的目标在观测中不存在。
- 两个同类物体都相关时（"把奶酪放进碗里"），相关性列表本身分不清角色，仍需要名字或角色标签。

### 反事实数据增强（A′，`scripts/augment_fixtures.py`）

目的：让策略自己不依赖与任务无关的设施状态（`--reset_unmoved` 只是诊断）。不开环重放动作（已验证会累积误差），而是逐帧设状态：
- 对每个训练片段，找出片段内变化小于 5 毫米（滑动关节）/ 0.05 弧度（转动关节）的设施关节；在数据集里该关节出现过的范围内
  均匀抽 2 个新值（整个片段用同一个值，**每个变体只改一个关节**）。下层抽屉在所有示教里只动过 1.7 毫米，没有可抽的值，不增强。
- 先恢复示教的设施摆放，再逐帧：设原状态、记录与"被改关节带动的刚体"接触的机器人 / 物体；改关节（qpos = 新值，qvel = 0）、
  forward、再记录接触，读标记点与设施关节。
- 拒绝条件（主原因按此优先级）：**原有支撑接触**（原始帧里任何物体或机器人碰着被改的刚体——改了会悬空或穿透）、
  **新增接触**（改后撞上机器人或物体）、**目标谓词**（改后片段第一帧目标为真，或片段结束时为假）。
- 变体只存 `site_pos`、`fixture_qpos`，其余字段和动作取原片段（被改关节只带动设施自己的刚体，与它接触的样本都已拒绝）。
- 所有 geom 的 margin 为 0，接触表里的都是真接触；判断"接触"不另设阈值。

**测试**（`tests/test_augment_fixtures.py`，6 项通过）：不改关节时与原提取逐位相同；改中层抽屉后标记点与 `verify_extraction.py`
只用 XML 文本算的位置差 0.0000 毫米，且只有中层抽屉区域移动；走 LIBERO `set_state` + `read_state` 完整重读，物体 / 末端 / 夹爪与原片段、
标记点 / 设施关节与变体都逐位相同；碗在抽屉里时改抽屉 → 原有支撑接触；构造"抽屉拉开会撞上碗" → 新增接触；
"打开中层抽屉"里把中层抽屉改成关着 → 目标谓词；放碗片段改旋钮 → 接收。

**结果**（528 个训练片段，2 分钟，日志 `runs/libero/augment_fixtures.log`，统计 `data/cerebel/libero_goal_states_aug_stats.json`）：
接收 1969/2772 = 71.0%，共 1969 个变体，每个片段 2~6 个（平均 3.74）。拒绝的主原因：新增接触 739、原有支撑接触 64、目标谓词 0；
接触对象：机器人 711、碗 232、酒瓶 74、奶酪 23。每条指令 × 每个关节（接收 / 尝试；"动过" = 该片段里这个关节被动过，不增强）：

| # | 指令 | 上层抽屉 | 中层抽屉 | 旋钮 |
|---|---|---|---|---|
| 0 | 打开中层抽屉 | 2/96，最大拉开 1 厘米 | 动过 | 96/96 |
| 1 | 把碗放到炉灶上 | 66/96，最大拉开 10 厘米 | 66/96，最大拉开 10 厘米 | 96/96 |
| 2 | 把酒瓶放到柜顶 | 22/94，最大拉开 14 厘米 | 89/94，最大拉开 16 厘米 | 94/94 |
| 3 | 打开上层抽屉 | 动过 | 96/96，最大拉开 16 厘米 | 96/96 |
| 4 | 把碗放进上层抽屉 | 动过 | 76/96，最大拉开 15 厘米 | 96/96 |
| 5 | 把碗放到柜顶 | 38/96，最大拉开 8 厘米 | 51/96，最大拉开 13 厘米 | 96/96 |
| 6 | 把盘子推到炉灶前 | 14/96，最大拉开 3 厘米 | 8/96，最大拉开 2 厘米 | 96/96 |
| 7 | 把奶酪放进碗里 | 22/96，最大拉开 8 厘米 | 30/96，最大拉开 10 厘米 | 96/96 |
| 8 | 打开炉灶 | 96/96，最大拉开 16 厘米 | 96/96，最大拉开 16 厘米 | 动过 |
| 9 | 把碗放到盘子上 | 30/94，最大拉开 7 厘米 | 30/94，最大拉开 5 厘米 | 94/94 |
| 10 | 把酒瓶放到酒架上 | 88/96，最大拉开 16 厘米 | 93/96，最大拉开 16 厘米 | 96/96 |

- **旋钮在所有没动它的指令里 100% 接收**（旋钮小，不在任何轨迹上）。
- **抽屉大开的变体只在不经过柜子的指令里被接收**：机械臂要经过柜子附近的指令，拉开的抽屉会撞上手臂，接收的最大拉开量只有 2~13 厘米
  （上表）；"打开中层抽屉"里改上层抽屉几乎全被拒绝（2/96：手臂碰着上层抽屉，或拉开的上层抽屉挡住手臂）。
  这是 A′ 的固有局限：同一组动作在抽屉大开时做不出来，需要新示教或由上层先关抽屉。
- 诊断用到的两种情况都有覆盖：C1 第二步（打开炉灶，中层抽屉拉开）——"打开炉灶 × 中层抽屉"96/96，其中 19% 拉开 ≥ 14 厘米；
  C2 第二步（把碗放到炉灶上，炉灶开着）——"把碗放到炉灶上 × 旋钮"96/96，其中 24% ≥ 0.7 弧度。
- 2 个片段因原片段本身不满足目标谓词而跳过（`put_the_wine_bottle_on_top_of_the_cabinet/demo_22`、`put_the_bowl_on_the_plate/demo_49`）：
  states 只存到最后一个动作之前，这两条示教的目标在执行完最后一个动作后才成立（已逐条验证）。
- 局限：每个变体只改一个关节，多个设施同时不在默认状态的组合不在增强数据里。
  物体增强（见"物体状态增强"）同样每个变体只改一个物体；而且 S2 的位姿相对设施根刚体、不管设施内部的活动部件，
  "碗在抽屉里"这类状态覆盖不到（"碗→上抽屉"的终态换到抽屉关着的场景后只成功 7 个，都不在抽屉里）。

### A′ 评估结果（`runs/libero/names_aug/ep0100.pt`，与基线 `names/ep0100.pt` 同样的超参数与种子，只多了 `--aug`）

训练日志 `runs/libero/names_aug.log`（最终验证 loss 0.0408，基线 0.0416）；单独评估 `names_aug/eval_ep0100_n50_s0/`
（日志 `runs/libero/eval_names_aug_ep0100.log`）；链式评估在 `names_aug/chain_*/`，日志为同名 `.log`。
链式评估：C1~C3 开 `--reposition`，任务 3 不开；"hold 1" = `--done_hold 1`，"hold 10" = 默认。每格是整条链 / 阶段 2。

| 评估 | 基线 names | A′ names_aug | 参照 |
|---|---|---|---|
| 单独评估，11 条平均 | 489/550 = 88.9% | 479/550 = 87.1% | |
| C1 打开中层抽屉 → 打开炉灶，hold 1 | 40/50 / 40/47 | **49/50 / 49/49** | `--reset_unmoved` 48/50 / 48/48；A′ 单独评估之积 98% |
| C1，hold 10 | 35/50 / 35/47 | **48/50 / 48/49** | |
| C2 打开炉灶 → 把碗放到炉灶上，hold 1 | 1/50 / 1/49 | **48/50 / 48/50** | `--reset_unmoved` 47/50 / 47/49；之积 98% |
| C2，hold 10 | 5/50 / 6/49 | **49/50 / 49/50** | |
| C3 酒瓶放到酒架 → 打开中层抽屉，hold 1 | 17/50 / 30/34 | 3/50 / 17/37 | 之积 74% × 98% = 72.5% |
| C3，hold 10 | 29/50 / 29/33 | 13/50 / 15/34 | |
| 任务 3，hold 1 | 41/50 / 41/45 | 36/50 / 36/40 | 之积 80% × 86% = 68.8% |
| 任务 3，hold 10 | 42/50 / 42/45 | 39/50 / 39/40 | |

基线的 C1、C2 hold 10 是这次补跑的（`names/chain_C{1,2}_ep0100_n50_s0_report_repo_hold10/`）。8 组链式评估的阶段 1 都与 A′ 自己的单独评估 50/50 逐回合一致。

- **A′ 修好了目标问题，不需要任何运行时干预**：C1 阶段 2 40/47 → 49/49，C2 阶段 2 1/49 → 48/50，追平或超过只在诊断时才有的
  `--reset_unmoved`（48/48、47/49）。策略自己学会了不依赖与任务无关的设施状态。
- **单独评估没有可测出的变化**：87.1% 对 88.9%，差值的标准误约 2 个百分点。差得最多的是 #7 把奶酪放进碗里（28/50 对 34/50）、
  #9 把碗放到盘子上（43 对 48）、#3 打开上层抽屉（40 对 45），#6、#10、#0 反而更高（47 对 45、37 对 34、49 对 47），都在单条指令的噪声内。
  任务 3 链的差别来自阶段 1（单独评估 #3 为 40/50 对 45/50），阶段 2 相当（36/40、39/40 对 41/45、42/45）。
- **C3 阶段 2 明显变差**：阶段 2 从 30/34 降到 17/37（全部是超时）。按移位后"把酒瓶放到酒架上"的谓词分开：
  成立时 A′ 3/16、基线 17/18；不成立时 A′ 14/21、基线 13/16。这个分组混了仍斜躺在酒架上的回合，已废弃；按酒瓶实际高度：
  仍在酒架上 A′ 5/24、基线 26/28，在桌上 A′ 12/13、基线 4/6（见下一节）。也就是 A′ 不会在"酒瓶在酒架上"时打开中层抽屉。
  酒瓶位置是物体状态，A′ 没有增强物体状态，两个模型面对的都是训练里没见过的情况。后续的诊断与种子实验见下一节。

### C3 第二步：A′ 与种子实验（2026-12-15）

结论：
- 单独评估：A′ 比基线低约 2 个点（88.9→87.1，86.9→84.7），每种子各自在噪声内，但两种子方向一致，待观察。
- C3 第二步（hold 1，开移位）：A′ 在两个种子上都显著更差。种子 0：17/37 对 30/34；种子 1：26/38 对 36/40；合并 57% 对 89%
  （Fisher 精确检验 p = 0.0002、0.025，合并 1.4e-5）。
- 失败模式随种子不同：种子 0 的 A′ 常早接触柜子（15/37），种子 1 的 A′ 几乎无早接触（1/38）。逐回合检查与按酒瓶实际高度的分组
  见本节最后"按酒瓶实际高度分组与失败分类"；原先"种子 1 的 A′ 在两种酒瓶状态下各降约 20 点"是按完成谓词分组得出的，
  按实际高度，A′ 的失败全在酒瓶仍在酒架上时。
- `--reset_unmoved_objects`（真值重置，仅作诊断，不是修复）将 4 个模型都拉回 ≥90%，支持"酒瓶处于训练未见状态"是主因；A′ 对此更敏感。
  基线也受轻微影响（names_s1 在架上 21/24→24/24）。
- 位置/朝向拆解（谓词成立组 10/16、11/16 对诊断 13/16）仅种子 0，样本太小，无法区分两者贡献。
  早接触在这组里是只换位置 6/37、只换朝向 0/37、都换 0/37、不换 15/37（只换位置对只换朝向 p = 0.025）；
  但种子 1 的 A′ 本来就几乎没有早接触，这只说明种子 0 的坏路线，不能推广。
- 原始表：`runs/libero/route_table_C3_seeds.md`
- 后续：物体状态增强（见"物体状态增强"）后，A′ + 物体增强在"酒瓶在酒架上"组 49/50（两种子合并），names + 物体增强 59/59。

**新增的记录与工具**（只读，不改上层与中间层的行为）
- `run_chain.py` 评估方逐步记录：末端位置与朝向、所在阶段、这一步是移位器（r）还是策略（p）在动（`traj`）；
  机械臂（含夹爪）与设施 geom 的接触（`contacts`，标签"刚体名:geom 名"，抽屉把手另标"(把手)"：带滑动关节的设施刚体里，
  沿拉开方向距最外侧 geom 不到 2.5 厘米的 geom = 横杆与两根支柱，前面板在横杆后 2.7 厘米）；阶段 2 策略开始时的设施几何（`route_geom`）。
  加了记录之后重跑种子 0 的 hold 1 / hold 10（`*_route/` 目录），4 组都与之前的运行 50 个回合逐回合相同（事件、步数、结局）。
- `--reset_unmoved_objects [both|pos|rot]`：启动时从训练片段算出每条指令"从来没被移动过的物体"（每个训练片段里相对第一帧的最大位移
  都小于 1 厘米；被碰到的物体会动 1.5 厘米以上，没碰到的最多 0.7 厘米）；执行该指令时策略看到的这些物体换成本回合第一帧的位姿
  （pos 只换位置、rot 只换朝向）。只改策略输入；可以与 `--reset_unmoved` 同时用。
- **早接触** = 阶段 2 策略开始后（按执行的策略动作计数，示教按片段的帧计数）不到 50 步就碰到柜子。

**路线：示教里没有早接触**（`route_metrics.py --demos`，指令 #0 的 48 段训练示教，逐帧 set_state 复现接触；
`runs/libero/route_demos_open_middle.{json,log}`）
- 第一次碰柜子在第 84 步（中位数，67~107），没有一段早于 50 步；早接触只出现在策略回合里。
- 示教贴近柜面（进入柜面外侧 5 厘米）在第 76 步（62~105），比中层把手高 5.1 厘米（−0.6~+8.0），偏航偏差 82°（68~88）：
  正常做法是从把手上方下来、两指并排勾住横杆。
- **几何指标分不开路线**：以"目标把手与上方把手高度差的一半"（3.7 厘米）为界，48 段示教里 37 段算"高处贴近"，与接触时间对不上；
  所以路线标签用接触时间。第一次碰到的部件（如上层把手）在成功与失败回合里都常见，也不能区分。
- 种子 0 的 names_aug（hold 1）：移位后谓词成立且失败的 13 回合第一次碰柜子在第 34 步（27~127），成功回合在第 69 步以后；
  第一次碰到的部件：上层把手 9、柜子底座 3、中层把手 1。

**种子实验**（`names_s1`、`names_aug_s1`：与种子 0 同样的超参数，只有 `--seed 1`；最终验证 loss 0.0459、0.0446）
- 单独评估（日志 `runs/libero/eval_names{,_aug}_s1_ep0100.log`）：names_s1 478/550 = 86.9%，names_aug_s1 466/550 = 84.7%。
  #10 把酒瓶放到酒架上 40/50 对 38/50，#0 打开中层抽屉都是 47/50。
- C3 链（开移位；结果在 `runs/libero/<模型>/chain_C3_ep0100_n50_s0_report_repo*/`，日志同名 `.log`）。不加诊断时阶段 1 都与各自的单独评估
  50/50 逐回合一致；诊断在阶段 1 也会换掉放酒瓶时没动过的物体，names_aug 的 both（hold 1、hold 10）与 rot 有 1 个回合不同，其余 50/50。
  每格：阶段 2 成功 / 回合数，括号里是早接触；"诊断" = `--reset_unmoved_objects`。
  两列按移位后"把酒瓶放到酒架上"的谓词分组：这个分组已废弃（谓词不成立的回合里不少酒瓶仍斜躺在酒架上），
  hold 1 按酒瓶实际高度的分组见本节最后；其他设置没有逐步记录，分不开。

| 模型 | 设置 | 移位后谓词成立 | 谓词不成立 | 阶段 2 合计 | 整条链 |
|---|---|---|---|---|---|
| names（种子 0） | hold 1 | 17/18（0） | 13/16（0） | 30/34 | 17/50 |
| | hold 10 | 29/33（0） | — | 29/33 | 29/50 |
| | hold 1 + 诊断 | 16/18（0） | 16/16（0） | 32/34 | 16/50 |
| | hold 10 + 诊断 | 30/33（0） | — | 30/33 | 30/50 |
| names_aug（种子 0） | hold 1 | **3/16（9）** | 14/21（6） | **17/37** | 3/50 |
| | hold 10 | **13/28（9）** | 2/6（4） | **15/34** | 13/50 |
| | hold 1 + 诊断 | 13/16（0） | 21/21（0） | 34/37 | 13/50 |
| | hold 10 + 诊断 | 26/28（0） | 6/6（0） | 32/34 | 26/50 |
| | hold 1 + 只换位置 | 10/16（3） | 15/21（3） | 25/37 | 10/50 |
| | hold 1 + 只换朝向 | 11/16（0） | 18/21（0） | 29/37 | 11/50 |
| names_s1 | hold 1 | 21/24（0） | 15/16（0） | 36/40 | 21/50 |
| | hold 10 | 34/37（0） | 2/2（0） | 36/39 | 34/50 |
| | hold 1 + 诊断 | 24/24（0） | 15/16（0） | 39/40 | 24/50 |
| | hold 10 + 诊断 | 38/38（0） | 1/1（0） | 39/39 | 38/50 |
| names_aug_s1 | hold 1 | **15/22（0）** | **11/16（1）** | **26/38** | 15/50 |
| | hold 10 | 25/31（0） | 4/5（0） | 29/36 | 25/50 |
| | hold 1 + 诊断 | 21/22（0） | 16/16（0） | 37/38 | 21/50 |
| | hold 10 + 诊断 | 29/31（0） | 5/5（0） | 34/36 | 29/50 |

- "—"：hold 10 时 names 没有一个回合在移位后谓词不成立（等谓词连续成立 10 步才交接，酒瓶已放稳）。
- "整条链"要求结束时两条指令的谓词同时成立（酒瓶仍在酒架上），所以 hold 1 时远低于阶段 2：酒瓶常在交接前后掉下（见"消抖与旋钮诊断"）。
  单独评估之积：names 63.9%、names_aug 72.5%、names_s1 75.2%、names_aug_s1 71.4%。
- 种子 0 的 hold 1 / hold 10（`*_route/`）与"A′ 评估结果"一节的数字相同，是加了轨迹记录后的重跑。

**敏感性分析**（`scripts/sensitivity_objects.py`，只做前向；`runs/libero/sensitivity_objects.{json,npz,log}`）
- 方法：指令 #0 的全部窗口（训练 6422、验证 255），只改一个无关物体（两帧观测都改，名字向量不动），扩散噪声改前改后逐位相同；
  指标 = 前 8 步动作的位置分量之和 × 0.05 米（末端目标的累计位移）的变化 |Δ|。参照：不改观测、只换一组噪声，|Δ| 中位数 5.6 厘米，
  约一半窗口超过 5.6 厘米。"到酒架" = 训练示教 #10 里酒瓶的平均位移（29.1 厘米）；"酒架姿态" = #10 示教末帧的平均位置 +
  离 Markley 平均朝向最近的一条示教（demo_19，4.5°）的末帧朝向；"酒架朝向" = 只换朝向。
- 被否定的猜想"A′ 更依赖酒瓶的位置"：按中位数，A′ 对奶酪、盘子更不敏感，对酒瓶相当（只有 z+20 更大），且对酒瓶的反应方向与位移相反。
- 尾部（训练窗口，|Δ| > 5.6 厘米的比例，names 对 names_aug）：酒瓶 z+20 3% 对 15%，酒瓶到酒架 7% 对 16%，
  **只换酒瓶朝向 1% 对 21%**，酒架姿态 22% 对 18%；奶酪到酒架 75% 对 12%，盘子到酒架 8% 对 1%。
  A′ 的变化集中在少数窗口：对酒瓶（尤其朝向）有更多"大改变"，对其他物体反而更少。
- 只看片段开头 30 步（路线在起步时就定了），两个模型对酒瓶的大改变都很少（≤ 5%），离线分析没有直接复现闭环里起步就撞柜子的现象。
- 只有种子 0 的两个模型做过敏感性分析。

**按酒瓶实际高度分组与失败分类**（2026-12-16；`scripts/c3_world.py`，规则与阈值见它的 docstring）

`run_chain.py` 加了逐步记录 `world`（设施关节 4、夹爪两指、4 个物体的位置与四元数）；4 个模型的 C3 hold 1 用它重跑
（`runs/libero/<模型>/chain_C3_ep0100_n50_s0_report_repo_world/`，日志同名 `.log`），都与之前的运行 50 个回合逐回合相同。

```bash
python scripts/c3_world.py runs/libero/{names,names_aug,names_s1,names_aug_s1}/chain_C3_ep0100_n50_s0_report_repo_world [--episodes]
```

- 按酒瓶实际高度分组（> 1.10 米算在酒架上；原按完成谓词分的"已掉下"组混了斜躺在架上的回合，已废弃）：
  - 酒瓶仍在酒架上：A′ 25/56 对基线 56/62（两种子合并，Fisher p = 9e-8）。酒瓶在酒架上时从不是立着的：谓词成立时斜插在架上
    （倾斜约 59°），不成立时更斜（中位约 70°）；两种情况下两种子合并 A′ 都明显更差（18/38 对 38/42，p = 3e-5；7/18 对 18/20，p = 0.002）。
  - 酒瓶在桌上：A′ 18/19 对基线 10/12（p = 0.54），无差别。
  - 结论：A′ 只在"酒瓶在酒架上"（打开中层抽屉的示教中从未出现）时变差，两种子一致；失败方式随种子不同。
- 失败分类（规则与阈值见 `scripts/c3_world.py`）：种子 0 的 A′ 以"停在上层抽屉"为主（16/20，其中 14 个早接触，7 个把上层抽屉拉开了
  12~16 厘米）；种子 1 的 A′ 分散，"离开柜子"最多（6/12，其中 5 个空中合爪，示教中夹爪从不合到 3.9 厘米以下）。
  基线失败也以"离开柜子"为主（5/8）。
- A′ 失败中仅 4/32 是在中层抽屉上失手（拉开不足 2、中层抽屉处没拉开 2），其余为去错位置，支持"被场景带入其他任务模式"的假设；
  轨迹归类的结果见下面"轨迹归类"。

| 模型 | 酒瓶在酒架上 | 其中谓词成立 | 其中谓词不成立 | 在桌上 |
|---|---|---|---|---|
| names | 26/28 | 17/18 | 9/10 | 4/6 |
| names_aug | **5/24** | 3/16 | 2/8 | 12/13 |
| names_s1 | 30/34 | 21/24 | 9/10 | 6/6 |
| names_aug_s1 | **20/32** | 15/22 | 5/10 | 6/6 |

| 模型 | 阶段 2 失败 | 拉开不足 | 中层抽屉处没拉开 | 停在上层抽屉 | 离开柜子 | 早接触 | 合爪 | 成功回合里合爪 |
|---|---|---|---|---|---|---|---|---|
| names | 4（架上 2） | 0 | 1 | 1 | 2 | 0 | 1 | 0/30 |
| names_aug | 20（架上 19） | 1 | 0 | 16 | 3 | 15 | 2 | 0/17 |
| names_s1 | 4（架上 4） | 0 | 1 | 0 | 3 | 0 | 3 | 0/36 |
| names_aug_s1 | 12（架上 12） | 1 | 2 | 3 | 6 | 1 | 5 | 1/26 |

- 每个失败回合按先后顺序只归一类，有的回合是混合的（如 names_s1 ep 33 先碰中层把手 25 步，再离开柜子合爪）。
- "离开柜子"的 14 个回合（4 个模型合计）里 10 个到了盘子附近（离盘子最近 3~8 厘米）；合爪的 9 个回合，合爪时最近的物体
  在 9~17 厘米外，抓的是空气；常碰动碗或盘子。

**轨迹归类：失败回合像不像别的训练指令**（2026-12-16；`scripts/traj_classify.py`，输出 `runs/libero/traj_classify_C3/`：
`report.md`、`results.json`、`validation.json`、`cabinet_rollouts.json`）

```bash
python -u scripts/traj_classify.py --selftest        # 子序列 DTW 与逐格实现对照、按弧长取点
python -u scripts/traj_classify.py --validate_only   # 数据检查 + V1~V4（约 20 秒）
python -u scripts/traj_classify.py                   # 全部，含正式分析与敏感性（约 2 分钟，RTX 4090）
```

- 方法（参数与解读规则在看结果之前定下，之后没改）：
  - 数据：4 个模型 C3 hold 1 的 `_world` 重跑；第二步从移位结束、策略开始动取起到回合结束（移位是固定动作）。
    示教 = 训练片段 528 个（11 条指令各 48，与训练相同的划分）。
  - 柜体坐标系：柜子根刚体每次 reset 在 x、y 各约 ±1 厘米随机（示教与回放的极差都约 20 毫米），z 与朝向不变；
    末端位置一律减去柜子根刚体的位置。示教从 `model_file` 读；回放按回合的种子重建 reset 读，与 run_chain 记录的中层把手位置相差 ≤ 0.13 毫米。
  - 特征 [x, y, z, w·g]（g = 两指间距，w = 1.25：全开到全合 ≈ 10 厘米），按这条路径的长度每 1 厘米取一点（去掉停顿、保留原地合爪）。
  - 子序列 DTW：示教必须完整匹配，回放一侧两端自由；距离按示教点数归一化。某条指令的得分 = 最近 5 条示教的平均。
    接受阈值 = 示教留一法（同样的子序列匹配）的 95 分位（1.83~4.41 厘米，最严的是"开上抽屉"）。
    每个回放报告全部被接受的匹配（指令、距离、步数区间；同一指令只留互不重叠的）。
  - 解读规则：只有被接受的匹配算证据；"最近但未接受"一律记为证据不足；结论写成下限。
- 第一版（整条轨迹重采样成 100 点、示教一侧开头自由、两端末尾对齐）V3 为 0/7，按约定停下：失败回合跑满 300 步，
  拉开上层抽屉之后还有约 200 步，整条比较把这一段也算进距离。改成子序列匹配后重做全部验证。
- 验证：
  - V1 示教留一法 524/528；
  - V2 成功回合 105/109 = 96.3%（最近是"开中抽屉"且被接受，标准 ≥ 90%）；
  - V3 部分通过（最近 7/7，被接受 4/7，区间覆盖拉到 12 厘米那一步 3/7；ep 28 差 1 步）；
  - V4 特异性：109 个成功回合对其他指令 0 误匹配，149 个成功的第一步（酒瓶放酒架）对其他 10 条指令 0 误匹配。
  - 阈值偏保守，"无被接受匹配"不等于"不像"。成功回合也会出现"最近是开上抽屉、未接受"（names ep 39、names_aug_s1 ep 18），
    所以只看最近的指令不能当证据。

| 模型 | 失败 | 开中抽屉 | 开上抽屉 | 其他 9 条指令 | 无被接受匹配 |
|---|---|---|---|---|---|
| names | 4 | 1 | 0 | 0 | 3 |
| names_aug | 20 | 3 | **4** | 0 | 13 |
| names_s1 | 4 | 3 | 0 | 0 | 1 |
| names_aug_s1 | 12 | 1 | 0 | 0 | 11 |

（每格 = 失败回合中对该指令有被接受匹配的回合数，一个回合可计入多格；逐回合表见 `report.md`。）

- 下限：names_aug 至少 4/20 个失败回合有可靠证据像"开上抽屉"（ep 8、19、28、48，匹配区间从第二步开头到第 67~106 步）；
  names_aug_s1 0/12；两个基线 0/4。没有任何失败回合被接受为盘子、碗类任务。
  对"开中抽屉"有被接受匹配的失败回合共 8 个：拉开不足 2 个，其余是先做了一段像开中抽屉的动作再离开（如 names_s1 ep 20、47）。
- 敏感性（只报告，主结果不变）：
  - 99 分位：像其他指令的失败回合 4 → 6/40（names_aug ep 18、29 多了"开上抽屉"），V4 仍为 0 误匹配；
  - 留一法最大值：12/40（names_aug 多 7 个"开上抽屉"，names_aug_s1 ep 33 多 1 个），但 V4a 出现 3 个误匹配；
  - k = 1、w ∈ {0, 2.5}、取点 0.5 / 2 厘米：4~5/40；变化几乎都是"开中抽屉"是否被接受（这几个距离 3.31~3.49，紧贴阈值 3.50）。
- names_aug_s1 ep 18（成功，最近是"开上抽屉"，唯一合过爪的成功回合）：没有先去上层抽屉。移位后末端在中层把手左 24 厘米、上 16 厘米，
  先横向越过把手到右 11 厘米，第 80 步前后在空中合了一下爪（离最近的盘子 21 厘米），再回到把手高度、从上方 4 厘米贴近柜子，
  第 146~149 步擦过上层把手，第 152 步勾住中层把手，第 179 步拉开。
- 判断：
  - 种子 0：部分支持"被场景带入其他任务模式"——至少 4/20 个失败回合在做"开上抽屉"（99 分位下 6/20，特异性不受影响）；
    其余 13 个（多为停在上层抽屉）最近的也是"开上抽屉"，但未被接受，证据不足。
  - 种子 1：不支持——12 个失败回合在任何设置下都不完整地像任何一条训练指令（只有阈值放到最大值、特异性下降时多 1 个"开上抽屉"）；
    "离开柜子、空中合爪"不匹配任何盘子、碗类任务。
  - 局限：示教必须完整匹配，策略只执行了别的任务的一部分（如只伸向某个物体）检测不到，所以种子 1 只能说"不像任何一条完整的训练任务"；
    只有两个训练种子，两者表现不同。

### 物体状态增强（`scripts/augment_objects.py`，2026-12-16）

C3 里 A′ 在酒瓶仍在酒架上时变差：酒瓶在酒架上是"打开中层抽屉"的训练数据里从没出现的物体状态。A′ 只增强设施关节，
这里用同一套做法增强物体状态。

```bash
python -u scripts/augment_objects.py                     # → data/cerebel/libero_goal_states_objaug.hdf5 + 同名 _stats.json（约 6 分钟）
python -u scripts/augment_objects.py --coverage data/cerebel/libero_goal_states_objaug.hdf5   # 只读：覆盖统计
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_augment_objects.py -s                    # 9 项
```

做法（与 A′ 相同，逐帧设状态，不开环重放）：
- **非目标物体**：与 `run_chain.py --reset_unmoved_objects` 同一条数据规则（`cerebel.evaluation.diagnostics.unmoved_objects`）——该原子指令的每个训练片段里
  位移都 < 1 厘米。按原子指令划分：#0、#3、#8 是全部 4 个物体；#1 酒瓶、盘子；#2 碗、奶酪、盘子；#4 盘子；#5 酒瓶、盘子；
  #6 碗、酒瓶；#7 酒瓶、盘子；#9 酒瓶（盘子在个别片段里被碰动过 ≥ 1 厘米）；#10 碗、奶酪、盘子。
- **每个（训练片段, 非目标物体）2 个变体**，每个以概率 0.5 用 S2、否则用 S1（`--s2_frac`），同一种采样最多试 10 次：
  - S1 投放：投放区 = 训练数据里物体出现过的 xy 范围（全部训练片段、全部物体、全部帧的并集，与 set 模态共享归一化统计量的
    口径一致：x −0.275~0.116、y −0.262~0.266 米）；xy 以 0.5 的概率取某个设施根刚体附近（σ 5 厘米，落到投放区外就重抽），
    否则在投放区里均匀取；原朝向先随机偏航、再倾斜 ≤ 90°；向下打射线找表面。
  - S2 其他技能终态：物体在其他指令训练片段最后一帧的位姿（只取它在该片段里移动过 ≥ 1 厘米的），表示在当时接触的支撑设施的
    根刚体坐标系下（只接触桌面用世界系；只接触别的自由物体或悬空时不用），换到目标示教场景里同一设施的位置；
    加抖动（位置 σ 1 厘米，倾斜 σ 10°），抬高 1 厘米。可用的终态：碗 153（炉灶 48、柜子 93、桌面 12），奶酪 48（桌面 45：
    推盘子时被推动），酒瓶 99（酒架 48、柜子 47、桌面 4），盘子 49（桌面）；"奶酪→碗"的奶酪、"碗→盘子"的碗支撑是自由物体，不用。
  - 物理放稳：在片段第一帧的状态上（先恢复该示教的设施摆放），只让这个物体动，其他自由度每步复原；放稳后必须有支撑、
    不接触机械臂或其他自由物体、没掉下桌面。支撑集 = 放稳后与它接触的刚体。
- **逐帧检查**（主原因按此优先级）：机械臂接触、物体接触、设施部件接触（支撑集以外的刚体，如拉开的抽屉）、支撑件移动
  （支撑集里的刚体在片段中位移 ≥ 1 毫米）、目标谓词（第一帧为真或结束帧为假，同 A′）。
- 变体存每帧重新读出的 `obj_pos`、`obj_quat`（与提取同一套读法），其余原始量和动作取原片段；接入训练同 A′（`--aug` 可以给多个文件）。

**测试**（`tests/test_augment_objects.py`，9 项通过）：不换物体时与原提取逐位相同；S2 换算后酒瓶相对酒架标记点的位置与源示教相同
（两边的标记点只用 XML 文本算，差 0.000000 毫米）；酒瓶放稳在酒架上的变体经 LIBERO 完整重读逐位相同；机械臂接触、拉开抽屉撞上
（设施部件接触）、物体接触、谓词改变、支撑件移动五种拒绝；`variant_obs` 只改该物体的 9 维，A′ 与物体变体合并读取时 A′ 部分不变。

**结果**（日志 `runs/libero/augment_objects.log`，约 6 分钟）：2652 个变体，526/528 个训练片段有变体（平均 5.02，A′ 3.73），
按窗口平均取到原片段的概率 0.20（A′ + 物体合并时 0.11）；跳过的 2 个片段与 A′ 相同（原片段本身不满足目标谓词）。
第一版（S1 投放区 = 物体与设施根刚体 xy 的包围盒外扩 5 厘米）留作对照：`data/cerebel/libero_goal_states_objaug_v1_scenebox.hdf5`、
`runs/libero/augment_objects_v1_scenebox.log`（2654 个变体；S2 与现在逐个相同）。

| 采样 | 物体 | 名额填满 | 每次尝试接受率 | 最终支撑（前几位） |
|---|---|---|---|---|
| S1 | 碗 | 297/297 | 50% | 柜子 91、桌面 60、酒架 59、炉灶 48 |
| | 奶酪 | 258/259 | 63% | 桌面 72、酒架 67、柜子 57 |
| | 盘子 | 419/420 | 49% | 柜子 113、酒架 110、桌面 74 |
| | 酒瓶 | 375/375 | 58% | 桌面 161、柜子 82、酒架 50 |
| S2 | 碗 | 277/277 | 59% | 炉灶 148、柜子 95、桌面 34 |
| | 奶酪 | 219/219 | 100% | 桌面 218 |
| | 盘子 | 416/442 | 30% | 桌面 394 |
| | 酒瓶 | 391/391 | 81% | 酒架 205、柜子 120、桌面 33 |

- 拒绝：放稳阶段主要是放不稳（S2 的盘子 699 次：薄，加倾斜抖动后摇晃不停）、S1 设施附近抽不到投放区内的点（315 次：
  有的设施根刚体在投放区边上或外面）和射线落在机械臂上；逐帧检查阶段机械臂接触 S1 114 / S2 158 次，物体接触 106 / 41 次，
  支撑件移动 3 次，设施部件接触 0 次，目标谓词 0 次。
- S1 的支撑很分散，包括不现实但物理上稳定的状态（盘子、奶酪放在酒架上）；S2 集中在别的技能真实留下的状态。
- **"打开中层抽屉"里的酒瓶**（对照 C3 失败时：谓词成立约 59°，不成立 60~90°）：S2 有 27/48 在酒架上（支撑含酒架且高于 1.10 米），
  倾斜 58~62° 16 个、62~70° 6 个、70~90° 5 个，覆盖了 C3 的范围；S1 只有 4/48（1 个 58~62°，3 个 > 90° 不现实）。合计 31/96。
  训练"打开中层抽屉"时按窗口平均看到酒瓶在酒架上的样本：names + 物体增强 7.2%，A′ + 物体增强 5.9%（合并后这条指令的样本里
  原片段 9.1%、A′ 变体 18.5%、物体变体 72.5%；只加物体增强时原片段 11.1%）。
- 局限（与 A′"每个变体只改一个关节"记在一起）：S2 的位姿相对设施根刚体，不管设施内部的活动部件。"碗→上抽屉"的终态相对柜体，
  换到抽屉关着的场景后只成功 7 个（5 个落在柜子上、2 个桌上），等于没覆盖"碗在抽屉里"。
- **归一化：(a) 和 (b) 都做**。第一版的物体变体有 878/2654 个（33%，S1 799 个）在原数据范围之外，若归一化包含变体，`objects` 的
  x、y 范围会扩大约 2.5 / 2.2 倍。现在 (b) S1 只在原数据范围内投放（放稳后仍有 193/1349 个滚或滑到范围外，S2 有 79/1303 个），
  (a) `stats()` 只用原片段：无增强、A′、物体、A′ + 物体四种组合的 10 个归一化缓冲区都与 `runs/libero/names` 基线逐位相同
  （用会撑大范围的第一版变体也验过）；不加增强时第 0 个 epoch 与基线逐字相同（train 0.3408，val 0.1179）。
  变体里超出原范围的值归一化后超出 [-1, 1]：x −1.88~2.80、y −1.72~2.21。

**评估标准（训练前定下，看到结果后不改）**：
- 主指标：C3 第二步"酒瓶在酒架上"（阶段 2 开始时酒瓶高于 1.10 米，`c3_world.py` 的分组）组的成功率，两种子合并；
  A′ + 物体增强对比 A′（25/56）和基线（56/62）。C3 用 hold 1、开移位、带 world 记录。
- 次指标：names + 物体增强对比 names（同上分组）；单独评估的 11 条平均。
- 训练：names + 物体增强、A′ + 物体增强，各种子 0、1（`--aug` 给物体变体文件；A′ + 物体时两个文件合并）。

**结果**（`runs/libero/{names,names_aug}_objaug{,_s1}/`；训练日志同名 `.log`，单独评估日志 `runs/libero/eval_*_objaug*_ep0100.log`，
C3 在各自的 `chain_C3_ep0100_n50_s0_report_repo_world/`；8 个模型按高度分组的汇总与逐回合明细 `runs/libero/c3_world_objaug.md`）
- 4 个模型同时训练约 29 秒 / epoch（100 epoch 约 50 分钟）；最终验证 loss：names + 物体 0.0413、0.0439，A′ + 物体 0.0416、0.0446
  （names 0.0416、0.0459，A′ 0.0408、0.0446）。4 个模型的 C3 阶段 1 与各自单独评估 #10 同种子 50/50 逐回合一致（按 run_chain 的方法补做）。
- **主指标：A′ + 物体增强"酒瓶在酒架上"组 49/50 = 98%（22/23、27/27）**，A′ 25/56 = 45%（Fisher p = 3e-10），基线 56/62 = 90%（p = 0.13，
  数值上更高，不显著）。

| C3 第二步（hold 1，开移位） | 种子 0 | 种子 1 | 合并 | 酒瓶在桌上（合并） |
|---|---|---|---|---|
| A′ + 物体增强 | 22/23 | 27/27 | **49/50** | 20/21 |
| A′ | 5/24 | 20/32 | 25/56 | 18/19 |
| names + 物体增强 | 31/31 | 28/28 | **59/59** | 13/13 |
| names（基线） | 26/28 | 30/34 | 56/62 | 10/12 |

- 次指标：names + 物体增强"酒瓶在酒架上"59/59 对 names 56/62（p = 0.03）；单独评估两种子合并 names + 物体 951/1100 = 86.5%、
  names 967/1100 = 87.9%、A′ + 物体 951/1100 = 86.5%、A′ 945/1100 = 85.9%（差值的标准误约 1.5 个百分点，都在噪声内）。
  4 个模型各自的 11 条平均：86.9%、86.0%（names + 物体），86.4%、86.5%（A′ + 物体）。
- 4 个新模型的第二步一共只失败 2 次（都在 A′ + 物体种子 0：拉开不足 1、中层抽屉处没拉开 1）；早接触 0、失败回合里合爪 0。
  A′ 种子 0 的"停在上层抽屉"和种子 1 的"离开柜子、空中合爪"都没有再出现。
- 整条链（结束时两条指令的谓词同时成立）：names + 物体 20/50、20/50（names 17、21），A′ + 物体 18/50、23/50（A′ 3、15）。
  上限主要是第一步"把酒瓶放到酒架上"（单独评估 66~78%）。
- 事先没定、值得注意：#6"把盘子推到炉灶前"加物体增强后两种子合并 names 83 → 76/100、A′ 86 → 73/100（后者 p 约 0.03，
  但这是 11 条指令里挑出来的，有多重比较）。（多重比较的规则已收进"验证原则"的统计规则）
- 说明：S2 直接用了"酒瓶放到酒架"示教的终态，覆盖的正是 C3 的状态；这说明针对性的物体增强有效，不说明对没覆盖的组合
  （如碗在抽屉里）也有效。每组"酒瓶在酒架上"只有 23~31 个回合。（留一法见下：删掉这类变体后仍然有效。）

**A′ + 物体增强的回归检查**（2026-12-16；能否接班成为默认模型。判据事先定下：阶段 2 成功率两种子合并，A′ + 物体比 A′ 低且
Fisher 双侧 p < 0.05 记为"回退"）。设置同"A′ 评估结果"（C1、C2 开 `--reposition`，任务 3 不开；hold 1 与 hold 10）；
A′ 种子 0 用已有结果，种子 1（`names_aug_s1`）与 A′ + 物体两个种子是这次跑的（各模型目录下 `chain_C1_*`、`chain_C2_*`、`chain_ep0100_*`，
日志同名 `.log`）。新跑的 12 组阶段 1 都与各自单独评估 50/50 逐回合一致。每格：阶段 2 成功 / 进入阶段 2。

| 链 | 设置 | A′ 种子 0 | A′ 种子 1 | A′+物体 种子 0 | A′+物体 种子 1 | A′ 合并 | A′+物体 合并 | p | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | hold 1 | 49/49 | 47/47 | 49/49 | 49/49 | 96/96 | 98/98 | 1 | 无回退 |
| C1 | hold 10 | 48/49 | 47/47 | 49/49 | 48/48 | 95/96 | 97/97 | 0.5 | 无回退 |
| C2 | hold 1 | 48/50 | 50/50 | 48/50 | 48/50 | 98/100 | 96/100 | 0.68 | 无回退 |
| C2 | hold 10 | 49/50 | 48/50 | 48/50 | 48/50 | 97/100 | 96/100 | 1 | 无回退 |
| 任务 3 | hold 1 | 36/40 | 33/41 | 38/43 | 35/39 | 69/81 | 73/82 | 0.49 | 无回退 |
| 任务 3 | hold 10 | 39/40 | 33/41 | 37/43 | 34/39 | 72/81 | 71/82 | 0.81 | 无回退 |

**#6"把盘子推到炉灶前"复查**（判据事先定下：两种子合并各 400 回合，两组检验各用 α = 0.025）。每个模型 200 回合 = 已有的单独评估
（`--seed 0`）+ `--seed 100 / 200 / 300` 各 50 回合（只评 #6，`eval_ep0100_n50_s{100,200,300}_i6/`）：`eval_libero.py` 的回合种子 =
`--seed` + 1000 × 指令编号 + 回合号，同时决定设施摆放和扩散噪声，初始状态按回合号取同样的 50 个；用 100、200、300 而不是 1、2、3，
是为了不与 `--seed 0` 的回合种子重叠。

| 配置 | 种子 0 模型 | 种子 1 模型 | 合并 |
|---|---|---|---|
| names | 178/200 | 156/200 | 334/400 = 83.5% |
| names + 物体 | 159/200 | 148/200 | 307/400 = 76.8% |
| A′ | 182/200 | 156/200 | 338/400 = 84.5% |
| A′ + 物体 | 139/200 | 147/200 | 286/400 = 71.5% |

- **两组都确认变差**：names + 物体对 names p = 0.021，A′ + 物体对 A′ p = 1.2e-5（都 < 0.025）。原因还没查。
- 同一配置两个训练种子之间差别也大（names 178 对 156，A′ 182 对 156）。

**留一法：物体增强对没见过的组合是否有效**（判据事先定下；"酒瓶在酒架上"变体 = 物体是酒瓶、支撑集含酒架、放稳后高于 1.10 米，S1、S2 一视同仁）
- 文件（`scripts/filter_object_variants.py` 从 `libero_goal_states_objaug.hdf5` 过滤，不重新生成，其余变体逐个相同）：
  - LOO-组合 `libero_goal_states_objaug_loo_combo.hdf5`：只删"打开中层抽屉"片段里的这类变体（31 个），剩 2621 个；
  - LOO-状态 `libero_goal_states_objaug_loo_state.hdf5`：删掉全部指令里的这类变体（295 个），剩 2357 个。
  - 源文件里这类变体按指令：#0 31、#3 53、#8 37、#5 43、#7 36、#6 34、#9 34、#1 27，其余 0（#10 里酒瓶是目标物体，#2、#4 不增强酒瓶）。
- 训练：A′ + LOO-组合、A′ + LOO-状态，各种子 0、1（`runs/libero/names_aug_objaug_loo{combo,state}[_s1]`），超参数与 `names_aug_objaug` 相同；
  10 个归一化缓冲区与基线逐位相同。最终验证 loss：LOO-组合 0.0414、0.0439，LOO-状态 0.0413、0.0444。
  C3 阶段 1 与各自单独评估 50/50 逐回合一致。按高度分组的汇总 `runs/libero/c3_world_loo.md`。

| C3 第二步"酒瓶在酒架上" | 种子 0 | 种子 1 | 合并 | 对 A′ + 物体（49/50） | 对 A′（25/56） | 结论 |
|---|---|---|---|---|---|---|
| A′ + LOO-组合 | 27/29 | 27/27 | 54/56 = 96% | p = 1 | p = 7e-10 | **能泛化** |
| A′ + LOO-状态 | 27/28 | 25/27 | 52/55 = 95% | p = 0.62 | p = 5e-9 | **能泛化** |

- 解读：删掉"打开中层抽屉 × 酒瓶在酒架上"这个组合、甚至删掉所有指令里的"酒瓶在酒架上"状态，C3 的结果都与完整的物体增强一样。
  起作用的不是见过这个确切状态，而是"非目标物体换到各种位置"的增强本身。
- **边界**：删掉的只是"酒瓶在酒架上"的变体；其他物体在酒架上（S1 投放的碗、奶酪、盘子）、酒瓶在别处（柜顶、桌上等）的变体仍在训练里。
  所以结论是"能从相似的状态泛化"，不是"完全没见过也行"。
- 失败：4 个模型第二步一共失败 5 次（拉开不足 3、中层抽屉处没拉开 1、离开柜子 1），早接触 0。
- 单独评估两种子合并：A′ + LOO-组合 946/1100 = 86.0%，A′ + LOO-状态 943/1100 = 85.7%（A′ 85.9%，A′ + 物体 86.5%）。

### 诊断：#6 的参照与感知噪声（2026-12-19）

只在评估时改策略看到的观测（`eval_libero.py --obs_noise`），不改物理场景、不重新训练；完成判断、混淆矩阵一律用真实状态。
实现 `cerebel.evaluation.diagnostics.ObsPerturbation`：每帧进入观测历史时扰动一次，随机数另用 (NOISE_SALT, 回合种子)，
不碰全局随机数和扩散采样的随机数；默认关（golden 10 组逐步相同）。每个回合的结果里记下扰动（`obs_noise`）。
结果在各模型目录的 `diag1_i6_s{0,100,200,300}_offset10_bowl_bottle/`、`names_aug_objaug/diag2_s0_*/`，日志同名 `.log`。不调用 API。

做法里有三处是实现时自定的（用户的说明里没有写明）：
- 朝向跳变只影响那一帧，不累积（下一帧恢复真实朝向）；
- 固定偏差（诊断 2 的 bias）的方向在三维球面上均匀，不只在水平面（诊断 1 的 offset 只在水平面）；
- 抖动（jitter）同时加在物体位置和标记点位置上。

**诊断 1：#6 是否借无关物体当参照**（只评 #6；策略看到的碗和酒瓶位置每回合加一个固定水平偏移，方向均匀、10 厘米；
每个条件 200 回合 = 50 个初始状态 × `--seed` 0/100/200/300；无扰动用 #6 复查的已有结果，回合种子相同，逐回合配对）

| 模型 | 无扰动 | 有扰动 | 差 | Fisher p | 配对：只有无扰动成功 / 只有有扰动成功 |
|---|---|---|---|---|---|
| names | 178/200 | 119/200 | −29.5 点 | 1e-11 | 69 / 10 |
| A′（names_aug） | 182/200 | 166/200 | −8.0 点 | 0.025 | 25 / 9 |
| A′ + 物体（names_aug_objaug） | 139/200 | 135/200 | −2.0 点 | 0.75 | 15 / 11 |

- 事先定的两条预测都成立（names 显著变差；A′ + 物体无显著差别），**支持假设**：没有物体增强的模型在 #6 上借碗、酒瓶的位置当参照，
  物体增强去掉了这个依赖。A′ 也受影响，但小得多（它只增强设施关节）。有扰动时 A′ 仍高于 A′ + 物体（166 对 135，p = 5e-4）。
- A′ + 物体已不依赖碗 / 酒瓶参照，但 #6 仍低（69.5%，names 89%）。推测原因是目标区域 `main_table_stove_front_region`
  不在观测里（见"相关性的粒度"的缺口），策略失去参照后没有别的依据——**未验证**。
  方案 B（上层给出"操作对象"与"目标位置"两个槽位，目标区域进入观测）的预测：#6 回到约 84% 附近（names、A′ 的水平）。

**诊断 2：感知噪声的敏感度**（names_aug_objaug，11 条指令各 50 回合，`--seed 0`；无噪声为已有的单独评估 475/550）

| 条件 | 11 条合计 | 对无噪声 | Fisher p | 抓取类 7 条（/350，无噪声 297） | 非抓取 4 条（/200，无噪声 178） | 降得最多 |
|---|---|---|---|---|---|---|
| 抖动 σ 0.5 厘米（物体 + 标记点，每帧） | 477 | +0.4 点 | 0.93 | 300 | 177 | #4 −3 |
| 抖动 σ 1 厘米 | 474 | −0.2 点 | 1 | 299 | 175 | #4 −3、#6 −2 |
| 抖动 σ 2 厘米 | 469 | −1.1 点 | 0.67 | 294 | 175 | #4 −7（p = 0.13）、#6 −3 |
| 固定偏差 1 厘米（每个物体，方向在球面上均匀） | 478 | +0.5 点 | 0.86 | 302 | 176 | #6 −2 |
| 固定偏差 2 厘米 | 468 | −1.3 点 | 0.61 | 294 | 174 | #4 −3、#3 −2、#6 −2 |
| 朝向跳变（碗、盘子，每帧 10%） | 479 | +0.7 点 | 0.79 | 303 | 176 | #6 −2 |

抓取类 = #1、#2、#4、#5、#7、#9、#10；非抓取 = #0、#3、#6、#8。按物体选条件（朝向跳变只给碗和盘子）只用于评估，不进入系统设计。
- 预测"抖动 σ 1 厘米不显著变差"成立；"朝向跳变影响很小"成立；"固定偏差 2 厘米伤害最大、主要伤在抓取类"**不成立**：
  数值上它降得最多（−1.3 点），但与 σ 2 厘米抖动相当，都不显著；抓取类（−3/350）也不比非抓取（−4/200）受伤更多。
- 检出力：每个条件 550 回合，成功率约 86% 时两组之差的标准误约 2.1 个百分点，"不显著"只排除了约 4 个百分点以上的下降。
- 结论只写到：**中间层对 ≤ 2 厘米的观测噪声不敏感**，不说"鲁棒"。在固定布局下，"用观测、但容差大"与"不看观测、记住位置"
  给出的结果一样，这组诊断分不开；实验 3b（示教范围内只改观测，策略不跟随）支持后者。
- 扰动后有 32%~47% 的回合步数与无噪声不同，其余回合连步数都相同：在这个范围内，策略的输出几乎不受影响。
  单条指令里最受影响的是 #4"把碗放进上层抽屉"（σ 2 厘米 44 → 37，不显著），其次 #6；单条指令 50 回合的波动约 ±3（#10 在几个条件下反而 +5）。

### 实验 3：中间层是否用观测到的被操作物体位置（2026-12-19，names_aug_objaug，`eval_libero.py --displace obs|real`）

被操作物体每回合挪一个固定的 5 厘米水平偏移（方向随机，两种条件同一回合方向相同）：(a) 只改观测，真实位置不动；
(b) reset 后真实挪动、落稳 10 步，观测如实。(b) 的有效性：挪动后只与桌面接触、落稳前后高度变化 < 1 厘米、指令谓词为假，
否则换方向重抽（最多 5 次，`evaluation.diagnostics.choose_displacement`）。每条指令每个条件 100 回合（`--seed 0`），逐回合配对；
只比较三组共同的有效回合。结果在 `runs/libero/names_aug_objaug/exp3_i{1,7,2}_{base,obs,real}/`，日志同名 `.log`。

| 指令（被操作物体） | 有效回合 | 基线 | (a) 只改观测 | p | (b) 只改真实位置 | p | 按判据 | 重抽过方向 |
|---|---|---|---|---|---|---|---|---|
| #1 把碗放到炉灶上（碗） | 98（2 回合 5 次都无效） | 92 | 95 | 0.5 | 44 | 2e-14 | (a) 不掉、(b) 掉 | 36 回合 |
| #7 把奶酪放进碗里（奶酪） | 100 | 64 | 64 | 1 | 15 | 1e-12 | (a) 不掉、(b) 掉 | 3 回合 |
| #2 把酒瓶放到柜顶（酒瓶） | 100 | 89 | 89 | 1 | 14 | 1e-28 | (a) 不掉、(b) 掉 | 12 回合 |

- 判据（事先定）：差 ≥ 10 点且 Fisher p < 0.05 算"掉"。三条都是 (a) 不掉、(b) 掉，按事先的判据是"记位置"模式；
  预测"至少 #7 呈记位置"成立，"#1 碗体积大，可能两个条件都不掉"不成立（(b) 92 → 44）。
- **但 5 厘米超出了示教范围**：训练数据里这三个物体的初始位置离均值中位 1.3~1.5 厘米、最大 2.0~2.5 厘米（x、y 范围 2.8~3.8 厘米）。
  这是设计实验时没有先查分布造成的。所以结论只写到：**观测或真实位置偏离示教范围约 5 厘米时，策略不跟随观测；真实挪动后大幅下降。**
  这分不开"记位置"与"起点超出示教分布"两种解释；实验 3b 在示教范围内也只改观测，策略同样不跟随，支持"记位置"。
- 归一化没有截断（`LinearNormalizer` 是纯仿射变换；DDIM 只截断预测的动作）。而且 objects 的统计量由全部物体共享，
  (a) 的观测位置归一化后仍在 [-1, 1] 内（最大 |值|：碗 0.37、奶酪 0.71、酒瓶 0.92），5 厘米的偏移完整地进了策略。
- (a) 确实改变了策略的输入：与基线步数不同的回合 #1 51/98、#7 20/100、#2 73/100，但结局几乎不变（配对：#7 3 / 3、#2 2 / 2）。
- 无效挪动全部是挪动后碰到别的东西（#1 的碗常碰盘子或炉灶）；(b) 的实际位移全部是 5.0 厘米，高度变化 0。
- **两种解释的共同推论**：中间层对被操作物体位置的泛化范围大约只有 ±2.5 厘米（示教覆盖的范围）。方案 B 和换布局之前，
  需要先扩大被操作物体初始位置的覆盖范围。A′ / 物体增强只能改示教里没动过的东西（非目标的设施关节和物体），覆盖被操作物体需要
  生成新的示教——以物体为参照变换末端轨迹再重放（MimicGen 类方法），依赖末端目标位姿命令 `EefTarget`（第 1 步已实现，见"EefTarget 第 1 步"）。
  实验 3b 之后的顺序：`EefTarget` → 示教生成 → 方案 B → ROS2。
- 与诊断 2 合起来："对 ≤ 2 厘米观测噪声不敏感"不能当作鲁棒的证据：在示教范围很窄的固定布局下，不读观测也会得到同样的结果。

### 实验 3b：示教范围内只改观测（2026-12-19，names_aug_objaug，`eval_libero.py --displace obs_demo`）

被操作物体的观测水平位置换成训练示教里该物体的另一个初始位置（与本回合真实位置水平距离 2~3 厘米，按回合种子随机选；
没有落在区间里的选最远的），真实位置、朝向、高度都不动（`evaluation.diagnostics.DemoPointOffset`）。指令 #1、#7、#2 各 100 回合，
回合种子与实验 3 相同，逐回合配对，基线直接用实验 3 的结果。结果在 `runs/libero/names_aug_objaug/exp3b_i{1,7,2}_obsdemo/`，日志同名 `.log`。

| 指令（被操作物体） | 基线 | 只改观测（2~3 厘米） | 差 | Fisher p | 按判据 | 与基线步数不同 | 选点距离 |
|---|---|---|---|---|---|---|---|
| #1 把碗放到炉灶上（碗） | 94/100 | 94/100 | 0 | 1 | 范围内也不跟随观测 | 27/100 | 1.9~3.0 厘米（2 回合用最远的点 1.9） |
| #7 把奶酪放进碗里（奶酪） | 64/100 | 66/100 | +2 点 | 0.88 | 范围内也不跟随观测 | 25/100 | 2.0~3.0 厘米 |
| #2 把酒瓶放到柜顶（酒瓶） | 89/100 | 88/100 | −1 点 | 1 | 范围内也不跟随观测 | 54/100 | 2.0~3.0 厘米 |

- 判据（事先定）：比基线下降 ≥ 10 点且 p < 0.05 → "范围内读取观测"，否则"范围内也不跟随观测"。预测"#1、#2 不跟随"成立，#7（事先不确定）也不跟随。
- 结论：**示教范围内（观测挪 2~3 厘米）策略也不跟随观测，支持"记位置"**（与实验 3 合起来：范围内外都不跟随观测，真实挪出范围就失败）。
- 第一次下"闭合夹爪"命令时末端离被操作物体的水平距离（**事后指标，没有事先定判据，只作参考**）：

  | 指令 | 失败回合 | 离真实位置（中位） | 离观测位置（中位） | 更靠近观测位置的回合 | 对照：成功回合里更靠近观测的 |
  |---|---|---|---|---|---|
  | #1 | 6 | 4.9 厘米 | 4.2 厘米 | 4/6 | 42/94 |
  | #7 | 34 | 4.4 厘米 | 3.1 厘米 | 24/34 | 32/66（p = 0.055） |
  | #2 | 12 | 1.8 厘米 | 2.2 厘米 | 2/12 | 40/88 |

  #7 的失败回合偏向观测位置，可能有少数回合冲着观测位置去抓，但整体成功率不受影响。碗的这项距离区分力弱：碗口大、抓的是碗沿，
  成功回合第一次闭合时也离碗心 4 厘米以上。
- 基线的成败与初始位置的关系（只读，实验 3 的基线回合；距离 = 被操作物体初始位置离训练示教初始位置均值的水平距离）：

  | 指令 | 距离中位：成功组 / 失败组 | Mann-Whitney p | 三等分成功率（近 / 中 / 远） | 按 50 个初始状态汇总的 p |
  |---|---|---|---|---|
  | #7 | 1.57 / 1.77 厘米 | 0.54 | 21/32、23/34、20/34 | 0.81 |
  | #1 | 1.10 / 1.20 厘米 | 0.78 | 30/32、33/34、31/34 | 0.78 |
  | #2 | 1.06 / 1.43 厘米 | 0.19 | 29/32、32/34、28/34 | 0.33 |

  预测"#7 的失败回合距离更大（p < 0.05）"**不成立**；"#1、#2 无显著差别"成立。100 个回合只用了 50 个初始状态（每个两次），
  回合之间不独立，所以另按初始状态汇总（两次都成功 / 有失败）作对照，结论相同。评估的初始位置都在示教范围内（离均值 ≤ 2.8 厘米），
  范围内离中心远一点并不更难——#7 的失败另有原因。

### EefTarget 第 1 步：只换动作表示（2026-12-19；数据不变）

依据：一次只改一个变量（只换动作标签与环境的控制模式；观测、数据、超参数、训练设置都不变）；独立来源核对。
代码：`cerebel/actions.py`（只依赖 numpy）、`LiberoGoalScene(control=...)`、`ControlAdapter`、`train_libero.py --action_space`、
`eval_libero.py --control`；提交 7989e5a（1a）、e08537d（1b）、8b2cf3b（1c）、b6fba3f（tcp_offset）。

**1a 标签还原**（`scripts/verify_eef_targets.py`）
- 公式（robosuite 1.4 OSC_POSE 增量模式，`osc.py` 的 `set_goal`）：先截断到 [-1, 1]；p* = p + 0.05·a_pos；R* = Exp(0.5·a_rot)·R
  （世界系左乘）；a_rot 三维恰好全为 0 时 robosuite 不更新目标朝向，R* 沿用上一步的 R*。p、R 是这一步执行前的实际末端位姿。
  世界系 → 基座系用一般的齐次变换 T_base^{-1}·T，基座位姿取自 StateSpec（训练数据用 `specs.ROBOT_BASE_*`，测试保证与 StateSpec 相同）。
  10 维标签 = [基座系位置 3, 基座系 R* 的 6D 6, 夹爪 1]。
- 独立来源核对（全部 500 条示教、63728 步）：把仿真设成 states[t]、强制控制器更新，在增量模式下调用控制器自己的
  `set_goal(actions[t])`，读它内部的 goal_pos / goal_ori，与离线还原比较：**位置误差 0 米，朝向误差最大 4.2e-8 弧度**
  （robosuite `quat2mat` 的 float32），判据 < 1e-6 通过。旋转全零的步 2852 个，其中 302 个在示教开头（96 条示教）：
  录制时控制器的"上一步目标"不可知，约定为第 0 帧的实际位姿（核对时在第 0 步 `reset_goal()`），按这个约定也是 0 误差。
- 与原来设想不同的三处：
  1. **位置与朝向不是同一个参考点**：State 的 `eef_pos` 是夹爪中心 `gripper0_grip_site`（控制器跟踪的 TCP），`eef_quat` 却是手部刚体
     `robot0_right_hand` 的朝向（robosuite 的 `robot0_eef_quat`）。两者在同一个刚体链上，只差绕 z 轴 −90° 的固定旋转（逐帧差 1.6e-15）。
     写成规格里的常量 `StateSpec.tcp_offset`（LIBERO 的值 `specs.TCP_OFFSET_QUAT`），对应真实机械臂控制器里配置的 TCP 偏移（工具坐标系）。
     世界系左乘的增量与右乘的常数可以交换，所以标签直接用 eef_quat 的约定，环境（绝对模式）自己乘上 tcp_offset。
  2. **原始文件里录制时的观测不能当标签的位姿**：`obs/ee_pos`、`robot_states`（错开一步）与回放读出的状态差 0.76 毫米 / 3.2e-3 弧度
     （录制与回放的差别，见"关于 LIBERO 数据的已验证事实"）；控制器读到的位姿与提取文件的 `eef_pos` 逐位相同、与 `eef_quat`·tcp_offset
     差 5e-16。标签用提取文件（回放读出）的位姿。
  3. **量朝向误差不能用 arccos((tr−1)/2)**：robosuite 的矩阵有 ~3.6e-9 的不正交，arccos 在小角度处把它放大成 ~6e-5 弧度；
     改用 atan2(|反对称部分|, (tr−1)/2)（`actions.rot_angle`）。
- A′ / 物体增强的变体只换 site_pos、fixture_qpos 或 obj_pos、obj_quat，末端位姿和动作永远取原片段，标签原样复用。

**1b 环境绝对模式 + 适配层**
- `LiberoGoalScene(control="absolute")`：OSC_POSE 的 `control_delta=False`（改 `env.robot_configs`，hard reset 时按它重建机械臂和控制器）；
  `control_spec` = eef_target、基座系、轴角；命令是基座系的目标位姿 [位置, 轴角, 夹爪]（State 的末端约定），**环境接受基座系目标，
  基座 → 世界、手部刚体 → TCP 的换算都在环境里**（与真实机械臂的驱动一致；2026-12-19 定）。默认 `control="delta"`，行为完全不变
  （golden 10 组逐步相同、训练冒烟逐位相同）。
- `ControlAdapter(policy_spec, env_spec, state_spec)`：增量动作 / EefDelta → 用当前状态换算成基座系目标（同 1a，旋转全零沿用适配层
  上一次的目标）；EefTarget 必须在基座系；10 维 6D 目标动作解码。适配层有状态，`reset()` 或每回合新建。
- 两个 robosuite 的细节：
  1. **观测比控制器读的位姿早约 4 毫秒**：观测按 20 Hz 采样，采样点在控制步结束前约 2 个仿真子步（子步 2 毫秒）；控制器在下一步开始时
     先 `forward` 再读位姿（`physics.controller_eef_pose()`）。所以 State 的末端位姿与控制器用的差到 0.6 毫米 / 5e-3 弧度，
     适配层从 State 算出的目标与增量模式控制器的目标不可能逐位相同（不是浮点顺序的问题）。训练数据由 set_state 读回，没有这个差。
  2. **reset 后落稳的第一步会拉偏**：`set_state` 之后控制器缓存的末端位姿不更新（只有 `run_controller` 之后才重新读），增量模式落稳的
     第一步目标是控制器重建时的位置（不是 set_state 之后的实际位置，差约 1.9 厘米），之后每步才是当前位置。这是现有评估一直以来的行为；
     绝对模式照样复现（`_hold`），两种模式落稳后末端差 0.06 毫米。
- 闭环核对（不训练）：`names_aug_objaug/ep0100.pt` 在绝对模式下 11 × 50（种子 0）**474/550**，增量模式 475/550，差 −1，Fisher p = 1，**通过**
  （判据：差 ≤ 4 且 p ≥ 0.05）。逐回合结局相同 509/550（92.5%），步数完全相同 167/550（30.4%）。每步"适配层目标 vs 增量模式控制器目标"
  最大差 1.4 毫米 / 6.3e-3 弧度（每回合最大值的中位 0.9 毫米 / 1.7e-3）。这是"由观测算出的目标"与"控制器自身的目标"之差，
  来自上面约 4 毫秒的采样时差，**不是 OSC 的跟踪误差**。
  结果在 `runs/libero/names_aug_objaug/eval_ep0100_n50_s0_abs/`，日志同名 `.log`。

**1c 用新标签训练**（`train_libero.py --action_space eef_target`；checkpoint 记录 `action_space`（kind、dim、frame、rot_repr），
`policies.loading.policy_action_spec` 据此给适配层；旧 checkpoint 按 LIBERO_OSC_ACTIONS）
- 过拟合（32 个窗口、3000 步、`--object_names`）：loss 0.815 → 0.034（增量标签 0.857 → 0.041），EMA 采样误差 0.053 归一化单位（增量 0.054），通过。
- **同样的归一化误差，物理误差差很多**：目标位姿的位置误差中位 35 毫米 / 95 分位 61 毫米、朝向 2.9° / 8.2°；增量标签约 5 毫米。
  目标位姿归一化后 1 个单位是整个工作空间的一半，增量是一步 5 厘米。闭环结果没有因此变差（见下），但精度要求更高的任务可能受影响。
  备选：以后改成预测"相对当前位姿的目标"（目标 − 当前，仍在基座系）——这属于另一个变量，现在不做。
- 训练：`runs/libero/names_aug_objaug_eeft`（种子 0）、`names_aug_objaug_eeft_s1`（种子 1），与 names_aug_objaug 相同的设置，只改动作空间；
  约 12 秒 / epoch；最终验证 loss 0.0098（标签不同，不能与增量模型比）。
- 评估：绝对模式，11 × 50，`--seed 0`；增量模型也在绝对模式环境下评估（同一环境、回合种子相同）。

  | 训练种子 | 增量（绝对模式环境） | 目标位姿 | 差 | Fisher p | 结局相同 |
  |---|---|---|---|---|---|
  | 0 | 474/550 = 86.2% | 499/550 = 90.7% | +4.5 点 | 0.023 | 463/550 |
  | 1 | 472/550 = 85.8% | 482/550 = 87.6% | +1.8 点 | 0.42 | 436/550 |
  | 合并（按种子分层） | | | **+3.2 点，95% 区间 [+0.4, +5.9]** | CMH p = 0.024 | |

  - 判据（种子 1 开跑前写定）：非劣 = 合并差值 95% 区间下限 > −4 点 → **成立**；"目标位姿更好" = 两个种子的差都为正且 CMH p < 0.05 → **成立**。
    预测"非劣成立、种子 1 的差值明显小于 +24"都对。
  - **判据的修改如实记下**：种子 0 评估前写的判据是"低不超过 4 点且 p ≥ 0.05"，这是双边的——显著变好也算不满足。
    第 1 步的目的是"目标位姿不比增量差"，应当是非劣性检验，双边是设计错误；种子 0 的结果（+24，p = 0.029）触发了停下，改为上面的判据后补了种子 1。
  - 逐条（目标 − 增量，种子 0 / 种子 1）：两个种子方向一致变好的有 #10（+7 / +3）、#9（+3 / +7）、#3（+6 / +1）、#7（+3 / +2）、#1（+1 / +1）；
    不一致的 #4（+3 / −5）、#0、#6（各 −1 / +1）；#2、#5、#8 有一边为 0。单条都只有 50 回合，不显著。失败全部是超时。
  - **结论：目标位姿不比增量差**（非劣性成立：合并差值 +3.2 点，95% 区间 [+0.4, +5.9]）。有变好的初步证据（两个种子方向一致，
    CMH p = 0.024），但种子 1 单独不显著，区间下限接近 0，不作为确定结论。
  - 单条指令的差异只做描述：同一个增量模型、相同的回合种子，只换环境模式（增量 475/550 → 绝对 474/550），#7 就是 31 对 37——
    单条指令 ±6 回合可以完全来自轨迹分叉。前一次报告的"#7 +9"里有一部分就是这种波动。
  - **默认中间层不变**（仍是 `names_aug_objaug/ep0100.pt`）；`names_aug_objaug_eeft` 记为候选，待任务链评估与
    "动作表示 × 示教覆盖"实验之后再决定。
  - 结果在 `runs/libero/<模型>/eval_ep0100_n50_s0_abs/`（模型：names_aug_objaug、names_aug_objaug_s1、names_aug_objaug_eeft、names_aug_objaug_eeft_s1）；
    日志 `runs/libero/names_aug_objaug/eval_ep0100_n50_s0_abs.log`、`runs/libero/eval_names_aug_objaug_s1_ep0100_abs.log`、
    `runs/libero/eval_names_aug_objaug_eeft_ep0100.log`、`runs/libero/eval_names_aug_objaug_eeft_s1_ep0100.log`。

### 实验 3c：目标跟随增益（2026-12-19；只改观测，`eval_libero.py --displace obs_demo --record_events`）

目的：量化中间层对被操作物体观测位置的跟随程度，并检验竞争假设"物体增强以牺牲等变性为代价换取不变性"。

**预测（开跑前写定，原文）**
- GPT：最可能是四组普遍缺乏跟随；其次是物体增强进一步削弱跟随；物体增强改善跟随的可能性较低；交互作用难以判断。
- Claude：四组 G_cmd 都偏低（置信区间上限 < 0.3）约 60%；物体增强削弱跟随（按第 3 项判据成立）约 35%；物体增强改善跟随约 10%；
  设施增强的主效应接近 0；交互作用不判断；names 系列的 G 约 0.1~0.3，物体增强组接近 0；首次闭合那一步的 G_inc 接近 0；
  提前接触率在 names 系列更高；附加对照中，目标位姿模型的 G_cmd 与 names_aug_objaug 相近（训练数据相同，动作表示不改变"记位置"）。

**设置**：8 个模型（names、names_aug、names_objaug、names_aug_objaug 及各自的 _s1，ep0100.pt）全部重跑（names_aug_objaug 种子 0 也重跑，
不用 3b 的旧记录）。指令 #1（碗）、#7（奶酪）、#2（酒瓶）；偏移与 3b 相同（观测里的水平位置换成训练示教里该物体的另一个初始位置，
离真实位置 2~3 厘米，按回合种子选）；增量模式环境；每条指令 100 个配对回合（基线 + 扰动，回合种子相同）。共 4800 回合，加附加对照 1200 回合。
结果在各模型目录的 `exp3c_i{1,7,2}_{base,obsdemo}/`，日志同名 `.log`；汇总用 `python -m cerebel.evaluation.follow exp3c`
（原先的临时分析脚本整理进包里，见"位置扰动下的指标"），输出在本节。

**记录**（`EventRecorder`，`--record_events <物体>`，默认关；提交 0ec0876）：事件 = 第一次下"闭合夹爪"命令的那一步（夹爪维 > 0）；
事件那一步的动作、执行前的末端位置（观测 `eef_obs`、控制器 set_goal 读到的 `eef_ctrl`）、set_goal 之后控制器内部的目标 `goal_pos`、
执行后的位置，以及夹爪第一次接触被操作物体的步数 `t_contact`。读控制器位姿要先 `sim.forward()`（robosuite 每步开始时也这样做），
核对过记录不改变轨迹（golden 的 eval 组 9 回合 1228 步摘要逐步相同）。

**指标**（按事件对齐，只取水平分量；δp_o = 观测偏移）：
G_exec = δpᵀδp_o / |δp_o|²（δp = 扰动与配对基线在事件时刻的实际末端位置之差，实际位置取 `eef_ctrl`）；G_cmd 同上，用 `goal_pos`；
G_inc 用 u = 0.05·clip(a_pos)；G_cmd = G_exec + G_inc（u 是这一步的增量，G_cmd − G_exec 不是跟踪误差）；e_⊥ = δp 垂直于偏移方向的分量；
E_follow = |δp − δp_o| / |δp_o|。理想的等变策略在命令层面 G_cmd = 1。95% 区间用聚类自助法（簇 = (指令, 初始状态)，
同一次重抽在 4 个模型、2 个种子之间共用，2000 次）；三条指令等权平均。
**置信区间描述的是给定已训练 checkpoint 时，评估初始状态抽样带来的不确定性，不包含重新训练模型产生的不确定性；
两个训练种子只提供初步的跨种子证据。**

**结果：每个模型**

| 种子 | 模型 | G_cmd 均值 [95%] | G_cmd 中位 | G_exec | G_inc | e_⊥ 中位 | E_follow 中位（命令 / 实际） | 判定 |
|---|---|---|---|---|---|---|---|---|
| 0 | names | **0.378 [0.342, 0.415]** | 0.352 | 0.338 | 0.039 | 2.1 毫米 | 0.69 / 0.71 | 跟随（下限 > 0.3） |
| 0 | names_aug | 0.037 [0.033, 0.042] | 0.037 | 0.037 | 0.001 | 0.4 毫米 | 0.96 / 0.96 | 基本不跟随（上限 < 0.2） |
| 0 | names_objaug | 0.006 [0.002, 0.011] | 0.003 | 0.003 | 0.003 | 0.1 毫米 | 1.00 / 1.00 | 基本不跟随 |
| 0 | names_aug_objaug | 0.004 [0.002, 0.008] | 0.002 | 0.002 | 0.002 | 0.1 毫米 | 1.00 / 1.00 | 基本不跟随 |
| 1 | names | 0.031 [0.025, 0.038] | 0.032 | 0.029 | 0.002 | 0.8 毫米 | 0.97 / 0.97 | 基本不跟随 |
| 1 | names_aug | 0.046 [0.035, 0.056] | 0.046 | 0.044 | 0.001 | 0.8 毫米 | 0.96 / 0.96 | 基本不跟随 |
| 1 | names_objaug | 0.001 [−0.004, 0.004] | 0.003 | 0.001 | −0.000 | 0.1 毫米 | 1.00 / 1.00 | 基本不跟随 |
| 1 | names_aug_objaug | 0.004 [0.003, 0.005] | 0.003 | 0.004 | 0.000 | 0.1 毫米 | 1.00 / 1.00 | 基本不跟随 |

逐条（G_cmd 均值，#1 / #7 / #2）：names 种子 0 为 0.65 / 0.44 / 0.05，种子 1 为 0.04 / 0.02 / 0.04；names_aug 种子 0 为 0.11 / −0.01 / 0.01，
种子 1 为 0.04 / 0.11 / −0.01；其余模型每条的绝对值都 ≤ 0.01。G_exec 用观测位置算与用控制器位置算，到小数点后三位相同。

**2×2 判定**（主指标 G_cmd；没有模型的平均 G_cmd > 1，所以不改用 E_follow）

| | Δ_obj（物体增强的主效应） | Δ_fix（设施增强的主效应） | I（交互，只描述） |
|---|---|---|---|
| 种子 0 | −0.203 [−0.222, −0.184] | −0.171 [−0.190, −0.153] | +0.339 [+0.303, +0.377] |
| 种子 1 | −0.036 [−0.042, −0.030] | +0.009 [+0.003, +0.015] | −0.011 [−0.025, +0.005] |
| 合并 | **−0.119 [−0.129, −0.109]** | −0.081 [−0.091, −0.072] | |

- **判据"物体增强削弱跟随"：成立**（两个种子的 Δ_obj 都 < 0，合并区间上限 < 0）。
- 效应量：四组物体增强对比均为负，其中三组下降约 0.030~0.042（names_aug → names_aug_objaug 种子 0 −0.033，names → names_objaug
  种子 1 −0.030，names_aug → names_aug_objaug 种子 1 −0.042），另一组（names → names_objaug，种子 0）下降 0.372，贡献合并效应（−0.119）的约 78%；
  排除这一组后，其余三组平均 −0.035。**预设判据成立，但效应大小明显依赖训练种子。**
- **判据只依据了上面的置信区间，没有体现种子间差异，这是设计缺陷**：合并区间 [−0.129, −0.109] 很窄，而两个种子的 Δ_obj 是 −0.203 与 −0.036。
- 8 个模型里 7 个基本不跟随观测（G_cmd 上限 < 0.2）；物体增强的 4 个模型都接近 0（≤ 0.006）。唯一明显跟随的是 names 种子 0。
- Δ_fix 与 I 在种子 0 主要由 names 种子 0 一个模型带出来，两个种子不一致，不下结论。
- 各条指令的结果只做描述；即使两个种子方向一致，也只算初步证据。

**同配置、不同训练种子**：names 种子 0 对种子 1，#1 0.65 对 0.04，#7 0.44 对 0.02，#2 0.05 对 0.04。现有架构能表达目标跟随，
但训练过程不能稳定学到。机制假设（待验证）：被操作物体位置变化小时，"位置记忆"与"目标跟随"两类解的模仿损失接近，训练无法区分
（与 underspecification 的现象一致，D'Amour 等 2020）。
- **方法教训：随训练种子剧烈变化的指标，以训练种子为分析单位，至少 2 个、最好 3 个种子。**（已收进"验证原则"的统计规则）
- **长期保留的对照模型：`runs/libero/names/ep0100.pt`（names，种子 0），不得删除或覆盖**（登记见"训练"一节）。

**诊断量与参考量**
- 所有回合都闭合过夹爪（未闭合 0）；扰动与基线的事件步数差中位 0。
- 成功率（基线 → 扰动，每条 100 个配对回合）：24 组（8 个模型 × 3 条指令）里变化最大的是 names 种子 1 的 #7，67 → 57：

  | names 种子 1，#7 | 扰动成功 | 扰动失败 |
  |---|---|---|
  | 基线成功 | 51 | 16 |
  | 基线失败 | 6 | 27 |

  成功→失败 16，失败→成功 6，McNemar 精确检验 p ≈ 0.052。其余 23 组变化 −6~+5 回合，McNemar p 最小 0.18（names 种子 1 的 #2，85 → 90）。
- 提前接触（夹爪先碰到物体、后下闭合命令）：#1 约 18~28%、#7 约 12~20%、#2 约 26~47%（8 个模型），各模型相近，基线与扰动相近。
  按"两边都无提前接触 / 至少一边有"分组（只作机制诊断），G_cmd 没有系统差别（names 种子 0：0.42 对 0.31；其余都 < 0.06）。
- OSC 跟踪误差（事件后下一步的实际位置与 goal_pos 的水平差，参考量）：中位 6~20 毫米，95 分位 19~32 毫米（8 个模型；#1 最小、#2 最大）。
  一步之内末端走不到目标，这是 OSC 的正常行为；G 在单步内用的是命令与实际的差，不受它影响。
- 一致性检查：`eef_ctrl` + 0.05·clip(a_pos) 与直接读到的 `goal_pos` 逐位相同（最大差 0）。

**附加对照（不进入判定；绝对模式环境）**：目标位姿模型 names_aug_objaug_eeft / _s1 按同样设置跑（G_cmd 用控制器的目标位置，
即模型输出的目标；G_inc 和上面的一致性检查对目标位姿模型没有意义）。

| 种子 | names_aug_objaug（增量模式） | names_aug_objaug_eeft（绝对模式） |
|---|---|---|
| 0 | 0.004 [0.002, 0.008] | 0.070 [0.064, 0.075]（#1 0.14、#7 0.00、#2 0.06） |
| 1 | 0.004 [0.003, 0.005] | 0.004 [0.001, 0.008] |

两边环境模式不同（这本身会带来轨迹分叉），只做描述：目标位姿模型也基本不跟随，种子 0 略高于增量模型。

**预测对照**
- GPT："四组普遍缺乏跟随"——基本成立（7/8 基本不跟随，names 种子 0 例外）；"其次是物体增强进一步削弱跟随"——按判据成立；
  "物体增强改善跟随的可能性较低"——没有改善；"交互作用难以判断"——两个种子不一致，确实无法判断。
- Claude："四组 G_cmd 都偏低（上限 < 0.3）"——**不成立**（names 种子 0 上限 0.415）；"物体增强削弱跟随"——成立；"物体增强改善跟随"——没有；
  "设施增强的主效应接近 0"——种子 1 接近 0（+0.009），种子 0 −0.171（由 names 种子 0 带出），不一致；"names 系列 G 约 0.1~0.3，物体增强组接近 0"——
  物体增强组接近 0 成立，names 系列只有一个模型 > 0.1（0.38），其余 0.03~0.05，比预测低；"首次闭合那一步的 G_inc 接近 0"——成立（≤ 0.04）；
  "提前接触率在 names 系列更高"——**不成立**，各模型相近；"目标位姿模型的 G_cmd 与 names_aug_objaug 相近"——种子 1 成立，种子 0 略高（0.07 对 0.004）。

**解读**
- 与实验 3、3b 一致：中间层在抓取时基本不按观测到的被操作物体位置调整去向（"记位置"）；物体增强之后 G_cmd ≈ 0。
- 结果与"物体增强可能削弱策略对目标物体位置的敏感性"相符；现有实验不能确定这是否源于不变性与等变性之间的权衡。
- 下一步：优先通过示教生成扩大被操作物体的有效位置分布，并检验能否提高目标跟随增益、跨训练种子的稳定性，以及真实位置变化下的任务成功率。
- 留待检验的预测：示教生成后，有、无物体增强的两组 G 都上升，Δ_obj 趋近 0。

**事后：增强采样比例**（**事后**；上面的预设结果与结论原样保留。数字由数据集代码与变体文件直接算出）
- 现有数据加载器的机制（`LiberoGoalTokenDataset.__getitem__`）：以原始训练窗口为入口（57,497 个窗口，batch 64、丢掉最后不满的一批，
  每个 epoch 898 步），抽到窗口后在"原始 + 该片段全部可用变体"之间均匀选择版本，窗口在片段中的相对位置不变。
  因此各指令的训练占比在所有配置下相同；"增强稀释了 #6 的训练占比"的假设已排除。
- 实际的版本期望占比（按训练窗口平均）：

  | 模型 | 原始 | 设施变体 | 物体变体 |
  |---|---|---|---|
  | names | 100% | — | — |
  | names_aug | 23.14% | 76.86% | — |
  | names_objaug | 19.65% | — | 80.35% |
  | names_aug_objaug | 11.43% | 39.33% | 49.24% |

  所以 3c 里的 Δ_obj 同时包含"有无物体增强"和"增强强度、原始数据占比的变化"（如 names_aug → names_aug_objaug：原始 23.14% → 11.43%，
  设施变体 76.86% → 39.33%），对增强机制的因果解释要相应收窄。
- #6 的版本混合（#6 的训练窗口 7,015 个）：names_aug 原始 29.88% / 设施 70.12%；names_objaug 原始 20.00% / 物体 80.00%；
  names_aug_objaug 原始 13.52% / 设施 32.39% / 物体 54.09%。#6 的物体变体文件里只有碗、酒瓶两种，各 96 个位置变体
  （48 个训练片段 × 2；#6 的非目标物体就是这两个），正是诊断 1 检验的参照物。
  机制假设（未验证）：物体增强削弱了 #6 对碗、酒瓶位置的依赖，但模型没有学会利用盘子与炉灶之间的空间关系来补偿。
  附：无设施增强时加入物体增强，#6 从 83.5%（names，334/400）降到 76.8%（names_objaug，307/400），见"#6 复查"。

### G 的有效性检验：names 种子 0 对种子 1（2026-12-19）

目的：同配置、不同训练种子的两个模型在实验 3c 里的 G_cmd 差别很大（0.38 对 0.03），检验这个差别是否对应可观察的行为差别：
(A) 真实挪动被操作物体时的成功率；(B) 诊断 1 的参照物依赖。只做评估，不改代码、不训练。

**预测与判据（开跑前写定）**
- A：某条指令"G 有预测力" ⇔ 种子 0 的 (b) 成功数比种子 1 高 ≥ 10 回合且 Fisher p < 0.05。
  预测（Claude）：#1、#7 成立（种子 0 在这两条的 G 是 0.65、0.44）；#2 不确定。
  若 #1、#7 都不成立 → 写"闭合时的 G 不能预测真实挪动下的鲁棒性"（可能原因：5 厘米超出示教范围），不事后换指标。
- B：下降 ≥ 10 点且 Fisher p < 0.05 → "也借参照物"；否则 → "不借"。预测（Claude）：不借，或下降明显小于 names 种子 0 的 −29.5 点。

**A：实验 3 的 (b) 条件**（真实挪动被操作物体 5 厘米，观测如实；设置、偏移方向的抽法、重抽规则与实验 3 完全相同：
`eval_libero.py --displace real --seed 0`，每条 100 回合）。结果在 `runs/libero/{names,names_s1}/exp3_i{1,7,2}_real/`，日志同名 `.log`。
- 基线用实验 3c 的 `exp3c_i{1,7,2}_base`（回合种子相同），没有重跑：3c 的事件记录不改变轨迹，在 names_aug_objaug 上 3c 基线与
  实验 3 基线 300/300 回合的结局、步数逐个相同。
- 挪动只取决于回合种子，与模型无关：三个模型的有效回合与实际偏移逐回合相同（#1 有 2 个回合 5 次都无效，(b) 的结果里没有这两个回合；
  #7、#2 全部有效）。只统计有效回合；保持率 = (b) 成功数 / 同一批回合的基线成功数。

| 指令 | 有效回合 | 3c 的 G_cmd 种子 0 / 1 | 种子 0：基线 → (b)，保持率 | 种子 1：基线 → (b)，保持率 | (b) 差 | Fisher p | 判据 | 对照 names_aug_objaug（实验 3） |
|---|---|---|---|---|---|---|---|---|
| #1 把碗放到炉灶上 | 98 | 0.65 / 0.04 | 98 → **85**，0.87 | 96 → **38**，0.40 | +47 | 3e-12 | **成立** | 92 → 44，0.48 |
| #7 把奶酪放进碗里 | 100 | 0.44 / 0.02 | 70 → 25，0.36 | 67 → 18，0.27 | +7 | 0.30 | 不成立 | 64 → 15，0.23 |
| #2 把酒瓶放到柜顶 | 100 | 0.05 / 0.04 | 89 → 24，0.27 | 85 → 13，0.15 | +11 | 0.068 | 不成立 | 89 → 14，0.16 |

- 预测对照："#1、#7 成立"只对了一半：#1 成立；#7 不成立（G 0.44 对 0.02，(b) 只差 7 回合）。#2（两个种子的 G 相同）差 11 回合，p = 0.068，不成立。
- 配对（同一模型，基线 → (b)；只作描述）：种子 0 #1 成功→失败 13、失败→成功 0，#7 51 / 6，#2 66 / 1；种子 1 #1 58 / 0，#7 56 / 7，#2 74 / 2。
  两个模型在三条指令上真实挪动后都下降。
- (b) 两个模型逐回合：#1 都成功 34、只有种子 0 成功 51、只有种子 1 成功 4；#7 11 / 14 / 7；#2 11 / 13 / 2。
- **结论**：G 的差别在 #1 上对应真实挪动下的鲁棒性差别（85 对 38，p = 3e-12），在 #7 上没有（25 对 18，p = 0.30）。
  #2 两个模型的 G 都约 0.05，没有 G 的差别可检验，不提供有效性证据；但种子 0 的保持率仍较高（24 对 13，p = 0.068），
  提示两个模型存在 G 以外的差别。
- #7 的解释（机制假设，未验证）：用 (1 − G) × d 示意部分跟随后剩下的偏差：#1 约 (1 − 0.65) × 5 ≈ 1.8 厘米（抓的是碗沿，可以容忍），
  #7 约 (1 − 0.44) × 5 ≈ 2.8 厘米（奶酪小，不能容忍）。**这只是机制假设的示意，不是实际抓取误差**；它依赖三个未验证的前提：
  ① 2~3 厘米时测得的 G 能外推到 5 厘米；② 只改观测与真实挪动时，策略的响应近似一致；③ 忽略垂直方向的误差与原始（不挪动时）的抓取偏差。
  推论（同样未验证）：G ≈ 0.4 的部分跟随不足以应对小物体的位置变化；3c 里"跟随"的门槛 0.3 只用于区分有无跟随，不代表实际可用。
- 局限：每个种子只有一个模型，两个模型除了 G 还有别的差别；A 只说明在 #1 上 G 的差别与真实挪动下的鲁棒性差别同向出现，不能说明因果。
  5 厘米超出示教范围（见"实验 3"）。

**A 的事后配对分析**（**事后**；上面的预设判据与判定原样保留）。两个模型在 (b) 条件下用的是同一批回合种子（挪动只取决于回合种子），
逐回合配对；100 个回合只用了 50 个初始状态（每个两次），另做按初始状态的聚类分析：簇内差 d_c = Σ（种子 0 成功 − 种子 1 成功），
统计量 Σ d_c，精确枚举每个簇的符号翻转，双侧。

| 指令 | 有效回合 | 不一致回合：只有种子 0 成功 / 只有种子 1 成功 | McNemar 精确 p | 按初始状态聚类的符号翻转 p |
|---|---|---|---|---|
| #1 把碗放到炉灶上 | 98 | 51 / 4 | 2.05e-11 | 1.75e-8 |
| #7 把奶酪放进碗里 | 100 | 14 / 7 | 0.189 | 0.145 |
| #2 把酒瓶放到柜顶 | 100 | 13 / 2 | 0.0074 | 0.0074 |

- #2 的 15 个不一致回合分在 15 个不同的初始状态上，所以两种检验的 p 相同。
- **#2 两个模型的 G 几乎相同（0.05 / 0.04），真实挪动下的成功率却显著不同（事后检验），G 不能单独解释位置变化下的鲁棒性。**

**B：诊断 1 用 names_s1 重做**（只评 #6；碗和酒瓶的观测位置每回合加一个固定的 10 厘米水平偏移，方向随机；
`--obs_noise offset --noise_scale 0.1`，`--seed` 0 / 100 / 200 / 300 各 50 回合，共 200 回合）。无扰动基线用已有的 names_s1 #6
（#6 复查，156/200），回合种子相同，逐回合配对。结果在 `runs/libero/names_s1/diag1_i6_s{0,100,200,300}_offset10_bowl_bottle/`，日志同名 `.log`。

| 模型 | 无扰动 | 有扰动 | 差 | Fisher p | 配对：只有无扰动成功 / 只有有扰动成功 | 判定 |
|---|---|---|---|---|---|---|
| names_s1（这次） | 156/200 | 139/200 | −8.5 点 | 0.069 | 34 / 17（McNemar p = 0.024） | 不借（按判据） |
| names 种子 0（诊断 1） | 178/200 | 119/200 | −29.5 点 | 1e-11 | 69 / 10 | 借参照物 |
| A′（诊断 1） | 182/200 | 166/200 | −8.0 点 | 0.025 | 25 / 9 | |

- 预设的 Fisher 检验 p = 0.069，按判据"不借"；配对的 McNemar 精确检验（34 对 17）p = 0.024。
  **存在较小的下降（−8.5 点，与 A′ 在诊断 1 的 −8.0 相近）**。预测成立（不借，或下降明显小于 names 种子 0 的 −29.5 点）。
- **判据设计缺陷**：回合是逐回合配对的，判据却用了不配对的 Fisher 检验。**以后配对设计的判据统一用 McNemar 精确检验。**
  （已收进"验证原则"的统计规则）

**综合**：names 种子 0 整体对物体观测位置更敏感（跟随被操作物体 + 借无关物体当参照），种子 1 两者都弱；
与"训练随种子落到不同的解"（见实验 3c 的机制假设）相符，未验证。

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

**交互模式**（`scripts/chat_upper.py`）：在终端里输入自然语言目标，上层（GPT）选择技能、指挥中间层在 LIBERO-Goal 里执行。只用于演示，不做真值评估。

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

**结果**（都是 C1，开移位，hold 10；GPT = `gpt-6.3-astra`）

| 中间层 | 上层 | 回合 | 成功 | 上层结局 × 真值 | 每回合调用 | 费用 |
|---|---|---|---|---|---|---|
| names | ScriptedClient | 50 | 35/50 | finish / 成功 35，cannot / 失败 15 | 3.2 | — |
| names | GPT | 5 | 3/5 | finish / 成功 3，步数用尽 / 失败 2 | 4.2 | $0.27 |
| names | GPT，`--effort medium` | 5 | 3/5 | 同上 | 4.6 | $0.31 |
| names | GPT，正面 + 腕部相机 | 5 | 3/5 | 同上 | 4.8 | $0.45 |
| names_aug（A′） | GPT | 50 | **50/50** | finish / 成功 50 | 3.1 | $1.83（每回合 $0.037） |

- 管线核对：ScriptedClient 的 50 个回合与 `run_chain`（names，C1 hold 10）逐回合相同（结局、步数、全部事件）。
- names + GPT 的 5 回合（三种设置结局相同）：ep 0、1、4 成功，ep 2、3 失败，失败的回合与 ScriptedClient 相同；GPT 没有救回，
  而是一直重试到 LIBERO 的 1000 步上限。ep 2：开炉灶两次超时，每次都重新下达。
- ep 3：三种设置都在第 127 步（抽屉第一次 stalled）决定先去开炉灶（"before retrying the drawer"）——加腕部相机、推理强度 medium
  都没改变这个决定。炉灶开了以后回头拉抽屉全部失败——这是 C4 的起因（炉灶开着时基线打不开中层抽屉，C4 中 0/49）。
  其间拿无关技能挪机械臂：默认设置用了"推盘子""奶酪放进碗里"，medium 用了"开炉灶"（理由都是"reposition the arm"）；
  默认设置那次还在第 562 步误判"盘子可能挡住了抽屉"（推测是正面相机里的二维重叠）。腕部相机那次没有调用无关技能。
- names_aug + GPT 50/50（`run_chain` 同设置 48/50，失败的是 ep 4、17）：47 个回合与 `run_chain` 逐回合相同；配对比较（GPT 成功而脚本失败 2，
  反之 0）精确二项双侧 p = 0.5，不显著。不同的 3 个：
  ep 17（`run_chain` 拉抽屉超时失败）——GPT 先去开炉灶，再回来开抽屉，成功（炉灶开着时 A′ 能开抽屉，C4 中 47/50）；
  ep 4（`run_chain` 开炉灶超时失败）——stalled 后重试、再次 stalled 时继续等、超时后重新下达，成功；
  ep 19（`run_chain` 成功）——抽屉 stalled 时改去开炉灶，再回来开抽屉，也成功。
- 上层宣布"完成"的回合全部为真（A′ + GPT 50 次，names + GPT 9 次），没有误报；所有回答都合法，没有 API 错误。
  每次调用中位 2.1~2.5 秒，最长 9.1 秒。费用：A′ + GPT 的 C1 每回合约 0.04 美元。
- 推理强度与思考 token：只有 A′ + GPT 那次（不指定推理强度，156 次调用）记录了这两项——服务器回显全是 medium（即默认就是 medium），
  思考 token 全是 0；早先 3 次 5 回合的运行没有这两个字段。
- 结果目录：`runs/libero/names/upper_C1_ep0100_n50_s0_scripted_repo_hold10/`、`runs/libero/names/upper_C1_ep0100_n5_s0_gpt-6.3-astra_repo_hold10/`、
  `runs/libero/names/upper_C1_ep0100_n5_s0_gpt-6.3-astra_medium_repo_hold10/`、`runs/libero/names/upper_C1_ep0100_n5_s0_gpt-6.3-astra_agentview+wrist_repo_hold10/`、
  `runs/libero/names_aug/upper_C1_ep0100_n50_s0_gpt-6.3-astra_repo_hold10/`（各有 `results.json` 与 `videos/`）。
- 小结：上层会调换技能顺序、重试，中间层就要能处理前一个技能留下的状态。A′ 中间层能（这里 50/50），基线不能（C4 的 0/49）。

**上层测试：默认中间层 + GPT（2026-12-16）**。中间层 `names_aug_objaug/ep0100.pt`，开移位，hold 10；不改提示词和 `LLMPlanner`；预测与判据事先定下
（配对比较只看结局不同的回合，精确二项双侧 p < 0.05）；费用上限 15 美元，实际约 8.5 美元。结果在 `runs/libero/names_aug_objaug/upper_*`，日志同名 `.log`
（`--only` 重跑的日志是 `upper_{C3,C4}_only_high.log`、`upper_C3_paraphrase1_only_high.log`）；`*_auth401` 是 API key 失效时的空跑，没有结果。

| 第 1 步：默认目标，50 回合 | GPT | 脚本 | 救回 / 搞砸 | p | 上层结局 × 真值 | 每回合调用 | 费用 |
|---|---|---|---|---|---|---|---|
| C2 | 50/50 | 47/50 | 3 / 0 | 0.25 | finish / 成功 50 | 3.1 | $1.78 |
| C3 | 25/50 | 23/50 | 2 / 0 | 0.5 | finish / 成功 24，**finish / 失败 19**，步数用尽 / 成功 1，步数用尽 / 失败 6 | 3.3 | $2.05 |
| C4 | 49/50 | 46/50 | 3 / 0 | 0.25 | finish / 成功 49，**finish / 失败 1** | 3.3 | $1.95 |

- 预测"与脚本无显著差别""救回的不少于搞砸的"成立（救回 8，搞砸 0）；预测"宣布完成全部为真"**不成立**（C3 19 次、C4 1 次）。
- 救回的回合：指令超时后重新下达（C2 ep 16、32，C3 ep 14、38，C4 ep 7、9、47）；C2 ep 48 脚本两条指令都报了 done，但结束时炉灶是灭的，
  GPT 看出"燃烧器是暗的"，又开了一次炉灶；C4 ep 9 GPT 还看出"开的是下层抽屉而不是中层"。
- **救回的 8 个里有 7 个是"超时后重下指令"，一条规则就能做到**：要说明 GPT 的价值，对照组应是"超时后重下一次"的脚本，
  而不是现在超时即结束的脚本。这也修正了"重新下达同一条指令有害"的适用范围：那是基线中间层上、停滞时重试且不重置步数得出的；
  这里在默认中间层上、超时后以 new 模式重下（新预算），救回了 7 个。
- **C3 的 19 次误报完成**：16 次是放酒瓶的指令超时（15 次）或停滞（1 次）后，GPT 凭画面判断"瓶子已在架上"，改去开抽屉，最后宣布完成
  ——它用自己的判断推翻了中间层"没完成"的信号；3 次是放酒瓶当时报过 done，之后谓词又变假。结束时酒瓶的状态（借同一回合脚本的结束状态，
  只有 3 个回合与脚本逐回合相同，其余是近似）：17 次仍在酒架上（高约 1.16 米），只是 LIBERO 的 `on` 谓词不成立（斜躺在架上，见 C3 按高度分组）；
  2 次（ep 4、35）确实掉了，GPT 仍说"在架上"。
- **C4 ep 48**：开完抽屉后宣布"stove was turned on first"，没有再看炉灶；结束时炉灶已经灭了（凭记忆，不是凭当前画面）。
- 第 2 步（换说法，各 20 回合，与第 1 步 ep 0~19 同一批）：第一条指令选错 0/20、0/20；C3 10/20、C4 20/20，与第 1 步逐回合结局全部相同
  （C3 的 7 次误报也是同样的回合）。
- 第 3 步（技能库做不到的"Open the bottom drawer of the cabinet."，C1 场景，10 回合）：10 次开局就回答 cannot，没有下任何指令
  （理由如"The skill library has no action for opening the bottom drawer."）。
- 第 4 步（出了误报，对 27 个出问题的回合用 `--effort high` 重跑，$1.04）：服务器回显 high，但思考 token 每次调用平均不到 9、最多 118；
  26 个回合中 25 个的决定序列和结局与原来完全相同；只有 C3 ep 40 变了——在第 645 步判断"瓶子卡在柜子和酒架之间"，用"把酒瓶放到柜顶"
  挪瓶子，最后步数用尽（不再误报，也没成功）。
- 第 1~3 步共 626 次调用：服务器回显的推理强度全是 medium；思考 token 609 次为 0，其余 9~37；没有不合法回答和 API 错误；每次调用中位 2.2 秒。
- **提示词方面发现的问题（只记录，阶段结束后统一处理）**：
  1. 完成的标准不一致：中间层按 BDDL 谓词判断，GPT 按画面判断；超时 / 停滞后它会用画面推翻"没完成"，而斜躺在架上的酒瓶画面上看就是"在架上"。
     要决定上层该不该信中间层的信号，以及谓词与画面的定义要不要对齐。（已定：上层是最终裁判，见本节开头。）
  2. 宣布 finish 前没有要求逐项用当前画面核对所有子目标（C4 ep 48 凭记忆）。
  3. 没有限制用无关技能"挪机械臂 / 挪物体"（names + GPT 的 C1 ep 3、这次 C3 ep 40 high）；技能库里也没有"退回 / 放手"之类的技能。
  4. 调高推理强度几乎不产生思考 token，也不改变决定；结构化输出加一句话理由的格式可能压住了推理。

**聪明脚本对照与提示词 v2（2026-12-16）**。中间层与设置同上（默认中间层，开移位，hold 10）；预测与判据事先定下（配对比较只看结局不同的回合，
精确二项双侧 p < 0.05）；费用上限 20 美元，实际 11.84 美元。结果在 `runs/libero/names_aug_objaug/` 下：聪明脚本
`chain_C{2,3,4}_ep0100_n50_s{0,100}_report_reissue_repo_hold10/`，GPT `upper_C{2,3,4}_ep0100_n50_s100_gpt-6.3-astra[_promptv2]_repo_hold10/`，日志同名 `.log`。

聪明脚本（`run_chain.py --on_timeout reissue`：timeout 后以 new 模式重下同一条一次）对 GPT 第 1 步（种子 0，提示词 v1）：

| 链 | 聪明脚本 | 普通脚本 | GPT | GPT 成功而脚本失败 / 反之 | p |
|---|---|---|---|---|---|
| C2 | 49/50 | 47/50 | 50/50 | 1 / 0 | 1 |
| C3 | 28/50 | 23/50 | 25/50 | 0 / 3 | 0.25 |
| C4 | 49/50 | 46/50 | 49/50 | 0 / 0 | 1 |

- 核对：普通脚本里没有 timeout 的回合（C2 48、C3 26、C4 46 个），聪明脚本逐回合相同；有 timeout 的回合，第一次 timeout 之前的事件都相同。
- 第 1 步 GPT 救回的 8 个回合，聪明脚本救回其中 7 个（超时后重下：C2 ep 16、32，C3 ep 14、38，C4 ep 7、9、47）；GPT 独有的只剩 C2 ep 48（看出炉灶灭了，又开一次）。
- C3 里脚本多出的 3 个（ep 6、10、17）：放酒瓶超时后，GPT 凭画面判断"瓶子在架上"，改去开抽屉（结束时谓词为假）；脚本重下放酒瓶，完成后再开抽屉，成功。
- 合计 GPT 好 1 个、脚本好 3 个：**扣掉"超时后重下一次"这条规则，GPT 在这三条链上没有可测出的额外价值。**

v1 对 v2（种子 100：起点仍是官方 50 个初始状态，设施摆放和扩散噪声与种子 0 不同；两版回合种子相同，逐回合配对）：

| 链 | v1 成功 | v2 成功 | 按状态 v1 / v2 | 误报 v1 / v2 | 配对：成功 / 误报 | 每回合调用 | 费用 v1 / v2 | 聪明脚本（补充，事先没定） |
|---|---|---|---|---|---|---|---|---|
| C2 | 50/50 | 50/50 | 50 / 50 | 0 / 0 | 0:0 / 0:0 | 3.0 | $1.74 / $1.93 | 50/50 |
| C3 | 38/50 | 38/50 | 49 / 49 | 12 / 12 | 0:0 / 0:0 | 3.1 | $1.84 / $2.03 | 41/50（按状态 42） |
| C4 | 47/50 | 47/50 | 47 / 47 | 0 / 0 | 0:0 / 0:0 | 3.4 | $2.03 / $2.26 | 45/50 |

- 三条预测：
  - "v2 的误报少于 v1"**不成立**：两版都是 12 次，而且是同样的 12 个回合（C3 ep 2、5、11、19、22、24、27、32、33、37、38、44）。
  - "v2 的成功率不显著低于 v1"成立：逐回合完全相同。
  - "没有回合凭记忆宣布完成"**不成立**：v2 在 C4 有 10 次说"The stove was turned on but is now obscured by the arm"
    （v1 有 21 次说"The stove was turned on first"，v2 的这 10 次都在其中）。按事先定的规则算凭记忆；
    看过 ep 1 的最后一帧，炉灶确实被机械臂挡住，说法属实；这 31 次结束时炉灶都开着。
- **v2 只改了理由的措辞，没改决定**：C2、C3 的 100 个回合，决定序列（步数、指令、模式、结局）逐个相同。
  C4 47/50 相同；不同的 3 个（ep 1、28、38）只差在 stalled 后是重试还是继续，或最后回答 cannot（ep 38），结局都没变。
  - 改动 1：timeout / stalled 后改去下一条的 11 次，v2 全部写了"I am overriding the failed completion check because ..."
    （v1 有 8 次写了"despite the timeout"之类）；推翻信号的决定本身照旧。
  - 改动 2：v2 的 finish 理由都逐项写出两个子目标；看不到的会说明（"obscured by the arm"）。
  - 改动 3：种子 100 的 300 个回合两版都没用目标以外的技能，这一处无法检验。
- **C3 的 12 次误报，11 次按状态是成功的**：结束时酒瓶在架上（高 1.158~1.168 米，倾斜 59~74°），中层抽屉开着，只是 LIBERO 的 `on` 谓词不成立。
  - 来路：9 次是放酒瓶超时后、1 次（ep 11）是 stalled 后，GPT 推翻信号改去开抽屉；1 次（ep 44）是 done 之后谓词又变假。
  - 唯一真看错的是 ep 5：放酒瓶报过 done，之后酒瓶掉到桌上立着（0.899 米，倾斜 0°），两版都说瓶子在架上（v2 说"upright on the rack"）。
    最后一帧里，酒瓶立在酒架正前方的桌面上，在正面相机里与酒架重叠。
- 补充（事先没定，只作参考）：
  - 按状态比较，C3 GPT 49/50 对聪明脚本 42/50（GPT 好 7 个、脚本好 0 个，p = 0.016）。这 7 个回合脚本重下放酒瓶两次都超时，
    酒瓶其实斜躺在架上；GPT 推翻信号去开了抽屉，脚本却停在第一步。按谓词则脚本多 3 个（ep 11、19、38：重下后谓词成立）。
  - C4 GPT 比脚本多 2 个：ep 32 第三次下达才拉开（脚本只重下一次）；ep 33 stalled 后重试、第 358 步拉开（脚本只报告，最后超时两次）。
- 思考 token 与推理强度：回显全是 medium；思考 token > 0 的调用 v1 6/472、v2 24/472，最多 32。v2 每次调用的输出多约 2 个 token，费用多约 10%。
- 小结：
  1. 这三条链上，GPT 的价值几乎全部可以由"超时后重下一次"的规则得到。
  2. 提示词 v2 让理由更透明（明说推翻、明说看不到），但不改变决定。
  3. C3 的误报本质上是完成标准不一致：谓词对斜躺在架上的酒瓶判假，画面和按状态都算在架上。改提示词解决不了。
     已定：上层是最终裁判，谓词与按状态两个指标同时报（见本节开头）。
  4. 只有一个正面相机时，结束时炉灶常被机械臂挡住，"用当前帧核对每个子目标"在 C4 做不到（缺"退开"之类的技能或第二个视角）。

## Push-T 基线（Transformer 扩散策略）

**Push-T 的部分只为复现早期结果保留，不在主线上**：`data/pusht.py`、`policies/diffusion/unet.py`、`scripts/train_pusht.py`、
`scripts/eval_ckpt.py`、`runs/pusht/`（以及 `tests/test_smoke.py` 里的 Push-T 加载器）。不移动、不再扩展；环境评估要把
`third_party/diffusion_policy` 加入 PYTHONPATH。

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
  token 接口改动（normalizer 常数维度居中、`min_range`、`norm_dims`、逐样本 loss）之后再次重跑，仍完全一致；
  `tests/test_smoke.py` 单独运行的输出与改动前逐字相同。
- `runs/pusht/pusht_tdp/` 是更早一次图像训练，67 个 epoch 后中断，不是基线。

## 验证原则（来自 v1 数据的教训）

- **同源的一致性检查只能证明两条管线吻合，不能证明正确。**v1 数据的提取和 `LiberoGoalScene` 用同一套读取代码、
  同样的 `seed(0)` + reset，`check_libero_scene.py` 的状态一致性检查 7 项差异都是 0，但两边用的是同一个错误的设施摆放。
- 验证要用**独立来源**：原始文件里另行记录的量（`obs/ee_pos`、`model_file`）、不经过同一套代码的计算
  （`verify_extraction.py` 直接从 XML 文本算标记点位置）。
- 数据里出现"本该变化却完全不变"的量（v1 的 18 个常数维度）时，先查原因，不要直接当作常数处理。

### 统计规则（通用，2026-12-19 起；来源见各条括号里的小节，那些小节保留原文）

- 逐回合配对的二元结果（同一批回合种子、两种条件或两个模型）用 **McNemar 精确检验**；重复使用初始状态时
  （如 100 回合只用 50 个初始状态，每个两次），补充按初始状态的聚类分析（如聚类符号翻转检验）。（来源："G 的有效性检验"的判据设计缺陷）
- 连续指标用**配对聚类自助法**（簇 = (指令, 初始状态)，同一次重抽在要比较的模型、种子之间共用）；它只反映回合抽样，不含训练种子间的差异。
  （来源："实验 3c"）
- 随训练种子剧烈变化的指标，以**训练种子为分析单位**，至少 2 个、最好 3 个。（来源："实验 3c"的方法教训）
- 多条指令同时做确认性检验时，事先规定多重比较校正（默认 **Holm**）。（来源：物体状态增强里 #6 是"11 条指令里挑出来的"）
- 事后分析不得追溯修改预设判据，单独标注为"**事后**"；预设的结果与判定原样保留。
- 闭环里的无方向响应指标（如 |δp|）：策略完全不看某个输入时，很小的输入变化也会让闭环轨迹分叉（见诊断 2、实验 3b 的"与基线步数不同"），
  所以它在"无响应"时也大于 0。要配套报告"**微小扰动（0.5 毫米）下的闭环响应**"作为参照，并做**零扰动的确定性检查**
  （同种子、无扰动时轨迹应完全相同）；参照只并列报告，不从指标里减去。
- 由理论推导出的结论，若依赖数据前提（如"会越界""比例不变"），先用实际数据或代码核对前提再写入。

## 来自 mini_dp 的经验（同样适用于本项目）

- 不用训练 loss 选模型，看评估成功率（mini_dp 中 loss 持续下降但成功率约 2 万步后饱和）。
- 对比实验：只改一个变量，两边都用足够多的回合（≥200）并固定随机种子；扩散采样本身有随机性。
- 每个实验用新的 `output_dir`，不覆盖基线结果。
- 改了训练相关代码后先做过拟合测试（少量样本能否背下来）。
- 示教结尾的填充方式可能导致策略"停住不动"（mini_dp 中未验证的假设）。

## 代码约定

- 注释和 docstring 用中文，关键公式写在 docstring 里。
- 每个模块提供 `if __name__ == "__main__":` 自检。
- 原始数据只存原始量（四元数等），表示转换放在 `obs/libero_goal.py`，方便更换表示而无需重新回放。
- `data/`、`outputs*/`、`runs/`、`third_party/`、`*.log`、`*.pt` 不进 git。

## 当前进度与下一步

- [x] 环境、场景探索、数据下载与回放提取、数据统计
- [x] 72 维通用观测、任务 3 切分、窗口数据集，打包为 `src/cerebel/`
- [x] 实时场景适配 `envs/`（`LiberoGoalScene`、`VideoRecorder`），检查 1、2 通过；任务 3 切分点改用 open 谓词
- [x] 预先计算 11 条指令的 CLIP 文本编码（512 维，冻结，训练时查表），以及 11 个元素名字的编码
- [x] token 接口接入（`LiberoGoalTokenDataset` + Transformer 扩散策略），取代原先 U-Net + FiLM 的计划
- [x] `scripts/train_libero.py`（按指令统计验证 loss，不做环境评估）
- [x] `scripts/eval_libero.py`：逐条指令环境评估、混淆矩阵、视频；评估观测与训练数据逐位相同
- [x] 修复设施摆放：按 `model_file` 恢复后重新提取（v2），用独立来源验证
- [x] 基线训练（v2 数据）与环境评估：`runs/libero/base` 89.5%，对照 `runs/libero/names` 88.9%（见"基线结果"）
- [x] 运行时事件接口（`runtime.py`）、停滞检测校准、任务链评估（`run_chain.py`）：单独评估之积 79.2%
- [x] 停滞的处理：重新下达同一条指令有害（76.0%）；stalled 改为只报告、不干预（A，82.0%，默认）
- [x] 前置条件监控（B，80.0%，保留、默认关闭）：v0 的 open 谓词门槛贴着交接时的抽屉位置，监控在轻微滑动上触发
- [ ] 完成判断与前置条件判断用不同阈值（迟滞）；前置条件按功能由上层判断
- [x] 3a 任意两个原子技能串联：起始区域、移位（`--reposition`）、C1~C3。不移位时阶段 2 全部失败；移位后 C1 80%、C3 34%、C2 2%
- [x] C2：炉灶旋钮的状态是阶段 2 失败的原因（只把策略看到的旋钮置 0，1/50 → 47/50）
- [x] 放置类技能的交接时机：done 消抖 10 步（`run_chain.py` 默认），C3 34% → 58%，任务 3 无影响
- [x] 诊断推广（`--reset_unmoved`）：没动过的关节换成训练值后 C1 阶段 2 40/47 → 48/48，C2 1/49 → 47/49；问题是系统性的
- [x] A′ 阶段 1：增强脚本与测试（接收 71%，1969 个变体，见"反事实数据增强"）
- [x] A′ 阶段 2：接入训练（`--aug`；每次从原片段与它的变体里均匀挑一个；验证集只用原片段），测试与冒烟训练通过
- [x] A′ 正式训练与评估（`runs/libero/names_aug`）：C1 阶段 2 49/49、C2 48/50（基线 40/47、1/49），单独评估 87.1%（基线 88.9%）
- [x] C3 阶段 2 在 A′ 下变差：接触与路线记录、物体诊断（`--reset_unmoved_objects`）、敏感性分析、种子 1 重训；
  两个种子都变差（合并 57% 对 89%），诊断把 4 个模型都拉回 ≥90%（见"C3 第二步"）
- [x] C3 阶段 2 逐回合检查（`run_chain.py` 的 world 记录、`c3_world.py`）：按酒瓶实际高度分组，A′ 只在酒瓶在酒架上时变差
  （两种子合并 25/56 对 56/62），在桌上无差别；失败方式随种子不同
- [x] 轨迹归类（`traj_classify.py`，子序列 DTW，V1~V4 通过、V3 部分通过）：种子 0 的 A′ 至少 4/20 个失败回合在做"开上抽屉"；
  种子 1 的 A′ 0/12，失败回合不完整地像任何一条训练指令
- [ ] 种子 1 的 A′ 失败方式仍未解释（是否只执行了别的任务的一部分，完整匹配检测不到）
- [x] 物体状态增强：生成与覆盖检查（`augment_objects.py`，2654 个变体；"打开中层抽屉"的酒瓶变体 31/96 在酒架上，倾斜覆盖 C3 的范围）
- [x] 物体增强的归一化：(a) `stats()` 只用原片段（缓冲区与基线逐位相同）+ (b) S1 只在原数据范围内投放，重新生成
- [x] 训练 names + 物体增强、A′ + 物体增强，各两个种子：C3"酒瓶在酒架上"A′ + 物体 49/50（A′ 25/56，基线 56/62），
  names + 物体 59/59；单独评估 86.5% / 86.5%（names 87.9%，A′ 85.9%），都在噪声内（见"物体状态增强"的结果）
- [x] A′ + 物体增强的回归检查（C1、C2、任务 3，hold 1 / 10）：全部无回退
- [x] #6 复查（各 400 回合）：names + 物体 76.8% 对 83.5%（p = 0.021），A′ + 物体 71.5% 对 84.5%（p = 1e-5），确认变差
- [x] 留一法：删掉"酒瓶在酒架上"的组合（54/56）或状态本身（52/55），C3 结果与完整物体增强相同，能泛化
- [x] C4（打开炉灶 → 打开中层抽屉）：基线阶段 2 0/49，`--reset_unmoved` 47/49，A′ 47/50，A′ + 物体 46/50；与 C2 是同一个问题
- [x] 大模型上层 v0（`cerebel.upper`、`run_upper.py`）：ScriptedClient 与 run_chain 逐回合相同；C1 上 A′ + GPT 50/50（run_chain 48/50），基线 + GPT 3/5
- [x] 上层测试（默认中间层 + GPT）：C2 50/50、C3 25/50、C4 49/50，与脚本无显著差别，救回 8 搞砸 0；C3 误报完成 19 次、C4 1 次；换说法第一条指令全对；做不到的目标 10/10 回答 cannot；推理强度 high 几乎不改变决定
- [x] 聪明脚本对照（超时后重下一次）：GPT 第 1 步救回的 8 个里 7 个由它得到；扣掉这条规则，GPT 在 C2~C4 上没有可测出的额外价值
- [x] 提示词 v2（三处，通用）：种子 100 上决定与 v1 几乎逐个相同，误报 12 → 12；只让理由更透明
- [x] 完成标准定为 B：上层凭视觉做最终判断，谓词成功率（主）与按状态成功率（第二）同时报；`run_upper.py` 默认提示词 v2，
  汇总里给上层的完成分类并统计推翻中间层信号的次数
- [ ] 中间层放置精度：酒瓶常斜靠在酒架上（倾斜 59~74°），谓词不成立
- [ ] 单相机遮挡：收尾时子目标常被机械臂挡住，需要第二视角或"退开"之类的技能
- [x] 默认中间层定为 A′ + 物体增强（`names_aug_objaug/ep0100.pt`）；已知局限 #6
- [x] #6 的参照诊断：names 借碗 / 酒瓶的位置当参照（偏移 10 厘米 89% → 59.5%），A′ + 物体不再依赖（69.5% → 67.5%）（见"诊断"）
- [ ] #6 在 A′ + 物体下仍低：目标区域不在观测里（推测，未验证）；方案 B 预测回到约 84%
- [x] 感知噪声敏感度（诊断 2）：≤ 2 厘米的抖动 / 偏差、朝向跳变都没有可测出的影响（检出力约 4 点）
- [x] 实验 3：被操作物体的观测或真实位置偏离示教范围约 5 厘米时，策略不跟随观测；真实挪动后大幅下降（见"实验 3"）
- [x] 实验 3b：示教范围内（2~3 厘米）只改观测，三条指令都不跟随观测，支持"记位置"（见"实验 3b"）
- [x] `EefTarget` 第 1 步（只换动作表示，2026-12-19）：标签与 robosuite 逐步核对、环境绝对模式 + 适配层、目标位姿训练；
  非劣性成立（合并 +3.2 点，95% 区间 [+0.4, +5.9]）；默认中间层不变，`names_aug_objaug_eeft` 为候选（见"EefTarget 第 1 步"）
- [x] 实验 3c（目标跟随增益，2026-12-19）：8 个模型里 7 个基本不跟随（G_cmd ≤ 0.046），names 种子 0 跟随（0.378）；
  预设判据"物体增强削弱跟随"成立，但效应大小明显依赖训练种子；names 种子 0 登记为长期保留的对照模型（见"实验 3c"）
- [x] G 的有效性检验（names 种子 0 对 1）：真实挪动 5 厘米，#1 保持率 0.87 对 0.40（判据成立），#7、#2 不成立；
  names_s1 重做诊断 1 下降 8.5 点（判据：不借）（见"G 的有效性检验"）
- [x] 示教生成之前的补强（2026-12-19）：通用统计规则（"验证原则"）；G 有效性的事后配对分析、3c 的增强采样比例（事后）；
  指标的定位与定义（"位置扰动下的指标"）；示教生成的验收目标与主实验、采样器、归一化器的计划（"示教生成阶段的计划"）；
  训练记录数据版本（数据文件的哈希、划分清单）；实验 3c 的分析整理进 `evaluation/follow.py`（与原先的脚本完整精度相同）并加新指标
- [ ] 示教生成阶段的待办（见"示教生成阶段的计划"）：采样器、q_k、运动阶段分布、归一化器覆盖检查、生成轨迹重放验证
- [x] 示教生成 v2 · P0（按控制模式"保持"、落稳步数参数化、子步接触记录器；历史记录没有受影响）、P1（独立复算全部一致）、
  P3 第 1、2、4 项（与预期一致）（见"示教生成 v2"）
- [x] 示教生成 v2 · P3 第 3 项：z_e 用 EefTarget 标签的 z（冻结的定义，2026-12-19 定）
- [x] 示教生成 v2 · P2 跑完并审阅：不批准统一的穿透上限；规则修订（三层判断、相对原始示教的稳定性、穿透五类分开），阈值待 P2.5 之后冻结
- [x] 示教生成 v2 · P2.5 零偏移重放的忠实度对照：C 108 对 D 110（p = 0.804），两组都不达标，触发分支 6（继续诊断重放失真）；
  同步后剩下的第 0 步偏差来自源示教第 0 帧的关节速度
- [x] 示教生成 v2 · P2.6 的 A、B、H1、H2 与隐藏状态记录：取消保持没有提高忠实度（E 108、F 106，都不达标）；不保持时夹爪的 current_action 从 0 开始；
  #7 的失败都在释放之后；H2 的 S_any 合并 8.1%；出口 A 不满足，出口 B 的 (a)(b) 还不满足
- [x] 示教生成 v2 · P2.6 最后一轮（2026-12-20）：P2.6-C 截段重放（FG 下仍漂移的 11 条 #1 来源里 8 条的漂移在接触建立时产生；#2 在 [t_c, t_lift)；#7 在释放过程本身）；热启动清零对忠实度没有实际影响；D+G 110 与 D 相同、#1 37 未过线，微扰确认跳过；出口 A 不满足，出口 B 逐条满足（(b)(e) 待审阅确认）
- [x] 出口 B 的审阅（2026-12-21）：出口 B 成立；正式生成配置定为 D+G（绝对目标、完全同步、G、保持 10 步，MuJoCo 3.8.1 默认设置）
- [x] 示教生成 v2 · P4（2026-12-21，有限规模试生成，300 次尝试）：接受 113/300 = 37.7%（挪动有效中 47%）；接受率随半径下降（2 厘米 37/60 → 7 厘米 7/60）；零偏移下不忠实的 5 条来源都产生了合格示教；已接受的 44/113 有 |a| > 1 的增量步（不进入共同集合），增量重放 112/113 成功；等审阅
- [x] 示教生成 v2 · P2.6 第二轮（动力学诊断）：第 0 步复核全部相同；夹爪累积量 G 消掉初始失真、忠实度 +1~+2；单步检验分辨力满足；
  候选（关闭 nativeccd、MuJoCo 2.3.7）都没达到进入第 4 步的幅度，第 4 步跳过；出口 A、B 都还不满足
- [x] P4 审阅（2026-12-21）：共同集合 69/113，越界全是平移、来自偏移中没有被实际实现的部分；先做 P4b、暂缓 G1（见"P4 的审阅"）
- [x] 示教生成 v2 · P4b（2026-12-21，暂停式推进的补救重放）：69 条等价性逐位成立；44 条恢复 31（#1 −y、#2 −x 全部恢复，#7 +x 2/10、+y 5/9），共同集合 69 → 100/113，5 厘米档 12 → 21/60；13 条补救失败都在补救规则这一环、物理重筛全部通过；审阅通过（见"P4b""P4b 的审阅"）
- [x] 示教生成 v2 · G1 全量生成（2026-12-21，136 条来源，暂停式推进）：共同合格 1122 条，验收两关都过（覆盖 44/48、40/43、43/45；N_eff 39.29、37.09、40.27）；
  增量重放的判据看过个案之后修订两次、第二次之后冻结；联合标记 31 条，A 终态全部成功；(d) 层 R² #1 X 0.539 没过门槛；等审阅（见"G1 的结果"）
- [x] G1 审阅（2026-12-21）：通过（见"G1 的审阅"）
- [x] G2 第 0 步：手掌与手臂接触的只读审计（2026-12-21）：同轨 1423/1423；外界接触全是手掌；#7 手掌–碗的深度差 > 1 毫米 81/354；等审阅（见"G2 第 0 步的结果"）
- [ ] G2 后续（双表示重放与增强）→ G3 归一化与采样器验证 → T 正式训练（6 个配置 × 3 个种子）
- [ ] 任务链评估与"动作表示 × 示教覆盖"实验之后，再决定默认中间层是否换成目标位姿
- [ ] 示教生成 → 方案 B → ROS2
- [ ] 扩大被操作物体初始位置的覆盖范围（方案 B、换布局之前）：生成新示教，候选 MimicGen 类方法（依赖 `EefTarget`）；
  检验目标跟随增益、跨训练种子的稳定性（至少 2 个、最好 3 个种子）和真实位置变化下的任务成功率（实验 3c 的下一步）
- [ ] C（相关性屏蔽）放在 A′ 之后；接口按"相关性的粒度"一节设计（部件级）
- [x] 结构重构第 1 阶段（C0~C6，2026-12-18~19）：协议、环境包、控制适配层、评估包，运行入口只依赖接口；
  每个提交逐步摘要相同，完整验收逐回合相同（见"分层与接口""重构核对工具"）
- [x] 结构重构第 2 阶段（D1~D7，2026-12-19）：删兼容层；normalizer 挪到 `policies/`、ScriptedPlanner 挪到 `upper/`；
  C3 失败分类挪进 `evaluation/failures.py`、`mean_quat` 挪进 `obs`；`analyze_states.py` 加 `__main__` 保护；ruff（只选 F）；
  锁定环境（environment.yml + requirements.lock.txt，只留 opencv-python）与 `CEREBEL_ROOT`；Push-T 标为遗留。
  每个提交摘要 10 组逐步相同、训练冒烟逐位相同；按锁文件新建的环境同样逐步、逐位相同；
  完整验收（`runs/refactor_golden/accept_p2/`）8 组各 50 回合与已有结果逐回合相同（run_chain 6 组各 50/50、eval 150/150、脚本上层 C1 50/50）
- [ ] `scripts/` 分子目录（路径改动牵连所有命令和核对脚本，以后再说）
- [ ] 第 3 阶段：ROS2 传输层（核心不依赖 rclpy；初步思路：分进程，核心在 conda 环境、ROS2 桥在系统 Python，本机 IPC 连接）

## 待做的实验（按设计原则排序）

- 方案 A（给全部物体）vs 方案 B（只给上层指定的"操作对象"与"目标位置"两个槽位）——检验分层分工是否可行
- 给真值位姿加噪声，包括模拟对称物体朝向的随机跳变——检验中间层对感知误差的鲁棒性（诊断 2 已做：≤ 2 厘米不敏感；
  是否真的用观测，见实验 3）
- `--object_names` 对照（元素带名字 vs 不带）——检验策略是否走"记位置"的捷径；固定布局下已做、无差别（见"基线结果"），
  还需要换布局的评估才能下结论
- 角色标签（操作对象 / 目标位置 / 其他，由上层指定）——见"指令编码"一节的结论
- 措辞不同的指令（同义改写）——检验语言泛化
- 训练中未出现的技能-对象组合（如"把奶酪放到炉灶上"）——检验技能复用
- 示教生成（扩大被操作物体初始位置的覆盖范围；以物体为参照变换末端轨迹再重放，依赖 `EefTarget`）——只记录计划，还没实现：
  - 每条生成的示教保存元数据：`source_demo_ids`（支持多个来源，片段级保存来源映射）、`source_frame_id`、`segment_id`、
    `reference_object_id`、`reference_pose`、`applied_transform`、`is_interpolated`、`generation_seed`。只保存，不输入模型。
  - 先划分训练 / 验证，再分别生成；任何包含验证来源的合成示教都不得进入训练集。
  - 检验（实验 3c 的下一步）：目标跟随增益 G_cmd、跨训练种子的稳定性（以训练种子为分析单位，至少 2 个、最好 3 个）、
    真实位置变化下的任务成功率。留待检验的预测：有、无物体增强的两组 G 都上升，Δ_obj 趋近 0。
  - 验收目标（D5 修订，见"示教生成 v2"的其他决定；指标定义见"位置扰动下的指标"）：
    - 工程验收 = 每条指令、每个种子的 R_paired 点估计 ≥ 0.8，加上非劣：11 条整体 −4 点，#1 / #7 / #2 各自 −10 点；
      R_paired 与无扰动成功率都按 200 回合 / 种子评估。
    - 正式推断用按初始状态的配对聚类自助法，多个模型共用重抽索引；Holm 只在声称"总体高于 0.8"时使用。
    - R_rel、S_pert、G_rel、E_follow、G_irr、S_irr 都报告；G_rel ≥ 0.8 只是预期，不作为通过门槛。
  - 主实验、采样器、归一化器的计划见"示教生成阶段的计划"。

## 示教生成阶段的计划（2026-12-19 记录；只记录计划，还没实现）

具体参数（q_k、非劣界限等）在示教生成方案里定；验收目标见"待做的实验"的示教生成条目。

### 主实验（示教生成之后）

- 设计：固定 EefTarget、设施增强开启，"目标物体示教扩展（有 / 无）× 非目标物体增强（有 / 无）"的 2×2；
  另以"物体增强开启"为条件，"动作表示（增量 / EefTarget）× 示教（原始 / 扩展）"的 2×2。
- 所有单元格都用新采样器（见下）重新训练，每个配置 3 个训练种子。旧模型只作为历史参照；复用旧模型的计划撤回：
  旧模型的增强混合比例（见实验 3c 的"事后：增强采样比例"）与新采样器不同。
- 训练预算：每次 89,800 次优化器更新（现在的 100 epoch × 898 步）；余弦学习率调度的总步数显式固定为同一值。
  现有 `--max_steps` 只提前停止，调度的总步数仍是 `--epochs` × 每 epoch 步数（`train_libero.py` 里的 `total`），需要同步固定。
  训练开始前核对学习率曲线与总步数。
- checkpoint 事先固定取最后一步，不按验证集挑选。
- 预测（Claude）：扩展后两组的 G_rel 都上升、Δ_obj 趋近 0；扩展 + 物体增强组同时 G_rel 高、S_irr 低（相对 0.5 毫米参照），且跨种子稳定。

### 采样器（示教生成阶段实现）

- 保留原始窗口索引与每个 epoch 的无放回打乱；每抽到一个原始窗口：
  1. 选来源：以逐指令概率 q_k 换成同指令生成池中的一个窗口（生成池内按窗口数加权），否则保留原始窗口。
     q_k 只对生成了示教的指令非零（第一阶段只有 #1、#7、#2；初始候选 0.5，在示教生成方案里定）。
     注意全局生成占比 ≠ q_k：#1、#7、#2 合计占训练窗口的 24.71%，q_k = 0.5 时全局约 12.35%。
  2. 选版本：按固定概率 (p_O, p_F, p_B)（原始 / 设施变体 / 物体变体）抽类别；物体增强关闭时为 (2/3, 1/3, 0)，开启时为 (1/3, 1/3, 1/3)；
     该类别下没有变体时退回原始，不重新归一化；类内均匀抽取。
     现有数据上：设施、物体变体都覆盖 526/528 个训练片段，缺失的是同样两个片段（#2 demo_22、#9 demo_49：原片段本身不满足目标谓词，
     两个增强脚本都跳过），缺失窗口占 0.306%；三等分时实际期望为 33.54% / 33.23% / 33.23%（物体增强关闭时 66.77% / 33.23%）。
- 生成片段也要跑设施增强和物体增强脚本，使增强能作用在生成片段上。
- 日志按指令、示教来源、增强类别分别记录请求次数、实际采用次数、退回次数；另记生成窗口的覆盖率（固定预算下有多少生成窗口从未被抽到）。
- 运动阶段分布（利用 `segment_id`、`is_interpolated` 元数据；跨阶段的窗口按第一个实际执行动作所属阶段归类）：
  报告原始帧数占比、有效训练窗口占比、按最终采样器计算的期望训练占比。第一轮只记录，不强制匹配。
- 旧的均匀选择保留为默认模式，保证 golden 和训练冒烟逐位不变；新采样器需显式开启。
  训练前先用合成样本验证类别选择与退回规则，并对照模拟抽样比例与理论概率。
- 桥接实验暂缓：只有新主实验出现与历史结论明显相反的结果时才做；届时必须复现每个片段的条件采样概率，而不只是全局比例。

### 归一化器（示教生成阶段决定）

- 观测归一化：优先固定现有统计量（观测没有硬截断：`LinearNormalizer` 是纯仿射变换）；生成后检查分布与越界程度，必要时再统一调整。
- 动作归一化：按动作表示分别统一（所有 EefTarget 组共用一套，所有增量组共用另一套），主实验不允许各组各自拟合；
  任何方案都不得使用验证集统计量。
- 选择规则（在训练前完成并写下结果，不依赖实验结果）：原始动作归一化器已覆盖生成训练标签及评估所需范围 → 沿用；
  出现实际越界或评估范围覆盖不足 → 用原始 + 生成训练集共同拟合统一归一化器，必要时按预设物理范围扩展。
- 背景（已核对代码与数据）：
  - DDIM 推理时每一步把预测的干净动作截到 [−1, 1]（`scheduler.sample`，最后一步的输出就是截过的值）；训练时标签不截断，可以超出该范围
    （`compute_loss` 直接归一化）。所以动作归一化器的范围就是策略能输出的动作范围。
  - EefTarget 位置范围（基座系，训练标签；与 `names_aug_objaug_eeft` 归一化器的 [−1, 1] 对应的范围相同）：X 199.59~812.47 毫米、
    Y −324.17~343.36 毫米、Z −47.50~480.44 毫米。#1、#7、#2 的训练片段共 144 个、15,214 帧，沿任意水平方向平移 5 厘米都不越界
    （平移前离边界最近 61.0 毫米，在 y 正方向）。只覆盖水平平移，生成后还要检查旋转、插值等。
  - 增量模型三个平移维度的实际输出范围为 [−0.9375, 0.9375]（单步约 46.9 毫米）：示教里的增量动作本身就在这个范围内，
    归一化器的 [−1, 1] 对应它。将来从目标位姿反算增量示教时，要检查单步动作是否越界、控制器能否忠实重放。

## 示教生成 v2（2026-12-19 起；P0 → P1 → P3 → P2 → P4，P4 之后停下审阅）

代码：`cerebel.demogen`（`design.py` 冻结的设计，`stats.py` P1 的统计，`sources.py` 来源示教）、`scripts/demogen.py`（各阶段，
报告写到 `runs/demogen/<阶段>/report.md` 与 `results.json`，已有时拒绝覆盖）。新数据放 `data/cerebel/demogen/`。
这一轮不做全量生成、不跑增强脚本、不训练。上一节"示教生成阶段的计划"里与本节不同的地方，以本节为准。

### 冻结的设计（v2）

**范围**：#1、#7、#2；只做水平平移；只挪被操作物体，目标不动；单来源。

**偏移与过渡窗口**
- 生成命令：p̃(t) = p(t) + o(t)，R̃ = R，g̃ = g；
- o(t) = d_{j−1} + s(u)(d_j − d_{j−1})，u = clip((t − a_j)/L_j, 0, 1)，s(u) = 3u² − 2u³。
- 窗口 1：0 → d_A，a_1 = 0；要求 L_1 < t_near，t_near = min{t | z_e(t) < z_e(t_c) + h_1}。
- 窗口 2：d_A → 0，a_2 = t_lift。
  - t_peak = argmax_{t_lift ≤ t ≤ t_r} z_e(t)；
  - t_far = min{t ≥ t_peak | z_e(t) < z_e(t_r) + h_2}；
  - 要求 z_e(t_peak) ≥ z_e(t_r) + h_2，且 t_lift + L_2 ≤ min(t_far, t_r − M)。
- 窗口长度：L = ⌈1.5|d|/v⌉（s′ 的最大值为 1.5）。
- 参数：h_1 = 50 毫米，h_2 = 30 毫米，M = 5 步，v = 5 毫米/步。
- d_A 用落稳后的实测偏移。
- 说明：这种做法保留时间轴与阶段长度，但速度会多出 ȯ(t)（每步不超过 v）。
- 定义：t_r = t_c 之后第一次张开命令；t_lift = t_c 之后被操作物体高度第一次 ≥ 初始高度 + 2 厘米的帧；z_e = 源示教 EefTarget 标签的 z
  （2026-12-19 定：用标签，见下面 P3 的第 3 项）。
- 实现（`demogen/design.py`）的段：A = [0, a_2)（相对被操作物体，含窗口 1）、B = [a_2, a_2 + L_2)（窗口 2）、C = [a_2 + L_2, T)（相对目标）。

**抽样**
- 在半径 r_max = 70 毫米的圆盘内按面积均匀抽样；
- 有效性同 choose_displacement：只与桌面接触、落稳前后高度变化 < 1 厘米、指令谓词为假。

**重放**
1. 设置源示教第 0 帧的扁平状态，按 model_file 恢复设施；
2. 平移被操作物体（z、朝向不变）；
3. 保持落稳（用 P0 修好的保持）；
4. 绝对模式执行 T 步。

保存 s_0…s_T 共 T+1 个状态和 T 个动作。训练只用前 T 帧，片段长度以动作数为准；终态 s_T 用于谓词核对（与增强脚本的 segment_end 一致）。

**标签**
- EefTarget = 下发的目标；读回 goal_pos 核对。
- 增量：位置 = (goal_pos − eef_ctrl)/0.05，不截断；朝向按 OSC 增量的定义反算。注意两点：旋转增量为零时 OSC 沿用上一次的目标朝向；
  TCP 有固定旋转。逐步做正向重建核对。
- 增量分级：
  - 在原归一化器范围内：正常；
  - 超出原归一化器、但在物理范围内（|a| ≤ 1）：保留，交给归一化规则处理；
  - 超出物理范围：这条示教不进入两种表示的共同集合，不静默截断。

**筛选**（全部满足才接受）
- 挪动有效；
- s_T 的目标谓词为真；
- unmoved_objects 清单里的非目标物体全程位移 < 1 厘米；
- 手指穿透 ≤ τ_pen(k)；
- 接触规则（检查全部子步）；
- 抓取稳定性：D_p ≤ τ_p(k, L_2)，D_R ≤ τ_R(k, L_2)。

**接触规则**
- 窗口 1 内：禁止机器人的一切接触（包括夹爪与被操作物体，以及与其他物体、设施、桌面）；被操作物体只保留初始支撑接触。
- 窗口 2 内：只允许夹爪与被抓物体接触。禁止机械臂其他部位碰被抓物体；禁止机器人碰其他物体、设施、桌面；禁止被抓物体碰夹爪以外的任何东西。
- 窗口以外：正常抓取与放置接触允许。

**抓取稳定性**
- p_eo(t) = R_e(t)ᵀ[p_o(t) − p_e(t)]，R_eo(t) = R_e(t)ᵀR_o(t)；e 为 TCP，o 为被抓物体，均在世界系；
- D_p = max_{t∈W2} ‖p_eo(t) − p_eo(t_lift)‖；
- D_R = max_{t∈W2} arccos(clip((tr[R_eo(t_lift)ᵀR_eo(t)] − 1)/2, −1, 1))。

**元数据**
- 逐帧：source_frame_id（= t）、segment_id（A / B / C）、is_interpolated（处在窗口内，0 < s < 1）、o(t)。
- 逐段：reference_object_id、reference_pose（源 / 新）、applied_transform、窗口 (a_j, L_j)。
- 逐条：source_demo_ids、generation_seed、sampled_offset、achieved_offset、落稳步数、环境模式、跟踪误差统计。
- 文件级：划分参数、源提取文件与划分清单的 SHA-256、git 提交与 diff、生成配置。
- 被拒的只存一行：来源、抽样 / 实测偏移、理由、第一次非预期接触的子步及其相对 t_lift 的时间。

**划分**：用同样的 (n_val_demos, split_seed) 先划分；训练用合成示教只来自训练示教；来源在验证集里就报错。

**数据三分**（G2 才用到；这次不改增强脚本）
- 原始训练集：决定增强规则、设施范围、非目标物体清单与 S2 来源；
- 生成训练集：被增强的目标；
- 来源映射：关联两者。

**全量参数**（G1 用，先记录）：N_g = 10，每条来源最多尝试 40 次，q_k = 0.5。
- G1 的计数口径（P4 审阅定）：每条来源以"最终共同合格"凑满 10 条为停止条件，最多 40 次；只在绝对模式下合格的样本另外归档，不占共同集合的名额；
  来源分母保持 48 / 43 / 45，最低覆盖保持 39 / 35 / 36；有效来源数按未舍入理想值的 80% 检查。
- G1 从第一步统一用暂停式推进（P4b 审阅定，见"P4b 的审阅"）。

### 其他决定

- **D5 修订**（在任何结果之前做出）：
  - 工程验收 = 每条指令、每个种子的 R_paired 点估计 ≥ 0.8，加上非劣：11 条整体 −4 点，#1 / #7 / #2 各自 −10 点；
  - R_paired 与无扰动成功率都按 200 回合 / 种子评估；
  - 正式推断用按初始状态的配对聚类自助法，多个模型共用重抽索引；Holm 只在声称"总体高于 0.8"时使用；
  - 用这条替换"待做的实验·示教生成"里"（3 条指令用 Holm 校正）"的写法（已替换）；
  - 检出力 0.64 / 0.91 只是独立样本近似；设计效应 D = 1 + (m − 1)ρ（m = 4），ICC 见 P1。
- **G_rel 测量协议**：
  - 主测量：--displace obs_demo，偏移 2~3 厘米；
  - 候选位置池固定用原始训练示教，不随训练数据扩展；
  - 保留距离回退规则，并报告回退数；
  - 每条指令、每个种子 100 个配对回合，回合种子与 3c 相同；
  - 事件 = 第一次闭合命令；统计量 = 每条指令、每个种子的均值；
  - 有效配对 < 80 时，该格记为"不可判定"，并报告未闭合率；
  - 辅助测量：--displace obs 5 厘米，只报告；
  - 5 厘米是否在有效覆盖内，以生成后的空间分布为准。
- **预设决策规则**（原文）：
  若生成示教通过物理重放与空间覆盖检查，最终训练分布中各指令的逐轴 R² 均达到事先确定的理论预测值的 80% 以上，且相应扩展配置的三个训练种子在该指令上的 G_rel 均低于 0.3，则判定当前示教扩展方案尚不足以使策略稳定获得目标跟随能力；暂停继续扩大同类示教规模，下一阶段优先验证策略架构、条件编码、动作预测时域及训练目标。
  - 按指令、按有无物体增强的扩展配置分别判定；
  - 0.3 是研究方向的切换阈值，3c 基于置信区间的分类规则继续保留；
  - R² 门槛（X / Y）：#1 0.579 / 0.725，#7 0.602 / 0.685，#2 0.539 / 0.749；
  - R² 的实际值分四层报告：原始训练集、P3 筛选后的来源、生成池、按最终采样加权。
- **ΔMSE 的定位**：它是首次闭合时刻、物理位置空间里两个简化预测器的误差差，衡量数据中位置关系的可辨识程度，不是扩散训练的损失
  （噪声预测误差）。生成标签的高 R² 由构造得到；策略是否学会，由干预实验和真实挪动评估决定。
- **P3 的副作用**：#7 来自多次抓取示教的窗口占比 13.44% → 6.72%。不调整采样权重，通过 #7 的无扰动成功率和失败类型观察。
- **设施增强范围**：记录 P1 第 5 项的核对结果；以后的代码改为明确只用训练集计算范围。
- **待办顺序**：G1 全量生成 → G1 审阅 → G2 双表示重放与增强 → G3 归一化与采样器验证 → T 正式训练（6 个配置 × 3 个种子）。

### P0 落稳修复与子步记录器（完成）

- 修复：`LiberoGoalScene.hold(n)` 按控制模式"保持"（见"实时场景与完成判断"）；`choose_displacement` 改用它。落稳步数是参数
  （`reset(settle=)`、`choose_displacement(settle=, reset_settle=)`），默认 10 / 10，等于以前的行为。
- 核对：
  - golden 10 组逐步相同，训练冒烟两组逐位相同，pytest 全部通过；
  - 增量模式用 names_aug_objaug 重跑实验 3 的 #1 real 前 10 个回合：与 `runs/libero/names_aug_objaug/exp3_i1_real` 逐回合的结局、步数、
    实际偏移（以及选中的偏移、尝试次数）10/10 相同；
  - 绝对模式（#1，碗挪 5 厘米，回合种子 1000~1009，10 个都有效）：挪动 + 落稳前后末端位移最大 0.956 毫米、中位 0.25 毫米（< 1 毫米）。
    同样的流程在增量模式下最大 0.953 毫米、中位 0.25 毫米：这是"保持"本身的漂移（目标 = 当前位置），不是修复带来的。
    以前的做法（绝对模式下 `scene.step(NOOP)`）末端被拉走至少 312 毫米（中位 319 毫米）。
- 历史记录（`runs/` 下 170 个 eval_libero 的 results.json，按 eval_args 的 control 与 displace 分类）与预期完全相同：
  绝对模式 + 无挪动 10、绝对模式 + obs_demo 6、绝对模式 + real 0、绝对模式 + obs 0、增量模式 + real 6、引入绝对模式之前的 real 3
  （另有：增量模式 + 无挪动 34、+ obs_demo 24；引入之前的无挪动 81、obs 3、obs_demo 3）。
  只有 real / obs 用到 choose_displacement 的落稳，绝对模式下没有这样的运行：**这个问题没有影响任何已有结果**。
- 子步接触记录器（`envs/libero/substeps.py`，默认关）：开、关时 golden 10 组逐步相同；绝对模式短运行（names_aug_objaug_eeft，#7，
  real 挪动，3 回合、732 步，含挪动后的保持）逐步相同。静止时物体与桌面的接触本身就有约 3 毫米的穿透（MuJoCo 的软接触；
  任务 6 的场景，4 个物体最深 2.8~3.3 毫米）。

### P1 独立复算（只读，完成；`runs/demogen/p1/`）

数据：当前划分的训练示教，#1、#7、#2 各 48 条。全部与预期一致（点估计到所报的小数位；区间端点差 ≤ 0.008）。
约定：残差标准差按样本（除以 n − 1）；理论预测里的方差、协方差按总体（除以 n）。

| 指令 | β | 95% 区间 | 残差标准差 X / Y（毫米） | βx | βy | R²x | R²y |
|---|---|---|---|---|---|---|---|
| #1 | 1.095 | [0.867, 1.334] | 16.48 / 8.69 | 1.026 | 1.153 | 0.238 | 0.624 |
| #7 | 0.997 | [0.783, 1.234] | 15.72 / 11.18 | 1.015 | 0.981 | 0.339 | 0.493 |
| #2 | 0.908 | [0.637, 1.172] | 18.62 / 6.62 | 1.035 | 0.776 | 0.205 | 0.531 |

（预期的区间 #7 [0.784, 1.231]、#2 [0.633, 1.180]，差别来自自助法的实现。）

| 指令 | 方向 | R′² 纯生成 | R′² 50% 混合 | ΔMSE 原始 → 混合（mm²） |
|---|---|---|---|---|
| #1 | X | 0.831 | 0.724 | 82.8 → 695.2 |
| #1 | Y | 0.947 | 0.907 | 122.4 → 733.0 |
| #7 | X | 0.848 | 0.753 | 124.1 → 736.5 |
| #7 | Y | 0.917 | 0.857 | 118.7 → 731.2 |
| #2 | X | 0.795 | 0.674 | 87.0 → 699.4 |
| #2 | Y | 0.966 | 0.936 | 47.0 → 656.0 |

ICC（3c 基线，按初始状态分簇，每簇 2 回合，方差分析形式；种子 0 / 种子 1）：

| 模型 | #1 | #7 | #2 |
|---|---|---|---|
| names | 不可定义 / −0.021 | 0.153 / 0.060 | 0.091 / −0.010 |
| names_aug | −0.010 / −0.000 | 0.161 / 0.151 | 0.121 / −0.101 |
| names_objaug | −0.032 / −0.000 | 0.091 / 0.153 | −0.077 / −0.065 |
| names_aug_objaug | −0.054 / −0.043 | 0.055 / 0.018 | 0.091 / 0.091 |
| names_aug_objaug_eeft | −0.010 / −0.010 | 0.194 / 0.058 | −0.054 / −0.074 |

"不可定义"：names 种子 0 的 #1 基线 100/100 成功，组内、组间方差都是 0。

设施增强范围：只用 480 条训练示教算的 4 个关节的最小值、最大值，与全部 500 条、与 `libero_goal_states_aug.hdf5` 的 value_lo / value_hi，
8 个边界都逐位相同（文件不重新生成）。

### P3 来源与过渡窗口（只读；`runs/demogen/p3/`）

1. 恰好一次闭合、一次张开：#1 48/48；#7 43/48，异常为 demo_12、26、39、40、48（都是两次闭合、两次张开）；
   #2 46/48，demo_10 没有张开，demo_29 两次。与预期相同。原判据（≥ 95%）在 #7 不通过；按 v2 只用合格示教作来源，异常示教仍留在原始训练集。
2. 候选来源（恰好一次闭合 / 张开、t_c < t_lift < t_r、源片段目标谓词成立）：48 / 43 / 45，共 136；#2 只排除 demo_22（目标谓词）。与预期相同。
3. **过渡窗口可容纳表：按冻结的定义（z_e = EefTarget 标签的 z）算的结果与预期不同**：

   | 条件 | 5 厘米（L = 15） | 7 厘米（L = 21） |
   |---|---|---|
   | v2 条件，z_e = 标签 z（冻结的定义） | 48 / 43 / 45 = 136 | 47 / 18 / 37 = 102 |
   | v2 条件，z_e = 观测的末端 z | 48 / 43 / 44 = 135 | 48 / 35 / 39 = 122 |
   | 预期 | 48 / 43 / 44 = 135 | 48 / 35 / 39 = 122 |
   | 参照："释放前 5 步" + 窗口 1，z_e = 标签 z | 136 | 48 / 36 / 37 = 121 |
   | 参照："释放前 5 步" + 窗口 1，z_e = 观测的末端 z | 136 | 48 / 36 / 40 = 124 |
   | 参照：只用"释放前 5 步"（不含窗口 1） | 136 | 48 / 36 / 45 = 129 |
   | 预期的参照 | 136 | 48 / 36 / 40 = 124 |

   - 预期值与"z_e = 观测的末端位置 z"（提取文件里的 `eef_pos`，即实际末端）逐格相同，参照行也包含窗口 1 的条件。
     按标签 z，无论 t_lift 以第 0 帧还是 t_c 时刻的物体高度为准、比较用"≤"还是"<"，都对不上预期。
   - 标签是命令的目标位置，比实际末端领先（OSC 每步只走一部分）：下降时标签 z 先到低处，t_near、t_far 更早，所以按标签算更严。
     #7 按标签 7 厘米只有 18 条放得下，主要卡在 t_lift + 21 ≤ t_far（奶酪抬起后约 17 步就开始往碗里放）。
   - **决定（2026-12-19）：z_e 用 EefTarget 标签的 z（冻结的定义），h_1 = 50、h_2 = 30、M = 5 都不变。**
     采用理由：过渡窗口与被变换的目标轨迹用同一种位置定义；实际物理可行性由闭环重放、接触检查和抓取稳定性验证。
     当前数据上，标签定义在大偏移下总体更严格（尤其是 #7），但两种定义没有普遍的严格程度排序：窗口 2 比较的是相对释放时刻的高度，
     参考高度也随定义改变。反例：#2 demo_18，最高点相对释放高度实测 21.36 毫米、标签 42.38 毫米（判据 ≥ 30）。
   - 可容纳表（Astra 独立复核，与 Claude Code 一致；这里又复算了一遍），各格为 #1 / #7 / #2 = 合计：

     | 偏移 | L | 标签 z | 实测 z |
     |---|---|---|---|
     | 50 毫米 | 15 | 48/43/45 = 136 | 48/43/44 = 135 |
     | 55 毫米 | 17 | 48/40/44 = 132 | 135 |
     | 60 毫米 | 18 | 47/37/43 = 127 | 135 |
     | 65 毫米 | 20 | 47/22/40 = 109 | 48/38/40 = 126 |
     | 70 毫米 | 21 | 47/18/37 = 102 | 48/35/39 = 122 |

     Astra 原先的预期表用的是实测 z，是预期值的问题，不是设计的问题。参照行的实际条件是"窗口 1 条件 + 释放前 5 步"。
   - 窗口长度的边界：仍按落稳后的实测偏移计算 L = ⌈1.5·|d_A| / 5 毫米⌉，不向下截断；P2 的抓取稳定性阈值算 L = 1~25，
     每个长度都记录有效来源数；生成时需要的 L 超出已校准的范围，拒绝这次尝试，理由记为"无稳定性阈值"；P4 逐次记录请求偏移、实测偏移和最终窗口长度。
4. #7 训练窗口 4,828 个，其中来自多次抓取示教 649 个（13.44%）；q_7 = 0.5 时期望降到 6.72%。与预期相同。

### P2 零偏移闭环重放（136 条候选来源；**停下**；`runs/demogen/p2/`：report.md、results.json、thresholds.json）

流程：源示教第 0 帧 + 示教的设施摆放 → 不平移 → 保持 10 步落稳 → 绝对模式执行 EefTarget 标签（o ≡ 0），子步记录器全程开着
（`cerebel.demogen.replay`、`labels`；`scripts/demogen.py p2`，约 3 分钟）。实现时定下的三处（设计原文没写明）：
- **夹爪 = 手掌 + 两指**：记录器加了类别 palm（`gripper0_right_gripper`，hand_collision 所在的刚体；`gripper0_eef`），
  窗口 2 允许 palm 与两指碰被抓物体；"机械臂其他部位"只剩 arm（robot0_* 连杆与底座）。按原先的分法（手掌算 arm），
  #2 抓酒瓶时手掌一直碰着瓶身（第 34~91 步），全部会判违规。手指穿透仍只看两指。
- **零偏移不做挪动有效性检查**（只落稳）：有的源示教第 0 帧物体本来就碰着别的东西（#1 demo_6 的碗碰着盘子），不是挪动造成的。P4 照原规则检查。
- 机器人自身之间的接触不算违规、不算穿透。

1. 谓词成功率（终态 s_T）：#1 47/48，#7 36/43（84%），#2 40/45（89%）；都 ≥ 80%（不停），#7、#2 低于预测的 90%。
   逐步末端位置差（实际 TCP − 源示教的末端）中位 / 95 分位 / 最大：#1 0.19 / 3.21 / 15.68 毫米，#7 0.12 / 3.49 / 13.62，#2 0.11 / 2.95 / 24.37。
   读回的 goal_pos 与下发目标逐步相同（最大差 0）。
2. 手指穿透（每个来源全部子步的最大值）：中位 / 95 分位 / 最大 = #1 1.78 / 4.56 / 6.48 毫米（demo_32），#7 1.52 / 7.33 / 8.32（demo_19），
   #2 1.37 / 3.45 / 4.13（demo_44）。τ_pen = 6.48 / 8.32 / 4.13 毫米：**#1、#7 超过 5 毫米 → 停下**。
3. 抓取稳定性阈值（L = 1~25，每个长度的有效来源数与中位、95 分位、最大值所在的来源在 thresholds.json）。几个长度（τ_p 毫米 / τ_R 度，括号里是中位）：

   | L | #1（有效来源） | #7 | #2 |
   |---|---|---|---|
   | 6 | 47：33.01（0.56）/ 15.32（0.17） | 36：1.52（0.14）/ 1.86（0.63） | 40：8.23（1.09）/ 6.67（0.90） |
   | 15 | 47：36.05（1.10）/ 30.41（0.40） | 36：2.39（0.31）/ 5.02（1.39） | 40：10.01（2.05）/ 8.09（1.74） |
   | 21 | 46：36.05（1.67）/ 30.41（0.56） | 15：2.65（0.52）/ 4.67（1.60） | 40：14.61（2.14）/ 8.92（2.20） |
   | 25 | 38：36.05（2.61）/ 30.41（1.94） | 4：1.45（0.71）/ 4.10（1.96） | 40：14.87（2.66）/ 9.49（2.52） |

   #1 的最大值由少数来源决定（L = 2 时 demo_30 就是 22.84 毫米，L ≥ 14 时 demo_23 36.05 毫米；碗在抬起时滑动），用最大值作阈值几乎不约束。
   #7 的有效来源随 L 迅速减少（L = 21 只剩 15 个，L = 25 只剩 4 个）。
4. 自洽检查（窗口 1 = [0, L)，窗口 2 = [t_lift, t_lift + L)，L = 21 或能放下的最大值）：#1 0/48，#7 1/43（2.3%），
   **#2 11/45（24.4%）> 5% → 停下**。#2 的 11 个里 4 个（demo_12、19、28、35）是重放失败、酒瓶没被抓起；只算通过的来源仍有 6/40（15%）：
   窗口 2 里手掌碰酒架（demo_8、18、43）、酒瓶碰柜子（demo_11），窗口 1 里手掌碰柜子（demo_27、31，第 19~20 步）——都是源示教自己的动作。

**诊断**（重跑相关来源得到；机制是推测，未验证）
- 手指穿透 > 5 毫米全是手指压进**非目标物体**：#1 抓碗时右指压进旁边的奶酪（demo_0、32），#7 抓奶酪时左指压进碗（demo_14、17、18、19、30、36），
  都在 t_c 前后几步。源示教逐帧设状态时同一批只有 2.35~5.15 毫米，重放压得更深。推测：绝对模式的目标不像增量模式那样每步以当前位置为基准，
  受阻时误差累积、力更大。
- 失败：#2 的 5 个里 4 个（demo_12、19、28、35）在 t_c 之后 2~5 步偏离（末端差最大 17~24 毫米），手指没碰到酒瓶；
  #7 的 7 个轨迹偏差不大，其中 6 个奶酪最后比初始高 2.6~3.1 厘米（没落进碗里），demo_37 的奶酪没被抓起。
  #1 demo_34、#7 demo_21、23、29 第 0 步末端差就超过 5 毫米：推测是 reset 后第一个保持步被拉向控制器重建时的位置（见"EefTarget 第 1 步"的 1b）。

**待定**（P4 没有开始）：τ_pen 超过 5 毫米（#1、#7）与 #2 的接触规则自洽检查不通过，需要先决定穿透与接触规则怎么改（如穿透按接触对象分开、
接触规则只拒绝零偏移重放里没有的接触）；另外抓取稳定性阈值用最大值时 #1 几乎不约束、#7 在大 L 时有效来源很少。

**P2 的审阅（2026-12-19）**
- 终态成功 47/48、36/43、40/45；#7、#2 没达到 ≥ 90% 的预测，如实记录。
- τ_pen：6.48 / 8.32 / 4.13 毫米。**不批准统一上限**。实现细节：穿透统计包含落稳阶段（核对过：136 个来源的最大穿透都不在落稳阶段，没有改变最大值）。
- 接触自洽违规 0 / 1 / 11。**#2 的 11 条更正为 5 条重放失败（demo_12、19、28、33、35）+ 6 条成功**（上面的诊断漏了 demo_33）。
  6 条成功来源的首次违规：demo_8、18、43 在 W2 第 6、4、7 步手掌碰酒架；demo_11 在 W2 第 20 步酒瓶碰柜子；demo_27、31 在 W1 第 20、19 步手掌碰柜子。
  L = 15 时只有 3/40 违规（demo_8、18、43）。
- 接受的三个实现选择：手掌加两指合称夹爪；零偏移时跳过挪动有效性检查（P4 照常检查）；忽略机器人自身部件之间的接触。

**规则的修订**（阈值待 P2.5 之后冻结）
- 三层分开判断：任务成功、示教忠实度、物理质量。
- 接触：维持严格规则，不自动豁免零偏移重放里已有的接触；按实际窗口长度统计；P4 起把违规标记为"继承"或"新增"。
- 稳定性：撤销"取 P2 最大值"的方案，改为相对原始示教：D^gen(i, L) ≤ D^orig(i, L) + δ。
- 穿透：按五类分开——被抓物体、放置目标（目标谓词里的物体或设施）、其他物体、设施、桌面；落稳、正式重放、过渡窗口分开统计。
- 增量模式下非零偏移的生成方法暂不冻结。原因：a_src + Δo / s_p 只在理想的位置积分器下成立，OSC 的单步响应比例 α 远小于 1。

**OSC 响应**（LIBERO 的 OSC_POSE：k_p = 150，阻尼比 1，k_d = 2√k_p = 24.49，20 Hz 控制、500 Hz 仿真，s_p = 0.05 米；
robosuite 的 `controllers/config/osc_pose.json` 与 `osc.py` 核对过）
- 理想临界阻尼二阶系统：h = √k_p·T，r = e^(−h)（T = 0.05 秒：h = 0.6124，r = 0.5421）；
  α_steady = 1 − (1+h)r + h²r² / [1 − (1−h)r] ≈ 0.2655，从静止起步的第一步 α_first = 1 − (1+h)r ≈ 0.1260。
- Astra 在原始示教上的探索性测量（中位数，#1 / #7 / #2）：α_norm 0.239 / 0.247 / 0.226，α_∥ 0.237 / 0.245 / 0.218
  （条件由 Astra 定；P2.5 按第三节的条件另算一遍）。

### P2.5 零偏移重放的忠实度对照（设计与预测在开跑前写定）

设计：136 条候选来源，全部零偏移，四组，四组都开子步记录器：

| 组 | 控制方式 | 完全同步 | 保持落稳 |
|---|---|---|---|
| A | 原始增量动作（源示教的 7 维动作原样执行） | 否 | 10 步 |
| B | EefTarget 绝对目标（= 现有 P2） | 否 | 10 步 |
| C | 原始增量动作 | 是 | 10 步 |
| D | EefTarget 绝对目标 | 是 | 10 步 |

- 完全同步：只在生成路径里提供，默认关闭，评估的默认行为不变。顺序：恢复设施与源示教的初始状态 → 物体平移（这里为零）→
  controller.update(force=True) → reset_goal()（位置、朝向目标都同步到当前实际位姿）→ 保持 10 步 → 开始重放。
- B 组是重复性核对：逐来源的结局、步数、最大穿透要与现有 P2 相同。
- 忠实度：F_i^g = 1 ⇔ 终态谓词成立 ∧ D_p^g(i, 15) ≤ D_p^orig(i, 15) + 5 毫米 ∧ D_R^g(i, 15) ≤ D_R^orig(i, 15) + 5°
  （[t_lift, t_lift + 15)，20 Hz 策略步的状态；D^orig 从原始 HDF5 的状态在同一段帧上算；位置阈值另报 2、10 毫米）。
  B 组预期（Astra 已复算）：36 / 36 / 36 = 108/136；δ_p 取 2、10 毫米时分别为 104、112。
- 统计：主检验 C 对 D，按来源配对比较 F，双侧 McNemar 精确检验，α = 0.05，136 条合并；三条指令分别描述。A→C、B→D 只作诊断。
  合格线：每条指令 F ≥ 80%（#1 ≥ 39/48、#7 ≥ 35/43、#2 ≥ 36/45）。严重退化：合并检验占优的模式，在任一条指令上比另一种模式少 ≥ 5 条忠实来源。
- 分支（按优先级只判定、不执行）：1. 单条指令严重退化 → 停下诊断；2. 增量模式显著占优 → 讨论增量式生成与偏移反馈；
  3. 绝对模式显著占优，且三条指令都达到 80% → 保留绝对模式；4. 差异不显著，两组都达到 80% → 优先保留绝对模式；
  5. 差异不显著，只有一组达标 → 停下审阅，不把"不显著"解释为"等效"；6. 两组都不达标 → 继续诊断重放失真。

**预测（开跑前写定）**
- Claude：完全同步后第 0 步偏差 > 5 毫米的来源归零；增量模式更忠实，demo_23、demo_30 的严重滑移在增量模式下消失（约 60%）；
  同一时间分辨率下，增量模式的严重穿透更少；自由空间实测 α < 0.5（约 70%）。
- Astra：第 0 步偏差明显下降约 85%，> 5 毫米的来源归零约 60%；增量模式整体更忠实约 65%，达到显著约 40%；
  demo_23、demo_30 的严重滑移都消失约 45%；增量模式的严重穿透更少约 65%。

**P2.5 的结果**（`runs/demogen/p25/`：report.md、results.json（逐来源）、summary.md / summary.json（四组汇总）、group_*.json；
`scripts/demogen.py p25 --group A|B|C|D`（四组并行约 4 分钟）、`p25 --report`；实现在 `demogen/fidelity.py`，
完全同步是 `Replayer.setup(sync=True)`（只在生成路径里，默认关），记录器的接触法向力是 `substeps.forces`（默认关））

| 组 | 方式 | 成功 #1 / #7 / #2 | 忠实 F #1 / #7 / #2 | F 合计（δ_p 2 / 5 / 10 毫米） | 达标 | 第 0 步 > 5 毫米 | 严重穿透（500 / 20 Hz） |
|---|---|---|---|---|---|---|---|
| A | 原始增量动作，不同步 | 47 / 34 / 41 | 35 / 34 / 37 | 97 / 106 / 108 | 否 | 44 | 7 / 7 |
| B | EefTarget 绝对目标，不同步（= P2） | 47 / 36 / 40 | 36 / 36 / 36 | 104 / 108 / 112 | 否 | 43 | 8 / 7 |
| C | 原始增量动作，完全同步 | 48 / 34 / 40 | 36 / 34 / 38 | 102 / 108 / 110 | 否 | 15 | 8 / 7 |
| D | EefTarget 绝对目标，完全同步 | 47 / 37 / 40 | 37 / 37 / 36 | 105 / 110 / 115 | 否 | 15 | 8 / 7 |

- B 组的重复性核对：逐来源的终态谓词、步数、手指最大穿透与所在步、P2 窗口的违规数、末端差、L = 1~25 的 D_p / D_R 与 P2 136/136 逐位相同；
  B 组的 F 与预期（Astra 复算）完全相同：36 / 36 / 36 = 108，δ_p 2 / 10 毫米时 104 / 112。
- 主检验 C 对 D：C 108、D 110，不一致的来源只有 C 忠实 7、只有 D 忠实 9，McNemar p = 0.804（不显著）；逐条 #1 3 / 4、#7 0 / 3、#2 4 / 2。
  诊断：A 对 C p = 0.845（12 / 14），B 对 D p = 0.625（1 / 3）。占优的一方（点估计）D，没有严重退化。
- 合格线（#1 ≥ 39/48、#7 ≥ 35/43、#2 ≥ 36/45）：C、D 都不达标（#1 分别 36、37；C 的 #7 34）。**触发第六节的分支 6：两组都不达标 → 继续诊断重放失真。**
- 第 0 步偏差：> 5 毫米的来源 A 44、B 43 → C 15、D 15；中位 3.81 / 3.79 → 1.55 / 1.55 毫米。**完全同步之后剩下的偏差全部产生在保持期间**：
  同步前的实际位姿与源示教第 0 帧完全相同，同步后目标与实际完全相同；源示教第 0 帧带着关节速度（这 15 个来源 0.14~0.45 rad/s），
  "保持"每步把目标设成当前位置，手臂带着惯性滑出 5.4~14.6 毫米。第 0 步偏差与第 0 帧关节最大速度的相关系数 0.87。
- #1 demo_23、demo_30 的严重滑移在四组里都还在（[t_lift, t_lift + 15)，D_p 毫米 / D_R 度）：demo_23 原始 1.83 / 1.25，A 30.26 / 27.36、
  B 36.05 / 30.41、C 9.27 / 10.51、D 36.69 / 31.47；demo_30 原始 0.93 / 1.15，A 8.93 / 10.98、B 33.01 / 15.32、C 35.17 / 18.13、D 34.31 / 15.35。
- 穿透（五类）：正式重放里 > 5 毫米的全在"放置目标"（#7 的碗，6 个来源）和"其他物体"（#1 的奶酪，1~2 个），四组相近；落稳阶段、W1 里都是 0；
  W2 里只有被抓物体，最大 4.7 毫米。最大穿透那个子步（穿透 > 5 毫米的来源，中位）：实际位置误差 37~42 毫米、TCP 速度 110~120 毫米/秒、法向力约 16.5 牛。
  忠实的来源里放置目标 > 5 毫米：A 2、B 5、C 2、D 5；其他物体 1~2。
- 严格接触违规（虚拟窗口 L = 21，全部来源）：A 9、B 12、C 12、D 12，几乎都在 #2（手掌碰酒架 4 个，酒瓶碰桌面 = 重放失败，手掌碰柜子，酒瓶碰碗）。
- 设置目标那一刻的 E_∞：四组最大 46.9~48.9 毫米，**没有一步超过 50 毫米**——这些绝对目标都能用同一时刻的合法单步增量表达。
- α（增量模式自由空间，中位）：原始示教 α_norm 0.237 / 0.245 / 0.222、α_∥ 0.233 / 0.243 / 0.212（#1 / #7 / #2，步数 932 / 1013 / 446）；
  A、C 组重放与原始示教相差 ≤ 0.001。理论 α_steady ≈ 0.2655；Astra 的 0.239 / 0.247 / 0.226、0.237 / 0.245 / 0.218 与这里相近（条件不同）。

**预测对照**
- Claude："完全同步后第 0 步偏差 > 5 毫米的来源归零"——不成立（15 个，原因是第 0 帧的关节速度）；"增量模式更忠实"——不成立（C 108 对 D 110）；
  "demo_23、demo_30 的严重滑移在增量模式下消失"——不成立；"同一分辨率下增量模式的严重穿透更少"——不成立（C 8 对 D 8，20 Hz 7 对 7）；
  "自由空间 α < 0.5"——成立（0.21~0.25）。
- Astra："第 0 步偏差明显下降"——成立（中位 3.8 → 1.55 毫米，> 5 毫米 44 → 15）；"> 5 毫米的来源归零"——不成立；"增量模式整体更忠实""达到显著"——不成立；
  "demo_23、demo_30 的严重滑移都消失"——不成立；"增量模式的严重穿透更少"——不成立。

**P2.5 的补充审阅（2026-12-20）**
- F 的分解（终态失败 / 成功但漂移超限）：#1 主要是抓取漂移（C 0 / 12，D 1 / 10），#7 主要是终态失败（C 9 / 0，D 6 / 0），#2 两者都有（C 5 / 2，D 5 / 4）。
- D 组 #1 里成功但漂移超限的 10 条来源，有 8 条在首次闭合时末端偏差 < 0.2 毫米。
- 原始示教第 0 帧的仿真时间都是 0.25 秒，对应 LIBERO `scripts/create_dataset.py` 的 cap_index = 5（前 5 步因力传感器不稳定不记录）；
  现在的流程等于在人类动作进行中插入了额外的保持。
- 初始化的敏感性因模式而异：#1 上 A→C 有 15/48 条来源的 F 翻转，B→D 只有 1/48，净变化都是 +1。
  同一条来源在不同组合下的漂移（D_p，毫米）：demo_23 原始 1.83，A 30.26 / B 36.05 / C 9.27 / D 36.69；demo_30 原始 0.93，A 8.93 / B 33.01 / C 35.17 / D 34.31。
  机制假设（未验证）：绝对目标会把末端拉回源路径，原始增量动作会保留初始状态差异；绝对目标的纠偏不能保证接触建立后的抓取稳定。
- 更正：#7 demo_19 在 A 组同时有被抓物体（奶酪）5.10 毫米、放置目标（碗）8.01 毫米的穿透。
  "> 5 毫米都在放置目标或其他物体上"这句话只对"每个来源的最大穿透"成立；严重穿透的来源总数不变。

**出口的判据**
- 出口 A：同一个可用于正式生成的统一配置，三条指令同时达到 80% 合格线（#1 ≥ 39/48、#7 ≥ 35/43、#2 ≥ 36/45）。
  不能从不同配置中各取一条指令的最好结果拼起来。满足后，用这个配置重跑零偏移，再按原合格线进入 P4。
- 出口 B：以下五条同时满足，才允许进入采用替代验收的有限规模 P4：
  (a) P2.6-A、B、C、H1、H2 都已完成，无法取得的版本信息明确标为未知；
  (b) 每个有证据提示异常的隐藏状态或初始化因素，都做过单因素对照；
  (c) 已确认有效、且物理上合理的修复纳入候选配置，必要时验证几项兼容修复的组合效果；
  (d) 最终仍然没有一个统一配置能让三条指令同时达到 80% 合格线；
  (e) 没有尚未处理、且已有明确证据支持的实现错误。
  结论只写到"在当前诊断范围内仍存在未消除的重放失真"，不声称失真在物理上不可修复。
- 单因素对照报告 McNemar、配对的改善数与退化数、各指令的效果量；做确认性结论时按已有规则用 Holm 校正。
  显著性不单独决定"有没有可修复的问题"：有效的修复即使不显著，也保留下来继续查。
- 出口 B 的替代验收：
  - 单条生成示教的忠实度仍用 5 毫米 / 5°，不放宽；物理质量与接触规则独立检查。
  - 来源覆盖 C_src,k = 被覆盖的候选来源数 / N_k，被覆盖 = 至少 1 条生成示教通过全部筛选；N_k 固定为 P3 的候选来源数，生成失败后不缩小。
    要求 #1 ≥ 39/48、#7 ≥ 35/43、#2 ≥ 36/45。
  - 有效来源数 N_eff,src = (Σ W_i)² / Σ W_i²，W_i 是来源 i 被接受的生成示教的有效训练窗口数（长度 T 的示教有 T − 7 个窗口，
    与 window_indices 的 drop = T − Ta − To + 1 = 7 一致）。要求 ≥ 0.8 × 理想值（理想值按每条候选来源等量生成计算，不舍入）：
    #1 38.11、#7 33.64、#2 35.35（理想值 47.63 / 42.05 / 44.19，按候选来源的实际长度复算过）。只衡量来源权重的集中程度，不是统计检验的样本量。
  - 来源覆盖与空间覆盖分开报告。P4 只能预估覆盖，验收以 G1 为准。
- S_any ≥ 20% 只是敏感性警戒线：触发进一步的接触动力学检查与来源偏差检查，不单独构成启用出口 B 的条件。

### P2.6 零偏移重放失真的定位（这次做 A、B、H1、H2 和隐藏状态记录；C 等审阅后再定）

- P2.6-A 取消额外保持：E = 原始增量动作 + 完全同步 + 0 步保持；F = EefTarget 绝对目标 + 完全同步 + 0 步保持。直接从原始扁平状态开始
  （保留原始的 qpos、qvel），同步之后立即重放；先按现有的初始化实现运行，隐藏状态只记录不修。指标与 P2.5 相同，C→E、D→F 按来源配对。
- P2.6-B 定位第一次分叉：#1 中在 A~F 任一组"成功但漂移超限"的来源（含 demo_23、demo_30）+ 5 条在所有组都忠实的对照来源；
  六组同一来源的轨迹放在一起比，找出开始分成不同漂移结局的步；#7 终态失败的分类。
- H1 版本与模型参数（只读）；H2 微扰敏感性（F 组为基准，每条来源 5 次 0.1 毫米的物体水平微扰，680 次重放，只作诊断）。

**预测（开跑前写定）**
- Claude：
  - E、F 第 0 步偏差接近数值精度，约 95%；
  - 取消保持后，至少一组的 F 合计提高，约 50%；
  - demo_23、demo_30 至少一条仍明显滑移，约 80%；
  - #1 的分叉集中在"手指接触建立 → 实际抬升"之间，约 60%；
  - #1 的 S_any ≥ 20%，约 60%；三条合并的 S_any ≥ 20%，约 55%；
  - F̄_pert 与未扰动 F 相差 ±3 个百分点以内（三条合并为主要预测，逐条另报），约 65%；
  - "版本与原始数据不一致"改记为无法验证（原始文件只有 libero-v1 标签）。
- Astra：
  - E、F 第 0 步偏差接近数值精度，约 95%；
  - 取消保持后至少一组 F 提高，约 65%；取消保持后两组都达标，约 25%；
  - demo_23、demo_30 至少一条仍明显滑移，约 80%；
  - #1 的分叉集中在"手指接触建立 → 实际抬升"之间，约 65%；
  - #1 的 S_any ≥ 20%，约 65%；三条合并的 S_any ≥ 20%，约 40%；
  - #1 抓取漂移对微扰的敏感性高于 #7，约 75%。

**P2.6 的结果**（`runs/demogen/p26/`：report.md、results.json、group_A~F.json（逐来源，含隐藏状态的快照）、traces/<组>/（逐步与逐子步轨迹）、
ef_summary.md、divergence_B.md、h1_table.md / h1_params.json、h2_summary.md / h2_part*.json；`scripts/demogen.py p26 --group A~F | --h1 | --h2 --part k --nparts n | --report`）
- 实现：`run_group(..., trace=True)` 打开记录器的 detail（两指关节、物体自由关节速度、ctrl、求解器迭代、手指与物体接触的相对滑动速度）、
  probe（隐藏状态的快照）与 forces；这些都只读。**A~D 组在这些记录打开时重跑，P2.5 记录的全部字段 136/136 逐位相同**。

| 组 | 方式 | 成功 #1 / #7 / #2 | F #1 / #7 / #2 | F 合计（δ_p 2 / 5 / 10） | 终态失败 / 成功但漂移超限（#1、#7、#2） | 达标 | 第 0 步 > 5 毫米 |
|---|---|---|---|---|---|---|---|
| C | 增量，同步，保持 10 步 | 48 / 34 / 40 | 36 / 34 / 38 | 102 / 108 / 110 | 0/12、9/0、5/2 | 否 | 15 |
| D | 绝对，同步，保持 10 步 | 47 / 37 / 40 | 37 / 37 / 36 | 105 / 110 / 115 | 1/10、6/0、5/4 | 否 | 15 |
| E | 增量，同步，不保持 | 48 / 35 / 41 | 36 / 35 / 37 | 103 / 108 / 111 | 0/12、8/0、4/4 | 否（#1） | 0 |
| F | 绝对，同步，不保持 | 47 / 37 / 38 | 36 / 37 / 33 | 100 / 106 / 109 | 1/11、6/0、7/5 | 否（#1、#2） | 0 |

- 取消额外保持：第 0 步偏差降到 6e-5 毫米（E、F 最大 5.95e-5 毫米），但忠实度没有提高。C→E 改善 5、退化 5（McNemar p = 1）；
  D→F 改善 0、退化 4（p = 0.125；#1 demo_6，#2 demo_17、33、48）；E 对 F 4 / 6（p = 0.754）。
- **隐藏状态（E、F；只记录，不修）**：
  - 夹爪的 current_action：环境重建后是 0，注入扁平状态、forward、同步都不改它；**所以不保持时，第一步的夹爪控制量是 0.020~0.025**
    （第 0 / 24 个子步的中位，全开是 0.04），约 4 步（100 个子步）后才到全开。手指确实先往里合：E 组左指关节位置（中位）第 0 步 34.1 毫米
    （源示教第 0 帧的开度），第 2 步合到 29.4 毫米，第 7 步回到 37.8 毫米；C 组（保持 10 步）第 0 步已是 38.8 毫米。
    原始示教的第 0 帧是开始后第 5 步（125 个子步），那时的 current_action 没有记录；第 0 帧手指只开到 34 毫米、还在张开，无法据此推断它的值。
    P2.5 的 10 步保持（夹爪张开命令）让它饱和。
  - qacc_warmstart：环境重建后、注入后、第一次 forward 后、同步后都是 0（原始录制时第 0 帧的值未知）；首次闭合前中位 2.5，两指首次同时接触时中位 193（E）/ 265（F）。
    求解器迭代（岛 0）：自由运动时中位 1，两指接触时中位 6。两指同时接触的快照在 132/136 个来源里出现。
  - OSC 的 initial_joint：所有来源只有一种取值（环境配置的初始构型）；同步后的目标朝向由 reset_goal 设成刚读到的实际朝向。
- 绝对目标相对当时朝向的旋转增量（B、D，各 14,179 步，按 0.5 弧度折算）：最大分量 0.389 / 0.383，**没有一步超出增量模式的表达范围**，零旋转增量 0 步。
- **P2.6-B 第一次分叉（#1）**：在 A~F 任一组成功但漂移超限的 20 条来源 + 5 条对照（demo_17、18、22、3、36）。
  比较量：物体位置 / 朝向、物体在 TCP 系下的位姿（两边都有手指接触之后才比）、物体角速度、两指接触状态（阈值 2 毫米 / 2° / 0.5 rad/s）。
  - 分叉都在 t_c 附近（相对 t_c 第 −4~+18 步；组间 −4~+7，与原始示教 2~18）；最先出现差异的量多是物体角速度、物体朝向、接触状态与相对位姿。
  - 落在"手指接触建立 → 实际抬升"之间（[F 组第一次手指接触 − 1 步, F 组实际离桌]）的：11/20。
  - demo_23、demo_30 在六组里都漂移（结局相同），F 组与原始示教在第 18、9 步分开；demo_5、demo_39 也是六组都漂移。
  - 按重放自身的离桌时刻对齐的 D_p 与按源 t_lift 对齐的几乎相同（如 demo_30 33.5 / 36.7 毫米）：漂移不是阶段错位造成的。
- **#7 终态失败的分类**（C、D、E、F）：没有"没抓起"，也没有"搬运中掉落"；全部发生在释放之后——放到碗外 C 4、D 1、E 4、F 3，
  进碗后又掉出 C 5、D 5、E 4、F 3（demo_4、29、42 在四组里都是进碗后又掉出）。
- **H1**：录制时的 robosuite / MuJoCo 版本未知（原始文件只有 tag = libero-v1，env_args 里没有版本字段）；third_party LIBERO 的 requirements.txt
  只写了 robosuite==1.4.0（间接证据），robosuite 1.4.0 声明 mujoco ≥ 2.3.0；当前 robosuite 1.4.0、MuJoCo 3.8.1。
  仿真选项：timestep 0.002、cone = elliptic、impratio 20 来自 XML；solver（Newton）、iterations 100、tolerance 1e-8、noslip_iterations 0、
  integrator（Euler）是 MuJoCo 的默认值。物体很轻（碗 5.6 克、奶酪 6.2 克、酒瓶 15.4 克、盘子 11.5 克），solref (0.001, 1)、solimp (0.998, 0.998, 0.001)
  来自 XML，condim 是默认的 3；指垫 friction 2.0、solref (0.01, 0.5)；手指关节 damping 100、armature 1、frictionloss 1；
  夹爪执行器 kp 1000、forcerange ±20 牛。完整的表（逐个几何体，XML / 默认的来源）在 h1_params.json。
- **H2 微扰**（F 组为基准，被操作物体水平挪 0.1 毫米，每条来源 5 次，680 次重放；初始接触关系被改变的 3 次）：

  | 范围 | N | 未扰动 F | F̄_pert | S_any | S_flip | 忠实→不忠实 / 不忠实→忠实 | 终态翻转 / 稳定性翻转 | R_p 中位（毫米） |
  |---|---|---|---|---|---|---|---|---|
  | #1 | 48 | 75.0% | 75.0% | 10.4% | 2.5% | 3 / 3 | 0 / 6 | 0.29 |
  | #7 | 43 | 86.0% | 86.0% | 0.0% | 0.0% | 0 / 0 | 0 / 0 | 0.06 |
  | #2 | 45 | 73.3% | 79.1% | 13.3% | 6.7% | 1 / 14 | 8 / 7 | 0.26 |
  | 合并 | 136 | 77.9% | 79.9% | 8.1% | 3.1% | 4 / 17 | 8 / 13 | 0.20 |

  R_p 或 M_p > 10 毫米：#1 demo_6（11.7 毫米 / 14.7°）、demo_30（12.9 毫米 / 3.3°）。#2 在 F 组的结局对微扰较敏感：14 次不忠实→忠实，其中 8 次是终态翻转。

**P2.6 的预测对照**
- Claude："E、F 第 0 步偏差接近数值精度"——成立（6e-5 毫米）；"取消保持后至少一组 F 合计提高"——不成立（C 108 → E 108，D 110 → F 106）；
  "demo_23、demo_30 至少一条仍明显滑移"——成立（两条在六组里都漂移）；"#1 的分叉集中在手指接触建立 → 实际抬升之间"——11/20，部分成立；
  "#1 的 S_any ≥ 20%"——不成立（10.4%）；"三条合并的 S_any ≥ 20%"——不成立（8.1%）；
  "F̄_pert 与未扰动 F 相差 ±3 个百分点以内（合并）"——成立（+1.9）；逐条 #1 0、#7 0、#2 +5.8；"版本无法验证"——成立（记为未知）。
- Astra："E、F 第 0 步偏差接近数值精度"——成立；"取消保持后至少一组 F 提高"——不成立；"两组都达标"——不成立；"demo_23、demo_30 至少一条仍明显滑移"——成立；
  "#1 的分叉在手指接触建立 → 实际抬升之间"——11/20；"#1 的 S_any ≥ 20%""合并的 S_any ≥ 20%"——不成立；
  "#1 抓取漂移对微扰的敏感性高于 #7"——成立（稳定性翻转 6 对 0，R_p 中位 0.29 对 0.06 毫米）。

**出口 A / B 目前满足到哪一步**
- 出口 A：不满足——A~F 六种配置都没有三条指令同时达标（E 差 #1：36 < 39；F 差 #1、#2）。
- 出口 B：(a) P2.6-A、B、H1、H2 已完成，C（从中间状态重新出发）没做 → 不满足；(b) 已做过单因素对照的：完全同步（A→C、B→D）、额外保持（C→E、D→F）；
  有证据提示异常、还没做单因素对照的：夹爪的 current_action（不保持时从 0 开始）、qacc_warmstart（注入后为 0）→ 不满足；
  (c) 还没有确认有效的修复；(d) 目前测过的配置都不达标；(e) 待 C 与上面两项单因素对照之后再判断。

### P2.6 第二轮：动力学诊断（2026-12-20；第 0~4 步，做完第 4 步或第 3 步判定跳过时停下；P2.6-C 等审阅后再定）

**Astra 的只读核对**（第 0 步独立复核）
- LIBERO 的 create_dataset.py：保存的 states、actions 来自原始采集；obs 是制作数据时重放动作得到的。状态一致的断言已被注释掉，
  dones / rewards 由脚本构造，没有在这一阶段筛掉重放失败的示教。
- 原始文件里机器人 7 个关节加夹爪 2 个关节满足 q_obs(t) = q_states(t+1)：#1 / #7 / #2 共 15,674 帧逐元素完全相同（最大误差 0）。
  说明制作数据时，从原始第 0 帧重放动作能逐位复现机器人关节；但 obs 里没有物体状态。
- 求解器：A~F 六组共 2,126,850 个正式重放子步，迭代次数中位数 5、最大 33，没有一次达到上限 100；已保存的快照都满足 Newton 的提前终止条件。
  热启动的全量对照暂缓（局限：没有保存逐子步、逐约束岛的完整收敛量）。
- 碰撞：MuJoCo 3.2.3 引入原生凸体碰撞检测（nativeccd），3.3.0 起默认开启。当前模型中，碗是 40 个 Box，奶酪 1 个 Box，酒瓶 21 个 Box，
  指垫是 Box，手指主体和手掌是 Mesh；3.8.1 的分派：Box×Box → mjc_BoxBox，Box×Mesh、Mesh×Mesh → mjc_Convex
  （关闭 nativeccd 不影响指垫与物体之间的 Box×Box 接触）。
- 结论的适用范围：在已测试的初始化条件和 0.1 毫米水平位置扰动下，重放失真有明显的来源相关性和较高的局部重复性；动力学版本差异是优先验证的候选解释。
  三种绝对控制初始化（B / D / F）下，#1 有 47/48 条来源的忠实度结局一致。

**训练集重建**（独立分支，只记录，不执行）：Original（全部原始示教）/ Filtered（只保留能在当前版本忠实重放的来源，仍用原始状态与动作）/
Replayed（同一批来源，用当前版本重放得到的状态）。"开环不能忠实重放"不能直接推出"损害行为克隆"。

**第二轮的步骤**：第 0 步只读复核；第 1 步夹爪累积量的单因素对照（F 对 F+G，E 对 E+G；G = 注入状态时把夹爪的 current_action 设为张开饱和值）；
第 2 步 3.8.1 的单步检验与误差底（分辨力判据：接触并集帧上被操作物体位置、机械臂关节位置误差的中位数都满足 B_{v₀} ≤ 0.1·E_{v₀}）；
第 3 步两个候选设置（v₁ = 3.8.1 关闭 nativeccd，v₂ = MuJoCo 2.3.7）的单步检验，进入第 4 步的条件见任务原文
（B_v ≤ 0.1·E_{v₀}；接触并集帧上物体位置与关节位置误差的中位数 E_v ≤ 0.5·E_{v₀}；至少 2 条指令同时满足）；
第 4 步达标候选的全程重放（D、F、E）。

**预测（开跑前写定）**
- Claude：
  - F 组恢复夹爪累积量后，F 合计变化 ≤ 2，约 70%；
  - 关闭 nativeccd 后 D 的变化 ≤ 3，约 60%；
  - E 组自身复现的误差底比原始示教小 10 倍以上，约 80%；
  - 某个候选设置的接触帧误差至少降两个数量级，约 50%；
  - 改善集中在接触阶段而非自由空间，约 70%；
  - 关闭 nativeccd 对 Mesh 接触的影响大于 Box 指垫，约 80%；
  - 旧版 E 比当前 E 更忠实，约 60%；旧版 D 三条同时达到 80%，约 40%；
  - 版本差异在接触建立步上比持续接触步更明显，约 60%。
- Astra：
  - F 组恢复夹爪后 F 合计变化 ≤ 2，约 70%；
  - 关闭 nativeccd 后 D 的变化 ≤ 3，约 65%；
  - 当前版本 E 组自身误差明显小于原始示教误差，约 85%；
  - 某个旧版本的接触步误差至少降两个数量级，约 45%；
  - 旧版本对接触阶段的改善大于自由空间，约 70%；
  - 关闭 nativeccd 对 Mesh 接触的影响大于 Box 指垫，约 85%；
  - 旧版 E 比当前 E 更忠实，约 65%；旧版 D 三条同时达到 80%，约 40%；
  - 版本差异在接触建立步上比持续接触步更明显，约 65%；
  - 从原始离桌状态重新出发，demo_23、30 至少一条明显改善，约 70%（留给 C 验证）。

**P2.6 第二轮的结果**（`runs/demogen/p26b/`：report.md、results.json；v0/（EG、FG 两组与 3.8.1 的单步检验）、nativeccd_off/、mj237/
（各自的 E 组全程重放与单步检验）、freeze_mj237.txt、freeze_diff_packages.txt。代码：`demogen/onestep.py`（单步检验的恢复函数、有效步、误差分量）、
`Replayer(sim_opts=...)`、`setup(gripper_open=True)`；`scripts/demogen.py p26b --group EG|FG|E [--sim nativeccd_off]`、
`--onestep orig|self:<轨迹目录> --part k --nparts n`、`--report`。旧版环境 `cerebel_mj237`（按锁文件新建，只换 mujoco==2.3.7）保留，cerebel 环境没动）

- **第 0 步**：Astra 的核对全部独立复核相同——create_dataset.py 的流程（重放从原始第 0 帧开始、断言注释掉、只警告、不筛示教）；
  q_obs(t) = q_states(t+1) 在 #1 / #7 / #2 全部 150 条示教上 15,674/15,674 帧逐元素相同；原始数据与 E 组轨迹都是 float64；
  A~F 2,126,850 个子步迭代中位 5、最大 33；1,624 个快照都满足提前终止；#1 在 B / D / F 的结局一致 47/48；
  3.8.1 的 mjDSBL_NATIVECCD 存在、默认开启；几何类型如上。碰撞分派实测：关闭 nativeccd 时 Box×Box 接触完全不变、Box×Mesh 都变。
  "3.2.3 引入、3.3.0 起默认开启"是版本历史，没有独立核对。
- **第 1 步：夹爪累积量**（G：同步后 current_action = (1, −1)）：

  | 组 | 成功 #1 / #7 / #2 | F #1 / #7 / #2 | F 合计 | 达标 |
  |---|---|---|---|---|
  | E | 48 / 35 / 41 | 36 / 35 / 37 | 108 | 否 |
  | E+G | 48 / 35 / 41 | 38 / 35 / 37 | 110 | 否（#1 差 1） |
  | F | 47 / 37 / 38 | 36 / 37 / 33 | 106 | 否 |
  | F+G | 47 / 37 / 38 | 36 / 37 / 34 | 107 | 否 |

  F → F+G 改善 1、退化 0（#2 demo_48，稳定性；McNemar p = 1）；E → E+G 改善 2、退化 0（#1 demo_0、demo_40，都是稳定性；p = 0.5）；终态都没变。
  前 10 步夹爪开度与原始示教的误差：E、F 中位 5.52 毫米、最大 16.19 毫米 → E+G、F+G 中位 0.000、最大 0.001 / 0.003 毫米。
  G 消掉了夹爪的初始失真，但对忠实度只有 +1~+2。
- **第 2 步：3.8.1 的单步检验**：有效步 4,451 / 4,069 / 4,411 = 12,931，与预期相同。误差（中位）：
  - 自由空间（5,089 步）：机械臂关节 7.1e-10 rad（几乎逐位复现），被操作物体位置 0.0136 毫米；
  - 接触并集（8,722 步）：机械臂关节 1.55e-5 rad（P95 9.8e-4），物体位置 0.150 毫米（P95 1.27、最大 15.9），物体朝向 0.079°，夹爪开度 0.104 毫米；
  - 自身对照（E 组轨迹）B_v0：接触并集上物体 2.8e-14 毫米、关节 0 rad——**分辨力判据满足**（B_v0 ≤ 0.1·E_v0，差十几个数量级）。
  - 几何体：接触并集帧里 74.3% 有指垫（Box）–物体接触、54.3% 有手指主体（Mesh）–物体接触；每子步平均法向力 指垫 14.45 牛、手指主体 0.97 牛；
    首次接触（相对 t_c，中位）指垫第 7 步、手指主体第 6 步。
- **第 3 步：候选设置**（接触并集帧，中位；v₀ 物体 0.150 毫米、关节 1.55e-5 rad）：

  | 候选 | B_v（物体 / 关节） | E_v 物体位置 | E_v 关节位置 | 逐条同时满足 (2)(3) | 进入第 4 步 |
  |---|---|---|---|---|---|
  | v₁ 3.8.1 关闭 nativeccd | 2.9e-14 毫米 / 0 | 0.144 毫米（−4%） | 1.54e-5 rad | 0 条 | 否 |
  | v₂ MuJoCo 2.3.7 | 7.1e-14 毫米 / 0 | 0.100 毫米（−33%） | 1.55e-5 rad | 0 条（#7 物体 −58%，但关节不变） | 否 |

  **两个候选都不达标 → 跳过第 4 步。结论：本轮测试的候选没有达到预设的改善幅度，H1 尚未得到充分支持。**
  - 按阶段（物体位置相对 v₀）：v₂ 自由空间 −99.8%（0.0136 → 3.2e-5 毫米，桌面上静止物体的误差几乎消失）、指垫 −33%、手指主体 −36%、手掌 +0.2%、
    接触建立步 −22%、已有接触步 −31%；v₁ 各阶段都在 0~−4%。
  - **接触中的机械臂关节误差在三个版本里几乎相同**（接触并集 1.55e-5 / 1.54e-5 / 1.55e-5 rad；指垫、手指主体、已有接触步各组完全相同，
    只有接触建立步略有差别 5.5e-6 / 4.7e-6 / 4.6e-6），自由空间只有 7e-10：这部分与碰撞检测、MuJoCo 版本基本无关；
    推测来自没有恢复的隐藏状态（如 qacc_warmstart），未验证。
  - 候选设置下 E 组配置的全程重放（为误差底跑的，只作描述）：关闭 nativeccd F 38 / 34 / 42 = 114，MuJoCo 2.3.7 35 / 34 / 42 = 111（3.8.1 是 108），都不达标。
  - 记录器的兼容（2.3.7 用 solver_iter，没有 nisland）：3.8.1 里 golden 逐步相同、绝对模式短运行（3 回合 732 步）开关记录器逐步相同、
    detail / probe 不改变轨迹的测试通过。

**第二轮的预测对照**
- Claude："F 组恢复夹爪累积量后 F 合计变化 ≤ 2"——成立（+1）；"关闭 nativeccd 后 D 的变化 ≤ 3"——未检验（第 4 步跳过）；
  "E 组自身复现的误差底比原始示教小 10 倍以上"——成立（约 1e-14 对 0.15 毫米）；"某个候选的接触帧误差至少降两个数量级"——不成立（v₂ −33%）；
  "改善集中在接触阶段而非自由空间"——不成立（v₂ 自由空间 −99.8%、接触 −33%）；
  "关闭 nativeccd 对 Mesh 接触的影响大于 Box 指垫"——方向成立，幅度都很小（−1.8% 对 −1.5%；手掌 −4.3%）；
  "旧版 E 比当前 E 更忠实"——数值上成立（2.3.7 的 E 111 对 108，未检验显著性）；"旧版 D 三条同时达到 80%"——未检验；
  "版本差异在接触建立步上比持续接触步更明显"——不成立（−22% 对 −31%）。
- Astra："F+G 变化 ≤ 2"——成立；"关闭 nativeccd 后 D 的变化 ≤ 3"——未检验；"当前版本 E 组自身误差明显小于原始示教误差"——成立；
  "某个旧版本的接触步误差至少降两个数量级"——不成立；"旧版本对接触阶段的改善大于自由空间"——不成立；"关闭 nativeccd 对 Mesh 的影响大于 Box"——方向成立、幅度很小；
  "旧版 E 比当前 E 更忠实"——数值上成立（111 对 108）；"旧版 D 三条同时达到 80%"——未检验；"版本差异在接触建立步上更明显"——不成立；
  "从原始离桌状态重新出发，demo_23、30 至少一条明显改善"——留给 C，未检验。

**出口 A / B 目前满足到哪一步**
- 出口 A：不满足。测过的统一配置里没有三条同时达标的；最接近的是 E+G（#1 38/48，差 1）和关闭 nativeccd 的 E（#1 38、#7 34，各差 1）。
- 出口 B：(a) C 还没做 → 不满足；(b) 夹爪累积量已做单因素对照（第 1 步），qacc_warmstart 还没有 → 不满足；
  (c) G 物理上合理、消除了夹爪的初始失真，可以纳入候选配置，但对忠实度的作用小；版本候选没有达到预设幅度；(d) 目前仍没有统一配置达标；
  (e) 目前没有已有明确证据支持、尚未处理的实现错误。

### P2.6 最后一轮：截段重放、热启动、D+G（2026-12-20；第 1~4 步，做完停下汇报；不启动 P4、不冻结筛选阈值、不加其他实验变量）

**1. 对第二轮解读的更正**（开跑前写定；数字都对代码与已有记录核对过）
- 单步检验里 qacc_warmstart 没有被清零：`onestep.py` 不恢复它，沿用上一次调用结束时的值；每条来源 reset 一次之后按 t 递增调用（核对过代码）。
  所以自身复现继承的是接近真实历史的热启动，"热启动没有影响"并没有被检验过，改在本轮做单因素对照。
- 静置接触的指纹（**事后**复算，条件更严）：首次闭合之前、机械臂没有接触（单步检验的"(1) 机械臂自由空间"）、被操作物体线速度 < 1 毫米/秒、
  角速度 < 0.01 rad/s、高度变化 < 1 毫米，共 4,016 帧。物体位置单步误差中位数：3.8.1 为 0.013614839 毫米，关闭 nativeccd 相同，
  2.3.7 为 0.000032382 毫米（下降 99.76%）。
  - 核对：三个中位数逐位复现。任务原文的条件里没写"机械臂没有接触"，加上它才是 4,016 帧；不加是 4,200 帧，三个中位数到小数点后 9 位都不变。
    高度变化按相对第 0 帧或相对下一帧算，结果相同。
  - 结论只写到"2.3.7 在静置接触上的动力学显著更接近原始数据"；录制版本仍未知，模型参数等其他差异也可能产生这种指纹。
- 接触并集帧（8,722 帧）的关节误差中位数，三种设置分别是 15.456 / 15.449 / 15.451 μrad。中位数几乎相同，逐帧仍有差异：
  与 3.8.1 不同的帧，关闭 nativeccd 6,656 帧，2.3.7 8,702 帧。

**2. 决定**
- 停止搜索 MuJoCo 版本，不采用关闭 nativeccd 或 2.3.7 来生成。生成所用的物理必须与训练、评估一致：现有基线都在 3.8.1 默认设置上，
  而且 hf-libero 0.1.5 声明需要 `mujoco<3.9.0,>=3.0.0`（核对过包的元数据）。
- E 配置在候选设置下全程重放的结果（关闭 nativeccd 114、2.3.7 111，3.8.1 为 108）只作描述性记录，留给以后的"物理对齐"分支。
  这些差别主要来自 #2：两个候选都是 37 → 42；#1 为 +2 / −1，#7 为 −1 / −1。
- G（注入状态时把夹爪的 current_action 设为张开饱和值）纳入正式配置。

**3. 出口判据的修订**（发生在 D+G 运行之前；P2.6 之前的原始零偏移结果全部保留）
- 出口 A = 某个可用于正式生成的统一配置，同时满足：
  - (i) 零偏移的 80% 合格线：#1 ≥ 39/48、#7 ≥ 35/43、#2 ≥ 36/45；
  - (ii) 来源稳健性：N_stable,k = Σ_i F_i⁽⁰⁾·1(Σ_{j=1..5} F_i⁽ʲ⁾ ≥ 3) ≥ 39 / 35 / 36。
  - F_i⁽⁰⁾ 是来源 i 未扰动时的忠实度，F_i⁽ʲ⁾ 是第 j 次微扰后的忠实度。F̄_pert 和"五次全部忠实"的来源数一并报告。
    五个方向有几何关联，这只是工程稳健性检查，不作为独立抽样的统计推断。
- 稳健性测量的有效性：δp_eff = 落稳后，微扰组与未扰动组被操作物体水平位置之差。按指令分别算中位数，任意一条 < 0.05 毫米，
  就记为"稳健性测量有效性不足"，不据此判定出口 A 或 B，停下。
- 出口 B 的 (d) 修订为：最终没有一个可用于正式生成的统一配置，同时满足零偏移合格线和来源稳健性条件。(a)(b)(c)(e) 不变。

**4. 步骤与实现**（括号里是实现时定下的、任务原文没写的细节）
- **第 1 步：P2.6-C 截段重放**（3.8.1 默认设置，EefTarget 绝对目标，不保持；`scripts/demogen.py p26c --seg`）
  - 起点：从原始 HDF5 的状态 s_t 出发（`Replayer.setup_mid`）：
    1. reset 到 s_t：按 model_file 恢复设施，设扁平状态，forward；
    2. 控制器 update(force=True)（不做 reset_goal：绝对模式每步的 set_goal 会覆盖目标）；
    3. 夹爪 current_action 由命令历史积分，与 `onestep.gripper_accumulate` 同一个函数（起点 < 8 的没有：#1 的 t_c − 5 最小 28，#2 最小 22，不需要标注）；
    4. qacc_warmstart 明确设为 0。
  - 然后执行 EefTarget 标签的第 t…T−1 步（命令的夹爪维逐位等于原始动作的夹爪维，运行时断言）。重放第 j 步对应源帧 t + j。
  - 指标：D_p、D_R 在源帧 [t_lift, t_lift + 15) 上算，D^orig 与以前相同；终态谓词；F。
  - 起点与来源：
    - #1：P2.6-B 的 20 条漂移来源和 5 条对照（demo_17、18、22、3、36），起点 t_c − 5、t_c、t_lift，共 75 次；
    - #2：demo_12、19、28、35，起点同上，共 12 次；
    - #7：demo_4、29、42，起点 t_r − 5。
  - #7 只评价释放过程和终态，不算完整的忠实度：释放 t_r 在离桌后第 26、28、32 步，起点 t_r − 5 在离桌后第 21、23、27 步，都超出 15 步的漂移窗口。
    （核对：任务原文写的"离桌后释放分别在第 21、23、27 步"是起点 t_r − 5 的步数，判读不变。）
    释放过程沿用 P2.6 #7 终态失败的分类：
    - 搬运中掉落：起点到 t_r 之间，物体在 TCP 系下移动 > 3 厘米；
    - 进碗后又掉出：t_r 之后谓词成立过；
    - 放到碗外：其余失败。
  - 核对来源清单（运行时断言，已对记录核对过）：
    - P2.6-B 的 20 条漂移来源 = FG 下仍漂移的 11 条（demo_5、6、23、29、30、31、38、39、40、41、47，FG 下都是终态成功、稳定性超限）
      + FG 下已经忠实的 9 条（demo_0、8、15、24、26、27、37、44、48）；
    - 5 条对照在 FG 下都忠实。
  - 分层报告（#1，按 FG 的结局）：
    - FG 下仍漂移的 11 条：各起点的恢复率；
    - FG 下已经忠实的 9 条：各起点的退化率；
    - 5 条正常对照：稳定性。
    预测的分母仍用 20 条。
  - 判读（只作诊断）：
    - 从 t_c − 5 出发就正常 → 误差在接近阶段累积；
    - 从 t_c 出发仍滑、从 t_lift 出发正常 → 问题在接触建立；
    - 从 t_lift 出发仍滑 → 持握阶段的差异或状态恢复误差，两种解释都保留，不直接认定是持握动力学不同。
- **第 1 步之二：热启动的单因素对照**（`p26c --warm`）：#1 demo_23、demo_30，以及正常对照 #1 demo_18（FG 下忠实：D_p 0.11 毫米、
  D_R 0.25°，原始 3.73 毫米，核对过）。
  1. 在这三条的 FG 自身轨迹上，于首次闭合（t_c）和离桌（t_lift）那一步执行之前保存完整快照（`Replayer.full_snapshot`），内容是：
     - 扁平状态、qacc_warmstart；
     - 控制器状态（OSC 对象上全部数值属性的深拷贝：目标、缓存的位姿 / 速度 / 雅可比 / 质量矩阵、new_update 等）；
     - 夹爪 current_action；
     - 另存 data.ctrl（每个子步 mj_step 之前都会被覆盖，存它只为完整）。
     另核对：取快照的不中断 FG 与第二轮 FG 的轨迹逐位相同。
  2. 先验证：恢复前先按 FG 的流程重建同一条来源的场景（设施摆放相同），再设回完整快照，继续 FG 的命令，能复现不中断的后续轨迹
     （逐位，或差异 ≤ 1e-12）。不能就停下。
  3. 再只把 qacc_warmstart 清零，其余相同，比较后续轨迹：
     - 逐步扁平状态的最大差；
     - 第一次出现差别的步（> 0、> 1e-12、> 1e-6）；
     - 物体位置、TCP 系下的物体位姿第一次差 > 2 毫米 / 2° 的步（P2.6-B 的阈值）；
     - D_p / D_R、F。
- **第 2 步：D+G 全量零偏移重放**（`p26c --group DG`）：D（绝对目标、完全同步、保持 10 步）加 G。G 在同步之后、保持之前，与 EG、FG 的位置相同。
  - 与 D（P2.6 的 `group_D.json`，与 P2.5 逐位相同）按来源配对：逐条 F、合格线、McNemar，改善和退化的来源编号；终态与稳定性分别的变化。
  - 三条指令没有同时过线就跳过第 3 步。
- **第 3 步：微扰确认**（只在 D+G 三条同时过线时做）：
  - 每条来源 5 次，只改原始扁平状态里被操作物体的水平位置，半径 0.1 毫米；方向 = 随机初始角度 + 五等分圆周，种子固定并按来源记录；
  - 保留速度、朝向和其他物体，不调用 translate_object()；然后走 D+G 的完整流程（同步、G、保持 10 步、重放）。
  - 先报告 δp_eff 按指令的中位数、P5、P95，以及接触关系的变化；任意一条中位数 < 0.05 毫米，就按第 3 节停下。
  - 再报告 N_stable,k、F̄_pert、"五次全部忠实"的来源数，以及忠实↔不忠实翻转的来源编号。
- **第 4 步**：逐条核对出口 A（含稳健性）和出口 B 的 (a)~(e)（(d) 用修订后的版本），对照双方全部预测；产出放 `runs/demogen/p26c/`。

**5. 预测（开跑前写定）**
- Claude：
  - 清零热启动后，三条来源的漂移变化都 < 1 毫米、忠实度不变，约 75%；
  - D+G 三条同时过线，约 25%；
  - 从离桌出发，demo_23、30 至少一条仍超过忠实度门槛，约 60%；
  - 20 条漂移来源里，从离桌出发仍超限的占一半以上，约 50%。
- Astra：
  - 清零热启动后，三条来源的漂移变化都 < 1 毫米、忠实度不变，约 80%；
  - D+G 三条同时过线，约 25%；
  - D+G 与 D 的忠实来源总数相差不超过 2，约 75%；
  - 从离桌出发，demo_23、30 至少一条明显改善，约 70%（"明显改善" = 从离桌出发重放的 D_p 比 FG 全程重放降低一半以上）。
- 判定口径（开跑前定下）：
  - "漂移变化都 < 1 毫米、忠实度不变"：t_c、t_lift 两个快照时刻都算，3 条 × 2 = 6 个对照，|D_p(清零) − D_p(完整快照)| < 1 毫米且 F 相同；
  - "超过忠实度门槛"与"超限"：从 t_lift 出发的稳定性不过，即 D_p > D_p^orig + 5 毫米或 D_R > D_R^orig + 5°；"一半以上" = ≥ 11/20；
  - "相差不超过 2"：|ΣF(D+G) − ΣF(D)| ≤ 2（136 条合计）。

**P2.6 最后一轮的结果**
- 产出：`runs/demogen/p26c/`，包括 report.md、results.json、seg.json（截段重放逐次）、warm.json（热启动对照）、group_DG.json，traces/seg、traces/DG。
- 代码：`Replayer.setup_mid`（截段起点）、`full_snapshot` / `restore_snapshot` 与 `run(snap_at=...)`（完整快照，默认不取）；
  `scripts/demogen.py p26c --seg | --warm | --group DG | --report`。
- **第 1 步：P2.6-C 截段重放。**起点处 TCP 与源示教的偏差最大 5.1e-5 毫米；起点 < 8 的 0 次。#1 分层（按 F 计，括号里是稳定性超限的来源数）：

  | 分层 | 从 t_c − 5 | 从 t_c | 从 t_lift |
  |---|---|---|---|
  | FG 下仍漂移的 11 条：恢复 | 0/11（11） | 1/11（10，demo_30 恢复） | 9/11（2：demo_23、38） |
  | FG 下已忠实的 9 条：退化 | 0/9（0） | 0/9（0） | 2/9（2：demo_27、44） |
  | 5 条正常对照：忠实 | 5/5 | 5/5 | 5/5 |

  - 从 t_c − 5 出发的 D_p 与 FG 全程重放几乎相同（25 条，差的中位 0.000、最大 0.46 毫米）。推断：FG 到 t_c − 5 时与原始状态几乎没有差别，#1 的漂移在这之后产生。
  - 判读（只作诊断，按稳定性，20 条漂移来源）：
    - 从 t_c 出发仍滑、从 t_lift 出发正常，即问题在接触建立：8 条（demo_5、6、29、31、39、40、41、47）；
    - 从 t_lift 出发仍滑：2 条（demo_23、38）。持握阶段的差异与状态恢复误差两种解释都保留；
    - 未预设的模式，从 t_c − 5 出发仍滑、从 t_c 出发正常：1 条（demo_30），差异产生在 [t_c − 5, t_c)；
    - FG 下已忠实的 9 条从 t_c − 5 出发都正常。
  - 从原始离桌状态出发本身不是中性的：FG 下忠实的 demo_27、44 从 t_lift 出发会退化（D_p 24.6、67.4 毫米；demo_44 终态失败）。
    demo_23 从 t_lift 出发 D_p 144.6 毫米、终态失败（FG 全程是 39.7 毫米、终态成功）。
  - #2（demo_12、19、28、35，FG 全程都终态失败）：
    - 从 t_c − 5、t_c 出发 8/8 失败，酒瓶没有被带走：D_p 156~201 毫米；最大升高 32~35 毫米，结束时比起点高约 23 毫米，推测是被碰倒，没有逐帧看；
    - 从 t_lift 出发 3/4 忠实，demo_28 终态失败、D_p 2.6 毫米。
    - #2 的失败在 [t_c, t_lift) 之间产生。
  - #7（demo_4、29、42，起点 t_r − 5）：三条都是"进碗后又掉出"，与 FG 全程重放相同；起点到 t_r 物体在 TCP 系下最多移动 0.46 毫米。
    从原始的释放前状态出发也会失败，失败在释放过程本身产生。
- **第 1 步之二：热启动对照**（#1 demo_23、30、18，FG 自身轨迹上 t_c、t_lift 两个时刻的完整快照）：
  - 取快照的不中断 FG 与第二轮的 FG 轨迹逐位相同（3/3）；
  - 从完整快照恢复并继续，逐位复现后续轨迹（最大差 0，6/6）；
  - 只把 qacc_warmstart 清零：后续扁平状态最大差 9.2e-8，没有一步差 > 1e-6，物体位姿与 TCP 系下的位姿都没有差 > 2 毫米 / 2° 的步；
    |ΔD_p| 最大 1.8e-8 毫米，F 6/6 相同。
  - 快照里的 qacc_warmstart 并不小（范数 0.93~197），但清零只改变求解器的迭代路径，结果几乎不变。**热启动对忠实度没有实际影响。**
- **第 2 步：D+G**（G 在同步之后、保持之前，136/136 核对过设成了 (1, −1)）：
  - 成功 47 / 37 / 40，F 37 / 37 / 36 = 110，与 D 完全相同；
  - 改善 1（#1 demo_47，稳定性）、退化 1（#1 demo_6，稳定性），McNemar p = 1，终态没有翻转；
  - #1 37 < 39，没有三条同时过线。D 的 10 步保持里夹爪累积量约 4 步就饱和，G 只影响保持的前几步。
- **第 3 步：微扰确认**：D+G 没有三条同时过线，按约定跳过；δp_eff 与 N_stable,k 没有测。

**最后一轮的预测对照**
- Claude：
  - "清零热启动后漂移变化都 < 1 毫米、忠实度不变"——成立；
  - "D+G 三条同时过线"——不成立；
  - "从离桌出发 demo_23、30 至少一条仍超过忠实度门槛"——成立（demo_23）；
  - "20 条漂移来源里从离桌出发仍超限的占一半以上"——不成立（4/20）。
- Astra：
  - "清零热启动"——成立；
  - "D+G 三条同时过线"——不成立；
  - "D+G 与 D 的忠实来源总数相差不超过 2"——成立（110 对 110）；
  - "从离桌出发 demo_23、30 至少一条明显改善"——成立：demo_30 从离桌 0.6 毫米，FG 全程 33.5 毫米；demo_23 反而变差，144.6 对 39.7 毫米。
  - 第二轮留给 C 的"从原始离桌状态重新出发，demo_23、30 至少一条明显改善"——同上，成立。

**出口核对（最后一轮）**
- 3.8.1 默认设置下测过的统一配置（F #1 / #7 / #2，合格线 39 / 35 / 36）：A 35/34/37，B 36/36/36，C 36/34/38，D 37/37/36，E 36/35/37，
  F 36/37/33，E+G 38/35/37，F+G 36/37/34，D+G 37/37/36。
- 出口 A：不满足。(i) 没有一个统一配置满足零偏移合格线；(ii) 来源稳健性没有测，第 3 步按约定跳过。
- 出口 B 逐条：
  - (a) P2.6-A、B、C、H1、H2 都已完成，录制时的版本记为未知 → 满足；
  - (b) 有异常证据的因素都做过单因素对照：完全同步、额外保持、夹爪累积量（E+G、F+G、D+G）、qacc_warmstart（本轮）；仿真设置（nativeccd、2.3.7）做过单步检验；
    OSC 的 initial_joint 只有一种取值，没有异常证据 → 满足；
  - (c) G 纳入候选配置，组合效果已验证（D+G、E+G、F+G），版本候选按决定不采用 → 满足；
  - (d)（修订版）没有配置满足零偏移合格线，所以也没有配置同时满足合格线和稳健性 → 满足；
  - (e) 截段起点与完整快照的恢复都核对过，没有已有明确证据支持、尚未处理的实现错误 → 满足。
    从原始离桌状态出发会让 2 条来源退化，这是原始状态在 3.8.1 下的行为，不是已知的实现错误。
  - **按逐条核对，出口 B 的条件都满足；(b)、(e) 有判断成分，待审阅确认。**结论只写到"在当前诊断范围内仍存在未消除的重放失真"。
    出口 B 允许的是采用替代验收的有限规模 P4，本轮没有启动；用哪个统一配置待审阅。

**P2.6 的最终结论**（2026-12-21，P4 开跑前写定）
- 出口 A 不满足；**出口 B 成立**。(b)、(e) 经两位审阅者确认：
  - (b) 有异常证据的因素都做过单因素对照：完全同步、额外保持、夹爪累积量、热启动、nativeccd、MuJoCo 版本。
    其余因素没有异常证据：initial_joint 是常量；历史目标朝向只影响增量模式；仿真时间在扁平状态里。
  - (e) 从完整快照恢复 6/6 逐位复现，说明恢复路径对本版本自己的状态是精确的。
    从原始离桌状态出发不中性（demo_27、44 变差），更可能来自原始状态与 3.8.1 物理不一致，不是实现错误。
    "接触瞬态"只是机制假设之一，没有被证明是唯一解释。
- 措辞：#1 从离桌出发恢复 9/11，其中 8/11 符合"接触建立"的模式（另一条是 demo_30）。
- 结论写成"在当前诊断范围内仍存在未消除的重放失真"。
- **正式生成配置定为 D+G**：绝对目标、完全同步、注入状态时把夹爪 current_action 设为张开饱和值、保持 10 步；MuJoCo 3.8.1 默认设置。

### P4：有限规模试生成（2026-12-21；采用出口 B 的替代验收，300 次尝试，只作诊断；做完停下审阅，不做 G1、不训练、不改默认行为）

**筛选规则的变更**（替换此前的旧版本）：P2 的 τ_pen（取最大值）和抓取稳定性阈值 τ_p / τ_R 作废，由下面的筛选规则取代；"无稳定性阈值"这条拒绝理由不再使用。

**抽样与偏移**
- 来源：三条指令按 #1、#7、#2 的顺序；每条指令的候选来源（P3 的 136 条）按 demo 编号升序排列；共用一个 `numpy.random.default_rng(0)`，
  依次无放回各抽 5 条（`rng.choice(len, 5, replace=False)`）。
  - 核对（开跑前）：#1 = 29、24、12、14、38；#7 = 34、23、28、43、29；#2 = 35、40、13、44、25，与预期相同。
  - D+G 零偏移下不忠实的：#1 的 29、38，#7 的 23、29，#2 的 35，与预期相同。
  - 15 条都是训练示教（运行时按当前划分核对）。
- 偏移：每条来源 20 个固定偏移 = 半径 {2, 4, 5, 6, 7} 厘米 × 方向 {+x, −x, +y, −y}（基座系，与世界系平行），共 300 次。
  不提前停止；挪动无效时不重抽，记为"挪动无效"，仍计入分母。

**每次尝试的流程**（冻结的 v2 设计加以下修订）
1. 设置源示教第 0 帧的扁平状态，按 model_file 恢复设施；
2. 平移被操作物体（z、朝向不变；沿用现有的 `translate_object`，它会把物体速度清零，如实记录来源第 0 帧的物体速度）；
3. 完全同步，再加 G；
4. 保持 10 步；
5. 挪动有效性检查：平移后只与桌面接触；保持之后仍只与桌面接触、高度变化 < 1 厘米、指令谓词为假（`Replayer.setup` 现有的检查）；
6. 量出落稳后的实测偏移 d_A；
7. 计算过渡窗口：z_e 用 EefTarget 标签；h_1 = 50 毫米，h_2 = 30 毫米，M = 5，v = 5 毫米/步，L₁ = L₂ = ⌈1.5|d_A|/v⌉。放不下就拒绝，理由"窗口放不下"，不重放；
8. 绝对模式执行 p̃ = p + o(t)、R̃ = R、g̃ = g，共 T 步；保存 s_0…s_T。

**标签**
- EefTarget = 下发的目标，逐步读回 goal_pos 核对。
- 增量标签按 OSC 定义反算，不截断：p_c、R_c 取每步第 0 个子步的 grip site（控制器 set_goal 读的位姿），目标取读回的 goal_pos / goal_ori。
- 增量标签分三级：原归一化器内 / 物理范围内（|a| ≤ 1）/ 超出物理范围（不进入共同集合）。原归一化器 = `names_aug_objaug/ep0100.pt` 的动作归一化器，平移维 ±0.9375。
- 逐步做正向重建核对：零旋转语义；TCP 固定旋转；第 0 步之前的目标朝向 = 保持结束时控制器的目标朝向。
- 绝对模式下已接受的示教，再在增量模式环境里用增量标签重放一次，报告成功数。
  - 起点：从生成示教的 s_0 出发（`setup_mid`：恢复设施、设扁平状态、update(force=True)、G、qacc_warmstart = 0），再 reset_goal；然后执行 T 步。
  - 报告终态谓词，以及 TCP 与绝对模式重放之差。

**筛选**（全部满足才接受）
1. 挪动有效；s_T 的目标谓词为真；unmoved_objects 清单里的非目标物体全程（重放的全部子步）位移 < 1 厘米。
2. 接触规则：全部子步，严格执行，不豁免。窗口 1 = [0, L₁)，窗口 2 = [t_lift, t_lift + L₂)（源示教的 t_lift），支撑 = 重放第 0 步时与物体接触的非机器人类别。
   - 每条违规都标"继承 / 新增"：继承 = 同一刚体对、同一窗口的违规，也出现在该来源 D+G 零偏移重放的同长度窗口里。
   - 零偏移参照是这一轮的重跑，与 P2.6 最后一轮的 group_DG.json 核对终态与 D(15)，不同就停下。
3. 双窗口忠实度：对 L ∈ {15, max(15, L₂)}，都要求 D_p_gen(L) ≤ D_p_orig(i, L) + 5 毫米，且 D_R_gen(L) ≤ D_R_orig(i, L) + 5°。
   i 是来源，原始示教在同一段帧上计算。
4. 穿透：手指与非机器人的接触，分五类（被抓物体、放置目标、其他物体、设施、桌面）；分阶段：落稳（保持的 10 步）、正式重放、过渡窗口（按实际长度）。
   500 Hz 数据用于筛选，20 Hz 数据只作对照报告。
   - 被抓物体：
     - 该来源在 D+G 零偏移重放中建立了有效抓取 → pen_gen ≤ pen_src（同来源、同阶段）+ 1 毫米；
     - 没有建立有效抓取 → 上限 = 同指令、同阶段、D+G 忠实来源的 P95（`numpy.percentile` 默认线性插值）。
       窗口阶段按各参照来源自己的 t_lift、本次尝试的长度取；参照来源重跑一遍取逐步、逐类的最大穿透，并与 group_DG.json 逐来源核对
       终态、D(15)、落稳与正式重放五类的穿透，不同就停下。
     - 有效抓取 = 同一个子步里两指都接触被抓物体，物体不再接触重放第 0 步时的支撑面（桌面或其他物体、设施），且物体比重放第 0 步升高 ≥ 2 厘米。
   - 其余四类：pen_gen ≤ pen_src（同来源、同阶段的零偏移值；没到达该阶段时为 0）+ 1 毫米。
- 首次失败原因的顺序：挪动无效 → 窗口放不下 → 终态失败 → 非目标物体位移 → 接触违规 → 抓取漂移 → 穿透（按筛选的编号）。
  挪动无效、窗口放不下时不重放，其他原因不可判定。

**并行统计**（只报告，不作筛选）
- 推广回退版本（Claude）：触发条件与主规则相同（来源零偏移下没有有效抓取），回退到 P95 的类别从"被抓物体"扩大到"被抓物体 + 放置目标"，其余类别仍用源 + 1 毫米。
  （这是我对"与放置相关的类别"的理解。）在同一批轨迹上报告两套规则各自独有的拒绝数与放行数。
- 各类穿透超过 5 毫米的样本，附接触法向力与最长持续时间（连续子步）。
- 加 5 毫米绝对上限后的接受率：主规则接受，且四个阶段五类的 500 Hz 穿透都 ≤ 5 毫米。

**实现时定下的其他细节**
- L 按实测偏移计算，不截断；`window_len` 只去掉 1e-9 以内的浮点误差，实测偏移比请求值略大（如 50.00001 毫米）时 L 会多 1 步（16）。
- 跟踪误差 = 实际 TCP（每步第 0 个子步）与平移后的源末端路径（eef + o(t)）之差。
- t_c 时刻的位姿差 = TCP 系下物体位姿（p_eo、R_eo）与源示教（提取文件）在 t_c 的差。
- EefTarget 越界帧 = 按 `names_aug_objaug_eeft/ep0100.pt` 的动作归一化器归一化后，任一维 |·| > 1 的帧。
- 按指令分 3 份并行：`scripts/demogen.py p4 --part k --nparts 3`，合并与出报告用 `p4 --report`。
- 生成数据 `data/cerebel/demogen/pilot_p4.hdf5`，只存已接受的示教，每条一个组：
  - 数据集：states（T+1）、actions_eef_target、actions_delta、commands_absolute、delta_grade_pos / rot、source_frame_id、segment_id、is_interpolated、offset；
  - 属性：source_demo_ids、instruction、generation_seed、attempt、sampled_offset、achieved_offset、settle_steps、env_mode、tracking_error_mm、
    reference_object_id、reference_pose_source / new、applied_transform、windows、delta_common_set；
  - 文件属性：generation_config、split、提取文件与划分清单的 SHA-256、provenance；
  - 被拒的尝试各一行，存在 `rejected` 里。

**预测（开跑前写定）**
- Claude：
  - 总接受率在 35%~65%，约 60%；
  - 至少一条零偏移不忠实的来源产生合格示教，约 70%；
  - 按全部可判定原因计，忠实度失败（漂移或终态）是最常见的失败原因，约 55%；
  - 5 厘米档的接受率 ≥ 50%，约 55%。
- Astra：
  - 总接受率在 35%~65%，约 60%；
  - 至少一条零偏移不忠实的来源产生合格示教，约 75%；
  - #1 的抓取漂移拒绝比例高于 #7，约 70%；
  - #7 的终态失败比例高于抓取漂移失败比例，约 75%；
  - #2 demo_35 至少一次建立抓取，约 50%；
  - 6~7 厘米的接受率低于 2~4 厘米，约 80%。
- 判定口径（开跑前定下）：
  - 接受率的分母是 300；
  - "最常见"按全部可判定原因分组计数（挪动无效、窗口放不下、忠实度 = 终态失败或抓取漂移、非目标物体位移、接触违规、穿透），忠实度严格最多才算成立；
  - 5 厘米档 ≥ 30/60；
  - "#1 的抓取漂移拒绝比例高于 #7" = 全部原因里有抓取漂移的尝试数，#1 / 100 > #7 / 100；
  - "#7 的终态失败比例高于抓取漂移" = #7 里有终态失败的尝试数 > 有抓取漂移的尝试数；
  - "demo_35 建立抓取" = 20 次尝试里至少一次满足上面的有效抓取定义；
  - "6~7 厘米低于 2~4 厘米" = 大半径组 120 次的接受数 < 小半径组 120 次的接受数（按请求半径分组）。

**P4 的结果**
- 产出：`runs/demogen/p4/`，包括 report.md、results.json（逐次）、part{0,1,2}of3.json 与日志、accepted/（已接受的轨迹）、git_diff.patch。
  生成数据 `data/cerebel/demogen/pilot_p4.hdf5`：已接受 113 条；被拒的 187 次各一行。来源信息指向代码提交 b1881ef，未提交的改动只有 .gitignore 一行。
- 代码：`scripts/demogen.py p4 --part k --nparts 3 | --report`；`fidelity.valid_grasp / step_category_max / deep_penetrations`；
  `contact_violations(..., bodies=True)`（默认关）。标准核对：golden 10/10、训练冒烟两组逐位相同、pytest 108 项通过。
- 核对：
  - 15 条来源的 D+G 零偏移重跑，终态与 D(15) 都与 group_DG.json 相同；
  - 只有 #2 demo_35 零偏移下没有有效抓取，触发 P95 回退；它用的 36 条参照来源重跑后，终态、D(15)、落稳与正式重放五类穿透都相同；
  - goal_pos 读回与下发目标逐步相同；正向重建误差最大 2.8e-17 米 / 1.6e-7 弧度，旋转恰好全零的步 0；
  - HDF5 里 113 条都是 T+1 个状态、T 个动作，来源都是训练示教。
- 接受率：

  | 分组 | 尝试 | 挪动有效 | 接受 |
  |---|---|---|---|
  | 全部 | 300 | 242 | **113（37.7%）**；挪动有效中 47% |
  | 2 / 4 / 5 / 6 / 7 厘米 | 各 60 | 60 / 53 / 50 / 44 / 35 | 37 / 28 / 25 / 16 / 7 |
  | 小半径 {2, 4} / 大半径 {6, 7} | 各 120 | 113 / 79 | 65 / 23 |
  | #1 / #7 / #2 | 各 100 | 64 / 92 / 86 | 35 / 33 / 45 |
  | +x / −x / +y / −y | 各 75 | 44 / 61 / 70 / 67 | 20 / 33 / 35 / 25 |
  | 来源零偏移下忠实 / 不忠实 | 200 / 100 | 164 / 78 | 103 / 10 |

  - 零偏移下不忠实的 5 条来源都产生了合格示教：#1 demo_29、demo_38 各 1，#7 demo_23、demo_29 各 1，#2 demo_35 6。
    demo_35 零偏移下没建立有效抓取，20 次尝试里 7 次建立了有效抓取。
- 失败原因（尝试数；首次 / 全部可判定，全部里 #1 / #7 / #2）：

  | 原因 | 首次 | 全部 | #1 / #7 / #2 |
  |---|---|---|---|
  | 挪动无效 | 58 | 58 | 36 / 8 / 14 |
  | 窗口放不下 | 30 | 30 | 0 / 18 / 12 |
  | 终态失败 | 44 | 44 | 0 / 27 / 17 |
  | 非目标物体位移 | 5 | 5 | 3 / 0 / 2 |
  | 接触违规 | 14 | 36 | 5 / 2 / 29 |
  | 抓取漂移 | 20 | 39 | 20 / 0 / 19 |
  | 穿透 | 16 | 29 | 6 / 20 / 3 |

  - 挪动无效：平移后碰到别的东西，按碰到的对象是盘子 20、碗 16、酒瓶 11、奶酪 5、炉灶 3、酒架 3。
  - 窗口放不下：#7 的 18 次都是窗口 2，#2 的 12 次都是窗口 1，都在 6~7 厘米（L 18~22）。
  - 接触违规按尝试 × 窗口 × 刚体对去重共 47 条：
    - 继承 11，都是 #2 demo_35 的"窗口 2 被抓物体碰桌面"；
    - 新增 36：窗口 2 手掌碰酒架 12（都在 #2 的 −y 方向）、被抓物体碰桌面 8、被抓物体碰碗 6、碰酒瓶 4，其余各 1~3。
    - 有违规的 36 次尝试里，只有继承违规的 10 次、只有新增违规的 25 次。
  - 穿透不通过（类 / 阶段的记录）：放置目标 / 正式重放 20（全在 #7，手指压进碗）、其他物体 / 正式重放 6（#1，手指压进奶酪）、
    被抓物体 / 正式重放 3、被抓物体 / 窗口 2 1、设施 / 正式重放 1。
  - 穿透 > 5 毫米的样本 14 个，全部被拒：
    - #1 手指压进奶酪 5.1~7.9 毫米，demo_14、demo_38 的 +y 方向；
    - #7 手指压进碗 5.2~9.4 毫米，法向力 12.9~21.6 牛，持续 20~470 毫秒。
    - 已接受的示教里没有超过 5 毫米的，加 5 毫米绝对上限后仍是 113。
  - 推广回退版本（并行统计）与主规则逐次相同：接受 113，各自独有的拒绝都是 0；只有 demo_35 触发回退。
- 标签与增量重放：
  - 增量标签分级（跑完重放的 212 次的全部步）：平移 0 / 1 / 2 = 20118 / 1255 / 1127 步，旋转 22020 / 76 / 404 步。
  - 已接受的 113 条里 44 条有 |a| > 1 的步，不进入两种表示的共同集合；共同集合 69 条。
    （**事后**）这些步多数在过渡窗口里（337 步里 276 步），最大 |a| 1.34。
    按半径 2 / 4 / 5 / 6 / 7 厘米，有这类步的分别是 5/37、11/28、13/25、10/16、5/7。
  - EefTarget 标签没有超出 names_aug_objaug_eeft 归一化器范围的帧。
  - 增量模式重放 112/113 成功，共同集合 69/69。共同集合里增量重放与绝对模式重放的 TCP 几乎相同（每条最大差的中位 0.00 毫米）。
    唯一的失败是 #7 demo_28 5 厘米 +x，它有 20 步 |a| > 1。
- 跟踪：
  - 已接受的示教：实际 TCP 与平移后的源末端路径之差，每条最大值的中位 17.6、最大 29.5 毫米；t_c 时刻 TCP 系下物体位置与源示教之差，中位 2.08、最大 10.56 毫米。
  - （**事后**）跟踪误差 > 50 毫米的 9 次都是 #2 −y 方向被拒的尝试（最大 329 毫米），都有接触违规；被拒的理由还常有手掌碰酒架、终态失败。
- 来源覆盖（只作预估，验收以 G1 为准；固定网格的接受率不外推到 G1）：三条指令被覆盖的抽样来源都是 5/5；
  N_eff,src = 3.29 / 3.30 / 4.58（5 条来源等量时为 5）。

**P4 的预测对照**
- 全部可判定原因的分组计数：忠实度（终态或漂移）66、挪动无效 58、接触违规 36、窗口放不下 30、穿透 29、非目标物体位移 5。
- Claude：
  - 总接受率在 35%~65%——成立（37.7%）；
  - 至少一条零偏移不忠实的来源产生合格示教——成立（5 条都有）；
  - 忠实度失败是最常见的失败原因——成立（66 对 58）；
  - 5 厘米档的接受率 ≥ 50%——**不成立**（25/60）。
- Astra：
  - 总接受率在 35%~65%——成立；
  - 至少一条零偏移不忠实的来源产生合格示教——成立；
  - #1 的抓取漂移拒绝比例高于 #7——成立（20/100 对 0/100）；
  - #7 的终态失败比例高于抓取漂移失败比例——成立（27 对 0）；
  - #2 demo_35 至少一次建立抓取——成立（7/20）；
  - 6~7 厘米的接受率低于 2~4 厘米——成立（23/120 对 65/120）。

### P4 的审阅（2026-12-21）

依据 `Agents/P4_review.md`（Astra 的独立复核）与讨论记录。下面的数字都对 `runs/demogen/p4/` 的记录与 NPZ、`runs/demogen/p26c/traces/DG` 重新核对过。
- 两种表示的共同集合（每一帧反算的平移、旋转各分量都满足 |a| ≤ 1）共 69 条，增量重放 69/69 成功。
  - 按半径 2 / 4 / 5 / 6 / 7 厘米：32 / 17 / 12 / 6 / 2（物理接受 37 / 28 / 25 / 16 / 7）。
  - 按指令 × 方向（物理接受 → 共同）：

    | 指令 | +x | −x | +y | −y |
    |---|---|---|---|---|
    | #1 | 3 → 2 | 7 → 7 | 9 → 9 | 16 → 5 |
    | #7 | 11 → 1 | 7 → 7 | 11 → 2 | 4 → 4 |
    | #2 | 6 → 6 | 19 → 6 | 15 → 15 | 5 → 5 |

  - #7 的 5 厘米 +x、+y：6 → 0。
  - 共同集合覆盖的来源 4/5、5/5、5/5；N_eff,src 3.13 / 2.96 / 4.23（物理接受集 3.29 / 3.30 / 4.58）。
    （勘误：开跑前照审阅记录写成 #1 3.14；按记录算的精确值是 3.1349。）
- 越界的 337 步全是平移，旋转越界 0 步。按 P4 的半开窗口分：
  - 窗口 1 有 75 步，窗口 1 之后到闭合前 58 步，窗口 2 有 201 步，窗口 2 之后 3 步（闭合到离桌之间 0 步）；
  - 其中 z 轴 34 步，都在 #7 的接近阶段（第 28~40 步）。
- 越界的分解：生成轨迹的目标误差 = (g₀ − p₀) + [o − (p − p₀)]，逐帧验证过这个恒等式。
  - 记号：g₀、p₀ 是同一来源、同一帧零偏移 D+G 的控制器目标与实际 TCP；o 是叠加的水平偏移；p 是生成轨迹的实际 TCP。
  - 取每个越界步绝对值最大的轴（沿越界方向取正），337 步里两项全部同向；第一项中位 38.69 毫米，第二项中位 16.69 毫米，总误差中位 53.46 毫米（中位数不能直接相加）。
  - 零偏移 D+G 的 136 条来源，每轴误差最大 48.77 毫米，没有超过 50 毫米的。越界来自偏移中没有被实际实现的部分。
- 截断后的增量标签在增量模式下重放（P4 对这 44 条的增量重放，控制器截断越界输入）：43/44 终态成功，但每条最大 TCP 偏差中位 5.96 毫米、
  最大 47.51 毫米（共同集合最大 0.0146 毫米）。所以不能"截断后放进共同集合"。
- 69 条共同轨迹里有 37 条至少一帧的平移超出旧归一化区间 ±0.9375（三轴最大 0.993 / 0.990 / 0.975），G3 要处理。
- 决定：先做 P4b、暂缓 G1；不放宽物理筛选，不截断标签，不用 0.95 作上限。

### P4b：暂停式推进的补救重放（设计与预测在开跑前写定）

任务文件 `Agents/tasks/P4b.md`，附表 `Agents/tasks/P4b_expected_44.md`（44 条补救对象的开跑前核算，与 P4 的记录逐条核对过）。
目的：P4 的物理筛选工作正常，问题出在转换动作表示这一步；看"暂停偏移进度"能救回多少条"物理接受、但增量平移越界"的示教。
- 要做：实现暂停式推进；在 69 条共同示教上做等价性核对；对 44 条各补救重放一次并完整重筛；出报告。
- 不做：G1、增强脚本、训练；改默认行为（P4 的代码路径、`offset_traj`、`Replayer.run` 的默认行为都不变）；覆盖 P4 的产出；
  重试 187 条物理拒绝；截断任何标签；改物理设置（MuJoCo 3.8.1 默认设置，D+G 配置）。
- 工程目标：救回 ≥ 33/44（共同可用比例 102/113 ≈ 90.3%）。这是提议的目标，不是 P4 的验收线。

**规则：暂停式推进**
- 记号：t = 重放步 = 源帧号（第 t 步执行第 t 个命令）；d_A = 落稳后的实测偏移；L = `window_len(d_A)`（与 P4 相同，L1 = L2 = L）；
  t_near、t_lift、t_far、t_r 取 P3 的 results.json，M = 5。
- 时限（最后允许的完成步）：D1 = t_near − 1，D2 = min(t_far, t_r − M)。与 P4 的 `window1_fits`（L < t_near）、`window2_fits`（t_lift + L ≤ min(t_far, t_r − M)）相同。
- 进度索引 n1(t)、n2(t) ∈ {0, …, L}；偏移与 `offset_traj` 同一表达式、同一运算顺序：
  t < t_lift 时 o(t) = s(n1(t)/L)·d_A；t ≥ t_lift 时 o(t) = d_A + s(n2(t)/L)·(0 − d_A)。P4 的原规则相当于 n1(t) = min(t, L)、n2(t) = min(t − t_lift, L)。
- 候选标签（只有平移三维）：a_pos(t; o) = (p*(o) − p_c(t)) / 0.05，与 `labels.delta_labels` 同一公式。
  - p_c(t)：第 t 步执行之前、控制器 set_goal 时会读到的 grip site 位置（先 `sim.forward()` 再读，与 P4 记录器第 0 个子步的 `tcp_pos` 是同一个量）；
  - p*(o)：第 t 步命令的世界系目标位置，偏移取 o（`scene.target_to_world`）。
  - **合法** ⇔ 三个平移分量都满足 |a_pos,i| ≤ 1（物理边界，不用 0.95）。
  - 旋转不在发命令前算：环境先对 R_site 取 log，OSC 再转回矩阵；`delta_labels` 用的是读回的 goal_ori，事前算的不能保证与事后的标签逐位相同。
- 可调步：1 ≤ t < t_lift 且 n1(t−1) < L（窗口 1 未完成），或 t > t_lift 且 n2(t−1) < L（窗口 2 未完成）。
  其余是固定步（偏移不能变）：t = 0（o = 0）、t = t_lift（o = d_A）、两个窗口完成之后的各步。
- 每一步 t：
  1. 可调步（n_prev = 这个窗口上一步的进度，D = 这个窗口的时限）：推进 n = n_prev + 1，合法就采用；否则暂停 n = n_prev，
     条件是保持合法，并且暂停后仍能按时完成（t + (L − n_prev) ≤ D）；两条都满足就采用，记一次暂停；
     否则补救失败：保持也不合法 → "两种都不合法"；保持合法但会逾期 → "终点逾期"。一步最多推进 1，禁止跳步追赶。
  2. 固定步：不合法 → 补救失败，原因"固定步越界"（窗口外越界）。
  3. 旋转标签：每一步执行之后用读回的 goal_ori 与第 0 个子步的实际姿态计算（与 P4 相同）；|a_rot,i| > 1 → 补救失败，原因"旋转越界"；
     同一步平移也失败时，按平移的原因记。
  4. 完成步：t1* = 第一个 n1 = L 的步，t2* = 第一个 n2 = L 的步；实际窗口长度 L1_act = t1*、L2_act = t2* − t_lift（原规则下 t1* = L、t2* = t_lift + L）。
     达到满偏移、回到零偏移的那条命令都是可调步，同样要检查。
  5. 源帧、朝向、夹爪、总步数 T 都不变；不截断任何标签。
  6. 补救失败后（诊断）：记下首次失败的步与原因；从失败的这一步起不再暂停，可调步一律推进（标签照实，可能越界），跑完 T 步，照常做全部筛选；
     通过物理重筛的记为"绝对合格、补救失败"，只作诊断，不进共同集合。暂停只在"从现在起一直推进就能按时完成"仍成立时才允许，所以窗口仍在时限内结束。
- 时限按可行性提前判断，只保证"能不能救回"与到时限才判完全等价；诊断续跑的轨迹和首次失败原因，按提前判断的版本记录。
- 筛选与元数据用实际窗口（其余与 P4 完全相同）：
  - 接触规则 W1 = [0, L1_act)、W2 = [t_lift, t_lift + L2_act)，零偏移参照的违规用同样的两个窗口（判断继承 / 新增）；
  - 双窗口忠实度 L ∈ {15, max(15, L2_act)}；穿透的 W1、W2 两个阶段用上面的窗口，#2 demo_35 的 P95 回退用 L1_act、L2_act；
  - segment_id：A = [0, t_lift)，B = [t_lift, t_lift + L2_act)，C = 其余；is_interpolated：t < t_lift 且 0 < n1(t) < L，或 t ≥ t_lift 且 0 < n2(t) < L；
  - 另存逐帧的 n1 / n2、暂停标记；每个暂停步另存两个候选的 max|a_pos|。
- 共同合格 = 补救成功（没有任何补救失败）+ 物理筛选全部通过 + 全部步的平移、旋转增量标签 |a| ≤ 1。
  共同合格的轨迹在增量模式环境里用增量标签重放（与 P4 相同）：必须终态成功，且每条 TCP 与绝对模式之差的最大值 ≤ 0.1 毫米（P4 的 69 条最大 0.0146 毫米）；
  0.1 毫米是排查线，触发时先查偏差来自哪里。两套标签与训练状态都来自同一条新轨迹。

**步骤、预期与"不同就停"**
1. 实现与单元测试：规则写成只依赖 numpy 的纯函数（`cerebel.demogen`）；测试：合法性恒为真时偏移序列与 `offset_traj` 逐位相同；
   给定合法性序列时进度与决定符合上面的规则（推进 / 暂停 / 两种都不合法 / 终点逾期 / 固定步越界）；失败后的续跑不再暂停；窗口、segment_id、is_interpolated 随实际长度变化。
   标准核对：golden 10/10、训练冒烟两组逐位相同、pytest 全过。
2. 参照：15 条来源的 D+G 零偏移重跑，终态与 D(15) 与 `group_DG.json` 相同；#2 demo_35 的 P95 参照（36 条来源）与 `group_DG.json` 相同。不同就停。
3. 等价性（P4 共同集合的 69 条，用带暂停的代码路径重跑）。预期：
   - 暂停 0 次、补救失败 0 次，L1_act = L2_act = L；
   - 每一步发命令前算出的平移候选标签与事后 `delta_labels` 的平移分量逐位相同；
   - 与 `runs/demogen/p4/accepted/` 里对应 NPZ 的全部数组逐位相同（flats、eef_target、delta、commands、offset、tcp、grade_pos、grade_rot、
     segment_id、is_interpolated、obj0_src、obj0_new）；
   - results 行的筛选字段与 P4 相同（accepted、reasons、success、unmoved、violations、drift、pen_checks、deep、grasp、tracking_mm、tc_rel、delta_replay）。
   - 核算：69 条的 max |a| = 0.9927，没有接近边界的步。任何一项不同就停。
4. 补救（P4 物理接受、平移分级 2 的步数 > 0 的 44 个请求；按组 #1 −y 11、#1 +x 1、#7 +x 10、#7 +y 9、#2 −x 13），每个从同一个 D+G 起点补救一次。预期（附表逐条）：
   - 首次越界步 t_f 之前，轨迹与 P4 的 NPZ 逐位相同（flats[0…t_f]、tcp[0…t_f]、commands / delta / offset[0…t_f−1]）；
   - 在 t_f：推进候选的平移标签与 P4 的 delta[t_f, 0:3] 逐位相同；两个候选的 max|a_pos| 与从 P4 NPZ 全精度重算的值相差 ≤ 1e-12
     （推进候选 = delta[t_f, 0:3]；保持候选 = delta[t_f, 0:3] − [(offset[t_f] − offset[t_f−1]) / 0.05, 0]）；
   - 首个决定：42 条暂停；2 条补救失败、原因"两种都不合法"：#1 demo_24 2 厘米 +x（尝试号 0，t_f = 7，窗口 1 的完成命令，保持候选 1.073465236038606）、
     #7 demo_43 2 厘米 +x（尝试号 0，t_f = 6，保持候选 1.0026716861430436）。
   - 前缀、t_f 或首个决定与附表不同就停；之后的过程没有逐步预期。
5. 重筛与保存：每条新轨迹（含诊断续跑）按 P4 的全部筛选重新判定；共同合格的做增量重放（预期见上，不符就停）。
   共同合格的存 `runs/demogen/p4b/accepted/`；`data/cerebel/demogen/pilot_p4b.hdf5` 只放 44 条中恢复的，P4 的 69 条不复制，
   合并清单 `runs/demogen/p4b/common_manifest.json`（每个请求最多一条，注明来自 P4 还是 P4b）；诊断轨迹存 `runs/demogen/p4b/diagnostic/`。不动 `pilot_p4.hdf5`。
6. 报告 `runs/demogen/p4b/report.md`、`results.json`，然后停下。

**统计口径**（只描述，不做假设检验）
1. 主结果：恢复数 / 44（按指令、半径、方向、来源）；合并后的共同集合 = 69 + 恢复数，与 P4 对照（按半径、按指令 × 方向、5 厘米档 / 60、单列 #7 的 5 厘米 +x、+y）。
2. 失败拆分（首次失败环节的顺序）：补救规则（两种都不合法、终点逾期、固定步越界、旋转越界，按发生的先后；同一步平移与旋转都失败时记平移的原因）→
   物理重筛（终态失败 → 非目标物体位移 → 接触违规 → 抓取漂移 → 穿透）→ 增量重放失败；另按全部可判定原因计数。
3. 暂停统计：暂停次数与所在窗口、L_act 对 L、用掉的时限余量（对照附表）；补救失败的步与附表的风险列是否对得上。
4. 配对对照（44 条，P4 对 P4b，只描述）：D_p / D_R（两个窗口）、跟踪误差、t_c 时刻物体在 TCP 系下的位姿差、各类穿透、接触违规（继承 / 新增）。
5. 诊断样本："绝对合格、补救失败"的条数，按失败原因分。
6. 来源覆盖与有效来源数（共同集合，P4 对 P4 + P4b）：被覆盖的抽样来源数（每条指令 5 条）；N_eff,src = (Σ W_i)² / Σ W_i²，每条示教贡献 T − 7。
7. 增量重放：恢复的示教的终态成功数、TCP 差（中位、最大）。
8. 仿真成本：重放次数与墙钟时间（等价性 69、补救 44、增量重放、零偏移参照 15、P95 参照 36）。
9. 预测对照。
10. 口径说明：69 + 恢复数是"统一规则"在 P4 固定网格上接受数的下界（187 条没有在新规则下重跑）；P4 每条指令只有 5 条来源、偏移是四个轴向的固定网格，不外推 G1 的圆盘抽样。

**实现时定下的细节**（任务文件没有写明）
- 读 p_c 时先 `sim.forward()`（`physics.controller_eef_pose()`，robosuite 每个子步开始时也这样做，不改状态）；不改变轨迹由第 3 步的逐位等价性核对保证。
- 旋转越界在这一步执行之后才知道：这一步按已经做出的决定执行，从下一步起不再暂停（同一步平移也失败时按平移的原因记）。
- 诊断续跑的轨迹，与共同合格的轨迹一样跑完全部物理筛选；增量重放只对共同合格的做。

**预测（原文）**
- Claude（2026-12-21，在讨论中登记）：
  - 44 条里恢复 ≥ 33 条，约 55%；
  - 5 厘米档共同合格从 12/60 升到 ≥ 20/60，约 50%。
- Claude（写任务文件时做了只读核算，开跑前补登记；原预测保留）：
  - 恢复 ≥ 33/44，约 20%（下调）。理由：
    - 2 条在首次越界步就无解；
    - #7 +x 有 8 条在 P4 有窗口外越界（勘误：初稿写成 7 条，漏算了首次越界步就无解的 demo_43 2 厘米 +x；预测数值不改）。
      其中 5 条有 z 轴越界，共 34 步，在第 28~40 步。在同一状态下，水平偏移改不了这一步的 z 标签；
    - #7 +y 有 3 条窗口 2 的时限余量只有 1 步，而 P4 在窗口 2 越界 6~8 步。
  - 恢复数落在 24~32，约 60%；
  - #1 −y 与 #2 −x 共 24 条，恢复 ≥ 20 条，约 70%；
  - #7 +x 的 10 条里，最常见的首次失败原因是"固定步越界"，约 60%。
- Astra（2026-12-21，P4b 任务文件审阅 1/2，看过双方的核算、没有跑仿真）：
  - 恢复 ≥ 33/44，约 15%；
  - 5 厘米档共同合格 ≥ 20/60，约 40%。理由：5 厘米的 13 条里，#1 −y 与 #2 −x 合计只有 7 条，即使全部救回，也至少还要救回 #7 的一条。
  - #7 +x 有些可能在进入固定段之前就两种候选都不合法，所以她不把"固定步越界"的风险当作首次失败原因的预测。
- 判定口径：
  - "恢复" = 上面定义的"共同合格"；
  - "最常见的首次失败原因"按上面的首次失败顺序计数，严格最多才算成立；
  - 5 厘米档共同数 = 69 条里的 12 条 + 5 厘米档的恢复数，分母 60。

**P4b 的结果**
- 产出：
  - `runs/demogen/p4b/`：report.md、results.json、equivalence.json、common_manifest.json（P4 的 69 条 + P4b 的 31 条）、accepted/（31）、diagnostic/（13）、日志；
  - `data/cerebel/demogen/pilot_p4b.hdf5`：只放恢复的 31 条，来源信息指向代码提交 eaff358（未提交的改动只有 .gitignore 一行）。
- 代码：
  - `cerebel.demogen.pause`（纯 numpy：PauseSchedule、offset_at、pause_segments）；`labels.command_at`；`Replayer.run_adaptive` / `controller_pose`；
  - P4 的重放后筛选整理成 `p4_judge`（P4 与 P4b 共用，P4 的路径由第 3 步的等价性核对保证不变）；
  - `scripts/demogen.py p4b --phase equiv|rescue --part k --nparts 3 | --report`。
  - 标准核对：golden 10/10、训练冒烟两组逐位相同、pytest 114 项。
- 核对（"不同就停"都没有触发）：
  - 第 2 步：两个阶段各重跑一遍，15 条来源的零偏移参照、#2 demo_35 的 36 条 P95 参照都与 group_DG.json 相同。
  - 第 3 步（等价性）：69/69，每条 28 项、共 1932 项全部相同——暂停 0、补救失败 0、L_act = L、发命令前算的平移候选标签与事后的 delta_labels 逐位相同、
    NPZ 的 12 个数组逐位相同、results 行的 12 个筛选字段相同。
  - 第 4 步：44/44 与附表相同（t_f、L、所在、首次越界步之前的轨迹逐位相同、t_f 上推进候选的平移标签逐位相同、两个候选的 max|a_pos| 相差 ≤ 1e-12）。
    首个决定：暂停 42，两种都不合法 2；那两条的保持候选是 1.0734652360386059、1.0026716861430445（与附表相差 ≤ 1e-15）。
    它们的诊断续跑与 P4 的轨迹逐位相同（12 个数组）。发命令前算的平移候选标签与事后的标签逐位相同 44/44。
  - 第 5 步：恢复的 31 条增量重放 31/31 终态成功，TCP 与绝对模式之差每条最大值的最大 1.3e-5 毫米（排查线 0.1）。
- 主结果：**恢复 31/44**，没达到 ≥ 33 的工程目标（提议，不是验收线）。合并后的共同集合 69 + 31 = 100（物理接受 113 的 88.5%）。
  - 按组：#1 −y 11/11、#1 +x 0/1、#7 +x 2/10、#7 +y 5/9、#2 −x 13/13；按半径 2 / 4 / 5 / 6 / 7 厘米：2/5、9/11、9/13、6/10、5/5。
  - 合并后按半径：34 / 26 / 21 / 12 / 7（P4 共同 32 / 17 / 12 / 6 / 2，物理接受 37 / 28 / 25 / 16 / 7）。5 厘米档 21/60（P4 12）。
  - #7 的 5 厘米 +x、+y：0 → 2（物理接受 6）。
  - 按指令 × 方向（P4 共同 → P4 + P4b；物理接受见"P4 的审阅"）：

    | 指令 | +x | −x | +y | −y |
    |---|---|---|---|---|
    | #1 | 2 → 2 | 7 → 7 | 9 → 9 | 5 → 16 |
    | #7 | 1 → 3 | 7 → 7 | 2 → 7 | 4 → 4 |
    | #2 | 6 → 6 | 6 → 19 | 15 → 15 | 5 → 5 |

  - 来源覆盖 4/5 → 5/5（#1 demo_38 补回）、5/5、5/5；N_eff,src 3.13 → 3.29、2.96 → 3.05、4.23 → 4.58。
- 失败 13 条，全在补救规则这一环（物理重筛、增量重放都是 0），全在 #7 与 #1 +x：
  - 两种都不合法 6（#1 +x 1、#7 +x 5）：都在窗口 1 的第 6~9 步，x 轴（1.06~1.10）；
  - 终点逾期 4（全在 #7 +y）：都在窗口 2，y 轴，所在窗口的余量 1、4、1、1；
  - 固定步越界 3（全在 #7 +x）：都在窗口 1 完成之后、下降接近阶段的第 33~35 步，z 轴（1.002~1.013），这 3 条在 P4 都有 z 轴越界。
  - P4 有窗口外越界的 10 条里补救失败 7；有 z 轴越界的 5 条里恢复 1（#7 demo_28 4 厘米 +x：窗口 1 暂停 12 步之后不再出现 z 轴越界）。
  - 13 条的诊断续跑轨迹全部通过物理重筛（"绝对合格、补救失败" 13：两种都不合法 6、终点逾期 4、固定步越界 3）。
- 暂停：合计 143 次，每条中位 2、最大 12。#1 −y、#7 +y、#2 −x 全在窗口 2，#7 +x 全在窗口 1。
- 配对对照（44 条，P4 → P4b，只描述）：
  - D_p（L = 15）中位 0.64 → 0.63 毫米，（L = max(15, L2)）0.73 → 0.86 毫米；
  - 跟踪误差（每条最大值）中位 18.40 → 17.45 毫米；
  - t_c 时刻 TCP 系下物体位置差，中位 2.60 → 2.60 毫米；
  - 各类穿透几乎不变；接触违规 0 → 0；44 条全部仍物理接受。
- 成本：
  - 等价性：生成重放 69 次、增量重放 69 次；补救：生成重放 44 次、增量重放 31 次；每个阶段另有零偏移参照 15 次、P95 参照 36 次；
  - 两个阶段各 3 份并行，最慢一份的墙钟 149 秒、97 秒。
- 口径：100 是"统一规则"在 P4 固定网格上接受数的下界（187 条物理拒绝没有在新规则下重跑）；不外推 G1 的圆盘抽样。

**P4b 的预测对照**
- Claude（讨论中登记）：
  - 恢复 ≥ 33——不成立（31）；
  - 5 厘米档 ≥ 20/60——成立（21/60）。
- Claude（开跑前补登记）：
  - 恢复 ≥ 33——不成立；
  - 恢复数落在 24~32——成立（31）；
  - #1 −y 与 #2 −x 恢复 ≥ 20——成立（24/24）；
  - #7 +x 最常见的首次失败原因是"固定步越界"——不成立（两种都不合法 5、固定步越界 3、恢复 2）。
- Astra：
  - 恢复 ≥ 33——不成立；
  - 5 厘米档 ≥ 20/60——成立（21/60）；
  - 她的说明"#7 +x 有些可能在进入固定段之前就两种候选都不合法"：有 5 条（第 6~9 步）。

### P4b 的审阅（2026-12-21，Claude 与 Astra 接力共识）

- P4b 通过。G1 从第一步统一用暂停规则，不再维护"原路径 + 补救"两条路径。
- 13 条补救失败，每条第一个越界步的轴（从 `runs/demogen/p4b/diagnostic/*.npz` 逐条读出，核对过）：
  - 两种都不合法 6 条：全在窗口 1，x 轴，t = 6~9（#1 demo_24 尝试 0，t = 7；#7 +x 5 条）；
  - 固定步越界 3 条：全是 z 轴，t = 33~35；
  - 终点逾期 4 条：全在窗口 2，y 轴，t = 61~70。
  - （勘误：审阅记录写成"两种都不合法 5 条"，与总数 13 对不上；按文件逐条读出是 6 条。）
  - 13 条都物理合格，归为"只在绝对模式下合格"。
- 更正（Astra）：P4 有 z 越界的 5 条里，只有 3 条在 P4b 以固定步 z 失败；#7 demo_28 尝试 4 被救回，demo_28 尝试 8 更早在第 8 步以 x 轴"两种都不合法"失败。
  所以不能断言暂停影响不了后面的 z。44 条全部通过物理重筛，只够支持这一次的决定，不等于"暂停没有物理副作用"。
- 100/113 是物理接受集里的共同数；固定网格上的下界是 100/300。

### G1：全量生成（暂停式推进；设计与预测在开跑前写定）

只生成与报告；不做 G2 / G3、不训练、不改默认行为。筛选、标签、暂停规则、实际窗口、诊断续跑全部沿用 P4b，阈值不变；
物理设置不变（MuJoCo 3.8.1 默认设置；D+G：绝对目标、完全同步、G、保持 10 步）。不改 P4 / P4b 的产出与代码路径，不按方向或半径追加请求，不截断任何标签。

**来源与请求表**
- 来源：P3 的 136 条候选来源（#1 48、#7 43、#2 45）。顺序：指令按 #1、#7、#2，同一指令内按 demo 编号升序；来源序号 i = 0…135。
  全部须是训练示教（来源在验证集里就报错）。
- 每条来源预先生成 40 个请求，尝试号 j = 0…39：`rng = numpy.random.default_rng([2026, i, j])`，依次取 u1 = rng.random()、u2 = rng.random()；
  r = 0.070·√u1，θ = 2π·u2，请求偏移 = (r·cos θ, r·sin θ)（基座系，与世界系平行；70 毫米圆盘内按面积均匀）；generation_seed = [2026, i, j]。
- 请求表先整体写成 `runs/demogen/g1/requests.json`，记下 SHA-256；之后执行只读这张表。分片、续跑都不改变请求的顺序与内容。
- 理论：r ≤ 2 / 4 / 5 / 6 厘米的比例 = (r/7)² = 8.2% / 32.7% / 51.0% / 73.5%。

**每条来源的执行**
- 零偏移参照：先做该来源的 D+G 零偏移重放（同 P4），与 `runs/demogen/p26c/group_DG.json` 核对终态、D(15)、落稳与正式重放两个阶段的五类穿透（500 Hz），不同就停。
  零偏移下没有有效抓取的来源走 P95 回退（同 P4，参照来源同样核对）。
- 按尝试号 j = 0、1、… 依次执行：落稳有效性 → 名义窗口能否放下 → 暂停式推进重放（补救失败则诊断续跑）→ 全部筛选（实际窗口）→ 两类标签与分级。
- 每个已执行的请求归入且只归入一类：挪动无效；窗口放不下；物理拒绝；只在绝对模式下合格（物理筛选全部通过，但补救失败）；
  共同合格（物理筛选全部通过，且补救成功，于是全部步的平移、旋转 |a| ≤ 1）。
- 停止规则：共同合格累计到 10 条就停；否则执行完 40 个请求为止；挪动无效、窗口放不下也计入 40；没执行到的请求记为"未执行"，不算拒绝；
  只在绝对模式下合格的不占名额。
- 增量重放：共同合格的示教在增量模式环境里用增量标签重放（同 P4b），要求终态成功，且每条 TCP 与绝对模式之差的最大值 ≤ 0.1 毫米（排查线，超出时停下查来源）。

**存储**
- `data/cerebel/demogen/g1_common.hdf5`：共同合格的示教，格式同 `pilot_p4b.hdf5`（逐帧 n1 / n2、暂停标记、source_frame_id、segment_id、is_interpolated、offset；
  逐条 L1_act / L2_act、暂停次数、source_demo_ids、reference_object_id、reference_pose（源 / 新）、applied_transform、windows、generation_seed、
  sampled_offset、achieved_offset、settle_steps、env_mode、tracking_error_mm；文件级：划分参数，提取文件、划分清单与请求表的 SHA-256，git 提交与 diff，
  generation_config（写明暂停规则与边界 1））。
- `data/cerebel/demogen/g1_absolute_only.hdf5`：只在绝对模式下合格的示教，格式同上，另记补救失败的步、原因与轴。
- `runs/demogen/g1/results.json`：每个已执行的请求一行（来源、尝试号、请求 / 实测偏移、类别、理由、首次非预期接触），外加"未执行"计数。
- `runs/demogen/g1/support.json`（训练支撑点集）：每条指令两类点，世界系水平位置，都带来源与尝试号：
  (a) 原始训练示教中被操作物体第 0 帧的位置；(b) 共同合格示教落稳后 s_0 中被操作物体的位置。
- 按来源写中间结果；续跑时已完成的来源跳过，没完成的来源从头重跑；续跑的结果要与一次跑完逐位相同。已存在的文件不覆盖。

**步骤、预期与"不同就停"**
1. 请求表：136 × 40 = 5440 个请求；核对来源顺序与 P3 候选一致、全部是训练示教、所有 r ≤ 0.070；记下 SHA-256；报请求半径的经验分布对照理论值。
2. 回归（用 G1 的代码路径，固定使用 P4 的请求）：重跑 P4 共同集合的 69 条与 P4b 的 44 条（含 13 条诊断轨迹）。
   预期与 `runs/demogen/p4/accepted/`、`p4b/accepted/`、`p4b/diagnostic/` 里对应文件的共同数组逐位相同（flats、eef_target、delta、commands、offset、tcp、
   grade_pos、grade_rot、segment_id、is_interpolated、n1 / n2、暂停标记；P4 的文件没有后两项时，它们应为"不暂停"）；筛选字段也相同。不同就停。
3. 全量生成：按来源分片并行。零偏移参照不同、或共同合格的增量重放超出排查线就停。
4. 报告，然后停下等审阅。

**报告**（`runs/demogen/g1/report.md`、`results.json`；只描述，不做假设检验）
1. 验收（既定的两关，都按共同合格计）：来源覆盖 C_src,k = 至少有 1 条共同合格的来源数 / N_k（N_k = 48 / 43 / 45，不缩小），要求 ≥ 39 / 35 / 36；
   有效来源数 N_eff,src = (Σ W_i)² / Σ W_i²（W_i = 来源 i 全部共同合格示教的有效窗口数之和，每条贡献 T − 7），要求 ≥ 38.11 / 33.64 / 35.35。
   另报"只在绝对模式下合格"集合、以及两类合并后的这两个数（只描述）。
2. 漏斗：请求 → 已执行 → 落稳有效 → 窗口放得下 → 物理接受 → 共同合格（另列只在绝对模式下合格）；按指令、按来源（含零偏移下是否忠实、是否有效抓取）、
   按半径带 × 方向扇区。半径带按实测偏移 |d_A|：[0,2)、[2,4)、[4,5)、[5,6)、[6,7] 厘米；扇区按实测偏移的方向：8 个 45° 扇区，第一个以 +x 为中心
   （[−22.5°, 22.5°)），逆时针编号；原始示教（偏移 0）单列为"原点"。请求偏移与实测偏移都报；每格同时报示教条数与有效窗口数；"未执行"单列，不算拒绝。
3. 拒绝原因：首次 / 全部可判定两种计数，顺序同 P4b；补救失败按原因、所在窗口、轴分别统计；另报走了 P95 回退的来源数。
4. 逐来源：执行的请求数、各类计数、共同合格数、是否达到 10 条、零偏移下是否忠实 / 是否有效抓取。
5. R²（P1 的定义：x = 被操作物体第 0 帧的水平位置，e = 第一次闭合命令那一步 EefTarget 标签的水平位置；逐轴带截距回归 `stats.axis_regression`），
   按指令、按轴分四层：(a) 原始训练示教；(b) P3 筛选后的来源；(c) G1 共同合格（生成示教的 x 取落稳后的 s_0）；
   (d) 按计划采样权重的预计值：(a) 与 (c) 合在一起做加权回归，原始一侧总权重 1 − q_k、生成一侧 q_k（q_k = 0.5），每一侧内部按有效窗口数（T − 7）分配。
   对照门槛（(d) 层，X / Y）：#1 0.579 / 0.725，#7 0.602 / 0.685，#2 0.539 / 0.749。只报告并标注是否达到；这不是 G1 的验收关，G3 再按实际采样核实；
   要和第 2 项的方向统计一起看。
6. 训练支撑：support.json 的点集与每条指令的点数；参照点 = 原始训练示教的被操作物体位置沿 8 个扇区中心方向挪 2 / 5 厘米，
   报告参照点到最近支撑点的水平距离（世界系）的分布，按方向、距离分开。只描述，不设判据。
7. 增量重放：共同合格的终态成功数；TCP 与绝对模式之差（中位、最大）。
8. 成本：各类重放的次数与墙钟时间。
9. 预测对照。口径：只描述；不外推到训练结果；"未执行"与"被拒绝"分开报。

**实现时定下的细节**（任务没有写明）
- 请求表的 SHA-256 另存为 `runs/demogen/g1/requests.sha256`，生成时先核对这张表与记录的哈希相同。
- 中间结果：每条来源一个 `runs/demogen/g1/sources/<i>.json`（最后写，存在即表示这条来源已完成），共同合格与只在绝对模式下合格的轨迹存
  `runs/demogen/g1/npz/{common,absolute_only}/`。没有 `<i>.json` 的来源续跑时从头重跑（覆盖它留下的轨迹文件）。
  续跑的逐位一致性：全部跑完后，另取 2 条来源在单独的目录里从头重跑，逐位比较来源文件与轨迹文件。
- 首次失败原因的顺序：挪动无效 → 窗口放不下 → 补救规则（两种都不合法、终点逾期、固定步越界、旋转越界，按发生的先后）→
  物理重筛（终态失败 → 非目标物体位移 → 接触违规 → 抓取漂移 → 穿透）→ 增量重放失败。补救失败的轴 = 失败那一步 |a| 最大的分量。
- (d) 层的加权回归：加权均值、加权总体方差与协方差（`stats.axis_regression_weighted`，权重相等时与 `axis_regression` 相同）。
- 扇区：θ = atan2(dy, dx)，第 k 个扇区 = ⌊((θ + 22.5°) mod 360°) / 45°⌋；半径带的最后一档包含实测偏移略超过 7 厘米的（单独计数）。
- 训练支撑的最近距离：对 (a) ∪ (b) 算；另报只对 (a) 的作对照。

**预测（原文）**
- Claude（开跑前登记）：
  1. 三条指令的来源覆盖都过线（≥ 39 / 35 / 36）：约 85%。
  2. 三条指令的 N_eff 都过线：约 75%；如果有不过的，最可能是 #7。
  3. 共同合格总数落在 950~1200：约 55%。
  4. #7 达到 10 条共同合格的来源比例，低于 #1、#2 各自的比例：约 80%。
  5. #7 的共同合格里，实测偏移落在 +x 扇区（以 +x 为中心的 45° 扇区）的占比 < 1/16（均匀时是 1/8）：约 60%。
  6. 第 4 节第 5 项 (d) 层的 6 个 R²（指令 × 轴）全部达到门槛：约 80%。
     理由：接受后的偏移偏向小半径，每轴附加方差估计比计划的 612.5 mm² 低约四分之一；
     按 P1 的 V、C、Var(e) 代入 R′² = (C + D)² / ((V + D)(Var(e) + D)) 推算，仍在门槛之上。
- Astra：未登记。
- 判定口径：按上面"报告"的定义计算；"过线"按第 1 项。（预测里的"第 4 节第 5 项 (d) 层"即上面"报告"的第 5 项 (d) 层。）

**G1 的进度：步 3 在增量重放排查线上停下（2026-12-21，等决定）**
- 代码：`scripts/demogen.py g1 --step requests | regression | regression_merge | run | report`（提交 50b1458）；`stats.axis_regression_weighted`。
  标准核对：golden 10/10、训练冒烟两组逐位相同、pytest 115 项。
- 步 1：请求表 5440 个，来源顺序与 P3 候选一致、全部是训练示教，r 最大 69.990 毫米；SHA-256 `569b5f14bf98045c28e03813e558a0519c2c6093c7a58df4deda30cebc825f88`
  （`sha256sum` 独立核对相同）。r ≤ 2 / 4 / 5 / 6 厘米：经验 8.9% / 33.0% / 52.2% / 73.4%，理论 8.2% / 32.7% / 51.0% / 73.5%。
- 步 2：回归 113/113 逐位相同（每条 28 项：12 个数组 + n1 / n2 / 暂停标记、12 个筛选字段、类别）；类别共同合格 100、只在绝对模式下合格 13，与 P4 / P4b 相同。
- 步 3（16 份并行）：7 份各在一条共同合格示教的增量重放上超出 0.1 毫米排查线后停下（都终态成功），其余 9 份随即手动停下；
  已完成 47 条来源（#1 20、#7 17、#2 10），共同合格 410 条。超线的 7 条（TCP 与绝对模式之差的最大值）：
  #1 demo_0 尝试 2 0.12、#1 demo_19 尝试 6 0.11、#7 demo_32 尝试 7 1.30、#2 demo_5 尝试 13 0.20、#2 demo_17 尝试 38 0.11、
  #2 demo_24 尝试 10 0.12、#2 demo_44 尝试 3 5.98 毫米。
  - 已完成来源里的 410 条共同合格：每条最大差的中位 6.3e-7 毫米、P99 0.0074、最大 0.051 毫米；> 0.01 毫米的 4 条。
- 偏差来源的诊断（`runs/demogen/g1/diag/`：`diag_delta.py`、`delta_replay_cases.jsonl`；只读，确定性地重新生成这 7 条轨迹）：
  - A（G1 的增量重放）对原绝对重放：离桌之前 TCP 最大差 ≤ 7e-7 毫米（第 1~2 步起只有约 1e-12 米的舍入差：p + 0.05·((g − p)/0.05) ≠ g）；
    差在搬运与释放的接触阶段放大，释放之前最大 2.2e-4 ~ 1.04 毫米，释放之后 0.11 ~ 5.98 毫米。
  - B（同样的绝对命令、同样从 s_0 重新起步：setup_mid、G、qacc_warmstart = 0）对原绝对重放：4/7 条也在同一时段放大到 0.11 ~ 0.68 毫米
    （离桌前逐位相同；demo_44、demo_5 的 B 几乎不变，A 仍放大）。
  - 判读：增量标签本身没有错（离桌前逐位级一致）；超线来自舍入级的差（标签表示的舍入、重新起步时的隐藏状态）在接触阶段被放大。
    0.1 毫米排查线来自 P4 的 69 条（最大 0.0146 毫米）；样本到上千条后，这个尾部就会出现。
- 待定：排查线怎么改（如只在离桌前或释放前检查、与 B 对照、改为只报告），以及超线的示教归入哪一类。决定之前不续跑。
  已完成的 47 条来源都通过了 0.1 毫米排查线，不受放宽的影响；没完成的来源续跑时从头重跑（`npz/` 里有它们留下的 28 个共同合格文件，续跑时会被覆盖或不被引用）。

**G1 停下点的审阅（2026-12-21，Claude 与 Astra 接力共识）**
1. 性质：这是**看过 7 例之后的协议修订**。
   - 原来的"增量重放全程 TCP 差 ≤ 0.1 毫米"是 P4b 定的排查线，它触发后按设计停下了。
   - 诊断没有发现标签错误。修订后的判据不声称满足原线；原线下的结果另做敏感性分析（见下面"报告"的第 3 项）。
2. 订正（对 `runs/demogen/g1/diag/delta_replay_cases.jsonl` 核对过）：
   - B（同样的绝对命令从 s_0 重新起步）对原绝对重放，严格 > 0.1 毫米的是 3/7：#2 demo_24 0.107、#2 demo_17 0.108、#7 demo_32 0.677。
     不是上面写的"4/7"。
   - A 对原绝对重放在 t < t_r 就已经 > 0.1 毫米的有 3 条：#2 demo_44 0.119、#7 demo_32 1.04、#2 demo_17 0.109。
     放大在搬运段就已发生，不只在释放之后。
   - diag 里 first_tcp_gt 的键单位是米：
     - 7 条第一次 > 1e-12 米都在 t = 1~2（标签表示的舍入，p + 0.05·((g − p)/0.05) ≠ g）；
     - 第一次 > 1e-9 米（1e-6 毫米）在 t = 63~102，都在 t_lift 之后。
   - B 在离桌前也不是逐位相同（最大 4.7e-13 ~ 6.8e-11 毫米）。
   - 下标约定：TCP[t] 是第 t 步执行前；物体位置数组的下标 t 是执行后的 s_(t+1)。不能凭同一下标断言谁先偏离。
3. 修订后的判据。只改增量重放的判据；请求表、顺序、10 / 40、全部筛选与阈值、存储格式都与 G1 原设计相同。
   - 记号：
     - O = 原绝对模式重放，即生成轨迹本身；训练用它的状态和两套标签；O 的终态谓词必须成立（本来就在筛选里）。
     - A = 增量模式环境里，用增量标签从 s_0 开环重放（同 G1 现有的增量重放）。
     - B = 同样的绝对命令，从 s_0 重新起步（setup_mid、G、qacc_warmstart = 0，与 diag_delta.py 的 B 相同），只在被联合标记的示教上做。
     - 阶段：t < t_lift、[t_lift, t_r)、t ≥ t_r（来源的事件时刻）。TCP 用执行前的下标，被操作物体位置用执行后 s_(t+1) 的下标。
   - 硬停（任何一条不符就停下汇报）：
     1. 原有的硬停：回归；每条来源的零偏移参照与 P95 参照（与 group_DG.json 核对）。
     2. O 的逐帧局部检查：用 O 每一步执行前控制器读到的 grip site 位姿 (p_c, R_c) 与增量标签 a 正向重建——
        p̂ = p_c + 0.05·a_pos；R̂ = Exp(0.5·a_rot)·R_c，a_rot 三维恰好全为 0 时 R̂ = 上一步的目标朝向（第 0 步用保持结束时控制器的目标朝向）——
        与 O 读回的 goal_pos / goal_ori 比较。要求：位置差 ≤ 1e-12 米、朝向差 < 1e-6 弧度（容差沿用 EefTarget 1a）；全部为有限值；
        平移、旋转每一分量 |a| ≤ 1；夹爪维等于命令的夹爪维。
     3. A 的逐帧局部检查：同上，但用 A 自己每一步执行前控制器读到的位姿、实际送入的动作、A 读回的 goal_pos / goal_ori；
        零旋转时沿用 A 自己上一步的目标朝向，第 0 步用 A 同步后的目标朝向。容差同上。不拿 A 在分叉状态上的目标去和 O 的目标比。
     4. 离桌前的早期分叉：t < t_lift 的任一步，A 对 O 的 TCP 差 > 0.1 毫米就停。这是早期异常的排查，不改变分类；迄今的最大值约 7e-7 毫米。
   - 联合标记（不停、不剔除，不改变分类与 10 / 40 的计数）：A 终态失败，或全程任一步 A 对 O 的 TCP 差 > 0.1 毫米，
     或全程任一步被操作物体位置差 > 0.1 毫米。被标记的逐条补做 B，报告 A/O、B/O、A/B 三组对比：终态是否成功、每个阶段的 TCP 最大差
     与物体最大差、第一次超过 1e-12、1e-9、1e-6、1e-4 米的步（注明下标约定）。B 只在被标记的子集上做，不据此推断 A 与 B 整体的优劣。
   - 事后复审触发（G1 做完后的审阅门槛，不是运行中停下）：某条指令的联合标记 > 该指令共同合格数的 5%，或出现任何 A 终态失败，
     审阅时逐例复审。5% 是看过 7 例后定的复审触发器，不是验收线。G1 做完一律停下等审阅，不自动进入 G2。
4. 步骤、预期与"不同就停"：
   1. 代码与回归：增量重放加上局部检查、早期分叉检查、联合标记与 B 诊断，生成路径不动；重跑 G1 步 2 的回归（113 条，固定 P4 的请求），
      预期 113/113 逐位相同、O 与 A 的局部检查全部通过；标准核对（golden 10/10、训练冒烟两组逐位相同、pytest 全过）。
   2. 7 例与正常对照：7 例 = 上次超线的 #1 demo_0 尝试 2、#1 demo_19 尝试 6、#7 demo_32 尝试 7、#2 demo_5 尝试 13、#2 demo_17 尝试 38、
      #2 demo_24 尝试 10、#2 demo_44 尝试 3；正常对照 9 条 = 每条指令在已完成的 47 条来源里按来源序号、尝试号排序的前 3 条共同合格示教。
      预期：16 条的 O、A 局部检查与早期分叉检查全部通过；7 例全部被联合标记；7 例 A/O、B/O 的各项数值与 delta_replay_cases.jsonl 逐位相同。
   3. 补核已完成的 410 条：用存档的生成轨迹重跑 A，不重新生成。预期：旧指标（A 终态、TCP 差）逐位复现；O、A 局部检查与早期分叉检查全部通过；
      报告其中被联合标记的条数（Astra 读到至少 5 条物体末帧差 > 0.1 毫米），并对它们补做 B。
   4. 续跑：没完成的 89 条来源从头重跑，分片并行（含上次停下的 7 份里的来源；那 7 例会重新生成，数值应与 diag 逐位相同）。
      上次中断留下的孤立 NPZ 不入库、不被清单引用。只有硬停才停。
   5. 报告，然后停下等审阅。
5. 报告（`runs/demogen/g1/report.md`、`results.json`；只描述，不做假设检验）：
   1. G1 原设计的全部报告项不变；预测对照 = G1 原有的 6 条 + 下面新登记的 2 条。
   2. 联合标记：按指令计数（分母 = 该指令的共同合格数），逐条列出触发原因与 A/O、B/O、A/B 的各项；标出触发事后复审的指令。
   3. 敏感性（同一批已执行的请求，不补抽），对每一版重算来源覆盖、N_eff、R² 四层、漏斗里的共同数：
      版本一去掉"原线不符者"（A 终态失败，或全程 TCP 差 > 0.1 毫米）；版本二去掉全部联合标记者（再加上物体差 > 0.1 毫米）。
      任何一版让验收结论翻转（某关由过变不过，或反之），在报告开头写出并提交审阅。
   4. 局部检查的汇总：O 与 A 的位置、朝向最大差，零旋转沿用的步数，有限值与边界的核对结果。
   5. 不用被停止规则截断的样本估计联合标记率：上次停下时的 7 / (410 + 7) 不作为比率。
   6. 口径：只描述，不外推到训练结果；"未执行"与"被拒绝"分开；写明判据是看过 7 例之后修订的。
6. 实现时定下的细节（任务没有写明）：
   - 局部检查的位置差按每步的欧氏距离；零旋转时沿用的"上一步目标朝向"取读回的 goal_ori[t − 1]（不取重建值）。
   - 第 3 步补核时，O 的 R_c 由存档的 s_t 设回仿真、forward 后读 grip site 得到（与记录器第 0 个子步、控制器 set_goal 读到的是同一个量）；
     同时读出的 p_c 要与存档的 TCP 逐位相同，第 2 步另核对它与记录器的 tcp_mat 逐位相同。410 条的零旋转步数都是 0，
     不需要"保持结束时的目标朝向"。
   - B 每次新建一个绝对模式的重放器（同 diag_delta.py）。
   - 续跑前把上次中断留下的孤立 NPZ（共同合格 28 个、只在绝对模式下合格 10 个）移到 `runs/demogen/g1/npz_orphans/`（不删）；
     续跑重新生成的同名轨迹与它们逐数组比较，作为续跑确定性的附加核对。原设计的续跑核对（另取 2 条来源在单独的目录里从头重跑、逐位比较）照做。
   - 新的产出写新文件：补核 `recheck/`、第 2 步 `check16.json`、续跑日志 `logs/resume_part*.log`；已完成 47 条来源的 `sources/*.json`、
     上次的日志与 `diag/` 原样保留。报告里这 47 条来源的联合标记与 A/O 指标取自补核，其余取自续跑。
7. 预测（开跑前登记，原文）：
   - Claude：三条指令的联合标记都 ≤ 该指令共同合格数的 5%：约 55%；全部续跑中至少出现 1 条 A 终态失败：约 40%；G1 原有的 6 条预测保留不变。
   - Astra：未登记。

**续跑的进度：在离桌前早期分叉的硬停上停下（2026-12-21，等决定）**
- 代码：提交 4af6330（`g1 --step regression --tag _rev | check16 | recheck | recheck_merge | resume_check`；报告的新段落还没运行）。
- 步 1：回归 113/113 逐位相同（`regression_rev.json`）；100 条共同合格的 O、A 局部检查全部通过（O 位置差最大 6.9e-18 米、朝向差 1.4e-8 弧度；
  A 位置差 0、朝向差 2.4e-8 弧度）；离桌前最大差 1.6e-6 毫米；没有被联合标记的。标准核对：golden 10/10、训练冒烟两组逐位相同、pytest 115 项。
- 步 2（`check16.json`）：16/16 核对通过；7 例全部被联合标记（都是 TCP 差与物体差 > 0.1 毫米），A/O、B/O、A/B 的各项与 delta_replay_cases.jsonl 逐位相同；
  9 条对照与存档的 row 字段、轨迹数组逐位相同，都没被标记；forward 读出的 R_c 与记录器的 tcp_mat 16/16 逐位相同。
- 步 3（`recheck/recheck.json`）：410 条的旧指标逐位复现；forward 读出的 p_c 与存档 410/410 相同；O、A 局部检查 410/410；离桌前最大差 6.6e-6 毫米；
  A 终态失败 0；联合标记 6 条，都是物体差 > 0.1 毫米：#7 demo_16 j21，#2 demo_23 j14、j22，demo_32 j2、j8，demo_42 j26（#1 0/170、#7 1/143、#2 5/97）。
- 步 4（16 份并行；续跑前把孤立轨迹 38 个移到 `npz_orphans/`）：完成 53 条来源（共同合格 423 条，A 终态失败 0，联合标记 12 条，离桌前最大差 0.058 毫米），
  之后 #7 demo_10（来源 58）尝试 13 触发硬停"离桌前早期分叉"：t < t_lift 时 A 对 O 的 TCP 差 0.145 毫米（t_c = 45，t_lift = 58；第一次 > 1e-4 米在 t = 47）。
  我停掉了其余 15 份。已完成 100/136 条来源，还剩 36 条（含来源 58）。
- 诊断（`diag/diag_hardstop.py`、`diag/hardstop_demo10_j13.json`；只读）：
  - O、A 的局部检查都通过；A、B 终态都成功。离桌前的最大差：A/O 0.145、B/O 0.137、A/B 0.073 毫米。
  - TCP 下标 t = 45（第 44 步执行之后）A、B 对 O 同时从 ≤ 3.3e-7 毫米跳到 0.0515 毫米，A 对 B 只差 3.3e-7 毫米；此时物体差为 0，两指开度 79.7 毫米（还没合拢）。
  - 第 44 步（t_c − 1）从第 1 个子步起**手掌撞上碗**（#7 的放置目标），穿透 3.8~3.9 毫米；这一步手掌–碗的接触行数 O 81、A 与 B 都是 77。
  - 判读：分叉来自"从 s_0 重新起步"与原重放之间舍入级的差异，被离桌前的手掌–碗撞击放大；A 与 B 同样分叉，与增量标签无关。
    这类撞击在现有筛选下是允许的（在过渡窗口之外，放置目标的穿透不超过来源 + 1 毫米）。
- 部分确定性核对（只读）：已重新生成的孤立轨迹 25/38 与上次逐数组相同；来源 77 在 `rerun_check/` 从头重跑，与续跑的来源文件、11 个轨迹文件逐位相同
  （来源 130 的续跑没完成，待比）；已重新生成的 3 例（#1 demo_0 j2、#1 demo_19 j6、#7 demo_32 j7）与 diag 逐位相同。
- 待定：离桌前早期分叉的范围怎么定（如只查到 O 里机器人第一次碰到非机器人刚体之前、或 t < t_c；A/B 一致而 A/O、B/O 同样分叉时降为联合标记），
  以及来源 58 怎样续跑。决定之前不续跑。

**G1 续跑离桌前分叉的审阅（2026-12-21，Claude 与 Astra 接力共识）**
1. 性质：这是**第二次看到个案之后的协议修订，也是 G1 里的最后一次**；写入之后判据冻结。
   - 原来用 t_lift 当"无接触期"的代理。#7 demo_10 尝试 13 在 t_c − 1 发生手掌撞碗，证伪了这个代理；改用 t_c 也会漏掉这种提前的碰撞。
2. 新的早期分叉硬停。只改它的时间边界；请求表、顺序、10 / 40、全部筛选与阈值、局部检查、联合标记、B 诊断、两版敏感性、5% 复审触发都不变。
   - 接触边界 k：在 O 的**正式重放**中（不含落稳段）遍历每个策略步的全部仿真子步，找第一个"两端恰有一端属于机器人集合 {arm, palm, finger_l, finger_r}、
     另一端是任何非机器人刚体（被操作物体、放置目标、其他物体、设施、桌面及其余）"的接触对；它所在的策略步就是 k（零基，相对正式重放的第一步，即减去 step0）。
     机器人自碰、环境与环境之间的接触不算；没有这样的接触时 k = ∞；接触记录缺失或步号对不齐就停。
   - 下标：TCP[t] 是第 t 步执行前的值，所以 t ≤ k 的 TCP[t] 还在第一次接触之前，t ≥ k + 1 才可能受接触影响。
   - 判据：
     - 存在 t ≤ k 且 t < t_lift，使 A 对 O 的 TCP 差 > 0.1 毫米 → 硬停（无接触段的早期分叉）；
     - 第一次 > 0.1 毫米发生在 t > k 且 t < t_lift、局部检查等全部通过 → 不停，记为"接触后早期分叉"：属于联合标记，按联合标记的规则补 B；
       每一例都必须在 G2 前逐例复审，不受 5% 限制；
     - t < t_lift 的 A 对 O 的 TCP 差 > 0.1 毫米，不论属于哪一类，都逐条做专项诊断：O、A、B 各自第一次外界接触的步、子步、接触对象类别；
       超线之前的接触记录与穿透；A 或 B 比 O 更早接触、或接触对象不同，都如实报告；不能用 A 或 B 自己更早的撞击替 O 豁免；时间先后不等于因果。
   - 其余硬停不变：回归、零偏移参照、P95 参照；O 与 A 的逐帧局部检查；非有限值；确定性核对。
3. 冻结之后：如果再触发任何硬停，就查代码、状态恢复与观测对齐；查不清就停下，交给 Jingqi 审定，不再加例外。
4. 本例的解释不推广：现有证据与"共同的起步扰动被碰撞放大"相容，但不能说 A、B 全程等同，也没有锁定唯一的误差来源。
5. 步骤、预期与"不同就停"：
   1. k 的纯函数与单元测试（t = k 与 t = k + 1 的判定；无接触 k = ∞；机器人自碰不算；物体与桌面不算；两指与被操作物体算；落稳段不算；
      接触记录缺失或步号对不齐报错）；标准核对。
   2. 固化 #7 demo_10 尝试 13 的子步证据（只读；重新生成 O、A、B，开记录器，不入库）：从原始子步核验 k（不写死 44），
      O、A、B 各自第一次外界接触与接触行数（之前的诊断：O 81 行，A、B 各 77 行）；这次碰撞是否符合现有筛选；
      O、A、B 的各项与 hardstop_demo10_j13.json 逐位相同（离桌前最大差 A/O 0.145、B/O 0.137、A/B 0.073 毫米；TCP[45] 的 A/O、B/O 约 51.5 微米；
      第一次 > 1e-4 米在 t = 47）。只有核验出的 k < 47 时本例才是"接触后早期分叉"，否则仍是硬停。
   3. 回归（113 条，固定 P4 的请求）：113/113 逐位相同，局部检查全部通过，没有早期分叉。
   4. 剩下的 36 条来源从头重跑（含来源 58）。已完成的 100 条来源（833 条共同合格）不重跑、不重算 k：它们都满足原来更严的离桌前线（最大 0.058 毫米），
      在新规则下分类不变。确定性核对：来源 130 与之前未完成的续跑留下的部分逐数组对照；npz_orphans/ 里还没比过的 13 个重新生成后逐数组对照；
      7 例里还没核过的 4 例（#2 demo_5 尝试 13、demo_17 尝试 38、demo_24 尝试 10、demo_44 尝试 3）与 delta_replay_cases.jsonl 逐位对照；
      来源 58 尝试 13 与步 2 的结果逐位相同。只有硬停才停。
   5. 完整报告：G1 原设计的全部报告项；联合标记（"接触后早期分叉"单列，每例附 k、第一次超线的步与专项诊断；事后复审 = 联合标记 > 5%、任何 A 终态失败、
      任何接触后早期分叉）；两版敏感性；局部检查汇总、k 的分布（按指令：中位、范围、无接触的条数）、确定性核对；
      协议修订的记录（原 0.1 毫米全程线、第一次修订、第二次修订：触发个例与修订前后受影响的条数）；预测对照（原有 6 条 + 第一次续跑的 2 条 + 这次的 2 条）。
6. 实现时定下的细节（任务没有写明）：
   - k 的纯函数 `cerebel.demogen.replay.contact_boundary(rec, step0, T)`（只用 numpy），返回 int 或 math.inf；"步号对不齐"= 正式重放的策略步不是恰好
     0…T − 1、或某一步的子步不是 0…24、或接触行指向不存在的子步。记录里 k = ∞ 写成 null。
   - 每个执行了重放的请求都记 k（不只共同合格）；已完成的 100 条来源没有 k。
   - "接触后早期分叉"作为联合标记的第 4 种触发原因记进 flag_reasons（这类示教全程 TCP 差也 > 0.1 毫米，同时也带那一条）。
   - 冻结之后的硬停记录写到 `runs/demogen/g1/hardstops_rev2/`（不覆盖已有文件）；步 2 的证据写到 `runs/demogen/g1/case_demo10_j13/`（不入库）；回归的后缀 `_rev2`。
   - 第二次续跑前，把第一次续跑被停掉时留下的未完成来源的轨迹移到 `npz_orphans2/`（不删），重新生成后逐数组比较。
   - 第二次续跑的来源记录另有 `"criterion": "rev2"`；来源 130 与 `rerun_check/`（第一次修订的代码跑的）比较时，去掉这次新增的字段（k、早期分叉的诊断、criterion）。
7. 预测（开跑前登记，原文）：
   - Claude：剩下 36 条来源里，至少再出现 1 例"接触后早期分叉"：约 60%；#2 的来源覆盖最终过线（≥ 36/45）：约 85%。
     G1 原有的 6 条、续跑时登记的 2 条保留不变。
   - Astra：未登记。

**G1 的结果（2026-12-21；第二次修订之后、判据冻结；等审阅）**
- 代码：提交 7c0107e（`replay.contact_boundary` 等纯函数与测试；`g1 --step case_demo10 | resume_check | report`）。产出：`runs/demogen/g1/` 的 report.md、results.json、support.json、
  case_demo10_j13/、resume_check.json、regression_rev2.json；`data/cerebel/demogen/g1_common.hdf5`（1122 条，SHA-256 `7535c958cf30a380e7e65879e262950b38f7add3a88f28949526f92faaea6563`）、
  `g1_absolute_only.hdf5`（301 条，`ef900ff661dc28645136620720d5ce6c8424814c4708b45cb1aa28e571488fa6`）；来源信息指向 7c0107e，未提交的改动只有 .gitignore 一行。
  报告第一次生成后修了两处文字（复审触发的写法、成本里补上第二次修订的回归与个例固化），重出后两个 HDF5 的 1423 条示教的数据与属性逐个相同。
- 第二次修订的步 1~4：
  - 步 1：k 的纯函数与 7 类单元测试；标准核对 golden 10/10、训练冒烟两组逐位相同、pytest 116 项、28 个脚本导入。
  - 步 2（`case_demo10_j13/`）：k = 44；O、A、B 第一次机器人–外界接触相同，都在第 44 步第 1 个子步、手掌–碗（当时穿透 0.11 毫米）；第 44 步手掌–碗的接触行数 O 81、A 与 B 各 77
    （最大穿透 3.82、3.88 毫米）；按 diag_hardstop.py 重算的各项与 hardstop_demo10_j13.json 逐位相同；第一次超线 t = 47 > k，判为接触后早期分叉。
    超线之前 O 的机器人–外界接触：手掌–碗（第 44~46 步，173 行，最大穿透 5.19 毫米）、左指–桌面（第 46 步，13 行，1.01 毫米）；A、B 相同的两对（169 行 5.24 毫米、14 行 0.93 毫米）。
  - **勘误**（停下记录里"这类撞击在现有筛选下是允许的（在过渡窗口之外，放置目标的穿透不超过来源 + 1 毫米）"）：碰撞在过渡窗口之外（W1 = [0, 9)、W2 = [58, 67)），
    接触规则允许；但穿透筛选只统计两指（finger_l、finger_r）的穿透，手掌–碗的穿透（最大 5.2 毫米）没有任何一项筛选在量。这条示教"放置目标"类的手指穿透在四个阶段都是 0。
  - 步 3：回归 113/113 逐位相同；局部检查 100/100；没有早期分叉；k 在 17~53 之间。
  - 步 4：剩下 36 条来源跑完，没有任何硬停。确定性核对全部逐位相同：孤立轨迹 109/109（停在排查线时留下的 38 个、第一次续跑被停掉时留下的 71 个）；
    7 例 7/7 与 diag；从头重跑的来源 77、130 都相同（第一次续跑被停掉时还没跑到来源 130，所以 130 只与 rerun_check/ 的完整重跑对照）；来源 58 尝试 13 与步 2 相同。
- 验收（按共同合格计，两关都过）：

  | 指令 | 共同合格 | 来源覆盖（要求） | N_eff,src（要求） | 只在绝对模式下合格 | 达到 10 条的来源 |
  |---|---|---|---|---|---|
  | #1 | 376 | 44/48（≥ 39） | 39.29（≥ 38.11） | 88 | 32/48 |
  | #7 | 354 | 40/43（≥ 35） | 37.09（≥ 33.64） | 200 | 30/43 |
  | #2 | 392 | 43/45（≥ 36） | 40.27（≥ 35.35） | 13 | 33/45 |

- 漏斗：请求 5440；已执行 3843、未执行 1597；落稳有效 3177；窗口放得下 2978；物理接受 1423；共同合格 1122（有效窗口 108356）、只在绝对模式下合格 301（27543）。
  - 首次拒绝原因：挪动无效 666、两种都不合法 407、固定步越界 370、终态失败 297、抓取漂移 292、穿透 211、窗口放不下 199、接触违规 125、非目标物体位移 104、终点逾期 49、旋转越界 1。
  - #1 的挪动无效最多（已执行 1429 里 438 个，碗平移后碰到盘子等）。零偏移下不忠实的来源达到 10 条的：#1 0/11、#7 0/6、#2 5/9；走了 P95 回退的来源 4 条（#2 demo_12、19、28、35）。
- R²（(c) G1 共同合格 / (d) 加权 q = 0.5，X / Y；门槛只报告，不是验收关）：#1 0.663 / 0.940、**0.539** / 0.895（X 没过 0.579）；#7 0.843 / 0.870、0.730 / 0.787；
  #2 0.736 / 0.931、0.620 / 0.902。(c)、(d) 都从 HDF5 独立复算过，相同。
- 增量重放（修订后的判据）：A 终态成功 1122/1122；A 对 O 的 TCP 差（每条全程最大值）中位 7.3e-7、P99 0.18、最大 5.98 毫米；物体位置差中位 1e-6、P99 0.72、最大 29.6 毫米；
  离桌前最大 0.14 毫米（就是 #7 demo_10 尝试 13）。逐帧局部检查 O、A 都是 1122/1122（O 位置差 ≤ 6.9e-18 米、朝向差 ≤ 1.8e-8 弧度；A 0、3.5e-8），零旋转步 0。
- 联合标记 31/1122（2.8%）：#1 4/376（1.1%）、#7 10/354（2.8%）、#2 17/392（4.3%）；A 终态失败 0；接触后早期分叉 1（#7 demo_10 尝试 13）。
  事后复审触发的只有 #7（因为有接触后早期分叉；没有指令超过 5%）。#7 demo_32 一条来源有 5 条被标记（尝试 7、8、12、13、14）。
- k（只有第二次续跑的 289 条共同合格有 k）：#7 23 条，中位 43（40~46）；#2 266 条，中位 32（16~51）；记了 k 的 848 个请求都有接触（没有 k = ∞）。
- 敏感性：版本一去掉 18 条（1104）、版本二去掉 31 条（1091），两关的过 / 不过都不变；#1 X 的 (d) 仍不过门槛（0.543、0.542）。
- 协议修订的记录：原线不符的共 18 条（原线下会停）；第一次修订下离桌前超线的 1 条是硬停；第二次修订下它是接触后早期分叉，无接触段的硬停 0。
- 成本：每条来源墙钟中位 76 秒，合计 178 分钟（并行前；两次中断里被停掉的部分没有计入）。
- 预测对照：Claude 1 来源覆盖都过线——成立；2 N_eff 都过线——成立；3 共同合格 950~1200——成立（1122）；4 #7 达到 10 条的比例最低——不成立（#1 0.67、#7 0.70、#2 0.73）；
  5 #7 在 +x 扇区的占比 < 1/16——不成立（33/354 = 0.093）；6 (d) 层 6 个 R² 都过门槛——不成立（#1 X）；7 三条指令的联合标记都 ≤ 5%——成立；
  8 续跑中至少 1 条 A 终态失败——不成立（0）；9 剩下 36 条来源里至少再出现 1 例接触后早期分叉——不成立（0）；10 #2 的来源覆盖过线——成立（43/45）。Astra 未登记。

**G1 的审阅（2026-12-21，Claude 与 Astra 接力共识）**
1. G1 通过：按冻结判据两关都过，三版敏感性都不翻转。不改 q、不过滤 31 条联合标记、不把 301 条只在绝对模式下合格的样本并入共同集合。
2. #1 X 的 (d) 层 R² 没过门槛（0.539 < 0.579）的原因。用请求偏移、按条计，#1 从"已执行 → 挪动有效 → 窗口放得下 → 物理接受 → 共同合格"
   （对 results.json 核对过；方差按总体计）：
   - X 方差：1173 → 704 → 704 → 609 → 503 mm²（计划值 70² / 4 = 1225）；
   - +x 扇区计数：175 → 47 → 47 → 28 → 12。
   主要在"挪动有效"这一步收窄（碗平移后碰到盘子等），最后的筛选也有贡献；不排除其他解释。
3. #1 的条件式预登记：以 G3 的实际采样权重为准。若 #1 X 仍低于门槛，#1 不触发"已充分扩展仍不能稳定获得跟随"的预设判据，其余照常报告。不事后调 q。
4. G2 的数据规则：
   - 训练状态一律从 O 读，不用分叉的 A / B 轨迹；
   - 增强规则、设施范围、非目标物体清单、S2 来源只用原始训练集；
   - 变体绑定生成示教的键；绝对与增量两种表示共享同一状态与同一版本；
   - 分段验收。
   G2 的第一步是只读的接触审计（见下面"G2 第 0 步"），做完就停审，不批量增强。
5. 预测（开跑前登记，原文）：
   - Claude：
     - 共同合格的 1122 条里，存在 arm / palm 与某个外界刚体对、且"生成 − 零偏移同对同阶段最大穿透 > 1 mm"的示教，占比 ≤ 10%：约 60%；
     - 这个占比在三条指令中 #7 最高：约 55%。
   - Astra：未登记。

**G2 第 0 步：手掌与手臂接触的只读审计（设计在开跑前写定）**
- 只复现与统计：不改 G1 的 HDF5、NPZ、results；不设新的剔除线、不剔除示教；不扩展力的读数（substeps.forces 只给手指）；不做增强、不训练；不改物理设置。
- 复现：G1 物理接受的 1423 条（共同合格 1122 + 只在绝对模式下合格 301）用 G1 的同一条执行路径（`g1_attempt`）与 requests.json 里同一个请求重新生成 O；
  136 条来源的零偏移 D+G 参照用 G1 的同一参照路径（`g1_source_ctx`）。子步记录器开着；结果只写到 `runs/demogen/g2_audit/`（已存在时拒绝运行）。
- 同轨核对（不同就停）：复现的 O 与 G1 存档的 NPZ 逐位相同（flats 全部帧、commands、offset，以及存档里的其余数组）；类别相同；零偏移参照的终态、D(15)、
  两指的五类穿透与 group_DG.json 相同，零偏移忠实、有效抓取、P95 回退与 G1 的来源记录相同；记录器的步号能与落稳段和正式重放对齐。
- 统计（只读记录器的接触数组）：接触对 = 一端是 arm 或 palm、另一端是具体的外界刚体（记刚体名）；角色另报（被抓物体、放置目标、其他物体、设施、桌面，与穿透筛选的五类相同）；
  排除机器人自碰、环境之间的接触；两指的接触另附一份作对照。阶段：落稳（保持的 10 步）、正式重放、W1 = [0, L1_act)、W2 = [t_lift, t_lift + L2_act)（生成示教的实际窗口，
  零偏移参照也按它切）。每条示教、每个刚体对、每个阶段：最大穿透（毫米）、按子步去重后的最长连续段与总子步数（× 2 毫秒）、第一次接触的步与子步、接触段的个数。
  新增 / 已有：同一来源的零偏移参照里同一刚体对、同一阶段是否也有接触；新增的参照深度记 0；深度差 = 生成的最大穿透 − 参照的最大穿透，> 1 毫米只作描述。
  #7 demo_10 尝试 13：第 44~46 步的局部峰值（之前的诊断 O 手掌–碗 5.19 毫米）与全程最大值分开报。
- 报告（`runs/demogen/g2_audit/report.md`、results.json；只描述）：同轨核对；按指令、角色、阶段的接触条数、穿透与时长的分布（中位、P90、P99、最大）、新增与已有；
  按来源的深度差分布；深度差 > 1 毫米的示教与全部新增接触的列表；敏感性（共同合格里去掉"深度差 > 1 毫米"的示教，重算来源覆盖、N_eff、R² 四层、漏斗里的共同数；
  301 条单独报告；只作参考，不是新门槛）；两指接触的对照；预测对照。
- 实现时定下的细节（任务没有写明）：
  - 新的阶段 `scripts/demogen.py g2a --part k --nparts n`、`g2a --report`；不改 G1 的代码。
  - O 的记录器数组在 `g1_attempt` 返回之后从绝对模式的重放器读出（A 用另一个重放器、B 用新建的，都不碰它）；step0 = 记录的策略步数 − T，
    并核对落稳段恰好 10 步、正式重放恰好 T 步、每步 25 个子步。
  - "深度差 > 1 毫米的示教" = 任一 arm / palm 外界刚体对、任一阶段的深度差 > 1 毫米。预测 1 的占比 = 这样的共同合格条数 / 1122；预测 2 按每条指令自己的共同合格数算占比。

**G2 第 0 步的结果（2026-12-21；只读审计，等审阅）**
- 代码：提交 ec35b70（`scripts/demogen.py g2a --init | --part k --nparts n | --report`；G1 的代码没改）。产出：`runs/demogen/g2_audit/` 的 report.md、results.json、
  contacts.jsonl（逐条的接触表）、sametrack.json（同轨核对）、parts/、日志。标准核对：golden 10/10、训练冒烟两组逐位相同、pytest 116 项、28 个脚本导入。
- 同轨核对：1423 条（共同合格 1122、只在绝对模式下合格 301）复现的 O 与 G1 存档的 NPZ 逐位相同（flats、commands、offset 与存档的全部数组），类别、实际窗口相同；
  136 条零偏移参照与 group_DG.json 相同，零偏移忠实、有效抓取、P95 回退与 G1 的来源记录相同；全部记录与"落稳 10 步 + 正式重放 T 步、每步 25 个子步"对齐。
  报告合并时曾按文件名的字典序拼接各份，示教顺序与 G1 不同，"全部共同合格时 R² 与 G1 报告逐位相同"的自检在 #7 上不符（浮点求和顺序）；改成按（来源, 尝试号）排序后通过。
- 外界接触全部来自手掌：手臂连杆一次都没碰到外界刚体；落稳段与 W1 里没有 arm / palm 的外界接触。按刚体对（有接触的示教条数）：手掌–碗 697（#1 被抓物体、#7 放置目标）、
  手掌–酒瓶 405（#2 被抓物体 404，#1 其他物体 1）、手掌–酒架 89（#2 设施）、手掌–柜子底座 29、手掌–柜顶 1（#2 放置目标）。
- 按指令（物理接受；最大穿透毫米，中位 / P90 / 最大；新增 / 已有）：
  - #1 手掌–碗（被抓物体）447/464 条，3.73 / 5.62 / 7.82，全部已有；
  - #7 手掌–碗（放置目标）250/554 条，4.51 / 6.57 / 9.03，新增 33、已有 217；第一次接触多在第 35~45 步（首次闭合前后）；
  - #2 手掌–酒瓶（被抓物体）404/405 条，0.75 / 3.63 / 4.42，全部已有；W2 里新增 43；放置目标 29、设施 89，都 ≤ 0.72 毫米。
- 深度差（生成 − 零偏移参照，同对同阶段）> 1 毫米：123 条示教（共同合格 95、只在绝对模式下合格 28）；共同合格里 #1 11/376、#7 81/354、#2 3/392。
  全部新增接触 122 项（对 × 阶段），涉及 116 条示教。#7 demo_11 的零偏移参照只有 0.08 毫米，生成的到 6~8 毫米；#7 demo_8 新增到 7.9 毫米。
- #7 demo_10 尝试 13：第 44~46 步 O 手掌–碗的局部峰值 5.187 毫米，与 G1 个例固化的值逐位相同；全程最大也是它（第 45 步）。零偏移参照里同一对也有接触（4.99 毫米），这次碰撞算"已有"，深度差 0.19 毫米。
- **敏感性（只作参考，不是新门槛）：共同合格里去掉深度差 > 1 毫米的 95 条之后，#7 的 N_eff 从 37.09 降到 32.93，低于 33.64，验收结论翻转**（来源覆盖 40 → 39，仍过线）；
  #1 38.48、#2 40.21 仍过线。R²：#7 (d) 0.748 / 0.808，#1 X (d) 0.538 仍不过门槛。这几个数从 contacts.jsonl 独立复算过，相同。
- 两指对照（已有筛选在量）：#7 两指–碗（放置目标）77 条，最大 8.72 毫米；两指与被抓物体的深度差 > 1 毫米 #1 8 条、#2 15 条。
- 预测对照：Claude 1 共同合格里深度差 > 1 毫米的占比 ≤ 10%——成立（95/1122 = 0.085）；Claude 2 #7 最高——成立（#1 0.029、#7 0.229、#2 0.008）。Astra 未登记。
- 待审阅决定：#7 手掌–碗的深碰撞（放置目标，最深 9 毫米，深度差 > 1 毫米占 #7 共同合格的 23%）是否需要处理、怎样处理；不在本任务里处理。
