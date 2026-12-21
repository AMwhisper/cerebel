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

## 工程 CC 的读写规则

- 开工先读本页和[当前进度](docs/current.md)，按[索引](docs/README.md)选读任务涉及的专题。旧代码写的“见 CLAUDE.md”可在索引按原节名查找。
- 实验前把设计、判据和预测写入对应专题，实验后在同一文件追加结果、修订依据和审阅结论。保留先后顺序，区分预登记和事后分析。新专题加入索引。
- 同步更新当前进度中的结论、证据路径、下一步与停止条件。实验正文留在专题。本页限 300 行、40 KB，超出就拆出专题。只用普通链接，不用 @ 导入，docs/ 下不放 CLAUDE.md。

## 环境和核对

`src/cerebel/` 是核心包，`scripts/` 是运行入口，`tests/` 是单元测试，`test/` 是探索脚本。详见[目录结构](docs/layout.md)。

在项目根目录执行 `conda activate cerebel`，只用这个环境（Python 3.10.22，`PYTHONNOUSERSITE=1`）。包已可编辑安装，使用 `from cerebel.xxx import ...`、`python -m cerebel.<模块>`，重定向日志用 `python -u`。`CEREBEL_ROOT` 只影响由 config.ROOT 推出的路径。详见[环境与锁文件](docs/environment.md)。

```bash
python -m pytest tests/
python -m cerebel.runtime && python -m cerebel.upper
python -m ruff check .
```

若终端加载过 ROS，运行 pytest 时加 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`。不用 ruff format。
改代码前读[重构核对工具](docs/verification.md)。保护 `runs/refactor_golden/ref`、`runs/refactor_golden/train_ref` 和 [names、names_s1 对照模型](docs/training.md)及其备份 `~/cerebel_backups/control_models_20261219/`，不得删除或覆盖。使用新目录做对照。

**以后改动时的核对流程**
1. 改之前在当前提交上录参考：`run_golden.sh`，涉及训练时再跑 `train_smoke.sh`。
2. 每个提交之后重录并对比（`check_golden.sh`、`train_trace_diff.py`），默认要求逐步、逐位相同。
3. 只改结构的提交（搬代码、改接口）再加一项：两次短运行的 results.json 去掉输出路径和耗时后，逐字段相同。
4. 有意改变行为的提交：摘要必然不同，改用 50 回合的 `--compare_to` 逐回合对照，把不同的回合和原因写清楚。

## 分层边界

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

## 按任务查阅

- [目录与脚本](docs/layout.md) · [分层与接口](docs/architecture.md) · [运行时](docs/runtime.md) · [上层（大模型）](docs/upper.md)
- [数据与设施摆放](docs/data.md) · [观测与语言](docs/observations.md) · [训练与来源信息](docs/training.md) · [评估](docs/eval.md)
- [示教生成 v2 设计](docs/demogen/design.md) · [主实验计划](docs/demogen/plan.md) · [各阶段与旧实验索引](docs/README.md)
