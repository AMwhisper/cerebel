# EefTarget 第 1 步与动作对照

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

