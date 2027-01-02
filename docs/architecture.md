# 分层与接口、坐标系、动作语义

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
- `perception`（快感知，现在只有 V 那一小块，没有入口用）：`place` 只用 numpy，`look` 可以用 torch、transformers；都不载入 LIBERO / MuJoCo、`cerebel.envs`、`cerebel.data`、`cerebel.evaluation`、中间层和上层。眼睛另起进程，只收图、深度、标定、名字。
- W（照眼睛走，`evaluation.see`）在 P 的 `Follow` 外面套一层，把状态里盘子那一行换成眼睛报的，“放好了”接规则乙；中间层照旧只收数值状态，不收图。谓词、接触只给外面的裁判。没有入口用。
- X（认整个形状，`evaluation.shape_run`）是 W 的第二版，只换眼睛里的一条规矩：`perception.shape` 拿开局看全的整个形状去对看得见的那些点，对得上才改位置、才算看清楚了；对形状在眼睛那个进程里做，不多收东西。没有入口用。
- Y（碗也靠看，`evaluation.pair_run`）把碗也换成看的：`perception.pair_look` 一个进程看碗和盘子两样，另收手自己的位姿，好把手的点去掉；别的东西填示教里量好的老地方，所以中间层除了手自己的，一个真位姿都不收。拿在手里的那几步照手补一步，只拿去走，不拿去报。没有入口用。
- Y2（碗也靠看第二版，`evaluation.pair2_run`）接线和 Y 是同一份代码，打开两个默认关着的开关：眼睛打分时没见过的那一面也算对不上；规则乙报的那一步，最新看清的、没有补过的碗自己也要在区域里。没有入口用。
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

