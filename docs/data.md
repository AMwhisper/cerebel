# 数据流水线、LIBERO 事实、设施摆放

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

