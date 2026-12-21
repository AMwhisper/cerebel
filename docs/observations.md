# 72 维观测、任务切分、CLIP 与 token 接口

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

