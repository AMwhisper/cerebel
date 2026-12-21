# 训练、对照模型与备份、来源信息、测试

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

