# T 正式训练

## T 正式训练的设计（2026-12-21，Claude 与 Astra 接力共识；开跑前写定）

**范围**
- C1…C6 × 训练种子 0、1、2，共 18 组。每组 100 轮、89,800 步，不截短。配置定义见 [g3.md](g3.md)"G3b 采样器实现与验证的设计"。
- 只训练并验收产物。T 验收后停，不跑评估。
- 只读：G1、g2_dual、g2_fix、g2_obj、原始变体文件、参照 checkpoint 与 `runs/demogen/g3b/`。
- 不改 train_libero.py、采样器与数据。不覆盖已有结果，输出一律用新目录 `runs/demogen/t/`。
- 下一阶段固定使用每组 ep0100.pt 的 EMA 权重，不按 loss 挑选。

**运行版本与工作区**
- 运行版本是紧接本文档提交之后、加入 T 核对工具的那个提交。
  - 文档先于代码提交，所以这里写不进它的提交号。plan 把它写进 plan.json，每组 checkpoint 的 provenance 记下它，结果一节写明。
  - plan 与每次派发前都核对 HEAD 等于运行版本。T 期间不提交、不改任何已跟踪的文件，结果文档等 18 组跑完后再写。
- 工作区允许的 diff：只有 .gitignore 里本地的两条忽略（`Agents/`、`.claude/`），不动、不提交。
  - 按 provenance 的算法（`git diff HEAD --binary`），这份 diff 的 SHA-256 为 0b0cce395f626a82…；
  - 不允许有未跟踪的文件；
  - 每组记录实际 diff（provenance 的 SHA-256 与运行目录里的 git_diff.patch），与 plan 的记录比较。

**参照摘要**（plan 从下列来源读出、重算后写进 plan.json；不符就拒绝）

| 项 | 参照 | 来源 |
|---|---|---|
| states | 3980378d414bac15… | G3b 冒烟日志 smoke_C4.log 的"数据："行；plan 另重算文件 |
| aug | bbe1b6b796022d0b… | 同上 |
| objaug | ac71cb28465f7137… | 同上 |
| g2_dual | 035231d8ed043c1f… | 同上 |
| g2_fix | 334b018a13b8a6df… | 同上 |
| g2_obj | e8563c28b9c80689… | 同上 |
| embeddings | 2cb77612956d573d… | 同上 |
| 划分清单 | bba639e3db39fd0b… | G2F_SPLIT_SHA，与冒烟日志相同 |
| 归一化摘要 C1～C4 | 6e836a1636601872… | runs/demogen/g3b/real.json |
| 归一化摘要 C5、C6 | f8b02b6fc307198f… | 同上 |
| index.json | d2decc7b3584d260… | 文件本身；另把其中 6 × 3 × 100 个逐轮摘要复制进 plan.json |

- 每个配置实际读取的文件（MixSource 的规则）：
  - C1：states、aug、embeddings；C2：再加 objaug；
  - C3：states、aug、g2_dual、g2_fix、embeddings；C4、C6：全部 7 个；
  - C5：states、aug、objaug、g2_dual（只为拟合增量归一化器）、embeddings。

**命令与排队**
- 每组命令与 G3b 冒烟相同，只是不给 --max_steps：

  ```
  python -u scripts/train_libero.py --mix <C> --object_names --seed <s> --out runs/demogen/t/<C>_s<s> --loss_trace runs/demogen/t/<C>_s<s>/trace.jsonl > runs/demogen/t/<C>_s<s>.log 2>&1
  ```

  - python 为 cerebel 环境的解释器，带 PYTHONNOUSERSITE=1；
  - workers 8、save_every 10 用默认值；新路径拒绝与参照不同的超参数（含 amp）。
- 顺序：
  1. C4 s0 先单独跑，连续跑完 100 轮，不中途重启。第 0 轮结束后用 gate 放行，这一轮计入正式预算。
  2. 放行后：种子 0 的 C1、C2、C3、C5、C6；
  3. 然后种子 1 的 C1…C6；
  4. 最后种子 2 的 C1…C6。
  按种子成套排队，中途暂停时已完成的部分仍是同种子内配对的完整一套。
- 并发：1 块 RTX 4090（24 GiB）、32 核、内存 62 GiB，最多两组同时跑。
  - 放行后，第二组（C1 s0）等 C4 s0 完成第 2 轮再派发。这样单跑吞吐有第 1、2 轮作基线（第 0 轮含预热）。
  - 第一次并发的核对：第二组完成第 2 轮时做一次（第 0 轮含数据加载与预热，吞吐用第 1、2 轮）。核以下三项：
    - 显存：并发期间整卡用量的峰值；
    - 内存：MemAvailable 的最低值；
    - 吞吐：两组的合计轮速 Σ 1/每轮秒数，对比 C4 s0 单跑的轮速。每轮秒数按相邻两次 latest.pt 写完的时间差算。
  - 判定规则：显存峰值 ≤ 20 GiB、MemAvailable 最低 ≥ 12 GiB、合计吞吐 ≥ 单跑的 1.1 倍，都满足就保持两组；任何一项不满足，之后改为串行。已在跑的两组照常跑完。
  - T 期间这块卡上不跑别的任务。桌面的 gnome-remote-desktop 常驻约 0.4 GiB，计入整卡用量。accept 的前向在 CPU 上做。
- 资源估计：
  - 每组 11 个 checkpoint（ep0010…ep0100 加 latest，每个约 73.5 MB），18 组约 13.6 GiB；盘上剩 199 GB。
  - 时间以首组完整轮次的实测为准，历史每轮约 11～12 秒。

**核对工具**：`scripts/demogen.py t --step plan | gate | run | check | accept | report`
- 产出放在 `runs/demogen/t/`。plan 建这个目录，目录已存在就拒绝；之后各步的输出文件已存在就拒绝。
- plan：
  - 写下 18 条完整命令、排队顺序、参照摘要（按上表重算）、运行版本与实际 diff；
  - 另记资源：盘、显卡、内存。
- gate（首轮放行）：读 C4 s0 已写完的 checkpoint。
  - 遇到半写文件有限次重试：最多 10 次，间隔 2 秒，并且要等文件大小与修改时间稳定后再读。
  - 允许从后面的 checkpoint 里的累计 mix.epochs 回查第 0 轮。
  - 放行项：
    - mix.epochs[0] 的 epoch = 0、消费 57472、全长摘要等于 index.json；
    - trace 的第 1…898 步连续、loss 有限、学习率逐位等于 cosine_lr(s, 89800, 1000) × 1e-4 的前缀；
    - 常量项（见下面"每轮核对"）全部相符。
  - 写 gate.json。
- 反例测试：开跑前先对 `runs/demogen/g3b/smoke_C4`（第 0 轮只消费 19200）跑 gate，写 gate_smoke_C4.json，必须判不通过。没有这个反例结果时，run 拒绝启动。
- run（排队与逐轮核对）：
  - 按 plan 的顺序派发，训练进程各自成组（单独的进程组）；
  - 每组每轮结束后做 check 的核对，逐轮追加到 checks/<组名>.jsonl；
  - C4 s0 第 0 轮核完即做 gate；
  - 每 10 秒采样一次资源（整卡与逐进程显存、利用率、MemAvailable），写进 resources.jsonl；事件写进 queue.jsonl；
  - 第一次并发的核对写进 concurrency.json。
  - 重启 run 时：已完成的组跳过；进程仍在的组接着核对；其他未完成的组按故障处理。
  - `--retry <组名>`：在 `<组名>_retry1` 从头重跑一次，原目录保留。
- check：对一组已有的轮次做一次同样的核对，只打印、不写文件，供事后复核。
- accept：第 4 节的逐组验收，写 accept.json。
- report：写 report.md、results.json。
- 改了代码就按根 CLAUDE.md 的核对流程（golden、训练冒烟、pytest、ruff）。这些都在 T 开跑前做完，T 期间卡上不跑别的。

**每轮核对**（check；第 e 轮 = 第 e × 898 + 1 … (e + 1) × 898 步）
- 消费记录：mix.epochs[e] 的 epoch = e、消费 57472、全长摘要等于 index.json 对应的那一个。
- trace：
  - 这一轮的 898 步齐全、连续；
  - loss 有限；
  - 学习率逐位等于 cosine_lr(s − 1, 89800, 1000) × 1e-4（第 s 步实际用的学习率）。
- 常量项（每次都从同一个 checkpoint 读，不重算文件哈希）：
  - args：mix、seed、action_space、lr_total_steps = 89,800、max_steps = 0、aug 为空、state_noise = 0、16 个超参数与参照相同、workers 8、save_every 10、out 与 loss_trace 等于计划；
  - mix 记录：
    - 记录项齐全；
    - 配置与种子相符；
    - 数据文件的角色等于该配置的清单，SHA-256 等于参照；
    - 划分清单 SHA-256 相符；
    - 归一化摘要等于参照，并等于 checkpoint 里 policy 与 EMA 归一化缓冲区重算的摘要；
  - provenance：
    - 提交号等于运行版本；
    - diff 的 SHA-256 等于 plan 的记录，没有未跟踪的文件；
    - environment.yml 与命令行等于计划。

**监控、故障与停止**
- 下列情况停下这一组（SIGTERM 它的进程组），暂停派发新组，先查是不是共性问题，然后汇报：
  - 数值非有限；
  - 摘要错配或学习率错配；
  - 数据哈希、划分、归一化摘要或超参数不符；
  - 数据异常。
  已在跑的另一组让它跑完并保留记录，审阅前不验收。
- 基础设施故障（进程被杀、显存或内存不足、掉卡）：
  - 记录原因：返回码、日志末尾、故障时的资源采样。
  - 原因明确并已排除时（例如并发导致显存不足，就改为串行），同配置、同种子在新目录从头重跑，最多一次（`<C>_s<s>_retry1`）。原记录保留，重跑的那组就是正式结果，不在两次之间挑。
  - 原因不明，或重跑后又失败 → 停下汇报。
- 数值故障不重跑、不换种子。
- 不续训：checkpoint 里没有优化器、调度器和随机状态，不能从 latest.pt 接着跑。
- 不按 loss 选模型、改种子或改顺序。

**逐组验收**（accept；不要求权重跨次逐位相同，可复现的锚是消费序列摘要与学习率）
- 消费记录：mix.epochs 有 100 条，第 e 条的 epoch = e、消费 57472，全长摘要逐轮等于 index.json。
- trace：
  - 最后一步 = 89,800，第 1…89,800 步连续；
  - 逐步的 loss 有限，学习率逐步正确；
  - 末行汇总：步数 89,800，验证 loss 与逐指令验证 loss 等于 ep0100.pt；policy、EMA 的权重摘要等于从 ep0100.pt 另算的摘要（按 train_libero.py 的写法另写）。
- 常量项：同每轮核对，另外重算 7 个数据文件的 SHA-256，与参照比较。
- policy 与 EMA 的全部浮点张量有限（含归一化缓冲区）。
- 用 load_policy 读 ep0100.pt（载入的是 EMA），在 CPU 上对一个真实批做一次前向：
  - 真实批取该动作表示验证集的第一批（64 个窗口，顺序固定）；
  - 动作有限，形状为 (64, 16, 动作维数)。
- ep0100.pt 与 latest.pt 按内容比较：policy、EMA 的各张量逐位相同，其余记录项全部相同。两个文件的 SHA-256 各自记录，不要求相等。
- 11 个 checkpoint 齐全（ep0010…ep0100 加 latest）；记录 ep0100.pt 的文件哈希。
- 每轮核对的记录有 100 条且全部通过；进程返回码为 0。

**报告**（`runs/demogen/t/report.md`、results.json；只描述）
1. 运行版本、实际 diff、参照摘要。
2. 首轮放行的结果，以及反例测试。
3. 18 组的验收表：配置 × 种子，逐项通过与否、耗时、并发情况。
4. 每组最终的训练 loss（第 99 轮 898 步的平均）与验证 loss：只记录，不排名，不用于挑选。
5. 中断与重跑：原因、处理、保留的目录。
6. 资源（显存、内存、磁盘）与成本。

口径：只描述，不设新门，不跑评估。

**预测**（Claude）
- 18 组全部验收通过。逐轮摘要与学习率不会错配，G3b 已用同一份采样与调度代码在全预算上核过。
- 单跑每轮约 12～15 秒（训练加验证与存盘），一组约 25 分钟。
- 两组并发时每组变慢，但合计吞吐高于单跑（约 1.3～1.6 倍），显存每组不超过 4 GiB。18 组共约 4～6 小时。
- 磁盘约 13.6 GiB。

**停下点**
- 反例测试判为通过（gate 失效）→ 不开跑，停下汇报。
- 首轮放行不通过 → 全部停下汇报，不再起其他组。
- 上面"监控、故障与停止"的停止条件出现 → 按那一节处理后停下汇报。
- 18 组全部验收通过 → 停下等审阅，不跑评估。
