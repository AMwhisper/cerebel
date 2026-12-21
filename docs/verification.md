# 重构核对工具与复现实验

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

