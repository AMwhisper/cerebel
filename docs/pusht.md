# Push-T 基线（遗留）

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

