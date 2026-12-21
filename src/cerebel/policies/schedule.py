"""学习率调度：线性 warm-up，然后余弦衰减到 0。

scripts/train_libero.py 的两条路径（旧默认、--mix）与 g3b 的学习率核对（scripts/demogen.py g3b）用这同一份代码：
  第 s 步（从 0 起）optimizer.step 用的学习率 = 峰值 × cosine_lr(s, total, warmup)；
  cosine_lr = (s + 1) / warmup（s < warmup），否则 ½(1 + cos(π · min(1, (s − warmup) / max(1, total − warmup))))。
旧默认路径的 total = epochs × 每个 epoch 的步数；--mix 固定为 cerebel.demogen.sampler.TOTAL_STEPS（与 --epochs 脱钩）。
"""
import math

import torch


def cosine_lr(step, total, warmup):                                 # 线性 warm-up，然后余弦衰减
    if step < warmup:                                               # warm-up 阶段
        return (step + 1) / warmup                                  # 0 → 1
    p = (step - warmup) / max(1, total - warmup)                    # warm-up 之后的进度
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))              # 1 → 0


def lr_scheduler(opt, total, warmup):
    """LambdaLR：每次 sched.step() 之后，下一次 optimizer.step 的学习率 = 峰值 × cosine_lr(已走步数, total, warmup)。"""
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, total, warmup))


if __name__ == "__main__":                                          # 自检：python -m cerebel.policies.schedule
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-4)
    sched = lr_scheduler(opt, 100, 10)
    seen = []
    for s in range(100):
        seen.append(opt.param_groups[0]["lr"])
        p.grad = torch.zeros(1)
        opt.step()
        sched.step()
    assert seen == [1e-4 * cosine_lr(s, 100, 10) for s in range(100)], "学习率与 cosine_lr 不同"
    assert seen[9] == 1e-4 and seen[0] == 1e-4 / 10
    print("policies.schedule 自检通过")
