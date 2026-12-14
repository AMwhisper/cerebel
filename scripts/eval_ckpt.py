"""用更多回合单独评估训练好的 checkpoint，结果比训练中的 20 回合可靠得多。

用法（在项目根目录下）：
    PYTHONPATH=~/cerebel/third_party/diffusion_policy \
    python scripts/eval_ckpt.py --zarr "$ZARR" --ckpt runs/pusht/kp/ep0075.pt runs/pusht/kp/ep0100.pt --episodes 200

可以一次传入多个 checkpoint，也可以用通配符，如 --ckpt runs/pusht/kp/ep*.pt
"""
import argparse, types                                              # 命令行参数、把字典变成属性对象
import numpy as np                                                  # 数值计算
import torch                                                        # 张量与加载 checkpoint
import train_pusht as tp                                            # 同目录的训练脚本：复用 SPECS 和 eval_env，保证评估方式完全一致
from cerebel.policies.diffusion import TransformerDiffusionPolicy   # 策略网络
from cerebel.data.pusht import PushTDataset                         # 用于重建归一化器的结构


def load_policy(path, zarr, dev):                                   # 按 checkpoint 里记录的超参数重建策略
    ck = torch.load(path, map_location="cpu", weights_only=False)   # 读到 CPU，里面有 args 和权重
    a = types.SimpleNamespace(**ck["args"])                         # 训练时的全部超参数
    a.obs = tuple(a.obs)                                            # 观测模态的名字
    policy = TransformerDiffusionPolicy([tp.SPECS[k] for k in a.obs], act_dim=2, n_obs_steps=a.n_obs_steps,
                                        horizon=a.horizon, n_action_steps=a.n_action_steps, d=a.d,
                                        n_enc=a.n_enc, n_dec=a.n_dec, p_drop=a.p_drop,
                                        num_infer_steps=a.infer_steps)  # 和训练时完全相同的结构
    ds = PushTDataset(zarr, train=True, obs_keys=a.obs, horizon=a.horizon,
                      n_obs_steps=a.n_obs_steps, n_action_steps=a.n_action_steps)  # 训练集
    policy.fit_normalizer({k: torch.from_numpy(v) for k, v in ds.stats().items()})  # 先建好归一化器的缓冲区
    policy.load_state_dict(ck["ema"])                               # 再载入 EMA 权重（连同保存的归一化统计量一起覆盖）
    return policy.to(dev).eval(), a, ck.get("epoch", -1)            # 返回策略、超参数、训练到第几个 epoch


def main():                                                         # 入口
    ap = argparse.ArgumentParser()                                  # 命令行
    ap.add_argument("--zarr", required=True)                        # 数据集路径
    ap.add_argument("--ckpt", nargs="+", required=True)             # 一个或多个 checkpoint
    ap.add_argument("--episodes", type=int, default=200)            # 每个 checkpoint 评估多少回合
    ap.add_argument("--seed", type=int, default=0)                  # 固定扩散采样的随机种子，让结果可复现
    args = ap.parse_args()                                          # 解析
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备

    for path in args.ckpt:                                          # 逐个 checkpoint 评估
        policy, a, epoch = load_policy(path, args.zarr, dev)        # 重建并加载
        a.eval_episodes = args.episodes                             # 覆盖评估回合数
        torch.manual_seed(args.seed)                                # 每个 checkpoint 用同样的采样随机性，比较更公平
        score, succ = tp.eval_env(policy, a, dev)                   # 和训练中完全相同的评估流程
        se = np.sqrt(succ * (1 - succ) / args.episodes)             # 成功率的标准误 √(p(1-p)/n)
        print(f"{path}  epoch {epoch + 1:4d}  env {score:.3f}  "
              f"succ {succ:.1%} ± {se:.1%}  ({args.episodes} 回合)", flush=True)  # 打印结果


if __name__ == "__main__":                                          # 脚本入口
    main()                                                          # 运行
