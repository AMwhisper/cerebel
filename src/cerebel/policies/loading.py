"""按 checkpoint 重建策略：build_policy（训练与评估共用，保证结构一致）、load_policy（载入 EMA 权重）、
policy_action_spec（策略的动作空间：控制适配层据此换算）、weights_digest（权重摘要，评估时核 EMA 身份）。

由 scripts/train_libero.py、scripts/eval_libero.py 移来（2026-12 结构重构），运行入口不再互相 import。
"""
import hashlib
import types

import torch

from cerebel.config import Config
from cerebel.control import EEF_TARGET_ACTIONS, LIBERO_OSC_ACTIONS
from cerebel.obs.libero_goal import token_specs
from cerebel.policies.diffusion import TransformerDiffusionPolicy


def build_policy(args, cfg):                                        # 按超参数构建策略（训练与评估共用）
    specs = token_specs(cfg, object_names=getattr(args, "object_names", False))  # 模态定义
    return TransformerDiffusionPolicy(specs, act_dim=cfg.action_dim, n_obs_steps=args.n_obs_steps,
                                      horizon=args.horizon, n_action_steps=args.n_action_steps, d=args.d,
                                      n_enc=args.n_enc, n_dec=args.n_dec, p_drop=args.p_drop,
                                      num_infer_steps=args.infer_steps)


def policy_action_spec(args):
    """策略的动作空间（ControlSpec）。args 是训练时的超参数；旧 checkpoint 没有 action_space，就是 OSC_POSE 的增量动作。"""
    space = getattr(args, "action_space", "eef_delta")
    return {"eef_delta": LIBERO_OSC_ACTIONS, "eef_target": EEF_TARGET_ACTIONS}[space]


def weights_digest(state_dict):
    """权重摘要（核对用；与 train_libero.py 的 weights_digest 同一算法）：按名字排序，名字、dtype、形状与字节都算进去，
    取 sha256 的前 16 位。评估时核"载入后的 EMA 等于训练记录的 EMA"（eval_libero.py --expect_ema）。"""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(f"{k}{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:16]


def load_policy(path, dev):                                         # 按 checkpoint 里的超参数重建策略，载入 EMA 权重
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = types.SimpleNamespace(**ck["args"])                         # 训练时的全部超参数
    cfg = Config(n_obs_steps=a.n_obs_steps, horizon=a.horizon, n_action_steps=a.n_action_steps,
                 action_dim=policy_action_spec(a).dim)
    policy = build_policy(a, cfg)                                   # 与训练时完全相同的结构
    policy.load_state_dict(ck["ema"])                               # 归一化器的缓冲区随权重一起载入
    return policy.to(dev).eval(), a, cfg, ck
