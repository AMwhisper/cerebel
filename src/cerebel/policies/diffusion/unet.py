"""噪声预测网络 ε_θ(A^k, k, O)：输入带噪动作序列、扩散步、观测，输出对噪声的估计。

对应训练流程图第 4 步。结构参照 Diffusion Policy 的 ConditionalUnet1D：

    扩散步 k ──> 正弦编码 ──> MLP ──┐
                                    ├──> 条件向量 c ──> 每个残差块里做 FiLM 调制
    观测 O（2 帧 × 18 维）展平 ────┘

    带噪动作 [B,16,2] ──> 1D U-Net（沿时间轴卷积）──> 预测噪声 [B,16,2]

运行 `python -m cerebel.policies.diffusion.unet` 会检查输出形状、参数量、条件是否真的起作用。
"""
import math

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    """把整数扩散步 k 编码成一个向量（和 Transformer 的位置编码同一个公式）。

    emb_i = sin(k · ω_i) 或 cos(k · ω_i)，ω_i = 10000^(-i / (half-1))
    频率从高到低排列：高频分量区分相邻的 k，低频分量表示 k 的整体大小。
    为什么不直接输入 k 这个数：一个标量太"单薄"，网络很难从中提取丰富的信息。
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, k):                      # k: [B]
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=k.device) / (half - 1))
        args = k.float()[:, None] * freqs[None, :]           # [B, half]
        return torch.cat([args.sin(), args.cos()], dim=-1)   # [B, dim]


class Conv1dBlock(nn.Module):
    """Conv1d → GroupNorm → Mish。卷积沿时间轴进行，捕捉相邻时刻动作之间的关联。

    用 GroupNorm 而不是 BatchNorm：BatchNorm 依赖 batch 的统计量，而扩散训练中
    同一个 batch 里的样本噪声强度差别很大（k 是随机抽的），统计量不稳定。
    """

    def __init__(self, in_ch, out_ch, kernel_size, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),  # 保持序列长度不变
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """带 FiLM 条件调制的残差块：h' = γ(c) ⊙ h + β(c)

    条件向量 c（观测 + 扩散步）通过一个线性层生成每个通道的缩放 γ 和平移 β，
    相当于根据"看到了什么、当前噪声多大"来调节网络这一层关注哪些特征。
    """

    def __init__(self, in_ch, out_ch, cond_dim, kernel_size=5, n_groups=8):
        super().__init__()
        self.out_ch = out_ch
        self.block1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.block2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_ch * 2))
        # 输入输出通道数不同时，残差分支用 1×1 卷积对齐通道
        self.residual_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        # x: [B, in_ch, T]，cond: [B, cond_dim]
        h = self.block1(x)                                            # [B, out_ch, T]
        film = self.cond_encoder(cond).view(-1, 2, self.out_ch, 1)    # [B, 2, out_ch, 1]
        gamma, beta = film[:, 0], film[:, 1]                          # 各 [B, out_ch, 1]
        h = gamma * h + beta              # FiLM：同一个通道在所有时刻共用一组 γ、β
        h = self.block2(h)
        return h + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """沿时间轴的 1D U-Net。

    以 horizon=16、down_dims=(256, 512, 1024) 为例，序列长度和通道数的变化：
        输入        [B,    2, 16]
        下采样 0    [B,  256, 16] → 降采样 → [B,  256, 8]
        下采样 1    [B,  512,  8] → 降采样 → [B,  512, 4]
        下采样 2    [B, 1024,  4]（最后一层不再降采样）
        中间层      [B, 1024,  4]
        上采样 0    拼接下采样 2 的输出 → [B, 512,  4] → 升采样 → [B, 512,  8]
        上采样 1    拼接下采样 1 的输出 → [B, 256,  8] → 升采样 → [B, 256, 16]
        输出        [B,    2, 16]
    "拼接"就是 U-Net 的跳跃连接：把编码阶段的细节直接传给解码阶段。
    horizon 必须能被 4 整除（降采样两次）。
    """

    def __init__(self, action_dim, global_cond_dim, diffusion_step_embed_dim=256,
                 down_dims=(256, 512, 1024), kernel_size=5, n_groups=8):
        super().__init__()
        d = diffusion_step_embed_dim
        self.step_encoder = nn.Sequential(
            SinusoidalPosEmb(d), nn.Linear(d, d * 4), nn.Mish(), nn.Linear(d * 4, d),
        )
        cond_dim = d + global_cond_dim
        block = lambda i, o: ConditionalResidualBlock1D(i, o, cond_dim, kernel_size, n_groups)

        all_dims = [action_dim, *down_dims]
        in_out = list(zip(all_dims[:-1], all_dims[1:]))   # [(2,256), (256,512), (512,1024)]

        self.down = nn.ModuleList()
        for i, (din, dout) in enumerate(in_out):
            is_last = i == len(in_out) - 1
            self.down.append(nn.ModuleList([
                block(din, dout),
                block(dout, dout),
                nn.Conv1d(dout, dout, 3, stride=2, padding=1) if not is_last else nn.Identity(),
            ]))

        mid = down_dims[-1]
        self.mid = nn.ModuleList([block(mid, mid), block(mid, mid)])

        self.up = nn.ModuleList()
        for din, dout in reversed(in_out[1:]):            # [(512,1024), (256,512)]
            self.up.append(nn.ModuleList([
                block(dout * 2, din),                     # ×2：拼接了跳跃连接
                block(din, din),
                nn.ConvTranspose1d(din, din, 4, stride=2, padding=1),   # 序列长度 ×2
            ]))

        self.final = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
            nn.Conv1d(down_dims[0], action_dim, 1),
        )

    def forward(self, sample, k, global_cond):
        """sample: [B, horizon, action_dim]，k: [B]，global_cond: [B, global_cond_dim]"""
        cond = torch.cat([self.step_encoder(k), global_cond], dim=-1)   # 条件向量 c
        x = sample.transpose(1, 2)            # → [B, action_dim, horizon]：Conv1d 要求通道在前

        skips = []
        for res1, res2, downsample in self.down:
            x = res2(res1(x, cond), cond)
            skips.append(x)
            x = downsample(x)

        for res in self.mid:
            x = res(x, cond)

        for res1, res2, upsample in self.up:
            x = torch.cat([x, skips.pop()], dim=1)
            x = res2(res1(x, cond), cond)
            x = upsample(x)

        return self.final(x).transpose(1, 2)  # → [B, horizon, action_dim]


# ======================================================================
# 检查：python -m cerebel.policies.diffusion.unet
# ======================================================================
if __name__ == "__main__":
    from cerebel.config import Config 

    cfg = Config()
    torch.manual_seed(0)
    net = ConditionalUnet1D(
        action_dim=cfg.action_dim,
        global_cond_dim=cfg.obs_dim * cfg.n_obs_steps,     # 2 帧 × 18 维 = 36
        diffusion_step_embed_dim=cfg.diffusion_step_embed_dim,
        down_dims=cfg.down_dims, kernel_size=cfg.kernel_size, n_groups=cfg.n_groups,
    )
    n_params = sum(p.numel() for p in net.parameters())
    print(f"参数量：{n_params / 1e6:.1f} M")

    B = 4
    sample = torch.randn(B, cfg.horizon, cfg.action_dim)
    k = torch.randint(0, cfg.num_train_timesteps, (B,))
    obs = torch.randn(B, cfg.obs_dim * cfg.n_obs_steps)
    out = net(sample, k, obs)
    print(f"输入 {tuple(sample.shape)} → 输出 {tuple(out.shape)}，形状一致？ {out.shape == sample.shape}")

    # 条件真的在起作用吗：只改观测、或只改 k，输出都应该变化
    diff_obs = (net(sample, k, torch.randn_like(obs)) - out).abs().mean()
    diff_k = (net(sample, (k + 50) % cfg.num_train_timesteps, obs) - out).abs().mean()
    print(f"换一个观测，输出平均变化 {diff_obs:.4f}；换一个扩散步，输出平均变化 {diff_k:.4f}")

    # 梯度能否回传到每一个参数
    out.pow(2).mean().backward()
    no_grad = [n for n, p in net.named_parameters() if p.grad is None]
    print(f"没有收到梯度的参数：{no_grad if no_grad else '无'}")