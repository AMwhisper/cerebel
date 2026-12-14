"""DDPM 噪声调度器：扩散过程的全部数学，不含任何神经网络。

下标约定（和 diffusers / LeRobot 一致）：
    代码里的步数 k 取 0, 1, ..., K-1，对应推导里的第 k+1 步。
    k = 0     → 只加了一点点噪声
    k = K-1   → 几乎是纯噪声
    数组 alphas_cumprod[k] 就是推导里的 ᾱ_{k+1}。

运行 `python tests/reference/ddpm_minidp.py` 会执行三项数学自检。
"""
import math

import torch


class DDPMScheduler:
    def __init__(self, num_train_timesteps=100, clip_sample=True, clip_sample_range=1.0):
        self.K = num_train_timesteps
        self.clip_sample = clip_sample
        self.clip_sample_range = clip_sample_range

        # ---- 余弦调度（squaredcos_cap_v2）：先设计 ᾱ 的形状，再反推出每一步的 β ----
        # ᾱ(t) = cos²( (t + s) / (1 + s) · π/2 )，t ∈ [0, 1]，s = 0.008 防止 t=0 处 β 过小
        def alpha_bar(t):
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

        # 由 ᾱ_k = ᾱ_{k-1} · (1 - β_k) 得 β_k = 1 - ᾱ_k / ᾱ_{k-1}；cap：β 最大取 0.999
        betas = [min(1 - alpha_bar((i + 1) / self.K) / alpha_bar(i / self.K), 0.999)
                 for i in range(self.K)]

        self.betas = torch.tensor(betas, dtype=torch.float32)       # β_k
        self.alphas = 1.0 - self.betas                              # α_k = 1 - β_k
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)     # ᾱ_k = α_1 α_2 ... α_k
        # ᾱ_{k-1}：第一步之前什么噪声都没加，所以补一个 1
        self.alphas_cumprod_prev = torch.cat([torch.ones(1), self.alphas_cumprod[:-1]])

    @staticmethod
    def _expand(coef, k, x):
        """取出第 k 步的系数，并把形状扩展成能和 x 逐元素相乘的样子。

        coef: [K]，k: [B]，x: [B, ...]  →  返回 [B, 1, 1, ...]
        """
        out = coef.to(x.device)[k]
        return out.view(-1, *([1] * (x.dim() - 1)))

    # ==================================================================
    # 前向过程：训练时用（对应训练流程图第 3 步）
    # ==================================================================
    def add_noise(self, x0, noise, k):
        """闭式解：x_k = √ᾱ_k · x0 + √(1-ᾱ_k) · ε

        x0:    干净数据，[B, horizon, action_dim]
        noise: ε ~ N(0, I)，形状同 x0
        k:     每个样本各自的扩散步，[B]，整数
        """
        sqrt_ab = self._expand(self.alphas_cumprod.sqrt(), k, x0)
        sqrt_1m_ab = self._expand((1 - self.alphas_cumprod).sqrt(), k, x0)
        return sqrt_ab * x0 + sqrt_1m_ab * noise

    # ==================================================================
    # 反向过程：推理时用（对应推理流程图的循环去噪）
    # ==================================================================
    def predict_x0(self, x_k, eps, k):
        """由闭式解反解出干净样本：x̂0 = (x_k - √(1-ᾱ_k) · ε) / √ᾱ_k"""
        sqrt_ab = self._expand(self.alphas_cumprod.sqrt(), k, x_k)
        sqrt_1m_ab = self._expand((1 - self.alphas_cumprod).sqrt(), k, x_k)
        return (x_k - sqrt_1m_ab * eps) / sqrt_ab

    def posterior_mean_var(self, x_k, x0, k):
        """已知 x0 时，上一步的真实分布 q(x_{k-1} | x_k, x0) 的均值和方差（推导 2.2 节）。

        μ̃ = [√ᾱ_{k-1} β_k / (1-ᾱ_k)] · x0 + [√α_k (1-ᾱ_{k-1}) / (1-ᾱ_k)] · x_k
        β̃ = (1-ᾱ_{k-1}) / (1-ᾱ_k) · β_k
        """
        ab, ab_prev = self.alphas_cumprod, self.alphas_cumprod_prev
        coef_x0 = self._expand(ab_prev.sqrt() * self.betas / (1 - ab), k, x_k)
        coef_xk = self._expand(self.alphas.sqrt() * (1 - ab_prev) / (1 - ab), k, x_k)
        var = self._expand((1 - ab_prev) / (1 - ab) * self.betas, k, x_k)
        return coef_x0 * x0 + coef_xk * x_k, var

    def step(self, eps, k, x_k, generator=None):
        """反向一步：x_k → x_{k-1}。

        这里没有直接用推导 2.3 节的"ε 形式"，而是分两步：
          1) 先用 ε 估计出 x̂0，并截断到 [-1, 1]（clip_sample）
          2) 再代入 2.2 节的"x0 形式"均值公式
        不截断时两者完全等价；截断能防止 x̂0 跑出归一化范围，让采样更稳定。

        eps: 网络预测的噪声 ε_θ(x_k, k)；k: int，当前步（同一 batch 共用）
        """
        k_batch = torch.full((x_k.shape[0],), k, device=x_k.device, dtype=torch.long)

        x0_hat = self.predict_x0(x_k, eps, k_batch)
        if self.clip_sample:
            x0_hat = x0_hat.clamp(-self.clip_sample_range, self.clip_sample_range)

        mean, var = self.posterior_mean_var(x_k, x0_hat, k_batch)
        if k == 0:
            return mean          # 最后一步不再加噪声，直接输出均值
        z = torch.randn(x_k.shape, generator=generator, device=x_k.device, dtype=x_k.dtype)
        return mean + var.clamp(min=1e-20).sqrt() * z    # + σ_k · z


# ======================================================================
# 自检：python tests/reference/ddpm_minidp.py
# ======================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    sch = DDPMScheduler(num_train_timesteps=100)
    ab = sch.alphas_cumprod
    print(f"ᾱ 的首尾：ᾱ[0] = {ab[0]:.4f}（几乎没加噪），ᾱ[99] = {ab[-1]:.6f}（几乎纯噪声）")
    print(f"β 的范围：{sch.betas.min():.5f} ~ {sch.betas.max():.4f}\n")

    # ---- 自检 1：闭式解 = 逐步加噪 ----
    # 对同一个 x0 各加噪 N 次，比较"一步一步加到第 k 步"和"闭式解一步到位"的均值与标准差
    print("[自检 1] 闭式解和逐步加噪的统计量是否一致")
    N, x0_val, k_check = 200_000, 0.7, 49
    x = torch.full((N,), x0_val)
    for i in range(k_check + 1):
        x = sch.alphas[i].sqrt() * x + sch.betas[i].sqrt() * torch.randn(N)
    theory_mean = ab[k_check].sqrt() * x0_val
    theory_std = (1 - ab[k_check]).sqrt()
    print(f"  逐步加噪：均值 {x.mean():.4f}，标准差 {x.std():.4f}")
    print(f"  闭式解  ：均值 {theory_mean:.4f}，标准差 {theory_std:.4f}\n")

    # ---- 自检 2：知道真实噪声，就能精确还原 x0，且两种均值公式等价 ----
    print("[自检 2] 用真实噪声还原 x0；x0 形式与 ε 形式的后验均值是否相同")
    x0 = torch.rand(4, 16, 2) * 2 - 1
    eps = torch.randn_like(x0)
    k = torch.tensor([0, 30, 60, 99])
    x_k = sch.add_noise(x0, eps, k)
    err_x0 = (sch.predict_x0(x_k, eps, k) - x0).abs().max()
    mean_x0form, _ = sch.posterior_mean_var(x_k, x0, k)
    a = sch._expand(sch.alphas, k, x_k)
    b = sch._expand(sch.betas, k, x_k)
    s = sch._expand((1 - ab).sqrt(), k, x_k)
    mean_epsform = (x_k - b / s * eps) / a.sqrt()          # 推导 2.3 节的公式
    err_mean = (mean_x0form - mean_epsform).abs().max()
    print(f"  还原 x0 的最大误差：{err_x0:.2e}")
    print(f"  两种均值公式的最大差异：{err_mean:.2e}\n")

    # ---- 自检 3：用"理想的噪声预测器"采样，验证多模态 ----
    # 假设数据只有两个点 -0.5 和 +0.5（相当于"左绕"和"右绕"）。
    # 此时最优的噪声预测器可以解析算出：
    #   p(x0 = ±0.5 | x_k) ∝ N(x_k; √ᾱ · x0, 1-ᾱ)，E[x0|x_k] 是两者的加权平均，
    #   ε*(x_k) = (x_k - √ᾱ · E[x0|x_k]) / √(1-ᾱ)
    # 不训练任何网络，直接用它走完 100 步去噪，看样本落在哪里。
    print("[自检 3] 两个模式 ±0.5：理想去噪器生成的样本分布")
    modes = torch.tensor([-0.5, 0.5])
    x = torch.randn(10_000, 1, 1)
    for kk in reversed(range(sch.K)):
        a_bar = ab[kk]
        logp = -(x - a_bar.sqrt() * modes) ** 2 / (2 * (1 - a_bar))    # [N, 1, 2]
        w = torch.softmax(logp, dim=-1)
        e_x0 = (w * modes).sum(-1, keepdim=True)
        eps_star = (x - a_bar.sqrt() * e_x0) / (1 - a_bar).sqrt()
        x = sch.step(eps_star, kk, x)
    x = x.flatten()
    print(f"  落在 -0.5 附近：{((x + 0.5).abs() < 0.05).float().mean():.1%}")
    print(f"  落在 +0.5 附近：{((x - 0.5).abs() < 0.05).float().mean():.1%}")
    print(f"  落在中间 (|x|<0.3)：{(x.abs() < 0.3).float().mean():.1%}")
    print("  → 样本分成两堆，几乎没有落在中间；用 MSE 回归则会全部给出 0。")