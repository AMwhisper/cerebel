"""新调度器（cerebel.policies.diffusion.scheduler.NoiseScheduler）与 mini_dp 参考实现的对照测试。

参考实现 tests/reference/ddpm_minidp.py 只用于对照，不要修改。

1. 噪声调度数组 β、α、ᾱ 与参考实现逐位一致；前向加噪 add_noise 逐位一致
2. 移植参考实现里的三项自检，改为针对新调度器，并加上断言：
   自检 1：闭式解 x_k = √ᾱ_k · x0 + √(1-ᾱ_k) · ε 与逐步加噪的统计量一致
   自检 2：用真实噪声能精确还原 x0；x0 形式与 ε 形式的后验均值相同
   自检 3：理想噪声预测器 + 新调度器采样，两个模式 ±0.5 的样本分成两堆；
          且 DDIM 取 η=1、走满 K 步时，与参考实现的 DDPM 逐步采样一致

运行：python tests/test_scheduler_reference.py  或  pytest tests/test_scheduler_reference.py
"""
import torch

from cerebel.policies.diffusion.scheduler import NoiseScheduler
from reference.ddpm_minidp import DDPMScheduler     # tests/ 在 sys.path 上（直接运行脚本或 pytest 都会加入）


# ======================================================================
# 调度数组与前向加噪：逐位一致
# ======================================================================
def test_schedule_arrays_identical():
    """β、α、ᾱ 三个数组逐位相等（K 取多个值；每个 K 的最后一步都会触发 β ≤ 0.999 的上限）。"""
    for K in (10, 100, 1000):
        new, ref = NoiseScheduler(num_train_steps=K), DDPMScheduler(num_train_timesteps=K)
        assert new.K == ref.K == K
        for name, a, b in (("β", new.betas, ref.betas),
                           ("α", new.alphas, ref.alphas),
                           ("ᾱ", new.abar, ref.alphas_cumprod)):
            assert a.shape == b.shape == (K,) and a.dtype == b.dtype, (K, name, a.shape, b.shape)
            assert torch.equal(a, b), f"K={K} {name} 最大差异 {(a - b).abs().max():.2e}"
        print(f"  K={K}：ᾱ[0] = {new.abar[0]:.6f}，ᾱ[-1] = {new.abar[-1]:.2e}，"
              f"β 范围 {new.betas.min():.2e} ~ {new.betas.max():.4f}，逐位一致")


def test_add_noise_identical():
    """前向过程 q(x_k | x0) 的闭式采样逐位一致。"""
    torch.manual_seed(0)
    new, ref = NoiseScheduler(), DDPMScheduler()
    x0 = torch.rand(64, 16, 2) * 2 - 1
    eps = torch.randn_like(x0)
    k = torch.randint(0, new.K, (64,))
    a, b = new.add_noise(x0, eps, k), ref.add_noise(x0, eps, k)
    assert torch.equal(a, b), f"最大差异 {(a - b).abs().max():.2e}"


# ======================================================================
# 自检 1：闭式解 = 逐步加噪
# ======================================================================
def test_closed_form_matches_stepwise():
    """对同一个 x0 各加噪 N 次，比较"逐步加到第 k 步"、add_noise 一步到位、理论值的均值与标准差。

    理论：x_k ~ N(√ᾱ_k · x0, (1-ᾱ_k) I)。N = 20 万时均值、标准差的统计误差约 0.002，容差取 0.01。
    """
    torch.manual_seed(0)
    sch = NoiseScheduler()
    N, x0_val, k_check = 200_000, 0.7, 49
    x = torch.full((N,), x0_val)
    for i in range(k_check + 1):
        x = sch.alphas[i].sqrt() * x + sch.betas[i].sqrt() * torch.randn(N)
    x_cf = sch.add_noise(torch.full((N,), x0_val), torch.randn(N), torch.full((N,), k_check))
    mean_th = (sch.abar[k_check].sqrt() * x0_val).item()
    std_th = (1 - sch.abar[k_check]).sqrt().item()
    print(f"  逐步加噪：均值 {x.mean():.4f}，标准差 {x.std():.4f}")
    print(f"  add_noise：均值 {x_cf.mean():.4f}，标准差 {x_cf.std():.4f}")
    print(f"  理论值  ：均值 {mean_th:.4f}，标准差 {std_th:.4f}")
    for s in (x, x_cf):
        assert abs(s.mean().item() - mean_th) < 0.01
        assert abs(s.std().item() - std_th) < 0.01


# ======================================================================
# 自检 2：用真实噪声还原 x0；两种后验均值公式等价
# ======================================================================
def test_recover_x0_and_posterior_mean():
    """x̂0 = (x_k - √(1-ᾱ_k) · ε) / √ᾱ_k（与 NoiseScheduler.sample 中估计 A^0 的公式相同）。

    后验 q(x_{k-1} | x_k, x0) 的均值有两种写法，代入真实 ε 时应相同：
        x0 形式：μ̃ = [√ᾱ_{k-1} β_k / (1-ᾱ_k)] · x0 + [√α_k (1-ᾱ_{k-1}) / (1-ᾱ_k)] · x_k
        ε 形式 ：μ̃ = (x_k - β_k / √(1-ᾱ_k) · ε) / √α_k
    容差来自 float32 舍入误差（ulp(1) ≈ 6e-8）在两端被放大：
      还原 x0：k = 99 时 √ᾱ ≈ 5e-4，要除以它，误差可达 ~5e-4，单独放宽到 1e-3；其余 k 用 1e-5
      后验均值：k = 0 时 1-ᾱ_0 = β_0 ≈ 6e-4 是从接近 1 的数里减出来的，相对误差 ~1e-4，所有 k 都用 1e-4
    """
    torch.manual_seed(0)
    sch, ref = NoiseScheduler(), DDPMScheduler()
    x0 = torch.rand(4, 16, 2) * 2 - 1
    eps = torch.randn_like(x0)
    k = torch.tensor([0, 30, 60, 99])
    x_k = sch.add_noise(x0, eps, k)

    v = lambda arr: arr[k].view(-1, 1, 1)                           # 取第 k 步的系数并扩展到 x 的形状
    ab, a, b = v(sch.abar), v(sch.alphas), v(sch.betas)
    ab_prev = v(torch.cat([torch.ones(1), sch.abar[:-1]]))          # ᾱ_{k-1}，第一步之前补 1

    x0_hat = (x_k - (1 - ab).sqrt() * eps) / ab.sqrt()
    err_x0 = (x0_hat - x0).abs().amax(dim=(1, 2))                   # 每个 k 的最大误差
    print("  还原 x0 的最大误差：" + "，".join(f"k={kk} {e:.1e}" for kk, e in zip(k.tolist(), err_x0)))
    assert (err_x0[:3] < 1e-5).all() and err_x0[3] < 1e-3, err_x0

    mean_x0form = ab_prev.sqrt() * b / (1 - ab) * x0 + a.sqrt() * (1 - ab_prev) / (1 - ab) * x_k
    mean_epsform = (x_k - b / (1 - ab).sqrt() * eps) / a.sqrt()
    err_mean = (mean_x0form - mean_epsform).abs().amax(dim=(1, 2))
    err_ref = (mean_x0form - ref.posterior_mean_var(x_k, x0, k)[0]).abs().max()
    print("  两种均值公式的最大差异：" + "，".join(f"k={kk} {e:.1e}" for kk, e in zip(k.tolist(), err_mean)))
    print(f"  x0 形式与参考实现 posterior_mean_var 的差异：{err_ref:.1e}")
    assert (err_mean < 1e-4).all(), err_mean
    assert err_ref < 1e-6


# ======================================================================
# 自检 3：理想噪声预测器采样，验证多模态
# ======================================================================
MODES = torch.tensor([-0.5, 0.5])                                   # 数据只有两个点（相当于"左绕"和"右绕"）


def ideal_eps(x, a_bar):
    """数据只有 ±0.5 两点时，最优噪声预测器可以解析算出：

    p(x0 = ±0.5 | x_k) ∝ N(x_k; √ᾱ · x0, 1-ᾱ)，E[x0|x_k] 是两者的加权平均，
    ε*(x_k) = (x_k - √ᾱ · E[x0|x_k]) / √(1-ᾱ)
    x: [N, 1, 1]，a_bar: 标量或可广播到 x 的张量
    """
    logp = -(x - a_bar.sqrt() * MODES) ** 2 / (2 * (1 - a_bar))   # [N, 1, 2]
    e_x0 = (torch.softmax(logp, dim=-1) * MODES).sum(-1, keepdim=True)
    return (x - a_bar.sqrt() * e_x0) / (1 - a_bar).sqrt()


def mode_fractions(x):
    """落在 -0.5 附近、+0.5 附近、中间 (|x|<0.3) 的比例。"""
    x = x.flatten()
    return (((x + 0.5).abs() < 0.05).float().mean().item(),
            ((x - 0.5).abs() < 0.05).float().mean().item(),
            (x.abs() < 0.3).float().mean().item())


def assert_bimodal(name, x):
    lo, hi, mid = mode_fractions(x)
    print(f"  {name}：-0.5 附近 {lo:.1%}，+0.5 附近 {hi:.1%}，中间 {mid:.1%}")
    assert 0.4 < lo < 0.6 and 0.4 < hi < 0.6 and mid < 0.01, (lo, hi, mid)


def test_ideal_denoiser_bimodal():
    """不训练网络，用理想噪声预测器从纯噪声去噪，样本应分成两堆、几乎不落在中间（MSE 回归则全部给出 0）。

    (a) 新调度器的默认设置（DDIM 10 步，η=0）——策略推理时实际用的采样器
    (b) 新调度器 DDIM η=1、走满 K 步：σ² 等于后验方差 β̃_k，均值等于 x0 形式的后验均值，
        理论上与参考实现的 DDPM 逐步采样（step）完全相同。两边用同一个随机数发生器、
        取随机数的顺序也相同（先取 x_K，再每步取一次噪声），所以样本应逐点接近。
    """
    N, seed = 10_000, 0
    shape = (N, 1, 1)

    # (a) 默认 DDIM
    sch = NoiseScheduler()
    eps_fn = lambda x, k: ideal_eps(x, sch.abar[k].view(-1, 1, 1))
    x_ddim = sch.sample(eps_fn, shape, "cpu", generator=torch.Generator().manual_seed(seed))
    assert_bimodal(f"新调度器 DDIM {sch.num_infer_steps} 步 η=0", x_ddim)

    # (b) DDIM η=1 走满 K 步 vs 参考实现的 DDPM
    sch1 = NoiseScheduler(num_infer_steps=100, eta=1.0)
    eps_fn1 = lambda x, k: ideal_eps(x, sch1.abar[k].view(-1, 1, 1))
    x_new = sch1.sample(eps_fn1, shape, "cpu", generator=torch.Generator().manual_seed(seed))

    ref = DDPMScheduler()
    g = torch.Generator().manual_seed(seed)
    x_ref = torch.randn(shape, generator=g)
    for kk in reversed(range(ref.K)):
        x_ref = ref.step(ideal_eps(x_ref, ref.alphas_cumprod[kk]), kk, x_ref, generator=g)
    assert_bimodal("参考实现 DDPM 100 步", x_ref)
    assert_bimodal("新调度器 DDIM 100 步 η=1", x_new)
    diff = (x_new - x_ref).abs().max().item()
    print(f"  DDIM η=1 与参考 DDPM 的逐点最大差异：{diff:.1e}")
    assert diff < 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"[{name}]")
            fn()
            print("ok", name)
