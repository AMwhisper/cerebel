"""DDPM noise schedule for training and DDIM sampler for fast inference (no diffusers dependency).

Notation (matches the explanation in chat):
    K            number of training diffusion steps, k in {0, ..., K-1}
    beta_k       noise variance added at step k
    alpha_k      1 - beta_k
    abar_k       prod_{s<=k} alpha_s
    A^0          clean normalized action chunk
    A^k          sqrt(abar_k) A^0 + sqrt(1 - abar_k) eps,  eps ~ N(0, I)
"""
import math                                                         # cos for the schedule
import torch                                                        # tensors


def cosine_betas(K: int, max_beta: float = 0.999) -> torch.Tensor:   # "squaredcos_cap_v2" schedule
    f = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2  # abar as a function of t in [0, 1]
    betas = [min(1 - f((i + 1) / K) / f(i / K), max_beta) for i in range(K)]  # beta_i = 1 - abar_{i+1}/abar_i
    return torch.tensor(betas, dtype=torch.float32)                 # (K,)


class NoiseScheduler:                                               # holds the schedule and both samplers
    def __init__(self, num_train_steps: int = 100, num_infer_steps: int = 10, eta: float = 0.0, clip: float = 1.0):
        self.K = num_train_steps                                    # K
        self.betas = cosine_betas(self.K)                           # beta_k
        self.alphas = 1.0 - self.betas                              # alpha_k
        self.abar = torch.cumprod(self.alphas, 0)                   # abar_k
        self.num_infer_steps = num_infer_steps                      # DDIM steps at inference
        self.eta = eta                                              # 0 = deterministic DDIM, 1 ~ DDPM
        self.clip = clip                                            # clamp predicted A^0 to [-clip, clip]

    def add_noise(self, x0, eps, k):                                # forward process q(A^k | A^0)
        ab = self.abar.to(x0.device)[k].view(-1, *[1] * (x0.dim() - 1))  # abar_k broadcast to x0 shape
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps               # closed-form noisy sample

    def timesteps(self):                                            # descending DDIM timesteps
        ratio = self.K // self.num_infer_steps                      # stride between used steps
        return list(range(0, self.K, ratio))[::-1][: self.num_infer_steps]  # e.g. 90, 80, ..., 0

    @torch.no_grad()                                                # sampling needs no gradients
    def sample(self, eps_fn, shape, device, generator=None):        # eps_fn(x, k_tensor) -> predicted noise
        x = torch.randn(shape, device=device, generator=generator)  # start from pure noise A^K
        ts = self.timesteps()                                       # steps to visit
        abar = self.abar.to(device)                                 # schedule on the right device
        for i, t in enumerate(ts):                                  # walk from noisy to clean
            k = torch.full((shape[0],), t, device=device, dtype=torch.long)  # same step for the whole batch
            eps = eps_fn(x, k)                                      # network predicts the noise
            ab_t = abar[t]                                          # abar at current step
            ab_p = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=device)  # abar at next step (1 = clean)
            x0 = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()        # estimate of A^0
            if self.clip:                                           # actions live in [-1, 1] after normalization
                x0 = x0.clamp(-self.clip, self.clip)                # clamp the estimate
                eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()    # recompute noise consistent with clamped x0
            sigma = self.eta * ((1 - ab_p) / (1 - ab_t) * (1 - ab_t / ab_p)).clamp(min=0).sqrt()  # DDIM stochasticity
            dir_x = (1 - ab_p - sigma ** 2).clamp(min=0).sqrt() * eps  # direction pointing to x_t
            noise = torch.randn(shape, device=device, generator=generator) if self.eta > 0 else 0.0  # fresh noise
            x = ab_p.sqrt() * x0 + dir_x + sigma * noise            # DDIM update to the next step
        return x                                                    # clean normalized action chunk
