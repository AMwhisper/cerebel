"""Diffusion Policy with a Transformer denoiser and a modality-agnostic observation interface.

Horizons (Diffusion Policy convention):
    To  n_obs_steps     how many past frames the policy sees
    T   horizon         length of the predicted action chunk
    Ta  n_action_steps  how many of those actions are executed before re-planning
The chunk is aligned with the first observed frame, so executed actions start at index To-1.
"""
import torch                                                        # tensors
import torch.nn as nn                                               # module base
import torch.nn.functional as F                                     # mse loss
from cerebel.policies.normalizer import LinearNormalizer                # min-max to [-1, 1]
from cerebel.policies.diffusion.scheduler import NoiseScheduler     # DDPM / DDIM
from cerebel.interface.modality import ObsEncoder, ModalitySpec     # sensors -> tokens
from cerebel.policies.diffusion.transformer import TransformerDenoiser  # eps_theta


class TransformerDiffusionPolicy(nn.Module):                        # the whole action generator
    def __init__(self, specs, act_dim, n_obs_steps=2, horizon=16, n_action_steps=8,
                 d=256, n_head=4, n_enc=2, n_dec=6, p_drop=0.1, causal=False,
                 num_train_steps=100, num_infer_steps=10, eta=0.0):
        super().__init__()                                          # init
        assert n_obs_steps - 1 + n_action_steps <= horizon          # executed slice must fit in the chunk
        self.specs = list(specs)                                    # modality specs
        self.act_dim, self.To, self.T, self.Ta = act_dim, n_obs_steps, horizon, n_action_steps  # sizes
        self.normalizer = LinearNormalizer()                        # fitted from the dataset
        self.obs_encoder = ObsEncoder(self.specs, d, n_obs_steps)   # f_m + embeddings
        self.denoiser = TransformerDenoiser(act_dim, horizon, d, n_head, n_enc, n_dec, p_drop, causal)  # eps_theta
        self.scheduler = NoiseScheduler(num_train_steps, num_infer_steps, eta)  # schedule + sampler

    # ---------- normalization ----------
    def fit_normalizer(self, stats: dict):                          # stats: key -> raw array (..., D)
        min_range = {s.name: s.min_range for s in self.specs if s.min_range is not None}  # 按模态的最小范围
        self.normalizer.fit(stats, min_range=min_range)             # must contain 'action' and normalized obs keys

    def _norm_obs(self, obs):                                       # raw obs -> network input
        out = {}                                                    # normalized copy
        for s in self.specs:                                        # per modality
            if s.name not in obs:                                   # absent sensor stays absent
                continue                                            # skip
            x = obs[s.name][:, : self.To].float()                   # keep the first To frames
            if s.kind in ("lowdim", "set") and s.normalize:         # vector-like data
                n = s.norm_dims                                     # 只归一化前 n 维（None = 全部）
                if n is None or n >= x.shape[-1]:                   # 整个向量都归一化
                    x = self.normalizer.normalize(s.name, x)        # per-dimension min-max
                else:                                               # 前 n 维（位姿）归一化，其余（名字向量）原样通过
                    x = torch.cat([self.normalizer.normalize(s.name, x[..., :n]), x[..., n:]], -1)
            out[s.name] = x                                         # images are expected in [0, 1] already
        return out                                                  # dict name -> tensor

    # ---------- training ----------
    def compute_loss(self, batch: dict, valid: dict = None, reduction: str = "mean"):  # batch: {'obs': {...}, 'action': (B, T, Da)}
        z, mask = self.obs_encoder(self._norm_obs(batch["obs"]), valid)  # Z_obs and padding mask
        mem, mem_mask = self.denoiser.encode(z, mask)               # encode sensors once
        a0 = self.normalizer.normalize("action", batch["action"].float())  # A^0 in [-1, 1]
        eps = torch.randn_like(a0)                                  # target noise
        k = torch.randint(0, self.scheduler.K, (a0.shape[0],), device=a0.device)  # random step per sample
        ak = self.scheduler.add_noise(a0, eps, k)                   # A^k
        pred = self.denoiser(ak, k, mem, mem_mask)                  # eps_theta
        if reduction == "mean":                                     # 训练用：与之前完全相同的计算
            return F.mse_loss(pred, eps)                            # || eps - eps_theta ||^2
        assert reduction == "none", reduction                       # 逐样本：用于按指令统计验证 loss
        return F.mse_loss(pred.float(), eps.float(), reduction="none").mean(dim=(1, 2))  # (B,)

    # ---------- inference ----------
    @torch.no_grad()
    def predict_action(self, obs: dict, valid: dict = None, generator=None):  # obs: name -> (B, To, ...)
        z, mask = self.obs_encoder(self._norm_obs(obs), valid)      # Z_obs
        mem, mem_mask = self.denoiser.encode(z, mask)               # memory reused by every DDIM step
        B = z.shape[0]                                              # batch size
        eps_fn = lambda x, k: self.denoiser(x, k, mem, mem_mask)    # closure over the memory
        a = self.scheduler.sample(eps_fn, (B, self.T, self.act_dim), z.device, generator)  # denoise
        a = self.normalizer.unnormalize("action", a)                # back to raw units
        s = self.To - 1                                             # first action aligned with the current frame
        return {"action_pred": a, "action": a[:, s: s + self.Ta]}   # full chunk and the slice to execute

    # ---------- optimizer ----------
    def make_optimizer(self, lr=1e-4, weight_decay=1e-3, betas=(0.9, 0.95)):  # AdamW with proper decay groups
        decay, no_decay = [], []                                    # parameter groups
        for n, p in self.named_parameters():                        # every trainable parameter
            if not p.requires_grad:                                 # frozen
                continue                                            # skip
            if p.dim() < 2 or n.endswith(("pos", "null", "mod_emb", "time_emb")):  # biases, norms, learned embeddings
                no_decay.append(p)                                  # no weight decay
            else:                                                   # weight matrices and conv kernels
                decay.append(p)                                     # weight decay
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]  # two groups
        return torch.optim.AdamW(groups, lr=lr, betas=betas)        # optimizer


class EMA:                                                          # exponential moving average of weights
    def __init__(self, model, power=0.75, max_decay=0.9999):        # warm-up schedule used by Diffusion Policy
        import copy                                                 # deep copy
        self.model = copy.deepcopy(model).eval().requires_grad_(False)  # the averaged copy used for evaluation
        self.power, self.max_decay, self.step = power, max_decay, 0  # schedule state

    @torch.no_grad()
    def update(self, model):                                        # call after every optimizer step
        self.step += 1                                              # count updates
        decay = min(self.max_decay, max(0.0, 1 - (1 + self.step) ** -self.power))  # grows toward max_decay
        for pe, pm in zip(self.model.parameters(), model.parameters()):  # paired parameters
            pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)       # ema = decay*ema + (1-decay)*w
        for be, bm in zip(self.model.buffers(), model.buffers()):   # normalizer buffers etc.
            be.copy_(bm)                                            # copy directly
