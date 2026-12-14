"""Turn any set of sensor modalities into one token sequence Z_obs.

Each modality has a small tokenizer f_m that maps its raw observation to tokens of width d.
Every token gets   + modality embedding e_m   + observation-time embedding (which past frame).
Adding a new sensor = adding one ModalitySpec; nothing downstream changes.
A modality that is absent from the obs dict (or marked invalid per sample) is masked out.
"""
from dataclasses import dataclass, field                            # simple config records
import torch                                                        # tensors
import torch.nn as nn                                               # layers
import torch.nn.functional as F                                     # functional ops


@dataclass
class ModalitySpec:                                                 # describes one sensor stream
    name: str                                                       # key in the obs dict
    kind: str                                                       # 'lowdim' | 'image' | 'set'
    shape: tuple                                                    # per-frame shape: (D,) | (C,H,W) | (M,c)
    n_tokens: int = 1                                               # lowdim only: tokens per frame
    grid: int = 4                                                   # image only: tokens per frame = grid*grid
    crop: tuple = field(default=None)                               # image only: random crop size (h, w) in training
    normalize: bool = True                                          # lowdim/set: use min-max normalizer
    min_range: float = None                                         # 归一化的最小范围：范围小于它的维度以中点为中心、按它缩放（None = 不设）
    norm_dims: int = None                                           # 只归一化每个元素的前 norm_dims 维，其余原样通过（如拼在位姿后的名字向量）


class LowDimTokenizer(nn.Module):                                   # vector (D,) -> n_tokens tokens
    def __init__(self, spec, d):                                    # spec: ModalitySpec, d: token width
        super().__init__()                                          # init
        self.n = spec.n_tokens                                      # tokens per frame
        self.mlp = nn.Sequential(nn.Linear(spec.shape[0], d), nn.GELU(), nn.Linear(d, d * self.n))  # shared MLP

    def forward(self, x):                                           # x: (B, To, D)
        B, To, _ = x.shape                                          # batch and obs horizon
        return self.mlp(x).view(B, To, self.n, -1)                  # (B, To, n, d)


class SetTokenizer(nn.Module):                                      # unordered set (M, c) -> M tokens, permutation-equivariant
    def __init__(self, spec, d):                                    # spec.shape = (M, c)
        super().__init__()                                          # init
        self.mlp = nn.Sequential(nn.Linear(spec.shape[1], d), nn.GELU(), nn.Linear(d, d))  # same MLP for every element

    def forward(self, x):                                           # x: (B, To, M, c)
        return self.mlp(x)                                          # (B, To, M, d), no positional info on purpose


class ImageTokenizer(nn.Module):                                    # image (C,H,W) -> grid*grid spatial tokens
    def __init__(self, spec, d):                                    # spec.shape = (C, H, W)
        super().__init__()                                          # init
        C = spec.shape[0]                                           # input channels
        self.crop = spec.crop                                       # crop size or None
        gn = lambda c: nn.GroupNorm(8, c)                           # GroupNorm (BatchNorm is unstable with EMA)
        self.cnn = nn.Sequential(                                   # 4 stride-2 conv stages
            nn.Conv2d(C, 32, 5, 2, 2), gn(32), nn.GELU(),           # H/2
            nn.Conv2d(32, 64, 3, 2, 1), gn(64), nn.GELU(),          # H/4
            nn.Conv2d(64, 128, 3, 2, 1), gn(128), nn.GELU(),        # H/8
            nn.Conv2d(128, d, 3, 2, 1), gn(d), nn.GELU(),           # H/16, d channels
        )
        self.pool = nn.AdaptiveAvgPool2d(spec.grid)                 # fix the token count regardless of image size
        self.pos = nn.Parameter(torch.zeros(1, spec.grid * spec.grid, d))  # learned 2D position of each patch
        nn.init.normal_(self.pos, std=0.02)                         # small init

    def _crop(self, x):                                             # x: (N, C, H, W)
        if self.crop is None:                                       # no augmentation configured
            return x                                                # unchanged
        h, w = self.crop                                            # target size
        H, W = x.shape[-2:]                                         # source size
        if self.training:                                           # random crop as augmentation
            i = torch.randint(0, H - h + 1, (1,)).item()            # top offset
            j = torch.randint(0, W - w + 1, (1,)).item()            # left offset
        else:                                                       # deterministic center crop at eval
            i, j = (H - h) // 2, (W - w) // 2                       # centered offsets
        return x[..., i:i + h, j:j + w]                             # cropped image

    def forward(self, x):                                           # x: (B, To, C, H, W) float in [0, 1]
        B, To = x.shape[:2]                                         # batch and obs horizon
        x = self._crop(x.flatten(0, 1))                             # (B*To, C, h, w)
        f = self.pool(self.cnn(x * 2 - 1))                          # scale to [-1, 1], encode, pool -> (B*To, d, g, g)
        f = f.flatten(2).transpose(1, 2) + self.pos                 # (B*To, g*g, d) with patch positions
        return f.view(B, To, f.shape[1], -1)                        # (B, To, g*g, d)


TOKENIZERS = {"lowdim": LowDimTokenizer, "image": ImageTokenizer, "set": SetTokenizer}  # kind -> class


class ObsEncoder(nn.Module):                                        # all modalities -> (tokens, padding mask)
    def __init__(self, specs, d, n_obs_steps):                      # specs: list of ModalitySpec
        super().__init__()                                          # init
        self.specs = specs                                          # keep order fixed
        self.tok = nn.ModuleDict({s.name: TOKENIZERS[s.kind](s, d) for s in specs})  # one f_m per modality
        self.mod_emb = nn.Parameter(torch.zeros(len(specs), d))     # e_m: which sensor a token came from
        self.time_emb = nn.Parameter(torch.zeros(n_obs_steps, d))   # which past frame a token came from
        nn.init.normal_(self.mod_emb, std=0.02)                     # small init
        nn.init.normal_(self.time_emb, std=0.02)                    # small init
        self.d = d                                                  # token width

    def n_tokens_per_step(self, s):                                 # how many tokens one frame of spec s gives
        return {"lowdim": s.n_tokens, "image": s.grid ** 2, "set": s.shape[0]}[s.kind]  # by kind

    def forward(self, obs: dict, valid: dict = None):               # obs: name -> (B, To, ...); valid: name -> (B,) bool
        valid = valid or {}                                         # default: everything present is valid
        B, To = next(v.shape[:2] for v in obs.values())             # batch size and obs horizon from any entry
        dev = self.mod_emb.device                                   # target device
        toks, masks = [], []                                        # per-modality outputs
        for m, s in enumerate(self.specs):                          # fixed modality order
            n = self.n_tokens_per_step(s)                           # tokens per frame
            if s.name in obs:                                       # sensor present in this batch
                z = self.tok[s.name](obs[s.name])                   # (B, To, n, d)
                pad = ~valid[s.name].to(dev) if s.name in valid else torch.zeros(B, dtype=torch.bool, device=dev)  # per-sample missing
            else:                                                   # sensor absent (e.g. robot without tactile)
                z = torch.zeros(B, To, n, self.d, device=dev)       # dummy tokens
                pad = torch.ones(B, dtype=torch.bool, device=dev)   # masked for every sample
            z = z + self.mod_emb[m] + self.time_emb[:To, None, :]   # add modality and time embeddings
            toks.append(z.reshape(B, To * n, self.d))               # (B, To*n, d)
            masks.append(pad[:, None].expand(B, To * n))            # (B, To*n), True = ignore
        return torch.cat(toks, 1), torch.cat(masks, 1)              # Z_obs (B, N, d), mask (B, N)
