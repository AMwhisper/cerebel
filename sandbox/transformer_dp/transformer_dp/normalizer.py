"""Per-key min-max normalizer that maps data into [-1, 1] and is saved with the model."""
import torch                                                        # PyTorch core
import torch.nn as nn                                               # module base class


class LinearNormalizer(nn.Module):                                  # stores scale/offset per key as buffers
    def __init__(self):                                             # starts empty, filled by fit()
        super().__init__()                                          # init nn.Module
        self.keys = []                                              # names of fitted keys, in order

    @torch.no_grad()                                                # fitting needs no gradients
    def fit(self, data: dict, eps: float = 1e-4):                   # data: key -> tensor (..., D)
        for k, v in data.items():                                   # loop over every key
            v = torch.as_tensor(v, dtype=torch.float32)             # make sure it is a float tensor
            v = v.reshape(-1, v.shape[-1])                          # flatten all leading dims
            lo, hi = v.min(0).values, v.max(0).values               # per-dimension min and max
            rng = hi - lo                                           # per-dimension range
            rng = torch.where(rng < eps, torch.ones_like(rng) * 2, rng)  # constant dims: avoid divide by ~0
            scale = 2.0 / rng                                       # x * scale maps range to width 2
            offset = -1.0 - lo * scale                              # shift so lo maps to -1
            self.register_buffer(f"{k}_scale", scale)               # saved in state_dict
            self.register_buffer(f"{k}_offset", offset)             # saved in state_dict
            if k not in self.keys:                                  # remember the key once
                self.keys.append(k)                                 # append new key

    def normalize(self, k: str, x: torch.Tensor) -> torch.Tensor:   # raw -> [-1, 1]
        return x * getattr(self, f"{k}_scale") + getattr(self, f"{k}_offset")   # affine map

    def unnormalize(self, k: str, x: torch.Tensor) -> torch.Tensor:  # [-1, 1] -> raw
        return (x - getattr(self, f"{k}_offset")) / getattr(self, f"{k}_scale")  # inverse affine map

    def _load_from_state_dict(self, state_dict, prefix, *args, **kw):  # allow loading into an empty normalizer
        for name in list(state_dict):                               # scan checkpoint entries
            if name.startswith(prefix) and name.endswith("_scale"):  # one entry per fitted key
                k = name[len(prefix):-len("_scale")]                # recover the key name
                if not hasattr(self, f"{k}_scale"):                 # buffer not yet created
                    self.register_buffer(f"{k}_scale", torch.empty_like(state_dict[name]))  # placeholder
                    self.register_buffer(f"{k}_offset", torch.empty_like(state_dict[name]))  # placeholder
                    self.keys.append(k)                             # track it
        super()._load_from_state_dict(state_dict, prefix, *args, **kw)  # normal loading
