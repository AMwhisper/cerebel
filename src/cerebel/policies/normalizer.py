"""Per-key min-max normalizer that maps data into [-1, 1] and is saved with the model."""
import torch                                                        # PyTorch core
import torch.nn as nn                                               # module base class


class LinearNormalizer(nn.Module):                                  # stores scale/offset per key as buffers
    def __init__(self):                                             # starts empty, filled by fit()
        super().__init__()                                          # init nn.Module
        self.keys = []                                              # names of fitted keys, in order
        self.n_widened = {}                                         # 每个键范围被放宽的维度个数（fit 时填写）

    @torch.no_grad()                                                # fitting needs no gradients
    def fit(self, data: dict, eps: float = 1e-4, min_range: dict = None):  # data: key -> tensor (..., D)
        """按最后一维（特征维）统计 min/max，前面所有维度摊平。

        - set 模态：传入 (..., M, c) 或 (N*M, c)，M 个元素共享同一组统计量 → 置换不变、元素个数可变。
        - 不归一化的模态（如 instruction）：不要放进 data，并在 ModalitySpec 里设 normalize=False。
        - min_range = {键: r}（可选，按模态设置）：范围 < r 的维度以中点 m 为中心、按 r 缩放，
          即 [m - r/2, m + r/2] → [-1, 1]。小于 r 的变化（如几乎不动的关节的抖动）不会被放大到整个 [-1, 1]。
        - 没有设 min_range 的键：范围 < eps 的维度视为常数，范围向两边各扩 1，即 [lo-1, hi+1] → [-1, 1]，
          常数值映射到约 0、变化量保持原样（与 data/libero_goal.py 的 MinMaxNormalizer 一致）。
        范围足够大的维度不受这两条规则影响，计算与之前逐位相同（Push-T 不设 min_range，结果不变）。
        """
        min_range = dict(min_range or {})                           # 键 → 最小范围
        unknown = set(min_range) - set(data)                        # 设了 min_range 却没有统计数据：多半是名字写错
        assert not unknown, f"min_range 里的键不在统计数据中：{unknown}"
        for k, v in data.items():                                   # loop over every key
            v = torch.as_tensor(v, dtype=torch.float32)             # make sure it is a float tensor
            v = v.reshape(-1, v.shape[-1])                          # flatten all leading dims
            lo, hi = v.min(0).values, v.max(0).values               # per-dimension min and max
            r = min_range.get(k)                                    # 这个键的最小范围（可能没有）
            if r is None:                                           # 默认：只处理常数维度
                small = (hi - lo) < eps                             # 几乎不变的维度
                lo, hi = torch.where(small, lo - 1, lo), torch.where(small, hi + 1, hi)  # 向两边各扩 1
            else:                                                   # 按最小范围放宽
                assert r >= eps, f"{k} 的 min_range={r} 小于 eps={eps}，会放大浮点抖动"
                small = (hi - lo) < r                               # 范围不足 r 的维度
                mid = (lo + hi) / 2                                 # 以中点为中心
                lo, hi = torch.where(small, mid - r / 2, lo), torch.where(small, mid + r / 2, hi)  # 宽度 r
            scale = 2.0 / (hi - lo)                                 # x * scale maps range to width 2
            offset = -1.0 - lo * scale                              # shift so lo maps to -1
            self.n_widened[k] = int(small.sum())                    # 范围被放宽的维度个数（只用于打印，不保存）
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
