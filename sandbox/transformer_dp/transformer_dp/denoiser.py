"""Noise-prediction network eps_theta(A^k, k, Z_obs) as an encoder-decoder Transformer.

Encoder : self-attention over [null token ; Z_obs]  -> memory (computed ONCE per control step)
Decoder : T action tokens, each = in_proj(a_t) + time position + diffusion-step embedding
          self-attention among action tokens (keeps the chunk smooth)
          cross-attention action -> memory (actions query the sensors)
          FFN, all Pre-LN with residuals
"""
import math                                                         # log for sinusoids
import torch                                                        # tensors
import torch.nn as nn                                               # layers


class SinusoidalEmb(nn.Module):                                     # scalar step k -> d-dim vector
    def __init__(self, d):                                          # d: embedding width
        super().__init__()                                          # init
        self.d = d                                                  # store width

    def forward(self, k):                                           # k: (B,) integer steps
        half = self.d // 2                                          # half sin, half cos
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=k.device) / half)  # geometric frequencies
        ang = k[:, None].float() * freq[None]                       # (B, half)
        return torch.cat([ang.sin(), ang.cos()], -1)                # (B, d)


def _layer(cls, d, h, p):                                           # Pre-LN transformer layer factory
    return cls(d, h, 4 * d, p, activation="gelu", batch_first=True, norm_first=True)  # FFN width 4d


class TransformerDenoiser(nn.Module):                               # eps_theta
    def __init__(self, act_dim, horizon, d=256, n_head=4, n_enc=2, n_dec=6, p_drop=0.1, causal=False):
        super().__init__()                                          # init
        self.null = nn.Parameter(torch.zeros(1, 1, d))              # always-valid memory token (no NaN if all sensors masked)
        self.encoder = nn.TransformerEncoder(_layer(nn.TransformerEncoderLayer, d, n_head, p_drop), n_enc,
                                             enable_nested_tensor=False)  # obs self-attention
        self.enc_ln = nn.LayerNorm(d)                               # final norm of memory (Pre-LN needs it)
        self.in_proj = nn.Linear(act_dim, d)                        # action -> token
        self.act_pos = nn.Parameter(torch.zeros(1, horizon, d))     # position of each action in the chunk
        self.k_emb = nn.Sequential(SinusoidalEmb(d), nn.Linear(d, 4 * d), nn.Mish(), nn.Linear(4 * d, d))  # step embedding
        self.decoder = nn.TransformerDecoder(_layer(nn.TransformerDecoderLayer, d, n_head, p_drop), n_dec)  # self + cross attention
        self.ln = nn.LayerNorm(d)                                   # final norm
        self.out = nn.Linear(d, act_dim)                            # token -> predicted noise
        self.causal = causal                                        # optional: action t cannot see t+1..
        self.horizon = horizon                                      # T
        self.apply(self._init)                                      # GPT-style init
        nn.init.normal_(self.act_pos, std=0.02)                     # small position init
        nn.init.normal_(self.null, std=0.02)                        # small null-token init

    @staticmethod
    def _init(m):                                                   # weight init used by Diffusion Policy's transformer
        if isinstance(m, nn.Linear):                                # linear layers
            nn.init.normal_(m.weight, std=0.02)                     # N(0, 0.02)
            if m.bias is not None:                                  # has bias
                nn.init.zeros_(m.bias)                              # zero bias
        elif isinstance(m, nn.LayerNorm):                           # norms
            nn.init.ones_(m.weight)                                 # gain 1
            nn.init.zeros_(m.bias)                                  # bias 0

    def encode(self, z_obs, mask):                                  # z_obs: (B, N, d), mask: (B, N) True = ignore
        B = z_obs.shape[0]                                          # batch size
        mem = torch.cat([self.null.expand(B, -1, -1), z_obs], 1)    # prepend null token
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), mask], 1)  # null is never masked
        mem = self.enc_ln(self.encoder(mem, src_key_padding_mask=mask))  # contextualize sensors with each other
        return mem, mask                                            # memory for cross-attention

    def forward(self, noisy, k, mem, mem_mask):                     # noisy: (B, T, Da), k: (B,)
        T = noisy.shape[1]                                          # chunk length
        x = self.in_proj(noisy) + self.act_pos[:, :T] + self.k_emb(k)[:, None]  # action tokens with time + step info
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device) if self.causal else None  # optional causal mask
        x = self.decoder(x, mem, tgt_mask=tgt_mask, memory_key_padding_mask=mem_mask)  # self-attn, cross-attn, FFN
        return self.out(self.ln(x))                                 # predicted noise (B, T, Da)
