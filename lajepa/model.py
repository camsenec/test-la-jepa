"""World DiT + Action DiT with per-layer joint attention (La-JEPA, Sec. 3 and Table 10 of the paper).

Tokens, in this order:
  obs  2 cams x 80 (8x10 grid) V-JEPA features of the current 2-frame clip            -> World DiT
  fut  2 cams x 8 steps x 20 (4x5 grid) future features, noised (training only)       -> World DiT
  act  32 noised actions                                                              -> Action DiT
Attention mask (paper): obs -> obs; fut -> obs + fut; act -> obs + act. Both DiTs read the conditioning sequence
(FLAN-T5 text tokens, one proprioception token, one learned null token) by cross-attention. The World DiT is
conditioned on the future timestep tau_f, the Action DiT on tau_a (adaLN-Zero). Visual tokens get 3-D rotary
position encoding (t, h, w; future grids sit on the observation grid's coordinates) plus a learned camera embedding;
action tokens get a learned position embedding.

Choices not given in the paper (documented in docs/07_lajepa_reimplementation.md): adaLN-Zero time conditioning, rotary split 16/24/24
over a 64-D head, rotary only on visual tokens, one proprio token, a learned null token in the conditioning.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F


@dataclass
class LaJEPAConfig:
    width: int = 384
    depth: int = 12
    heads: int = 6
    mlp_ratio: int = 4
    feat_dim: int = 1024
    cams: int = 2
    obs_grid: tuple = (8, 10)
    fut_grid: tuple = (4, 5)
    fut_steps: int = 8
    horizon: int = 32
    act_dim: int = 7
    state_dim: int = 7
    text_dim: int = 1024
    rope_split: tuple = (16, 24, 24)

    @property
    def n_obs(self):
        return self.cams * self.obs_grid[0] * self.obs_grid[1]

    @property
    def n_fut(self):
        return self.cams * self.fut_steps * self.fut_grid[0] * self.fut_grid[1]

    def to_dict(self):
        return asdict(self)


def timestep_embedding(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimeEmbed(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        return self.mlp(timestep_embedding(t))


def rope_angles(pos: torch.Tensor, split, theta: float = 10000.0) -> torch.Tensor:
    """pos (N, 3) -> angles (N, head_dim/2), axis by axis."""
    out = []
    for a, d in enumerate(split):
        freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=pos.device) / d))
        out.append(pos[:, a:a + 1].float() * freqs[None])
    return torch.cat(out, dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, H, N, D); cos/sin (N, D/2). Rotates (x[2i], x[2i+1]) pairs."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack([y1, y2], dim=-1).flatten(-2)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Mlp(nn.Sequential):
    def __init__(self, width, ratio):
        super().__init__(nn.Linear(width, width * ratio), nn.GELU(approximate="tanh"), nn.Linear(width * ratio, width))


class CrossAttn(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x, cond, cond_mask):
        B, N, C = x.shape
        h = self.heads
        q = self.q(self.norm(x)).view(B, N, h, C // h).transpose(1, 2)
        k, v = self.kv(cond).view(B, cond.shape[1], 2, h, C // h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=cond_mask[:, None, None, :])
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class Stream(nn.Module):
    """One DiT block's parameters for one stream (world or action); attention is computed jointly by JointLayer."""

    def __init__(self, width, heads, ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.cross = CrossAttn(width, heads)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(width, ratio)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)


class JointLayer(nn.Module):
    def __init__(self, cfg: LaJEPAConfig):
        super().__init__()
        self.h = cfg.heads
        self.world = Stream(cfg.width, cfg.heads, cfg.mlp_ratio)
        self.action = Stream(cfg.width, cfg.heads, cfg.mlp_ratio)

    def _qkv(self, s: Stream, x, shift, scale):
        B, N, C = x.shape
        return s.qkv(modulate(s.norm1(x), shift, scale)).view(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)

    def forward(self, xw, xa, ew, ea, cond, cond_mask, attn_mask, cos, sin):
        mw = self.world.ada(ew).chunk(6, dim=-1)
        ma = self.action.ada(ea).chunk(6, dim=-1)
        qw, kw, vw = self._qkv(self.world, xw, mw[0], mw[1])
        qa, ka, va = self._qkv(self.action, xa, ma[0], ma[1])
        qw, kw = apply_rope(qw, cos, sin), apply_rope(kw, cos, sin)
        q, k, v = torch.cat([qw, qa], 2), torch.cat([kw, ka], 2), torch.cat([vw, va], 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        B, _, N, _ = o.shape
        o = o.transpose(1, 2).reshape(B, N, -1)
        nw = xw.shape[1]
        xw = xw + mw[2][:, None] * self.world.proj(o[:, :nw])
        xa = xa + ma[2][:, None] * self.action.proj(o[:, nw:])
        xw = xw + self.world.cross(xw, cond, cond_mask)
        xa = xa + self.action.cross(xa, cond, cond_mask)
        xw = xw + mw[5][:, None] * self.world.mlp(modulate(self.world.norm2(xw), mw[3], mw[4]))
        xa = xa + ma[5][:, None] * self.action.mlp(modulate(self.action.norm2(xa), ma[3], ma[4]))
        return xw, xa


class FinalLayer(nn.Module):
    def __init__(self, width, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, out_dim)
        for m in (self.ada[1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, e):
        shift, scale = self.ada(e).chunk(2, dim=-1)
        return self.out(modulate(self.norm(x), shift, scale))


class LaJEPA(nn.Module):
    def __init__(self, cfg: LaJEPAConfig = LaJEPAConfig()):
        super().__init__()
        self.cfg = cfg
        self.grad_ckpt = False  # activation checkpointing per joint layer (training on the 8 GB GPU)
        W = cfg.width
        self.obs_in = nn.Linear(cfg.feat_dim, W)
        self.fut_in = nn.Linear(cfg.feat_dim, W)
        self.act_in = nn.Linear(cfg.act_dim, W)
        self.cam_emb = nn.Parameter(torch.zeros(cfg.cams, W))
        self.kind_emb = nn.Parameter(torch.zeros(2, W))  # obs, future
        self.act_pos = nn.Parameter(torch.zeros(cfg.horizon, W))
        self.text_in = nn.Linear(cfg.text_dim, W)
        self.state_in = nn.Linear(cfg.state_dim, W)
        self.null_tok = nn.Parameter(torch.zeros(1, W))
        self.null_state = nn.Parameter(torch.zeros(W))
        self.cond_kind = nn.Parameter(torch.zeros(3, W))  # text, state, null
        self.t_world = TimeEmbed(W)
        self.t_action = TimeEmbed(W)
        self.layers = nn.ModuleList([JointLayer(cfg) for _ in range(cfg.depth)])
        self.fut_out = FinalLayer(W, cfg.feat_dim)
        self.act_out = FinalLayer(W, cfg.act_dim)
        for p in (self.cam_emb, self.kind_emb, self.act_pos, self.null_tok, self.null_state, self.cond_kind):
            nn.init.normal_(p, std=0.02)
        self._init_linear()
        self.register_buffer("rope_obs", self._positions(False), persistent=False)
        self.register_buffer("rope_fut", self._positions(True), persistent=False)

    def _init_linear(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.weight.abs().sum() > 0:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _positions(self, future: bool) -> torch.Tensor:
        """(t, h, w) per visual token; future 4x5 cells sit at their centres on the 8x10 observation grid."""
        c = self.cfg
        pos = []
        for _cam in range(c.cams):
            if not future:
                for i in range(c.obs_grid[0]):
                    for j in range(c.obs_grid[1]):
                        pos.append((0.0, i, j))
            else:
                fy, fx = c.obs_grid[0] / c.fut_grid[0], c.obs_grid[1] / c.fut_grid[1]
                for k in range(c.fut_steps):
                    for i in range(c.fut_grid[0]):
                        for j in range(c.fut_grid[1]):
                            pos.append((k + 1.0, (i + 0.5) * fy - 0.5, (j + 0.5) * fx - 0.5))
        return torch.tensor(pos)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _attn_mask(self, B, n_obs, n_fut, n_act, key_keep, device):
        n = n_obs + n_fut + n_act
        m = torch.zeros(n, n, dtype=torch.bool, device=device)
        o, f = slice(0, n_obs), slice(n_obs, n_obs + n_fut)
        a = slice(n_obs + n_fut, n)
        m[o, o] = True
        m[f, o] = True
        m[f, f] = True
        m[a, o] = True
        m[a, a] = True
        m = m[None].expand(B, n, n)
        if key_keep is not None:
            m = m & key_keep[:, None, :]
        return m[:, None]

    def forward(self, obs, fut_noisy, act_noisy, tau_f, tau_a, text, text_mask, state, cam_keep=None,
                drop_text=None, drop_state=None):
        """obs (B,C,80,F), fut_noisy (B,C,S,20,F) or None, act_noisy (B,H,A), tau (B,), text (B,L,T), text_mask
        (B,L), state (B,S). cam_keep (B,C) bool: dropped cameras are hidden from every query and their futures
        unsupervised. drop_text/drop_state (B,) bool: replaced by the null conditioning. -> (v_fut, v_act)."""
        c = self.cfg
        B = obs.shape[0]
        dev = obs.device
        xo = self.obs_in(obs) + self.kind_emb[0] + self.cam_emb[None, :, None]
        xo = xo.flatten(1, 2)
        pos = [self.rope_obs]
        keep = []
        if cam_keep is not None:
            keep.append(cam_keep[:, :, None].expand(B, c.cams, obs.shape[2]).flatten(1))
        if fut_noisy is not None:
            xf = self.fut_in(fut_noisy) + self.kind_emb[1] + self.cam_emb[None, :, None, None]
            xf = xf.flatten(1, 3)
            xw = torch.cat([xo, xf], 1)
            pos.append(self.rope_fut)
            if cam_keep is not None:
                keep.append(cam_keep[:, :, None].expand(B, c.cams, fut_noisy.shape[2] * fut_noisy.shape[3]).flatten(1))
        else:
            xw = xo
        xa = self.act_in(act_noisy) + self.act_pos[None]
        n_obs, n_w = xo.shape[1], xw.shape[1]
        key_keep = None
        if cam_keep is not None:
            key_keep = torch.cat(keep + [torch.ones(B, xa.shape[1], dtype=torch.bool, device=dev)], 1)
        attn_mask = self._attn_mask(B, n_obs, n_w - n_obs, xa.shape[1], key_keep, dev)
        ang = rope_angles(torch.cat(pos, 0), c.rope_split).to(dev)
        cos, sin = ang.cos().to(xw.dtype), ang.sin().to(xw.dtype)

        tt = self.text_in(text) + self.cond_kind[0]
        tm = text_mask.clone()
        if drop_text is not None:
            tm = tm & ~drop_text[:, None]
        st = self.state_in(state) + self.cond_kind[1]
        if drop_state is not None:
            st = torch.where(drop_state[:, None], self.null_state[None].expand_as(st), st)
        nt = (self.null_tok + self.cond_kind[2])[None].expand(B, 1, -1)
        cond = torch.cat([tt, st[:, None], nt], 1)
        cond_mask = torch.cat([tm, torch.ones(B, 2, dtype=torch.bool, device=dev)], 1)

        ew, ea = self.t_world(tau_f), self.t_action(tau_a)
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                xw, xa = torch.utils.checkpoint.checkpoint(layer, xw, xa, ew, ea, cond, cond_mask, attn_mask, cos, sin,
                                                           use_reentrant=False)
            else:
                xw, xa = layer(xw, xa, ew, ea, cond, cond_mask, attn_mask, cos, sin)
        v_fut = None
        if fut_noisy is not None:
            v_fut = self.fut_out(xw[:, n_obs:], ew).view(fut_noisy.shape)
        v_act = self.act_out(xa, ea)
        return v_fut, v_act

    @torch.no_grad()
    def sample_actions(self, obs, text, text_mask, state, steps: int = 10, noise: torch.Tensor | None = None):
        """Euler integration of the action velocity from tau_a=0 (noise) to 1, World DiT timestep fixed at 0 and no
        future tokens (paper, Sec. 3.2). Returns normalised actions (B, H, A)."""
        c = self.cfg
        B = obs.shape[0]
        a = torch.randn(B, c.horizon, c.act_dim, device=obs.device) if noise is None else noise
        tau_f = torch.zeros(B, device=obs.device)
        for i in range(steps):
            tau_a = torch.full((B,), i / steps, device=obs.device)
            _, v = self.forward(obs, None, a, tau_f, tau_a, text, text_mask, state)
            a = a + v.float() / steps
        return a
