"""Small language models for the Craftax SLM experiments (all ~5M parameters).

* ``GPT2LM``   - GPT-2 (HF GPT2LMHeadModel) over a fixed byte-level BPE tokenizer.
* ``HNetLM``   - 1-stage H-Net over raw UTF-8 bytes (Hwang et al. 2025, "Dynamic Chunking for
                 End-to-End Hierarchical Sequence Modeling"), re-implemented in pure PyTorch after
                 the authors' code (github.com/goombalab/hnet, hnet/models/hnet.py, hnet/modules/dc.py):
                 Mamba-2 encoder -> routing module (cosine-similarity boundary probabilities) ->
                 chunk layer -> main network on chunks -> EMA dechunk layer -> STE-weighted residual ->
                 Mamba-2 decoder -> byte LM head.  ``inner="hnet"`` uses the authors' main-network
                 block (pre-RMSNorm, rotary MHA, SwiGLU); ``inner="gpt2"`` plugs in a GPT-2 stack
                 (HF GPT2Model: LayerNorm, learned absolute positions over chunks, GELU MLP), i.e. the
                 "GPT-2 + H-Net" hybrid.
The Mamba-2 mixer uses the chunked SSD reference algorithm ("ssd_minimal") instead of the Triton
kernels, because mamba_ssm does not build against this image's CUDA 13 / torch 2.14 toolchain.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ============================================================================ Mamba-2 (pure torch)
def segsum(x):
    T = x.size(-1)
    x = repeat(x, "... d -> ... d e", e=T)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def ssd(X, A, B, C, block_len):
    """X (b,l,h,p), A (b,l,h), B/C (b,l,h,n); l divisible by block_len. Returns Y (b,l,h,p)."""
    X, A, B, C = [rearrange(t, "b (c l) ... -> b c l ...", l=block_len) for t in (X, A, B, C)]
    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)
    L = torch.exp(segsum(A))
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)[:, :-1]
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, new_states, torch.exp(A_cumsum))
    return rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(d))

    def forward(self, x, z=None):
        if z is not None:
            x = x * F.silu(z)
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class Mamba2(nn.Module):
    def __init__(self, d_model, d_state=64, d_conv=4, expand=2, headdim=32, chunk=64):
        super().__init__()
        self.d_inner = expand * d_model
        self.nheads = self.d_inner // headdim
        self.headdim, self.d_state, self.chunk = headdim, d_state, chunk
        conv_dim = self.d_inner + 2 * d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1)
        dt = torch.exp(torch.rand(self.nheads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        b, l, _ = u.shape
        pad = (-l) % self.chunk
        zxbcdt = self.in_proj(u)
        z, xBC, dt = torch.split(zxbcdt, [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], dim=-1)
        xBC = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :l].transpose(1, 2))
        x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias)  # (b,l,h)
        A = -torch.exp(self.A_log.float())
        xh = rearrange(x, "b l (h p) -> b l h p", p=self.headdim).float()
        Bh = repeat(Bm.float(), "b l n -> b l h n", h=self.nheads)
        Ch = repeat(Cm.float(), "b l n -> b l h n", h=self.nheads)
        X, Ad = xh * dt[..., None], A * dt
        if pad:
            X, Ad, Bh, Ch = [F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (X, Ad, Bh, Ch)]
        y = ssd(X, Ad, Bh, Ch, self.chunk)[:, :l]
        y = y + xh * self.D[:, None]
        y = rearrange(y, "b l h p -> b l (h p)").to(u.dtype)
        return self.out_proj(self.norm(y, z))


# ============================================================================ Transformer (H-Net style)
def rotary(x, base=10000.0):
    """x: (b, h, l, d). Full-dim rotary embedding (GPT-NeoX style)."""
    d, l = x.shape[-1], x.shape[-2]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device).float() / d))
    f = torch.outer(torch.arange(l, device=x.device).float(), inv)
    cos, sin = f.cos().to(x.dtype), f.sin().to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class MHA(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, key_padding=None):
        q, k, v = rearrange(self.Wqkv(x), "b l (t h d) -> t b h l d", t=3, h=self.h)
        q, k = rotary(q), rotary(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(rearrange(y, "b h l d -> b l (h d)"))


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.fc1 = nn.Linear(d, 2 * hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        a, g = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(a * F.silu(g))


class Block(nn.Module):
    """Pre-norm residual block; ``mixer`` is Mamba2 or MHA; optional SwiGLU MLP (as in H-Net Isotropic)."""

    def __init__(self, d, kind, heads=8, d_mlp=0, dropout=0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)  # residual dropout (training only; 0 in every model before round 8)
        self.norm1 = RMSNorm(d)
        self.mixer = Mamba2(d) if kind == "m" else MHA(d, heads)
        self.mlp = SwiGLU(d, d_mlp) if d_mlp else None
        self.norm2 = RMSNorm(d) if d_mlp else None

    def forward(self, x):
        x = x + self.drop(self.mixer(self.norm1(x)))
        if self.mlp is not None:
            x = x + self.drop(self.mlp(self.norm2(x)))
        return x


class Isotropic(nn.Module):
    def __init__(self, d, layout, heads=8, d_mlp=0, dropout=0.0):
        super().__init__()
        kind, n = layout[0], int(layout[1:])
        self.layers = nn.ModuleList([Block(d, kind, heads, d_mlp, dropout) for _ in range(n)])
        self.norm = RMSNorm(d)

    def forward(self, x, mask=None):
        for blk in self.layers:
            x = blk(x)
        return self.norm(x)


class GPT2Inner(nn.Module):
    """GPT-2 transformer stack (HF GPT2Model) used as the H-Net main network."""

    def __init__(self, d, n_layer, n_head, n_positions, dropout=0.0):
        super().__init__()
        from transformers import GPT2Config, GPT2Model
        cfg = GPT2Config(vocab_size=1, n_embd=d, n_layer=n_layer, n_head=n_head, n_positions=n_positions,
                         resid_pdrop=dropout, embd_pdrop=0.0, attn_pdrop=0.0)
        self.gpt2 = GPT2Model(cfg)
        self.gpt2.wte = None  # chunk vectors come from the H-Net encoder (inputs_embeds)

    def forward(self, x, mask=None):
        # Causal attention: padded chunks sit at the end of each row, so they never affect valid chunks.
        return self.gpt2(inputs_embeds=x).last_hidden_state


# ============================================================================ H-Net
class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.ones_like(x)

    @staticmethod
    def backward(ctx, g):
        return g


def ema_dechunk(h, p):
    """EMA over chunk sequence: out_t = p_t h_t + (1-p_t) out_{t-1}. h (b,m,d), p (b,m) in (0,1)."""
    logq = torch.log1p(-p)  # log(1-p)
    cum = torch.cumsum(logq, dim=-1)  # (b,m)
    W = cum[:, :, None] - cum[:, None, :]  # sum_{s<r<=t} log(1-p_r)
    m = h.shape[1]
    tril = torch.tril(torch.ones(m, m, dtype=torch.bool, device=h.device))
    W = torch.exp(W.masked_fill(~tril, -torch.inf)) * p[:, None, :]
    return torch.bmm(W, h.float())


MAX_LINE, MAX_COL, NEWLINE = 63, 127, 10


def line_col(ids):
    """(line index, column, starts-a-line) of every byte; line = newlines before it, column = bytes since the line start."""
    prev_nl = F.pad(ids[:, :-1] == NEWLINE, (1, 0), value=False)
    pos = torch.arange(ids.shape[1], device=ids.device)[None].expand_as(ids)
    start = torch.where(prev_nl | (pos == 0), pos, torch.zeros_like(pos)).cummax(1).values
    return torch.cumsum(prev_nl.long(), 1).clamp(max=MAX_LINE), (pos - start).clamp(max=MAX_COL), prev_nl


@dataclass
class HNetOut:
    logits: torch.Tensor
    boundary_prob: torch.Tensor  # (b,l)  p_t
    boundary_mask: torch.Tensor  # (b,l)  b_t
    n_chunks: torch.Tensor  # (b,)
    forced: torch.Tensor = None  # (b,l) boundaries imposed by line_bounds / grid_lines (excluded from the ratio loss)


class HNetLM(nn.Module):
    def __init__(self, d_outer=192, d_inner=256, enc="m2", dec="m2", main_layers=6, heads=8, inner="hnet",
                 n_positions=2048, vocab=256, pos2d=False, line_bounds=False, grid_lines=None, chunk_pos2d=False, dropout=0.0):
        super().__init__()
        self.inner_kind = inner
        self.embed = nn.Embedding(vocab, d_outer)
        # Fix for the map-reading failure (see report): pos2d adds learned line / column embeddings to every byte (2-D text
        # position: a map cell knows its row and column); line_bounds forces a chunk boundary at every line start, so every
        # map row reaches the main network as at least one chunk (the learned router otherwise merges the whole map).
        self.pos2d, self.line_bounds = pos2d, line_bounds
        # grid_lines=(a, b): every byte on input lines a..b (the 9 map rows of the SLM input are lines 4-12) is its own chunk,
        # so the main network sees every map cell (as GPT-2 sees every object token); chunking stays learned everywhere else.
        self.grid_lines = tuple(grid_lines) if grid_lines else None
        if pos2d:
            self.line_emb = nn.Embedding(MAX_LINE + 1, d_outer)
            self.col_emb = nn.Embedding(MAX_COL + 1, d_outer)
        # chunk_pos2d: the main network also receives the line / column of each chunk's first byte as learned embeddings.
        # Needed for the GPT-2 main network: its learned absolute chunk positions do not tell it which map row / column a
        # chunk is (the H-Net main network gets this from relative RoPE offsets: +1 = east, +12 = south).
        self.chunk_pos2d = chunk_pos2d
        if chunk_pos2d:
            self.cline_emb = nn.Embedding(MAX_LINE + 1, d_inner)
            self.ccol_emb = nn.Embedding(MAX_COL + 1, d_inner)
            nn.init.normal_(self.cline_emb.weight, std=0.02)
            nn.init.normal_(self.ccol_emb.weight, std=0.02)
        self.encoder = Isotropic(d_outer, enc)
        self.decoder = Isotropic(d_outer, dec)
        self.q_proj = nn.Linear(d_outer, d_outer, bias=False)
        self.k_proj = nn.Linear(d_outer, d_outer, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(torch.eye(d_outer))
            self.k_proj.weight.copy_(torch.eye(d_outer))
        self.residual_proj = nn.Linear(d_outer, d_outer)
        nn.init.zeros_(self.residual_proj.weight)
        self.pad_dimension = nn.Parameter(torch.zeros(d_inner - d_outer)) if d_inner > d_outer else None
        if inner == "hnet":
            self.main = Isotropic(d_inner, f"T{main_layers}", heads=heads, d_mlp=int(8 * d_inner / 3 / 32) * 32, dropout=dropout)
        else:
            self.main = GPT2Inner(d_inner, main_layers, heads, n_positions, dropout)
        self.lm_head = nn.Linear(d_outer, vocab, bias=False)
        self.d_outer = d_outer
        self._init()

    def _init(self):
        n_res = len(self.encoder.layers) + len(self.decoder.layers)
        for mod in (self.encoder, self.decoder):
            for name, m in mod.named_modules():
                if isinstance(m, nn.Linear):
                    std = 0.02 / math.sqrt(n_res) if ("out_proj" in name or "fc2" in name) else 0.02
                    nn.init.normal_(m.weight, std=std)
        if self.inner_kind == "hnet":
            n_res = len(self.main.layers) * 2
            for name, m in self.main.named_modules():
                if isinstance(m, nn.Linear):
                    std = 0.02 / math.sqrt(n_res) if ("out_proj" in name or "fc2" in name) else 0.02
                    nn.init.normal_(m.weight, std=std)
        nn.init.normal_(self.embed.weight, std=0.02)
        if self.pos2d:
            nn.init.normal_(self.line_emb.weight, std=0.02)
            nn.init.normal_(self.col_emb.weight, std=0.02)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    def embed_ids(self, ids):
        x = self.embed(ids)
        if self.pos2d:
            line, col, _ = line_col(ids)
            x = x + self.line_emb(line) + self.col_emb(col)
        return x

    def routing(self, h, mask, ids=None):
        cos = torch.einsum("bld,bld->bl", F.normalize(self.q_proj(h[:, :-1]), dim=-1),
                           F.normalize(self.k_proj(h[:, 1:]), dim=-1))
        p = torch.clamp((1 - cos) / 2, 0.0, 1.0)
        p = F.pad(p, (1, 0), value=1.0)
        forced = self.forced_bounds(ids) if ids is not None else None
        if forced is not None:
            p = torch.where(forced, torch.ones_like(p), p)
        bmask = (p >= 0.5) & mask
        return p, bmask

    def forced_bounds(self, ids):
        if not (self.line_bounds or self.grid_lines):
            return None
        line, _, starts = line_col(ids)
        f = torch.zeros_like(starts)
        if self.line_bounds:
            f = f | starts
        if self.grid_lines:
            f = f | ((line >= self.grid_lines[0]) & (line <= self.grid_lines[1]))
        return f

    def forward(self, ids, mask):
        """ids (b,l) bytes, mask (b,l) True for real bytes (right padding)."""
        h = self.encoder(self.embed_ids(ids))
        residual = self.residual_proj(h.float())
        p, bmask = self.routing(h, mask, ids)
        # ---- chunk: gather boundary positions to the front of each row
        b, l, d = h.shape
        n = bmask.sum(-1)
        M = int(n.max())
        order = torch.argsort(torch.arange(l, device=h.device)[None] + (~bmask).long() * l, dim=1)[:, :M]
        x = torch.gather(h, 1, order[..., None].expand(-1, -1, d))
        if self.pad_dimension is not None:
            x = torch.cat([x, self.pad_dimension.to(x.dtype).expand(b, M, -1)], dim=-1)
        if self.chunk_pos2d:
            line, col, _ = line_col(ids)
            x = x + (self.cline_emb(torch.gather(line, 1, order)) + self.ccol_emb(torch.gather(col, 1, order))).to(x.dtype)
        x = self.main(x)[..., :d]
        # ---- dechunk (EMA with the selected boundary probabilities), plug back to byte positions
        pc = torch.gather(p.float().clamp(1e-4, 1 - 1e-4), 1, order)
        z = ema_dechunk(x, pc)
        idx = (torch.cumsum(bmask, 1) - 1).clamp(min=0)
        z = torch.gather(z, 1, idx[..., None].expand(-1, -1, d))
        conf = torch.where(bmask, p, 1 - p).float()[..., None]
        h = (z * STE.apply(conf) + residual).to(h.dtype)
        h = self.decoder(h)
        return HNetOut(self.lm_head(h), p, bmask, n, self.forced_bounds(ids))


def ratio_loss(p, bmask, mask, N):
    """H-Net ratio loss (paper Sec. 2.3.2): L = N/(N-1) * ((N-1) F G + (1-F)(1-G)),
    F = fraction of positions selected as boundaries, G = mean boundary probability; padding excluded."""
    m = mask.float()
    cnt = m.sum()
    Fr = (bmask.float() * m).sum() / cnt
    G = (p.float() * m).sum() / cnt
    return N / (N - 1) * ((N - 1) * Fr * G + (1 - Fr) * (1 - G))


# ============================================================================ GPT-2 baseline
def make_gpt2(vocab_size, d=256, n_layer=6, n_head=8, n_positions=1024, dropout=0.0):
    from transformers import GPT2Config, GPT2LMHeadModel
    cfg = GPT2Config(vocab_size=vocab_size, n_embd=d, n_layer=n_layer, n_head=n_head, n_positions=n_positions,
                     resid_pdrop=dropout, embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=0, eos_token_id=0)
    return GPT2LMHeadModel(cfg)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
