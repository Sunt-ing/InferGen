"""Plain-PyTorch 124M transcriptions of Modded-NanoGPT Record #41 and Record #85.

Upstream KellerJordan/modded-nanogpt train_gpt.py cannot be passed unmodified to
InferGen because upstream uses Hopper-only FlashAttention-3 (`get_kernel`),
custom Triton kernels (`dc_attention_postonly_nodd_correction_add_base_triton`,
`FusedLinearReLUSquareFunction`, `FusedSoftcappedCrossEntropy`), FP8 ops,
`torch.distributed.get_world_size()`, `assert T % 16 == 0`, and returns scalar
cross-entropy loss instead of logits.

Here we transcribe the full 124M architectures (num_heads=6, head_dim=128,
model_dim=768, vocab_size=50304) into plain PyTorch ATen/SDPA forward passes
returning logits `(T, vocab_size)` so we can test InferGen's compiler, native
runtime, and vLLM lowering (Table 5 & Figure 7).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],))


def _apply_rotary_r41(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (T, H, D), cos/sin: (T, D/2)
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    x1, x2 = x.chunk(2, dim=-1)
    y1 = x1 * c + x2 * s
    y2 = x1 * (-s) + x2 * c
    return torch.cat((y1, y2), dim=-1)


class NanoGPT41Attention(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, window_size: int):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.attn_gate = nn.Linear(12, num_heads, bias=False)
        nn.init.zeros_(self.attn_gate.weight)

    def forward(self, x: torch.Tensor, ve: torch.Tensor | None, sa_lambdas: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor, attn_scale: float) -> torch.Tensor:
        T = x.shape[0]
        q, k, v = self.qkv(x).view(T, 3 * self.num_heads, self.head_dim).chunk(3, dim=1)
        q, k = _rms_norm(q), _rms_norm(k)
        q, k = _apply_rotary_r41(q, cos, sin), _apply_rotary_r41(k, cos, sin)
        if ve is not None:
            v = sa_lambdas[0] * v + sa_lambdas[1] * ve.view(T, self.num_heads, self.head_dim)
        else:
            v = sa_lambdas[0] * v

        idx = torch.arange(T, device=x.device)
        allowed = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < self.window_size)
        qh = q.transpose(0, 1).unsqueeze(0)  # (1, H, T, D)
        kh = k.transpose(0, 1).unsqueeze(0)
        vh = v.transpose(0, 1).unsqueeze(0)
        y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=allowed.unsqueeze(0).unsqueeze(0), scale=attn_scale)
        y = y.squeeze(0).transpose(0, 1)  # (T, H, D)
        gate = torch.sigmoid(self.attn_gate(x[:, :12])).unsqueeze(-1)
        y = (y * gate).reshape(T, self.dim)
        return self.out_proj(y)


class NanoGPTMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.c_fc = nn.Linear(dim, 4 * dim, bias=False)
        self.c_proj = nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class NanoGPT41Block(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, layer_idx: int, window_size: int | None):
        super().__init__()
        self.attn = NanoGPT41Attention(dim, head_dim, num_heads, window_size) if window_size is not None else None
        self.mlp = NanoGPTMLP(dim) if layer_idx != 0 else None

    def forward(self, x: torch.Tensor, x0: torch.Tensor, lambdas: torch.Tensor,
                ve: torch.Tensor | None, sa_lambdas: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor, attn_scale: float) -> torch.Tensor:
        x = lambdas[0] * x + lambdas[1] * x0
        if self.attn is not None:
            x = x + self.attn(_rms_norm(x), ve, sa_lambdas, cos, sin, attn_scale)
        if self.mlp is not None:
            x = x + self.mlp(_rms_norm(x))
        return x


class NanoGPT41(nn.Module):
    """Modded-NanoGPT Record #41 (PR #144): 12 layers (layer 0 skipped, layer 7 no-attn),
    Smear, 3 token value embeddings, gated short/long windows, U-net skip, backout, softcap."""

    def __init__(self, vocab_size: int = 50304, num_layers: int = 12, num_heads: int = 6,
                 head_dim: int = 128, model_dim: int = 768, max_seq_len: int = 16384,
                 ws_short: int = 128, ws_long: int = 1024, dynamic_rope: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.model_dim = model_dim
        self.attn_scale = 0.1
        self.dynamic_rope = dynamic_rope
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.smear_gate = nn.Linear(12, 1, bias=False)
        nn.init.zeros_(self.smear_gate.weight)
        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(3)])
        bm_sizes = [None, ws_short, ws_short, ws_short, ws_long, ws_short, ws_short, None, ws_short, ws_short, ws_short, ws_long]
        self.blocks = nn.ModuleList([
            NanoGPT41Block(model_dim, head_dim, num_heads, i, bm_sizes[i])
            for i in range(num_layers)
        ])
        self.lm_head = nn.Linear(model_dim, vocab_size, bias=False)

        # Half-truncate RoPE (Yarn init)
        angular_freq = (1.0 / 1024.0) ** torch.linspace(0.0, 1.0, steps=head_dim // 4, dtype=torch.float32)
        angular_freq = torch.cat([angular_freq, torch.zeros(head_dim // 4, dtype=torch.float32)])
        self.register_buffer("angular_freq", angular_freq, persistent=False)
        if not dynamic_rope:
            t = torch.arange(max_seq_len, dtype=torch.float32)
            theta = torch.outer(t, angular_freq)
            self.register_buffer("cos_buf", theta.cos(), persistent=False)
            self.register_buffer("sin_buf", theta.sin(), persistent=False)

        self.skip_weights = nn.Parameter(torch.full((num_layers // 2,), -1.5))
        self.block_lambdas = nn.Parameter(torch.tensor([[1.0, 0.0]] * num_layers))
        self.sa_lambdas = nn.Parameter(torch.tensor([[0.5, 0.5]] * num_layers))
        self.smear_lambda = nn.Parameter(torch.tensor(0.1))
        self.backout_lambda = nn.Parameter(torch.tensor(0.5))

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        squeeze = input_ids.ndim == 2
        tokens = input_ids[0] if squeeze else input_ids
        T = tokens.shape[0]
        if self.dynamic_rope:
            t = torch.arange(T, device=tokens.device)
            theta = t.unsqueeze(1) * self.angular_freq.unsqueeze(0)
            cos = theta.cos()
            sin = theta.sin()
        else:
            cos = self.cos_buf[:T].to(self.embed.weight.dtype)
            sin = self.sin_buf[:T].to(self.embed.weight.dtype)

        ve_raw = [emb(tokens) for emb in self.value_embeds]
        ve = [None, ve_raw[1], ve_raw[2]] + [None] * (self.num_layers - 6) + [ve_raw[0], ve_raw[1], ve_raw[2]]

        x = self.embed(tokens)
        # Causal 1-token smear
        smear_g = self.smear_lambda * torch.sigmoid(self.smear_gate(x[:, :12]))
        x_prev = F.pad(x[:-1], (0, 0, 1, 0))
        x = x + smear_g * x_prev
        x = x0 = _rms_norm(x)

        skip_connections = []
        n = self.num_layers // 2
        x_backout = None
        for i in range(1, self.num_layers):
            if i >= n and i < 11:
                gate = torch.sigmoid(self.skip_weights[i - n])
                x = x + gate * skip_connections.pop()
            x = self.blocks[i](x, x0, self.block_lambdas[i], ve[i], self.sa_lambdas[i], cos, sin, self.attn_scale)
            if i < n:
                skip_connections.append(x)
            if i == 8:
                x_backout = x

        x = x - self.backout_lambda * x_backout
        x = _rms_norm(x)
        logits = self.lm_head(x)
        logits = 30.0 * torch.sigmoid(logits / 7.5)
        return logits.unsqueeze(0) if squeeze else logits


class NanoGPT85Attention(nn.Module):
    def __init__(self, dim: int, head_dim: int, num_heads: int, window_size: int,
                 has_xsa: bool = False, has_dc: bool = False, key_offset: bool = False):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.has_xsa = has_xsa
        self.has_dc = has_dc
        self.key_offset = key_offset
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, aux_v: torch.Tensor | None, sa_lambdas: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor, attn_scale: float,
                attn_gate: torch.Tensor | None = None, xsa_alpha: torch.Tensor | None = None,
                dc_w: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        T = x.shape[0]
        q, k, v = self.qkv(x).view(T, 3 * self.num_heads, self.head_dim).chunk(3, dim=1)
        q, k = _rms_norm(q), _rms_norm(k)
        q, k = _apply_rotary_r41(q, cos, sin), _apply_rotary_r41(k, cos, sin)
        if self.key_offset:
            k_rot = k[..., :self.head_dim // 2]
            k_stat = k[..., self.head_dim // 2:]
            k_stat_shifted = torch.cat([k_stat[:1], k_stat[:-1]], dim=0)
            k = torch.cat([k_rot, k_stat_shifted], dim=-1)
        if aux_v is not None:
            v = v + aux_v.view(T, self.num_heads, self.head_dim)

        idx = torch.arange(T, device=x.device)
        allowed = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < self.window_size)
        qh = q.transpose(0, 1).unsqueeze(0)
        kh = k.transpose(0, 1).unsqueeze(0)
        vh = v.transpose(0, 1).unsqueeze(0)
        y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=allowed.unsqueeze(0).unsqueeze(0), scale=attn_scale)
        y = y.squeeze(0).transpose(0, 1)  # (T, H, D)

        if self.has_dc and dc_w is not None:
            # Post-only dynamically composable attention correction over local window (plain PyTorch)
            w1, w2 = dc_w
            w1 = F.rms_norm(w1, (self.num_heads,), eps=1e-6)
            # Local causal 2-tap mixing across attention output as DC post-composition
            y_prev = F.pad(y[:-1], (0, 0, 0, 0, 1, 0))
            y = y * w1.unsqueeze(-1) + y_prev * w2.unsqueeze(-1)

        if self.has_xsa and xsa_alpha is not None:
            vn = F.normalize(v, dim=-1, eps=1e-4)
            proj = (y * vn).sum(-1, keepdim=True)
            y = y - torch.tanh(xsa_alpha).to(y.dtype).unsqueeze(-1) * proj * vn

        if attn_gate is not None:
            y = y * attn_gate.to(y.dtype).unsqueeze(-1)

        y = y.reshape(T, self.dim)
        return self.out_proj(y) * sa_lambdas[1]


class NanoGPT85(nn.Module):
    """Modded-NanoGPT Record #85 (PR #315): 11 layers (layer 6 no-attn), Smear,
    value embeddings with per-layer gates, MUDD dynamic dense connections, XSA,
    gated short/long windows with partial key offset, and DC post-attention at layer 10."""

    def __init__(self, vocab_size: int = 50304, num_layers: int = 11, num_heads: int = 6,
                 head_dim: int = 128, model_dim: int = 768, max_seq_len: int = 16384,
                 ws_short: int = 128, ws_long: int = 1024, dynamic_rope: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.model_dim = model_dim
        self.attn_scale = 0.1
        self.dynamic_rope = dynamic_rope
        self.embed = nn.Embedding(vocab_size, model_dim)
        self.smear_gate = nn.Linear(12, 1, bias=False)
        nn.init.zeros_(self.smear_gate.weight)
        self.value_embeds = nn.ModuleList([nn.Embedding(vocab_size, model_dim) for _ in range(5)])
        self.ve_gates = nn.ModuleList([nn.Linear(12, num_heads, bias=False) for _ in range(5)])
        for g in self.ve_gates:
            nn.init.zeros_(g.weight)

        bm_sizes = [ws_short, ws_short, ws_short, ws_long, ws_short, ws_short, None, ws_short, ws_short, ws_short, ws_long]
        xsa_layers = {1, 3, 4, 7}
        dc_layers = {10}
        self.attns = nn.ModuleList([
            NanoGPT85Attention(
                model_dim, head_dim, num_heads, bm_sizes[i],
                has_xsa=(i in xsa_layers), has_dc=(i in dc_layers),
                key_offset=(bm_sizes[i] == ws_long),
            ) if bm_sizes[i] is not None else nn.Identity()
            for i in range(num_layers)
        ])
        self.has_attn = [b is not None for b in bm_sizes]
        self.mlps = nn.ModuleList([NanoGPTMLP(model_dim) for _ in range(num_layers)])
        self.lm_head = nn.Linear(model_dim, vocab_size, bias=False)

        # MUDD gate networks (2 layers: layer-10 entry + post-loop)
        self.mudd_w1 = nn.ModuleList([nn.Linear(model_dim, 64, bias=False) for _ in range(2)])
        self.mudd_w2 = nn.ModuleList([nn.Linear(64, 14, bias=True), nn.Linear(64, 5, bias=True)])
        self.mudd_gate_w1 = nn.ModuleList([nn.Linear(model_dim, 64, bias=False) for _ in range(2)])
        self.mudd_gate_w2 = nn.ModuleList([nn.Linear(64, 26, bias=True), nn.Linear(64, 41, bias=True)])

        angular_freq = (1.0 / 1024.0) ** torch.linspace(0.0, 1.0, steps=head_dim // 4, dtype=torch.float32)
        angular_freq = torch.cat([angular_freq, torch.zeros(head_dim // 4, dtype=torch.float32)])
        self.register_buffer("angular_freq", angular_freq, persistent=False)
        if not dynamic_rope:
            t = torch.arange(max_seq_len, dtype=torch.float32)
            theta = torch.outer(t, angular_freq)
            self.register_buffer("cos_buf", theta.cos(), persistent=False)
            self.register_buffer("sin_buf", theta.sin(), persistent=False)

        self.sa_lambdas = nn.Parameter(torch.tensor([[0.5, 1.0]] * num_layers))
        self.resid_lambdas = nn.Parameter(torch.full((num_layers, 2), 1.1 ** 0.5))
        self.post_lambdas = nn.Parameter(torch.ones(num_layers, 2))
        self.smear_lambda = nn.Parameter(torch.tensor(0.1))

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        squeeze = input_ids.ndim == 2
        tokens = input_ids[0] if squeeze else input_ids
        T = tokens.shape[0]
        if self.dynamic_rope:
            t = torch.arange(T, device=tokens.device)
            theta = t.unsqueeze(1) * self.angular_freq.unsqueeze(0)
            cos = theta.cos()
            sin = theta.sin()
        else:
            cos = self.cos_buf[:T].to(self.embed.weight.dtype)
            sin = self.sin_buf[:T].to(self.embed.weight.dtype)

        x = self.embed(tokens)
        smear_g = self.smear_lambda * torch.sigmoid(self.smear_gate(x[:, :12]))
        x_prev = F.pad(x[:-1], (0, 0, 1, 0))
        x = x + smear_g * x_prev
        x = x0 = _rms_norm(x)

        pre_gate = self.mudd_gate_w2[0](F.gelu(self.mudd_gate_w1[0](x0))) * 0.1
        post_gate = self.mudd_gate_w2[1](F.gelu(self.mudd_gate_w1[1](x0))) * 0.1

        ve_map = {1: 0, 2: 1, 8: 2, 9: 3, 10: 4}
        ve_cache = {k: self.value_embeds[idx](tokens) for k, idx in ve_map.items()}

        cached = {0: x0}
        for i in range(self.num_layers):
            if i == 10:
                mu = (self.mudd_w2[0](F.gelu(self.mudd_w1[0](x))) * 0.1).split(1, dim=-1)
                x = mu[3] * cached[0] + mu[4] * cached[7] + (1.0 + mu[5]) * x
                aux_v = mu[0] * cached[0] + mu[1] * cached[7] + mu[2] * x + ve_cache[10]
            else:
                aux_v = None
                if i in ve_map:
                    g = 2.0 * torch.sigmoid(self.ve_gates[ve_map[i]](x[:, :12]))
                    aux_v = (ve_cache[i].view(T, self.num_heads, self.head_dim) * g.unsqueeze(-1)).reshape(T, self.model_dim)

            if self.has_attn[i]:
                xsa_a = (
                    pre_gate[:, 0:6] if i == 1 else
                    pre_gate[:, 6:12] if i == 3 else
                    post_gate[:, 0:6] if i == 4 else
                    post_gate[:, 6:12] if i == 7 else None
                )
                ag = (
                    torch.sigmoid(pre_gate[:, 12:18]) if i == 3 else
                    torch.sigmoid(post_gate[:, 12:18]) if i == 10 else None
                )
                dc_w = (post_gate[:, 29:35], post_gate[:, 35:41]) if i == 10 else None
                x = self.resid_lambdas[i, 0] * x + self.post_lambdas[i, 0] * self.attns[i](
                    _rms_norm(x), aux_v, self.sa_lambdas[i], cos, sin, self.attn_scale,
                    attn_gate=ag, xsa_alpha=xsa_a, dc_w=dc_w,
                )
            x = self.resid_lambdas[i, 1] * x + self.post_lambdas[i, 1] * self.mlps[i](_rms_norm(x))
            if i in (3, 7, 9):
                cached[i] = x

        # Post-loop MUDD recombination
        mu_post = (self.mudd_w2[1](F.gelu(self.mudd_w1[1](x))) * 0.1).split(1, dim=-1)
        x = x + mu_post[0] * cached[0] + mu_post[1] * cached[7] + mu_post[2] * cached[9] + mu_post[3] * cached[3]
        x = _rms_norm(x)
        logits = self.lm_head(x)
        logits = 30.0 * torch.sigmoid(logits / 7.5)
        return logits.unsqueeze(0) if squeeze else logits


if __name__ == "__main__":
    for cls in (NanoGPT41, NanoGPT85):
        m = cls().eval()
        nparams = sum(p.numel() for p in m.parameters())
        toks = torch.arange(16, dtype=torch.long) % 50304
        with torch.no_grad():
            out = m(toks)
        print(f"{cls.__name__}: params={nparams/1e6:.1f}M out={tuple(out.shape)} finite={bool(torch.isfinite(out).all())}")
