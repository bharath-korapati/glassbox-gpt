"""A small GPT: pre-norm decoder-only transformer with a KV cache.

Two hooks make the glass box inspector possible:
  * head_mask  (n_layer, n_head): multiply a head's output by 0 to switch it off
  * trace=True: also return attention weights and the residual stream per layer
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.n_embd % cfg.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, head_mask=None, past=None):
        B, T, C = x.shape
        # (B, T, 3C) -> three tensors of shape (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        S = k.size(2)  # total length, including cached tokens

        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        # Query t sits at absolute position (S - T + t) and may not look past it.
        future = torch.ones(T, S, dtype=torch.bool, device=x.device).triu(S - T + 1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)

        out = self.drop(weights) @ v
        if head_mask is not None:
            out = out * head_mask.view(1, -1, 1, 1)
        out = self.proj(out.transpose(1, 2).reshape(B, T, C))
        return self.drop(out), weights, (k, v)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd), nn.Dropout(cfg.dropout))

    def forward(self, x, head_mask=None, past=None):
        a, weights, present = self.attn(self.ln1(x), head_mask, past)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, weights, present


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)
        # Scale residual projections so variance does not grow with depth.
        for name, p in self.named_parameters():
            if name.endswith(("attn.proj.weight", "mlp.2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def unembed(self, resid):
        """Turn a residual stream into logits. On a middle layer: the logit lens."""
        return self.head(self.ln_f(resid))

    def forward(self, idx, targets=None, head_mask=None, past=None, trace=False):
        T = idx.size(1)
        start = past[0][0].size(2) if past else 0
        if start + T > self.cfg.block_size:
            raise ValueError(f"sequence of {start + T} exceeds block_size {self.cfg.block_size}")
        x = self.drop(self.tok(idx) + self.pos(torch.arange(start, start + T, device=idx.device)))
        resid, attn, present = [x], [], []
        for i, block in enumerate(self.blocks):
            x, w, kv = block(x, None if head_mask is None else head_mask[i],
                             past[i] if past else None)
            present.append(kv)
            if trace:
                resid.append(x)
                attn.append(w)
        logits = self.unembed(x)
        out = {"logits": logits, "past": present}
        if targets is not None:
            out["loss"] = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if trace:
            out["resid"], out["attn"] = resid, attn
        return out

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50,
                 use_cache=True, generator=None):
        """temperature=0 means greedy decoding."""
        self.eval()
        past = None
        for _ in range(max_new_tokens):
            full = past is not None and past[0][0].size(2) >= self.cfg.block_size
            if past is None or full or not use_cache:
                # Learned positions cannot slide, so a full cache is rebuilt from
                # half a window. That leaves room for many cheap cached steps.
                keep = self.cfg.block_size // 2 if full else self.cfg.block_size
                out = self(idx[:, -keep:])
            else:
                out = self(idx[:, -1:], past=past)
            past = out["past"] if use_cache else None
            logits = out["logits"][:, -1]
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
