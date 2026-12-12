"""A decoder-only Transformer. B = rows, T = positions, C = features, H = heads."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int
    layers: int
    width: int
    heads: int

    def __post_init__(self):
        if self.width % self.heads:
            raise ValueError("Each head needs an equal slice of the features")


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.out = nn.Linear(cfg.width, cfg.width)

    def split_heads(self, x):
        B, T, C = x.shape
        # Make the head axis explicit, then move it next to the batch axis.
        return x.reshape(B, T, self.heads, C // self.heads).transpose(1, 2)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(self.split_heads, (q, k, v))
        # tensor_lab.py unpacks this operation one line at a time.
        mix = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        joined = mix.transpose(1, 2).reshape(B, T, C)
        return self.out(joined)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = cfg.width
        self.norm1 = nn.LayerNorm(C)
        self.attention = Attention(cfg)
        self.norm2 = nn.LayerNorm(C)
        self.mlp = nn.Sequential(nn.Linear(C, 4*C), nn.GELU(), nn.Linear(4*C, C))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))  # mix across positions
        x = x + self.mlp(self.norm2(x))        # transform each position separately
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.layers)))
        self.norm = nn.LayerNorm(cfg.width)
        self.apply(self.initialize)
        # Keep the sum of many residual updates from growing too quickly.
        for block in self.blocks:
            for projection in (block.attention.out, block.mlp[-1]):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2*cfg.layers))

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, ids, *, last_only=False):
        _, T = ids.shape
        if T > self.cfg.context:
            raise ValueError("Input exceeds the learned position table")
        positions = torch.arange(T, device=ids.device)
        x = self.token(ids) + self.position(positions)
        x = self.norm(self.blocks(x))
        if last_only:
            x = x[:, -1:, :]
        # Weight tying. The same table reads tokens and scores possible next tokens.
        return F.linear(x, self.token.weight)


def loss_for(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())
