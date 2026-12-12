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

    def forward(self, x):
        B, T, C = x.shape
        H = self.heads
        d = C // H  # features per head

        # Each input row makes three rows of C numbers, stored side by side.
        packed = self.qkv(x)
        q = packed[..., :C]
        k = packed[..., C:2*C]
        v = packed[..., 2*C:]

        # Group adjacent features into heads. Keep positions in their original order.
        q = q.reshape(B, T, H, d)
        k = k.reshape(B, T, H, d)
        v = v.reshape(B, T, H, d)

        # Each head needs its own T by d matrix. Swap the time and head axes.
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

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


# Classroom experiment. Run with Python 3.11+ and PyTorch 2.x on CPU.
import argparse
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text', type=Path, help='UTF-8, one unique document per line')
    parser.add_argument('--memorize', action='store_true')
    parser.add_argument('--save', type=Path, help='New file for inference weights')
    parser.add_argument('--steps', type=int, default=300)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(73)
    docs = (args.text.read_text().splitlines() if args.text else [
        f'{name} hid a {color} {item}. the {item} was {color}.'
        for name in 'mia leo sam jo tom eve ana ben'.split()
        for color in 'red blue gold pink green gray'.split()
        for item in 'ball key hat sock toy book'.split()])
    docs = sorted(set(s.strip() for s in docs if s.strip()))
    random.Random(73).shuffle(docs)
    cut = int(.9 * len(docs))
    def encode(lines):
        return torch.tensor(list(('\n'.join(lines)+'\n').encode()), dtype=torch.long)
    train, valid = encode(docs[:cut]), encode(docs[cut:])
    B, T = 8, 48
    assert min(len(train), len(valid)) > T, 'Provide more documents'
    def batch(data, starts):
        window = data[starts[:, None] + torch.arange(T+1)]
        return window[:, :-1], window[:, 1:]
    fixed = batch(train, torch.arange(B) % (len(train)-T))
    check = batch(valid, torch.arange(0, len(valid)-T, T)[:64])
    model = GPT(Config(256, T, 2, 64, 4))
    x, y = fixed
    assert torch.equal(x[:, 1:], y[:, :-1])
    changed = x.clone()
    changed[:, 24:] = (changed[:, 24:] + 1) % 256
    with torch.no_grad():
        torch.testing.assert_close(model(x)[:, :24], model(changed)[:, :24])
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    for step in range(args.steps+1):
        if step % 50 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                def score(pair):
                    return loss_for(model(pair[0]), pair[1]).item()
                print(step, 'fixed train %.3f  validation %.3f' % (score(fixed), score(check)))
            model.train()
        if step == args.steps:
            break
        x, y = fixed if args.memorize else batch(train, torch.randint(len(train)-T, (B,)))
        opt.zero_grad(set_to_none=True)
        loss = loss_for(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    if args.save:
        with args.save.open("xb") as output:
            torch.save(dict(config=vars(model.cfg), weights=model.state_dict()), output)
    model.eval()
    with torch.no_grad():
        ids = encode([docs[0]])[-1:].view(1, 1)  # newline
        for _ in range(160):
            z = model(ids[:, -T:], last_only=True)[:, -1]
            ids = torch.cat([ids, torch.multinomial((z/.8).softmax(-1), 1)], 1)
        sample = bytes(ids[0].tolist()).decode(errors='replace')
        print(''.join(c if c.isprintable() or c == '\n' else '?' for c in sample))


if __name__ == '__main__':
    main()
