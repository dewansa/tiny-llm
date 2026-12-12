"""One intervention per run, fixed initialization and order within each seed."""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from gpu_data import download
from model import Config, GPT, loss_for
from replay import REVISION
from train import batch, evaluate, rate, stream

CASES = ["baseline", "no_position", "no_attention", "no_mlp",
         "no_residual", "peek", "repeat"]
STEPS = 1024
ROWS = 64
LENGTH = 256
N = ROWS * LENGTH


class Intervention(GPT):
    """Leave all weights initialized identically, then bypass selected operations."""
    case = "baseline"

    def forward(self, ids, *, last_only=False):
        x = self.token(ids)
        if self.case != "no_position":
            x = x + self.position(torch.arange(ids.size(1), device=ids.device))
        for block in self.blocks:
            a = block.attention
            if self.case != "no_attention":
                z = block.norm1(x)
                if self.case == "peek":
                    q, k, v = map(a.split_heads, a.qkv(z).chunk(3, -1))
                    # Deliberately invalid training control. The next word is visible.
                    mixed = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                    message = a.out(mixed.transpose(1, 2).reshape_as(x))
                else:
                    message = a(z)
                x = message if self.case == "no_residual" else x + message
            if self.case != "no_mlp":
                update = block.mlp(block.norm2(x))
                x = update if self.case == "no_residual" else x + update
        if last_only:
            x = x[:, -1:]
        return F.linear(self.norm(x), self.token.weight)


@torch.no_grad()
def greedy(net, tok):
    ids = tok.encode("The little girl was very").ids
    prefix = len(ids)
    for _ in range(36):
        scores = net(torch.tensor([ids], device="cuda"), last_only=True)
        next_id = scores[0, -1].argmax().item()
        if next_id == 0:
            break
        ids.append(next_id)
    return tok.decode(ids[prefix:])


def one(case, seed, train, val, tok):
    torch.manual_seed(seed)
    net = Intervention(Config(4096, LENGTH, 6, 384, 6)).cuda()
    net.case = case
    groups = [dict(params=[p for p in net.parameters() if (p.ndim >= 2) == decay],
                   weight_decay=.1 if decay else 0.) for decay in (True, False)]
    opt = torch.optim.AdamW(groups, lr=.001, betas=(.9, .95), fused=True)
    history, trace = [], []
    for step in range(1, STEPS+1):
        offset = (step-1) % 2 if case == "repeat" else step-1
        x, y = batch(train, offset*N, ROWS, LENGTH)
        for group in opt.param_groups:
            group["lr"] = rate(step, STEPS, .001)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_for(net(x), y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        trace.append(torch.stack([loss.detach(), norm.detach()]))
        if step in [1, 8, 32] or step % 64 == 0:
            apparent = evaluate(net, val, ROWS, 2)
            if case == "peek":
                net.case = "baseline"
                valid = evaluate(net, val, ROWS, 2)
                net.case = case
            else:
                valid = apparent
            history.append(dict(step=step, train=loss.item(), val=valid, apparent=apparent))
    if case == "peek":
        net.case = "baseline"
    return dict(case=case, seed=seed, history=history, greedy=greedy(net, tok),
                active_parameters=sum(p.numel() for p in net.parameters() if p.grad is not None),
                trace=torch.stack(trace).cpu().tolist())


def run():
    root = Path("ablation_data")
    hashes = download(root, REVISION, pilot_only=True, prefix_end=105000)
    train = stream(root, "train", "cuda")
    val = stream(root, "validation", "cuda")
    tok = Tokenizer.from_file(str(root/"tokenizer.json"))
    results = []
    for seed in [41, 42]:
        for case in CASES:
            row = one(case, seed, train, val, tok)
            print(case, seed, row["history"][-1], flush=True)
            results.append(row)
    return dict(gpu=torch.cuda.get_device_name(), steps=STEPS, tokens_per_step=N,
                tokenizer_sha256=hashlib.sha256((root/"tokenizer.json").read_bytes()).hexdigest(),
                sha256=hashes, runs=results, columns=["train_loss","grad_norm_before_clipping"])


if __name__ == "__main__":
    Path("ablation.json").write_text(json.dumps(run(), indent=2, allow_nan=False))
