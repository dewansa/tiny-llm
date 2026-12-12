"""One training loop for the laptop and the GPU. See study.py for comparisons."""
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import Config, GPT, loss_for


def stream(root, name, device):
    # The shared order is already randomized at the document level.
    return torch.from_numpy(np.fromfile(root / f"{name}.bin", dtype="<u2").astype("int32")).to(device)


def batch(data, start, rows, length):
    n = rows * length
    tokens = data[start:start+n+1].long()
    x = tokens[:-1].view(rows, length)
    y = tokens[1:].view(rows, length)
    return x, y


def rate(step, total, peak):
    """Linear warmup, then a smooth fall to a tenth of the peak."""
    warm = max(1, min(200, total // 10))
    if step <= warm:
        return peak * step / warm
    fraction = (step - warm) / (total - warm)
    return peak * (0.55 + 0.45 * math.cos(math.pi * fraction))


@torch.no_grad()
def evaluate(model, data, rows, count):
    model.eval()
    length = model.cfg.context
    scores = []
    for i in range(count):
        x, y = batch(data, i * rows * length, rows, length)
        scores.append(loss_for(model(x), y))
    model.train()
    return torch.stack(scores).mean().item()


def checkpoint(model, folder, step):
    # Portable inference snapshot. No optimizer state is required for the demo.
    path = folder / f"{step}.pt"
    weights = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
    torch.save(dict(config=asdict(model.cfg), weights=weights), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def fit(cfg: Config, data, folder: Path, steps, rows, peak, seed, pilot=False, trace=False):
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    device = data["train"].device
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    model = GPT(cfg).to(device)
    # Decay matrices. Leave biases and normalization gains alone.
    groups = [dict(params=[p for p in model.parameters() if (p.ndim >= 2) == decay],
                   weight_decay=0.1 if decay else 0.) for decay in (True, False)]
    opt = torch.optim.AdamW(groups, lr=peak, betas=(0.9, 0.95), fused=gpu)
    n = rows * cfg.context
    if steps*n >= len(data["train"]):
        raise ValueError("Prepare more shards or reduce the number of steps")
    meta = dict(config=asdict(cfg), parameters=sum(p.numel() for p in model.parameters()),
                rows=rows, seed=seed, steps=steps, peak=peak, torch=torch.__version__,
                hardware=torch.cuda.get_device_name() if gpu else "CPU",
                precision="BF16 mixed" if gpu else "FP32")
    print(folder, meta, flush=True)
    saves = {0, 1, 8, 32, 100, steps//4, steps//2, steps}
    logs = {steps} if pilot else saves | set(range(0, steps, max(1, steps//36)))
    if trace:
        logs = {0, 1, 4, 8, steps} | set(range(16, steps, 16))
    history = []
    trace_rows = []
    start = time.perf_counter()
    interval = start
    previous = 0
    losses = []
    for step in range(steps+1):
        if step:
            x, y = batch(data["train"], (step-1)*n, rows, cfg.context)
            lr = rate(step, steps, peak)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=gpu):
                loss = loss_for(model(x), y)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
            opt.step()
            losses.append(loss.detach())
            if trace:
                trace_rows.append([step, loss.item(), lr, grad.item()])
        if step in logs:
            train = torch.stack(losses).mean().item() if losses else None
            elapsed = time.perf_counter() - interval
            speed = round((step-previous)*n / elapsed)
            val = evaluate(model, data["validation"], rows, min(8, max(2, 32768//n)))
            if not math.isfinite(val):
                raise FloatingPointError(f"Unstable at step {step}")
            row = dict(step=step, tokens=step*n, train=train, val=val,
                       lr=lr if step else 0, grad=grad.item() if step else None,
                       speed=speed, seconds=time.perf_counter()-start)
            if not pilot and step in saves:
                checkpoint(model, folder, step)
                row["snapshot"] = True
            history.append(row)
            if step == steps and not pilot:
                meta["test"] = evaluate(model, data["test"], rows, min(32, 450000//n))
            meta["peak_bytes"] = torch.cuda.max_memory_allocated() if gpu else None
            meta["history"] = history
            tmp = folder / "run.tmp"
            tmp.write_text(json.dumps(meta, indent=2, allow_nan=False))
            tmp.replace(folder / "run.json")
            print(folder, step, f"val {val:.4f}  {speed:,} tokens/s", flush=True)
            interval = time.perf_counter()
            previous = step
            losses.clear()
    if trace:
        meta["per_step"] = trace_rows
    return meta
