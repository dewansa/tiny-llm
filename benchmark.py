"""Short GPU ablations. Compare optimizer steps with identical synthetic token counts."""
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from model import Config, GPT, loss_for


def time_recipe(batch, bf16, kernel, context=256):
    torch.manual_seed(99)
    cfg = Config(4096, 512, 6, 384, 6)
    net = GPT(cfg).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0006, fused=True)
    total = 16384
    stream = torch.randint(cfg.vocab, (total+1,), device="cuda")
    accum = total // (batch*context)
    x = stream[:-1].view(accum, batch, context)
    y = stream[1:].view(accum, batch, context)
    backend = [SDPBackend.MATH] if kernel == "math" else [SDPBackend.FLASH_ATTENTION]

    def update():
        opt.zero_grad(set_to_none=True)
        for a, b in zip(x, y):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = loss_for(net(a), b) / accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()

    with sdpa_kernel(backend):
        for _ in range(4):
            update()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        speeds = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(5):
                update()
            torch.cuda.synchronize()
            speeds.append(round(5*total/(time.perf_counter()-start)))
    return dict(batch=batch, accum=accum, context=context, precision="BF16" if bf16 else "FP32",
                attention=kernel, tokens_per_update=total, speeds=speeds,
                median=statistics.median(speeds), peak_bytes=torch.cuda.max_memory_allocated())


def benchmark():
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for args in [(64, False, "math"), (64, True, "math"), (64, True, "flash"),
                 (16, True, "flash"), (4, True, "flash"), (32, True, "flash", 512),
                 (128, True, "flash", 128)]:
        rows.append(time_recipe(*args))
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, results=rows)


if __name__ == "__main__":
    results = benchmark()
    print(json.dumps(results, indent=2))
    Path("benchmark.json").write_text(json.dumps(results, indent=2))
