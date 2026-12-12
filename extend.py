"""Continue one trained model from its portable inference weights with a new optimizer."""
import argparse
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from generate import load, sample
from model import loss_for
from train import batch, checkpoint, evaluate, rate, stream

N = 64*256
BASE = 16384
EXTRA = 3*BASE


def continue_run(name, weights, data, out):
    out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(73)
    model = load(weights).cuda().train()
    tok = Tokenizer.from_file(str(data/"tokenizer.json"))
    training = stream(data, "train", "cuda")
    validation = stream(data, "validation", "cuda")
    test = stream(data, "test", "cuda")
    blocks = (training.numel()-1)//N
    if blocks <= BASE:
        raise ValueError("Use the full original GPU dataset")
    groups = [dict(params=[p for p in model.parameters() if (p.ndim>=2)==decay],
                   weight_decay=.1 if decay else 0.) for decay in (True,False)]
    opt = torch.optim.AdamW(groups, lr=.0003, betas=(.9,.95), fused=True)
    # Finish the untouched suffix. On later passes, preserve local context and
    # shuffle whole 16,384-token blocks with the same permutation across sizes.
    order = list(range(BASE,blocks))
    rng = torch.Generator().manual_seed(587)
    while len(order)<EXTRA:
        order.extend(torch.randperm(blocks, generator=rng).tolist())
    result = dict(name=name, device=torch.cuda.get_device_name(), base_steps=BASE,
                  extra_steps=EXTRA, block_count=blocks, restart="FP16 snapshot, fresh AdamW",
                  peak=.0003, schedule="200-step warmup then cosine to 0.00003", history=[])
    start=time.perf_counter()
    traces=[]
    for step in range(EXTRA+1):
        if step:
            x,y = batch(training, order[step-1]*N, 64, 256)
            for group in opt.param_groups:
                group["lr"] = rate(step,EXTRA,.0003)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=loss_for(model(x),y)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            traces.append(torch.stack([loss.detach(),grad.detach()]))
        if step in (0,1,32,200,blocks-BASE) or step%1024==0:
            val=evaluate(model,validation,64,2)
            seen=evaluate(model,training,64,2)
            row=dict(extra_step=step,total_tokens=(BASE+step)*N,validation=val,
                     familiar=seen,gap=val-seen,seconds=time.perf_counter()-start,
                     rate=opt.param_groups[0]["lr"] if step else 0.)
            if step%BASE==0:
                row["samples"]=[sample(model,tok,p,64)["text"] for p in
                                ("Once upon a time, a little girl named Lily found a tiny box.",
                                 "Ben put an ice cube in the sun. After a while, the ice",
                                 "What is the capital of France?")]
            if step==EXTRA:
                result["test"]=evaluate(model,test,64,27)
                result["trace_columns"]=["training_loss","gradient_norm"]
                (out/"trace.json").write_text(json.dumps(torch.stack(traces).cpu().tolist()))
                checkpoint(model,out,BASE+step)
            result["history"].append(row)
            tmp=out/"history.tmp"
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(out/"history.json")
            print(name,step,val,seen,flush=True)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",choices=["small","medium","large"])
    a=p.parse_args()
    continue_run(a.size,Path("runs")/a.size/"16384.pt",Path("gpu_data"),Path("extended")/a.size)
