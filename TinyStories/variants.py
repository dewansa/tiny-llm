"""Two-seed comparisons at equal token count, keeping the model width fixed."""
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gpu_data import download
from model import GPT, Config, Attention, loss_for
from replay import REVISION
from train import batch, evaluate, stream, rate


class Rotary(Attention):
    def forward(self, x):
        B,T,C = x.shape
        q,k,v = map(self.split_heads,self.qkv(x).chunk(3,dim=-1))
        d=q.shape[-1]
        inv=10000.**(-torch.arange(0,d,2,device=x.device).float()/d)
        angles=torch.outer(torch.arange(T,device=x.device),inv)
        cos,sin=angles.cos().to(q.dtype),angles.sin().to(q.dtype)

        def rotate(z):
            a,b=z[...,0::2],z[...,1::2]
            return torch.stack([a*cos-b*sin,a*sin+b*cos],dim=-1).flatten(-2)
        y=F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True)
        return self.out(y.transpose(1,2).reshape(B,T,C))


class Gate(nn.Module):
    def forward(self,x):
        a,b=x.chunk(2,dim=-1)
        return F.silu(a)*b


def variant(name):
    cfg=Config(4096,256,6,384,6)
    net=GPT(cfg)
    if name in ("rope","combined"):
        nn.init.zeros_(net.position.weight)
        net.position.weight.requires_grad_(False)
        for block in net.blocks:
            att=Rotary(cfg)
            att.load_state_dict(block.attention.state_dict())
            block.attention=att
    if name in ("rms","combined"):
        net.norm=nn.RMSNorm(384,eps=1e-5)
        for block in net.blocks:
            block.norm1=nn.RMSNorm(384,eps=1e-5)
            block.norm2=nn.RMSNorm(384,eps=1e-5)
    if name in ("swiglu","combined"):
        # 3 matrices of width 1024 use the same matrix budget as 2 of width 1536.
        torch.manual_seed(torch.initial_seed()+700)
        for i,block in enumerate(net.blocks):
            block.mlp=nn.Sequential(nn.Linear(384,2048),Gate(),nn.Linear(1024,384))
            block.mlp.apply(net.initialize)
            nn.init.normal_(block.mlp[-1].weight,std=.02/12**.5)
    return net


def run():
    root=Path("variant-data")
    hashes=download(root,REVISION,pilot_only=True,prefix_end=190000)
    train=stream(root,"train","cuda")
    val=stream(root,"validation","cuda")
    results=[]
    steps=2048
    for seed in (41,42):
        for name in ("baseline","rope","rms","swiglu","combined"):
            torch.manual_seed(seed)
            net=variant(name).cuda()
            groups=[dict(params=[p for p in net.parameters() if p.requires_grad and
                          (p.ndim>=2)==decay],weight_decay=.1 if decay else 0.) for decay in (True,False)]
            opt=torch.optim.AdamW(groups,lr=.001,betas=(.9,.95),fused=True)
            history=[]
            start=time.perf_counter()
            for step in range(1,steps+1):
                x,y=batch(train,(step-1)*16384,64,256)
                for group in opt.param_groups:
                    group["lr"]=rate(step,steps,.001)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=loss_for(net(x),y)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                if step in (1,8,32,64) or step%128==0:
                    score=evaluate(net,val,64,2)
                    history.append(dict(step=step,train=loss.item(),val=score,
                                        grad=grad.item(),seconds=time.perf_counter()-start))
            results.append(dict(name=name,seed=seed,history=history,
                                parameters=sum(p.numel() for p in net.parameters() if p.requires_grad)))
    return dict(gpu=torch.cuda.get_device_name(),hashes=hashes,runs=results)


if __name__=="__main__":
    Path("variants.json").write_text(json.dumps(run(),indent=2))
