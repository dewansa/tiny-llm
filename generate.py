"""Inference from a classroom checkpoint. All text stays on the laptop."""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import Config, GPT


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**state["config"]))
    model.load_state_dict(state["weights"])
    return model.eval()


def distribution(logits, temperature=1., top_k=0):
    if temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.)
    if top_k:
        values, indices = logits.topk(min(top_k, logits.shape[-1]))
        logits = torch.full_like(logits, -torch.inf).scatter_(-1, indices, values)
    return (logits / temperature).softmax(-1)


def visible(tokenizer, idx):
    text = tokenizer.decode([idx], skip_special_tokens=False)
    return text.replace(" ", "·").replace("\n", "↵")


@torch.inference_mode()
def sample(model, tokenizer, prompt, count=60, temperature=.8, top_k=50, seed=17):
    """Return the first next-token distribution and the sampled continuation."""
    if not (0 <= temperature <= 3 and 0 <= top_k <= model.cfg.vocab and 1 <= count <= 256):
        raise ValueError("Check temperature, k or length")
    rng = torch.Generator().manual_seed(seed)
    prefix = tokenizer.encode(prompt).ids or [0]
    ids = prefix.copy()
    generated = []
    for i in range(count):
        window = torch.tensor([ids[-model.cfg.context:]], device=model.token.weight.device)
        logits = model(window, last_only=True)[0, -1].cpu()
        probs = distribution(logits, temperature, top_k)
        if i == 0:
            values, keys = probs.topk(8)
            best = [[visible(tokenizer, k), p] for k, p in zip(keys.tolist(), values.tolist())]
        choice = torch.multinomial(probs, 1, generator=rng).item()
        if choice == 0:
            break
        generated.append(choice)
        ids.append(choice)
    return dict(prompt=prompt, text=tokenizer.decode(generated), best=best,
                pieces=[[i, visible(tokenizer, i)] for i in prefix],
                context=model.cfg.context, stopped=len(generated)<count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("prompt")
    p.add_argument("--temperature", type=float, default=.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(args.model.parent.parent/"tokenizer.json"))
    result = sample(load(args.model), tok, args.prompt, temperature=args.temperature,
                    top_k=args.top_k, seed=args.seed)
    print(result["best"])
    print(args.prompt + result["text"])
