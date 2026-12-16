"""Sample text:  python generate.py --prompt "ROMEO:" """
import argparse
import time

import torch

from glassbox.data import load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoint")
    p.add_argument("--prompt", default="ROMEO:")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--benchmark", action="store_true", help="time the KV cache on and off")
    a = p.parse_args()

    model, tok = load_checkpoint(a.checkpoint)
    ids = tok.encode(a.prompt)
    if not ids:
        p.error("--prompt must not be empty")
    idx = torch.tensor([ids])
    if a.benchmark:
        n = model.cfg.block_size - idx.size(1)
        if n < 1:
            p.error("--prompt is too long to benchmark")
        model.generate(idx, n)  # warm up
        for cache in (False, True):
            times = []
            for _ in range(5):
                t = time.perf_counter()
                model.generate(idx, n, use_cache=cache)
                times.append(time.perf_counter() - t)
            print(f"cache={cache!s:5}  {n / sorted(times)[2]:7.0f} tokens/s (median of 5)")
        return
    g = torch.Generator().manual_seed(a.seed)
    out = model.generate(idx, a.tokens, a.temperature, a.top_k, generator=g)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
