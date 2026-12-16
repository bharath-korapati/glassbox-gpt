"""Train the tokenizer and the model:  python train.py"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from glassbox.data import evaluate, get_batch, ngram_baselines, save_checkpoint, split_text
from glassbox.model import GPT, GPTConfig
from glassbox.tokenizer import BPETokenizer


def lr_at(step, steps, peak, warmup=100):
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))


def plot(history, baselines, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    steps = [h["step"] for h in history]
    ax.plot(steps, [h["train"] for h in history], color="#8a94a6", label="train")
    ax.plot(steps, [h["val"] for h in history], color="#b4451f", label="validation")
    ax.axhline(baselines["bigram"], color="#333", ls="--", lw=1, label="bigram baseline")
    ax.set(xlabel="step", ylabel="loss (nats per token)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--out", default="checkpoint")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=1337)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    train_text, val_text = split_text(Path(a.data).read_text(encoding="utf-8"))
    tok = BPETokenizer.train(train_text, a.vocab_size)  # never sees validation text
    train_ids = torch.tensor(tok.encode(train_text))
    val_ids = torch.tensor(tok.encode(val_text))
    baselines = ngram_baselines(train_ids, val_ids, tok.vocab_size)

    model = GPT(GPTConfig(tok.vocab_size, a.block_size, a.n_layer, a.n_head, a.n_embd, a.dropout))
    print(f"{model.num_params():,} parameters | {len(train_ids):,} train tokens | "
          f"{len(val_ids):,} val tokens | baselines {baselines}")

    # Weight decay on matrices only, not on biases or LayerNorm gains.
    decay = [q for q in model.parameters() if q.dim() >= 2]
    other = [q for q in model.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": other, "weight_decay": 0.0}], betas=(0.9, 0.95))

    history, best, t0 = [], float("inf"), time.time()
    model.train()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, "train": evaluate(model, train_ids, max_windows=200),
                   "val": evaluate(model, val_ids), "seconds": round(time.time() - t0, 1)}
            history.append(row)
            print(row, flush=True)
            if row["val"] < best:  # keep the best checkpoint, not the last one
                best = row["val"]
                save_checkpoint(a.out, model, tok)
        if step == a.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr)
        x, y = get_batch(train_ids, a.block_size, a.batch_size)
        loss = model(x, y)["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    metrics = {"params": model.num_params(), "config": vars(a), "baselines": baselines,
               "train_tokens": len(train_ids), "val_tokens": len(val_ids),
               "best_val": best, "best_val_bits_per_char":
                   best * len(val_ids) / len(val_text) / math.log(2),
               "seconds": history[-1]["seconds"], "history": history}
    (Path(a.out) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot(history, baselines, Path(a.out) / "loss.png")


if __name__ == "__main__":
    main()
