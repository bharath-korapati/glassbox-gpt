"""Data splits, batching, full-split evaluation, n-gram baselines, checkpoints."""
import math
from dataclasses import asdict
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def split_text(text, val_fraction=0.1):
    """The last part of the text is held out; nothing is trained on it."""
    cut = int(len(text) * (1 - val_fraction))
    return text[:cut], text[cut:]


def get_batch(ids, block_size, batch_size, generator=None):
    starts = torch.randint(len(ids) - block_size, (batch_size,), generator=generator)
    x = torch.stack([ids[s:s + block_size] for s in starts])
    y = torch.stack([ids[s + 1:s + 1 + block_size] for s in starts])
    return x, y


@torch.no_grad()
def evaluate(model, ids, head_mask=None, batch_size=32, max_windows=None):
    """Mean loss (nats per token) over consecutive, non-overlapping windows."""
    was_training = model.training
    model.eval()
    T = model.cfg.block_size
    n = (len(ids) - 1) // T
    x, y = ids[:n * T].view(n, T), ids[1:n * T + 1].view(n, T)
    if max_windows and max_windows < n:  # spread evenly over the split
        pick = torch.linspace(0, n - 1, max_windows).long()
        x, y = x[pick], y[pick]
    total = 0.0
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size], y[i:i + batch_size]
        total += model(xb, yb, head_mask=head_mask)["loss"].item() * len(xb)
    model.train(was_training)
    return total / len(x)


def ngram_baselines(train_ids, val_ids, vocab_size, alpha=0.1):
    """Unigram and bigram loss on validation, with add-alpha smoothing."""
    uni = torch.bincount(train_ids, minlength=vocab_size).double() + alpha
    uni_logp = (uni / uni.sum()).log()
    pairs = train_ids[:-1] * vocab_size + train_ids[1:]
    bi = torch.bincount(pairs, minlength=vocab_size ** 2).double().view(vocab_size, -1) + alpha
    bi_logp = (bi / bi.sum(1, keepdim=True)).log()
    return {"uniform": math.log(vocab_size),
            "unigram": -uni_logp[val_ids[1:]].mean().item(),
            "bigram": -bi_logp[val_ids[:-1], val_ids[1:]].mean().item()}


def save_checkpoint(folder, model, tokenizer):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer.save(folder / "tokenizer.json")
    torch.save({"config": asdict(model.cfg), "model": model.state_dict()}, folder / "model.pt")


def load_checkpoint(folder):
    folder = Path(folder)
    ckpt = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.eval(), BPETokenizer.load(folder / "tokenizer.json")
