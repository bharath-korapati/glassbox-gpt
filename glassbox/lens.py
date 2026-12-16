"""Measure what each attention head does."""
import torch

from .data import evaluate


@torch.no_grad()
def head_report(model, val_ids, max_windows=None, seed=0):
    """Per head: validation loss added by removing it, plus two behaviour scores."""
    L, H = model.cfg.n_layer, model.cfg.n_head
    model.eval()
    base = evaluate(model, val_ids, max_windows=max_windows)

    # Random tokens, repeated once. An induction head at position t looks at the
    # token that followed the previous copy of t, i.e. position t - n + 1.
    n = model.cfg.block_size // 2
    g = torch.Generator().manual_seed(seed)
    half = torch.randint(model.cfg.vocab_size, (32, n), generator=g)
    attn = model(torch.cat([half, half], 1), trace=True)["attn"]

    heads = []
    for layer in range(L):
        for head in range(H):
            mask = torch.ones(L, H)
            mask[layer, head] = 0
            w = attn[layer][:, head]
            heads.append({
                "layer": layer, "head": head,
                "loss_increase": evaluate(model, val_ids, mask, max_windows=max_windows) - base,
                "previous_token": w.diagonal(-1, 1, 2).mean().item(),
                "induction": w.diagonal(-(n - 1), 1, 2)[:, 1:].mean().item()})
    # What a head spreading attention evenly would score: 1/(t+1) at position t.
    even = 1 / torch.arange(1, 2 * n + 1).float()
    none = evaluate(model, val_ids, torch.zeros(L, H), max_windows=max_windows)
    return {"base_loss": base, "all_heads_off_loss": none, "heads": heads,
            "even_previous": even[1:].mean().item(), "even_induction": even[n:].mean().item()}
