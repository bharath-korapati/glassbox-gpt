import pytest
import torch

from glassbox.data import evaluate, get_batch, load_checkpoint, save_checkpoint
from glassbox.lens import head_report
from glassbox.model import GPT, GPTConfig
from glassbox.tokenizer import BPETokenizer

TEXT = "the cat sat on the mat. the dog sat on the log. " * 20


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=300, block_size=32, n_layer=2, n_head=4, n_embd=32)).eval()


@pytest.fixture
def ids():
    return torch.randint(300, (2, 20), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("text", ["the cat", "", "  two  spaces\n\n", "naïve café 🙂 日本", "snake_case!?"])
def test_tokenizer_round_trip(text):
    tok = BPETokenizer.train(TEXT, 280)
    assert tok.decode(tok.encode(text)) == text


def test_tokenizer_compresses_and_reloads(tmp_path):
    tok = BPETokenizer.train(TEXT, 280)
    assert len(tok.encode(TEXT)) < len(TEXT) / 2
    tok.save(tmp_path / "t.json")
    assert BPETokenizer.load(tmp_path / "t.json").encode(TEXT) == tok.encode(TEXT)


def test_model_cannot_see_the_future(model, ids):
    changed = ids.clone()
    changed[:, 10:] = (changed[:, 10:] + 1) % 300
    a, b = model(ids)["logits"], model(changed)["logits"]
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-3)


def test_attention_matches_pytorch(model, ids):
    attn = model.blocks[0].attn
    x = torch.randn(2, 20, 32)
    q, k, v = (t.view(2, 20, 4, 8).transpose(1, 2) for t in attn.qkv(x).chunk(3, -1))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = attn.proj(ref.transpose(1, 2).reshape(2, 20, 32))
    assert torch.allclose(attn(x)[0], ref, atol=1e-5)


def test_cached_logits_match_full_pass(model, ids):
    full = model(ids)["logits"]
    out = model(ids[:, :7])
    parts = [out["logits"]]
    for t in (slice(7, 8), slice(8, 13), slice(13, 20)):  # single and multi-token steps
        out = model(ids[:, t], past=out["past"])
        parts.append(out["logits"])
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-5)


def test_generation(model, ids):
    a = model.generate(ids[:, :5], 20, temperature=0, use_cache=True)
    b = model.generate(ids[:, :5], 20, temperature=0, use_cache=False)
    assert torch.equal(a, b)
    assert model.generate(ids, 100).shape == (2, 120)  # runs past block_size


def test_head_mask(model, ids):
    base = model(ids)["logits"]
    mask = torch.ones(2, 4)
    assert torch.allclose(model(ids, head_mask=mask)["logits"], base, atol=1e-6)
    mask[1, 2] = 0
    assert not torch.allclose(model(ids, head_mask=mask)["logits"], base, atol=1e-4)


def test_last_lens_layer_is_the_real_output(model, ids):
    out = model(ids, trace=True)
    assert torch.equal(model.unembed(out["resid"][-1]), out["logits"])
    assert torch.allclose(out["attn"][0].sum(-1), torch.ones(2, 4, 20), atol=1e-5)


def test_model_can_overfit_one_batch():
    torch.manual_seed(0)
    tok = BPETokenizer.train(TEXT, 280)
    data = torch.tensor(tok.encode(TEXT))
    m = GPT(GPTConfig(tok.vocab_size, 16, 1, 2, 32, dropout=0.0))
    x, y = get_batch(data, 16, 8)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    first = m(x, y)["loss"].item()
    for _ in range(100):
        opt.zero_grad()
        loss = m(x, y)["loss"]
        loss.backward()
        opt.step()
    assert loss.item() < first / 5


def test_checkpoint_and_report(tmp_path, model):
    tok = BPETokenizer.train(TEXT * 2 + "zebra quick brown fox jumps", 300)
    model = GPT(GPTConfig(tok.vocab_size, 32, 2, 4, 32)).eval()
    save_checkpoint(tmp_path, model, tok)
    loaded, tok2 = load_checkpoint(tmp_path)
    data = torch.tensor(tok.encode(TEXT))
    assert evaluate(loaded, data) == pytest.approx(evaluate(model, data))
    report = head_report(loaded, data, max_windows=2)
    assert len(report["heads"]) == 8
    assert report["base_loss"] != report["all_heads_off_loss"]
