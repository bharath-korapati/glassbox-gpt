"""The website's JavaScript model must agree with the PyTorch model."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from export_web import pack
from glassbox.data import load_checkpoint

ROOT = Path(__file__).parent.parent
TEXTS = ["ROMEO:\nWhat say you, my lord?", "  naïve café 🙂\n\nKING: snake_case!?"]
SCRIPT = """
require(process.argv[1]);
const { data, texts, mask } = JSON.parse(require("fs").readFileSync(0, "utf8"));
const m = new GlassboxModel(data), L = m.cfg.n_layer;
console.log(JSON.stringify(texts.map(t => {
  const ids = m.tokenizer.encode(t), r = m.run(mask).pushAll(ids), n = ids.length - 1;
  return { ids, text: m.tokenizer.decode(ids),
           lens: Array.from({ length: L + 1 }, (_, l) => [...r.probs(n, l)]),
           attn: r.attn.map(h => [...h[n]]) };
})));
"""


def test_site_is_one_self_contained_file():
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert "window.GLASSBOX=" in html and "class Model" in html
    assert not re.search(r'<script src=|<link [^>]*href=|url\((?!data:)', html)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("off", [[], [1, 6, 12]])
def test_javascript_matches_pytorch(off):
    model, tok = load_checkpoint(ROOT / "checkpoint")
    mask = torch.ones(model.cfg.n_layer * model.cfg.n_head)
    mask[off] = 0
    payload = json.dumps({"data": pack(model, tok), "texts": TEXTS, "mask": mask.tolist()})
    run = subprocess.run(["node", "-e", SCRIPT, str(ROOT / "web/model.js")], input=payload,
                         capture_output=True, text=True, check=True, encoding="utf-8")
    for text, js in zip(TEXTS, json.loads(run.stdout)):
        assert js["ids"] == tok.encode(text)
        assert js["text"] == text
        with torch.no_grad():
            out = model(torch.tensor([js["ids"]]), trace=True,
                        head_mask=mask.view(model.cfg.n_layer, -1))
            lens = torch.stack([model.unembed(r)[0, -1].softmax(-1) for r in out["resid"]])
        attn = torch.cat([w[0, :, -1] for w in out["attn"]])
        assert torch.allclose(torch.tensor(js["lens"]), lens, atol=2e-3)
        assert torch.allclose(torch.tensor(js["attn"]), attn, atol=2e-3)
