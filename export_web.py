"""Build the website:  python export_web.py

Puts web/index.html, web/model.js, the fonts and the trained model into a single
file, docs/index.html, so the site works wherever that one file is opened.
"""
import argparse
import base64
import json
import re
from pathlib import Path

import torch

from glassbox.data import load_checkpoint, split_text
from glassbox.lens import head_report


def pack(model, tok):
    # head.weight is the same tensor as tok.weight, so it is left out.
    tensors = [(n, t) for n, t in model.state_dict().items() if n != "head.weight"]
    raw = b"".join(t.half().numpy().astype("<f2").tobytes() for _, t in tensors)
    return {"config": vars(model.cfg), "merges": tok.merges,
            "tensors": [[n, t.numel()] for n, t in tensors],
            "weights": base64.b64encode(raw).decode()}


def build(folder, data):
    """Inline every script and font that web/index.html refers to."""
    html = (folder / "index.html").read_text(encoding="utf-8")
    scripts = {"model.js": (folder / "model.js").read_text(encoding="utf-8"),
               "weights.js": "window.GLASSBOX=" + json.dumps(data, separators=(",", ":"))}
    for name, code in scripts.items():
        tag = f'<script src="{name}"></script>'
        if html.count(tag) != 1 or "</script" in code:
            raise ValueError(f"cannot inline {name}")
        html = html.replace(tag, f"<script>\n{code}\n</script>")
    return re.sub(r"url\((fonts/[^)]+)\)", lambda m: "url(data:font/woff2;base64,"
                  + base64.b64encode((folder / m[1]).read_bytes()).decode() + ")", html)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoint")
    p.add_argument("--data", default="data/input.txt")
    p.add_argument("--web", default="web")
    p.add_argument("--out", default="docs/index.html")
    a = p.parse_args()

    model, tok = load_checkpoint(a.checkpoint)
    _, val_text = split_text(Path(a.data).read_text(encoding="utf-8"))
    heads = head_report(model, torch.tensor(tok.encode(val_text)))
    (Path(a.checkpoint) / "heads.json").write_text(json.dumps(heads, indent=2))
    metrics = json.loads((Path(a.checkpoint) / "metrics.json").read_text())
    data = {**pack(model, tok), "heads": heads, "metrics": metrics}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(build(Path(a.web), data), encoding="utf-8")
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
