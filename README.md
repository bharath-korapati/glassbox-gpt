# Glass box GPT

[![tests](https://github.com/bharath-korapati/glassbox-gpt/actions/workflows/tests.yml/badge.svg)](https://github.com/bharath-korapati/glassbox-gpt/actions/workflows/tests.yml)

**[Try the live demo](https://bharath-korapati.github.io/glassbox-gpt/)**

A small GPT written from scratch in PyTorch, with a website where you can watch it think. The tokenizer, attention, KV cache and training loop are all in this repo, with no `transformers` dependency.

![The website: the model writing, with each layer's predictions beside it](preview.png)

## The website

Open `docs/index.html`. It is one self-contained file with the model inside, so there is no server and nothing typed leaves the page. You can:

- **Write** from any opening line
- **Click any token** to see what each layer would predict next (the logit lens)
- **Switch attention heads off** and see the prediction change, then write again without them

To host it free on GitHub Pages, go to Settings, then Pages, and choose the `main` branch and the `/docs` folder.

To change the site, edit `web/index.html` and run `python export_web.py` to rebuild it. Colours and fonts are at the top of that file. Set `REPO` near the end to show the GitHub links.

The browser model is about 150 lines of plain JavaScript. `tests/test_web.py` checks its tokens, attention and layer predictions against PyTorch.

## Results

Trained on Tiny Shakespeare, about 1.1 million characters, with the last 10% held out. The tokenizer is also trained without seeing the held-out text.

| Model | Validation loss (nats per token) |
|---|---|
| Uniform guess | 6.238 |
| Unigram | 5.245 |
| Bigram | 3.643 |
| **This GPT** (875,264 parameters) | **2.807** |

That is 2.13 bits per character. Training took 23 minutes on 2 CPU cores. The checkpoint was chosen by validation loss, so 2.807 is slightly optimistic; there is no separate test set.

![Training and validation loss](checkpoint/loss.png)

The KV cache raises generation speed from 417 to 927 tokens per second on the same 2 cores. Run `python generate.py --benchmark` to measure yours.

### What the heads do

- **No single head is essential.** Removing the most important one (layer 1, head 2) adds 0.028 to the loss. Removing all 16 adds 1.296, so the heads matter together.
- **Some first-layer heads favour the previous token.** Heads 3 and 4 put 23% and 22% of their attention there on random tokens, where evenly spread attention would put 3%.
- **No induction heads appeared.** These heads copy earlier patterns and are well known in larger models. The highest score here is 0.010, about the same as evenly spread attention.

## Run it

```bash
pip install -r requirements.txt
python generate.py --prompt "ROMEO:"   # uses the included checkpoint
python train.py                        # retrains from scratch
python export_web.py                   # rebuilds the website with the new model
python -m pytest -q
```

## How it fits together

| File | What it does |
|---|---|
| `glassbox/tokenizer.py` | Byte-level BPE with a 512-token vocabulary |
| `glassbox/model.py` | 4-layer, 4-head GPT with a KV cache and head switches |
| `glassbox/data.py` | Splits, evaluation, n-gram baselines, checkpoints |
| `glassbox/lens.py` | Measures what each head does |
| `export_web.py` | Builds the website into one file |
| `web/` | Website source; `model.js` is the GPT in JavaScript |
| `docs/index.html` | The built website. Do not edit it by hand |
| `tests/` | Includes checks that the model cannot see future tokens, that attention matches PyTorch's own, and that cached and uncached output agree |

## Limits

- The text has the shape of Shakespeare, but not much sense. The model is tiny and so is its data.
- The gap between training loss (2.34) and validation loss (2.81) shows overfitting. More data would probably help more than a bigger model.
- All results come from one random seed.
- Switching a head off means setting its output to zero, which the model never saw in training. Treat the effects as a guide, not proof of what a head does.
- The logit lens is least reliable in early layers, whose output was never trained to be read directly.

## Credits

Data: [Tiny Shakespeare](https://github.com/karpathy/char-rnn), compiled by Andrej Karpathy. Ideas: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) by nostalgebraist, and [induction heads](https://arxiv.org/abs/2209.11895) by Olsson et al. Fonts: IM Fell DW Pica and Figtree, under the SIL Open Font License.
