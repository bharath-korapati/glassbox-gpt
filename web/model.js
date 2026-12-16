// The GPT from glassbox/model.py, in plain JavaScript with no libraries.
// tests/test_web.py checks that it gives the same answers as the PyTorch version.
(function (root) {
  // Weights are stored as 16-bit floats to halve the download.
  function halfToFloat(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  function unpack(b64) {
    const bin = atob(b64), out = new Float32Array(bin.length / 2);
    for (let i = 0; i < out.length; i++)
      out[i] = halfToFloat(bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8));
    return out;
  }

  // ---- the operations a transformer needs ----
  function linear(w, b, x) {
    const n = x.length, m = w.length / n, y = new Float32Array(m);
    for (let o = 0, k = 0; o < m; o++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += w[k++] * x[i];
      y[o] = b ? s + b[o] : s;
    }
    return y;
  }
  function layerNorm(w, b, x) {
    const n = x.length;
    let mean = 0, v = 0;
    for (const a of x) mean += a / n;
    for (const a of x) v += (a - mean) ** 2 / n;
    const d = Math.sqrt(v + 1e-5);
    return x.map((a, i) => (a - mean) / d * w[i] + b[i]);
  }
  function gelu(x) { // exact form: x * Phi(x), with erf from Abramowitz & Stegun 7.1.26
    const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + .3275911 * z);
    const erf = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-z * z);
    return x * .5 * (1 + (x < 0 ? -erf : erf));
  }
  function softmax(x) {
    let max = -Infinity, sum = 0;
    for (const v of x) if (v > max) max = v;
    const y = Float32Array.from(x, v => Math.exp(v - max));
    for (const v of y) sum += v;
    return y.map(v => v / sum);
  }

  // ---- byte-level BPE ----
  class Tokenizer {
    constructor(merges) {
      this.rank = new Map(merges.map(([a, b], i) => [a + "," + b, i]));
      this.vocab = Array.from({ length: 256 }, (_, i) => [i]);
      for (const [a, b] of merges) this.vocab.push([...this.vocab[a], ...this.vocab[b]]);
    }
    encode(text) {
      const out = [];
      for (const chunk of text.match(/ ?[\p{L}\p{N}_]+| ?[^\p{L}\p{N}_\s]+|\s+/gu) || []) {
        let ids = [...new TextEncoder().encode(chunk)];
        for (;;) {
          let best = Infinity;
          for (let i = 0; i + 1 < ids.length; i++)
            best = Math.min(best, this.rank.get(ids[i] + "," + ids[i + 1]) ?? Infinity);
          if (best === Infinity) break;
          const next = [];
          for (let i = 0; i < ids.length; i++) {
            if (i + 1 < ids.length && this.rank.get(ids[i] + "," + ids[i + 1]) === best) { next.push(256 + best); i++; }
            else next.push(ids[i]);
          }
          ids = next;
        }
        out.push(...ids);
      }
      return out;
    }
    decode(ids) { return new TextDecoder().decode(new Uint8Array(ids.flatMap(i => this.vocab[i]))); }
  }

  class Model {
    constructor(data) {
      this.cfg = data.config;
      this.tokenizer = new Tokenizer(data.merges);
      const all = unpack(data.weights);
      let at = 0;
      this.w = {};
      for (const [name, size] of data.tensors) this.w[name] = all.subarray(at, at += size);
    }
    // Read any layer's output as a prediction (the logit lens).
    unembed(resid) {
      return linear(this.w["tok.weight"], null, layerNorm(this.w["ln_f.weight"], this.w["ln_f.bias"], resid));
    }
    run(mask) { return new Run(this, mask); }
  }

  // One pass over a text, a token at a time. Keys and values are kept (the KV
  // cache), and so is everything the page shows: attention and layer outputs.
  class Run {
    constructor(model, mask) {
      const { n_layer: L, n_head: H } = model.cfg;
      this.m = model;
      this.mask = mask || Array(L * H).fill(1);
      this.ids = [];
      this.kv = Array.from({ length: L }, () => []);
      this.attn = Array.from({ length: L * H }, () => []); // [head][position] -> weights
      this.resid = [];                                     // [position][layer] -> vector
    }
    push(id) {
      const { w, cfg } = this.m, C = cfg.n_embd, H = cfg.n_head, D = C / H, pos = this.ids.length;
      if (pos >= cfg.block_size) throw new Error("context is full");
      let x = new Float32Array(C);
      for (let i = 0; i < C; i++) x[i] = w["tok.weight"][id * C + i] + w["pos.weight"][pos * C + i];
      const trail = [x];
      for (let l = 0; l < cfg.n_layer; l++) {
        const p = n => w[`blocks.${l}.${n}`];
        const qkv = linear(p("attn.qkv.weight"), p("attn.qkv.bias"), layerNorm(p("ln1.weight"), p("ln1.bias"), x));
        const past = this.kv[l];
        past.push(qkv);
        const mix = new Float32Array(C);
        for (let h = 0; h < H; h++) {
          const score = new Float32Array(pos + 1);
          for (let t = 0; t <= pos; t++) {
            let s = 0;
            for (let i = h * D; i < (h + 1) * D; i++) s += qkv[i] * past[t][C + i];
            score[t] = s / Math.sqrt(D);
          }
          const a = softmax(score);
          this.attn[l * H + h].push(a);
          if (this.mask[l * H + h])
            for (let t = 0; t <= pos; t++)
              for (let i = h * D; i < (h + 1) * D; i++) mix[i] += a[t] * past[t][2 * C + i];
        }
        const att = linear(p("attn.proj.weight"), p("attn.proj.bias"), mix);
        x = x.map((v, i) => v + att[i]);
        const up = linear(p("mlp.0.weight"), p("mlp.0.bias"), layerNorm(p("ln2.weight"), p("ln2.bias"), x));
        const mlp = linear(p("mlp.2.weight"), p("mlp.2.bias"), up.map(gelu));
        x = x.map((v, i) => v + mlp[i]);
        trail.push(x);
      }
      this.ids.push(id);
      this.resid.push(trail);
      return this;
    }
    pushAll(ids) { for (const i of ids) this.push(i); return this; }
    probs(pos, layer = this.m.cfg.n_layer) { return softmax(this.m.unembed(this.resid[pos][layer])); }
    top(pos, layer, k) {
      return [...this.probs(pos, layer)].map((p, id) => ({ id, p })).sort((a, b) => b.p - a.p).slice(0, k);
    }
    sample(temperature, topK, random) {
      const logits = this.m.unembed(this.resid.at(-1).at(-1));
      const best = [...logits.keys()].sort((a, b) => logits[b] - logits[a]).slice(0, topK);
      const p = softmax(best.map(i => logits[i] / temperature));
      let r = random();
      for (let i = 0; i < p.length; i++) if ((r -= p[i]) < 0) return best[i];
      return best[0];
    }
  }

  root.GlassboxModel = Model;
})(globalThis);
