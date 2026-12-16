"""A byte-level BPE tokenizer, written from scratch.

Every string can be encoded, because the base vocabulary is the 256 possible
bytes. Training then repeatedly merges the most frequent adjacent pair.
"""
import json
import re
from collections import Counter

# Split into words (with their leading space), runs of punctuation, and
# whitespace, so that a merge never crosses a word boundary.
CHUNK = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def train(cls, text, vocab_size):
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        # Count unique chunks once; merging those is far cheaper than
        # rescanning the whole text for every merge.
        words = Counter(tuple(c.encode("utf-8")) for c in CHUNK.findall(text))
        merges = []
        for new_id in range(256, vocab_size):
            pairs = Counter()
            for word, n in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += n
            if not pairs:
                break
            # Break ties on the pair itself so training is deterministic.
            best = max(pairs, key=lambda p: (pairs[p], p))
            merges.append(best)
            merged = Counter()
            for word, n in words.items():
                merged[_merge(word, best, new_id)] += n
            words = merged
        return cls(merges)

    def _encode_chunk(self, chunk):
        if chunk not in self._cache:
            ids = tuple(chunk.encode("utf-8"))
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]),
                           key=lambda p: self.rank.get(p, float("inf")))
                if pair not in self.rank:
                    break
                ids = _merge(ids, pair, 256 + self.rank[pair])
            self._cache[chunk] = ids
        return self._cache[chunk]

    def encode(self, text):
        return [i for c in CHUNK.findall(text) for i in self._encode_chunk(c)]

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])
