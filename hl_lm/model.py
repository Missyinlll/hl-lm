"""Record #0 Starting Baseline: Pure-Python Interpolated Order-3 Byte N-gram.

This file is the canonical entry point for contributors.
Replace or improve `HLLM` while keeping the `BaseHLLM` contract and `RULES.md`.
"""

from __future__ import annotations

import array
import pickle
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from .interface import BaseHLLM

# Linear interpolation weights for order 3, 2, 1 backoff toward smoothed unigram.
W3 = 0.72
W2 = 0.65
W1 = 0.60
MIN_COUNT_3 = 2  # Prune singleton 3-byte contexts to keep artifact compact.


class HLLM(BaseHLLM):
    """Simple interpolated byte-level 3-gram baseline (pure Python stdlib)."""

    def __init__(self) -> None:
        self.p0: tuple[float, ...] = (1.0 / 256.0,) * 256
        # Integer-packed context tables: ctx_int -> (total_count, {next_byte: count})
        self.c1: dict[int, tuple[int, dict[int, int]]] = {}
        self.c2: dict[int, tuple[int, dict[int, int]]] = {}
        self.c3: dict[int, tuple[int, dict[int, int]]] = {}

        # Per-story rolling state (last up to 3 bytes packed into ctx_len & ctx_int).
        self._len: int = 0
        self._ctx: int = 0
        # Read-only cache mapping (ctx_len, ctx_int) -> 256-entry probability array.
        self._cache: dict[tuple[int, int], array.array] = {}

    def train(self, stories: Sequence[bytes]) -> None:
        u0 = [1] * 256  # Laplace-smoothed unigram counts
        t1: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        t2: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        t3: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

        for story in stories:
            if not story:
                continue
            for b, cnt in Counter(story).items():
                u0[b] += cnt

            b1 = b2 = b3 = -1
            for b in story:
                if b1 >= 0:
                    t1[b1][b] += 1
                    if b2 >= 0:
                        k2 = (b2 << 8) | b1
                        t2[k2][b] += 1
                        if b3 >= 0:
                            t3[(b3 << 16) | k2][b] += 1
                b3 = b2
                b2 = b1
                b1 = b

        total0 = float(sum(u0))
        self.p0 = tuple(c / total0 for c in u0)

        self.c1 = {k: (sum(d.values()), dict(d)) for k, d in t1.items()}
        self.c2 = {k: (sum(d.values()), dict(d)) for k, d in t2.items()}
        self.c3 = {
            k: (tot, dict(d))
            for k, d in t3.items()
            if (tot := sum(d.values())) >= MIN_COUNT_3
        }
        self._cache.clear()
        self.reset()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"p0": self.p0, "c1": self.c1, "c2": self.c2, "c3": self.c3}
        raw = zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level=6)
        path.write_bytes(raw)

    @classmethod
    def load(cls, path: Path) -> "HLLM":
        payload = pickle.loads(zlib.decompress(path.read_bytes()))
        model = cls()
        model.p0 = payload["p0"]
        model.c1 = payload["c1"]
        model.c2 = payload["c2"]
        model.c3 = payload["c3"]
        model.reset()
        return model

    def reset(self) -> None:
        self._len = 0
        self._ctx = 0

    def _compute_probs(self, n: int, ctx: int) -> array.array:
        probs = array.array("d", self.p0)

        if n >= 1:
            entry = self.c1.get(ctx & 0xFF)
            if entry is not None:
                tot, counts = entry
                inv = W1 / tot
                rem = 1.0 - W1
                for i in range(256):
                    probs[i] *= rem
                for b, cnt in counts.items():
                    probs[b] += cnt * inv

        if n >= 2:
            entry = self.c2.get(ctx & 0xFFFF)
            if entry is not None:
                tot, counts = entry
                inv = W2 / tot
                rem = 1.0 - W2
                for i in range(256):
                    probs[i] *= rem
                for b, cnt in counts.items():
                    probs[b] += cnt * inv

        if n >= 3:
            entry = self.c3.get(ctx & 0xFFFFFF)
            if entry is not None:
                tot, counts = entry
                inv = W3 / tot
                rem = 1.0 - W3
                for i in range(256):
                    probs[i] *= rem
                for b, cnt in counts.items():
                    probs[b] += cnt * inv

        return probs

    def predict(self) -> Sequence[float]:
        key = (self._len, self._ctx)
        probs = self._cache.get(key)
        if probs is None:
            probs = self._compute_probs(self._len, self._ctx)
            if len(self._cache) < 65_536:
                self._cache[key] = probs
        return probs

    def update(self, byte: int) -> None:
        self._ctx = ((self._ctx << 8) | byte) & 0xFFFFFF
        if self._len < 3:
            self._len += 1
