"""Order-14 byte PPM with update exclusion and per-order discounts."""
import pickle
import zlib
from collections import Counter

from .interface import BaseHLLM

MIN_COUNTS = (0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4)
MASK = tuple((1 << (8 * k)) - 1 for k in range(len(MIN_COUNTS)))


def discounts(table):
    n = Counter(c for row in table.values() for c in row.values() if c <= 4)
    if not n[1] or not n[2]:
        return 0.62, 0.78, 0.86
    y = n[1] / (n[1] + 2 * n[2])
    a = 1 - 2 * y * (n[2] / n[1])
    b = 2 - 3 * y * (n[3] / n[2]) if n[3] else a + 0.15
    c = 3 - 4 * y * (n[4] / n[3]) if n[3] and n[4] else b + 0.08
    a = max(0.35, min(0.92, a))
    b = max(a, min(1.45, b))
    return a, b, max(b, min(1.85, c))


class HLLM(BaseHLLM):
    def train(self, stories):
        counts = Counter()
        self.tables = [{} for _ in MIN_COUNTS]
        for story in stories:
            counts.update(story)
            self.reset()
            for byte in story:
                for k in range(self.order, 0, -1):
                    row = self.tables[k].setdefault(self.ctx & MASK[k], {})
                    row[byte] = row.get(byte, 0) + 1
                    if row[byte] > 1:  # Only novel continuations update shorter contexts.
                        break
                self.update(byte)
        total = sum(counts.values()) + 256
        self.base = [(counts[b] + 1) / total for b in range(256)]
        self.discount = [discounts(t) for t in self.tables]
        for k, minimum in enumerate(MIN_COUNTS):
            if minimum > 1:
                self.tables[k] = {x: r for x, r in self.tables[k].items() if sum(r.values()) >= minimum}
        self.reset()

    def reset(self):
        self.order = self.ctx = 0

    def update(self, byte):
        self.ctx = ((self.ctx << 8) | byte) & MASK[-1]
        self.order = min(self.order + 1, len(MIN_COUNTS) - 1)

    def predict(self):
        p, weight = [0.0] * 256, 1.0
        for k in range(self.order, 0, -1):
            row = self.tables[k].get(self.ctx & MASK[k])
            if not row or weight < 1e-7:
                continue
            scale, used = 1 / sum(row.values()), 0.0
            for byte, count in row.items():
                mass = (count - self.discount[k][min(count, 3) - 1]) * scale
                p[byte] += weight * mass
                used += mass
            weight *= max(1e-6, 1 - used)
        return [q + weight * u for q, u in zip(p, self.base)]

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self.base, self.tables, self.discount
        path.write_bytes(zlib.compress(pickle.dumps(state, protocol=5)))

    @classmethod
    def load(cls, path):
        state = pickle.loads(zlib.decompress(path.read_bytes()))
        if not isinstance(state, tuple) or len(state) != 3:
            raise ValueError("Incompatible model. Run scripts/generate.py with --retrain.")
        model = cls()
        model.base, model.tables, model.discount = state
        model.reset()
        return model
