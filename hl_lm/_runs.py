r"""Predict word and separator runs. Optionally compile this file with Cython.

    mkdir -p build
    python3 -m cython -3 hl_lm/_runs.py -o build/_runs.c
    cc -O3 -ffp-contract=off -shared -fPIC $(python3-config --includes) \
        build/_runs.c -o "hl_lm/_runs$(python3-config --extension-suffix)" -lm

Keep the generated C outside the package. Both paths use the same saved tables.
"""
from __future__ import annotations

from array import array
from collections import defaultdict

try:
    import cython
except ImportError:
    class cython:
        compiled = False

if cython.compiled:
    from cython import double, Py_ssize_t
    from cython.cimports.libc.math import exp, log, log1p, pow
else:
    from math import exp, log, log1p, pow

UNK, BOS, SPACE = range(3)


def columns(bases, pairs, uni, first):
    """Keep list iteration for Python. Native loops can instead scan contiguous buffers."""
    if not cython.compiled:
        return bases, pairs, uni
    letters, classes = zip(*pairs) if pairs else ((), ())
    rates = array('d', (uni.get(w, 0.0) for w in range(first + len(pairs))))
    return [array('d', b) for b in bases], (array('i', letters), array('i', classes)), rates


def _backoff(table: dict, history: tuple, size):
    """Interpolate discounted counts, leaving residual mass for the unigram prior."""
    # Each continuation is discounted once per matching suffix. Dense buffers
    # make repeated additions cheap in native code. Python touches only hits.
    if cython.compiled:
        cython.declare(extra=double[::1], w=Py_ssize_t, count=cython.long,
                       row=dict, start=Py_ssize_t, gain=double, scale=double, used=double)
        extra = array('d', [0.0]) * size
    else:
        extra = defaultdict(float)
    mass: float = 1.0
    for start in range(len(history)):
        row = table.get(history[start:])
        if row:
            scale = mass / float(sum(row.values()))
            used = 0.0
            for w, count in row.items():
                gain = count - (0.78 if count == 1 else 1.15 if count == 2 else 1.4)
                extra[w] += gain * scale
                used += gain
            mass -= used * scale
    if not cython.compiled:
        extra.pop(UNK, None)
    return extra, mass


def _adapt(self, weights: double[::1], first: Py_ssize_t,
           raw: dict, h: tuple, register: list, factor: list):
    if cython.compiled:
        cython.declare(w=Py_ssize_t, j=Py_ssize_t, boost=double, p=double,
                       mass=double, prior=double, length=double)
    # Recurrence is stronger evidence for a rare word than a common one.
    length = 0.68 * log((self.position + 10) / 100)
    for w, n in self.count.items():
        boost = 1.5 * log1p(n) - 1.25 - 0.8 * log(100 * raw[w]) - length
        boost += 0.5 * log1p(self.bigram[h[-1], w]) - 0.38 * register[w]
        boost -= 0.7 * (self.position - self.seen[w] < 5)
        weights[w - first] *= exp(boost)
    for w, boost in self.topic.items():
        weights[w - first] *= boost
    for table, key in zip(self.skips, (h[-2], h[-3], (h[-3], h[-1]))):
        for j, boost in table.get(key, ()):
            weights[j] *= boost
    # Most of the name probability goes to characters already in this story.
    if self.names:
        tag: Py_ssize_t = self.tag
        mass = weights[tag - first]
        prior = mass
        if self.mentions:
            mass *= 3
            prior = 0.05 * mass
        for w, p in self.names.items():
            weights[w - first] = prior * p
        if self.mentions:
            recent = (mass - prior) * factor[self.groups[tag]] / sum(self.mentions.values())
            return [(name, recent * c) for name, c in self.mentions.items()]
    return []


def _marginalize(pairs, weights: double[::1], factor):
    """Accumulate in vocabulary order so both implementations agree bit for bit."""
    if cython.compiled:
        letters: cython.int[::1] = pairs[0]
        classes: cython.int[::1] = pairs[1]
        factors: double[::1] = array('d', factor)
        values = array('d', [0.0]) * 256
        starts: double[::1] = values
        j: Py_ssize_t
        for j in range(len(weights)):
            starts[letters[j]] += weights[j] * factors[classes[j]]
        return values.tolist()
    else:
        starts = [0.0] * 256
        for (b, c), v in zip(pairs, weights):
            starts[b] += v * factor[c]
        return starts


def next_run(self):
    """Consider the boundary hypothesis without committing to it."""
    if cython.compiled:
        cython.declare(first=Py_ssize_t, w=Py_ssize_t, i=Py_ssize_t,
                       word=double[::1], group=double[::1], uni=double[::1],
                       weights=double[::1], tail=double, rem=double, power=double, v=double,
                       p=double, r=double, adj=double, reg=list, groups=list, lift=list, factor=list)
    if self.following is not None:
        return self.following
    gap: cython.bint = self.prefix.isalpha()
    prev = self.ids.get(self.prefix, UNK if gap else SPACE)
    if prev == UNK and self.prefix.istitle():
        prev = self.tag
    h = self.history if prev == SPACE else self.history[1:] + (prev,)
    q = self.quoted ^ bool(self.prefix.count(b'"') % 2)
    first, lex, cls, uni, ratios, raw, bases, pairs, index = self.models[gap]

    # Combine lexical evidence with the relative lift of its learned class.
    values = bases[q][:]
    weights = values
    word, tail = _backoff(lex, tuple(self.alias[w] for w in h), first + len(weights))
    group, rem = _backoff(cls, tuple(self.groups[w] for w in h), self.class_count)
    lift = [0.0] * self.class_count
    factor = [1.0] * self.class_count
    for i, p, v in ratios:
        lift[i] = log((group[i] + rem * p) / v)
        factor[i] = exp((0.36 if gap else 0.40) * float(lift[i]))
    power = 0.56 if gap else 0.62 if self.position >= 8 else 0.69
    reg = self.register[q]
    groups = self.groups
    # In the dense layout, iterate only active ids (in particular, skip UNK).
    for w in (range(first, first + len(weights)) if cython.compiled else word):
        v = word[w]
        if v:
            r = v / (tail * uni[w])
            if gap:
                adj = 0.45 - 0.4 * float(reg[w])
            else:
                adj = 1.15 - 0.65 * float(reg[w]) - 0.15 * float(lift[groups[w]])
            weights[w - first] *= pow(1 + r, power) * exp(adj * r / (1 + r))
    recent = [] if gap else _adapt(self, weights, first, raw, h, reg, factor)
    starts = _marginalize(pairs, weights, factor)
    for token, v in recent:
        starts[token[0]] += v
    self.following = starts, values, index, factor, recent, prev, h, q
    return self.following
