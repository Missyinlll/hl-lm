"""A word and separator model with causal byte backoff. Python standard library only."""
import lzma
import pickle
import re
from collections import Counter, defaultdict
from math import exp, log, log1p, sqrt

from ._tables import pack, unpack
from .interface import BaseHLLM

UNK, BOS, SPACE = range(3)
START = (BOS,) * 6
FORMAT = b"HL-LM-runs-3\0"


def _classes(sequences, first, size):
    """Cluster the square-root counts of frequent left and right neighbors."""
    width = 170
    rows = [Counter() for _ in range(size)]
    features = [min(i, 23) if i < first else i - first + 24 for i in range(size)]
    for seq in sequences:
        seq = [w for w in seq if w != SPACE]
        for a, b in zip(seq, seq[1:]):
            if a >= first and features[b] < width:
                rows[a][features[b]] += 1
            if b >= first and features[a] < width:
                rows[b][width + features[a]] += 1
    vectors = [[(j, sqrt(c)) for j, c in sorted(row.items())] for row in rows]
    ids = range(first, size)
    k = min(128, len(ids))
    top = k // 3
    step = max(1, (min(len(ids), 2000) - top) // max(k - top, 1))
    seeds = list(ids[:top]) + list(ids[top::step])[:k - top]
    centers = [[0.0] * (2 * width) for _ in seeds]
    for center, w in zip(centers, seeds):
        for j, v in vectors[w]:
            center[j] = v
    labels = list(range(size))
    for _ in range(6):
        for row in centers:
            norm = sqrt(sum(x * x for x in row)) or 1
            row[:] = [x / norm for x in row]
        sums = [[0.0] * (2 * width) for _ in centers]
        for w in ids:
            best = -1.0
            for i, center in enumerate(centers):
                dot = 0.0
                for j, v in vectors[w]:
                    dot += v * center[j]
                if dot > best:
                    best, label = dot, i
            labels[w] = first + label
            for j, v in vectors[w]:
                sums[label][j] += v
        centers = sums
    return labels


def _grams(seqs, first, code, gap):
    """Lower orders count distinct left extensions before pruning."""
    counts = Counter()
    for seq in seqs:
        h = START
        for w in seq:
            if (BOS < w < first) == gap:
                counts[h + (code[w],)] += 1
            if w != SPACE:
                h = h[1:] + (code[w],)
    tables = {}
    for n in range(len(START), 0, -1):
        back = Counter()
        rows = defaultdict(dict)
        for key, c in counts.items():
            back[key[1:]] += 1
            if c > 1 or n < 5:
                rows[key[:-1]][key[-1]] = c
        cutoff = 4 if gap and n >= 2 else 1 + (n >= 4)
        for h in sorted(rows):
            if sum(rows[h].values()) >= cutoff:
                tables[h] = dict(sorted(rows[h].items()))
        counts = back
    total = sum(counts.values())
    prior = {w: c / total for (w,), c in counts.items()}
    return tables, prior


def _topics(seqs, first):
    """Estimate signed word associations from counts in stories containing a cue."""
    pairs, df, totals = defaultdict(Counter), Counter(), Counter()
    for s in seqs:
        freq = Counter(w for w in s if w >= first)
        df.update(freq.keys())
        totals.update(freq)
        for w in freq:
            pairs[w].update(freq)
    out = {}
    for w, row in sorted(pairs.items()):
        if df[w] < 8:
            continue
        weights = {}
        for t, n in row.items():
            if w != t and n >= 4:
                lift = log((n + 10) / (df[w] * totals[t] / len(seqs) + 10))
                if abs(lift) > 0.2:
                    weights[t] = round(lift, 2)
        top = sorted(weights, key=lambda t: -abs(weights[t]))[:64]
        if top:
            out[w] = {t: weights[t] for t in sorted(top)}
    return out


def _fit(stories):
    runs = [re.findall(rb'[A-Za-z]+|[^A-Za-z]+', story) for story in stories]
    freq = Counter(w for s in runs for w in s)
    vocab = [w for w, n in freq.most_common() if n >= 2]
    tokens = [None, b'', b' '] + [w for w in vocab if not w.isalpha() and w != b' ']
    first = len(tokens)
    tokens += [w for w in vocab if w.isalpha()]
    ids = {w: i for i, w in enumerate(tokens)}
    seqs = [[ids.get(w, UNK if w.isalpha() else SPACE) for w in s] for s in runs]
    del runs
    groups = _classes(seqs, first, len(tokens))
    alias = list(range(len(tokens)))
    mid = Counter(w for s in seqs for p, w in zip(s, s[1:]) if p == SPACE)
    names = {i: freq[w] for i, w in enumerate(tokens) if i >= first and w.istitle() and w != b'I'
             and mid[i] >= 3 and 4 * mid[ids.get(w.lower(), -1)] <= mid[i]}
    if names:
        # Use a single lexical history for names. Keep the spelling for the story cache.
        label = max(groups) + 1
        tag = min(names)
        for i in names:
            alias[i], groups[i] = tag, label

    # Cue words predict which other words are likely in this document.
    topics = _topics(seqs, first)
    counts, speech = Counter(), Counter()
    quotes = {i for i, w in enumerate(tokens) if w and w.count(b'"') % 2}
    skips = [defaultdict(Counter) for _ in range(3)]
    for seq in seqs:
        h, quoted = START, False
        counts.update(seq)
        for w in seq:
            if quoted:
                speech[w] += 1
            quoted ^= w in quotes
            if w >= first:
                skips[0][h[-2]][w] += 1
                skips[1][h[-3]][w] += 1
                skips[2][h[-3], h[-1]][w] += 1
            if w != SPACE:
                h = h[1:] + (w,)
    for i, table in enumerate(skips):
        floor = (4, 4, 3)[i]
        skips[i] = {h: {w: n for w, n in sorted(r.items()) if n >= floor}
                    for h, r in sorted(table.items()) if max(r.values()) >= floor}
    share = sum(speech.values()) / max(sum(counts.values()), 1)
    if names:
        counts[tag] = sum(names.values())
        speech[tag] = sum(speech[i] for i in names)
    q = min(0.999, max(0.001, share))
    register = [[log(((speech[w] if inside else counts[w] - speech[w]) + 5 * p) / ((counts[w] + 5) * p))
                 for w in range(len(tokens))] for inside, p in enumerate((1 - q, q))]
    models = []
    for gap, active in enumerate((range(first, len(tokens)), range(SPACE, first))):
        lex, uni = _grams(seqs, first, alias, gap)
        cls, prior = _grams(seqs, first, groups, gap)
        marg = Counter()
        for w in active:
            marg[groups[w]] += uni.get(w, 0)
        ratios = [(c, prior[c], p) for c, p in marg.items() if p]
        norm = sum(counts[w] for w in active) or 1
        raw = {w: counts[w] / norm for w in active}
        bases = [[uni[w] * (raw[w] / uni[w])**(0.0 if gap else 0.10) * exp(reg[w]) if w in uni else 0.0
                  for w in active] for reg in register]
        models.append((active.start, lex, cls, uni, ratios, raw, bases))

    # Repeated suffixes stop updating shorter contexts once their extension is known.
    chars = defaultdict(dict)
    for s in stories:
        h = b''
        for b in s:
            for j in range(len(h), -1, -1):
                row = chars[h[-j:] if j else b'']
                row[b] = row.get(b, 0) + 1
                if row[b] > 1:
                    break
            h = (h + bytes([b]))[-8:]
    byte_table = {h: dict(sorted(row.items())) for h, row in sorted(chars.items())
                  if len(h) <= 5 or sum(row.values()) > 1}
    return tokens, groups, alias, names, topics, skips, register, models, byte_table


class HLLM(BaseHLLM):
    """Alternate letter runs and separator runs, then marginalize over their prefixes."""

    def train(self, stories):
        self._install(_fit(stories))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        *meta, models, chars = self.state
        packed = [(first, pack(lex), pack(cls), *rest) for first, lex, cls, *rest in models]
        payload = pickle.dumps((*meta, packed, pack(chars)), protocol=5)
        path.write_bytes(FORMAT + lzma.compress(payload, preset=6))

    @classmethod
    def load(cls, path):
        """Only load trusted local artifacts. The payload uses pickle."""
        raw = path.read_bytes()
        if not raw.startswith(FORMAT):
            raise ValueError("Incompatible artifact. Run scripts/generate.py with --retrain.")
        model = cls()
        *meta, packed, chars = pickle.loads(lzma.decompress(raw[len(FORMAT):]))
        models = [(first, unpack(lex), unpack(cls), *rest) for first, lex, cls, *rest in packed]
        model._install((*meta, models, unpack(chars, bytes)))
        return model

    def _install(self, state):
        self.state = state
        (tokens, self.groups, self.alias, names, self.topics, skips,
         self.register, models, self.chars) = state
        self.ids = {w: i for i, w in enumerate(tokens)}
        total = sum(names.values())
        self.class_count = max(self.groups) + 1
        self.names = {w: c / total for w, c in names.items()}
        self.tag = min(names, default=UNK)
        self.models = []
        for first, lex, cls, uni, ratios, raw, bases in models:
            index = defaultdict(list)
            pairs = []
            for j in range(len(bases[0])):
                token = tokens[first + j]
                pairs.append((token[0], self.groups[first + j]))
                index[token[0]].append((token, j, self.groups[first + j]))
            self.models.append((first, lex, cls, uni, ratios, raw, bases, pairs, dict(index)))
        first, raw = models[0][0], models[0][5]
        self.skips = []
        for table, power, prior in zip(skips, (0.15, 0.17, 0.075), (100, 100, 8)):
            factors = {}
            for h, row in table.items():
                scale = sum(row.values()) + prior
                factors[h] = [(w - first, (1 + n / (scale * raw[w]))**power) for w, n in row.items()]
            self.skips.append(factors)
        self.reset()

    def reset(self):
        """Every story starts with an empty cache and the same prior over channels."""
        self.history = START
        self.quoted = False
        self.count = Counter()
        self.bigram = Counter()
        self.seen = {}
        self.mentions = {}
        self.topic = {}
        self.position = 0
        self.prefix = self.suffix = b''
        self.pool = []
        self.local = {}
        self.following = self.forecast = None
        self.escape = 0.2

    @staticmethod
    def _backoff(table, history):
        """Interpolate discounted counts, leaving residual mass for the unigram prior."""
        mass, extra = 1.0, {}
        for start in range(len(history)):
            row = table.get(history[start:])
            if row:
                scale = mass / sum(row.values())
                used = 0.0
                for w, count in row.items():
                    gain = count - (0.78 if count == 1 else 1.15 if count == 2 else 1.4)
                    extra[w] = extra.get(w, 0.0) + gain * scale
                    used += gain
                mass -= used * scale
        extra.pop(UNK, None)
        return extra, mass

    def _adapt(self, weights, first, raw, h, register, factor):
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
            mass = weights[self.tag - first]
            prior = mass
            if self.mentions:
                mass *= 3
                prior = 0.05 * mass
            for w, p in self.names.items():
                weights[w - first] = prior * p
            if self.mentions:
                recent = (mass - prior) * factor[self.groups[self.tag]] / sum(self.mentions.values())
                return [(name, recent * c) for name, c in self.mentions.items()]
        return []

    def _next_run(self):
        # Consider the boundary hypothesis without committing to it.
        if self.following is not None:
            return self.following
        gap = self.prefix.isalpha()
        prev = self.ids.get(self.prefix, UNK if gap else SPACE)
        if prev == UNK and self.prefix.istitle():
            prev = self.tag
        h = self.history if prev == SPACE else self.history[1:] + (prev,)
        q = self.quoted ^ bool(self.prefix.count(b'"') % 2)
        first, lex, cls, uni, ratios, raw, bases, pairs, index = self.models[gap]
        # Combine lexical evidence with the relative lift of its learned class.
        word, tail = self._backoff(lex, tuple(self.alias[w] for w in h))
        group, rem = self._backoff(cls, tuple(self.groups[w] for w in h))
        lift = [0.0] * self.class_count
        factor = [1.0] * self.class_count
        for i, p, v in ratios:
            lift[i] = log((group.get(i, 0) + rem * p) / v)
            factor[i] = exp((0.36 if gap else 0.40) * lift[i])
        weights = bases[q].copy()
        power = 0.56 if gap else 0.62 if self.position >= 8 else 0.69
        reg = self.register[q]
        for w, v in word.items():
            r = v / (tail * uni[w])
            adj = 0.45 - 0.4 * reg[w] if gap else 1.15 - 0.65 * reg[w] - 0.15 * lift[self.groups[w]]
            weights[w - first] *= (1 + r)**power * exp(adj * r / (1 + r))
        recent = [] if gap else self._adapt(weights, first, raw, h, reg, factor)
        starts = [0.0] * 256
        for (b, c), v in zip(pairs, weights):
            starts[b] += v * factor[c]
        for token, v in recent:
            starts[token[0]] += v
        self.following = starts, weights, index, factor, recent, prev, h, q
        return self.following

    def predict(self):
        """Share next-byte mass between longer tokens and possible run endings."""
        if self.forecast is not None:
            return self.forecast[0][:]
        n = len(self.prefix)
        end = 0.0 if n else 1.0
        run = defaultdict(float)
        for token, v in self.pool:
            if len(token) == n:
                end += v
            else:
                run[token[n]] += v
        if end:
            starts = self._next_run()[0]
            scale = end / (sum(starts) or 1.0)
            for b, v in enumerate(starts):
                if v:
                    run[b] += scale * v

        # A spelling model gives unseen words a path through the prefix tree.
        base, mass = [1e-11] * 256, 1.0
        for j in range(min(len(self.suffix), 8), -1, -1):
            row = self.chars.get(self.suffix[-j:] if j else b'')
            if row:
                scale = mass / (sum(row.values()) + 0.6 * len(row))
                for b, v in row.items():
                    base[b] += scale * v
                mass = scale * 0.6 * len(row)
        char = base.copy()
        match = None
        for j in range(len(self.suffix), 1, -1):
            match = self.local.get(self.suffix[-j:])
            if match:
                scale = 0.4 / sum(match.values())
                for b, v in match.items():
                    char[b] += v * scale
                break
        total = sum(run.values())
        if total:
            p = [0.003 * x for x in char]
            for b, v in run.items():
                p[b] += (v / total)**0.93 * base[b]**0.07
        else:
            p = char.copy()
        if match:
            scale = 8 * sum(p) / sum(match.values())
            for b, v in match.items():
                p[b] *= (1 + v * scale / p[b])**0.075
        a, b = (1 - self.escape) / sum(p), self.escape / sum(char)
        probs = [a * x + b * y for x, y in zip(p, char)]
        self.forecast = probs[:], char, b
        return probs

    def update(self, byte):
        if self.forecast is None:
            self.predict()
        probs, char, share = self.forecast
        # Posterior probability of the byte model, with a small chance of switching.
        self.escape = 0.999 * (share * char[byte] / probs[byte]) + 0.0001
        for n in range(2, len(self.suffix) + 1):
            row = self.local.setdefault(self.suffix[-n:], {})
            row[byte] = row.get(byte, 0) + 1
        piece = bytes([byte])
        self.suffix = (self.suffix + piece)[-9:]
        # A change of run type commits exactly one previously hypothetical boundary.
        if not self.prefix or self.prefix.isalpha() != piece.isalpha():
            _, weights, index, factor, recent, w, h, q = self._next_run()
            if self.prefix.isalpha():
                if w and w not in self.seen:
                    for t, v in self.topics.get(w, {}).items():
                        lift = self.topic.get(t, 1.0) * exp(0.18 * v)
                        self.topic[t] = min(exp(1.08), max(exp(-1.08), lift))
                if w in self.names:
                    for t in self.mentions:
                        self.mentions[t] *= 0.9
                    self.mentions[self.prefix] = self.mentions.get(self.prefix, 0.0) + 1
                elif w:
                    self.count[w] += 1
                    self.bigram[self.history[-1], w] += 1
                self.seen[w] = self.position
                self.position += 1
            self.history, self.quoted = h, q
            self.pool = [(tok, weights[i] * factor[c]) for tok, i, c in index.get(byte, ())]
            self.pool.extend((tok, v) for tok, v in recent if tok[0] == byte)
            self.prefix = b''
        else:
            n = len(self.prefix)
            self.pool = [(tok, v) for tok, v in self.pool if len(tok) > n and tok[n] == byte]
        self.prefix += piece
        self.forecast = self.following = None
