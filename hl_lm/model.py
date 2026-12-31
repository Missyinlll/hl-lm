"""A word and separator model with causal byte backoff. Optional Cython acceleration."""
import lzma
import pickle
import re
from collections import Counter, defaultdict
from math import exp, log, sqrt

from ._runs import UNK, BOS, SPACE, columns, next_run
from ._tables import pack, unpack
from .interface import BaseHLLM

START = (BOS,) * 6
# Minimum count, log-lift weight and prior for the two distances, word pair
# and its class fallback. Both pair rows use the same smoothing.
SKIP_PARAMS = ((4, 0.15, 100), (4, 0.17, 100), (3, 0.075, 8), (3, 0.075, 8))
FORMAT = b"HL-LM-runs-4\0"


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


def _recurrence(counts, documents, n_stories, first, size):
    """Smoothed excess repeats per story containing a word, relative to its rate."""
    burst = [0.0] * size
    for w in range(first, size):
        docs = documents[w]
        if not docs:  # Names share a single history and recurrence prior.
            continue
        rate = counts[w] / n_stories
        repeats = (counts[w] - docs + 2 + 4 * rate) / (docs + 10)
        burst[w] = log(repeats / (rate + 0.1))
    return burst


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
    counts, speech, documents = Counter(), Counter(), Counter()
    quotes = {i for i, w in enumerate(tokens) if w and w.count(b'"') % 2}
    skips = [defaultdict(Counter) for _ in SKIP_PARAMS]
    for seq in seqs:
        h, quoted = START, False
        counts.update(seq)
        documents.update({alias[w] for w in seq if w >= first})
        for w in seq:
            if quoted:
                speech[w] += 1
            quoted ^= w in quotes
            if w >= first:
                skips[0][h[-2]][w] += 1
                skips[1][h[-3]][w] += 1
                skips[2][h[-3], h[-1]][w] += 1
                skips[3][groups[h[-3]], groups[h[-1]]][w] += 1
            if w != SPACE:
                h = h[1:] + (w,)
    for i, table in enumerate(skips):
        floor = SKIP_PARAMS[i][0]
        skips[i] = {h: {w: n for w, n in sorted(r.items()) if n >= floor}
                    for h, r in sorted(table.items()) if max(r.values()) >= floor}
    share = sum(speech.values()) / max(sum(counts.values()), 1)
    if names:
        counts[tag] = sum(names.values())
        speech[tag] = sum(speech[i] for i in names)
    burst = _recurrence(counts, documents, len(seqs), first, len(tokens))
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
        # A fresh word gets a flatter prior. Repetitions are handled by the story cache.
        power, style = (0.83, 0.92) if gap else (0.73, 0.34)
        bases = [[uni.get(w, 0.0)**power * exp(style * reg[w]) for w in active]
                 for reg in register]
        if gap:
            # Dialogue depends less on class context and more on marginal counts.
            bases[1] = [v * raw[w]**0.10 for w, v in zip(active, bases[1])]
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
    return tokens, groups, alias, names, topics, skips, register, burst, models, byte_table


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
         self.register, self.burst, models, self.chars) = state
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
            bases, pairs, uni = columns(bases, pairs, uni, first, self.burst)
            self.models.append((first, lex, cls, uni, ratios, bases, pairs, dict(index)))
        first, raw = models[0][0], models[0][5]
        self.log_freq = [0.0] * first + [log(100 * raw[w]) for w in range(first, len(tokens))]
        self.skips = []
        for table, (_, power, prior) in zip(skips, SKIP_PARAMS):
            factors = {}
            for h, row in table.items():
                scale = sum(row.values()) + prior
                factors[h] = [(w, power * log(1 + n / (scale * raw[w])))
                              for w, n in row.items()]
            self.skips.append(factors)
        self.reset()

    def reset(self):
        """Every story starts with an empty cache and the same prior over channels."""
        self.history = START
        self.quoted = False
        self.count = {}
        self.bigram = defaultdict(dict)
        self.seen = [None] * len(self.groups)
        self.mentions = {}
        self.topic = {}
        self.position = 0
        self.prefix = self.suffix = b''
        self.pool = []
        self.local = {}
        self.following = self.forecast = None
        self.escape = 0.2

    _next_run = next_run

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

        # After a letter, leave more mass for short spelling contexts. A rare
        # suffix can otherwise dominate the next byte in an unfamiliar word.
        in_word = self.prefix.isalpha()
        discount = 1.8 if in_word else 0.6
        base, mass = [1e-11] * 256, 1.0
        for j in range(min(len(self.suffix), 8), -1, -1):
            row = self.chars.get(self.suffix[-j:] if j else b'')
            if row:
                scale = mass / (sum(row.values()) + discount * len(row))
                for b, v in row.items():
                    base[b] += scale * v
                mass = scale * discount * len(row)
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
        # At a possible word onset the run model has a fresh lexical prior.
        # Discount spelling here, then update its posterior using this same mix.
        escape = 0.8 * self.escape if end and not in_word else self.escape
        a, b = (1 - escape) / sum(p), escape / sum(char)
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
                if w and self.seen[w] is None:
                    for t, v in self.topics.get(w, {}).items():
                        # Keep signed log evidence so a repeated word can discount it.
                        lift = self.topic.get(t, 0.0) + 0.18 * v
                        self.topic[t] = min(1.08, max(-1.08, lift))
                if w in self.names:
                    for t in self.mentions:
                        self.mentions[t] *= 0.9
                    self.mentions[self.prefix] = self.mentions.get(self.prefix, 0.0) + 1
                elif w:
                    self.count[w] = self.count.get(w, 0) + 1
                    row = self.bigram[self.history[-1]]
                    row[w] = row.get(w, 0) + 1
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
