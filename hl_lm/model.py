"""Order-14 packed byte PPM + within-story adaptation + word 5-gram/Bayes/PMI log-linear mixer."""
import gc
import math
import pickle
import zlib
from collections import Counter, defaultdict

from .interface import BaseHLLM

ARTIFACT_FORMAT = ("hl-lm-loglin-v3", 3)
MIN_COUNTS = (0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)
MASK = tuple((1 << (8 * k)) - 1 for k in range(len(MIN_COUNTS)))
STORY_ORDER = 10

ALPHA = frozenset(range(65, 91)) | frozenset(range(97, 123))
ALPHA_LIST = tuple(sorted(ALPHA))
NON_ALPHA = tuple(b for b in range(256) if b not in ALPHA)
UPPER = frozenset(range(65, 91))
SENT_END = frozenset((ord("."), ord("!"), ord("?"), ord("\n")))
QUOTE_B = ord("\"")
WORD_START_BYTES = frozenset((32, 10, 34, 40))

BOS = 0
NAME_ID = 1
EOS_ID = 2
QUOTE_ID = 3
VOCAB_START = 4

STOPWORDS = frozenset((
    b"the", b"a", b"an", b"and", b"to", b"of", b"in", b"it", b"is", b"was",
    b"he", b"she", b"they", b"his", b"her", b"that", b"with", b"for", b"on",
    b"as", b"at", b"by", b"from", b"up", b"out", b"so", b"but", b"not", b"be",
    b"had", b"have", b"were", b"are", b"this", b"one", b"all", b"there", b"their",
    b"said", b"very", b"day", b"once", b"upon", b"time", b"little", b"big",
    b"you", b"i", b"we", b"my", b"me", b"him", b"them", b"what", b"when", b"who",
))


def discounts(table):
    """Clamped Chen-Goodman discounts (D1, D2, D3+) for packed-int or dict count tables."""
    n = Counter()
    for val in table.values():
        if type(val) is int:
            c = val >> 8
            if c <= 4:
                n[c] += 1
        else:
            for c in val.values():
                if c <= 4:
                    n[c] += 1
    if not n[1] or not n[2]:
        return 0.62, 0.78, 0.86
    y = n[1] / (n[1] + 2 * n[2])
    a = 1 - 2 * y * (n[2] / n[1])
    b = 2 - 3 * y * (n[3] / n[2]) if n[3] else a + 0.15
    c = 3 - 4 * y * (n[4] / n[3]) if n[3] and n[4] else b + 0.08
    a = max(0.35, min(0.92, a))
    b = max(a, min(1.45, b))
    return a, b, max(b, min(1.85, c))


def _prune_word_table(table, min_ctx, top_k):
    out = {}
    for key in sorted(table):
        row = table[key]
        if sum(row.values()) >= min_ctx:
            items = sorted(row.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            out[key] = dict(sorted(items))
    return out


class HLLM(BaseHLLM):
    def __init__(self):
        self.base = [1.0 / 256.0] * 256
        self.tables = [{} for _ in MIN_COUNTS]
        self.discount = [(0.62, 0.78, 0.86) for _ in MIN_COUNTS]
        self.id2w = [b"", b"<NAME>", b"<EOS>", b"<Q>"]
        self.w2id = {}
        self.name_ids = set()
        self.cap_ids = set()
        self.content_ids = set()
        self.w_uni = [0.0] * VOCAB_START
        self.top_uni = []
        self.name_prior = []
        self.w2 = {}
        self.w3 = {}
        self.w4 = {}
        self.w5 = {}
        self.sk1 = {}
        self.sk2 = {}
        self.sk13 = {}
        self.d_word = ((0.62, 0.78, 0.86),) * 4
        self.pmi_triggers = {}
        self._static_cache = {}
        self.reset()

    def _rebuild_runtime_index(self):
        self.w2id = {w: idx for idx, w in enumerate(self.id2w) if idx >= VOCAB_START}
        self.top_uni = sorted(
            ((i, u) for i, u in enumerate(self.w_uni) if i >= VOCAB_START and u > 0.0),
            key=lambda x: (-x[1], x[0]),
        )[:120]

    def train(self, stories):
        # Stage 1: Order-14 byte PPM with packed-int singletons ((count << 8) | byte) and update exclusion.
        counts = Counter()
        tables = [{} for _ in MIN_COUNTS]
        max_o = len(MIN_COUNTS) - 1
        mask_max = MASK[-1]

        for story in stories:
            counts.update(story)
            ctx = order = 0
            for byte in story:
                for k in range(order, 0, -1):
                    tbl = tables[k]
                    key = ctx & MASK[k]
                    val = tbl.get(key)
                    if val is None:
                        tbl[key] = 256 | byte
                    elif type(val) is int:
                        b0 = val & 0xFF
                        if b0 == byte:
                            tbl[key] = val + 256
                            break
                        tbl[key] = {b0: val >> 8, byte: 1}
                    else:
                        c = val.get(byte, 0) + 1
                        val[byte] = c
                        if c > 1:
                            break
                ctx = ((ctx << 8) | byte) & mask_max
                if order < max_o:
                    order += 1

        total = sum(counts.values()) + 256
        self.base = [(counts[b] + 1) / total for b in range(256)]
        self.discount = [discounts(t) for t in tables]
        pruned = []
        for k, minimum in enumerate(MIN_COUNTS):
            t_out = {}
            for x in sorted(tables[k]):
                val = tables[k][x]
                if type(val) is int:
                    if minimum <= 1 or (val >> 8) >= minimum:
                        t_out[x] = val
                elif minimum <= 1 or sum(val.values()) >= minimum:
                    t_out[x] = dict(sorted(val.items()))
            pruned.append(t_out)
        self.tables = pruned
        del tables
        gc.collect()

        # Stage 2: Word 5-gram, skip-grams (sk1/sk2/sk13), <EOS>/<QUOTE> context, <NAME> class, and PMI.
        word_counts = Counter()
        mid_cap = Counter()
        mid_tot = Counter()
        story_events = []

        for story in stories:
            ev = []
            sent_start = True
            i, n = 0, len(story)
            while i < n:
                b = story[i]
                if b in ALPHA:
                    j = i + 1
                    while j < n and story[j] in ALPHA:
                        j += 1
                    raw = story[i:j]
                    lw = raw.lower()
                    word_counts[lw] += 1
                    if not sent_start:
                        mid_tot[lw] += 1
                        if raw[0] in UPPER:
                            mid_cap[lw] += 1
                    ev.append(lw)
                    sent_start = False
                    i = j
                else:
                    if b in SENT_END:
                        sent_start = True
                        if not ev or ev[-1] != EOS_ID:
                            ev.append(EOS_ID)
                    elif b == QUOTE_B:
                        ev.append(QUOTE_ID)
                    i += 1
            story_events.append(ev)

        cap_set = {w for w, tot in mid_tot.items() if tot >= 5 and (mid_cap[w] / tot) >= 0.75}
        cap_set.add(b"i")
        name_set = {w for w in cap_set if w != b"i"}

        vocab = sorted(w for w, c in word_counts.items() if c >= 2)
        self.id2w = [b"", b"<NAME>", b"<EOS>", b"<Q>"] + vocab
        w2id = {w: idx + VOCAB_START for idx, w in enumerate(vocab)}
        self.name_ids = {w2id[w] for w in name_set if w in w2id}
        self.cap_ids = {w2id[w] for w in cap_set if w in w2id}
        self.content_ids = {
            w2id[w]
            for w in vocab
            if word_counts[w] >= 25 and w not in STOPWORDS and w not in name_set
        }

        tot_w_cnt = sum(word_counts[w] for w in vocab) + len(vocab)
        self.w_uni = [0.0] * len(self.id2w)
        if tot_w_cnt > 0:
            for w in vocab:
                self.w_uni[w2id[w]] = (word_counts[w] + 1.0) / tot_w_cnt

        name_tot = sum(word_counts[w] for w in name_set if w in w2id) + len(self.name_ids)
        self.name_prior = (
            sorted(
                ((w2id[w], (word_counts[w] + 1.0) / name_tot) for w in name_set if w in w2id),
                key=lambda x: (-x[1], x[0]),
            )[:80]
            if name_tot > 0
            else []
        )

        w2, w3, w4, w5 = defaultdict(dict), defaultdict(dict), defaultdict(dict), defaultdict(dict)
        sk1, sk2, sk13 = defaultdict(dict), defaultdict(dict), defaultdict(dict)
        df = Counter()
        cooc = defaultdict(Counter)

        for ev in story_events:
            p1 = p2 = p3 = p4 = BOS
            seen_content = set()
            n_tok = 0
            for item in ev:
                if type(item) is int:
                    p4, p3, p2, p1 = p3, p2, p1, item
                    n_tok += 1
                    continue
                wid = w2id.get(item, -1)
                if wid >= VOCAB_START:
                    tgt = NAME_ID if wid in self.name_ids else wid
                    row = w2[p1]
                    row[tgt] = row.get(tgt, 0) + 1
                    if n_tok >= 1:
                        row = w3[(p2, p1)]
                        row[tgt] = row.get(tgt, 0) + 1
                        row = sk1[p2]
                        row[tgt] = row.get(tgt, 0) + 1
                    if n_tok >= 2:
                        row = w4[(p3, p2, p1)]
                        row[tgt] = row.get(tgt, 0) + 1
                        row = sk2[p3]
                        row[tgt] = row.get(tgt, 0) + 1
                        row = sk13[(p3, p1)]
                        row[tgt] = row.get(tgt, 0) + 1
                    if n_tok >= 3:
                        row = w5[(p4, p3, p2, p1)]
                        row[tgt] = row.get(tgt, 0) + 1
                    if wid in self.content_ids:
                        seen_content.add(wid)
                    c = tgt
                else:
                    c = BOS
                p4, p3, p2, p1 = p3, p2, p1, c
                n_tok += 1

            cset = sorted(seen_content)
            for a in cset:
                df[a] += 1
            if len(cset) <= 80:
                for i_a, a in enumerate(cset):
                    ca = cooc[a]
                    for j_b in range(i_a + 1, len(cset)):
                        b = cset[j_b]
                        ca[b] += 1
                        cooc[b][a] += 1

        self.w2 = _prune_word_table(w2, 1, 128)
        self.w3 = _prune_word_table(w3, 2, 64)
        self.w4 = _prune_word_table(w4, 3, 32)
        self.w5 = _prune_word_table(w5, 3, 16)
        self.sk1 = _prune_word_table(sk1, 3, 48)
        self.sk2 = _prune_word_table(sk2, 4, 32)
        self.sk13 = _prune_word_table(sk13, 3, 24)
        self.d_word = (
            discounts(self.w2),
            discounts(self.w3),
            discounts(self.w4),
            discounts(self.w5),
        )

        n_docs = len(story_events)
        pmi = {}
        for a in sorted(cooc):
            dfa = df[a]
            if dfa < 25:
                continue
            scored = []
            for b, cab in cooc[a].items():
                if cab >= 8:
                    val = math.log((cab * n_docs) / (dfa * df[b]))
                    if val > 0.85:
                        scored.append((val, b))
            if scored:
                scored.sort(key=lambda x: (-x[0], x[1]))
                pmi[a] = [(b, round(v, 2)) for v, b in scored[:24]]
        self.pmi_triggers = pmi
        self._rebuild_runtime_index()
        self._static_cache = {}
        self.reset()

    def reset(self):
        self.order = 0
        self.ctx = 0
        self.sbuf = bytearray()
        self.stables = [{} for _ in range(STORY_ORDER + 1)]
        self.spos = {}
        self.p1 = self.p2 = self.p3 = self.p4 = BOS
        self.cur_word = bytearray()
        self.sent_start = True
        self.in_word = False
        self.at_word_start = True
        self.story_w_uni = {}
        self.story_w_bi = {}
        self.story_names = {}
        self.story_w_total = 0
        self.story_content = set()
        self.active_cands = None

    def _compute_word_dist(self):
        d_w2, d_w3, d_w4, d_w5 = self.d_word
        p = {}
        w_rem = 1.0
        for tbl, key, disc in (
            (self.w5, (self.p4, self.p3, self.p2, self.p1), d_w5),
            (self.w4, (self.p3, self.p2, self.p1), d_w4),
            (self.w3, (self.p2, self.p1), d_w3),
            (self.w2, self.p1, d_w2),
        ):
            row = tbl.get(key)
            if not row or w_rem < 1e-4:
                continue
            inv = 1.0 / sum(row.values())
            used = 0.0
            for wid, c in row.items():
                m = (c - disc[2 if c >= 3 else c - 1]) * inv
                p[wid] = p.get(wid, 0.0) + w_rem * m
                used += m
            w_rem *= max(1e-4, 1.0 - used)

        if w_rem > 0.01 and self.top_uni:
            for wid, u in self.top_uni:
                p[wid] = p.get(wid, 0.0) + w_rem * u

        extras = []
        extra_w = 0.0
        r13 = self.sk13.get((self.p3, self.p1))
        if r13:
            inv = 0.06 / sum(r13.values())
            extras.append({wid: c * inv for wid, c in r13.items()})
            extra_w += 0.06
        r1 = self.sk1.get(self.p2)
        if r1:
            inv = 0.08 / sum(r1.values())
            extras.append({wid: c * inv for wid, c in r1.items()})
            extra_w += 0.08
        r2 = self.sk2.get(self.p3)
        if r2:
            inv = 0.04 / sum(r2.values())
            extras.append({wid: c * inv for wid, c in r2.items()})
            extra_w += 0.04

        if self.story_w_total >= 4:
            bi = self.story_w_bi.get(self.p1)
            if bi:
                inv = 0.14 / sum(bi.values())
                extras.append({wid: c * inv for wid, c in bi.items()})
                extra_w += 0.14
            uni_w = min(0.06, 0.004 * self.story_w_total)
            inv = uni_w / self.story_w_total
            extras.append({wid: c * inv for wid, c in self.story_w_uni.items()})
            extra_w += uni_w

        base_scale = 1.0 - extra_w
        merged = {wid: v * base_scale for wid, v in p.items()}
        for src in extras:
            for wid, v in src.items():
                merged[wid] = merged.get(wid, 0.0) + v

        # Multiplicative Bayes story unigram adaptation: P_ngram(w) * (P_story(w) / P_corpus(w))^0.35.
        if self.story_w_total >= 4:
            inv_st = 1.0 / self.story_w_total
            w_uni = self.w_uni
            for wid, c in self.story_w_uni.items():
                if wid in merged and wid >= VOCAB_START:
                    u = w_uni[wid]
                    if u > 0.0:
                        ratio = (c * inv_st) / u
                        if ratio > 1.2:
                            b = ratio ** 0.35
                            merged[wid] *= 6.0 if b > 6.0 else b

        # Multiplicative PMI topic boost.
        if self.story_content:
            scores = {}
            for a in self.story_content:
                trig = self.pmi_triggers.get(a)
                if trig:
                    for b, sc in trig:
                        scores[b] = scores.get(b, 0.0) + sc
            for b, sc in scores.items():
                if b in merged:
                    x = 0.18 * sc
                    merged[b] *= math.exp(1.8 if x > 1.8 else x)

        name_mass = merged.pop(NAME_ID, 0.0)
        if name_mass > 1e-6:
            if self.story_names:
                sn_tot = sum(self.story_names.values())
                s_share = 0.85 * name_mass / sn_tot
                for nid, c in self.story_names.items():
                    merged[nid] = merged.get(nid, 0.0) + c * s_share
                p_share = 0.15 * name_mass
            else:
                p_share = name_mass
            for nid, pr in self.name_prior:
                merged[nid] = merged.get(nid, 0.0) + pr * p_share

        if not merged:
            return None
        top = sorted(merged.items(), key=lambda x: (-x[1], x[0]))[:240]
        tot = sum(v for _, v in top)
        if tot <= 1e-9:
            return None
        inv = 1.0 / tot
        cap_all = self.sent_start
        return [
            (self.id2w[wid], cap_all or (wid in self.cap_ids), v * inv)
            for wid, v in top
            if wid >= VOCAB_START
        ]

    def update(self, byte):
        pos = len(self.sbuf)
        ctx = self.ctx
        max_so = self.order if self.order < STORY_ORDER else STORY_ORDER
        for k in range(max_so, 0, -1):
            row = self.stables[k].setdefault(ctx & MASK[k], {})
            row[byte] = row.get(byte, 0) + 1
            if row[byte] > 1:
                break
        if pos >= 4:
            key4 = ctx & MASK[4]
            lst = self.spos.get(key4)
            if lst is None:
                self.spos[key4] = [pos]
            else:
                lst.append(pos)
        self.sbuf.append(byte)

        if byte in ALPHA:
            if not self.in_word:
                if self.active_cands is None and self.at_word_start:
                    self.active_cands = self._compute_word_dist()
                self.in_word = True
                self.at_word_start = False
                self.cur_word.clear()
            pos_w = len(self.cur_word)
            lb = byte + 32 if 65 <= byte <= 90 else byte
            self.cur_word.append(lb)
            if self.active_cands:
                nxt = [
                    (wb, ic, pr)
                    for wb, ic, pr in self.active_cands
                    if pos_w < len(wb) and wb[pos_w] == lb
                ]
                self.active_cands = nxt if nxt else None
            self.sent_start = False
        else:
            if self.in_word:
                wid = self.w2id.get(bytes(self.cur_word), -1)
                if wid >= VOCAB_START:
                    if wid in self.name_ids:
                        for nid in self.story_names:
                            self.story_names[nid] *= 0.92
                        self.story_names[wid] = self.story_names.get(wid, 0.0) + 1.0
                        tgt = NAME_ID
                    else:
                        tgt = wid
                        if wid in self.content_ids:
                            self.story_content.add(wid)
                    self.story_w_uni[tgt] = self.story_w_uni.get(tgt, 0) + 1
                    self.story_w_total += 1
                    bi = self.story_w_bi.setdefault(self.p1, {})
                    bi[tgt] = bi.get(tgt, 0) + 1
                    cid = tgt
                else:
                    cid = BOS
                self.p4, self.p3, self.p2, self.p1 = self.p3, self.p2, self.p1, cid
                self.cur_word.clear()
                self.in_word = False
                self.active_cands = None
            if byte in SENT_END:
                self.sent_start = True
                if self.p1 != EOS_ID:
                    self.p4, self.p3, self.p2, self.p1 = self.p3, self.p2, self.p1, EOS_ID
            elif byte == QUOTE_B:
                self.p4, self.p3, self.p2, self.p1 = self.p3, self.p2, self.p1, QUOTE_ID
            self.at_word_start = byte in WORD_START_BYTES

        self.ctx = ((self.ctx << 8) | byte) & MASK[-1]
        if self.order < len(MIN_COUNTS) - 1:
            self.order += 1

    def _predict_static_byte(self):
        key = (self.order, self.ctx)
        cached = self._static_cache.get(key)
        if cached is not None:
            return cached
        p = [0.0] * 256
        weight = 1.0
        ctx = self.ctx
        for k in range(self.order, 0, -1):
            val = self.tables[k].get(ctx & MASK[k])
            if val is None or weight < 1e-7:
                continue
            d = self.discount[k]
            if type(val) is int:
                count = val >> 8
                byte = val & 0xFF
                mass = (count - d[2 if count >= 3 else count - 1]) / count
                p[byte] += weight * mass
                weight *= max(1e-6, 1.0 - mass)
            else:
                scale = 1.0 / sum(val.values())
                used = 0.0
                for byte, count in val.items():
                    mass = (count - d[2 if count >= 3 else count - 1]) * scale
                    p[byte] += weight * mass
                    used += mass
                weight *= max(1e-6, 1.0 - used)
        res = [q + weight * u for q, u in zip(p, self.base)]
        if len(self._static_cache) < 250000:
            self._static_cache[key] = res
        return res

    def predict(self):
        p_byte = self._predict_static_byte()

        # 1) Within-story online byte PPM-D (log-linear) + longest suffix match (additive escape).
        if len(self.sbuf) >= 4:
            sp = None
            s_mass = 0.0
            ctx = self.ctx
            w = 1.0
            seen = set()
            max_so = self.order if self.order < STORY_ORDER else STORY_ORDER
            for k in range(max_so, 1, -1):
                row = self.stables[k].get(ctx & MASK[k])
                if not row or w < 1e-5:
                    continue
                tot = 0
                novel = []
                for b, c in row.items():
                    if b not in seen:
                        tot += c
                        novel.append((b, c))
                if not novel:
                    continue
                if sp is None:
                    sp = {}
                inv = 1.0 / tot
                used = 0.0
                for b, c in novel:
                    m = (c - 0.5) * inv
                    sp[b] = sp.get(b, 0.0) + w * m
                    used += m
                    seen.add(b)
                w *= max(1e-5, 1.0 - used)
                s_mass = 1.0 - w

            match_b = -1
            match_len = 0
            positions = self.spos.get(ctx & MASK[4])
            if positions:
                buf = self.sbuf
                n = len(buf)
                for p_idx in reversed(positions[-16:]):
                    l = 4
                    i, j = p_idx - 5, n - 5
                    while i >= 0 and j >= 0 and buf[i] == buf[j] and l < 36:
                        l += 1
                        i -= 1
                        j -= 1
                    if l > match_len:
                        match_len = l
                        match_b = buf[p_idx]

            if sp is not None:
                alpha = min(0.38, 0.28 * s_mass)
                eps_s = 0.08
                bm = eps_s ** alpha
                rem = 1.0 - alpha
                inv_sm = (1.0 - eps_s) / max(1e-9, s_mass)
                out_s = [q * bm for q in p_byte]
                for b, v in sp.items():
                    pb = p_byte[b]
                    out_s[b] = (pb ** rem) * ((inv_sm * v + eps_s * pb) ** alpha)
                inv_t = 1.0 / sum(out_s)
                p_byte = [q * inv_t for q in out_s]

            if match_len >= 5 and match_b >= 0:
                beta = min(0.45, 0.06 * (match_len - 3))
                rem = 1.0 - beta
                p_byte = [rem * q for q in p_byte]
                p_byte[match_b] += beta

        # 2) Prefix-consistent word-to-byte projection + log-linear Product-of-Experts fusion.
        wp = None
        w_weight = 0.0
        if self.at_word_start:
            if self.active_cands is None:
                self.active_cands = self._compute_word_dist()
            if self.active_cands:
                alpha_mass = sum(p_byte[b] for b in ALPHA_LIST)
                if alpha_mass > 0.15:
                    wp = {}
                    tot = 0.0
                    for wb, is_cap, pr in self.active_cands:
                        b0 = wb[0] - 32 if is_cap else wb[0]
                        wp[b0] = wp.get(b0, 0.0) + pr
                        tot += pr
                    if tot > 1e-6:
                        inv = alpha_mass / tot
                        for b in wp:
                            wp[b] *= inv
                        w_weight = 0.58
        elif self.in_word and self.active_cands:
            pos_w = len(self.cur_word)
            wp_alpha = {}
            end_mass = 0.0
            tot = 0.0
            for wb, _, pr in self.active_cands:
                if pos_w < len(wb):
                    b = wb[pos_w]
                    wp_alpha[b] = wp_alpha.get(b, 0.0) + pr
                else:
                    end_mass += pr
                tot += pr
            if tot > 1e-6 and (wp_alpha or end_mass > 0.0):
                non_alpha_mass = sum(p_byte[b] for b in NON_ALPHA)
                wp = {}
                inv = 1.0 / tot
                for b, v in wp_alpha.items():
                    wp[b] = v * inv
                if end_mass > 0.0 and non_alpha_mass > 1e-9:
                    es = (end_mass * inv) / non_alpha_mass
                    for b in NON_ALPHA:
                        if p_byte[b] > 1e-7:
                            wp[b] = p_byte[b] * es
                w_weight = 0.46

        if wp is None or w_weight <= 0.0:
            return p_byte

        eps = 0.055
        one_m_eps = 1.0 - eps
        ps = 1.06
        w_eff = w_weight * ps
        r_eff = (1.0 - w_weight) * ps
        bm = eps ** w_eff
        if self.at_word_start:
            out = [q ** ps for q in p_byte]
            for b in ALPHA_LIST:
                out[b] *= bm
            for b, v in wp.items():
                pb = p_byte[b]
                out[b] = (pb ** r_eff) * ((one_m_eps * v + eps * pb) ** w_eff)
        else:
            out = [(q ** ps) * bm for q in p_byte]
            for b, v in wp.items():
                pb = p_byte[b]
                out[b] = (pb ** r_eff) * ((one_m_eps * v + eps * pb) ** w_eff)
        inv = 1.0 / sum(out)
        return [x * inv for x in out]

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            self.base,
            self.tables,
            self.discount,
            self.id2w,
            sorted(self.name_ids),
            sorted(self.cap_ids),
            sorted(self.content_ids),
            self.w_uni,
            self.name_prior,
            self.w2,
            self.w3,
            self.w4,
            self.w5,
            self.sk1,
            self.sk2,
            self.sk13,
            self.d_word,
            self.pmi_triggers,
        )
        path.write_bytes(zlib.compress(pickle.dumps((ARTIFACT_FORMAT, payload), protocol=5)))

    @classmethod
    def load(cls, path):
        try:
            state = pickle.loads(zlib.decompress(path.read_bytes()))
        except Exception as exc:
            raise ValueError(
                "Incompatible or corrupted model artifact. Run scripts/generate.py with --retrain."
            ) from exc
        if not isinstance(state, tuple) or len(state) != 2 or state[0] != ARTIFACT_FORMAT:
            raise ValueError("Incompatible model artifact. Run scripts/generate.py with --retrain.")
        model = cls()
        (
            model.base,
            model.tables,
            model.discount,
            model.id2w,
            name_ids_list,
            cap_ids_list,
            content_ids_list,
            model.w_uni,
            model.name_prior,
            model.w2,
            model.w3,
            model.w4,
            model.w5,
            model.sk1,
            model.sk2,
            model.sk13,
            model.d_word,
            model.pmi_triggers,
        ) = state[1]
        model.name_ids = set(name_ids_list)
        model.cap_ids = set(cap_ids_list)
        model.content_ids = set(content_ids_list)
        model._rebuild_runtime_index()
        model._static_cache = {}
        model.reset()
        return model
