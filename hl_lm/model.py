"""Order-14 packed byte PPM + IMKN word 5-gram + 160-class 5-gram Bayes + PoE mixer."""
import gc
import math
import pickle
import zlib
from collections import Counter, defaultdict

from .interface import BaseHLLM

ARTIFACT_FORMAT = ("hl-lm-loglin-v4", 4)
MIN_COUNTS = (0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)
MASK = tuple((1 << (8 * k)) - 1 for k in range(len(MIN_COUNTS)))
STORY_ORDER = 10

N_WORD_CLASSES = 160
CLASS_CTX_DIM = 160

ALPHA = frozenset(range(65, 91)) | frozenset(range(97, 123))
ALPHA_LIST = tuple(sorted(ALPHA))
NON_ALPHA = tuple(b for b in range(256) if b not in ALPHA)
UPPER = frozenset(range(65, 91))
SENT_END = frozenset((ord("."), ord("!"), ord("?"), ord("\n")))
QUOTE_B = ord("\"")
COMMA_B = ord(",")
WORD_START_BYTES = frozenset((32, 10, 34, 40))

BOS = 0
NAME_ID = 1
EOS_ID = 2
QUOTE_ID = 3
COMMA_ID = 4
VOCAB_START = 5

STOPWORDS = frozenset((
    b"the", b"a", b"an", b"and", b"to", b"of", b"in", b"it", b"is", b"was",
    b"he", b"she", b"they", b"his", b"her", b"that", b"with", b"for", b"on",
    b"as", b"at", b"by", b"from", b"up", b"out", b"so", b"but", b"not", b"be",
    b"had", b"have", b"were", b"are", b"this", b"one", b"all", b"there", b"their",
    b"said", b"very", b"day", b"once", b"upon", b"time", b"little", b"big",
    b"you", b"i", b"we", b"my", b"me", b"him", b"them", b"what", b"when", b"who",
))


def discounts(table, low_d1=0.35, hi_d1=0.92, hi_d2=1.45, hi_d3=1.85):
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
    a = max(low_d1, min(hi_d1, a))
    b = max(a, min(hi_d2, b))
    return a, b, max(b, min(hi_d3, c))


def _prune_table(table, min_ctx, top_k):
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
        self.id2w = [b"", b"<NAME>", b"<EOS>", b"<Q>", b"<,>"]
        self.w2id = {}
        self.name_ids = set()
        self.cap_ids = set()
        self.content_ids = set()
        self.w_uni = [0.0] * VOCAB_START
        self.w1_kn = [0.0] * VOCAB_START
        self.top_uni_kn = []
        self.name_prior = []
        self.w2_kn = {}
        self.w3_kn = {}
        self.w4_kn = {}
        self.w5 = {}
        self.sk1 = {}
        self.sk2 = {}
        self.sk13 = {}
        self.d_word = ((0.62, 0.78, 0.86),) * 4
        self.pmi_triggers = {}
        self.w2c = list(range(VOCAB_START))
        self.c_prior = [0.0] * (VOCAB_START + 1)
        self.cc2 = {}
        self.cc3 = {}
        self.cc4 = {}
        self.cc5 = {}
        self.d_cc = ((0.62, 0.78, 0.86),) * 4
        self.c_emit = {}
        self._static_cache = {}
        self.reset()

    def _rebuild_runtime_index(self):
        self.w2id = {w: idx for idx, w in enumerate(self.id2w) if idx >= VOCAB_START}
        uni_src = self.w1_kn if any(self.w1_kn[VOCAB_START:]) else self.w_uni
        self.top_uni_kn = sorted(
            ((i, u) for i, u in enumerate(uni_src) if (i >= VOCAB_START or i == NAME_ID) and u > 0.0),
            key=lambda x: (-x[1], x[0]),
        )[:140]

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

        # Stage 2: Word 5-gram with IMKN continuation backoff, skip-grams, <NAME>, and PMI triggers.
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
                    elif b == COMMA_B:
                        ev.append(COMMA_ID)
                    i += 1
            story_events.append(ev)

        cap_set = {w for w, tot in mid_tot.items() if tot >= 5 and (mid_cap[w] / tot) >= 0.75}
        cap_set.add(b"i")
        name_set = {w for w in cap_set if w != b"i"}

        vocab = sorted(w for w, c in word_counts.items() if c >= 2)
        self.id2w = [b"", b"<NAME>", b"<EOS>", b"<Q>", b"<,>"] + vocab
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

        df = Counter()
        cooc = defaultdict(Counter)
        story_seqs = []
        for ev in story_events:
            seq = []
            seen_content = set()
            for item in ev:
                if type(item) is int:
                    seq.append(item)
                else:
                    wid = w2id.get(item, -1)
                    if wid >= VOCAB_START:
                        tgt = NAME_ID if wid in self.name_ids else wid
                        if wid in self.content_ids:
                            seen_content.add(wid)
                        seq.append(tgt)
                    else:
                        seq.append(BOS)
            story_seqs.append(seq)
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
        del story_events

        w2, w3, w4, w5 = defaultdict(dict), defaultdict(dict), defaultdict(dict), defaultdict(dict)
        sk1, sk2, sk13 = defaultdict(dict), defaultdict(dict), defaultdict(dict)
        left_ctx = defaultdict(Counter)
        right_ctx = defaultdict(Counter)

        for seq in story_seqs:
            p1 = p2 = p3 = p4 = BOS
            for idx_t, tok in enumerate(seq):
                if tok >= VOCAB_START or tok == NAME_ID:
                    row = w2[p1]
                    row[tok] = row.get(tok, 0) + 1
                    if idx_t >= 1:
                        row = w3[(p2, p1)]
                        row[tok] = row.get(tok, 0) + 1
                        row = sk1[p2]
                        row[tok] = row.get(tok, 0) + 1
                    if idx_t >= 2:
                        row = w4[(p3, p2, p1)]
                        row[tok] = row.get(tok, 0) + 1
                        row = sk2[p3]
                        row[tok] = row.get(tok, 0) + 1
                        row = sk13[(p3, p1)]
                        row[tok] = row.get(tok, 0) + 1
                    if idx_t >= 3:
                        row = w5[(p4, p3, p2, p1)]
                        row[tok] = row.get(tok, 0) + 1
                    if tok >= VOCAB_START:
                        left_ctx[tok][p1] += 1
                    if p1 >= VOCAB_START:
                        right_ctx[p1][tok] += 1
                elif p1 >= VOCAB_START:
                    right_ctx[p1][tok] += 1
                p4, p3, p2, p1 = p3, p2, p1, tok

        # True Interpolated Modified Kneser-Ney (IMKN) continuation counts.
        w1_kn_cnt = Counter()
        for row in w2.values():
            for tgt in row:
                w1_kn_cnt[tgt] += 1
        tot_kn1 = sum(w1_kn_cnt.values())
        self.w1_kn = [0.0] * len(self.id2w)
        if tot_kn1 > 0:
            for wid, c in w1_kn_cnt.items():
                self.w1_kn[wid] = c / tot_kn1

        w2_kn = defaultdict(dict)
        for (_, p1), row in w3.items():
            dst = w2_kn[p1]
            for tgt in row:
                dst[tgt] = dst.get(tgt, 0) + 1

        w3_kn = defaultdict(dict)
        for (_, p2, p1), row in w4.items():
            dst = w3_kn[(p2, p1)]
            for tgt in row:
                dst[tgt] = dst.get(tgt, 0) + 1

        w4_kn = defaultdict(dict)
        for (_, p3, p2, p1), row in w5.items():
            dst = w4_kn[(p3, p2, p1)]
            for tgt in row:
                dst[tgt] = dst.get(tgt, 0) + 1

        self.w2_kn = _prune_table(w2_kn, 1, 160) if w2_kn else _prune_table(w2, 1, 160)
        self.w3_kn = _prune_table(w3_kn, 2, 80)
        self.w4_kn = _prune_table(w4_kn, 2, 48)
        self.w5 = _prune_table(w5, 2, 24)
        self.sk1 = _prune_table(sk1, 3, 48)
        self.sk2 = _prune_table(sk2, 4, 32)
        self.sk13 = _prune_table(sk13, 3, 24)
        self.d_word = (
            discounts(self.w2_kn),
            discounts(self.w3_kn),
            discounts(self.w4_kn),
            discounts(self.w5),
        )
        del w2, w3, w4, w5, w2_kn, w3_kn, w4_kn, sk1, sk2, sk13

        n_docs = len(story_seqs)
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
        del cooc, df
        gc.collect()

        # Stage 3: 160 unsupervised distributional word classes + interpolated Class 5-gram.
        all_ctx_freq = Counter()
        for ctr in left_ctx.values():
            all_ctx_freq.update(ctr)
        top_feat = [
            fid
            for fid, _ in sorted(all_ctx_freq.items(), key=lambda x: (-x[1], x[0]))[:CLASS_CTX_DIM]
        ]
        feat_idx = {fid: i for i, fid in enumerate(top_feat)}
        dim = 2 * CLASS_CTX_DIM

        word_vecs = {}
        for wid in range(VOCAB_START, len(self.id2w)):
            if wid in self.name_ids:
                continue
            vec = {}
            lc = left_ctx.get(wid)
            if lc:
                for fid, c in lc.items():
                    fi = feat_idx.get(fid)
                    if fi is not None:
                        vec[fi] = math.log1p(c)
            rc = right_ctx.get(wid)
            if rc:
                for fid, c in rc.items():
                    fi = feat_idx.get(fid)
                    if fi is not None:
                        vec[CLASS_CTX_DIM + fi] = math.log1p(c)
            if vec:
                norm = math.sqrt(sum(v * v for v in vec.values()))
                if norm > 1e-12:
                    inv = 1.0 / norm
                    word_vecs[wid] = [(k, v * inv) for k, v in sorted(vec.items())]
        del left_ctx, right_ctx

        cand_wids = [wid for wid in word_vecs if word_counts[self.id2w[wid]] >= 5]
        if len(cand_wids) < 8:
            cand_wids = list(word_vecs.keys())
        freq_wids = sorted(cand_wids, key=lambda wid: (-word_counts[self.id2w[wid]], wid))
        k_cls = min(N_WORD_CLASSES, len(freq_wids))

        assign = {}
        if k_cls > 0:
            seeds = []
            used_s = set()
            n_top = min(32, k_cls)
            for wid in freq_wids[:n_top]:
                seeds.append(wid)
                used_s.add(wid)
            span = min(len(freq_wids), 2400)
            rem_s = k_cls - len(seeds)
            if rem_s > 0 and span > n_top:
                step = max(1, (span - n_top) // rem_s)
                for idx in range(n_top, span, step):
                    if len(seeds) >= k_cls:
                        break
                    wid = freq_wids[idx]
                    if wid not in used_s:
                        seeds.append(wid)
                        used_s.add(wid)
            for wid in freq_wids:
                if len(seeds) >= k_cls:
                    break
                if wid not in used_s:
                    seeds.append(wid)
                    used_s.add(wid)

            centroids = [[0.0] * dim for _ in range(k_cls)]
            for ci, wid in enumerate(seeds):
                for k, v in word_vecs[wid]:
                    centroids[ci][k] = v

            for _ in range(6):
                sums = [[0.0] * dim for _ in range(k_cls)]
                for wid in freq_wids:
                    vec = word_vecs[wid]
                    best_c = 0
                    best_dot = -2.0
                    for ci in range(k_cls):
                        cent = centroids[ci]
                        d = 0.0
                        for k, v in vec:
                            d += v * cent[k]
                        if d > best_dot:
                            best_dot = d
                            best_c = ci
                    assign[wid] = best_c
                    w_wt = math.log1p(word_counts[self.id2w[wid]])
                    s_row = sums[best_c]
                    for k, v in vec:
                        s_row[k] += v * w_wt
                for ci in range(k_cls):
                    s_row = sums[ci]
                    norm = math.sqrt(sum(x * x for x in s_row))
                    if norm > 1e-9:
                        inv = 1.0 / norm
                        centroids[ci] = [x * inv for x in s_row]
        del word_vecs

        rare_cls = VOCAB_START + k_cls
        w2c = [0] * len(self.id2w)
        for i in range(VOCAB_START):
            w2c[i] = i
        for wid in range(VOCAB_START, len(self.id2w)):
            if wid in self.name_ids:
                w2c[wid] = NAME_ID
            elif wid in assign:
                w2c[wid] = VOCAB_START + assign[wid]
            else:
                w2c[wid] = rare_cls
        self.w2c = w2c

        n_total_cls = rare_cls + 1
        c_cnt = [0] * n_total_cls
        cc2 = defaultdict(dict)
        cc3 = defaultdict(dict)
        cc4 = defaultdict(dict)
        cc5 = defaultdict(dict)
        c_emit_raw = defaultdict(dict)

        for seq in story_seqs:
            c1 = c2 = c3 = c4 = BOS
            for idx_t, tok in enumerate(seq):
                ct = w2c[tok]
                if tok >= VOCAB_START or tok == NAME_ID:
                    c_cnt[ct] += 1
                    row = cc2[c1]
                    row[ct] = row.get(ct, 0) + 1
                    if idx_t >= 1:
                        row = cc3[(c2, c1)]
                        row[ct] = row.get(ct, 0) + 1
                    if idx_t >= 2:
                        row = cc4[(c3, c2, c1)]
                        row[ct] = row.get(ct, 0) + 1
                    if idx_t >= 3:
                        row = cc5[(c4, c3, c2, c1)]
                        row[ct] = row.get(ct, 0) + 1
                    er = c_emit_raw[ct]
                    er[tok] = er.get(tok, 0) + 1
                c4, c3, c2, c1 = c3, c2, c1, ct
        del story_seqs

        tot_c = sum(c_cnt)
        self.c_prior = [c / tot_c if tot_c > 0 else 0.0 for c in c_cnt]
        self.cc2 = _prune_table(cc2, 1, 160)
        self.cc3 = _prune_table(cc3, 2, 48)
        self.cc4 = _prune_table(cc4, 3, 24)
        self.cc5 = _prune_table(cc5, 4, 16)
        self.d_cc = (
            discounts(self.cc2, 0.15, 0.95, 1.50, 2.00),
            discounts(self.cc3, 0.15, 0.95, 1.50, 2.00),
            discounts(self.cc4, 0.15, 0.95, 1.50, 2.00),
            discounts(self.cc5, 0.15, 0.95, 1.50, 2.00),
        )
        c_emit = {}
        for ct in sorted(c_emit_raw):
            row = c_emit_raw[ct]
            tot_e = sum(row.values())
            if tot_e > 0:
                items = sorted(row.items(), key=lambda x: (-x[1], x[0]))[:28]
                c_emit[ct] = [(wid, c / tot_e) for wid, c in items]
        self.c_emit = c_emit
        del cc2, cc3, cc4, cc5, c_emit_raw
        gc.collect()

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

    def _compute_class_dist(self):
        w2c = self.w2c
        c1 = w2c[self.p1]
        c2 = w2c[self.p2]
        c3 = w2c[self.p3]
        c4 = w2c[self.p4]
        d2, d3, d4, d5 = self.d_cc
        pc = {}
        w_rem = 1.0
        for tbl, key, disc in (
            (self.cc5, (c4, c3, c2, c1), d5),
            (self.cc4, (c3, c2, c1), d4),
            (self.cc3, (c2, c1), d3),
            (self.cc2, c1, d2),
        ):
            row = tbl.get(key)
            if not row or w_rem < 1e-4:
                continue
            inv = 1.0 / sum(row.values())
            used = 0.0
            for ct, c in row.items():
                m = (c - disc[2 if c >= 3 else c - 1]) * inv
                if m > 0.0:
                    pc[ct] = pc.get(ct, 0.0) + w_rem * m
                    used += m
            w_rem *= max(1e-4, 1.0 - used)
        if w_rem > 1e-4:
            for ct, pr in enumerate(self.c_prior):
                if pr > 0.0:
                    pc[ct] = pc.get(ct, 0.0) + w_rem * pr
        return pc

    def _compute_word_dist(self):
        d_w2, d_w3, d_w4, d_w5 = self.d_word
        p = {}
        w_rem = 1.0
        for tbl, key, disc in (
            (self.w5, (self.p4, self.p3, self.p2, self.p1), d_w5),
            (self.w4_kn, (self.p3, self.p2, self.p1), d_w4),
            (self.w3_kn, (self.p2, self.p1), d_w3),
            (self.w2_kn, self.p1, d_w2),
        ):
            row = tbl.get(key)
            if not row or w_rem < 1e-4:
                continue
            inv = 1.0 / sum(row.values())
            used = 0.0
            for wid, c in row.items():
                m = (c - disc[2 if c >= 3 else c - 1]) * inv
                if m > 0.0:
                    p[wid] = p.get(wid, 0.0) + w_rem * m
                    used += m
            w_rem *= max(1e-4, 1.0 - used)

        if w_rem > 0.01 and self.top_uni_kn:
            for wid, u in self.top_uni_kn:
                p[wid] = p.get(wid, 0.0) + w_rem * u

        pc = self._compute_class_dist()

        extras = []
        extra_w = 0.0
        r13 = self.sk13.get((self.p3, self.p1))
        if r13:
            inv = 0.06 / sum(r13.values())
            extras.append({wid: c * inv for wid, c in r13.items()})
            extra_w += 0.06
        r1 = self.sk1.get(self.p2)
        if r1:
            inv = 0.07 / sum(r1.values())
            extras.append({wid: c * inv for wid, c in r1.items()})
            extra_w += 0.07
        r2 = self.sk2.get(self.p3)
        if r2:
            inv = 0.04 / sum(r2.values())
            extras.append({wid: c * inv for wid, c in r2.items()})
            extra_w += 0.04

        if pc and self.c_emit:
            top_c = sorted(pc.items(), key=lambda x: (-x[1], x[0]))[:10]
            em = {}
            em_tot = 0.0
            for ct, p_ct in top_c:
                el = self.c_emit.get(ct)
                if el:
                    for wid, pe in el:
                        v = p_ct * pe
                        em[wid] = em.get(wid, 0.0) + v
                        em_tot += v
            if em_tot > 1e-9:
                inv = 0.05 / em_tot
                extras.append({wid: v * inv for wid, v in em.items()})
                extra_w += 0.05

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

        base_scale = max(0.25, 1.0 - extra_w)
        merged = {wid: v * base_scale for wid, v in p.items()}
        for src in extras:
            for wid, v in src.items():
                merged[wid] = merged.get(wid, 0.0) + v

        # Multiplicative Class Bayes reweighting: P(w) *= clamp((P_c(c(w)) + 0.04 P(c)) / P(c), 0.15, 6.0)^0.42.
        if pc:
            w2c = self.w2c
            c_prior = self.c_prior
            for wid in list(merged):
                if wid >= VOCAB_START or wid == NAME_ID:
                    ct = w2c[wid]
                    pr = c_prior[ct]
                    if pr > 0.0:
                        ratio = (pc.get(ct, 0.0) + 0.04 * pr) / pr
                        if ratio < 0.15:
                            ratio = 0.15
                        elif ratio > 6.0:
                            ratio = 6.0
                        merged[wid] *= ratio ** 0.42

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
        top = sorted(merged.items(), key=lambda x: (-x[1], x[0]))[:320]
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
            elif byte == COMMA_B:
                self.p4, self.p3, self.p2, self.p1 = self.p3, self.p2, self.p1, COMMA_ID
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
                        w_weight = 0.65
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
                w_weight = 0.51

        if wp is None or w_weight <= 0.0:
            return p_byte

        eps = 0.048
        one_m_eps = 1.0 - eps
        ps = 1.09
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
            self.w1_kn,
            self.name_prior,
            self.w2_kn,
            self.w3_kn,
            self.w4_kn,
            self.w5,
            self.sk1,
            self.sk2,
            self.sk13,
            self.d_word,
            self.pmi_triggers,
            self.w2c,
            self.c_prior,
            self.cc2,
            self.cc3,
            self.cc4,
            self.cc5,
            self.d_cc,
            self.c_emit,
        )
        path.write_bytes(zlib.compress(pickle.dumps((ARTIFACT_FORMAT, payload), protocol=5)))

    @classmethod
    def load(cls, path):
        raw = path.read_bytes()
        try:
            state = pickle.loads(zlib.decompress(raw))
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
            model.w1_kn,
            model.name_prior,
            model.w2_kn,
            model.w3_kn,
            model.w4_kn,
            model.w5,
            model.sk1,
            model.sk2,
            model.sk13,
            model.d_word,
            model.pmi_triggers,
            model.w2c,
            model.c_prior,
            model.cc2,
            model.cc3,
            model.cc4,
            model.cc5,
            model.d_cc,
            model.c_emit,
        ) = state[1]
        model.name_ids = set(name_ids_list)
        model.cap_ids = set(cap_ids_list)
        model.content_ids = set(content_ids_list)
        model._rebuild_runtime_index()
        model._static_cache = {}
        model.reset()
        return model
