"""HL-LM Experiment 6: Order-14 Byte PPM (Chen-Goodman Per-Order MKN Discounts) + Word 4-gram/3-gram/2-gram/Skip/Name-Class (Chen-Goodman Discounts + MKN Unigram) + Lowercase Story PMI Topic/Pronoun Triggers (with Unigram Injection) + OOV Story Word Bigram/Recency-Unigram Cache + Context-Aware Log-Linear Mixing + Story Byte PPM/Match."""

from __future__ import annotations

import array
import math
import pickle
import zlib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .interface import BaseHLLM

# --- Byte-level PPM configuration ---
MAX_ORDER = 14
MIN_COUNTS = (0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4)

# --- Within-story byte PPM & match ---
STORY_PPM_MAX_ORDER = 8
STORY_PPM_D = 0.60

# --- Word-level model configuration ---
WORD_MIN_COUNT = 2
W2_MIN_TOTAL = 2
W3_MIN_TOTAL = 3
W4_MIN_TOTAL = 4
WSKIP_MIN_TOTAL = 5

W2_TOP_K = 256
W3_TOP_K = 128
W4_TOP_K = 64
WSKIP_TOP_K = 64

# --- Story-level PMI Trigger (Naive Bayes Topic/Pronoun) configuration ---
TRIGGER_MAX_VOCAB = 1200
TRIGGER_MIN_DF = 35
TRIGGER_TOP_K = 56
TRIGGER_MIN_ABS_PMI = 0.42
TRIGGER_STEP_SCALE = 0.24
TRIGGER_BOOST_MIN = -1.8
TRIGGER_BOOST_MAX = 2.4

IS_LETTER = tuple((65 <= i <= 90) or (97 <= i <= 122) for i in range(256))
LETTER_BYTES = tuple(list(range(65, 91)) + list(range(97, 123)))
SPACE_BYTE = 32
SENT_END_BYTES = {46, 33, 63, 10}  # . ! ? \n
NAME_SENTINEL = -2


def _tokenize_words(data: bytes) -> list[bytes]:
    tokens: list[bytes] = []
    n = len(data)
    i = 0
    is_let = IS_LETTER
    while i < n:
        b = data[i]
        if is_let[b]:
            j = i + 1
            while j < n and is_let[data[j]]:
                j += 1
            tokens.append(data[i:j])
            i = j
        else:
            if b != SPACE_BYTE:
                tokens.append(data[i : i + 1])
            i += 1
    return tokens


def _chen_goodman_discounts(count_dicts) -> tuple[float, float, float]:
    """Exact Chen & Goodman (1999) closed-form Modified Kneser-Ney discounts (D1, D2, D3+)."""
    n1 = n2 = n3 = n4 = 0
    for d in count_dicts:
        for c in d.values():
            if c == 1:
                n1 += 1
            elif c == 2:
                n2 += 1
            elif c == 3:
                n3 += 1
            elif c == 4:
                n4 += 1
    if n1 == 0 or n2 == 0:
        return (0.62, 0.78, 0.86)
    y = n1 / (n1 + 2.0 * n2)
    d1 = 1.0 - 2.0 * y * (n2 / n1)
    d2 = (2.0 - 3.0 * y * (n3 / n2)) if n2 > 0 and n3 > 0 else d1 + 0.15
    d3 = (3.0 - 4.0 * y * (n4 / n3)) if n3 > 0 and n4 > 0 else d2 + 0.08
    # Clamp to safe analytical range
    d1 = max(0.35, min(0.92, d1))
    d2 = max(d1, min(1.45, d2))
    d3 = max(d2, min(1.85, d3))
    return (d1, d2, d3)


def _prune_table(raw_tbl: dict, min_total: int, top_k: int) -> dict:
    """Prune low-count contexts and cap top-K while preserving exact true total count."""
    out = {}
    for k, d in raw_tbl.items():
        tot = sum(d.values())
        if tot >= min_total:
            if len(d) > top_k:
                top = dict(sorted(d.items(), key=lambda x: -x[1])[:top_k])
                out[k] = (tot, top)
            else:
                out[k] = (tot, d)
    return out


def _compile_word_table(
    raw_tbl: dict, discounts: tuple[float, float, float]
) -> dict:
    """Convert (true_tot, top_counts) -> (backoff_weight, {wid: discounted_prob})."""
    d1, d2, d3 = discounts
    out = {}
    for k, (tot, counts) in raw_tbl.items():
        if tot <= 0:
            continue
        inv_tot = 1.0 / tot
        disc: dict[int, float] = {}
        kept_mass = 0.0
        for wid, c in counts.items():
            d = d1 if c == 1 else (d2 if c == 2 else d3)
            p = (c - d) * inv_tot
            if p > 0.0:
                disc[wid] = p
                kept_mass += p
        out[k] = (max(1e-6, 1.0 - kept_mass), disc)
    return out


class HLLM(BaseHLLM):
    """Pure-Python Multi-Expert Context-Mixing HL-LM (Order-14 Byte PPM + Word 4-gram/Skip/Name-Class + PMI Topic Triggers + OOV Story Word Cache + Story Byte PPM/Match)."""

    def __init__(self) -> None:
        self.p0: tuple[float, ...] = (1.0 / 256.0,) * 256
        self._raw_tables: list[dict[int, dict[int, int]]] = [{} for _ in range(MAX_ORDER + 1)]
        self._byte_discounts: list[tuple[float, float, float]] = [
            (0.62, 0.78, 0.86) for _ in range(MAX_ORDER + 1)
        ]
        self.tables: list[dict[int, tuple[float, dict[int, float]]]] = [
            {} for _ in range(MAX_ORDER + 1)
        ]

        # Word-level N-gram static state
        self.vocab: list[bytes] = []
        self._w2id: dict[bytes, int] = {}
        self._lower_w2id: dict[bytes, int] = {}
        self._word_u: dict[int, float] = {}
        self._w2_raw: dict[int, tuple[int, dict[int, int]]] = {}
        self._w3_raw: dict[tuple[int, int], tuple[int, dict[int, int]]] = {}
        self._w4_raw: dict[tuple[int, int, int], tuple[int, dict[int, int]]] = {}
        self._wskip_raw: dict[int, tuple[int, dict[int, int]]] = {}
        self._word_discounts: dict[str, tuple[float, float, float]] = {}

        # Lowercase-indexed PMI triggers (maps lower_bytes -> [(target_wid, pmi)])
        self._triggers: dict[bytes, list[tuple[int, float]]] = {}
        self._name_words: set[bytes] = set()

        self._w2: dict[int, tuple[float, dict[int, float]]] = {}
        self._w3: dict[tuple[int, int], tuple[float, dict[int, float]]] = {}
        self._w4: dict[tuple[int, int, int], tuple[float, dict[int, float]]] = {}
        self._wskip: dict[int, tuple[float, dict[int, float]]] = {}
        self._u_prefix_next: dict[bytes, dict[int, float]] = {}

        # Per-story rolling state (cleared in reset())
        self._buf: bytearray = bytearray()
        self._ctx: int = 0
        self._len: int = 0
        self._pos2: dict[int, list[int]] = {}
        self._story_tables: list[dict[int, dict[int, int]]] = [
            {} for _ in range(STORY_PPM_MAX_ORDER + 1)
        ]
        self._static_cache: dict[tuple[int, int], array.array] = {}

        # Per-story word & topic state
        self._prev_w1: int = -1
        self._prev_w2: int = -1
        self._prev_w3: int = -1
        self._prev_wb1: bytes = b""
        self._prev_is_sent_start: bool = True
        self._cur_word: bytearray = bytearray()
        self._in_word: bool = False
        self._story_word_counts: dict[bytes, float] = {}
        self._story_word_total: float = 0.0
        self._story_recent_words: list[bytes] = []
        self._story_w2: dict[bytes, dict[bytes, int]] = {}
        self._story_names: set[bytes] = set()
        self._seen_triggers: set[bytes] = set()
        self._topic_log_boost: dict[int, float] = {}
        self._active_cands: list[tuple[bytes, float]] = []
        self._active_backoff: float = 1.0
        self._cands_valid: bool = False

    def _build_runtime_tables(self) -> None:
        self.tables = [{} for _ in range(MAX_ORDER + 1)]
        for k in range(1, MAX_ORDER + 1):
            d1, d2, d3 = self._byte_discounts[k]
            dst = self.tables[k]
            for ctx_key, counts in self._raw_tables[k].items():
                tot = sum(counts.values())
                if tot <= 0:
                    continue
                inv_tot = 1.0 / tot
                disc_counts: dict[int, float] = {}
                kept_mass = 0.0
                for b, c in counts.items():
                    d = d1 if c == 1 else (d2 if c == 2 else d3)
                    p = (c - d) * inv_tot
                    if p > 0.0:
                        disc_counts[b] = p
                        kept_mass += p
                dst[ctx_key] = (max(1e-6, 1.0 - kept_mass), disc_counts)

        self._w2id = {w: i for i, w in enumerate(self.vocab)}
        self._lower_w2id = {}
        for i, w in enumerate(self.vocab):
            lw = w.lower()
            if lw not in self._lower_w2id:
                self._lower_w2id[lw] = i

        self._w2 = _compile_word_table(self._w2_raw, self._word_discounts.get("w2", (0.65, 0.80, 0.88)))
        self._w3 = _compile_word_table(self._w3_raw, self._word_discounts.get("w3", (0.65, 0.80, 0.88)))
        self._w4 = _compile_word_table(self._w4_raw, self._word_discounts.get("w4", (0.65, 0.80, 0.88)))
        self._wskip = _compile_word_table(self._wskip_raw, self._word_discounts.get("wskip", (0.65, 0.80, 0.88)))

        # Precompute unigram prefix transitions for O(1) backoff inside any word prefix
        pn: dict[bytes, dict[int, float]] = {}
        for wid, p in self._word_u.items():
            wb = self.vocab[wid]
            wlen = len(wb)
            for idx in range(wlen):
                pref = wb[:idx]
                nxt_b = wb[idx]
                d = pn.get(pref)
                if d is None:
                    pn[pref] = {nxt_b: p}
                else:
                    d[nxt_b] = d.get(nxt_b, 0.0) + p
            d = pn.get(wb)
            if d is None:
                pn[wb] = {-1: p}
            else:
                d[-1] = d.get(-1, 0.0) + p
        self._u_prefix_next = pn
        self._static_cache.clear()

    def train(self, stories: Sequence[bytes]) -> None:
        u0 = [1] * 256
        raw: list[dict[int, dict[int, int]]] = [{} for _ in range(MAX_ORDER + 1)]
        masks = [(1 << (8 * k)) - 1 for k in range(MAX_ORDER + 1)]

        word_counts: Counter[bytes] = Counter()
        mid_cap_counts: Counter[bytes] = Counter()
        story_tokens_list: list[list[bytes]] = []

        for story in stories:
            if not story:
                continue
            for b, cnt in Counter(story).items():
                u0[b] += cnt

            ctx = 0
            n = 0
            for b in story:
                limit = n if n < MAX_ORDER else MAX_ORDER
                for k in range(limit, 0, -1):
                    key = ctx & masks[k]
                    d = raw[k].get(key)
                    if d is None:
                        raw[k][key] = {b: 1}
                    else:
                        prev = d.get(b, 0)
                        d[b] = prev + 1
                        if prev > 0:
                            break
                ctx = ((ctx << 8) | b) & masks[MAX_ORDER]
                if n < MAX_ORDER:
                    n += 1

            toks = _tokenize_words(story)
            story_tokens_list.append(toks)
            word_counts.update(toks)
            # Detect proper names: capitalized words appearing mid-sentence (not "I")
            sent_start = True
            for tok in toks:
                if IS_LETTER[tok[0]]:
                    if not sent_start and (65 <= tok[0] <= 90) and len(tok) >= 2:
                        mid_cap_counts[tok] += 1
                    sent_start = False
                elif tok[0] in SENT_END_BYTES:
                    sent_start = True

        total0 = float(sum(u0))
        self.p0 = tuple(c / total0 for c in u0)

        # Compute exact Chen-Goodman per-order discounts BEFORE pruning
        self._byte_discounts = [(0.62, 0.78, 0.86)]
        self._raw_tables = [{} for _ in range(MAX_ORDER + 1)]
        for k in range(1, MAX_ORDER + 1):
            self._byte_discounts.append(_chen_goodman_discounts(raw[k].values()))
            min_c = MIN_COUNTS[k]
            if min_c <= 1:
                self._raw_tables[k] = raw[k]
            else:
                self._raw_tables[k] = {
                    ctx_key: counts
                    for ctx_key, counts in raw[k].items()
                    if sum(counts.values()) >= min_c
                }

        vocab = [w for w, c in word_counts.items() if c >= WORD_MIN_COUNT]
        vocab.sort(key=lambda w: -word_counts[w])
        self.vocab = vocab
        w2id = {w: i for i, w in enumerate(vocab)}
        is_word_id = [IS_LETTER[w[0]] for w in vocab]

        # Proper-name set: words that appear capitalized mid-sentence >= 5 times and rarely lowercase
        self._name_words = {
            w
            for w, mc in mid_cap_counts.items()
            if mc >= 5 and mc >= 0.5 * word_counts.get(w.lower(), 0)
        }

        w2_raw: dict[int, dict[int, int]] = {}
        w3_raw: dict[tuple[int, int], dict[int, int]] = {}
        w4_raw: dict[tuple[int, int, int], dict[int, int]] = {}
        wskip_raw: dict[int, dict[int, int]] = {}

        # Lowercase trigger tracking
        n_stories = len(story_tokens_list)
        lower_counts: Counter[bytes] = Counter()
        for w, c in word_counts.items():
            if IS_LETTER[w[0]]:
                lower_counts[w.lower()] += c
        top_lower = [w for w, _ in lower_counts.most_common(TRIGGER_MAX_VOCAB)]
        top_lower_set = set(top_lower)
        df_lower: Counter[bytes] = Counter()
        df_wid: Counter[int] = Counter()
        story_trigger_sets: list[tuple[list[bytes], list[int]]] = []

        name_words = self._name_words
        for toks in story_tokens_list:
            p1 = -1
            p2 = -1
            p3 = -1
            p1_is_name = False
            seen_low: set[bytes] = set()
            seen_wids: set[int] = set()
            for tok in toks:
                tid = w2id.get(tok, -1)
                if tid >= 0 and is_word_id[tid]:
                    lt = tok.lower()
                    if lt in top_lower_set:
                        seen_low.add(lt)
                    if tid < TRIGGER_MAX_VOCAB:
                        seen_wids.add(tid)
                    if p1 >= 0:
                        d2 = w2_raw.get(p1)
                        if d2 is None:
                            w2_raw[p1] = {tid: 1}
                        else:
                            d2[tid] = d2.get(tid, 0) + 1
                        if p2 >= 0:
                            k3 = (p2, p1)
                            d3 = w3_raw.get(k3)
                            if d3 is None:
                                w3_raw[k3] = {tid: 1}
                            else:
                                d3[tid] = d3.get(tid, 0) + 1
                            if p3 >= 0:
                                k4 = (p3, p2, p1)
                                d4 = w4_raw.get(k4)
                                if d4 is None:
                                    w4_raw[k4] = {tid: 1}
                                else:
                                    d4[tid] = d4.get(tid, 0) + 1
                    # Also populate shared NAME_SENTINEL context for all proper names!
                    if p1_is_name:
                        dn2 = w2_raw.get(NAME_SENTINEL)
                        if dn2 is None:
                            w2_raw[NAME_SENTINEL] = {tid: 1}
                        else:
                            dn2[tid] = dn2.get(tid, 0) + 1
                        if p2 >= 0:
                            kn3 = (p2, NAME_SENTINEL)
                            dn3 = w3_raw.get(kn3)
                            if dn3 is None:
                                w3_raw[kn3] = {tid: 1}
                            else:
                                dn3[tid] = dn3.get(tid, 0) + 1
                    if p2 >= 0:
                        ds = wskip_raw.get(p2)
                        if ds is None:
                            wskip_raw[p2] = {tid: 1}
                        else:
                            ds[tid] = ds.get(tid, 0) + 1
                p3 = p2
                p2 = p1
                p1 = tid
                p1_is_name = tok in name_words

            if seen_low and seen_wids:
                for lw in seen_low:
                    df_lower[lw] += 1
                for wid in seen_wids:
                    df_wid[wid] += 1
                story_trigger_sets.append((list(seen_low), list(seen_wids)))

        # Build lowercase-trigger -> target-wid PMI table
        max_df = int(0.75 * n_stories)
        elig_trig = {lw for lw, df in df_lower.items() if TRIGGER_MIN_DF <= df <= max_df}
        elig_targ = {wid for wid, df in df_wid.items() if TRIGGER_MIN_DF <= df <= max_df}
        cooc: dict[bytes, Counter[int]] = {lw: Counter() for lw in elig_trig}
        for lset, wset in story_trigger_sets:
            el = [lw for lw in lset if lw in elig_trig]
            ew = [wid for wid in wset if wid in elig_targ]
            for lw in el:
                ci = cooc[lw]
                for wid in ew:
                    ci[wid] += 1

        triggers: dict[bytes, list[tuple[int, float]]] = {}
        if n_stories > 0:
            for lw, cdict in cooc.items():
                dft = df_lower[lw]
                scored: list[tuple[int, float]] = []
                for wid in elig_targ:
                    if vocab[wid].lower() == lw:
                        continue
                    c_tw = cdict.get(wid, 0)
                    dfw = df_wid[wid]
                    if c_tw == 0 and (dft * dfw) < 15.0 * n_stories:
                        continue
                    pmi = math.log(((c_tw + 2.0) * n_stories) / ((dft + 4.0) * (dfw + 4.0)))
                    if abs(pmi) >= TRIGGER_MIN_ABS_PMI:
                        pmi_c = max(-1.6, min(2.6, pmi))
                        scored.append((wid, pmi_c))
                if scored:
                    scored.sort(key=lambda x: -abs(x[1]))
                    triggers[lw] = scored[:TRIGGER_TOP_K]
        self._triggers = triggers

        # Exact Chen-Goodman discounts for word tables
        self._word_discounts = {
            "w2": _chen_goodman_discounts(w2_raw.values()),
            "w3": _chen_goodman_discounts(w3_raw.values()),
            "w4": _chen_goodman_discounts(w4_raw.values()),
            "wskip": _chen_goodman_discounts(wskip_raw.values()),
        }

        # Kneser-Ney continuation counts for unigram backoff
        cont_counts: Counter[int] = Counter()
        for d2 in w2_raw.values():
            for wid in d2:
                cont_counts[wid] += 1
        cont_tot = float(sum(cont_counts.values())) or 1.0
        raw_tot = float(sum(word_counts[w] for w in vocab if IS_LETTER[w[0]])) or 1.0
        self._word_u = {}
        for i, w in enumerate(vocab):
            if is_word_id[i]:
                p_cont = cont_counts.get(i, 0) / cont_tot
                p_raw = word_counts[w] / raw_tot
                self._word_u[i] = 0.75 * p_cont + 0.25 * p_raw

        self._w2_raw = _prune_table(w2_raw, W2_MIN_TOTAL, W2_TOP_K)
        self._w3_raw = _prune_table(w3_raw, W3_MIN_TOTAL, W3_TOP_K)
        self._w4_raw = _prune_table(w4_raw, W4_MIN_TOTAL, W4_TOP_K)
        self._wskip_raw = _prune_table(wskip_raw, WSKIP_MIN_TOTAL, WSKIP_TOP_K)

        self._build_runtime_tables()
        self.reset()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "p0": self.p0,
            "raw": self._raw_tables,
            "byte_discounts": self._byte_discounts,
            "vocab": self.vocab,
            "word_u": self._word_u,
            "w2_raw": self._w2_raw,
            "w3_raw": self._w3_raw,
            "w4_raw": self._w4_raw,
            "wskip_raw": self._wskip_raw,
            "word_discounts": self._word_discounts,
            "triggers": self._triggers,
            "name_words": self._name_words,
        }
        raw = zlib.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level=6)
        path.write_bytes(raw)

    @classmethod
    def load(cls, path: Path) -> "HLLM":
        payload = pickle.loads(zlib.decompress(path.read_bytes()))
        model = cls()
        model.p0 = payload["p0"]
        model._raw_tables = payload["raw"]
        model._byte_discounts = payload["byte_discounts"]
        model.vocab = payload["vocab"]
        model._word_u = payload["word_u"]
        model._w2_raw = payload["w2_raw"]
        model._w3_raw = payload["w3_raw"]
        model._w4_raw = payload["w4_raw"]
        model._wskip_raw = payload["wskip_raw"]
        model._word_discounts = payload["word_discounts"]
        model._triggers = payload["triggers"]
        model._name_words = payload["name_words"]
        model._build_runtime_tables()
        model.reset()
        return model

    def reset(self) -> None:
        self._buf.clear()
        self._ctx = 0
        self._len = 0
        self._pos2.clear()
        for t in self._story_tables:
            t.clear()
        self._prev_w1 = -1
        self._prev_w2 = -1
        self._prev_w3 = -1
        self._prev_wb1 = b""
        self._prev_is_sent_start = True
        self._cur_word.clear()
        self._in_word = False
        self._story_word_counts.clear()
        self._story_word_total = 0.0
        self._story_recent_words.clear()
        self._story_w2.clear()
        self._story_names.clear()
        self._seen_triggers.clear()
        self._topic_log_boost.clear()
        self._active_cands = []
        self._active_backoff = 1.0
        self._cands_valid = False

    def _static_probs(self) -> tuple[array.array, int]:
        n = self._len
        ctx = self._ctx
        tables = self.tables
        top_k = 0
        top_key = 0
        for k in range(n, 0, -1):
            key = ctx & ((1 << (8 * k)) - 1)
            if key in tables[k]:
                top_k = k
                top_key = key
                break

        cache_key = (top_k, top_key)
        cached = self._static_cache.get(cache_key)
        if cached is not None:
            return cached, top_k

        probs = array.array("d", [0.0] * 256)
        weight = 1.0
        for k in range(top_k, 0, -1):
            entry = tables[k].get(ctx & ((1 << (8 * k)) - 1))
            if entry is not None:
                backoff, disc_counts = entry
                for b, p in disc_counts.items():
                    probs[b] += weight * p
                weight *= backoff
                if weight < 1e-7:
                    break

        if weight > 0.0:
            p0 = self.p0
            for i in range(256):
                probs[i] += weight * p0[i]

        if len(self._static_cache) < 300_000:
            self._static_cache[cache_key] = probs
        return probs, top_k

    def _init_word_cands(self) -> None:
        cands_map: dict[int, float] = {}
        weight = 1.0

        p1 = self._prev_w1
        p2 = self._prev_w2
        p3 = self._prev_w3
        prev_wb1 = self._prev_wb1
        is_name = (prev_wb1 in self._story_names) or (prev_wb1 in self._name_words)

        if p3 >= 0 and p2 >= 0 and p1 >= 0:
            e4 = self._w4.get((p3, p2, p1))
            if e4 is not None:
                bo4, disc4 = e4
                cands_map.update(disc4)
                weight *= bo4

        if p2 >= 0 and p1 >= 0 and weight > 1e-6:
            e3 = self._w3.get((p2, p1))
            if e3 is not None:
                bo3, disc3 = e3
                for wid, p in disc3.items():
                    cands_map[wid] = cands_map.get(wid, 0.0) + weight * p
                weight *= bo3

        # Shared <NAME> trigram backoff for rare or unseen character names!
        if is_name and p2 >= 0 and weight > 0.10:
            en3 = self._w3.get((p2, NAME_SENTINEL))
            if en3 is not None:
                bon3, discn3 = en3
                nw = weight * 0.45
                for wid, p in discn3.items():
                    cands_map[wid] = cands_map.get(wid, 0.0) + nw * p
                weight = weight * 0.55 + nw * bon3

        if p1 >= 0 and weight > 1e-6:
            e2 = self._w2.get(p1)
            if e2 is not None:
                bo2, disc2 = e2
                for wid, p in disc2.items():
                    cands_map[wid] = cands_map.get(wid, 0.0) + weight * p
                weight *= bo2

        # Shared <NAME> bigram backoff
        if is_name and weight > 0.08:
            en2 = self._w2.get(NAME_SENTINEL)
            if en2 is not None:
                bon2, discn2 = en2
                nw = weight * 0.55
                for wid, p in discn2.items():
                    cands_map[wid] = cands_map.get(wid, 0.0) + nw * p
                weight = weight * 0.45 + nw * bon2

        # Case-insensitive bigram backoff when prev word was capitalized (not a name)
        if not is_name and weight > 0.15 and prev_wb1 and (65 <= prev_wb1[0] <= 90):
            low_id = self._lower_w2id.get(prev_wb1.lower(), -1)
            if low_id >= 0 and low_id != p1:
                e2l = self._w2.get(low_id)
                if e2l is not None:
                    bol, discl = e2l
                    lw = weight * 0.40
                    for wid, p in discl.items():
                        cands_map[wid] = cands_map.get(wid, 0.0) + lw * p
                    weight = weight * 0.60 + lw * bol

        # Skip-1 bigram P(w | w_{-2}) blends into remaining backoff mass
        if p2 >= 0 and weight > 1e-5:
            eskip = self._wskip.get(p2)
            if eskip is not None:
                bos, discs = eskip
                sw = weight * 0.35
                for wid, p in discs.items():
                    cands_map[wid] = cands_map.get(wid, 0.0) + sw * p
                weight = weight * 0.65 + sw * bos

        # Apply Story-Level PMI Topic/Pronoun Trigger Modulation + Unigram Injection!
        if self._topic_log_boost:
            tboost = self._topic_log_boost
            word_u = self._word_u
            total_mass = weight
            for wid, p in cands_map.items():
                lb = tboost.get(wid)
                if lb is not None:
                    np = p * math.exp(lb)
                    cands_map[wid] = np
                    total_mass += np
                else:
                    total_mass += p
            # Inject strongly boosted topic words from unigram backoff mass
            if weight > 0.01:
                for wid, lb in tboost.items():
                    if lb > 0.45 and wid not in cands_map:
                        up = word_u.get(wid)
                        if up is not None:
                            delta = weight * up * (math.exp(lb) - 1.0)
                            if delta > 1e-5:
                                cands_map[wid] = delta
                                total_mass += delta
            if total_mass > 0.0:
                inv_tm = 1.0 / total_mass
                for wid in cands_map:
                    cands_map[wid] *= inv_tm
                weight *= inv_tm

        vocab = self.vocab
        byte_cands: dict[bytes, float] = {vocab[wid]: p for wid, p in cands_map.items()}

        # Within-story word bigram cache P_story(w | prev_wb1)
        if prev_wb1:
            sw2 = self._story_w2.get(prev_wb1)
            if sw2 is not None:
                tot2 = sum(sw2.values())
                lam_sw2 = min(0.32, 0.14 * tot2 / (tot2 + 1.5))
                rem = 1.0 - lam_sw2
                for wb in byte_cands:
                    byte_cands[wb] *= rem
                weight *= rem
                inv_t2 = lam_sw2 / tot2
                for wb, cnt in sw2.items():
                    byte_cands[wb] = byte_cands.get(wb, 0.0) + cnt * inv_t2

        # Within-story word unigram cache (with recency boost + OOV character names!)
        if self._story_word_total >= 2.0:
            lam_wc = min(0.21, 0.035 + 0.0016 * self._story_word_total)
            rem = 1.0 - lam_wc
            for wb in byte_cands:
                byte_cands[wb] *= rem
            weight *= rem
            # 70% full-story frequency + 30% recent-window (last 32 words)
            rec = self._story_recent_words
            n_rec = len(rec)
            if n_rec >= 4:
                inv_st = (0.70 * lam_wc) / self._story_word_total
                for wb, cnt in self._story_word_counts.items():
                    byte_cands[wb] = byte_cands.get(wb, 0.0) + cnt * inv_st
                inv_rc = (0.30 * lam_wc) / n_rec
                for wb in rec:
                    byte_cands[wb] = byte_cands.get(wb, 0.0) + inv_rc
            else:
                inv_st = lam_wc / self._story_word_total
                for wb, cnt in self._story_word_counts.items():
                    byte_cands[wb] = byte_cands.get(wb, 0.0) + cnt * inv_st

        self._active_cands = list(byte_cands.items())
        self._active_backoff = weight
        self._cands_valid = True

    def _word_byte_probs(self) -> tuple[dict[int, float], float] | None:
        if not self._cands_valid:
            self._init_word_cands()

        pref = bytes(self._cur_word)
        plen = len(pref)

        next_mass: dict[int, float] = {}
        end_mass = 0.0
        total_cand_mass = 0.0
        for wb, p in self._active_cands:
            wlen = len(wb)
            if wlen == plen:
                end_mass += p
                total_cand_mass += p
            elif wlen > plen:
                nb = wb[plen]
                next_mass[nb] = next_mass.get(nb, 0.0) + p
                total_cand_mass += p

        bo = self._active_backoff
        if bo > 1e-7:
            u_next = self._u_prefix_next.get(pref)
            if u_next is not None:
                for nb, up in u_next.items():
                    val = bo * up
                    if nb == -1:
                        end_mass += val
                    else:
                        next_mass[nb] = next_mass.get(nb, 0.0) + val
                    total_cand_mass += val

        if total_cand_mass < 1e-9:
            return None

        inv_tot = 1.0 / total_cand_mass
        for nb in next_mass:
            next_mass[nb] *= inv_tot
        return next_mass, end_mass * inv_tot

    def predict(self) -> Sequence[float]:
        static_p, top_k = self._static_probs()
        buf = self._buf
        blen = len(buf)
        out = array.array("d", static_p)

        # --- Expert 2: Word-level Trie N-gram + PMI Topic Triggers + Story Word Cache ---
        if self._in_word or blen == 0 or not IS_LETTER[buf[-1]]:
            w_res = self._word_byte_probs()
            if w_res is not None:
                next_letters, end_prob = w_res
                static_let_mass = 0.0
                for b in LETTER_BYTES:
                    static_let_mass += static_p[b]
                static_nonlet_mass = 1.0 - static_let_mass

                if self._in_word:
                    w_log = 0.25 if top_k >= 10 else (0.34 if top_k >= 6 else 0.42)
                    s_log = 1.0 - w_log
                    if static_nonlet_mass > 1e-9 and end_prob > 1e-12:
                        nonlet_factor = (end_prob / static_nonlet_mass) ** w_log
                    else:
                        nonlet_factor = 0.01 ** w_log
                    for i in range(256):
                        out[i] = static_p[i] * nonlet_factor
                    z = static_nonlet_mass * nonlet_factor
                    for b in LETTER_BYTES:
                        sp = static_p[b]
                        wp = next_letters.get(b, 0.0) * 0.995 + sp * 0.005
                        val = (sp ** s_log) * (wp ** w_log) if (sp > 0.0 and wp > 0.0) else sp * 0.5
                        out[b] = val
                        z += val
                    if z > 0.0:
                        inv_z = 1.0 / z
                        for i in range(256):
                            out[i] *= inv_z
                elif static_let_mass > 0.05:
                    w_log = 0.32 if top_k >= 10 else (0.45 if top_k >= 6 else 0.55)
                    s_log = 1.0 - w_log
                    inv_slm = 1.0 / static_let_mass
                    z = static_nonlet_mass
                    for b in LETTER_BYTES:
                        sp = static_p[b]
                        wp = (next_letters.get(b, 0.0) * 0.99 + sp * inv_slm * 0.01) * static_let_mass
                        val = (sp ** s_log) * (wp ** w_log) if (sp > 0.0 and wp > 0.0) else sp * 0.5
                        out[b] = val
                        z += val
                    if z > 0.0:
                        inv_z = 1.0 / z
                        for i in range(256):
                            out[i] *= inv_z

        if blen < 3:
            return out

        # --- Expert 3A: Within-story online Byte PPM-D ---
        story_updates: dict[int, float] = {}
        story_mass = 0.0
        s_weight = 1.0
        ctx = self._ctx
        s_limit = blen if blen < STORY_PPM_MAX_ORDER else STORY_PPM_MAX_ORDER
        for k in range(s_limit, 0, -1):
            counts = self._story_tables[k].get(ctx & ((1 << (8 * k)) - 1))
            if counts is not None:
                tot = sum(counts.values())
                u = len(counts)
                inv_tot = 1.0 / tot
                for b, c in counts.items():
                    add = s_weight * (c - STORY_PPM_D) * inv_tot
                    if add > 0.0:
                        story_updates[b] = story_updates.get(b, 0.0) + add
                        story_mass += add
                s_weight *= (STORY_PPM_D * u) * inv_tot
                if s_weight < 1e-4:
                    break

        if story_mass > 0.0:
            lam_story = min(0.20, 0.04 + 0.00022 * blen)
            rem = 1.0 - lam_story * story_mass
            for i in range(256):
                out[i] *= rem
            for b, p in story_updates.items():
                out[b] += lam_story * p

        # --- Expert 3B: Within-story longest suffix match predictor ---
        match_byte = -1
        best_len = 0
        gram2 = (buf[-2] << 8) | buf[-1]
        positions = self._pos2.get(gram2)
        if positions:
            for pos in reversed(positions[-24:]):
                if pos >= blen:
                    continue
                mlen = 2
                max_m = pos if pos < 32 else 32
                while mlen < max_m and buf[pos - 1 - mlen] == buf[blen - 1 - mlen]:
                    mlen += 1
                if mlen > best_len:
                    best_len = mlen
                    match_byte = buf[pos]
                    if best_len >= 16:
                        break

        if best_len >= 3 and match_byte >= 0:
            lam_match = min(0.65, 0.06 * (best_len - 2) ** 1.35)
            rem = 1.0 - lam_match
            for i in range(256):
                out[i] *= rem
            out[match_byte] += lam_match

        return out

    def update(self, byte: int) -> None:
        buf = self._buf
        blen = len(buf)
        ctx = self._ctx

        s_limit = blen if blen < STORY_PPM_MAX_ORDER else STORY_PPM_MAX_ORDER
        for k in range(s_limit, 0, -1):
            key = ctx & ((1 << (8 * k)) - 1)
            d = self._story_tables[k].get(key)
            if d is None:
                self._story_tables[k][key] = {byte: 1}
            else:
                prev = d.get(byte, 0)
                d[byte] = prev + 1
                if prev > 0:
                    break

        if blen >= 2:
            gram2 = (buf[-2] << 8) | buf[-1]
            lst = self._pos2.get(gram2)
            if lst is None:
                self._pos2[gram2] = [blen]
            else:
                lst.append(blen)

        if IS_LETTER[byte]:
            if not self._in_word:
                if not self._cands_valid:
                    self._init_word_cands()
                self._in_word = True
                self._cur_word.clear()
            pos = len(self._cur_word)
            self._cur_word.append(byte)
            if self._active_cands:
                self._active_cands = [
                    (wb, p) for wb, p in self._active_cands if len(wb) > pos and wb[pos] == byte
                ]
        else:
            if self._in_word:
                finished = bytes(self._cur_word)
                wid = self._w2id.get(finished, -1)
                # Detect mid-sentence capitalized proper name online
                if (
                    not self._prev_is_sent_start
                    and (65 <= finished[0] <= 90)
                    and len(finished) >= 2
                ) or self._prev_wb1 in (b"named", b"called"):
                    self._story_names.add(finished)

                if self._prev_wb1:
                    d2 = self._story_w2.get(self._prev_wb1)
                    if d2 is None:
                        self._story_w2[self._prev_wb1] = {finished: 1}
                    else:
                        d2[finished] = d2.get(finished, 0) + 1
                self._story_word_counts[finished] = self._story_word_counts.get(finished, 0.0) + 1.0
                self._story_word_total += 1.0
                self._story_recent_words.append(finished)
                if len(self._story_recent_words) > 32:
                    self._story_recent_words.pop(0)

                low_f = finished.lower()
                if low_f not in self._seen_triggers:
                    tlist = self._triggers.get(low_f)
                    if tlist is not None:
                        self._seen_triggers.add(low_f)
                        tb = self._topic_log_boost
                        for target_w, pmi in tlist:
                            nv = tb.get(target_w, 0.0) + TRIGGER_STEP_SCALE * pmi
                            if nv < TRIGGER_BOOST_MIN:
                                nv = TRIGGER_BOOST_MIN
                            elif nv > TRIGGER_BOOST_MAX:
                                nv = TRIGGER_BOOST_MAX
                            tb[target_w] = nv
                self._prev_w3 = self._prev_w2
                self._prev_w2 = self._prev_w1
                self._prev_w1 = wid
                self._prev_wb1 = finished
                self._prev_is_sent_start = False
                self._cur_word.clear()
                self._in_word = False
            if byte != SPACE_BYTE:
                pb = bytes((byte,))
                pid = self._w2id.get(pb, -1)
                self._prev_w3 = self._prev_w2
                self._prev_w2 = self._prev_w1
                self._prev_w1 = pid
                self._prev_wb1 = pb
                if byte in SENT_END_BYTES:
                    self._prev_is_sent_start = True
            self._cands_valid = False

        buf.append(byte)
        self._ctx = ((ctx << 8) | byte) & ((1 << (8 * MAX_ORDER)) - 1)
        if self._len < MAX_ORDER:
            self._len += 1
