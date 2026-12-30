# AGENTS.md — Guide for Coding Agents Contributing to HL-LM

If you are a coding agent (Codex, Claude Code, Antigravity, Gemini, etc.) iterating on **HL-LM**, follow this contract strictly:

## Goal

Lower **`val_bpb`** (validation bits per UTF-8 byte, lower is better) on `hl-lm-v0.1` by improving `hl_lm/model.py` (and optional helper modules inside `hl_lm/`).

## Commands

```bash
# 1. Prepare canonical dataset (once, ~21.4 MB download, SHA-256 verified)
python3 scripts/prepare_data.py

# 2. Fast compliance, causality, offline & reset-invariance tests (< 1s)
python3 -m unittest discover -s tests -v

# 3. Official benchmark evaluation
python3 scripts/eval.py --save-record records/NNN_your_idea.json
```

## Non-Negotiable Constraints (see `RULES.md`)

1. **Zero Neural Networks**: No MLP/RNN/LSTM/CNN/Transformer/SSM, no backpropagation, no pretrained weights/embeddings, no external APIs, no `torch`/`jax`/`tensorflow`/`transformers`/`onnxruntime`.
2. **Permissive Non-Neural Methods Allowed**: Statistical N-grams, Kneser-Ney, PPM, suffix trees/automata, context mixing, grammar/MDL compression, program synthesis, symbolic rules, decision trees/GBDT, linear/ridge/logistic models, kernel methods, SVD/PCA/spectral features, retrieval, and within-story dynamic caches (must reset cleanly on `reset()`).
3. **Train ONLY on `data/train.txt`**: Never read `data/val.txt` during training, never hardcode phrases from `val.txt`, and never mutate trained weights during `update()`.
4. **Do NOT edit immutable harness files**: Leave `scripts/prepare_data.py`, `scripts/eval.py`, `hl_lm/interface.py`, `tests/test_rules.py`, and `tests/test_evaluator.py` untouched.
5. **Merge bar**: Improve `val_bpb` by at least `0.005` over `main` (or match/beat `val_bpb` with ≥ 20% smaller artifact or ≥ 2× faster eval), without Franken-ensembling unrelated past models.
