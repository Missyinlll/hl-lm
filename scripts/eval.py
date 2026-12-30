"""Canonical immutable evaluator for HL-LM v0.1.

Do NOT modify this file in model PRs.
Runs:
  1. Static AST & runtime import audit (Zero Neural Networks / Zero LLM APIs).
  2. Block common Python socket calls during train & eval.
  3. Train -> Save -> Reload roundtrip verification + artifact/code size accounting.
  4. Sampled per-story order-invariance checks before scoring a fresh load.
  5. Strict causal byte-by-byte evaluation (`val_bpb`, lower is better).
  6. Fixed-prompt sample generations.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import math
import platform
import random
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RECORD_SEP = "\n<|endoftext|>\n"
BENCHMARK = "hl-lm-v0.1"
DEFAULT_MODEL = "hl_lm.model:HLLM"
# Pin the two canonical UTF-8/LF files independently of the writable local manifest.
CANONICAL_SPLITS = {
    "train": (25_000, "7bc61aec2c77609cce89c5c50b246f433f0f98ac8457aa0e929b3d7f49c9c1b3"),
    "val": (1_000, "d7998c8fdf77d5e9c56ccc1245bc11be2761db70ac3b5c80c546227340c8df0e"),
}

# Forbidden neural-network, deep-learning, pretrained-model, and LLM-API packages.
FORBIDDEN_MODULES = frozenset(
    {
        "torch",
        "torchvision",
        "torchaudio",
        "tensorflow",
        "keras",
        "jax",
        "flax",
        "optax",
        "equinox",
        "haiku",
        "mxnet",
        "mlx",
        "paddle",
        "mindspore",
        "tinygrad",
        "onnx",
        "onnxruntime",
        "openvino",
        "tensorrt",
        "transformers",
        "diffusers",
        "timm",
        "sentence_transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "huggingface_hub",
        "datasets",
        "llama_cpp",
        "vllm",
        "sglang",
        "ctransformers",
        "ollama",
        "openai",
        "anthropic",
        "google.genai",
        "google.generativeai",
        "litellm",
        "cohere",
        "mistralai",
        "groq",
        "together",
        "replicate",
        "boto3",
        "langchain",
    }
)

SAMPLE_PROMPTS = [
    "Once upon a time, there was a little girl named Lily who ",
    "One day, a small dog found a shiny red ball in the park. ",
    'Tom looked at his mom and asked, "Can we ',
]


def _root_pkg(name: str) -> str:
    return name.split(".")[0]


def audit_source_tree(pkg_dir: Path) -> list[str]:
    """Static AST check across all Python files under `hl_lm/` for forbidden imports."""
    violations: list[str] = []
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in FORBIDDEN_MODULES or _root_pkg(alias.name) in FORBIDDEN_MODULES:
                        violations.append(f"{py_file.relative_to(ROOT)}:{node.lineno}: import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module in FORBIDDEN_MODULES or _root_pkg(node.module) in FORBIDDEN_MODULES)
            ):
                violations.append(f"{py_file.relative_to(ROOT)}:{node.lineno}: from {node.module} import ...")
    return violations


def audit_loaded_modules() -> list[str]:
    """Verify no forbidden module was dynamically imported at runtime."""
    bad = []
    for name in sorted(sys.modules):
        if name in FORBIDDEN_MODULES or _root_pkg(name) in FORBIDDEN_MODULES:
            bad.append(name)
    return bad


@contextmanager
def block_network():
    """Catch accidental use of Python sockets. This is not a process sandbox."""
    orig_socket = socket.socket
    orig_create = socket.create_connection

    def _denied(*args, **kwargs):
        raise RuntimeError("Network access is forbidden during HL-LM training and evaluation.")

    socket.socket = _denied  # type: ignore[assignment]
    socket.create_connection = _denied  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = orig_socket  # type: ignore[assignment]
        socket.create_connection = orig_create  # type: ignore[assignment]


def _read_split(path: Path) -> tuple[list[bytes], str]:
    raw = path.read_text(encoding="utf-8").encode("utf-8")
    stories = [s for s in raw.split(RECORD_SEP.encode("utf-8")) if s]
    return stories, hashlib.sha256(raw).hexdigest()


def load_stories(path: Path) -> list[bytes]:
    return _read_split(path)[0]


def dir_or_file_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def code_size_bytes(pkg_dir: Path) -> int:
    return sum(
        p.stat().st_size
        for p in pkg_dir.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py", ".c", ".cc", ".cpp", ".h", ".rs", ".pyx"}
    )


def validate_probs_and_nll(probs, target_byte: int) -> float:
    """Strictly validate a 256-entry probability vector and return -log2(probs[target_byte])."""
    if len(probs) != 256:
        raise ValueError(f"predict() must return length 256, got {len(probs)}")

    # Fast validation path when numpy is available and probs is a numpy ndarray.
    if hasattr(probs, "dtype") and hasattr(probs, "sum") and hasattr(probs, "min"):
        p_min = float(probs.min())
        p_sum = float(probs.sum())
        if not math.isfinite(p_min) or not math.isfinite(p_sum) or p_min < 0.0:
            raise ValueError(f"Invalid probabilities: min={p_min}, sum={p_sum}")
        if abs(p_sum - 1.0) > 1e-4:
            raise ValueError(f"Probabilities must sum to 1.0 (±1e-4), got {p_sum:.6f}")
        p_target = float(probs[target_byte])
    else:
        p_sum = float(sum(probs))
        if not math.isfinite(p_sum) or abs(p_sum - 1.0) > 1e-4:
            raise ValueError(f"Probabilities must be finite and sum to 1.0 (±1e-4), got {p_sum!r}")
        p_min = float(min(probs))
        if p_min < 0.0:
            raise ValueError(f"Invalid negative probability entry: min={p_min!r}")
        p_target = float(probs[target_byte])

    if p_target <= 0.0:
        raise ValueError(
            f"Zero probability assigned to observed byte {target_byte}; "
            "models must assign strictly positive probability mass (infinite bits)."
        )
    return -math.log2(p_target)


def evaluate_stories(model, stories: list[bytes]) -> tuple[float, int]:
    """Evaluate causal bits-per-byte across stories, resetting state before each story."""
    total_bits = 0.0
    total_bytes = 0
    for story in stories:
        model.reset()
        for b in story:
            probs = model.predict()
            total_bits += validate_probs_and_nll(probs, b)
            model.update(b)
        total_bytes += len(story)
    return total_bits, total_bytes


def verify_order_invariance(model, stories: list[bytes], *, reference_model=None) -> None:
    """Compare individual losses across orders, optionally against the trained model."""
    indices = random.Random(42).sample(range(len(stories)), min(8, len(stories)))
    reference = model if reference_model is None else reference_model
    expected = {i: evaluate_stories(reference, [stories[i]])[0] for i in indices}
    for i in reversed(indices):
        actual, _ = evaluate_stories(model, [stories[i]])
        if abs(expected[i] - actual) > 1e-6:
            raise RuntimeError(
                f"Order-invariance check failed for story {i}: "
                f"{expected[i]:.6f} vs {actual:.6f} bits. Check reset() and save/load."
            )


def generate_sample(model, prompt: str, max_bytes: int = 200, temperature: float = 0.8, seed: int = 42) -> str:
    """Generate a UTF-8 continuation using only reset() / predict() / update()."""
    rng = random.Random(seed)
    model.reset()
    raw = bytearray(prompt.encode("utf-8"))
    for b in raw:
        model.update(b)

    for _ in range(max_bytes):
        probs = model.predict()
        if temperature <= 0.0:
            nxt = max(range(256), key=lambda i: probs[i])
        else:
            # Temperature scaling in log space
            logits = [math.log(max(float(p), 1e-30)) / temperature for p in probs]
            m = max(logits)
            weights = [math.exp(x - m) for x in logits]
            tot = sum(weights)
            r = rng.random() * tot
            acc = 0.0
            nxt = 255
            for i, w in enumerate(weights):
                acc += w
                if acc >= r:
                    nxt = i
                    break
        raw.append(nxt)
        model.update(nxt)
    return raw.decode("utf-8", errors="replace")


def run_eval(
    data_dir: Path,
    model_cls_path: str = DEFAULT_MODEL,
    max_train_stories: int | None = None,
    max_val_stories: int | None = None,
    save_record: Path | None = None,
    skip_samples: bool = False,
) -> dict:
    # 1. Static source audit before importing anything from hl_lm
    violations = audit_source_tree(ROOT / "hl_lm")
    if violations:
        raise RuntimeError("Forbidden imports detected in hl_lm/:\n  " + "\n  ".join(violations))

    train_path = data_dir / "train.txt"
    val_path = data_dir / "val.txt"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing data files in {data_dir}. Run `python3 scripts/prepare_data.py` first."
        )

    train_stories, train_hash = _read_split(train_path)
    val_stories, val_hash = _read_split(val_path)
    debug_reasons = []
    if model_cls_path != DEFAULT_MODEL:
        debug_reasons.append("custom model")
    if max_train_stories is not None or max_val_stories is not None:
        debug_reasons.append("story limits")
    for name, stories, digest in (
        ("train", train_stories, train_hash),
        ("val", val_stories, val_hash),
    ):
        if (len(stories), digest) != CANONICAL_SPLITS[name]:
            debug_reasons.append(f"noncanonical {name} split (story count or SHA-256)")
    if save_record is not None and debug_reasons:
        raise ValueError("Cannot save a leaderboard record: " + ", ".join(debug_reasons))
    if any(n is not None and n < 1 for n in (max_train_stories, max_val_stories)):
        raise ValueError("Story limits must be positive.")
    if max_train_stories is not None:
        train_stories = train_stories[:max_train_stories]
    if max_val_stories is not None:
        val_stories = val_stories[:max_val_stories]
    if not train_stories or not val_stories:
        raise ValueError("Training and validation splits must both contain stories.")
    train_count, train_bytes = len(train_stories), sum(map(len, train_stories))

    mod_name, cls_name = model_cls_path.split(":")
    with block_network(), tempfile.TemporaryDirectory(prefix="hl_lm_artifact_") as tmpdir:
        mod = importlib.import_module(mod_name)
        model_cls = getattr(mod, cls_name)

        loaded_bad = audit_loaded_modules()
        if loaded_bad:
            raise RuntimeError(f"Forbidden modules loaded at runtime: {loaded_bad}")

        # 2. Train
        model = model_cls()
        t0 = time.perf_counter()
        model.train(train_stories)
        train_sec = time.perf_counter() - t0

        # 3. Save & reload roundtrip (also measures true serialized artifact size)
        artifact_path = Path(tmpdir) / "model.bin"
        model.save(artifact_path)
        artifact_bytes = dir_or_file_size(artifact_path)

        # 4. Order-invariance anti-leakage check
        probe = model_cls.load(artifact_path)
        verify_order_invariance(probe, val_stories, reference_model=model)
        del model, probe

        # 5. Keep probe state and its warmed caches out of the timed evaluation.
        reloaded = model_cls.load(artifact_path)
        t1 = time.perf_counter()
        total_bits, total_bytes = evaluate_stories(reloaded, val_stories)
        eval_sec = time.perf_counter() - t1

        # Final runtime module audit
        loaded_bad = audit_loaded_modules()
        if loaded_bad:
            raise RuntimeError(f"Forbidden modules loaded during execution: {loaded_bad}")

        samples = (
            []
            if skip_samples
            else [
                {
                    "prompt": p,
                    "output": generate_sample(reloaded, p, max_bytes=180, temperature=0.8, seed=42 + idx),
                }
                for idx, p in enumerate(SAMPLE_PROMPTS)
            ]
        )

    val_bpb = total_bits / total_bytes
    result = {
        "benchmark": f"{BENCHMARK}-debug" if debug_reasons else BENCHMARK,
        "train_sha256": train_hash,
        "val_sha256": val_hash,
        "model": model_cls_path,
        "val_bpb": round(val_bpb, 6),
        "val_total_bits": round(total_bits, 2),
        "val_stories": len(val_stories),
        "val_bytes": total_bytes,
        "train_stories": train_count,
        "train_bytes": train_bytes,
        "train_seconds": round(train_sec, 3),
        "eval_seconds": round(eval_sec, 3),
        "eval_bytes_per_sec": round(total_bytes / max(eval_sec, 1e-9), 1),
        "artifact_bytes": artifact_bytes,
        "code_bytes": code_size_bytes(ROOT / "hl_lm"),
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
        "samples": samples,
    }

    if debug_reasons:
        result["debug_reasons"] = debug_reasons

    if save_record is not None:
        save_record.parent.mkdir(parents=True, exist_ok=True)
        save_record.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate an HL-LM model on val_bpb.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="module:Class path")
    parser.add_argument("--max-train-stories", type=int, default=None)
    parser.add_argument("--max-val-stories", type=int, default=None)
    parser.add_argument("--save-record", type=Path, help="Save a full canonical run with the default model")
    parser.add_argument("--skip-samples", action="store_true")
    args = parser.parse_args()

    res = run_eval(
        data_dir=args.data_dir,
        model_cls_path=args.model,
        max_train_stories=args.max_train_stories,
        max_val_stories=args.max_val_stories,
        save_record=args.save_record,
        skip_samples=args.skip_samples,
    )
    summary = {k: v for k, v in res.items() if k != "samples"}
    print(json.dumps(summary, indent=2))
    if res["samples"]:
        print("\n=== Sample Generations (temp=0.8) ===")
        for s in res["samples"]:
            print(f"\n> {s['output']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
