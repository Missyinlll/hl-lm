"""Train (or load) the current HL-LM model and generate text from a prompt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hl_lm.model import HLLM
from scripts.eval import generate_sample, load_stories


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate text with the current HL-LM model.")
    parser.add_argument("--prompt", default="Once upon a time, there was a little girl named Lily who ")
    parser.add_argument("--max-bytes", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.bin")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    if args.artifact.exists() and not args.retrain:
        model = HLLM.load(args.artifact)
    else:
        train_path = args.data_dir / "train.txt"
        if not train_path.exists():
            raise FileNotFoundError("Missing data/train.txt. Run `python3 scripts/prepare_data.py` first.")
        stories = load_stories(train_path)
        model = HLLM()
        print(f"Training {HLLM.__name__} on {len(stories)} stories...")
        model.train(stories)
        model.save(args.artifact)
        print(f"Saved artifact to {args.artifact} ({args.artifact.stat().st_size:,} bytes)")

    text = generate_sample(
        model,
        prompt=args.prompt,
        max_bytes=args.max_bytes,
        temperature=args.temperature,
        seed=args.seed,
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
