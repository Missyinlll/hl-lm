"""Download and prepare the canonical HL-LM v0.1 benchmark split (TinyStoriesV2-GPT4)."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

SOURCE_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStoriesV2-GPT4-valid.txt"
)
SOURCE_FILENAME = "TinyStoriesV2-GPT4-valid.txt"
SOURCE_SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"

TRAIN_STORIES = 25_000
VAL_STORIES = 1_000
EOT_DELIMITER = "<|endoftext|>"
RECORD_SEP = "\n<|endoftext|>\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_source(raw_path: Path) -> None:
    if raw_path.exists():
        digest = sha256_file(raw_path)
        if digest == SOURCE_SHA256:
            print(f"[ok] Using verified raw source: {raw_path}")
            return
        print(f"[warn] Checksum mismatch on {raw_path} ({digest}), re-downloading...")
        raw_path.unlink()

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] Fetching {SOURCE_URL} ...")
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "hl-lm-prepare/0.1"})
    tmp_path = raw_path.with_suffix(".tmp")
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp_path.replace(raw_path)

    digest = sha256_file(raw_path)
    if digest != SOURCE_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for {raw_path}: expected {SOURCE_SHA256}, got {digest}"
        )
    print(f"[ok] Verified SHA-256: {digest}")


def prepare(data_dir: Path) -> dict:
    raw_path = data_dir / SOURCE_FILENAME
    download_source(raw_path)

    text = raw_path.read_text(encoding="utf-8")
    parts = text.split(EOT_DELIMITER)

    # Drop the first and last fragments so every story is a clean, untruncated document.
    seen: set[str] = set()
    stories: list[str] = []
    for part in parts[1:-1]:
        s = part.strip()
        if s and s not in seen:
            seen.add(s)
            stories.append(s)

    needed = TRAIN_STORIES + VAL_STORIES
    if len(stories) < needed:
        raise RuntimeError(f"Expected at least {needed} unique stories, found {len(stories)}")

    train = stories[:TRAIN_STORIES]
    val = stories[TRAIN_STORIES : TRAIN_STORIES + VAL_STORIES]

    train_path = data_dir / "train.txt"
    val_path = data_dir / "val.txt"
    train_path.write_text(RECORD_SEP.join(train), encoding="utf-8")
    val_path.write_text(RECORD_SEP.join(val), encoding="utf-8")

    meta = {
        "benchmark": "hl-lm-v0.1",
        "source_url": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "train_stories": len(train),
        "train_utf8_bytes": sum(len(s.encode("utf-8")) for s in train),
        "train_sha256": sha256_file(train_path),
        "val_stories": len(val),
        "val_utf8_bytes": sum(len(s.encode("utf-8")) for s in val),
        "val_sha256": sha256_file(val_path),
    }
    meta_path = data_dir / "manifest.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data"
    prepare(data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
