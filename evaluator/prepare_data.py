"""Prepare immutable enwik8 byte splits (90M train / 5M val / 5M sealed test) and manifest."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "enwik8"

TRAIN_END = 90_000_000
VAL_END = 95_000_000
TOTAL_BYTES = 100_000_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Missing {RAW_PATH}. Download enwik8 first.")
    raw = RAW_PATH.read_bytes()
    assert len(raw) == TOTAL_BYTES, f"Expected {TOTAL_BYTES} bytes, got {len(raw)}"

    splits = {
        "train": (0, TRAIN_END, DATA_DIR / "enwik8_train.bin"),
        "val": (TRAIN_END, VAL_END, DATA_DIR / "enwik8_val.bin"),
        "test": (VAL_END, TOTAL_BYTES, DATA_DIR / "enwik8_test.bin"),
    }

    manifest = {
        "benchmark": "enwik8",
        "vocab_size": 256,
        "representation": "raw_utf8_bytes",
        "raw_sha256": sha256_file(RAW_PATH),
        "raw_bytes": TOTAL_BYTES,
        "splits": {},
    }

    for name, (start, end, out_path) in splits.items():
        if not out_path.exists():
            out_path.write_bytes(raw[start:end])
        manifest["splits"][name] = {
            "path": str(out_path.relative_to(ROOT)),
            "start_byte": start,
            "end_byte": end,
            "num_bytes": end - start,
            "sha256": sha256_file(out_path),
            "sealed": name == "test",
        }

    manifest_path = DATA_DIR / "splits_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
