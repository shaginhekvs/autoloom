"""
Prepare a deterministic, non-overlapping TinyStories byte split from
reference/tinytransformer/data/train.zip for secondary cross-domain transfer confirmation.
Splits:
  - train: first 80,000,000 bytes
  - val:   next   4,000,000 bytes
  - test:  next   4,000,000 bytes (sealed transfer check)
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "reference" / "tinytransformer" / "data" / "train.zip"
OUT_DIR = ROOT / "data" / "tinystories"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        raw = zf.read("train.txt")
    assert len(raw) >= 88_000_000, f"Unexpected size: {len(raw)}"

    splits = {
        "train": (0, 80_000_000),
        "val": (80_000_000, 84_000_000),
        "test": (84_000_000, 88_000_000),
    }
    manifest = {
        "benchmark": "tinystories_local_transfer",
        "source": "reference/tinytransformer/data/train.zip:train.txt",
        "raw_bytes": len(raw),
        "splits": {},
    }
    for name, (s, e) in splits.items():
        chunk = raw[s:e]
        p = OUT_DIR / f"ts_{name}.bin"
        p.write_bytes(chunk)
        manifest["splits"][name] = {
            "path": str(p.relative_to(ROOT)),
            "start_byte": s,
            "end_byte": e,
            "num_bytes": len(chunk),
            "sha256": sha256_bytes(chunk),
            "sealed": name == "test",
        }
    (OUT_DIR / "splits_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
