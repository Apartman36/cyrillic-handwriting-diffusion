#!/usr/bin/env python3
"""Download and verify the pretrained Russian handwriting diffusion checkpoint (v9pre_fp16.pt)."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

UPSTREAM_COMMIT = "3f65c0fee358b5de313aa45f8b78e82db853d7d4"
UPSTREAM_URL = (
    "https://raw.githubusercontent.com/Levos06/handwriting-diffusion/"
    f"{UPSTREAM_COMMIT}/checkpoints/v9pre_fp16.pt"
)
EXPECTED_SHA256 = "b0ff47b0d0b0d2aff75e9c9a2c85fd7a8205f18cec6ee74f85462318afa4d487"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_weights(out_path: Path, force: bool = False) -> Path:
    if out_path.exists() and not force:
        actual = sha256_file(out_path)
        if actual == EXPECTED_SHA256:
            print(f"Already present and verified: {out_path}")
            return out_path
        print(f"Existing file checksum mismatch ({actual}); re-downloading...", file=sys.stderr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    print(f"Downloading {UPSTREAM_URL} -> {out_path}")
    with urllib.request.urlopen(UPSTREAM_URL, timeout=120) as response, tmp_path.open("wb") as dst:
        while chunk := response.read(1 << 20):
            dst.write(chunk)

    actual = sha256_file(tmp_path)
    if actual != EXPECTED_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {out_path.name}: expected {EXPECTED_SHA256}, got {actual}"
        )

    tmp_path.replace(out_path)
    print(f"Verified SHA-256: {actual}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/v9pre_fp16.pt"),
        help="Destination path for v9pre_fp16.pt (default: models/v9pre_fp16.pt)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if already verified")
    args = parser.parse_args()
    download_weights(args.out, force=args.force)


if __name__ == "__main__":
    main()
