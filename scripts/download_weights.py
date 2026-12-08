#!/usr/bin/env python
"""Fetch the four trained model files into weights/.

Fill in WEIGHTS_BASE_URL once the files are published (a GitHub Release,
Zenodo record or Hugging Face repo), and paste each file's SHA-256 from
`python scripts/download_weights.py --hash weights/`.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

# GitHub Release v1.0.0 assets. Upload the four files there with exactly these names.
WEIGHTS_BASE_URL = "https://github.com/Naima-Mushfika-Naoum/strawberry-leaf-scorch-detection-diagnosis-severity/releases/download/v1.0.0"

FILES = {
    "disease_detection_inceptionv3.h5": "",   # sha256
    "spot_distribution_inceptionv3.h5": "",
    "texture_random_forest.joblib": "",
    "texture_scaler.joblib": "",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=Path("weights"))
    ap.add_argument("--hash", type=Path, metavar="DIR", help="Print SHA-256 of local weight files and exit")
    args = ap.parse_args()

    if args.hash:
        for name in FILES:
            p = args.hash / name
            print(f'    "{name}": "{sha256(p) if p.exists() else "MISSING"}",')
        return

    if not WEIGHTS_BASE_URL:
        sys.exit("WEIGHTS_BASE_URL is not set yet. Download the files manually into weights/ "
                 "(see README, 'Model weights').")
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = args.dest / name
        if not target.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(f"{WEIGHTS_BASE_URL.rstrip('/')}/{name}", target)
        if digest and sha256(target) != digest:
            sys.exit(f"Checksum mismatch for {name}; delete it and retry.")
        print(f"ok  {name}")


if __name__ == "__main__":
    main()
