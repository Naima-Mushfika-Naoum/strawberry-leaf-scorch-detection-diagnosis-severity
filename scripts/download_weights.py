#!/usr/bin/env python
"""Fetch the four trained model files into weights/.

The files are attached to the GitHub Release v1.0.0 of this repository.
Each download is checked against its SHA-256, so you get exactly the files
that produced the results in the README.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

WEIGHTS_BASE_URL = "https://github.com/Naima-Mushfika-Naoum/strawberry-leaf-scorch-detection-diagnosis-severity/releases/download/v1.0.0"

FILES = {  # file name -> SHA-256
    "disease_detection_inceptionv3.h5": "b0331f2be54bdd6c67d6cb33154dec5e6138c40e5522c85502ea8a135458db3d",
    "spot_distribution_inceptionv3.h5": "3d2a36bd3334866859c6fd16957ee07b31e17798ef91c93a36ef3931fab2a49f",
    "texture_random_forest.joblib": "d519789fdbbb3b785b3bd86dc1797d46354af9c61b61270993f8e06758130180",
    "texture_scaler.joblib": "e26d6aeddb314af2e256eebd6cdcea4a50a68dcdf2e1d06f73d432979d1a5be2",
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

    args.dest.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = args.dest / name
        if not target.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(f"{WEIGHTS_BASE_URL.rstrip('/')}/{name}", target)
        if sha256(target) != digest:
            sys.exit(f"Checksum mismatch for {name}; delete it and retry.")
        print(f"ok  {name}")


if __name__ == "__main__":
    main()
