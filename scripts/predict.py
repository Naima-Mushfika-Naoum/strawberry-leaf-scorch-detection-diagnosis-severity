#!/usr/bin/env python
"""Analyse one leaf image or a folder of them.

    python scripts/predict.py path/to/leaf.jpg
    python scripts/predict.py path/to/folder --out outputs/ --remove-bg

For each image this writes a diagnostic panel (PNG) and a JSON report, and
prints a one-line plain-language diagnosis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leafscorch import Config, LeafScorchPipeline, read_image, remove_background  # noqa: E402
from leafscorch.preprocessing import IMAGE_EXTENSIONS  # noqa: E402
from leafscorch.visualize import render_panel  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--remove-bg", action="store_true", help="Run rembg first (for raw photos)")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--no-panel", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    pipe = LeafScorchPipeline.from_weights(cfg)
    paths = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    args.out.mkdir(parents=True, exist_ok=True)

    for path in paths:
        img = read_image(path)
        if args.remove_bg:
            img = remove_background(img)
        report, masks = pipe.analyze(img, return_masks=True)
        print(f"{path.name}: {report.explain()}")
        for w in report.warnings:
            print(f"  warning: {w}")
        (args.out / f"{path.stem}.json").write_text(json.dumps(report.to_dict(), indent=2))
        if not args.no_panel:
            import matplotlib.pyplot as plt

            fig = render_panel(report, masks, img, title=path.name, out_path=str(args.out / f"{path.stem}_panel.png"))
            plt.close(fig)


if __name__ == "__main__":
    main()
