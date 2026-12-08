#!/usr/bin/env python
"""Reproduce the paper's Module-1 / Module-3 evaluation on a labelled folder.

Expected layout (Dataset_4 in the paper):
    DATA_ROOT/Healthy/*.jpg
    DATA_ROOT/Early_Stage/*.jpg
    DATA_ROOT/Medium_Stage/*.jpg
    DATA_ROOT/Severe_Stage/*.jpg

Examples
    python scripts/evaluate.py --data data/Dataset_4 --out results/
    python scripts/evaluate.py --data data/Dataset_4 --only-files splits/test.txt --out results/test_only
    python scripts/evaluate.py --from-csv results/predictions.csv --voting count_then_weight --out results/cvw
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leafscorch import ATTRIBUTES, Config  # noqa: E402
from leafscorch.config import ALL_CLASSES  # noqa: E402
from leafscorch.evaluation import ablation, foldwise, full_report  # noqa: E402
from leafscorch.preprocessing import IMAGE_EXTENSIONS, read_image  # noqa: E402


def collect(root: Path, only: set | None):
    items = []
    for cls in ALL_CLASSES:
        folder = root / cls
        if not folder.is_dir():
            raise SystemExit(f"Missing class folder: {folder}")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS and (only is None or p.name in only or str(p.relative_to(root)) in only):
                items.append((p, cls))
    return items


def run_models(items, cfg: Config) -> pd.DataFrame:
    from leafscorch import LeafScorchPipeline

    pipe = LeafScorchPipeline.from_weights(cfg)
    rows = []
    for i, (path, cls) in enumerate(items, 1):
        r = pipe.analyze(read_image(path))
        row = {"path": str(path), "true": cls, "p_unhealthy": r.p_unhealthy,
               "detector": "Healthy" if r.status == "Healthy" else "Unhealthy"}
        for a in ATTRIBUTES:
            row[a] = r.attributes[a].stage if a in r.attributes else "Healthy"
            row[f"{a}_label"] = r.attributes[a].label if a in r.attributes else ""
            row[f"{a}_value"] = r.attributes[a].value if a in r.attributes else np.nan
        row.update({f"ms_{k}": v for k, v in r.timings_ms.items()})
        rows.append(row)
        if i % 250 == 0 or i == len(items):
            print(f"  {i}/{len(items)} images", flush=True)
    return pd.DataFrame(rows)


def save_confusions(conf: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"greenness": "Leaf greenness", "infection": "Infection level", "spot_density": "Spot density",
             "spot_distribution": "Spot distribution", "texture": "Leaf texture", "final": "Overall (W-MV)"}
    short = ["Healthy", "Early", "Medium", "Severe"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for ax, (key, cm) in zip(axes.ravel(), conf.items()):
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v > cm.max() * 0.6 else "black")
        ax.set_xticks(range(4), short, fontsize=8); ax.set_yticks(range(4), short, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8)
        ax.set_title(names[key], fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="Folder with Healthy/Early_Stage/Medium_Stage/Severe_Stage")
    src.add_argument("--from-csv", type=Path, help="Re-score an existing predictions.csv without running models")
    ap.add_argument("--only-files", type=Path, help="Text file of file names to keep (e.g. a held-out test split)")
    ap.add_argument("--config", type=Path, help="YAML overriding defaults in leafscorch/config.py")
    ap.add_argument("--voting", choices=["weighted", "count_then_weight"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.voting:
        cfg.voting_mode = args.voting
    args.out.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        df = pd.read_csv(args.from_csv)
    else:
        only = set(args.only_files.read_text().split()) if args.only_files else None
        items = collect(args.data, only)
        print(f"Evaluating {len(items)} images from {args.data}")
        df = run_models(items, cfg)
        df.to_csv(args.out / "predictions.csv", index=False)

    rep = full_report(df, cfg.weights, cfg.voting_mode)
    fw = foldwise(df, cfg.weights, cfg.voting_mode)
    ab = ablation(df, cfg.weights, cfg.voting_mode)
    save_confusions(rep["confusion"], args.out)

    table = rep["table"][["all_accuracy", "all_precision_w", "all_recall_w", "all_f1_w",
                          "diseased_accuracy", "diseased_f1_macro", "diseased_n"]]
    timing = df.filter(like="ms_").mean().round(2)
    lines = [
        f"# Evaluation ({len(df)} images, voting = {cfg.voting_mode})", "",
        "## Module-1 detection",
        f"accuracy {rep['detection']['accuracy']:.4f}; confusion [[H->H, H->U], [U->H, U->U]] = {rep['detection']['confusion']}", "",
        "## Per-attribute and overall severity (cf. paper Table 14)",
        "`all_*`: every image, healthy ones included (the paper's protocol).",
        "`diseased_*`: only leaves whose true label is a scorch stage.", "",
        table.round(4).to_markdown(), "",
        "## Overall severity, per class (labels passed explicitly)", "",
        rep["per_class_final"].round(4).to_markdown(), "",
        "## Fold-wise variability of the fixed pipeline (cf. paper Sect. 5.4)", "",
        f"accuracy {fw['accuracy'].mean():.4f} +/- {fw['accuracy'].std(ddof=0):.4f} over {len(fw)} disjoint stratified subsets", "",
        "## Leave-one-attribute-out (cf. paper Table 15)", "",
        ab.round(4).to_markdown(index=False), "",
        "## Mean time per image, ms", "",
        timing.to_frame("mean ms").to_markdown() if len(timing) else "(not available from CSV)", "",
    ]
    if rep["final_equals_texture"]:
        lines.append("> Note: the overall prediction equals the texture prediction on every image in this run.")
    (args.out / "metrics.md").write_text("\n".join(lines), encoding="utf-8")
    json.dump({"detection": rep["detection"], "table": rep["table"].to_dict(),
               "foldwise": fw.to_dict("records"), "ablation": ab.to_dict("records"),
               "final_equals_texture": rep["final_equals_texture"], "voting_mode": cfg.voting_mode,
               "weights": cfg.weights}, open(args.out / "metrics.json", "w"), indent=2, default=float)
    print("\n".join(lines))
    print(f"\nWrote {args.out}/metrics.md, metrics.json, confusion_matrices.png")


if __name__ == "__main__":
    main()
