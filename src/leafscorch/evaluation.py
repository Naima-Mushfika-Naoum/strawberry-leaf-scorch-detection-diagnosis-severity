"""Metrics for the severity pipeline, computed from a predictions table.

The table has one row per image with columns ``true``, ``detector`` (Healthy /
Unhealthy) and one column per attribute holding the stage that attribute
voted for (``Healthy`` when Module-1 stopped the image). Keeping predictions
separate from metrics means ablations and voting variants re-run in seconds.
"""
from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from .config import ALL_CLASSES, ATTRIBUTES, STAGES
from .voting import vote

LABELS = list(ALL_CLASSES)


def final_predictions(df: pd.DataFrame, weights: Mapping[str, float], mode: str = "weighted") -> pd.Series:
    def one(row):
        if row["detector"] == "Healthy":
            return "Healthy"
        return vote({a: row[a] for a in ATTRIBUTES}, weights, mode)[0]

    return df.apply(one, axis=1)


def summarise(y_true, y_pred, labels=None) -> Dict[str, float]:
    labels = list(labels or LABELS)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    _, _, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_w": p, "recall_w": r, "f1_w": f, "f1_macro": mf, "n": len(y_true)}


def per_class(y_true, y_pred) -> pd.DataFrame:
    # labels= is passed explicitly. The notebook passed only target_names, so
    # its printed reports put the "Healthy" and "Early_Stage" row names on each
    # other's numbers (IMPLEMENTATION_NOTES.md, item 8).
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=LABELS)


def full_report(df: pd.DataFrame, weights: Mapping[str, float], mode: str = "weighted") -> Dict[str, object]:
    df = df.copy()
    df["final"] = final_predictions(df, weights, mode)
    diseased = df["true"] != "Healthy"
    bin_true = np.where(df["true"] == "Healthy", "Healthy", "Unhealthy")

    rows = {}
    for col in list(ATTRIBUTES) + ["final"]:
        rows[col] = {
            **{f"all_{k}": v for k, v in summarise(df["true"], df[col]).items()},
            **{f"diseased_{k}": v for k, v in summarise(df.loc[diseased, "true"], df.loc[diseased, col], STAGES).items()},
        }
    return {
        "detection": summarise(bin_true, df["detector"], ["Healthy", "Unhealthy"]) | {
            "confusion": confusion_matrix(bin_true, df["detector"], labels=["Healthy", "Unhealthy"]).tolist()},
        "table": pd.DataFrame(rows).T,
        "per_class_final": per_class(df["true"], df["final"]),
        "confusion": {c: confusion_matrix(df["true"], df[c], labels=LABELS) for c in list(ATTRIBUTES) + ["final"]},
        "final_equals_texture": bool((df["final"] == df["texture"]).all()),
        "predictions": df,
    }


def foldwise(df: pd.DataFrame, weights, mode="weighted", k=5, seed=42) -> pd.DataFrame:
    """Accuracy of the *fixed* pipeline on k stratified, disjoint subsets.

    Nothing is trained per fold: every model and threshold is already fixed.
    This shows how much the score moves across subsets; it is not a
    cross-validated estimate of generalisation. The paper's "96.79 +/- 0.54"
    was computed this way."""
    df = df.copy()
    df["final"] = final_predictions(df, weights, mode)
    out = []
    for i, (_, idx) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(df, df["true"])):
        out.append({"fold": i + 1, **summarise(df["true"].iloc[idx], df["final"].iloc[idx])})
    return pd.DataFrame(out)


def ablation(df: pd.DataFrame, weights, mode="weighted", k=5, seed=42) -> pd.DataFrame:
    """Drop one attribute at a time (weight 0) and re-score (paper Table 15)."""
    rows = []
    for excluded in [None] + list(ATTRIBUTES):
        w = dict(weights)
        if excluded:
            w[excluded] = 0.0
        f = foldwise(df, w, mode, k, seed)
        full = df.copy()
        full["final"] = final_predictions(df, w, mode)
        dis = full["true"] != "Healthy"
        rows.append({
            "excluded": excluded or "none (full ensemble)",
            "acc_mean": f["accuracy"].mean(), "acc_std": f["accuracy"].std(ddof=0),
            "acc_all": accuracy_score(full["true"], full["final"]),
            "acc_diseased": accuracy_score(full.loc[dis, "true"], full.loc[dis, "final"]),
        })
    return pd.DataFrame(rows)
