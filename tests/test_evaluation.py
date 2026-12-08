"""Metric code checked against numbers printed in the paper."""
import pandas as pd
import pytest

from leafscorch import Config
from leafscorch.evaluation import full_report, summarise

# Paper Fig. 16f, overall severity confusion matrix (rows true, cols predicted:
# Healthy, Early, Medium, Severe).
FIG16F = [[2737, 2, 0, 0], [8, 319, 10, 0], [3, 53, 1320, 31], [11, 0, 34, 793]]
LAB = ["Healthy", "Early_Stage", "Medium_Stage", "Severe_Stage"]


def expand(cm):
    t, p = [], []
    for i, row in enumerate(cm):
        for j, n in enumerate(row):
            t += [LAB[i]] * n
            p += [LAB[j]] * n
    return t, p


def test_fig16_overall_matches_table14():
    t, p = expand(FIG16F)
    s = summarise(t, p)
    assert s["n"] == 5321
    assert s["accuracy"] == pytest.approx(0.97143, abs=5e-5)    # Table 14
    assert s["precision_w"] == pytest.approx(0.9721, abs=5e-5)
    assert s["f1_w"] == pytest.approx(0.9716, abs=1e-4)  # paper rounds 0.97155 up


def test_diseased_only_accuracy_from_fig16():
    t, p = expand(FIG16F)
    df = pd.DataFrame({"t": t, "p": p})
    d = df[df.t != "Healthy"]
    assert len(d) == 2582
    assert (d.t == d.p).mean() == pytest.approx(2432 / 2582)    # 94.19 %


def test_report_healthy_gate_and_texture_flag():
    rows = [
        dict(true="Healthy", detector="Healthy", greenness="Healthy", infection="Healthy",
             spot_density="Healthy", spot_distribution="Healthy", texture="Healthy"),
        dict(true="Medium_Stage", detector="Unhealthy", greenness="Medium_Stage", infection="Medium_Stage",
             spot_density="Severe_Stage", spot_distribution="Severe_Stage", texture="Severe_Stage"),
    ]
    rep = full_report(pd.DataFrame(rows), Config().weights)
    assert rep["predictions"]["final"].tolist() == ["Healthy", "Severe_Stage"]
    assert rep["final_equals_texture"] is True
