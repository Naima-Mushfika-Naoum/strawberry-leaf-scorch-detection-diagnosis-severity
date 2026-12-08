"""Pipeline behaviour with stand-in models (no trained weights needed)."""
import numpy as np
import pytest

from leafscorch import Config, LeafScorchPipeline
from leafscorch.voting import vote

from .synthetic import make_leaf


class Const:
    def __init__(self, out):
        self.out = np.asarray(out, dtype=float)

    def predict(self, x, verbose=0):
        return self.out


class Identity:
    def transform(self, x):
        return np.asarray(x)


def pipeline(p_unhealthy=0.9, spot_probs=(0, 1, 0, 0), texture=1, **cfg):
    return LeafScorchPipeline(Const([[p_unhealthy]]), Const([spot_probs]), Const([texture]), Identity(), Config(**cfg))


def test_healthy_short_circuit():
    r = pipeline(p_unhealthy=0.1).analyze(make_leaf(0))
    assert r.status == "Healthy" and r.severity == "Healthy" and r.attributes == {}


def test_healthy_after_diseased_has_no_carry_over():
    pipe_d, pipe_h = pipeline(0.9), pipeline(0.1)
    pipe_d.analyze(make_leaf(1, 150, 0.7))
    assert pipe_h.analyze(make_leaf(2)).severity == "Healthy"


def test_diseased_report_complete():
    r, masks = pipeline().analyze(make_leaf(4, 60, 0.4), return_masks=True)
    assert r.status == "Leaf scorch"
    assert set(r.attributes) == {"greenness", "infection", "spot_density", "spot_distribution", "texture"}
    assert r.severity in ("Early_Stage", "Medium_Stage", "Severe_Stage")
    assert r.attributes["spot_distribution"].label == "Scattered"
    assert r.attributes["texture"].label == "Crinkled"
    assert sum(r.stage_scores.values()) == pytest.approx(sum(Config().weights.values()))
    assert {"image", "green", "spots", "non_green_region"} <= set(masks)
    assert "Leaf scorch" in r.explain()


def test_fully_green_leaf_does_not_crash():
    img = np.zeros((224, 224, 3), np.uint8)
    img[40:180, 40:180] = (40, 160, 40)
    r = pipeline().analyze(img)
    assert r.attributes["greenness"].label == "Low stress"


def test_missing_background_warns():
    img = np.full((224, 224, 3), (40, 160, 40), np.uint8)
    assert pipeline().analyze(img).warnings


W = Config().weights


def test_vote_unanimous():
    votes = dict.fromkeys(W, "Medium_Stage")
    assert vote(votes, W)[0] == "Medium_Stage"


def test_vote_paper_table16_row2():
    # Paper Table 16, second row: Severe, Severe, Early, Medium, Early -> Early
    votes = {"greenness": "Severe_Stage", "infection": "Severe_Stage", "spot_density": "Early_Stage",
             "spot_distribution": "Medium_Stage", "texture": "Early_Stage"}
    assert vote(votes, W)[0] == "Early_Stage"


def test_count_then_weight_is_deterministic_on_2_2_1():
    votes = {"greenness": "Early_Stage", "infection": "Early_Stage", "spot_density": "Severe_Stage",
             "spot_distribution": "Medium_Stage", "texture": "Severe_Stage"}
    results = {vote(votes, W, "count_then_weight")[0] for _ in range(50)}
    assert results == {"Severe_Stage"}  # 94.44 + 96.84 > 94.81 + 94.14


def test_ablation_zero_weight_skips_attribute():
    votes = {"greenness": "Early_Stage", "infection": "Early_Stage", "spot_density": "Severe_Stage",
             "spot_distribution": "Severe_Stage", "texture": "Severe_Stage"}
    w = dict(W, texture=0.0)
    assert vote(votes, w)[0] == "Early_Stage"


def test_config_yaml_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("voting_mode: count_then_weight\ndensity_cuts: [0.03, 0.2]\n")
    c = Config.from_yaml(p)
    assert c.voting_mode == "count_then_weight" and c.density_cuts == (0.03, 0.2)
