"""Module-3: weighted majority voting (paper Eq. 33-34)."""
from __future__ import annotations

from collections import Counter
from typing import Dict, Mapping, Tuple

from .config import ATTRIBUTES, STAGES


def stage_scores(votes: Mapping[str, str], weights: Mapping[str, float]) -> Dict[str, float]:
    """Eq. 33: accumulated weight per severity stage."""
    scores = {s: 0.0 for s in STAGES}
    for attr in ATTRIBUTES:
        if attr not in votes:
            continue
        w = float(weights.get(attr, 0.0))
        if w == 0.0:
            continue
        scores[votes[attr]] = scores.get(votes[attr], 0.0) + w
    return scores


def vote(votes: Mapping[str, str], weights: Mapping[str, float], mode: str = "weighted") -> Tuple[str, Dict[str, float]]:
    """Return (stage, per-stage weighted scores).

    mode="weighted"          Eq. 34: argmax of the accumulated weight.
    mode="count_then_weight" the notebook rule: if one stage has a plurality
                             of votes (count > 1) it wins; weights decide only
                             when all five disagree. The notebook resolved
                             2-2-1 count ties by Python set order, which can
                             change between sessions; here such ties go to
                             the stage with the larger weighted score.
    """
    scores = stage_scores(votes, weights)
    if mode == "weighted":
        return max(scores, key=lambda s: (scores[s], -STAGES.index(s))), scores
    if mode == "count_then_weight":
        counted = Counter(v for a, v in votes.items() if weights.get(a, 0.0) != 0.0)
        top = max(counted.values())
        if top > 1:
            tied = [s for s, c in counted.items() if c == top]
            return max(tied, key=lambda s: (scores[s], -STAGES.index(s))), scores
        return max(scores, key=lambda s: (scores[s], -STAGES.index(s))), scores
    raise ValueError(f"Unknown voting mode: {mode}")
