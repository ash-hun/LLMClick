"""`data_synthetic` data/data_config.py: the scored question's thresholds and the rules that pair it with the decision."""

import pytest

from data.data_config import ScoredQuestion


def scored(**keys: object) -> ScoredQuestion:
    base = {"instructions": "How complex?", "criteria": {"low": "L", "medium": "M", "high": "H"},
            "signals": {"steps": "0 1 2", "context": "0 1 2"}, "thresholds": [2, 3]}
    return ScoredQuestion(**{**base, **keys})


def test_the_label_is_the_last_threshold_the_sum_reaches() -> None:
    question = scored()
    assert question.label({"steps": 0, "context": 1}) == "low"
    assert question.label({"steps": 1, "context": 1}) == "medium" and question.label({"steps": 2, "context": 0}) == "medium"
    assert question.label({"steps": 2, "context": 1}) == "high" and question.label({"steps": 2, "context": 2}) == "high"


def test_thresholds_match_the_criteria_and_the_signals() -> None:
    with pytest.raises(ValueError, match="3 criteria need 2 thresholds"):
        scored(thresholds=[2])
    with pytest.raises(ValueError, match="must rise"):
        scored(thresholds=[3, 3])
    with pytest.raises(ValueError, match="above the highest sum 4"):
        scored(thresholds=[2, 5])
