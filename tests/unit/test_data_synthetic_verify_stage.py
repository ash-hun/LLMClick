"""`data_synthetic` data/verify_stage.py: the labels read from a labelling teacher's JSON answer."""

import pytest

from data.data_config import DecisionQuestion, ScoredQuestion
from data.verify_stage import json_object, labels_of

TASK = DecisionQuestion(name="task", instructions="Which task?", criteria={"coding": "code", "other": "else"})
COMPLEXITY = ScoredQuestion(name="complexity", instructions="How complex?", criteria={"low": "L", "medium": "M", "high": "H"},
                            signals={"steps": "s", "context": "c"}, thresholds=[2, 3])


def test_labels_come_from_the_json_object_in_the_answer() -> None:
    text = 'Sure:\n```json\n{"task": "coding", "complexity": {"steps": 2, "context": 1.0}, "note": "x"}\n```'
    assert labels_of(text, TASK, COMPLEXITY) == ({"task": "coding", "complexity": "high"}, {"steps": 2, "context": 1})
    assert json_object("no braces") is None and json_object("{not json}") is None and json_object("[1]") is None


@pytest.mark.parametrize("text, problem", [
    ("coding", "no JSON object"),
    ('{"task": "poetry", "complexity": {"steps": 1, "context": 1}}', "task is 'poetry'"),
    ('{"task": "coding", "complexity": 3}', "complexity is not an object"),
    ('{"task": "coding", "complexity": {"steps": 1}}', "complexity.context is None"),
    ('{"task": "coding", "complexity": {"steps": 3, "context": 1}}', "complexity.steps is 3"),
    ('{"task": "coding", "complexity": {"steps": 1.5, "context": 1}}', "complexity.steps is 1.5"),
    ('{"task": "coding", "complexity": {"steps": true, "context": 1}}', "complexity.steps is True"),
])
def test_an_answer_that_does_not_label_says_why(text: str, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        labels_of(text, TASK, COMPLEXITY)
