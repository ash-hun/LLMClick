"""`evaluation_decision` evaluation/decision_evaluation.py: the summary arithmetic, and JevBench tiers downloaded once into the cache."""

import json
from typing import Any
from pathlib import Path

import pytest

from evaluation.decision_evaluation import jevbench, summarize


def test_summary_arithmetic() -> None:
    records = [{"correct": True, "p_label": 0.8, "confidence": 0.8, "think_tokens": 2, "closed": True, "seconds": 0.1, "tier": "easy", "options": 2},
               {"correct": False, "p_label": 0.25, "confidence": 0.75, "think_tokens": 4, "closed": False, "seconds": 0.3, "tier": "easy", "options": 4}]
    summary = summarize(records)
    assert summary["accuracy"] == 0.5 and summary["think_tokens"] == 3 and summary["closed"] == 0.5
    assert summary["seconds_p50"] == 0.3 and summary["by_tier"]["easy"]["chance"] == pytest.approx(0.375)
    assert summary["by_tier"]["easy"]["corrected"] == pytest.approx((0.5 - 0.375) / 0.625)
    assert summarize([]) == {} and "by_question" not in summary


def test_several_questions_are_summarized_each_with_their_labels() -> None:
    base = {"p_label": 0.5, "confidence": 0.5, "think_tokens": 0, "closed": True, "seconds": 0.1}
    records = [{**base, "question": "task", "options": 3, "option": "coding", "predicted_option": "coding", "correct": True},
               {**base, "question": "task", "options": 3, "option": "coding", "predicted_option": "other", "correct": False},
               {**base, "question": "task", "options": 3, "option": "other", "predicted_option": "other", "correct": True},
               {**base, "question": "complexity", "options": 2, "option": "low", "predicted_option": "low", "correct": True}]
    by_question = summarize(records)["by_question"]
    assert set(by_question) == {"task", "complexity"} and by_question["task"]["accuracy"] == pytest.approx(2 / 3)
    assert by_question["task"]["chance"] == pytest.approx(1 / 3) and by_question["complexity"]["questions"] == 1
    labels = by_question["task"]["by_label"]
    assert labels["coding"] == {"questions": 2, "recall": 0.5, "precision": 1.0}
    assert labels["other"] == {"questions": 1, "recall": 1.0, "precision": 0.5}


def test_jevbench_tiers_are_downloaded_once_into_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    from evaluation import decision_evaluation

    served = {"easy.jsonl": json.dumps({"id": "e", "family": "f", "state": "s", "labels": ["a", "b"], "expected": "a",
                                        "question": {"type": "choice", "instructions": "?", "criteria": {"a": "A", "b": "B"}}}) + "\n",
              "original.jsonl": "", "hard.jsonl": ""}
    requested: list[str] = []

    class Response(io.BytesIO):
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def fake_urlopen(url: str) -> Response:
        requested.append(url)
        return Response(served[url.rsplit("/", 1)[1]].encode())

    monkeypatch.setattr(decision_evaluation, "urlopen", fake_urlopen)
    monkeypatch.setattr(decision_evaluation, "CACHE", tmp_path / "cache")
    rows = jevbench({"revision": "abc123"})
    assert [row["id"] for row in rows] == ["e"] and len(requested) == 3
    assert requested[0] == "https://raw.githubusercontent.com/fstandhartinger/jevbench/abc123/datasets/public/easy.jsonl"
    assert jevbench({"revision": "abc123", "tiers": ["easy"]}) == rows and len(requested) == 3  # cached: nothing fetched again
    assert (tmp_path / "cache" / "jevbench" / "abc123" / "hard.jsonl").is_file()
