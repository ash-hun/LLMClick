"""`run_monitor`: experiments beside a baseline: scores with their verdict, only differing settings, the same data or not."""

import json
from typing import Any
from pathlib import Path

import yaml
import pytest

from core.api.run_comparison import OtherRecipe, RunComparison
from core.api.run_store import RunStore


def add(root: Path, name: str, stages: dict[str, Any], recipe: str = "toy", **config: Any) -> None:
    (root / name).mkdir()
    (root / name / "manifest.json").write_text(json.dumps({"key": name, "recipe": recipe, "stages": stages}))
    (root / name / "config.yaml").write_text(yaml.safe_dump({"recipe": recipe, "name": name, "output_dir": ".", **config}))


def trained(data: str, **metrics: Any) -> dict[str, Any]:
    return {"data": {"fingerprint": data}, "validate": {"outputs": {"metrics": metrics}}}


def test_training_runs(tmp_path: Path) -> None:
    add(tmp_path, "a", trained("1", accuracy=0.8, loss=0.5), training={"lr": 1e-4, "epochs": 2}, tags=[])
    add(tmp_path, "b", trained("2", accuracy=0.9, broken=float("nan"), passed=True), training={"lr": 2e-4, "epochs": 2, "adapter": {"r": 8}}, tags=[])
    result = RunComparison(RunStore(tmp_path)).compare("a", ["b", "a"])
    assert [run.experiment for run in result.runs] == ["a", "b"] and result.same_data == [True, False]
    [accuracy, loss] = result.metrics
    assert accuracy.scores[1] is not None and accuracy.scores[1].delta == pytest.approx(0.1) and accuracy.scores[1].decided is None
    assert (loss.name, loss.scores[1]) == ("loss", None)
    assert [(row.key, row.values) for row in result.settings] == [("training.adapter.r", [None, 8]), ("training.lr", [1e-4, 2e-4])]
    assert result.same_settings == 3   # recipe, epochs, tags


def test_a_standard_error_decides(tmp_path: Path) -> None:
    for name, value in (("base", 0.5), ("near", 0.52), ("far", 0.7)):
        add(tmp_path, name, {"report": {"outputs": {"scores": {"mmlu": {"acc": value, "acc_stderr": 0.02}}}}})
    result = RunComparison(RunStore(tmp_path)).compare("base", ["near", "far"])
    [row] = result.metrics
    assert row.name == "mmlu.acc" and [score.decided for score in row.scores if score] == [None, False, True]
    assert result.same_data == [None, None, None]


def test_another_recipe_is_refused(tmp_path: Path) -> None:
    add(tmp_path, "a", {})
    add(tmp_path, "b", {}, recipe="other")
    with pytest.raises(OtherRecipe, match="b was built by other, the baseline a by toy"):
        RunComparison(RunStore(tmp_path)).compare("a", ["b"])
