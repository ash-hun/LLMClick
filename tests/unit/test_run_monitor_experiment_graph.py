"""`run_monitor`: experiments are connected by the paths in their configs, through stage links and past prompts."""

from pathlib import Path

import yaml
import pytest

from core.api.experiment_graph import ExperimentGraph


def experiment(root: Path, name: str, config: object) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "manifest.json").write_text("{}")
    (root / name / "config.yaml").write_text(yaml.safe_dump(config))


def test_data_training_and_evaluation_are_connected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "output"
    experiment(root, "data-1", {"output_dir": "./output"})
    (root / "_stages" / "select-1").mkdir(parents=True)
    (root / "_stages" / "select-1" / "rows.jsonl").write_text("")
    (root / "data-1" / "select").symlink_to("../_stages/select-1")
    (root / "fixed.jsonl").write_text("")
    prompt = "Answer yes and/or no. " * 200
    experiment(root, "train-1", {"data": {"sources": [{"path": "output/data-1/select/rows.jsonl"}, {"path": "output/fixed.jsonl"}, {"path": "output/gone/x.jsonl"}]},
                                 "model": {"name": "Qwen/Qwen3-0.6B"}, "prompt": prompt})
    experiment(root, "eval-1", {"model": {"experiment": "output/train-1"}})
    graph = ExperimentGraph(root)
    assert graph.sources("train-1").experiments == ("data-1",) and graph.sources("train-1").files == ("output/fixed.jsonl",)
    assert graph.readers("train-1") == ["eval-1"] and graph.readers("eval-1") == []


def test_a_broken_config_has_no_sources(tmp_path: Path) -> None:
    experiment(tmp_path, "run", {})
    (tmp_path / "run" / "config.yaml").write_text("a: [")
    assert ExperimentGraph(tmp_path).sources("run").experiments == ()
