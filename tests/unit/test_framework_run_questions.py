"""`framework`: the questions `llmclick run` asks at a terminal, and what it refuses without one."""

import io
import sys
import json
from pathlib import Path
from typing import Any

import pytest

from core.config.config_schema import MissingLabels, task_type_of
from core.recipe_registry import RECIPES, load_channels
from core.run_questions import completed
from core.cli_app import main

CONFIG: dict[str, Any] = {"model": {"architecture": "transformer", "name": "tiny", "revision": "0" * 40},
                          "data": {"sources": [{"name": "local_jsonl", "path": "samples/llm_sft.jsonl"}]}}
LABELS = {"organization": "Company", "category": "Routing", "task_type": "Model Tuning"}


def raw(out: Path, **pipeline: str) -> dict[str, Any]:
    return {**CONFIG, "pipeline": {"recipe": "llm_sft", "output_dir": str(out), **pipeline}}


def typed(monkeypatch: pytest.MonkeyPatch, *answers: str) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(f"{answer}\n" for answer in answers)))


def test_asks_only_for_what_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    typed(monkeypatch, "", "bad name", "my-run", "2", "Routing", "", "Evaluation", "model tuning")
    given = completed(raw(tmp_path))
    assert {key: given[key] for key in ("name", *LABELS)} == {"name": "my-run", **LABELS}
    shown = capsys.readouterr()
    assert shown.out == "" and "llm_sft is Model Tuning, not Evaluation" in shown.err
    typed(monkeypatch)
    assert completed(raw(tmp_path, name="my-run", **LABELS))["category"] == "Routing"


def test_enter_takes_the_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    typed(monkeypatch, "", "", "2")
    given = completed(raw(tmp_path, name="my-run"))
    assert (given["organization"], given["category"]) == ("Personal", "")


def test_input_that_ends_early_starts_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    typed(monkeypatch, "1")
    with pytest.raises(MissingLabels):
        completed(raw(tmp_path, name="my-run"))


@pytest.mark.parametrize("command", ["run", "validate"])
def test_without_a_terminal_a_missing_task_type_is_refused(command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    typed(monkeypatch)
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(raw(tmp_path / "output", name="my-run")))
    with pytest.raises(SystemExit) as stopped:
        main([command, str(path)])
    assert stopped.value.code == 2 and "task_type: Model Tuning" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


def test_the_task_type_follows_the_channel_of_every_recipe() -> None:
    load_channels()
    channels = {"data": "Generate Data", "evaluation": "Evaluation", "modeling": "Model Tuning"}
    assert [name for name in RECIPES.names() if task_type_of(name) != channels[RECIPES.get(name).__module__.split(".")[0]]] == []
