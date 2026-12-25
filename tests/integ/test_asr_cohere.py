"""`asr_cohere` end to end on a tiny random Cohere Transcribe 2: recordings found, trained, resumed, scored by evaluation_custom."""

import json
from typing import Any
from pathlib import Path

import torch
import pytest
from safetensors.torch import load_file

from tests.recipe_inputs import asr_config, tts_recordings
from core.progress_reporter import StateProgress
from modeling.tuning import training_loop
from tests.speech_fakes import tone
from core import pipeline_runner


@pytest.fixture
def recordings(tmp_path: Path) -> Path:
    return tts_recordings(tmp_path / "recordings")


def weights(result: dict[str, Any]) -> dict[str, torch.Tensor]:
    return load_file(Path(result["stages"]["train"]["checkpoint"]) / "model.safetensors")


def test_recipe_trains_validates_and_reruns_from_cache(recordings: Path, tiny_transcriber: Path) -> None:
    config = asr_config(recordings, tiny_transcriber)
    first = pipeline_runner.build(config).run()
    assert first["stages"]["data"]["rows"] == {"train": 4, "validation": 2}
    assert first["stages"]["train"]["steps"] == 2 and set(first["stages"]["validate"]["metrics"]) == {"wer", "cer"}
    progress = StateProgress()
    assert json.dumps(pipeline_runner.build(config, progress).run()) == json.dumps(first)
    assert progress.snapshot()["stages"] == {"data": "cached", "train": "cached", "validate": "cached"}
    tone(recordings / "wavs" / "utt0.wav", 1.5)  # recorded again under the same name
    again = StateProgress()
    pipeline_runner.build(config, again).run()
    assert again.snapshot()["stages"]["data"] != "cached"


def test_training_keeps_the_timestamp_heads_and_the_batch_norm_statistics(recordings: Path, tiny_transcriber: Path) -> None:
    tuned = weights(pipeline_runner.build(asr_config(recordings, tiny_transcriber)).run())
    base = load_file(tiny_transcriber / "model.safetensors")
    changed = {name for name in base if not torch.equal(base[name], tuned[name])}
    assert any("encoder" in name for name in changed) and any("decoder" in name for name in changed)
    assert not any("alignment_head" in name or "running_" in name for name in changed)


def test_an_interrupted_run_resumes_to_the_same_weights(recordings: Path, tiny_transcriber: Path, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    whole = weights(pipeline_runner.build(asr_config(recordings, tiny_transcriber, epochs=2, resume_every=1)).run())
    config = asr_config(recordings, tiny_transcriber, epochs=2, resume_every=1)
    config["pipeline"]["output_dir"] = str(tmp_path / "interrupted")
    rate, calls = training_loop.learning_rate, []

    def failing(step: int, *rest: Any) -> float:
        calls.append(step)
        if len(calls) == 3:
            raise RuntimeError("power cut")
        return rate(step, *rest)

    monkeypatch.setattr(training_loop, "learning_rate", failing)
    with pytest.raises(RuntimeError, match="power cut"):
        pipeline_runner.build(config).run()
    resumed = weights(pipeline_runner.build(config).run())
    assert calls == [0, 1, 2, 2, 3]
    assert all(torch.equal(whole[name], resumed[name]) for name in whole)


def test_lora_saves_a_merged_checkpoint(recordings: Path, tiny_transcriber: Path) -> None:
    adapter = {"name": "lora", "r": 2, "alpha": 4}
    tuned = weights(pipeline_runner.build(asr_config(recordings, tiny_transcriber, adapter=adapter, gradient_checkpointing=True)).run())
    base = load_file(tiny_transcriber / "model.safetensors")
    changed = {name for name in base if not torch.equal(base[name], tuned[name])}
    assert tuned.keys() == base.keys() and changed
    assert {name for name in changed if "attn" not in name and "attention" not in name} == set()


def test_the_starting_model_is_scored_on_the_held_out_rows(recordings: Path, tiny_transcriber: Path) -> None:
    experiment = Path(pipeline_runner.build(asr_config(recordings, tiny_transcriber)).run()["directory"])
    report = pipeline_runner.build({
        "pipeline": {"recipe": "evaluation_custom", "name": "base", "output_dir": str(recordings.parent / "output"), "device": "cpu"},
        "model": {"experiment": str(experiment), "checkpoint": "base"},
        "data": {"sources": [{"name": "local_jsonl", "path": str(experiment / "data" / "validation.jsonl")}]}}).run()
    assert set(report["stages"]["report"]["scores"]) == {"wer", "cer"}


def test_a_missing_recording_stops_before_training(recordings: Path, tiny_transcriber: Path) -> None:
    (recordings / "wavs" / "utt2.wav").unlink()
    with pytest.raises(ValueError, match="Row 2.*utt2.*does not exist"):
        pipeline_runner.build(asr_config(recordings, tiny_transcriber)).run()


@pytest.mark.parametrize("path", sorted(Path("configs/asr").glob("*.yaml")), ids=lambda path: path.stem)
def test_shipped_configs_validate(path: Path) -> None:
    assert list(pipeline_runner.load(str(path)).stages) == ["data", "train", "validate"]
