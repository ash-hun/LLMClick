"""`asr_cohere` modeling/asr/models/cohere_backbone.py: only the transcript is learned, and padding does not change a loss."""

from pathlib import Path

import numpy as np
import pytest

from modeling.asr.models.cohere_backbone import CohereTranscribe
from modeling.tuning.tuning_config import BackboneConfig


@pytest.fixture
def backbone(tiny_transcriber: Path) -> CohereTranscribe:
    loaded = CohereTranscribe(BackboneConfig(architecture="cohere_transcribe", name=str(tiny_transcriber)))
    loaded.load("cpu")
    return loaded


def test_only_the_transcript_and_its_end_are_labelled(backbone: CohereTranscribe) -> None:
    noise = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    texts = backbone.targets(["Good evening, sir.", "Good."], ["en", None], "clean")
    batch, _ = backbone.inputs([noise, noise], texts, output_labels=True)
    learned = [backbone.tokenizer.decode(row[row != -100]) for row in batch["labels"]]
    assert learned == ["Good evening , sir . <|endoftext|>", "Good . <|endoftext|>"]
    assert texts[1] == "<|clean|><|unklang|>Good.<|endoftext|>"
    assert backbone.length("Good evening, sir.", "en", "clean") == batch["labels"].shape[1] + 1


def test_a_row_costs_the_same_twice_in_a_batch(backbone: CohereTranscribe) -> None:
    noise = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    backbone.model.train()
    alone = backbone.loss([noise], ["Good."], ["en"], "verbatim")
    twice = backbone.loss([noise, noise], ["Good.", "Good."], ["en", "en"], "verbatim")
    assert alone.item() == pytest.approx(twice.item(), abs=1e-4)
    assert backbone.model.training
