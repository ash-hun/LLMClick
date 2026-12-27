"""`llm_decision_export` end to end on a tiny decision model: a plain language model gives the trained head's answers."""

import json
from typing import Any
from pathlib import Path

import torch
import pytest
from transformers import AutoModelForCausalLM

from modeling.llm.models.transformer_backbone import TransformerBackbone
from modeling.llm.models.backbone_config import LLMBackboneConfig
from tests.recipe_inputs import decision_raw
from core import pipeline_runner


@pytest.fixture(scope="module")
def decision(tiny_model: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    config = decision_raw("llm_decision_sft", tiny_model, tmp_path_factory.mktemp("decision"), "readout")
    return Path(pipeline_runner.build(config).run()["stages"]["validate"]["checkpoint"])


def export(tiny_model: Path, out: Path, checkpoint: Path, **method: Any) -> dict[str, Any]:
    return decision_raw("llm_decision_export", tiny_model, out, "readout", method, init=str(checkpoint))


def test_a_plain_language_model_gives_the_trained_heads_probabilities(tiny_model: Path, decision: Path, tmp_path: Path) -> None:
    result = pipeline_runner.build(export(tiny_model, tmp_path, decision)).run()
    exported = Path(result["stages"]["validate"]["checkpoint"])
    assert not list(exported.glob("head.*"))

    trained = TransformerBackbone(LLMBackboneConfig(architecture="transformer", name=str(tiny_model), head="readout"))
    trained.load("cpu", decision)
    assert trained.head is not None
    layout = trained.head.layout(trained, "The bill is $62.", "Is it over $50?", ["no", "yes"])
    with torch.no_grad():
        expected = trained.head.probabilities(trained.head.scores(trained.hidden([layout.ids])[0], [layout]))[0]
        logits = AutoModelForCausalLM.from_pretrained(exported, dtype=torch.float32)(torch.tensor([layout.ids])).logits[0, -1]
    answer = torch.softmax(logits[[trained.token_ids(code)[0] for code in ("A", "B")]], dim=-1)
    assert torch.allclose(answer, expected, atol=0.02)


def test_validation_compares_with_the_trained_model_and_a_rerun_changes_nothing(tiny_model: Path, decision: Path,
                                                                             tmp_path: Path) -> None:
    first = pipeline_runner.build(export(tiny_model, tmp_path, decision)).run()
    metrics = first["stages"]["validate"]["metrics"]
    assert metrics["accuracy_delta"] == metrics["accuracy"] - metrics["base_accuracy"]
    assert metrics["nll_delta"] == pytest.approx(0, abs=0.02) and metrics["temperature"] == 1.0
    assert json.dumps(pipeline_runner.build(export(tiny_model, tmp_path, decision)).run()) == json.dumps(first)


def test_what_cannot_be_exported_is_refused(tiny_model: Path, decision: Path, tmp_path: Path) -> None:
    pointer = decision_raw("llm_decision_export", tiny_model, tmp_path, "pointer")
    with pytest.raises(ValueError, match="only 'readout'"):
        pipeline_runner.build(pointer)
    with pytest.raises(ValueError, match="cannot reason first"):
        pipeline_runner.build(export(tiny_model, tmp_path, decision, eval_think=True))
    adapted = export(tiny_model, tmp_path, decision)
    adapted["training"]["adapter"] = {"name": "lora", "r": 4, "alpha": 8}
    with pytest.raises(ValueError, match="trains nothing"):
        pipeline_runner.build(adapted)
    with pytest.raises(ValueError, match="no trained decision head"):
        pipeline_runner.build(export(tiny_model, tmp_path, tiny_model)).run()


def test_the_shipped_config_exports_the_readout_experiment_on_its_held_out_rows() -> None:
    readout, shipped = (pipeline_runner.load(f"configs/llm/{name}.yaml") for name in ("decision_readout", "decision_export"))
    assert shipped.config.model.init == f"output/{readout.experiment.key}/validate/checkpoint"
    assert shipped.config.data == readout.config.data and shipped.config.seed == readout.config.seed
