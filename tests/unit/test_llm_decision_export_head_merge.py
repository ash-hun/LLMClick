"""`llm_decision_export` modeling/export/head_merge.py: the output layer it builds and the files it writes."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from modeling.export.head_merge import output_layer, write_exported


def test_code_rows_hold_the_calibrated_head_and_the_rest_is_zero() -> None:
    layer = output_layer(torch.tensor([[2.0, 4.0], [6.0, 8.0]]), 2.0, [3, 1], 5)
    assert layer.dtype == torch.bfloat16
    assert layer.tolist() == [[0, 0], [3, 4], [0, 0], [1, 2], [0, 0]]


def test_codes_sharing_a_token_are_refused() -> None:
    with pytest.raises(ValueError, match="share one token"):
        output_layer(torch.ones(2, 2), 1.0, [1, 1], 5)


def test_a_sharded_untied_checkpoint_gets_one_new_output_layer(tmp_path: Path) -> None:
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    save_file({"lm_head.weight": torch.ones(3, 2), "ids": torch.tensor([1, 2])}, str(source / "model-1.safetensors"))
    save_file({"embed_tokens.weight": torch.ones(3, 2)}, str(source / "model-2.safetensors"))
    save_file({"linear.weight": torch.ones(1, 2)}, str(source / "head.safetensors"))
    (source / "head.json").write_text("{}")
    (source / "config.json").write_text(json.dumps({"torch_dtype": "float32", "text_config": {"tie_word_embeddings": True}}))
    index = {"metadata": {"total_size": 1}, "weight_map": {"lm_head.weight": "model-1.safetensors", "ids": "model-1.safetensors",
                                                         "embed_tokens.weight": "model-2.safetensors"}}
    (source / "model.safetensors.index.json").write_text(json.dumps(index))
    write_exported(source, out, torch.zeros(3, 2, dtype=torch.bfloat16))

    first, second = load_file(out / "model-1.safetensors"), load_file(out / "model-2.safetensors")
    assert set(first) == {"ids"} and first["ids"].dtype == torch.int64
    assert not second["lm_head.weight"].any() and second["embed_tokens.weight"].dtype == torch.bfloat16
    written = json.loads((out / "model.safetensors.index.json").read_text())
    assert written["weight_map"]["lm_head.weight"] == "model-2.safetensors" and written["metadata"] == {}
    config = json.loads((out / "config.json").read_text())
    assert config == {"tie_word_embeddings": False, "dtype": "bfloat16",
                      "text_config": {"tie_word_embeddings": False, "dtype": "bfloat16"}}
    assert not (out / "head.json").exists() and not (out / "head.safetensors").exists()
