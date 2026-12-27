"""Moves a readout head into the output layer, so any server that reads a language model reads the decision model."""

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from modeling.llm.models.llm_backbone import HEAD_CONFIG, HEAD_WEIGHTS

OUTPUT_LAYER = "lm_head.weight"
DTYPE = torch.bfloat16  # what vLLM serves both backbones in; its CPU build refuses FP32 for the hybrid one


def output_layer(head: torch.Tensor, temperature: float, code_ids: list[int], vocabulary: int) -> torch.Tensor:
    """(vocabulary, hidden) weights: each option code's row is its head row over the temperature, so a softmax over the
    codes' logits is the calibrated answer. Every other row is zero: the model no longer writes text."""
    if len(set(code_ids)) != len(code_ids):
        raise ValueError("two option codes share one token; their rows would overwrite each other")
    layer = torch.zeros(vocabulary, head.shape[1], dtype=DTYPE)
    layer[code_ids] = (head / temperature).to(DTYPE)
    return layer


def write_exported(source: Path, out: Path, layer: torch.Tensor) -> None:
    """The checkpoint `source` in `out` without its head files, with `layer` as an output layer of its own. One weights
    file is in memory at a time."""
    files = sorted(path for path in source.glob("*.safetensors") if path.name != HEAD_WEIGHTS)
    for path in files:
        tensors = {name: value.to(DTYPE) if value.is_floating_point() else value
                   for name, value in load_file(str(path)).items() if name != OUTPUT_LAYER}
        if path == files[-1]:
            tensors[OUTPUT_LAYER] = layer
        save_file(tensors, str(out / path.name), metadata={"format": "pt"})
    for path in source.iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name != HEAD_CONFIG:
            shutil.copy2(path, out / path.name)
    if (out / SAFE_WEIGHTS_INDEX_NAME).is_file():
        index = json.loads((out / SAFE_WEIGHTS_INDEX_NAME).read_text())
        index["weight_map"][OUTPUT_LAYER] = files[-1].name
        index.get("metadata", {}).pop("total_size", None)  # it described the source files
        (out / SAFE_WEIGHTS_INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n")
    config: dict[str, Any] = json.loads((out / "config.json").read_text())
    for part in (config, config.get("text_config")):  # a multimodal architecture keeps the language model's own section
        if part is not None:
            part.pop("torch_dtype", None)
            part.update(tie_word_embeddings=False, dtype=str(DTYPE).removeprefix("torch."))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
