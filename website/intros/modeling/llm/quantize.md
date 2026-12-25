---
title: llm_quantize
sidebar_label: llm_quantize
description: Makes a trained model smaller (AWQ, GPTQ, W8A8, FP8, bitsandbytes, GGUF) and measures what it costs.
---

# `llm_quantize`: a smaller file

Quantization stores the weights in fewer bits so a model takes less memory. This recipe converts a trained checkpoint or
a Hub model and measures the held-out loss before and after, so you see what the smaller file costs.

| `quantization.name` | Result | Runs on |
|---|---|---|
| `awq` | 4-bit weights | the shipped config targets CUDA |
| `gptq` | 4-bit weights | the same |
| `w8a8` | 8-bit weights and activations | the same |
| `fp8` | 8-bit floating point, no calibration rows | CUDA only |
| `bnb_nf4`, `bnb_int8` | bitsandbytes 4 or 8 bits | CUDA only |
| `gguf` (`q8_0`, `f16`, `bf16`) | one file for llama.cpp and Ollama | any device |

## Rows

Conversations, as in [`llm_sft`](./sft). The training share calibrates `awq`, `gptq` and `w8a8`; the held-out share
measures the loss.

## Config: AWQ

<!-- include: configs/llm/quantize_awq.yaml -->

## Config: GGUF

<!-- include: configs/llm/quantize_gguf.yaml -->

## Use

```bash
uv sync --extra quantize
uv run llmclick run configs/llm/quantize_awq.yaml

environment/llama_cpp/setup.sh                    # once, for gguf: fetches llama.cpp's converter
uv run llmclick run configs/llm/quantize_gguf.yaml
```

To quantize what you trained, set `model.name` to `output/<experiment>/validate/checkpoint` and remove `revision`.

- **Gate**: `loss_delta`, the quantized model's held-out loss minus the original's; `size_mb` is the size of the result.
- **Calibration**: `quantization.rows` rows; 128 to 512 is usual. When GPTQ reports a Hessian that is not positive
  definite, raise `quantization.dampening`.
- **GGUF limits**: Qwen3.5 (`hybrid`) is refused because the result could not be read back and checked, and types such as
  `q4_k_m` need llama.cpp's compiled tools.
- **Speed**: the check loads AWQ, GPTQ and W8A8 weights unpacked, so it measures their loss, not their speed.
