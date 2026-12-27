---
title: llm_decision_export
sidebar_label: llm_decision_export
description: Moves a trained readout head into the output layer, so vLLM and transformers serve the decision model as one ordinary language model.
---

# `llm_decision_export`: one model any server reads

[`llm_decision_sft`](./sft) saves its head in files of its own (`head.safetensors`, `head.json`), which vLLM and
`AutoModelForCausalLM` do not know. This recipe writes a copy without them. Each option code (A, B, ...) is one token, and
the token's row of the output layer becomes the head's row divided by the temperature. The next-token probabilities over the
codes are then the calibrated answer.

Nothing is trained. The recipe measures the trained model and the exported one on the same held-out rows.

## Rows

Decision records, as in [`llm_decision_sft`](./sft). Only the held-out share is read.

## Config

<!-- include: configs/llm/decision_export.yaml -->

## Use

```bash
uv run llmclick run configs/llm/decision_export.yaml
```

- **Input**: `model.init` is the checkpoint directory of `llm_decision_sft` or `llm_decision_cispo`, with `head: readout`.
- **Gate**: `accuracy_delta` and `nll_delta`, the exported model's value minus the trained model's.
- **Output**: `output/<name>-<hash>/validate/checkpoint` in bfloat16. [`evaluation_decision`](../../evaluation/decision)
  reads it like the original.
- **Keep the original**: the export has no raw scores or temperature left to calibrate again, and it no longer writes text.
  Continue training from the original checkpoint.
- **Not for `pointer`**: that head compares positions of the prompt, which no output layer can do. Train with `readout` if
  the model will be served by vLLM.

## Serve it with vLLM

```bash
vllm serve output/<name>-<hash>/validate/checkpoint --dtype bfloat16 \
  --generation-config vllm --logprobs-mode processed_logprobs
```

Send the prompt that `layout` in `modeling/llm/models/heads/decision_head.py` builds to `/v1/completions` with
`max_tokens: 1`, `temperature: 1`, `allowed_token_ids` set to the tokens of the offered codes, and `logprobs` set to their
number. Without `--logprobs-mode processed_logprobs` the probabilities are taken over the whole vocabulary, not over the
options.
