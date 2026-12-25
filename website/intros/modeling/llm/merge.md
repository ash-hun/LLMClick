---
title: llm_merge
sidebar_label: llm_merge
description: Combines fine-tunes of one base model into one model without training.
---

# `llm_merge`: several fine-tunes, one model

Merging combines checkpoints that started from the same base, for example one tuned for tone and one for a task, without
any training. The recipe reports the merged model's held-out loss beside the base model's.

| `merge.rule` | What it does |
|---|---|
| `linear` | weighted average of the models |
| `slerp` | spherical interpolation between two models, at `t` |
| `task_arithmetic` | the base plus the weighted sum of each model's change from it |
| `ties` | keeps the largest share (`density`) of each change, elects a sign per weight, averages the changes that agree |
| `dare_linear`, `dare_ties` | drops changes at random, scales up the rest, then adds them or applies TIES |

## Rows

Conversations, as in [`llm_sft`](./sft). They are only used to measure the loss.

## Config

<!-- include: configs/llm/merge_ties.yaml -->

## Use

The shipped config merges the checkpoints of two other configs, so build those first:

```bash
uv run llmclick run configs/llm/sft_transformer.yaml
uv run llmclick run configs/llm/on_policy_distillation.yaml
uv run llmclick run configs/llm/merge_ties.yaml
```

- **Gate**: `loss_delta`, the merged model's held-out loss minus the base's; `loss`, `perplexity` and `base_loss` beside
  it. A low loss on these rows does not show that every model's skill survived: measure each one with
  [`evaluation_compare`](../../evaluation/compare).
- **Limits**: the models need the same architecture and vocabulary. Quantized checkpoints and checkpoints with a
  decision head are refused.
- **Output**: `output/merge-ties-qwen3-0.6b-<hash>/validate/checkpoint`, an ordinary checkpoint.
