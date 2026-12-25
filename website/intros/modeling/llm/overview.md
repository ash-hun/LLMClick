---
title: LLM recipes
description: The recipes that tune, distill, merge and shrink a generative language model, the base models they accept, and the training block they share.
---

# LLM recipes

These recipes work on a generative language model. The training ones differ in what a row is and what the loss rewards,
and share everything else: the base models, the training block, LoRA, resume and the validation gate.

## Learn from examples

| Recipe | A row is | The loss | Validation metrics |
|---|---|---|---|
| [`llm_sft`](./sft) | a conversation (`messages`) | next-token loss on every assistant turn | `loss`, `perplexity` |
| [`llm_instruction`](./instruction) | `instruction`, optional `input`, `output` | next-token loss on the output only | `loss`, `perplexity` |
| [`llm_pretrain`](./pretrain) | plain `text` | next-token loss on every token | `nll_per_char`, `loss`, `perplexity` |

## Learn from preferences

| Recipe | A row is | The loss | Validation metrics |
|---|---|---|---|
| [`llm_dpo`](./dpo) | `prompt`, `chosen`, `rejected` | prefer `chosen` more than the base model does | `accuracy`, `margin` |
| [`llm_orpo`](./orpo) | the same | fine-tuning on `chosen` plus an odds-ratio term; no reference model | `accuracy`, `margin` |
| [`llm_simpo`](./simpo) | the same | a margin on the mean token log-probability; no reference model | `accuracy`, `margin` |
| [`llm_kto`](./kto) | `prompt`, `completion`, `label` | raise desirable answers, lower undesirable ones | `gap` |

## Learn from rewards

| Recipe | A row is | The loss | Validation metrics |
|---|---|---|---|
| [`llm_grpo`](./grpo) | `prompt` and what the reward reads (`answer`) | reinforce sampled completions above their group's mean reward | `reward` |
| [`llm_agent_rl`](./agent-rl) | the same | the same, over several turns with tool calls | `reward`, `answered`, `malformed` |
| [`llm_reward`](./reward) | `prompt`, `chosen`, `rejected` | score `chosen` above `rejected`; the result is a reward for `llm_grpo` | `accuracy`, `margin` |

## Learn from a larger model

| Recipe | A row is | The loss | Validation metrics |
|---|---|---|---|
| [`llm_on_policy_distillation`](./on-policy-distillation) | `prompt` | a teacher grades every token of the student's own answer | `reverse_kl`, `teacher_logp` |
| [`llm_multi_teacher_on_policy_distillation`](./multi-teacher-on-policy-distillation) | `prompt`, `domain` | the same, with one teacher per domain and an optional reward | the same, also per domain |

## Change a model without training it

These keep the stage names `data`, `train` and `validate`, so every other recipe reads their result like a trained model,
but the `train` stage does the conversion instead of training.

| Recipe | Does | Validation metrics |
|---|---|---|
| [`llm_tokenizer`](./tokenizer) | picks the words worth adding to a tokenizer | `token_reduction` |
| [`llm_merge`](./merge) | combines fine-tunes of one base | `loss_delta` |
| [`llm_quantize`](./quantize) | stores the weights in fewer bits, or writes a GGUF file | `loss_delta`, `size_mb` |

## Base models

| `model.architecture` | Models | What it is |
|---|---|---|
| `transformer` | Qwen3-0.6B, Qwen3-1.7B | a decoder-only transformer: full attention in every layer |
| `hybrid` | Qwen3.5-0.8B, Qwen3.5-2B | Gated DeltaNet linear-attention layers mixed with full-attention layers; the vision tower stays frozen |

Pin `model.revision` to a commit so a run today and a run next month load the same weights. `model.init` starts
from a checkpoint of an earlier experiment instead (`<experiment>/validate/checkpoint`).

## The training block

```yaml
training:
  epochs: 1
  lr: 1.0e-5
  batch_size: 4
  accumulation: 2                       # optimizer step every 2 batches
  max_length: 512                       # every row is measured against it before the first step
  eval_every: 50                        # optional: held-out metrics during training
  adapter: {name: lora, r: 16, alpha: 32, dropout: 0.05}   # optional: omit to train every weight in FP32
```

With `adapter` only the LoRA weights train and the resume snapshot holds just them; the adapter is folded into the
base weights when the checkpoint is written, so a LoRA checkpoint loads like a fully trained one. Which layers are
adapted comes from the architecture (attention projections; for `hybrid` also the linear-attention projections)
unless `targets` names others.

| For a model that does not fit, or a faster run | Setting |
|---|---|
| Less memory for activations | `training.gradient_checkpointing: true` |
| The frozen base in 4 or 8 bits (QLoRA) | `training.adapter.quantize: nf4` or `int8`; CUDA and `uv sync --extra quantize` |
| Several GPUs of one server | `training.devices: N`; each holds the whole model, `batch_size` is split between them |

## Run one

```bash
uv run llmclick validate configs/llm/sft.yaml     # experiment key and stage plan, nothing runs
uv run llmclick run configs/llm/sft.yaml          # data, train, validate
```

The shipped `configs/llm/` files are pilots: sample rows from `samples/` and `max_steps: 4`. Point `data.sources` at
your rows and remove `max_steps` for a real run. The checkpoint lands at `output/<name>-<hash>/validate/checkpoint`
and loads with `AutoModelForCausalLM.from_pretrained` (a `hybrid` model with `AutoModelForImageTextToText`, a reward model
with `AutoModelForSequenceClassification`).
