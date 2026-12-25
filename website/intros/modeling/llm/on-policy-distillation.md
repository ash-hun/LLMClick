---
title: llm_on_policy_distillation
sidebar_label: llm_on_policy_distillation
description: A larger teacher grades every token of the answers the student writes itself.
---

# `llm_on_policy_distillation`: learn from a larger model

The student answers the prompts itself, and a larger teacher scores every token the student chose. Tokens the teacher
finds unlikely are pushed down. The student therefore learns where its own answers go wrong, instead of imitating text
it would not have written.

## Rows

```json
{"prompt": "What is 9 plus 2? Reply with the number only."}
```

Only `prompt` is read; no answers are needed.

## Config

<!-- include: configs/llm/on_policy_distillation.yaml -->

## Use

```bash
uv run llmclick run configs/llm/on_policy_distillation.yaml
```

- **Gate**: `reverse_kl`, how much more likely the student finds its own greedy answers than the teacher does, per token
  (lower is better), and `teacher_logp`, the teacher's mean token log-probability of them.
- **One vocabulary**: teacher and student must share a tokenizer vocabulary. Qwen3 models do; Qwen3 and Qwen3.5 do not,
  and neither does a student whose tokenizer was [extended](./tokenizer). A mismatch is refused at load.
- **Memory**: the teacher stays beside the student during training (Qwen3-1.7B in FP32 is about 7 GB).
- **Output**: `output/on-policy-distillation-qwen3-0.6b-<hash>/validate/checkpoint`.

To learn from several specialists, use [`llm_multi_teacher_on_policy_distillation`](./multi-teacher-on-policy-distillation).
