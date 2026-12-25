---
title: llm_multi_teacher_on_policy_distillation
sidebar_label: llm_multi_teacher_on_policy_distillation
description: On-policy distillation with one teacher per domain and an optional outcome reward.
---

# `llm_multi_teacher_on_policy_distillation`: one teacher per domain

[On-policy distillation](./on-policy-distillation) with several teachers. Each row names a `domain`, and that domain's
teacher grades the student's answer. Use it to gather specialists, such as your own fine-tunes for different domains,
into one small model.

With `method.reward` each answer is also scored by a rule or a model, as in [`llm_grpo`](./grpo). Where the reward knows
the right answer, the student can do better than its teachers.

## Rows

```json
{"prompt": "What is 9 plus 2? Reply with the number only.", "domain": "math", "answer": "11"}
```

A `domain` without a teacher in the config is refused before training. `answer` is only needed when the reward reads it.

## Config

<!-- include: configs/llm/multi_teacher_on_policy_distillation.yaml -->

## Use

```bash
uv run llmclick run configs/llm/multi_teacher_on_policy_distillation.yaml
```

- **Gate**: `reverse_kl` and `teacher_logp`, overall and per domain (`reverse_kl/math`), and `reward` when one is set.
- **Settings**: `method.reward` compares the answers to one prompt, so it needs `method.samples` of 2 or more;
  `method.reward_weight` weighs it against the teachers.
- **Memory**: all teachers stay loaded together. The shipped pair takes about 16 GB (Qwen3-4B) and 7 GB (Qwen3-1.7B) in
  FP32, beside the student.
- **Vocabulary**: every teacher must share the student's.
- **Output**: `output/multi-teacher-on-policy-distillation-qwen3-0.6b-<hash>/validate/checkpoint`.
