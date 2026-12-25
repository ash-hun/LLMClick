---
title: llm_reward
sidebar_label: llm_reward
description: A Bradley-Terry reward model that gives one score per answer, for llm_grpo.
---

# `llm_reward`: a reward model

Some answers cannot be checked by a rule. A reward model learns from preference pairs to give each answer one score,
and [`llm_grpo`](./grpo) can then train against that score. The score has no fixed range; only the order and the gaps
between answers to the same prompt mean something.

## Rows

The pairs of [`llm_dpo`](./dpo):

```json
{"prompt": "What is 9 plus 2? Reply with the number only.", "chosen": "11", "rejected": "9"}
```

## Config

<!-- include: configs/llm/reward.yaml -->

## Use

```bash
uv run llmclick run configs/llm/reward.yaml
```

Then name the checkpoint in a GRPO config, alone or as a part of `weighted`:

```yaml
method:
  reward: {name: reward_model, path: output/reward-qwen3.5-0.8b-<hash>/validate/checkpoint}
```

- **Gate**: `accuracy`, the share of held-out pairs whose `chosen` answer scores higher; `margin` is the mean score
  difference.
- **Output**: a sequence classifier with one output (`AutoModelForSequenceClassification`), the format other trainers
  and reward-model servers read.
- **In GRPO**: one reward model is loaded per process and scores one completion at a time.
