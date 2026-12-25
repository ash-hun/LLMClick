---
title: llm_orpo
sidebar_label: llm_orpo
description: Preference pairs and supervised fine-tuning in one loss, with no reference model.
---

# `llm_orpo`: pairs, without a reference model

ORPO trains on the same pairs as [`llm_dpo`](./dpo) but adds the preference to ordinary fine-tuning: the loss is the
next-token loss on `chosen` plus a term that raises the odds of `chosen` over `rejected`. Nothing is measured against
the base model, so there is no reference pass before training, and it can start from a base model that has had no SFT.

## Rows

```json
{"prompt": "What is 9 plus 2? Reply with the number only.", "chosen": "11", "rejected": "9"}
```

`prompt` is a string or a list of chat messages.

## Config

<!-- include: configs/llm/orpo.yaml -->

## Use

```bash
uv run llmclick run configs/llm/orpo.yaml
```

- **Gate**: `accuracy`, the share of held-out pairs where `chosen` has the higher odds; `margin` is the mean log-odds
  difference.
- **Settings**: `method.lam` weighs the preference term against the fine-tuning loss.
- **Output**: `output/orpo-qwen3.5-0.8b-<hash>/validate/checkpoint`.
