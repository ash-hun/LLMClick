---
title: llm_simpo
sidebar_label: llm_simpo
description: Preference pairs compared by the mean token log-probability, with a target margin and no reference model.
---

# `llm_simpo`: pairs, compared per token

SimPO also trains on the pairs of [`llm_dpo`](./dpo) without a reference model. It compares the mean log-probability per
token of the two answers and asks `chosen` to win by a margin. The mean rather than the sum keeps a long answer from
winning or losing by its length.

## Rows

```json
{"prompt": "What is 9 plus 2? Reply with the number only.", "chosen": "11", "rejected": "9"}
```

`prompt` is a string or a list of chat messages.

## Config

<!-- include: configs/llm/simpo.yaml -->

## Use

```bash
uv run llmclick run configs/llm/simpo.yaml
```

- **Gate**: `accuracy`, the share of held-out pairs where `chosen` has the higher mean token log-probability; `margin`
  is the mean difference.
- **Settings**: `method.beta` scales the difference and `method.gamma` is the margin the scaled difference must exceed.
  `beta` is larger than DPO's because it scales a per-token mean.
- **Output**: `output/simpo-qwen3.5-0.8b-<hash>/validate/checkpoint`.
