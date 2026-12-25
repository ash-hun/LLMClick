---
title: llm_kto
sidebar_label: llm_kto
description: Preference tuning from single answers labelled desirable or not; no pairs.
---

# `llm_kto`: thumbs up, thumbs down

KTO needs no pairs. Each row is one answer with a label, desirable or not, so ratings and thumbs-up/down logs train
directly. Desirable answers become more likely than under the base model and undesirable ones less likely.

## Rows

```json
{"prompt": "What is 9 plus 2? Reply with the number only.", "completion": "11", "label": true}
```

`label` is `true` or `false`, and `completion` must not be empty.

## Config

<!-- include: configs/llm/kto.yaml -->

## Use

```bash
uv run llmclick run configs/llm/kto.yaml
```

- **Gate**: `gap`, the mean token log-probability of the desirable held-out answers minus that of the undesirable ones;
  `desirable_logp` and `undesirable_logp` are the two sides. A side the held-out rows lack is left out, and so is `gap`.
- **Learning rate**: start low. Every answer ends with the same end-of-turn tokens, and undesirable rows push those down
  for all answers. On the sample rows with Qwen3.5-0.8B (6 steps) `2e-5` broke the model, `5e-6` lowered the desirable
  answers too, and `1e-6` widened the gap.
- **Uneven labels**: raise `method.desirable_weight` when desirable rows are the fewer.
- **Output**: `output/kto-qwen3.5-0.8b-<hash>/validate/checkpoint`. The [Data channel](../../data/synthetic) writes these
  rows with `select.assemble: kto`.
