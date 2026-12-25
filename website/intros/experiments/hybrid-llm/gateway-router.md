---
title: Gateway router
description: A decision model that names the task and the complexity of a Korean work request; two model families wrote and cross-labelled the data, and two small models were trained and compared.
---

# Experiment: a router for an LLM gateway

A gateway that serves several models has to decide, for each request, which one should answer: a small model for an
easy request, a large one for a hard one. This experiment trains a small decision model that reads the request and
answers two questions with a probability per option, without writing any text.

| Question | Options |
|---|---|
| `task` | `instruction_following`, `reasoning`, `coding`, `doc_write`, `summarization`, `extraction`, `closed_qa`, `open_qa`, `rewrite`, `data_analysis`, `other` |
| `complexity` | `low`, `medium`, `high` |

No new recipe was needed: `data_synthetic` makes the rows, `llm_decision_sft` trains, `evaluation_compare` measures.

## Results

200 generated requests were left out of training and answered one at a time.

| Model | Task accuracy | Complexity accuracy | ECE | Seconds a question (p50 / p95) |
|---|---|---|---|---|
| Qwen3.5-0.8B, untrained | 0.140 | 0.275 | 0.365 | 0.050 / 0.076 |
| Qwen3.5-0.8B, trained | 0.960 | 0.820 | 0.026 | 0.050 / 0.076 |
| Qwen3-0.6B, trained | 0.965 | 0.800 | 0.027 | 0.053 / 0.078 |

- **The two trained models are not separable.** The paired difference (Qwen3-0.6B minus Qwen3.5-0.8B) is +0.005 ± 0.033
  on the task and -0.020 ± 0.050 on the complexity.
- **No `high` request was called `low`** by either trained model, the mistake that would send a hard request to a small
  model. The most common one is `medium` called `low` or `high`, about one `medium` request in four.
- Latency was measured on one A100. A request takes two questions.

<!-- polygon: gateway-task -->

<!-- polygon: gateway-complexity -->

**What this does not show.** The right answers are the teachers' labels and the requests are generated, so the scores
are agreement with the teachers. Accuracy on requests and labels written by people has not been measured; the config
for it is `configs/evaluation/gateway_routing.yaml`.

## Data: two families check each other

One half of the requests was written by Claude and labelled by GPT, the other half the reverse
(`configs/data/gateway_routing_claude.yaml`, `configs/data/gateway_routing_gpt.yaml`). Both ran through the logged-in
command line tools (`claude_cli`, `codex_cli`).

1. **Write.** 33 seeds, three situations per task label. Each call names one of twelve fields of work and one of three
   difficulty levels, because repeated calls of a seed otherwise return the same few subjects.
2. **Label.** The other family labels each request three times: the task, and 0 to 2 points for each of five signals
   (steps, knowledge, context, constraints, output). The sum gives the complexity: 0 to 2 `low`, 3 to 5 `medium`, 6 or
   more `high`.
3. **Keep** a request only when the labeller's task equals the seed's; its complexity is the majority of the three sums.

Of 2,970 requests 2,760 stayed. `instruction_following` has the fewest (186; every other label has 241 to 266), and the
levels are 665 `low`, 1,314 `medium` and 781 `high`.

A request with attachments carries each file's kind, its whole size and its first 500 characters:

```text
Attachments: spreadsheet (4200 tokens)
--- spreadsheet ---
지점,2분기 매출,3분기 매출
강남,412,355

첨부한 매출 표에서 전분기보다 줄어든 지점을 찾아 줘.
```

Whoever calls the model has to build this text the same way.

## Training

`exclude` keeps the 200 comparison requests out of both sources, which leaves 2,560 rows for training and validation.
Both models use a LoRA adapter (r 16), the `readout` head and two epochs; `configs/llm/gateway_routing_small.yaml` is
the same config with Qwen3-0.6B.

<!-- include: configs/llm/gateway_routing.yaml -->

## Limits

- Single Korean requests only: no earlier turns were in the data.
- A clue that appears after a file's first 500 characters is invisible to the model.
- GPT labelled 41% of its half `high`, Claude 17% of the other. Whether the requests or the labellers differ was not
  checked.
