---
title: Model performance
description: Polygon charts of the models this repository builds on and the models it built, with what each chart can and cannot tell.
---

# Model performance

Every chart on this page is a polygon: one axis per benchmark, label or metric, one shape per model, the centre the
worst score and the outer ring the best. A larger shape is a better model, and a dent is a weakness. The table under
each chart has the exact numbers.

| Question | Chart | Compares |
|---|---|---|
| Which base model should I start from? | [Base models](#base-models) | seven small LLMs, one harness, measured here |
| Did training a decision model help, and where does it still fail? | [Gateway router](#decision-models-the-gateway-router) | the untrained model and two trained ones, per label |
| Which voice sounds clean and like the speaker? | [Jarvis voices](#voices) | six voices on the same 48 lines |

**Scores from different charts do not compare.** Each chart has its own items, metric and scale; read one chart at a
time, and along an axis rather than across axes.

## Base models

<!-- polygon: measured-small-llms -->

Qwen3-1.7B and Qwen3.5-2B take the top score on five of the seven axes, and no gap between the two is larger than the measurement's
uncertainty. Below 1B, Qwen3-0.6B and Qwen3.5-0.8B are close to each other on most axes. The error of each task, and
the scores the model authors published, are in the [LLM Performance Survey](./llm-performance).

## Decision models: the gateway router

A router that reads a Korean work request and names its task (eleven labels) and its complexity (three levels) in one
forward pass per question. The [experiment page](../experiments/hybrid-llm/gateway-router) has the data and the
training.

<!-- polygon: gateway-task -->

Before training the model answers most requests with `closed_qa`; after it, every label is found at least 84% of
the time. The two trained models are not separable: over all 200 requests their accuracy is 0.960 and 0.965, a
difference inside the 95% interval. With 18 or 19 requests a label, one request moves an axis by more than 5 points,
so a difference between the two shapes on a single axis is not evidence.

<!-- polygon: gateway-complexity -->

The untrained shape reaches the ring on `high` only because that model calls all but one of the 200 requests `high`. Recall alone
rewards that; the other two axes at zero show it. `medium` stays the weak level after training.

The right answers here are labels written by teacher models, not by people, so these charts show agreement with the
teachers on generated requests.

## Voices

<!-- polygon: jarvis-voices -->

The two Qwen3-TTS voices lead on sound quality (UTMOS, DNSMOS) and on being heard correctly; speaker similarity hardly
differs. The axes have different ranges, given in the chart's title. The
[Jarvis voice agent](../experiments/speech/jarvis-agent) explains the voices.

## Draw one for your own models

[`evaluation_compare`](./compare) draws the same chart for the runs you name, as `axes.svg` in its report directory.
Each axis is the mean of the metrics listed for it:

```yaml
axes:
  knowledge: [mmlu, mmlu_pro]                  # benchmarks
  math: [gsm8k]
  decide: [decision:nothink:accuracy]          # a decision metric
  sts: [embedding:STSBenchmark]                # an MTEB task
```

To put a chart on this site, add a figure to a YAML file under `website/data/` (models, one list of scores per axis,
the source) and write `<!-- polygon: <id> -->` in a page's intro.
