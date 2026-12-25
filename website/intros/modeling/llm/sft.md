---
title: llm_sft
sidebar_label: llm_sft
description: Supervised fine-tuning on conversations; the loss is on every assistant turn.
---

# `llm_sft`: conversations

Supervised fine-tuning teaches a model to answer the way your conversations answer. Use it when you have dialogues,
one turn or many, whose assistant turns are the replies you want. The model learns every assistant turn and only
those: user and system turns are context.

## Rows

```json
{"messages": [{"role": "user", "content": "What is 9 plus 2?"}, {"role": "assistant", "content": "9 plus 2 is 11."}]}
```

A row may start with a `system` turn, holds any number of user and assistant turns, and ends with an assistant turn. The base model's chat template
formats them, so a Qwen3 model and a Qwen3.5 model see their own format.

## Config

<!-- include: configs/llm/sft.yaml -->

`configs/llm/sft_transformer.yaml` is the same recipe on Qwen3-0.6B, and `configs/llm/sft_lora.yaml` trains a LoRA
adapter instead of every weight. `configs/llm/sft_qlora.yaml` loads the frozen base in 4 bits beside the adapter
(`training.adapter.quantize: nf4`; CUDA and `uv sync --extra quantize`), so a larger model fits the same GPU.

## Tool calls

A row may carry `tools` (JSON schemas) and assistant turns with `tool_calls`; a `tool` turn holds the result. The model's
chat template writes them in its own format. The calls are trained, the results are context.

```json
{"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
 "messages": [{"role": "user", "content": "How is the weather in Seoul?"},
              {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Seoul"}}}]},
              {"role": "tool", "content": "18 degrees, clear"},
              {"role": "assistant", "content": "It is 18 degrees and clear in Seoul."}]}
```

`configs/llm/sft_tools.yaml` is the shipped example. Its gate is `tool_call_exact`, the share of held-out calls the
model writes token for token.

## Reasoning before the answer

An assistant turn with `reasoning_content` trains the reasoning as a thinking block and then the answer:

```json
{"messages": [{"role": "user", "content": "What is 12 times 3?"},
              {"role": "assistant", "content": "The answer is 36.", "reasoning_content": "10 times 3 is 30, 2 times 3 is 6, and 30 plus 6 is 36."}]}
```

Set `model.template: {enable_thinking: true}`, as `configs/llm/sft_thinking.yaml` does. Validation then reports
`reasoning_loss` and `answer_loss` apart.

## Use

```bash
uv run llmclick run configs/llm/sft.yaml
```

- **Gate**: `validation.max: {loss: ...}` on the held-out conversations; `perplexity` is reported too, and the
  metrics above when the rows have tool calls or reasoning.
- **Output**: `output/sft-qwen3.5-0.8b-<hash>/validate/checkpoint`, a `save_pretrained` directory with its tokenizer.
- **Next**: score it on your rows with [`evaluation_custom`](../../evaluation/custom) and against the base model with
  [`evaluation_compare`](../../evaluation/compare).
