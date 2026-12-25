---
title: llm_pretrain
sidebar_label: llm_pretrain
description: Continued pretraining on plain text, packed into full-length blocks.
---

# `llm_pretrain`: more text

Continued pretraining teaches a model a language or a domain from plain text, before any instruction tuning. Documents
are joined, separated by the end token, and cut into blocks of `training.max_length`; every token is a target, so
nothing is lost to padding and no document is too long.

## Rows

```json
{"text": "언어 모델을 미세조정하면 응답 품질이 좋아집니다."}
```

## Config

This config first adds Korean words to the tokenizer. Run [`configs/llm/tokenizer_ko.yaml`](./tokenizer) before it, or
remove `model.tokenizer` to keep the tokenizer as it is.

<!-- include: configs/llm/pretrain_ko.yaml -->

## Use

```bash
uv run llmclick run configs/llm/tokenizer_ko.yaml
uv run llmclick run configs/llm/pretrain_ko.yaml
```

- **Gate**: `nll_per_char`, the loss per character. Use it to compare models whose tokenizers cut the text differently;
  `loss` and `perplexity` are per token.
- **Forgetting**: on a long run, mix in text of the kind the model already knows as a second source, and set the share
  with each source's `limit`.
- **Memory**: the tokens of the whole corpus are held in memory.
- **Output**: `output/pretrain-ko-qwen3-0.6b-<hash>/validate/checkpoint`. Continue with [`llm_sft`](./sft) through
  `model.init`.
