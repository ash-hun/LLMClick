---
title: llm_tokenizer
sidebar_label: llm_tokenizer
description: Finds the words of your corpus worth adding to a tokenizer, and the tokens they save.
---

# `llm_tokenizer`: words worth one token

A tokenizer built mostly on English cuts Korean or domain words into many pieces, which makes text longer and slower.
This recipe counts the words of your corpus and picks those that would save the most tokens. No model is trained; a
training recipe applies the words with `model.tokenizer`.

## Rows

```json
{"text": "언어 모델을 미세조정하면 응답 품질이 좋아집니다."}
```

## Config

<!-- include: configs/llm/tokenizer_ko.yaml -->

## Use

```bash
uv run llmclick run configs/llm/tokenizer_ko.yaml
```

- **Gate**: `token_reduction`, the share of held-out tokens the words save. `base_chars_per_token` and
  `chars_per_token` are the lengths before and after, `words` the number picked.
- **Output**: `train/tokens.txt` in the experiment directory, one word a line, for `model.tokenizer.tokens_file`.
- **Next**: a model has to learn the new tokens, so train with them; [`llm_pretrain`](./pretrain) is the usual first step.
- **Limits**: byte-level BPE tokenizers only (Qwen, Llama 3, GPT-2). A model with a changed vocabulary cannot be merged
  with, or distilled from, one that kept the original.

## Using the words in a training recipe
