---
title: asr_cohere
sidebar_label: asr_cohere
description: Fine-tunes Cohere Transcribe 2 on recordings and their texts, and measures word and character error rate.
---

# `asr_cohere`: speech to text for your recordings

A general speech recognizer misses what it rarely heard: names of products and people, a trade's vocabulary, one
microphone, one accent. This recipe fine-tunes Cohere Transcribe 2, an open-weight recognizer (Apache-2.0) for 14
languages including Korean, on recordings with their texts, and checks it on recordings it never trained on.

## Rows

`audio` (a 16-bit PCM WAV of at most 30 seconds, at any sample rate), `text`, and an optional `language` that wins
over `method.language`. [`data_speech`](../../data/speech) writes such rows; a `metadata.csv` of `<audio>|<text>`
lines works too.

## Config

<!-- include: configs/asr/cohere_nano.yaml -->

## Use

```bash
uv run llmclick run configs/asr/cohere_nano.yaml   # 456M: Apple silicon or one GPU
uv run llmclick run configs/asr/cohere.yaml        # 2.1B: a CUDA GPU
```

## How it works
