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

Compare the result with the model you started from on the same held-out recordings, with
[`evaluation_custom`](../../evaluation/custom) and `checkpoint: base`:

```yaml
pipeline: {recipe: evaluation_custom, name: cohere-nano-base, task_type: Evaluation}
model: {experiment: output/cohere-transcribe-2-nano-<hash>, checkpoint: base}
data: {sources: [{name: local_jsonl, path: output/cohere-transcribe-2-nano-<hash>/data/validation.jsonl}]}
```

The checkpoint loads with transformers 5.27 or later like the Hub model. Reading a file by its path also needs
`pip install "transformers[audio]"`, which this repository does not install:

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

path = "output/cohere-transcribe-2-nano-<hash>/validate/checkpoint"
processor, model = AutoProcessor.from_pretrained(path), AutoModelForSpeechSeq2Seq.from_pretrained(path)
inputs = processor.apply_transcription_request("command.wav", language="ko").to(model.device, dtype=model.dtype)
print(processor.decode(model.generate(**inputs), skip_special_tokens=True)[0])
```

## How it works
