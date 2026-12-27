---
title: Modeling overview
description: What the Modeling channel builds, the recipe for each kind of model, and the three steps every recipe runs.
---

# Modeling overview

The Modeling channel turns one YAML into one trained model that has passed a validation gate. It covers five kinds
of model, from a chat model to the detector that wakes a voice agent, and every one of them is built the same way:
read and check the rows, train, validate on rows training never saw. Only a model that passes is handed on.

![Modeling channel flow](/img/modeling-flow.svg)

## What it builds

| Kind of model | Recipe (`pipeline.recipe`) | Learns from | Base models (`model.architecture`) | Result |
|---|---|---|---|---|
| Chat and instruction LLM | [`llm_sft`](./llm/sft), [`llm_instruction`](./llm/instruction) | conversations; instruction, input, output records | `transformer` (Qwen3-0.6B, 1.7B), `hybrid` (Qwen3.5-0.8B, 2B) | a `save_pretrained` checkpoint |
| Preference-tuned LLM | [`llm_dpo`](./llm/dpo), [`llm_orpo`](./llm/orpo), [`llm_simpo`](./llm/simpo), [`llm_kto`](./llm/kto) | a better and a worse answer to the same prompt; for KTO single labelled answers | same | same |
| Reward-tuned LLM | [`llm_grpo`](./llm/grpo), [`llm_agent_rl`](./llm/agent-rl) | prompts with a checkable answer, answered at once or with tools | same | same |
| Reward model | [`llm_reward`](./llm/reward) | a better and a worse answer to the same prompt | same | a sequence classifier with one score |
| Distilled LLM | [`llm_on_policy_distillation`](./llm/on-policy-distillation), [`llm_multi_teacher_on_policy_distillation`](./llm/multi-teacher-on-policy-distillation) | prompts, and one or more larger teachers | same | a `save_pretrained` checkpoint |
| LLM for a language or domain | [`llm_tokenizer`](./llm/tokenizer), then [`llm_pretrain`](./llm/pretrain) | plain text | same | a word list; a checkpoint |
| Merged or quantized LLM | [`llm_merge`](./llm/merge), [`llm_quantize`](./llm/quantize) | checkpoints you already have; nothing is trained | same | one checkpoint, or a GGUF file |
| Decision model | [`llm_decision_sft`](./decision/sft), [`llm_decision_cispo`](./decision/cispo), then [`llm_decision_export`](./decision/export) to serve it with vLLM | a state and typed questions about it | same, plus a head: `readout` or `pointer` | the checkpoint with a calibrated head |
| Embedding model | [`embedding_contrastive`](./embedding/contrastive) | query, positive and optional negative texts | `bi_encoder` (Qwen3-Embedding-0.6B) | the checkpoint, pooling included |
| Speech recognizer | [`asr_cohere`](./speech/asr-cohere) | recordings and their texts | `cohere_transcribe` (Cohere Transcribe 2, 2 Nano) | a `save_pretrained` checkpoint |
| Voice (TTS) | [`tts_piper`](./speech/tts-piper) | recordings and their texts | a Piper (VITS) checkpoint, `medium` or `high` | `voice.onnx` and fixed replies as WAV |
| Voice (TTS) | [`tts_qwen`](./speech/tts-qwen) | recordings and their texts | a Qwen3-TTS Base model on MLX | `reference.wav`, `voice.json` and fixed replies as WAV |
| Wake word detector | [`wakeword`](./speech/wakeword) | recordings of the name and of everything else | openWakeWord's frozen features with a small head | `<phrase>.onnx` for openWakeWord |

## Pick a recipe by the data you have

- **Conversations** (`messages` with user and assistant turns): `llm_sft`.
- **Instruction, input, output records**: `llm_instruction`.
- **Pairs of a better and a worse answer**: `llm_dpo`; `llm_orpo` or `llm_simpo` to skip the reference model; `llm_reward`
  to turn the pairs into a reward.
- **Single answers marked good or bad** (ratings, thumbs up or down): `llm_kto`.
- **Prompts with a checkable answer** (a number, an exact string, a rule): `llm_grpo`, or `llm_agent_rl` when the
  model should call tools on the way.
- **Prompts only, and a larger model that answers them well**: `llm_on_policy_distillation`.
- **Plain text** of a language or a domain: `llm_pretrain`, after `llm_tokenizer` if its words split into many tokens.
- **No rows, but several fine-tunes or a model that is too large**: `llm_merge`, `llm_quantize`.
- **A state and a question with fixed options** (route, classify, rate): `llm_decision_sft`, then
  `llm_decision_cispo` if reasoning before the decision should help.
- **Query and document pairs** for retrieval: `embedding_contrastive`.
- **Recordings and what they say**, to recognize speech: `asr_cohere`.
- **Recordings of a voice**: `tts_piper`, or `tts_qwen` to clone it without training. **Recordings of a name**: `wakeword`.

No rows yet? The [Data channel](../data/overview) makes them, in the format each recipe reads.

## What every recipe shares

- **One YAML, one experiment.** `pipeline.recipe` picks the recipe, the other sections say what to build. The
  experiment directory is `output/<name>-<hash>/`; the same YAML run twice builds nothing the second time.
- **The validation gate.** `validate` follows `train` and cannot be left out. `validation.min` and `validation.max`
  name the recipe's metrics; a miss stops the run, and `<experiment>/validate/checkpoint` exists only for a model
  that passed. Later recipes (evaluation, a second training stage through `model.init`) read that link.
- **Checks before spending compute.** Every row is checked against the recipe's format and measured against
  `training.max_length` before the first step, so a bad row stops the run at the start, not hours in.
- **Resume after a crash.** Training keeps a snapshot and continues from it with the same batches and the same
  random draws, so an interrupted run ends with the weights an uninterrupted one would have.

The pages below go one level down: a family's page explains what its recipes share, and each recipe's page shows
its row format, the YAML the repository ships, and how to run it.
