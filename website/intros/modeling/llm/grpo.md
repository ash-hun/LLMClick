---
title: llm_grpo
sidebar_label: llm_grpo
description: Group Relative Policy Optimization; completions are sampled, rewarded and reinforced against their group's mean.
---

# `llm_grpo`: rewards

GRPO improves a model on tasks whose answers can be checked: arithmetic, an exact label, valid JSON, a rule. For
every prompt the model samples a group of completions, a reward function scores each, and the completions above their
group's mean are reinforced. No value network is needed: the group is the baseline.

## Rows

```json
{"prompt": "What is 9 plus 2? Reply with the number only.", "answer": "11"}
```

`prompt` is a string or chat messages; the other keys are what the reward reads.

| `method.reward.name` | Scores |
|---|---|
| `exact_match`, `contains` | the completion against `answer` |
| `last_number` | the last number in the completion against `answer`, for GSM8K-style problems |
| `regex` | whether the completion matches `pattern` |
| `length` | full marks up to `max_chars`, falling to none at twice that |
| `judge` | a teacher model against a `rubric`; one call per completion |
| `reward_model` | a checkpoint of [`llm_reward`](./reward) |
| `weighted` | a weighted sum of the others (`parts`) |

## Config

<!-- include: configs/llm/grpo.yaml -->

`configs/llm/grpo_gsm8k.yaml` trains on GSM8K word problems from the Hub with the `last_number` reward.
`configs/llm/grpo_weighted.yaml` adds a format and a length term to correctness, and `configs/llm/grpo_gspo.yaml` reuses
each sampled group for two steps with GSPO's clip (`method.policy_loss`: `ppo`, `gspo` or `cispo`).

## Use

```bash
uv run llmclick run configs/llm/grpo.yaml
```

- **Gate**: `reward`, the mean reward of the greedy completion on held-out prompts.
- **Cost**: sampling dominates. `method.group_size` completions per prompt, each up to `method.max_new_tokens`;
  `training.max_length` must leave room for them, and the length check counts them before the first step.
- **With tools**: [`llm_agent_rl`](./agent-rl) rewards several turns with tool calls the same way.
- **Output**: `output/grpo-qwen3.5-0.8b-<hash>/validate/checkpoint`.

## Reusing sampled groups, and writing a reward
