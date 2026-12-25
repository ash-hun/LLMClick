---
title: llm_agent_rl
sidebar_label: llm_agent_rl
description: Reinforcement learning over several turns in which the model calls tools.
---

# `llm_agent_rl`: rewards for using tools

[`llm_grpo`](./grpo) rewards one answer. This recipe rewards a whole trajectory: the model may call a tool, reads the
result, and goes on for up to `max_turns` turns. A turn without a call is the final answer, the reward scores it, and
the trajectories of one prompt are compared with each other.

## Rows

```json
{"prompt": "What is 1000 times 100? Use the calculator, then reply with the number only.", "answer": "100000"}
```

The other keys are what the reward reads. The tools come from the environment, not from the row.

| `method.environment` | Tool |
|---|---|
| `{name: calculator}` | `calculate(expression)`: arithmetic, parsed and never executed as code |
| `{name: lookup, path: <docs.jsonl>}` | `search(query)` over a local file of `{"title", "text"}` documents |

## Config

<!-- include: configs/llm/agent_rl.yaml -->

## Use

```bash
uv run llmclick run configs/llm/agent_rl.yaml
```

- **Gate**: `reward`, the mean reward of greedy trajectories. Beside it: `turns`, `tool_calls`, `malformed` (ended on a
  call that could not be read) and `answered` (reached a final answer).
- **Settings**: the rewards and the policy settings of `llm_grpo` (`policy_loss`, `clip`, `beta`, `iterations`, ...)
  work here too. `max_new_tokens` counts per turn.
- **Before it**: if the base model rarely calls a tool, teach the format first with
  [tool-calling SFT](./sft#tool-calls) and start from that checkpoint (`model.init`).
- **Output**: `output/agent-rl-qwen3-0.6b-<hash>/validate/checkpoint`.

## Write an environment
