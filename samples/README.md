# Sample rows

Small rows per recipe (eighty arithmetic rows, or 120 policy records for the decision recipes), written by hand-rolled code and free of any licence. They exist so every
config under `configs/llm/` and `configs/embedding/` runs offline in minutes; they are not training data worth keeping.

| File | Recipe | Row shape |
|---|---|---|
| `llm_sft.jsonl` | `llm_sft` | `messages` ending with an assistant turn |
| `llm_tool_sft.jsonl` | `llm_sft` | `tools`, `messages` with `tool_calls` and `tool` turns (three made-up functions; one row in four answers without a call) |
| `llm_pretrain_ko.jsonl` | `llm_tokenizer`, `llm_pretrain` | `text`: 120 short Korean paragraphs about training language models, from fixed sentence parts |
| `llm_think_sft.jsonl` | `llm_sft` | `messages` whose assistant turn has `reasoning_content` (the steps of a two-digit sum or product) before the answer |
| `llm_instruction.jsonl` | `llm_instruction` | `instruction`, `input`, `output` |
| `llm_dpo.jsonl` | `llm_dpo`, `llm_orpo`, `llm_simpo`, `llm_reward` | `prompt`, `chosen`, `rejected` |
| `llm_kto.jsonl` | `llm_kto` | `prompt`, `completion`, `label` (the first forty DPO pairs, each split into a desirable and an undesirable row) |
| `llm_agent_rl.jsonl` | `llm_agent_rl` | `prompt`, `answer`: products, sums and quotients of four-digit numbers, to work out with the calculator |
| `llm_grpo.jsonl` | `llm_grpo`, `llm_on_policy_distillation` | `prompt`, `answer` (read by the `exact_match` reward; `llm_on_policy_distillation` reads the prompt only) |
| `llm_multi_teacher_on_policy_distillation.jsonl` | `llm_multi_teacher_on_policy_distillation` | `prompt`, `domain` (`math` or `chat`), `answer` (read by the `contains` reward) |
| `llm_decision.jsonl` | `llm_decision_sft`, `llm_decision_cispo` | `state`, `questions` (120 records, 360 questions of type choice, noul and score) |
| `embedding_contrastive.jsonl` | `embedding_contrastive` | `query`, `positive`, `negative` |
| `gateway_routing_requests.jsonl` | `evaluation_decision` through the `decision_requests` source | `id`, `instruction`, `attachments` (`type`, `tokens`), `task`, `complexity`: four hand-labelled requests showing the shape of the gateway routing evaluation set |

`evaluation/` holds evaluation sets made for an experiment. They stay local (not committed: the repository holds
recipes and the framework) and apart from the rows above, because the tests build their tiny model's tokenizer from
the sample files `tests/conftest.py` lists in `CORPUS`; a file added here leaves that model as it is. `configs/evaluation/route.yaml` reads
`evaluation/route_boundary.jsonl`: 19 requests routed by hand, listed in the jarvis-router experiment page.
`configs/evaluation/gateway_routing.yaml` reads `evaluation/gateway_routing_human.jsonl`: 330 Korean work requests
written and labelled by hand in the shape of `gateway_routing_requests.jsonl`; the `decision_requests` source adds the
two questions of `configs/data/gateway_routing_claude.yaml`.
