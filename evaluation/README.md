# Evaluation channel

Status: all five milestones built (`evaluation_custom`, `evaluation_benchmark`, `evaluation_compare`,
`evaluation_decision`, `evaluation_embedding`; contamination, the tracker and the API), and `evaluation_wakeword` for
the wake word detectors of the modeling channel. The design below was written
after a short survey of the benchmark landscape (October 2026); the survey's sources are at the end. What is still
open is listed under each recipe and in the milestone table.

## Built: `evaluation_custom`

```yaml
pipeline: {recipe: evaluation_custom, name: sft-on-my-rows}
model:
  experiment: output/sft-qwen3.5-0.8b-<hash>   # the experiment's config.yaml says how the model loads and is measured
  checkpoint: validate                          # validate | train | base (what it started from) | a checkpoint directory
data:
  sources: [{name: local_jsonl, path: my-rows.jsonl}]   # rows in the experiment's recipe format
evaluation: {batch_size: 8}
```

Stages: `rows` (read and check against the recipe) -> `score` (load the checkpoint, the recipe's `evaluate`) ->
`report` (`report.json`: model, settings, rows, scores, contamination). `base` is the baseline: the weights the
experiment started from, measured the same way. Rows over the experiment's `training.max_length` follow its
`training.overflow`. The score stage's fingerprint is the experiment's config and the checkpoint's content, so a
rebuilt experiment is a new evaluation and an unchanged one is cached.

## Built: `evaluation_benchmark`

```yaml
pipeline: {recipe: evaluation_benchmark, name: sft-benchmarks}
model: {experiment: output/sft-qwen3.5-0.8b-<hash>, checkpoint: validate}
benchmarks:
  preset: small_general            # or korean; `tasks` are added to it, a task named twice takes the listed settings
  tasks: [{name: kmmlu, num_fewshot: 5}]
  limit: 100                       # smoke: 100; standard: 1000; full: remove
decoding: {temperature: 0, max_new_tokens: 1024}
chat_template: false               # true for instruction-tuned checkpoints
evaluation: {batch_size: 8}
```

Needs `uv sync --extra eval` (lm-evaluation-harness; not in the Docker image unless built with it). One stage per
benchmark, named `score:<task>`, whose fingerprint is the checkpoint's content, the task, its few-shot count and
limit, the decoding settings, the device and the harness version: a benchmark added to the list is the only one
scored, and two evaluations of the same checkpoint share every matching benchmark run. Each stage keeps the
harness's full `results.json` and every scored item in `samples.jsonl`; the report holds the flattened scores
(`acc`, `acc_stderr`, ...), the item count, the few-shot count and the limit per benchmark, plus the settings.

Presets: `small_general` (mmlu, mmlu_pro, gsm8k, ifeval, hellaswag, arc_challenge, truthfulqa_mc2, winogrande)
and `korean` (kmmlu, haerae, kobest, click, hrm8k). Any other lm-evaluation-harness task name works in `tasks`.

`thinking: true | false` (with `chat_template: true`) passes `enable_thinking` to the chat template, as Qwen3 and
Qwen3.5 read it; `true` also makes the harness take the answer after `</think>`, so `decoding.max_new_tokens` must
leave room for the reasoning. `null` keeps the template's default. Thinking on and off are different stages.

A model without an experiment is scored by `model: {name: Qwen/Qwen3.5-0.8B, revision: <40-character commit>}`
(or a local directory without revision): the baseline every comparison needs, before any training. Only the
benchmark and embedding recipes (the latter with `architecture`) take it; the others need the recipe that trained the
model. Its reports carry `name` and `revision` instead of an experiment, and no contamination.

On a Mac (MPS) `evaluation.batch_size` is an upper bound for likelihood tasks: the harness computes the logits of a
whole batch at once, a Metal matrix product with 2^32 or more output elements kills the process without a Python
error (5-shot MMLU at batch 8 with a 248k-token vocabulary asks for about 6.2 billion), and the logits and their
log-softmax are held together. The stage groups the requests by length and gives each group the largest batch whose
logits stay within 2^30 elements (4 GiB), so long prompts run in smaller batches and short ones keep the configured size.
It also empties the MPS cache before each batch: batches of ever-changing shape otherwise grow the cache until the Mac
swaps (50 GB on 5-shot MMLU, against 12 to 14 GB with it emptied).
Measured on an M4 Pro with Qwen3.5-0.8B: hellaswag, gsm8k and ifeval at 10 items each take 13, 42 and 30 seconds, and
5-shot MMLU at 100 items per subject (5,700) takes 66 minutes; the full preset at 100 items per task belongs on a GPU.

## Built: contamination, tracker, API

Every report carries `contamination`: the overlap between the evaluation items (rows, benchmark documents as the
harness logged them, decision questions) and the rows the experiment trained on (`<experiment>/data/train.jsonl`):
`exact` (same text after case and whitespace normalization), `near` (at least half of an item's word 8-grams occur
in the training rows; includes the exact ones), `share_mean`, and the first flagged item indices. It is null for
`base` checkpoints (those weights never saw the rows) and for MTEB tasks. A comparison reports it per run. It is a
measurement, not a filter: the Data channel's leak filter is where contamination is prevented.

With `tracker: {enabled: true, project: ...}` the report is sent to wandb once per report stage directory: every
number in it as a summary metric (`scores/loss`, `benchmarks/hellaswag/value`, `contamination/exact`, ...) and the
same numbers as a table. As for training runs, `tracker` is not part of the identity, and a report already sent
to a project is not sent again.

`GET /api/evaluations?output_dir=./output&recipe=&experiment=` lists every evaluation report under an output
directory (headline scores, model, contamination); `GET /api/evaluations/{experiment}` returns one report in full.
`output_dir` must lie inside `API_PATHS`.

## Built: `evaluation_compare`

```yaml
pipeline: {recipe: evaluation_compare, name: sft-vs-base}
runs:
  - {label: base, experiment: output/sft-qwen3.5-0.8b-<hash>, checkpoint: base}     # the starting weights, or a Hub model: {label: qwen, name: Qwen/Qwen3.5-0.8B, revision: <commit>}
  - {label: final, experiment: output/sft-qwen3.5-0.8b-<hash>, checkpoint: validate}
  - {label: other, experiment: output/sft-lora-qwen3.5-0.8b-<hash>, checkpoint: validate}
benchmarks: {preset: small_general, limit: 100}                   # optional
rows: {sources: [{name: local_jsonl, path: my-rows.jsonl}]}        # optional: the recipes' own metrics
decision: {data: {sources: [{name: jevbench, path: data/jevbench}]}, think: both}   # optional: decision experiments
embedding: {tasks: [STSBenchmark, NFCorpus]}                        # optional: embedding experiments
axes: {knowledge: [mmlu, mmlu_pro], math: [gsm8k], decide: [decision:think:accuracy], sts: [embedding:STSBenchmark]}
```

Every run gets the benchmark stages of `evaluation_benchmark` (`score:<label>:<task>`) and the row stages of
`evaluation_custom` (`rows`, `rows:<label>`). Stages carry a scope, so their directories are shared across recipes
and names: what a single-model evaluation already measured is reused as it is, and adding a run scores only that
run. The report (`report.json`) holds per benchmark and run the primary metric (the first of exact_match, acc_norm,
acc, prompt_level_strict_acc, f1, ...), its standard error and item count; per row metric the value per run; and
`comparison`: the difference of every run to the base, with `decided` true when it lies outside the 95% interval of
the two measurements, false when inside (the Markdown marks it `~`: not decided), null when no standard error exists
(the recipes' own metrics; marked `?`). `axes.svg` is the polygon chart, `summary.md` the tables.

For decision runs the report adds two blocks per mode. `decision_pairs` compares every pair of runs on the questions both
answered, matched by the rows' `id`: the accuracy difference and its 95% interval, `decided` when the difference is
larger. Rows without an `id`, or with one used twice, give no pairs. `decision_mistakes` holds, per question, each
confusion (`label -> answer`) as the share of that label's items; the summary lists the twelve most frequent.

## Built: `evaluation_decision`

```yaml
pipeline: {recipe: evaluation_decision, name: decision-on-jevbench}
model: {experiment: output/decision-pointer-qwen3.5-0.8b-<hash>, checkpoint: validate}
data: {sources: [{name: jevbench, path: data/jevbench}]}   # or local_jsonl rows in the Jev format
think: both            # off | on | both
max_think: 256         # null: the experiment's method.max_think
evaluation: {batch_size: 8}
```

The `jevbench` source reads the public tier files (`easy.jsonl`, `original.jsonl`, `hard.jsonl`; the format
`jevbench.py` of the Jeeves repository reads) into Jev records with a `tier` and `family`. Without `path` they are
downloaded once from the JevBench repository (`fstandhartinger/jevbench`, MIT; 48, 72 and 111 items) at the pinned
`revision` into `LLMCLICK_CACHE` (default `~/.cache/llmclick`); `tiers` and `limit` per tier are optional. Every question goes through the head without reasoning and, with `think`, after greedy
reasoning. The report holds per mode (`nothink`, `think`): accuracy, NLL, ECE (calibrated with the checkpoint's
temperature), reasoning tokens, the share of chains that closed themselves, latency per question (p50, p95 at the
batch size used) and, when rows carry tiers, per tier the accuracy against the chance level of its option counts
and the chance-corrected share. When the rows ask several questions, `by_question` holds each one's accuracy and, in `by_label`, every
label's recall and precision. `items.jsonl` keeps every question's prediction, confidence and timing.
Not yet: the JevBench coherence suite on the Hub (`JevBench/jevbench`, a different benchmark: metamorphic relations
between rewordings), and the Jeeves transfer panel (MMLU, PAWS, QNLI, SciQ, TweetEval, Emotion as decision rows),
which the Data channel's converters will produce. The sealed judge tier is not public.

## Built: `evaluation_embedding`

```yaml
pipeline: {recipe: evaluation_embedding, name: contrastive-on-mteb}
model: {experiment: output/contrastive-qwen3-embedding-0.6b-<hash>, checkpoint: validate}
tasks: [STSBenchmark, NFCorpus, Banking77Classification]
max_length: null       # tokens per text; null: the experiment's training.max_length
evaluation: {batch_size: 32}
```

Needs `uv sync --extra eval` (mteb). One stage per task (`score:<task>`, scope `mteb`), fingerprinted by the
checkpoint's content, the task, `max_length` and the mteb version. The experiment's backbone is wrapped as an MTEB
encoder (texts in, unit vectors out; cosine similarity), so pooling and instructions are the recipe's own. The report
holds per task the main score and metric, the task type and every split's scores; `results.json` keeps mteb's full
result. mteb's mock tasks (`MockSTSTask`, ...) are accepted for smoke tests without downloads.

## Built: `evaluation_wakeword`

```yaml
pipeline: {recipe: evaluation_wakeword, name: jarvis-wake-eval}
model: {experiment: output/jarvis-wake-<hash>, checkpoint: validate}   # validate | train | a bundle directory
data:
  positive: [{name: local_jsonl, path: output/wake-eval-phrase-<hash>/select/rows.jsonl}]     # the name, other voices
  negative: [{name: local_jsonl, path: output/wake-eval-negatives-<hash>/select/rows.jsonl}]  # near misses, commands
  ambient: [corpora/LibriSpeech/test-clean]   # WAVs that never say the name: false accepts per hour
  noise: []                                    # noise WAVs for the noisy conditions; empty: Gaussian
conditions: [null, 10, 5]   # clean, then SNR in dB
threshold: 0.5
refractory: 1.0
targets: [0.5, 0.1]         # false accepts per hour at which the miss rate is read
```

`validate` of the `wakeword` recipe says whether a detector passed on a held-out split of its own training voice.
This recipe says how it does on what it never heard, the way wake word detectors are compared elsewhere:

- **Miss rate (FRR)** per recording, under each condition: the recording in a stream of its own, 2 s of noise before
  it, as `validate` builds them. It counts as heard if the detector fires between the start of the name and 1 s
  after its end; the report keeps the median time from the end of the name to that firing.
- **False accepts per hour** on the ambient audio, read as one long stream (as an always-on microphone hears it), in
  60 s chunks that overlap by one window, so the scores equal those of the whole stream. A false accept is an event:
  a firing, then nothing counted for `refractory` seconds. openWakeWord's training script counts every window over
  the threshold instead, which counts one long firing several times.
- **Negatives fired**: the share of short recordings that must not wake it, per condition, and per text at the
  operating point, so the near misses that remain are named.
- **The sweep**: all three at every threshold from 0.01 to 0.99, and the miss rate at the most sensitive threshold
  whose false accepts per hour stay within each target: 0.5 per hour is openWakeWord's target for its models (with
  under 5% misses), 1 per 10 hours is the operating point of Picovoice's benchmark. Intervals: Wilson for shares,
  Poisson for rates; with 5 hours of ambient audio, zero events still allows up to 0.7 per hour.

Stages: `clips` (find the recordings, list the ambient and noise WAVs with their length) -> `traces` (the detector's
score every 80 ms on everything, scope `wakeword-traces`) -> `report`. Thresholds, refractory and targets are read
only by the report, so a new operating point rereads the scores instead of listening again. Each recording's noise
is drawn from the seed and the recording's content.

Data: `data/wake_eval_phrase.yaml` and `data/wake_eval_negatives.yaml` have another Piper voice (VCTK, 109 speakers
of British English accents) read the name, near misses and commands; training used LibriTTS-R, so neither the voice
model nor any speaker is shared. Ambient audio is WAV: the config shows how to fetch LibriSpeech test-clean (5.4 h,
CC BY 4.0) and convert it with ffmpeg. Not yet: room reverberation (RIRs), real far-field audio such as DiPCo, and
interpolation between swept thresholds.

## Purpose

Score trained models beyond the validation gate: on public benchmarks, on custom evaluation sets, and across
several checkpoints at once, with a report a person can read. The question it answers is "which checkpoint of
this model is best, on what, and compared with the base model".

## How it differs from `validate` and from `training.eval_every`

| | Rows | Checkpoints | Decides | Where |
|---|---|---|---|---|
| `training.eval_every` | the experiment's own held-out rows | the weights at that step | nothing; a curve next to the loss | `training.jsonl`, tracker |
| `validate` | the experiment's own held-out rows | the one it trained | pass or fail against `validation.min` / `max` | `validation.json` |
| Evaluation channel | any benchmark or evaluation set | any number, plus the base model | nothing; results kept for comparison | `output/<evaluation>/report.json`, a chart |

## Survey: what to measure for 0.6B to 2B fine-tuned models

**Assumptions.** Models are the catalog's (Qwen3-0.6B/1.7B, Qwen3.5-0.8B/2B, Qwen3-Embedding-0.6B) and their
fine-tunes; one GPU or a Mac; the comparison that matters is checkpoint against checkpoint and against the base
model, not against frontier models. Survey depth: light (direct searches, no literature review).

### Benchmarks by what they tell

| Axis | Benchmark | Why this one | Harness task |
|---|---|---|---|
| Knowledge | MMLU-Redux, MMLU-Pro | what the Qwen3.5 small-model cards report, so base-model numbers exist to compare with | `mmlu_redux`, `mmlu_pro` |
| Hard knowledge | GPQA Diamond | graduate-level, Google-proof; low for small models but moves with reasoning training | `gpqa` |
| Math | GSM8K, MATH-500 | saturated for frontier models, still discriminative for small and fine-tuned ones | `gsm8k`, `minerva_math`/`math500` |
| Instruction following | IFEval | verifiable constraints, no judge; reported for Qwen3.5-0.8B/2B (52.1 / 61.2 non-thinking) | `ifeval` |
| Commonsense, regression panel | HellaSwag, ARC-Challenge, TruthfulQA, Winogrande | cheap log-likelihood tasks; a fine-tune that forgets shows up here first | `hellaswag`, `arc_challenge`, `truthfulqa_mc2`, `winogrande` |
| Code | HumanEval+, MBPP+ (EvalPlus) | execution-based; only when the fine-tune targets code | `humaneval`, `mbpp` (EvalPlus variants) |
| Korean | KMMLU, KMMLU-Redux/Pro, HAE-RAE Bench, KoBEST, CLIcK, HRM8K | original Korean exams and culture, not translations; all present in lm-evaluation-harness | `kmmlu`, `haerae`, `kobest`, `click`, `hrm8k` |
| Long context | RULER, LongBench | only when the fine-tune changes context handling; expensive | `ruler`, `longbench` |
| Decision models | JevBench (easy, standard, hard tiers; 231 public items), plus the Jeeves transfer panel: MMLU, MMLU-Pro, PAWS, QNLI, SciQ, TweetEval offensive, Emotion | the reference evaluation of the decision recipes' origins; accuracy and ECE, with and without reasoning, plus latency | own runner (`DecisionMethod.evaluate` + JevBench format) |
| Embeddings | MTEB v2: MTEB(eng, v2) retrieval subset; Korean retrieval tasks from MMTEB | the standard; Qwen3-Embedding is reported on it | `mteb` package |

Base-model reference points (Qwen3.5 small-model cards, non-thinking unless noted):

| Benchmark | Qwen3.5-0.8B | Qwen3.5-2B |
|---|---|---|
| MMLU-Pro | 29.7 (thinking 42.3) | 55.3 (thinking 66.5) |
| MMLU-Redux | 48.5 (thinking 59.5) | 69.2 (thinking 79.6) |
| IFEval | 52.1 | 61.2 |
| SuperGPQA | 16.9 | 30.4 |
| MMMLU | 34.1 | 56.9 |

These numbers are the vendor's, under the vendor's prompts and decoding. The plan treats them as orientation only:
the channel measures the base model itself, under the same settings as the checkpoints, and that is the baseline.

### Harness

- **lm-evaluation-harness** (EleutherAI) for every static benchmark above: 200+ YAML-defined tasks, the Korean
  tasks included, local Hugging Face checkpoints via `--model hf`, log-likelihood and generative tasks, per-task
  standard errors. It is the default choice of the field for this kind of static scoring.
- **mteb** for embedding models.
- **An own runner** for decision models: the recipes' `DecisionMethod.evaluate` already computes calibrated
  accuracy, NLL and ECE with and without reasoning; it needs a JevBench reader and a latency measurement.
- Not needed now: Inspect AI (agentic and tool-use evaluation), HELM (multi-metric profiling of many models),
  LLM-as-judge suites (a judge adds cost and bias that a checkpoint comparison does not need).

### Pitfalls the design must handle

- **Contamination.** A fine-tune on paraphrased benchmark items reaches inflated scores and evades n-gram checks
  (fine-tuning-phase contamination is the hardest to detect). The channel records, per evaluation, the overlap
  between the training rows of the experiment and the benchmark items (exact and near-duplicate), and the report
  shows it. The Data channel's leak filter is the place to prevent it; this channel only measures it.
- **Settings decide the number.** Few-shot count, prompt format, decoding (greedy vs sampled, temperature, max
  tokens), thinking on or off, harness version: each changes scores by points. Every result carries all of them,
  and two results are only compared when they match.
- **Small samples, noisy scores.** 231 JevBench items or a `limit` of 200 give confidence intervals of several
  points. The report shows the harness's standard error (or a bootstrap interval) next to every score, and marks a
  difference inside the interval as "not decided", not as "no difference".
- **Thinking and non-thinking are two models.** The decision recipes and Qwen3.5 answer differently with reasoning
  on. They are reported as separate rows, never averaged.
- **Base model first.** An evaluation of a checkpoint without the base model under the same settings is not
  interpretable; the compare stage insists on a baseline row.

## Design

A channel is a package that registers recipes; it reuses `Stage`, `Pipeline`, `Progress`, `Experiment` and the
API's jobs as they are, and joins by adding `"evaluation"` to `CHANNELS` in `core/recipe_registry.py`.

### Recipes

| Recipe | Input | Stages | Output |
|---|---|---|---|
| `evaluation_benchmark` | one checkpoint (or a Hub model) and a list of benchmarks | `score` (lm-evaluation-harness, one run per benchmark, cached by checkpoint content + task + settings + harness version) → `report` | `results/<benchmark>.json` with scores, standard errors, settings, samples; `report.json` |
| `evaluation_custom` | one checkpoint, any row source, the training recipe whose `evaluate` applies (`llm_sft`, `llm_dpo`, `llm_decision_sft`, ...) | `rows` → `score` → `report` | the recipe's own metrics on rows it never trained on |
| `evaluation_decision` | a decision checkpoint and JevBench or Jev-format rows | `rows` → `score` (with and without reasoning; accuracy, NLL, ECE, latency per item) → `report` | the Jeeves-style table |
| `evaluation_embedding` | an embedding checkpoint and MTEB task names | `score` (mteb) → `report` | MTEB results |
| `evaluation_compare` | several finished evaluation experiments (or checkpoints to evaluate with one benchmark list), the base model among them | `collect` → `report` | one table across checkpoints, a polygon chart per axis, a Markdown summary |

Config shape, following the modeling recipes (sections reject unknown keys; identities hash content):

```yaml
pipeline:
  recipe: evaluation_benchmark
  name: sft-qwen3.5-0.8b-eval
model:
  checkpoint: output/sft-qwen3.5-0.8b-<hash>/validate/checkpoint   # or name + revision for a Hub model
  thinking: false
benchmarks:
  - {name: mmlu_redux, num_fewshot: 5}
  - {name: gsm8k, num_fewshot: 8, limit: 500}
  - {name: ifeval}
  - {name: kmmlu, num_fewshot: 5, limit: 1000}
decoding: {temperature: 0, max_new_tokens: 1024}
contamination: {training_rows: output/sft-qwen3.5-0.8b-<hash>/data/train.jsonl}
axes: {knowledge: [mmlu_redux], math: [gsm8k], instructions: [ifeval], korean: [kmmlu]}
```

```yaml
pipeline:
  recipe: evaluation_compare
  name: sft-qwen3.5-0.8b-vs-base
runs:
  - {label: base, checkpoint: Qwen/Qwen3.5-0.8B, revision: <commit>}
  - {label: step-200, checkpoint: output/sft-qwen3.5-0.8b-<hash>/train/checkpoint}
  - {label: final, checkpoint: output/sft-qwen3.5-0.8b-<hash>/validate/checkpoint}
benchmarks: [...]        # the same list for every run; each run's scores come from the benchmark stage cache
```

### Where results live and how they are found

- Every `score` stage directory is `output/_stages/score-<fingerprint>/`, shared by every evaluation that asks for
  the same checkpoint, benchmark and settings: evaluating three checkpoints and then comparing them builds nothing
  twice, and re-running a comparison after one more checkpoint scores only that one.
- The checkpoint counts by content (`directory_signature`), as `model.init` does in training: a rebuilt experiment
  is a new evaluation.
- `report.json` per evaluation experiment: `{"checkpoint", "settings", "scores": {benchmark: {metric, stderr, n}},
  "contamination": {...}}`; the compare report adds `{"runs": [...], "axes": {axis: {label: value}}, "chart": "axes.svg"}`.
- Later: `GET /api/evaluations` listing reports across `output/`, and the tracker sending the table to wandb.

### Chart

One polygon (radar) per comparison: axes from `axes`, each axis the mean of its benchmarks' primary metric scaled
to 0..1, one polygon per run. Drawn as SVG by the channel itself (no plotting dependency); the Markdown summary
embeds it and the table.

## Plan

Each milestone ends green on CI with tests on the tiny random model, as the modeling channel does.

| Milestone | Builds | Done when |
|---|---|---|
| 1. Skeleton and `evaluation_custom` (built) | the `evaluation` package, `EvaluationConfig`, `rows` and `score` stages that call a modeling method's `evaluate` on a checkpoint, `report.json`, `CHANNELS` entry | `llmclick run configs/evaluation/custom.yaml` scores an SFT checkpoint on a JSONL file; the API lists the recipe; cached rerun builds nothing |
| 2. `evaluation_benchmark` (built; the GPU run is still to do) | lm-evaluation-harness behind an optional extra (`uv sync --extra eval`), a `benchmarks` section with presets (`small_general`, `korean`), harness version in the fingerprint, `limit` for smoke runs, settings recorded in results | the preset runs on Qwen3.5-0.8B on one GPU with `limit`; results carry stderr and settings; a missing extra gives one clear error |
| 3. `evaluation_compare` (built) | several checkpoints, the base model required, the table, the polygon SVG, Markdown summary, "not decided" marking from intervals; stage scopes so single-model evaluations and comparisons share their runs | one command compares base, mid-training and final checkpoints of one experiment |
| 4. Decision and embedding (built) | `evaluation_decision` (JevBench reader, think and no-think rows, ECE, latency), `evaluation_embedding` (mteb) | the decision pointer pilot reproduces the metrics `validate` reports, plus the JevBench tiers; the embedding pilot runs one MTEB retrieval task |
| 5. Contamination and surfacing (built) | exact and near-duplicate overlap between an experiment's training rows and the benchmark items, in the report; `GET /api/evaluations`; tracker table; decision and embedding sections in `evaluation_compare` | a deliberately contaminated pilot shows the overlap (the tests score an experiment on its own training rows: 64 of 64 exact); the API returns the reports |

Order of 4 and 5 can swap depending on which models are trained first.

### Decisions to take before milestone 2

- **Panel.** Which of the general, Korean, code and long-context axes are needed for the models being trained.
  The default preset is general plus Korean, no code, no long context.
- **Dependency weight.** lm-evaluation-harness brings many dependencies; it goes behind an extra and is not in the
  Docker image unless the image is built with it.
- **Compute budget.** Full MMLU-Pro or KMMLU on a 2B model takes hours on one GPU; `limit` presets (smoke: 100,
  standard: 1000, full) are part of the config, and the report says which was used.
- **Thinking mode.** Whether the Qwen3.5 fine-tunes are evaluated with thinking on, off, or both (both doubles cost).

## Known starting points

- Each training method already has an `evaluate` that returns its metrics on a set of rows
  (`modeling/tuning/training_method.py`); milestone 1 calls it on rows that were never part of training.
- `DecisionMethod.collect` and `measured` (`modeling/llm/methods/decision/decision_method.py`) compute accuracy, NLL and ECE
  with and without reasoning; milestone 4 adds a JevBench reader and timing around them.
- The removed jeff package carried benchmark builders (a five-benchmark panel and JevBench) for decision models;
  they are in the git history before the commit "vendored jeff 와 jev 레시피 제거".
- Row sources (`local_jsonl`, `huggingface`) live in `modeling/tuning/row_sources.py`; the `rows` stage reuses them.

## Sources

- Wake word evaluation: [openWakeWord README, performance and evaluation](https://github.com/dscripka/openWakeWord#performance-and-evaluation) (targets under 5% misses and 0.5 false accepts per hour; DiPCo), its [training script](https://github.com/dscripka/openWakeWord/blob/main/openwakeword/train.py) (false positives counted per window over 11.3 h); [Picovoice wake-word-benchmark](https://github.com/Picovoice/wake-word-benchmark) (miss rate at 1 false alarm per 10 hours, LibriSpeech test-clean with DEMAND noise); [microWakeWord test.py](https://github.com/OHF-Voice/micro-wake-word/blob/main/microwakeword/test.py) (cutoff sweep in 0.01 steps, accepts with a cooldown, false accepts per hour of ambient audio); Coucke et al., [Efficient keyword spotting using dilated convolutions and gating](https://arxiv.org/abs/1811.07684) (Hey Snips; miss rate at 0.5 false accepts per hour)

- Qwen3.5 small models and their benchmark table: [Artificial Analysis](https://artificialanalysis.ai/articles/qwen3-5-small-models), [Qwen/Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- lm-evaluation-harness task list (Korean tasks kmmlu, haerae, kobest, click, hrm8k; mmlu_pro, gsm8k, ifeval, gpqa, humaneval, ruler, longbench): [tasks README](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/README.md)
- Harness comparison: [LLM evaluation tools comparison (2026)](https://inference.net/content/llm-evaluation-tools-comparison/), [lm-evaluation-harness review](https://www.aievals.co/tools/lm-evaluation-harness), [LightEval tutorial](https://cohorte.co/blog/lighteval-deep-dive-hugging-faces-all-in-one-framework-for-llm-evaluation)
- Korean benchmarks: [KMMLU](https://arxiv.org/abs/2402.11548), [KMMLU-Redux and KMMLU-Pro](https://arxiv.org/abs/2507.08924), [HAE-RAE Bench](https://arxiv.org/pdf/2309.02706), [Navigating Korean LLM research: evaluation tools](https://huggingface.co/blog/amphora/navigating-ko-llm-research-2)
- Contamination and settings: [systematic review of contamination detection (ACL 2026)](https://aclanthology.org/2026.gem-main.50/), [contamination survey, static to dynamic](https://arxiv.org/html/2502.17521v2), [DICE: contamination in the fine-tuning phase](https://arxiv.org/pdf/2406.04197), [Questionable practices in machine learning](https://arxiv.org/pdf/2407.12220)
- Leaderboards in 2026 (Open LLM Leaderboard archived; HELM, LMArena, Artificial Analysis): [LLM leaderboard explained](https://futureagi.com/blog/llm-leaderboard-explained/), [HELM](https://crfm.stanford.edu/helm/)
- Decision models: [PostHog Jeeves repository](https://github.com/PostHog/jeeves) (JevBench tiers, transfer panel, ECE, latency), [Jeeves announcement coverage](https://aiweekly.co/alerts/posthog-ships-jeeves-9b-decision-model-beating-jev-on-jevbench)
- Embeddings: [MTEB v2](https://huggingface.co/blog/isaacchung/mteb-v2), [Qwen3 Embedding](https://arxiv.org/pdf/2506.05176)
