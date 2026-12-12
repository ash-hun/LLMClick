# Verification checklist

These items are implemented and merged, but were not verified on the hardware or service they need. Each item
gives what to run and what result counts as passing.

## Before running on a GPU server

These items need CUDA. They were only checked on a Mac (MPS and CPU), or not at all.

- [ ] **Build the GPU image.** Run `docker compose -f compose.yaml -f compose.gpu.yaml build`.
  - Pass: the image builds, and the `quantize` extra and the llama.cpp setup (`environment/llama_cpp/setup.sh`) complete inside it.
- [ ] **QLoRA.** Run `configs/llm/sft_qlora.yaml`.
  - Pass: it trains and validates.
  - Pass: the saved checkpoint loads without peft or bitsandbytes.
- [ ] **CUDA-only quantization schemes.** Run `configs/llm/quantize_awq.yaml`, then change `quantization.name` to `bnb_nf4`, `bnb_int8` and `fp8` in turn.
  - Pass: each run reports a `loss_delta` within its bound.
- [ ] **Data parallelism.** Set `training.devices: 2` and run `sft.yaml`, `dpo.yaml` and `kto.yaml`.
  - Pass: step time is under 1.5 times the single-GPU time.
  - Pass: losses match the single-GPU run within noise.
  - If step time fails: replace the per-parameter all-reduce in `modeling/tuning/data_parallel.py` with a bucketed one.
- [ ] **Resuming multi-process training.** Kill one process during a `training.devices: 2` run, then run the config again.
  - Pass: training resumes from the last snapshot.
- [ ] **`llm_on_policy_distillation` with several processes.** Run `configs/llm/on_policy_distillation.yaml` with `training.devices: 2`.
  - Pass: each process loads its own teacher and memory fits.
- [ ] **`llm_agent_rl` and `llm_pretrain` speed on CUDA.** Run both configs.
  - Measure seconds per step. The MPS figure was about 85 s per step for agent RL.

## Learning signals that did not show on the sample data

- [ ] **`llm_agent_rl` reward rises with training.**
  - Qwen3-0.6B scored 1.0 on the sample arithmetic from the start, so the reward could not rise.
  - Use a harder task: problems that need several calculator calls, `lookup` questions over a real document set, or your own tool data.
  - Pass: greedy `reward` rises over training, and `malformed` stays near 0.
- [ ] **GRPO `policy_loss: gspo`.** Check the `clipped` metric.
  - At lr 2e-6 with `clip: 3e-4`, every reused step was clipped (1.0).
  - Pass: `clipped` is well below 1.0. If it is not, raise `clip`/`clip_high` or use `cispo`.
- [ ] **`llm_kto` learning rate.** At lr 2e-5 the run collapsed; 1e-6 worked.
  - Recheck the learning rate on real labelled data.

## Real data instead of the samples

- [ ] **`configs/llm/tokenizer_ko.yaml` on a real Korean or domain corpus.**
  - The sample's 63% token reduction is inflated, because the sample sentences repeat.
  - Record the real `token_reduction`, then choose `vocabulary.count` from it.
- [ ] **`configs/llm/pretrain_ko.yaml` on that corpus, with the picked tokens.**
  - Pass: `nll_per_char` is at or below the run without the extension, at a fraction of the tokens.
  - On long runs, add a replay source to `data.sources` and check an English or general benchmark (`evaluation_benchmark`) for forgetting.
- [ ] **Merged models.** Score the `llm_merge` result with `evaluation_compare` against its inputs.
  - Only held-out loss was measured so far.

## External services (only mocks were tested)

- [ ] **`data_synthetic` with `respond.keep_reasoning: true`.**
  - Teachers to try: a real Ollama server (`think: true`), and a vLLM or SGLang server that returns `reasoning_content`.
  - Pass: the sft rows carry a non-empty `reasoning_content`.
- [ ] **`judge` reward with a real API teacher.**
  - Check the cost per GRPO step, and that `reward_workers` overlaps the calls.
- [ ] **`llm_reward` checkpoint in other tools.** Load it in TRL or a vLLM reward server.
  - It is saved as a standard one-output sequence classifier.
- [ ] **GGUF files.** Load the `quantize_gguf.yaml` output in llama.cpp or Ollama and generate.

## Repository and site

- [ ] **Dependabot.** Confirm the Pillow, aiohttp, filelock and pyasn1 alerts closed after PR #45.
  - Still open by design:
    - piper `torch` 2.8.0, kept for its ONNX export
    - `nltk` and `sqlitedict`, which have no fixed release
    - the `website` npm alerts
- [ ] **Docs site.** Open the deployed site.
  - Pass: Reference > References lists the two articles.
  - Pass: the new recipes appear in Reference > Recipes.
- [ ] **Old multi-turn SFT experiments.** Rerun any made outside this repository (another server, a Docker volume) on Qwen3 or Qwen3.5 with multi-turn rows.
  - Before SFT method version 2, earlier assistant turns were not graded.
  - The experiments in this repository were all single-turn, so they were not affected.
