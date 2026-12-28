# LLMClick 기능 정의서

| 항목 | 값 |
|---|---|
| Last Updated | 2026-12-28 |

> `Last Updated` 는 문서 내용이 실제로 바뀐 날만 적는다. 시각은 적지 않는다.

---

## 서비스 개요

YAML 설정 하나를 모델 하나로 만드는 파이프라인 서비스. config 의 `pipeline.recipe` 가 레시피를 고르고, 레시피는 스테이지를 순서대로 실행하며 입력이 같은 스테이지는 다시 만들지 않는다(`core/pipeline_runner.py`). 레시피는 세 채널로 나뉜다: 학습 데이터를 만드는 `data`, 모델을 학습하고 검증하는 `modeling`, 학습된 모델을 채점하는 `evaluation`. 같은 실행을 CLI(`llmclick run`)와 HTTP Job API(`POST /api/jobs`) 두 입구로 쓴다.

범위 밖: 학습된 모델을 서빙하는 추론 엔드포인트는 없다. 화면은 실행 진행도를 보는 `/monitor` 하나이고, 화면에서 실행을 시작하거나 멈추지 않는다.

엔드포인트의 요청, 응답, 재호출 동작은 [api_spec.md](api_spec.md) 에 있다.

---

## 기능 목록

기능 ID 알파벳순. 레시피의 기능 ID 는 `core.recipe_registry.RECIPES` 에 등록된 이름이다. 모든 레시피는 `POST /api/jobs` 로도 실행된다.

| 기능 ID | 기능 | 진입점 | 상태 |
|---|---|---|---|
| `asr_cohere` | Cohere Transcribe 2 음성 인식 모델을 녹음과 텍스트로 미세조정하고 WER, CER 로 검증 | `llmclick run configs/asr/cohere_nano.yaml`, `configs/asr/cohere.yaml`, `POST /api/jobs` | 구현됨(실제 데이터 학습은 미실행) |
| `data_speech` | 시드 텍스트를 Piper 음성으로 읽혀 Whisper 로 검수한 음성 학습셋 생성 | `llmclick run configs/data/speech.yaml`, `POST /api/jobs` | 구현됨 |
| `data_synthetic` | 교사 모델로 시드에서 학습 행(SFT, DPO, GRPO, decision 형식) 생성 | `llmclick run configs/data/synthetic.yaml`, `POST /api/jobs` | 구현됨 |
| `embedding_contrastive` | 임베딩 모델 대조 학습(InfoNCE) | `llmclick run configs/embedding/contrastive.yaml`, `POST /api/jobs` | 구현됨 |
| `evaluation_benchmark` | lm-evaluation-harness 공개 벤치마크 채점 | `llmclick run configs/evaluation/benchmark.yaml`, `POST /api/jobs` | 구현됨 |
| `evaluation_compare` | 기준 모델을 포함한 여러 체크포인트 비교 | `llmclick run configs/evaluation/compare.yaml`, `POST /api/jobs` | 구현됨 |
| `evaluation_custom` | 학습 레시피 자신의 지표로 임의 행 채점 | `llmclick run configs/evaluation/custom.yaml`, `POST /api/jobs` | 구현됨 |
| `evaluation_decision` | decision 모델을 Jev 행 또는 JevBench 티어에서 채점 | `llmclick run configs/evaluation/decision.yaml`, `POST /api/jobs` | 구현됨 |
| `evaluation_embedding` | 임베딩 모델을 MTEB 태스크로 채점 | `llmclick run configs/evaluation/embedding.yaml`, `POST /api/jobs` | 구현됨 |
| `evaluation_wakeword` | 웨이크워드 검출기의 미검출률과 시간당 오수락 측정 | `llmclick run configs/evaluation/wakeword.yaml`, `POST /api/jobs` | 구현됨 |
| `gateway_routing` | 한국어 업무 요청의 과제 라벨(11개)과 복잡도(3개)를 한 번의 forward 로 확률과 함께 내는 decision model: 합성 데이터 생성, 학습, 사람 평가셋 채점의 config 사슬 | `llmclick run configs/data/gateway_routing_claude.yaml`, `configs/data/gateway_routing_gpt.yaml`, `configs/llm/gateway_routing.yaml`, `configs/evaluation/gateway_routing.yaml`, `POST /api/jobs` | 구현됨(데이터 생성, 학습, 두 후보 비교까지 실행. 사람 평가셋 채점은 미실행) |
| `job_api` | config 검증, 백그라운드 Job 실행과 조회, 평가 리포트 조회, 레시피 목록 | `POST /api/jobs` 외 [job_api](#job_api-http-job-api) 참조 | 구현됨 |
| `llm_agent_rl` | 여러 턴 동안 환경의 도구를 호출하며 답하는 agentic RL(궤적 단위 GRPO) | `llmclick run configs/llm/agent_rl.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_decision_cispo` | decision 헤드 LLM 의 추론 강화(CISPO) | `llmclick run configs/llm/decision_cispo.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_decision_export` | 학습 없이 `readout` decision 모델의 헤드를 출력층에 합쳐 vLLM 과 Transformers 가 읽는 모델 하나로 내보내기와 원본 대비 정확도 검증 | `llmclick run configs/llm/decision_export.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_decision_sft` | decision 헤드 LLM 지도 학습 | `llmclick run configs/llm/decision_pointer.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_dpo` | LLM 선호 최적화(DPO) | `llmclick run configs/llm/dpo.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_grpo` | LLM 보상 기반 강화 학습(GRPO) | `llmclick run configs/llm/grpo.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_instruction` | instruction/input/output 레코드로 LLM 지시 튜닝 | `llmclick run configs/llm/instruction.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_kto` | 짝 없이 바람직함/아님 라벨만으로 하는 선호 최적화(KTO) | `llmclick run configs/llm/kto.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_merge` | 학습 없이 여러 체크포인트를 하나로 병합(linear, slerp, task_arithmetic, ties, dare_linear, dare_ties)과 기준 대비 손실 검증 | `llmclick run configs/llm/merge_ties.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_multi_teacher_on_policy_distillation` | 행의 `domain` 이 고른 교사가 학생의 답을 토큰마다 채점하는 다중 교사 on-policy distillation(MOPD), 정답 보상을 선택해 섞음 | `llmclick run configs/llm/multi_teacher_on_policy_distillation.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_on_policy_distillation` | 큰 교사 모델이 학생의 답을 토큰마다 채점하는 on-policy distillation(OPD) | `llmclick run configs/llm/on_policy_distillation.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_orpo` | 기준 모델 없는 선호 최적화(ORPO): chosen SFT 와 odds 비 항 | `llmclick run configs/llm/orpo.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_quantize` | 학습된 체크포인트나 Hub 모델 양자화(AWQ, GPTQ, W8A8, FP8, bitsandbytes NF4/INT8, GGUF)와 기준 대비 손실 검증 | `llmclick run configs/llm/quantize_awq.yaml`, `llmclick run configs/llm/quantize_gguf.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_reward` | chosen/rejected 짝으로 답마다 점수 하나를 내는 보상 모델(Bradley-Terry) 학습 | `llmclick run configs/llm/reward.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_pretrain` | 평문 텍스트로 continued pretraining(문서를 블록으로 packing, 모든 토큰에 loss) | `llmclick run configs/llm/pretrain_ko.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_tokenizer` | 코퍼스에서 토크나이저에 추가할 단어를 골라 토큰 절감을 측정(학습 없음), 학습 레시피의 `model.tokenizer` 가 적용 | `llmclick run configs/llm/tokenizer_ko.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_sft` | 대화 데이터로 LLM 지도 미세조정 | `llmclick run configs/llm/sft.yaml`, `POST /api/jobs` | 구현됨 |
| `llm_simpo` | 기준 모델 없는 선호 최적화(SimPO): 토큰 평균 로그 확률 마진 | `llmclick run configs/llm/simpo.yaml`, `POST /api/jobs` | 구현됨 |
| `run_monitor` | CLI 와 Job API 로 시작한 실행의 진행률, 남은 시간, 지표, GPU, 로그와 파이프라인 그래프(실험 안의 단계, 실험 사이의 연결)를 브라우저에서 실시간으로 보기(보기 전용) | `/monitor` 화면(`llmclick serve`) | 구현됨 |
| `tts_piper` | Piper(VITS) 음성 미세조정과 청취 검증 | `llmclick run configs/tts/piper_jarvis.yaml`, `POST /api/jobs` | 구현됨 |
| `tts_qwen` | Qwen3-TTS 로 녹음 하나에서 음성 복제와 청취 검증 | `llmclick run configs/tts/qwen_jarvis.yaml`, `POST /api/jobs` | 구현됨 |
| `wakeword` | openWakeWord 검출기 학습과 스트리밍 테스트 | `llmclick run configs/wakeword/jarvis.yaml`, `POST /api/jobs` | 구현됨 |

---

## 기능별 상세

### asr_cohere: 음성 인식 미세조정

**설명**: 녹음과 텍스트로 Cohere Transcribe 2(2.1B) 또는 2 Nano(456M)를 미세조정한다. 프롬프트(언어, 받아쓰기 방식)는 주어지고 텍스트와 종료 토큰에만 cross-entropy 를 건다. 검증 녹음을 받아써 전체 행 기준 `wer`, `cer` 를 잰다. 학습 루프, LoRA, 재개, 데이터 병렬은 튜닝 공통 모듈을 그대로 쓴다.

**진입점**: `llmclick run configs/asr/cohere_nano.yaml`, `llmclick run configs/asr/cohere.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"audio", "text", "language"?}`(`data_speech` 의 `rows.jsonl`, `metadata.csv`), 소스의 `audio_dir`, `model.architecture: cohere_transcribe`, `method`(`language`, `transcript_mode`) | `train` 체크포인트(프로세서 포함), `validate` 의 `validation.json`(wer, cer)과 검증 통과 시 `checkpoint` 링크 |

**처리 흐름**: `CoherePipeline` 에서 `data`(`RecordingsStage`), `train`, `validate` 순. 학습 전 모델의 점수는 `evaluation_custom` 의 `model.checkpoint: base` 로 잰다.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/asr/__init__.py` | package | 음성 인식 패밀리 |
| `modeling/asr/asr_pipeline.py` | pipeline | `CoherePipeline` 등록 |
| `modeling/asr/asr_config.py` | config | `CohereConfig`: 음성 인식 카탈로그와 방법, 오디오 경로 |
| `modeling/asr/asr_stages.py` | stage | `RecordingsStage`: 녹음을 절대 경로로 찾고, 오디오 내용을 지문에 넣음 |
| `modeling/asr/methods/__init__.py` | package | 음성 인식 학습 방법 |
| `modeling/asr/methods/transcription_method.py` | method | 행 검사, 받아쓰기 손실, wer 와 cer 평가 |
| `modeling/asr/models/__init__.py` | model | `ASR_BACKBONES` 카탈로그 |
| `modeling/asr/models/cohere_backbone.py` | model | Cohere Transcribe 2 의 프롬프트, 손실, 받아쓰기, 저장 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_asr_cohere_transcription_method.py`, `tests/unit/test_asr_cohere_cohere_backbone.py` |
| 통합 | `tests/integ/test_asr_cohere.py` |

**제약과 미구현**:
- 녹음은 16비트 PCM WAV, 30초 이하여야 한다. 넘거나 없으면 data 스테이지에서 행 번호와 함께 멈춘다(`modeling/asr/methods/transcription_method.py`).
- 단어 타임스탬프 헤드는 학습하지 않고 고정한다. 인코더는 바뀌므로 미세조정한 모델의 타임스탬프 정확도는 보장하지 않는다. 인코더의 BatchNorm 통계도 고정한다(`modeling/asr/models/cohere_backbone.py`).
- `cer` 는 공백과 문장부호를 세지 않는다. 숫자 표기는 정규화하지 않아 "3" 과 "삼" 은 오류로 센다(`modeling/tts/asr_listener.py`).
- 모델은 끝난 녹음만 받아쓴다. 실시간 스트리밍, 화자 구분, 예상 단어 목록은 지원하지 않는다. 4초 미만 녹음은 `language` 를 지정한다(모델 카드 권고).
- `evaluation_custom`, `evaluation_compare` 로 채점할 때 행의 `audio` 는 절대 경로여야 한다. 상대 경로를 찾는 것은 `RecordingsStage` 뿐이다(`modeling/asr/asr_stages.py`).
- transformers 5.27 이상이 필요하다(`cohere_asr_v2`).

---

### data_speech: 음성 학습셋 생성

**설명**: 시드에서 만든 텍스트를 Piper 음성이 읽고, 길이, 클리핑, 무음 검사와 Whisper 받아쓰기로 걸러, Piper 학습셋(`wavs/`, `metadata.csv`, `rows.jsonl`)으로 쓴다. 녹음과 받아쓰기는 자연 키로 캐시되어 중단 후 재실행하면 없는 것만 만든다.

**진입점**: `llmclick run configs/data/speech.yaml`, `llmclick run configs/data/wake_phrase.yaml`, `llmclick run configs/data/wake_negatives.yaml`, `llmclick run configs/data/wake_nearmiss.yaml`, `llmclick run configs/data/wake_eval_phrase.yaml`, `llmclick run configs/data/wake_eval_negatives.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| config 의 `seeds`, `prompts`(생성기), `voice`(Piper 음성, `speakers`), 음성 검사 설정 | `select` 스테이지의 `rows.jsonl`, `metadata.csv`, `wavs/`, manifest |

**처리 흐름**: `SpeechData` 에서 `seeds`, `prompts`, `synthesize`, `verify`, `select` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `data/speech/__init__.py` | package | 음성 데이터셋 패키지 |
| `data/speech/speech_config.py` | config | `SpeechConfig`: 텍스트 레시피의 seeds, prompts 에 음성과 음성 검사 설정을 더함 |
| `data/speech/synthesize_stage.py` | stage | `synthesize`: 프롬프트마다 Piper 로 읽어 자연 키로 보관 |
| `data/speech/speech_verify_stage.py` | stage | `verify`: 길이, 클리핑, 무음 검사 후 Whisper 받아쓰기와 텍스트 비교 |
| `data/speech/speech_select_stage.py` | stage | `select`: 텍스트당 녹음 하나를 Piper 학습셋으로 기록 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | 없음: 이 기능의 모듈 검사는 통합 테스트 파일이 함께 한다 |
| 통합 | `tests/integ/test_data_speech.py` |

**제약과 미구현**:
- `voice.speakers` 가 화자를 하나도 지정하지 않으면 config 검증에서 거부한다(`data/speech/speech_config.py`).
- `# idempotent:` Piper 는 노이즈를 시드 없이 뽑아 같은 텍스트도 매번 다른 파일이 된다. 첫 파일을 자연 키로 보관하고 다시 읽히지 않는다(`modeling/tts/piper_process.py`).
- `# ponytail:` WER 계산에 숫자, 약어 정규화가 없다(`modeling/tts/asr_listener.py`).
- `# ponytail:` Whisper 는 앞 30초만 듣는다(`modeling/tts/asr_listener.py`).

---

### data_synthetic: 합성 학습 데이터 생성

**설명**: 시드에서 교사 모델(anthropic, claude_cli, codex_cli, local, ollama, openai)로 프롬프트를 만들고, 선택적으로 Evol-Instruct 로 어렵게 바꾼 뒤, 답변을 받아 검증하고, 중복과 평가셋 유출을 걸러 목표 레시피 형식의 학습 행으로 쓴다. 교사 호출은 자연 키로 캐시되고 예산을 매 호출 전에 확인한다.

**진입점**: `llmclick run configs/data/synthetic.yaml`, `llmclick run configs/data/route.yaml`, `llmclick run configs/data/gateway_routing_claude.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| config 의 `teacher`, `seeds`, `prompts`(생성기; `labelled_requests` 는 `attachments` 로 첨부 종류와 길이를 `context` 에 붙이고, `topics` 와 `levels` 로 호출마다 분야와 난이도를 바꿈), `evolve`(선택), `respond`(`teacher` 가 있으면 그 모델이 답함, `keep_reasoning: true` 면 교사의 추론을 sft 행의 `reasoning_content` 로), `verify`(스키마, 보상, 다수결, 판정자), `select.assemble`(`sft`, `dpo`, `grpo`, `decision`, `kto`: judge 점수가 `select.kto_threshold` 이상이면 바람직함, 프롬프트의 판정된 답마다 한 행), `select.scored`(decision 행의 두 번째 질문: 교사의 JSON 답에 적힌 신호 점수의 합으로 라벨) | `select` 스테이지의 `rows.jsonl`(목표 레시피 형식), manifest, 행 수와 제외 사유별 카운트 |

**처리 흐름**: `SyntheticData` 에서 `seeds`, `prompts`, `evolve`(config 에 `evolve` 가 있을 때만), `respond`, `verify`, `select` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `data/evolve_stage.py` | stage | `evolve`: Evol-Instruct 연산자(`EVOLVERS`)로 프롬프트를 어렵게 바꾸고 실패를 제거 |
| `data/respond_stage.py` | stage | `respond`: 교사가 프롬프트마다 N번 답변(`keep_reasoning` 이면 추론도 캐시), 예산 초과 시 `BudgetExceeded` |
| `data/verify_stage.py` | stage | `verify`: 스키마, sorry 규칙, 보상, 다수결 검사 후 판정자, 거절 사유 기록; `select.scored` 가 있으면 `labels_of()` 가 JSON 답을 라벨로 읽고 보상은 결정 라벨, 다수결은 점수 라벨을 본다 |
| `data/select_stage.py` | stage | `select`: 중복과 유출 제거, 목표 레시피 형식으로 조립, manifest 기록 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_data_synthetic_teacher_client.py`, `tests/unit/test_data_synthetic_data_config.py`, `tests/unit/test_data_synthetic_prompts_stage.py`, `tests/unit/test_data_synthetic_verify_stage.py` |
| 통합 | `tests/integ/test_data_synthetic.py`, `tests/integ/test_gateway_routing.py` |

**제약과 미구현**:
- `respond.keep_reasoning` 은 `assemble: sft` 에서만 쓰고, ollama 교사는 `think: true` 가 필요하다. anthropic, claude_cli, codex_cli 교사는 원래의 추론을 돌려주지 않으므로 거부한다.
- `claude_cli`(`claude -p`, 도구 없이 한 턴, 설정과 세션 저장 없음)와 `codex_cli`(`codex exec --json`, 읽기 전용 샌드박스, 사용자 설정과 세션 파일 없음, system 프롬프트는 본문 앞에 붙임; 실행 파일은 PATH 의 `codex`, 없으면 ChatGPT 앱의 `codex-cli/bin/codex`)는 로컬에 로그인된 CLI 를 subprocess 리스트 인자로 부른다. 둘 다 seed, temperature, 토큰 상한을 받지 않아 재실행의 동일성은 스테이지 캐시가 보장한다. 비용은 claude 가 보고하는 정가(또는 `price`), codex 는 `price` 로 계산하되 캐시된 입력 토큰은 10% 로 센다(호출마다 codex 자체 프롬프트 약 12k 토큰이 대부분 캐시). codex 는 오류도 종료 코드 0 에 `error`, `turn.failed` 이벤트로 알리므로 그 이벤트를 실패로 올린다.
- CLI 교사의 컨텍스트 격리(실측): 두 CLI 는 작업 디렉터리에 묶인 지시 파일을 읽는다. claude 는 `--setting-sources ""` 로 CLAUDE.md 와 설정을 빼도 그 경로의 auto memory(`MEMORY.md`)를 넣고, codex 는 cwd 와 git 루트까지의 AGENTS.md 를 넣는다(git 밖이면 cwd 만). 그래서 교사마다 빈 임시 디렉터리를 만들어 거기서 실행한다(`cwd` 파라미터로 바꿀 수 있음). 이 상태에서 탐침 질문에 두 CLI 모두 지시 파일, 메모리, 마커 없음을 보고했다. 남는 것: claude 는 환경 줄(cwd, OS)과 로그인 계정의 이메일을 system 에 붙이고(끌 수 없음), codex 는 셸, 웹, 에이전트 도구를 가진다(`--disable` 로 안 빠짐; 읽기 전용 샌드박스, 승인 거부, 빈 cwd 가 한계). 요청 본문은 신뢰하지 않는 입력이므로 codex 의 도구 호출은 그 안에서만 가능하다. `command`, `timeout`, `cwd` 는 지문에서 뺀다(`data/teacher_client.py`). openai 형식 서버는 `reasoning_content`(vLLM, SGLang)나 `reasoning` 을, local 교사는 생성문의 thinking 블록을 끝 토큰에서 나눠 쓴다(`data/teacher_client.py`). 이 키는 기본값이면 지문에서 빠진다.
- 시드는 `values` 와 `source` 중 하나만, `source` 에는 `field` 가 필요하다. 등록되지 않은 evolve 연산자, 보상, 판정 교사, `respond.teacher` 는 config 검증에서 거부한다. `assemble: decision` 이나 `verify.schema_recipe: llm_decision_sft` 에는 `select.decision` 이, `select.scored` 에는 `select.decision` 이 필요하다. `scored.thresholds` 는 기준 수보다 하나 적고 오름차순이며 신호 합의 최댓값을 넘지 못한다(`data/data_config.py`).
- `select.scored` 가 있으면 교사의 답은 `{"<decision.name>": 라벨, "<scored.name>": {신호: 점수}}` JSON 이어야 하고, 아니면 `labels:` 사유로 거절한다. 신호 점수는 0 에서 `max_points` 의 정수만 받는다(`data/verify_stage.py`).
- `# ponytail:` 근사 중복 검사가 남긴 행 전부와 비교해 O(n^2) 이다. 약 5만 행을 넘으면 MinHash 와 LSH 로 바꾼다(`data/select_stage.py`).

---

### embedding_contrastive: 임베딩 대조 학습

**설명**: 쿼리가 배치 안의 다른 문서보다 자기 positive 를 높게 점수 매기도록 bi-encoder(Qwen3-Embedding-0.6B)를 InfoNCE 로 학습하고, 검증 행에서 accuracy, mrr 로 검증한다.

**진입점**: `llmclick run configs/embedding/contrastive.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"query", "positive", "negative"?}`(예: `samples/embedding_contrastive.jsonl`), `model.architecture: bi_encoder`, `method`(`query_instruction`, `temperature`) | `train` 체크포인트, `validate` 의 `validation.json`(accuracy, mrr, documents)과 검증 통과 시 `checkpoint` 링크 |

**처리 흐름**: `ContrastivePipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/embedding/__init__.py` | package | 임베딩 패밀리 |
| `modeling/embedding/embedding_pipeline.py` | pipeline | `ContrastivePipeline` 등록 |
| `modeling/embedding/embedding_config.py` | config | `ContrastiveConfig`: 임베딩 카탈로그와 방법 |
| `modeling/embedding/methods/__init__.py` | package | 임베딩 학습 방법 |
| `modeling/embedding/methods/contrastive_method.py` | method | InfoNCE 손실과 accuracy, mrr 평가 |
| `modeling/embedding/models/__init__.py` | model | `EMBEDDING_BACKBONES` 카탈로그 |
| `modeling/embedding/models/embedding_backbone.py` | model | 텍스트를 단위 벡터로 바꾸는 임베딩 백본 기반(`evaluation_embedding` 도 읽음) |
| `modeling/embedding/models/bi_encoder_backbone.py` | model | 마지막 토큰 풀링 bi-encoder |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_embedding_contrastive_bi_encoder_backbone.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: 행의 `query`, `positive`, `negative` 는 빈 문자열이 아니어야 한다(`modeling/embedding/methods/contrastive_method.py`). `model.revision` 은 40자 커밋 해시여야 한다(로컬 디렉터리 제외, `modeling/tuning/tuning_config.py`).

---

### evaluation_benchmark: 공개 벤치마크 채점

**설명**: 실험의 체크포인트(또는 Hub 모델)를 lm-evaluation-harness 공개 벤치마크로 채점한다. 벤치마크마다 스테이지가 하나라 나중에 추가한 벤치마크만 새로 채점하고, `evaluation_compare` 와 결과를 공유한다.

**진입점**: `llmclick run configs/evaluation/benchmark.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(`experiment` 와 `checkpoint`, 또는 Hub `name` 과 커밋 `revision`), `benchmarks`(`preset`: `korean`, `small_general` 또는 태스크 목록), harness 설정 | 벤치마크별 `results`, `samples.jsonl`, `report` 스테이지의 `report.json` |

**처리 흐름**: `BenchmarkEvaluation` 에서 `score:<task>`(벤치마크마다 하나, `BenchmarkStage`), `report` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `evaluation/benchmark_evaluation.py` | stage | `BenchmarkConfig`, 프리셋, 벤치마크별 `BenchmarkStage`, `BenchmarkReport`(`evaluation_compare` 도 재사용) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_evaluation_benchmark_benchmark_evaluation.py` |
| 통합 | `tests/integ/test_evaluation_benchmark.py` |

**제약과 미구현**: `benchmarks.preset` 은 등록된 프리셋이어야 하고 프리셋이나 태스크가 하나 이상 있어야 한다. `thinking` 은 `chat_template: true` 가 필요하다. 언어 모델이 아닌 실험과 lm-eval 에 없는 태스크는 거부한다(`evaluation/benchmark_evaluation.py`).

---

### evaluation_compare: 체크포인트 비교

**설명**: 기준 모델을 포함한 여러 체크포인트를 같은 벤치마크, 행, decision 질문, MTEB 태스크로 채점해 기준 대비 차이와 불확실성을 한 표, 다각형 차트, Markdown 요약으로 쓴다. 각 채점 스테이지는 단일 모델 레시피와 같은 것이라 이미 잰 결과를 재사용한다. decision 질문은 행에 `id` 가 있으면 모든 모델 쌍의 정확도 차이를 같은 문항끼리 짝지어 95% 구간과 함께 내고(`decision_pairs`), 라벨별 오답 비율(`decision_mistakes`)도 낸다.

**진입점**: `llmclick run configs/evaluation/compare.yaml`, `llmclick run configs/evaluation/small_llms.yaml`, `llmclick run configs/evaluation/gateway_routing_compare.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `runs`(라벨별 모델, 하나는 기준), `benchmarks`, `rows`, `decision`, `embedding` 중 하나 이상, 비교 축 | `report` 스테이지의 `report.json`, `summary.md`, `axes.svg` |

**처리 흐름**: `CompareEvaluation` 에서 `score:<label>:<task>`(벤치마크), `rows` 와 `rows:<label>`(행 채점), `questions` 와 `decision:<label>`(decision 채점), `embedding:<label>:<task>`(MTEB), `report` 순. config 에 있는 섹션의 스테이지만 만든다.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `evaluation/compare_evaluation.py` | stage | `CompareConfig`, 기준 대비 차이 판정, `paired()`, `mistakes()`, 차트, `CompareReport` |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_evaluation_compare_compare_evaluation.py` |
| 통합 | `tests/integ/test_evaluation_compare.py` |

**제약과 미구현**: run 라벨은 서로 달라야 하고, 하나는 시작 가중치(`checkpoint: base` 또는 Hub `name`)여야 한다. `benchmarks`, `rows`, `decision`, `embedding` 중 하나는 있어야 하고, 축은 그 섹션들이 내는 항목만 이름할 수 있다(`evaluation/compare_evaluation.py`).

---

### evaluation_custom: 레시피 지표로 임의 행 채점

**설명**: 학습된 실험의 체크포인트를 그 실험을 학습한 레시피 자신의 지표(`evaluate`)로 임의 행에서 채점하고, 학습 행과의 오염도를 함께 보고한다.

**진입점**: `llmclick run configs/evaluation/custom.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(`experiment`, `checkpoint`: `validate`, `train`, `base` 또는 디렉터리), `data.sources`(실험 레시피 형식의 행) | `rows.jsonl`, 채점 결과, `report` 스테이지의 `report.json`(지표, 오염도) |

**처리 흐름**: `CustomEvaluation` 에서 `rows`, `score`, `report` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `evaluation/custom_stages.py` | stage | `RowsStage`, `ScoreStage`, `ReportStage`(모델과 행 묶음별로 `for_` 로 만들어 `evaluation_compare`, `evaluation_decision` 도 재사용) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_evaluation_custom_contamination_check.py` |
| 통합 | `tests/integ/test_evaluation_custom.py` |

**제약과 미구현**: 실험 없는 Hub 모델(`model.name`)은 채점할 수 없다. 벤치마크와 임베딩 레시피만 Hub 모델을 받는다(`evaluation/source_model.py`). 실험 레시피 형식에 맞지 않는 행이나 빈 행 집합은 거부한다(`evaluation/custom_stages.py`).

---

### evaluation_decision: decision 모델 채점

**설명**: decision 실험의 체크포인트를 Jev 행이나 JevBench 공개 티어에서 추론 없이, 그리고 선택 시 추론 후 채점해 accuracy, NLL, ECE 를 티어별 우연 수준과 함께, 추론 길이와 질문당 지연과 함께 쓴다.

**진입점**: `llmclick run configs/evaluation/decision.yaml`, `llmclick run configs/evaluation/route.yaml`, `llmclick run configs/evaluation/gateway_routing.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(decision 실험), `data.sources`(Jev 행 또는 `jevbench` 소스), `think`(`off`, `on`, `both`) | `items.jsonl`(문항마다 `option`, `predicted_option`), 채점 결과(티어별 `by_tier`; 질문 키가 둘 이상이면 `by_question` 에 키별 정확도, 우연 수준, 라벨별 `by_label` 의 recall 과 precision), `report` 스테이지의 `report.json` |

**처리 흐름**: `DecisionEvaluation` 에서 `rows`, `score`(`DecisionScoreStage`), `report` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `evaluation/decision_evaluation.py` | stage | `DecisionConfig`, `jevbench` 소스, `DecisionScoreStage`, `DecisionReport`(`evaluation_compare` 도 재사용) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_evaluation_decision_decision_evaluation.py` |
| 통합 | `tests/integ/test_evaluation_decision.py` |

**제약과 미구현**: decision 레시피가 아닌 실험은 거부한다. JevBench 티어는 `easy`, `standard`, `hard` 만 받는다(`evaluation/decision_evaluation.py`).

---

### evaluation_embedding: MTEB 채점

**설명**: 임베딩 모델을 `mteb` 패키지의 MTEB 태스크로 채점한다. 태스크마다 캐시되는 스테이지가 하나다.

**진입점**: `llmclick run configs/evaluation/embedding.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(임베딩 실험 또는 Hub 모델), `tasks`, `max_length` | 태스크별 결과와 main_score, `report` 스테이지의 `report.json` |

**처리 흐름**: `EmbeddingEvaluation` 에서 `score:<task>`(태스크마다 하나, `EmbeddingStage`), `report` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `evaluation/embedding_evaluation.py` | stage | `EmbeddingConfig`, mteb 인코더 어댑터, `EmbeddingStage`, `EmbeddingReport`(`evaluation_compare` 도 재사용) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | 없음: 이 기능의 모듈 검사는 통합 테스트 파일이 함께 한다 |
| 통합 | `tests/integ/test_evaluation_embedding.py` |

**제약과 미구현**: 임베딩 모델이 아닌 레시피나 아키텍처, 알 수 없는 MTEB 태스크는 거부한다(`evaluation/embedding_evaluation.py`).

---

### evaluation_wakeword: 웨이크워드 검출기 평가

**설명**: 학습에 쓰지 않은 녹음을 여러 잡음 조건에서, 그리고 문구가 없는 장시간 오디오에서 검출기를 80ms 마다 채점해, 조건별 미검출률, 시간당 오수락, 임계값 스윕을 쓴다. 점수 추적은 저장해 임계값을 바꿔도 다시 듣지 않는다.

**진입점**: `llmclick run configs/evaluation/wakeword.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(`wakeword` 실험과 `checkpoint`: `validate`, `train`, 또는 번들 디렉터리), 녹음 소스, 주변음과 잡음 WAV | `clips` 의 jsonl, `traces.npz`, `report` 스테이지의 `report.json` |

**처리 흐름**: `WakewordEvaluation` 에서 `clips`, `traces`, `report` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `evaluation/wakeword_evaluation.py` | stage | `WakewordEvaluationConfig`, `ClipsStage`, `TraceStage`, `WakewordReport` |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_evaluation_wakeword_wakeword_evaluation.py` |
| 통합 | `tests/integ/test_evaluation_wakeword.py` |

**제약과 미구현**:
- `checkpoint` 가 `validate` 나 `train` 이면 `model.experiment` 가 필요하다. 오디오 파일이 없는 행, `.wav` 가 없는 디렉터리는 거부한다(`evaluation/wakeword_evaluation.py`).
- `# ponytail:` 목표 오수락에서의 임계값은 스윕한 값 중 가장 민감한 것이고 사이를 보간하지 않는다. 0.01 간격이 거칠면 보간한다(`evaluation/wakeword_evaluation.py`).

---

### job_api: HTTP Job API
### gateway_routing: Gateway Routing decision model

**설명**: 온프렘 게이트웨이가 요청을 어느 모델로 보낼지 정하도록, 사용자 지시문 하나(첨부의 종류와 길이 포함)에서 과제 라벨 11개 중 하나와 복잡도 `low`, `medium`, `high` 중 하나를 선택지별 확률과 함께 한 번의 forward 로 내는 decision model 을 만든다. 새 레시피 종류 없이 `data_synthetic`, `llm_decision_sft`(readout 헤드, Qwen3.5-0.8B), `evaluation_decision` 의 config 세 개를 잇고, 세 레시피에 필요한 확장(질문 두 개짜리 행, 첨부 줄, 생성 교사와 라벨 교사 분리, 질문별과 라벨별 지표)을 더했다.

**진입점**: `llmclick run configs/data/gateway_routing_claude.yaml` 과 `configs/data/gateway_routing_gpt.yaml`(합성 데이터 절반씩), `llmclick run configs/llm/gateway_routing.yaml`(학습), `llmclick run configs/evaluation/gateway_routing.yaml`(사람 평가셋 채점), `POST /api/jobs`.

**입력과 결과**

| 단계 | 입력 | 결과 |
|---|---|---|
| 데이터 | 과제 라벨을 `kind` 로 하는 상황 시드, 생성 교사(`claude_cli` 또는 `codex_cli`: 로컬에 로그인된 Claude Code CLI 와 Codex CLI, API 키 없음), 라벨 교사(반대쪽, `respond.teacher`), 복잡도 신호 5개와 임계값(`select.scored`) | `select/rows.jsonl`: Jev 행 `{"state": 요청(첨부가 있으면 `Attachments: spreadsheet (4200 tokens)` 줄, 파일마다 `--- spreadsheet ---` 줄과 앞 500자, 빈 줄, 요청), "questions": {"task", "complexity"}}` |
| 학습 | 위 두 실험의 행 | 체크포인트, `validation.json`(`accuracy`, `accuracy/task`, `accuracy/complexity`, `nll`, `ece`) |
| 평가 | 사람이 쓴 330개 요청 `{"id"?, "instruction", "attachments", "task", "complexity"}`(`samples/evaluation/gateway_routing_human.jsonl`, 로컬; 모양은 `samples/gateway_routing_requests.jsonl`), `decision_requests` 소스가 데이터 config 의 질문과 criteria 로 Jev 행 조립 | `report.json`: `by_question.task.accuracy`(목표 0.85), `by_label` 의 라벨별 recall 과 precision |

**처리 흐름**: 데이터는 `SyntheticData` 의 `seeds`, `prompts`(`labelled_requests` 가 첨부를 붙이고, 호출마다 업무 분야 `topics` 와 난이도 `levels` 를 돌려 가며 지정), `respond`(라벨 교사가 요청마다 3회 JSON 으로 과제 라벨과 신호 점수), `verify`(과제 라벨이 시드와 같아야 하고, 복잡도는 신호 합의 다수결), `select`(질문 두 개짜리 Jev 행) 순. 학습과 평가는 `llm_decision_sft`, `evaluation_decision` 그대로.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `configs/data/gateway_routing_claude.yaml`, `configs/data/gateway_routing_gpt.yaml` | config | 시드 33개(라벨마다 3개, 절반마다 요청 1,485개, 합쳐 2,970개), 라벨 정의, 업무 분야 12개와 난이도 3개, 라벨 교사의 system 프롬프트, 복잡도 신호와 임계값 `[3, 6]` |
| `configs/llm/gateway_routing.yaml` | config | Qwen3.5-0.8B, readout 헤드, LoRA, 검수할 행 제외(`exclude`), `validation.min: {accuracy/task: 0.85}` |
| `configs/llm/gateway_routing_small.yaml` | config | 같은 설정의 Qwen3-0.6B |
| `configs/evaluation/gateway_routing_compare.yaml` | config | 학습 전 모델과 두 후보를 학습에서 뺀 200개에서 비교 |
| `modeling/tuning/row_sources.py` | source | `local_jsonl` 의 `exclude`: 다른 파일에 있는 행을 `state` 로 맞춰 제외 |
| `configs/evaluation/gateway_routing.yaml` | config | 사람 평가셋, 추론 없이 요청 하나씩 |
| `data/request_source.py` | source | `decision_requests`: 손으로 라벨한 요청 파일과 데이터 config 로 학습 행과 같은 Jev 행을 만듦(`decision_row`, `attachment_block` 재사용) |
| `modeling/modeling_config.py` | schema | 행 소스의 `config`, `exclude` 경로도 지문과 API 허용 경로에 포함(`FILE_KEYS`) |
| `data/data_config.py` | schema | `ScoredQuestion`(signals, thresholds, `label()`), `SelectSettings.scored`, `RespondSettings.teacher` |
| `data/prompts_stage.py` | stage | `labelled_requests` 의 `attachments`, `attachment_chars`, `topics`, `levels` 파라미터, `attachment_line()`, `attachment_block()` |
| `data/concurrent_calls.py` | stage | `in_order()`: `budget.concurrent_calls` 개씩 동시 호출, 결과는 작업 순서대로 |
| `data/respond_stage.py` | stage | `respond.teacher` 로 라벨, 지문에 포함, `budget.concurrent_calls` 개씩 동시 호출 |
| `data/verify_stage.py` | stage | `labels_of()`: JSON 답에서 라벨과 신호 점수, 보상은 과제 라벨, 다수결은 복잡도 |
| `data/select_stage.py` | stage | `decision_row()` 가 두 번째 질문을 붙임 |
| `modeling/llm/methods/decision/decision_method.py` | method | `Item.keys`, 질문 키가 둘 이상이면 `accuracy/<키>` |
| `evaluation/decision_evaluation.py` | stage | items 의 `option`, `predicted_option`, 리포트의 `by_question` 과 `by_label` |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_gateway_routing_request_source.py`, `tests/unit/test_data_synthetic_data_config.py`, `tests/unit/test_data_synthetic_verify_stage.py`, `tests/unit/test_data_synthetic_prompts_stage.py`, `tests/unit/test_data_synthetic_concurrent_calls.py`, `tests/unit/test_llm_decision_sft_decision_method.py`, `tests/unit/test_evaluation_decision_decision_evaluation.py`, `tests/unit/test_framework_row_sources.py`, `tests/unit/test_evaluation_compare_compare_evaluation.py` |
| 통합 | `tests/integ/test_gateway_routing.py` |

**실행 순서**(4번까지 2026-12-25에 끝남, 5번은 사람 평가셋이 없어 실행하지 않음)

1. `uv run llmclick run configs/data/gateway_routing_claude.yaml` 과 `configs/data/gateway_routing_gpt.yaml`. 로그인된 `claude` 와 `codex`(PATH 또는 ChatGPT 앱)가 필요하고 키는 없다. 예산에서 멈추면 `budget.max_usd` 를 올려 다시 실행하면 답한 것은 캐시로 남는다. 요청 작성과 라벨 호출은 `budget.concurrent_calls`(3)개씩 동시에 나가고, 바꿔도 실험 키는 그대로다. 결과는 1,308개와 1,452개, 합쳐 2,760개다.
2. 사람이 검수할 200개(라벨마다 18개나 19개, 절반마다 100개)는 `output/gateway_review/held_out.jsonl` 에 있고, 학습 config 의 `exclude` 가 학습에서 뺀다. 학습과 검증에 쓰는 행은 2,560개다. 비교 평가의 입력은 `output/gateway_review/reviewed.jsonl` 로, 생성된 라벨을 그대로 쓰고 사람이 고친 것만 바꾼 파일이다.
3. `uv run llmclick run configs/llm/gateway_routing.yaml` 과 `configs/llm/gateway_routing_small.yaml`. `validation.json` 의 `accuracy/task` 가 0.85 미만이면 validate 가 실패하고 체크포인트 링크가 생기지 않는다.
4. 두 학습 실험 키가 들어 있는 비교 config 를 돌린다: `uv run llmclick run configs/evaluation/gateway_routing_compare.yaml`. `summary.md` 에서 모델 쌍의 정확도 차이와 95% 구간, `high -> low` 비율, 지연(`seconds_p50`, `seconds_p95`)을 본다.
5. 사람 평가셋을 `samples/evaluation/gateway_routing_human.jsonl` 에 쓰고(모양은 `samples/gateway_routing_requests.jsonl`), 고른 학습 실험의 키를 `configs/evaluation/gateway_routing.yaml` 의 `<hash>` 에 넣고 `uv run llmclick run configs/evaluation/gateway_routing.yaml`. `report.json` 의 `by_question.task.accuracy` 와 `by_label` 을 본다.

**제약과 미구현**:
- 데이터 총량은 3,000개 이하로 정했다(2026-12-23).
- 전체 생성 전에 시드 3개로 줄인 시험 실행을 했다(2026-12-23, 절반마다 요청 18개). 라벨 교사가 시드의 과제 라벨에 동의한 비율은 36개 중 35개, 복잡도는 `low` 5, `medium` 15, `high` 16개였다. `topics` 와 `levels` 를 넣기 전에는 9, 23, 4개였고 같은 시드의 두 호출이 같은 소재(이사할 집 고르기, 조선 시대 과거 시험)를 되풀이했다.
- 학습과 비교는 2026-12-25에 A100 80GB 한 장에서 돌렸다(실험 `gateway-routing-qwen3.5-0.8b-88e7a275`, `gateway-routing-qwen3-0.6b-909503bb`, `gateway-routing-candidates-80eb0fe7`). 학습에서 뺀 200개에서 과제 정확도는 Qwen3.5-0.8B 0.960, Qwen3-0.6B 0.965, 학습 전 0.140이고, 복잡도 정확도는 0.820, 0.800, 0.275다. 두 후보의 차이는 과제와 복잡도 모두 95% 구간 안이다. `high` 를 `low` 로 답한 경우는 두 후보 모두 없다. 질문 하나의 p50 지연은 0.050초와 0.053초이고, 요청 하나는 질문 두 개다.
- 위 점수의 정답은 두 교사 모델의 라벨이다. 사람이 단 라벨과 실제 사용자 요청에서는 재지 않았다.
- 두 모델을 A100 80GB 에서 동시에 학습하면 메모리가 79GB 까지 차므로 차례로 돌린다.
- 데이터 config 전체 실행 전에 검증한 것은 config 네 개의 검증 통과, 가짜 교사와 tiny 모델로 데이터 생성, 학습, 평가를 이은 통합 테스트, 그리고 `claude_cli` 교사의 실제 호출 한 번(JSON 라벨 응답과 토큰, 비용 보고)이다. `codex_cli` 도 ChatGPT 앱에 든 codex(0.177.1)로 실제 호출 한 번(gpt-6.2-astra, ChatGPT 계정)을 확인했다.
- 생성한 데이터의 `high` 비율은 GPT 가 라벨을 단 절반이 41%, Claude 가 단 절반이 17% 다. 요청의 난이도 차이인지 채점 차이인지 확인하지 않았다.
- 범위는 단건 요청(대화 이력 없음)이다. 첨부가 있으면 종류와 전체 토큰 수, 파일마다 앞 500자(`prompts.params.attachment_chars`)가 state 에 들어간다. 뒷부분에만 있는 단서는 모델이 볼 수 없다. 게이트웨이는 첨부에서 텍스트를 뽑아 같은 길이로 자르고 state 를 같은 모양으로 만들어야 한다(`configs/data/gateway_routing_claude.yaml` 머리말).
- 복잡도 임계값 `[3, 6]` 과 라벨 문구는 계획안의 초안이다. 바꾸면 데이터 실험의 지문이 바뀌어 다시 만든다.
- 서빙 인터페이스(`task.label`, `confidence`, `model_version`), 공개 router 와 mmBERT ablation, 사람 평가셋 작성은 범위 밖이다.

---


**설명**: 레시피 실행을 HTTP 로 연다. config 를 검증만 하거나, 백그라운드 워커에서 실행하고 상태와 진행률을 조회, 취소한다. 평가 레시피가 쓴 리포트를 목록과 전문으로 읽고, 서버가 아는 레시피 목록을 돌려준다. Job 은 SQLite 테이블에 남아 재시작 후에도 조회되고, 같은 config 를 실행 중에 다시 제출하면 같은 Job 을 돌려준다.

**진입점**: `llmclick serve` 또는 `uvicorn core.api.api_app:app`(`uvicorn main:app`), 그리고 아래 엔드포인트. 세부는 [api_spec.md](api_spec.md).

| 엔드포인트 | 라우터 |
|---|---|
| `DELETE /api/jobs/{job_id}` | `job_channel.py` |
| `GET /api/evaluations` | `evaluation_channel.py` |
| `GET /api/evaluations/{experiment}` | `evaluation_channel.py` |
| `GET /api/jobs` | `job_channel.py` |
| `GET /api/jobs/{job_id}` | `job_channel.py` |
| `GET /api/system/recipes` | `system_channel.py` |
| `GET /health` | `api_app.py` |
| `POST /api/config/load` | `config_channel.py` |
| `POST /api/config/validate` | `config_channel.py` |
| `POST /api/jobs` | `job_channel.py` |

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `config_path`(서버의 YAML) 또는 본문의 config | `ConfigSummary`(레시피, 실험 키, 디렉터리, 스테이지 계획, config) |
| `POST /api/jobs` 의 `JobRequest` | `JobResponse`(202), `job_id` 는 실험 키와 스테이지 계획의 해시 |
| `job_id` | Job 상태(`pending`, `running`, `done`, `failed`, `cancelled`, `interrupted`)와 진행률 |
| `output_dir`, `recipe`, `experiment` | 평가 리포트 목록(`EvaluationSummary`) 또는 리포트 전문 |
| 없음 | 레시피별 스테이지와 레지스트리 키(`catalogue()`) |

**처리 흐름**: `core/api/api_app.py` 에서 `authorized`(토큰 검사)를 거쳐 라우터로. Job 은 `job_channel.create` 에서 `config_channel.parse`(경로 제한 `confined`, `pipeline.load` 또는 `pipeline.build`), `store().submit`, 워커가 `Pipeline.run` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `core/api/__init__.py` | package | API 패키지 |
| `core/api/api_app.py` | api | FastAPI 앱, `/health`, 라우터에 토큰 의존성 부착 |
| `core/api/access_guard.py` | api | `API_TOKEN` Bearer 검사, `API_PATHS` 밖 경로 403 |
| `core/api/api_schema.py` | api | 요청, 응답 본문(`JobRequest`, `JobResponse`, `ConfigSummary`, `EvaluationSummary`) |
| `core/api/job_store.py` | service | SQLite Job 테이블과 장치별 워커 풀, 취소, 재시작 시 `interrupted` 표시 |
| `core/api/routers/__init__.py` | api | 라우터 묶음 |
| `core/api/routers/config_channel.py` | api | `/api/config/load`, `/api/config/validate` |
| `core/api/routers/job_channel.py` | api | `/api/jobs` 제출, 목록, 조회, 취소 |
| `core/api/routers/evaluation_channel.py` | api | `/api/evaluations` 목록과 전문 |
| `core/api/routers/system_channel.py` | api | `/api/system/recipes` |
| `main.py` | api | 저장소 루트에서 `uvicorn main:app` 진입 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | 없음: 이 기능의 모듈 검사는 통합 테스트 파일이 함께 한다 |
| 통합 | `tests/integ/test_job_api.py` |
| 통합 | `tests/integ/test_evaluation_custom.py` |

`/api/evaluations` 조회는 학습된 실험을 공유하려고 `test_evaluation_custom.py` 에 있다.

**제약과 미구현**:
- `API_TOKEN` 이 비어 있으면 `/api/*` 가 열려 있다. `/health` 는 항상 토큰 없이 열린다(`core/api/access_guard.py`, `core/api/api_app.py`).
- 끝난 Job 은 취소할 수 없다(409). 취소는 다음 진행률 보고 시점에 멈춘다(`core/api/routers/job_channel.py`).
- `# ponytail:` `tts_piper` 의 fit 중에는 Piper 가 진행률을 보내지 않아 취소된 Job 이 fit 이 끝나야 멈춘다(`modeling/tts/tts_stages.py`).
- 서버가 Job 이 끝나기 전에 멈추면 그 Job 은 `interrupted` 로 표시되고 다시 제출해야 한다(`core/api/job_store.py`).

---

### llm_agent_rl: 여러 턴 agentic RL

**설명**: 정책 모델이 여러 턴에 걸쳐 답한다. 한 턴에 도구를 호출하면 환경이 실행한 결과를 tool 턴으로 붙이고 다음 턴으로 넘어가며, 호출 없는 턴이 최종 답이다. 최종 답에 보상을 매기고 같은 프롬프트의 궤적끼리 GRPO 로 비교한다. 각 턴은 모델이 실제로 본 프롬프트와 그 턴에 쓴 토큰을 별도 시퀀스로 학습하고, 궤적의 advantage 를 받는다. 그래서 template 이 이전 턴을 나중에 다르게 렌더링해도(Qwen3 의 thinking 블록) 학습한 내용이 어긋나지 않는다. GRPO 의 `policy_loss`, `clip`, `beta`, `iterations`, `loss_norm`, `scale_rewards` 를 그대로 받는다.

**진입점**: `llmclick run configs/llm/agent_rl.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"prompt", ...보상이 읽는 키(예: "answer")}`(예: `samples/llm_agent_rl.jsonl`), `method.environment`(`calculator`, `lookup` + `path`), `method.max_turns`, `method.max_new_tokens`(턴마다), `method.reward`, GRPO 키 | `train` 체크포인트, `validation.json`(reward: greedy 궤적의 평균 보상, turns, tool_calls, malformed: 읽을 수 없는 호출로 끝난 비율, answered: 최종 답을 낸 비율) |

**처리 흐름**: `AgentRLPipeline` 에서 `data`, `train`, `validate` 순. 학습 스텝마다 프롬프트당 `group_size` 개 궤적을 한 배치로 한 턴씩 진행한다.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/agent_method.py` | method | 롤아웃, 궤적 보상과 advantage, 턴별 시퀀스, 평가 |
| `modeling/llm/agent/agent_environment.py` | environment | `ENVIRONMENTS` 레지스트리, `calculator`(ast 로 산술만 해석, 실행하지 않음), `lookup`(로컬 문서 검색) |
| `modeling/llm/agent/tool_call_parser.py` | parser | 생성문에서 tool call 읽기(Qwen3 JSON, Qwen3.5 XML 형식) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_agent_rl_agent_method.py` |
| 단위 | `tests/unit/test_llm_agent_rl_agent_environment.py` |
| 단위 | `tests/unit/test_llm_agent_rl_tool_call_parser.py` |
| 통합 | `tests/integ/test_llm_agent_rl.py` |

**제약과 미구현**: 생성문은 신뢰하지 않는 입력이다. 읽을 수 없는 호출 블록이 나오면 궤적을 끝내고 빈 답으로 채점한다. 도구 오류(없는 도구, 잘못된 인자, 계산 오류)는 오류 문장을 결과로 돌려줘 정책이 읽게 한다. 계산기는 숫자와 사칙연산, `//`, `%`, `**`(지수 64 이하, 결과 1e30 이하), 괄호만 받고 식은 200자까지다. 도구 결과는 1000자에서 자른다. 다음 턴 프롬프트가 `training.max_length` 를 넘으면 그 궤적은 거기서 끝난다. `max_turns` 안에 최종 답이 없으면 빈 답으로 채점한다. 턴이 많은 궤적일수록 학습 시퀀스가 많다(`loss_norm: sequence` 는 턴마다 같은 무게). 롤아웃은 HF `generate` 라 느리고, 코드 실행 환경과 외부 API 도구는 없다. `lookup` 의 `path` 내용은 train 지문에 들어간다. MPS 에서 Qwen3-0.6B 는 샘플 문제에서 처음부터 계산기를 한 번 호출하고 맞혀(reward 1.0, turns 2.0) 그룹 안 보상 차이가 없었고, 계산기 사용 힌트를 뺀 문제로 16 스텝을 돌려도 같았다. 이 샘플로는 학습 신호가 생기지 않는다. 롤아웃, 도구 실행, 턴별 학습 경로는 실제 모델에서 돌았다. 더 어려운 과제(여러 번의 호출이 필요한 문제, 검색)가 필요하다. Qwen3.5-0.8B 의 XML 형식 호출도 실제 생성문에서 읽혔다(greedy 6 문항 reward 0.83, 한 문항은 계산기 없이 답함).

---

### llm_decision_cispo: decision 헤드 추론 강화

**설명**: 모델이 추론한 뒤 헤드로 선택지를 고르고, 그룹 안에서 정답을 더 확실히 고르게 한 추론을 CISPO 로 강화한다(Jeeves 2단계). 보통 `llm_decision_sft` 체크포인트에서 시작한다.

**진입점**: `llmclick run configs/llm/decision_cispo.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| Jev 행 `{"state", "questions": {...}}` 또는 jeff 행(예: `samples/llm_decision.jsonl`), `model.head`(`pointer`, `readout`), `method`(`group_size`, `iterations`, `clip`, `temperature`, `max_think` 등) | `train` 체크포인트, `validation.json`(accuracy, nll, ece, questions, temperature, 선택 시 think_accuracy) |

**처리 흐름**: `DecisionCISPOPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/decision/cispo_method.py` | method | 추론 그룹 샘플링과 CISPO 손실 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_decision_sft_decision_method.py` |
| 통합 | `tests/integ/test_llm_decision_cispo.py` |

단위 테스트는 llm_decision_sft 와 공유하는 `decision/decision_method.py` 대상.

**제약과 미구현**: `model.head` 가 필수이고 `pointer`, `readout` 중 하나여야 한다(`modeling/llm/llm_config.py`). 학습 행이 2개 미만이면 학습과 보정 행으로 나눌 수 없어 거부하고, `training.max_length` 를 넘는 질문도 거부한다(`modeling/llm/methods/decision/decision_method.py`).

---

### llm_decision_export: decision 모델 내보내기

**설명**: 학습한 `readout` decision 모델의 헤드를 temperature 로 나눠 출력층(`lm_head`)의 선택지 코드 토큰 행에 넣고, 별도 헤드 파일이 없는 체크포인트로 쓴다. 다음 토큰 확률을 선택지 코드 안에서 읽으면 보정된 답이라 vLLM 과 `AutoModelForCausalLM` 이 그대로 서빙한다. 학습은 하지 않는다. 내보내는 스테이지 이름이 `train` 이라 `validate/checkpoint` 링크와 `evaluation_decision` 이 학습된 모델처럼 읽는다.

**진입점**: `llmclick run configs/llm/decision_export.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model.init`(`llm_decision_sft` 나 `llm_decision_cispo` 의 체크포인트 디렉터리), `model.head: readout`, Jev 또는 jeff 행(held-out 몫이 측정) | `train` 체크포인트(bfloat16 safetensors, `head.*` 없음, `tie_word_embeddings: false`), `validation.json`(accuracy, nll, ece, questions, temperature, base_accuracy, base_nll, accuracy_delta, nll_delta) |

**처리 흐름**: `ExportPipeline` 에서 `data`(`DataStage` 재사용), `train`(원본의 held-out 정확도 측정 후 출력층을 만들고 safetensors 를 파일 단위로 다시 씀, 임시 디렉터리에 쓰고 끝나면 이름 변경), `validate`(내보낸 모델의 정확도와 원본과의 차이) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/export/__init__.py` | package | 내보내기 패키지, import 시 레시피 등록 |
| `modeling/export/export_pipeline.py` | pipeline | `ExportPipeline` 등록, catalogue 에 내보낼 수 있는 헤드 |
| `modeling/export/export_config.py` | config | `ExportConfig`, `pointer` 헤드, adapter, 추론 옵션 거부 |
| `modeling/export/head_merge.py` | merge | 출력층 계산, 체크포인트를 새 출력층과 config 로 다시 쓰기 |
| `modeling/export/export_stages.py` | stage | `ExportStage`, `ExportMeasureStage` |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_decision_export_head_merge.py` |
| 통합 | `tests/integ/test_llm_decision_export.py` |

**제약과 미구현**: `pointer` 헤드는 프롬프트의 위치끼리 비교하므로 출력층에 합칠 수 없어 거부한다. `model.init` 에 `head.json` 이 없으면 새 헤드로 시작하게 되므로 거부한다. 내보낸 모델은 코드 토큰 말고는 출력층이 0 이라 텍스트를 생성하지 못하고, 그래서 `method.eval_think`, `method.think_fraction` 을 거부한다. 원점수와 temperature 가 따로 남지 않으므로 추가 학습과 재보정에는 원본 체크포인트를 쓴다. vLLM 서버 실행과 Hugging Face 업로드는 하지 않는다. MPS 에서 `gateway_routing` 의 두 체크포인트(Qwen3.5-0.8B, Qwen3-0.6B)를 내보내자 질문 160개에서 `accuracy_delta` 가 둘 다 0, `nll_delta` 가 -0.0010, -0.0002 였다. vllm-metal 0.35.0 이 이 두 가중치를 서빙한다. NVIDIA GPU 의 vLLM 은 확인하지 않았다.

---

### llm_decision_sft: decision 헤드 지도 학습

**설명**: 헤드가 질문의 선택지마다 점수를 내고 그 위의 교차 엔트로피로 학습한다. 선택적으로 기준 모델의 추론을 문맥으로 넣고, 보정 행으로 온도를 맞춘다.

**진입점**: `llmclick run configs/llm/decision_pointer.yaml`, `llmclick run configs/llm/decision_readout.yaml`, `llmclick run configs/llm/route.yaml`, `llmclick run configs/llm/gateway_routing.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| Jev 또는 jeff 행(예: `samples/llm_decision.jsonl`), `model.head`(`pointer`, `readout`), `method`(`calibration`, `eval_think`, `head_lr`, `max_think`, `think_fraction`) | `train` 체크포인트, `validation.json`(accuracy, nll, ece, questions, temperature, 선택 시 think_accuracy; 레코드가 질문 여럿을 물으면 질문 키마다 `accuracy/<키>`) |

**처리 흐름**: `DecisionSFTPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/decision/decision_sft_method.py` | method | 헤드 교차 엔트로피, 기준 모델 추론 캐시 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_decision_sft_decision_method.py` |
| 통합 | `tests/integ/test_llm_decision_sft.py` |

**제약과 미구현**: `model.head` 가 필수이고 `pointer`, `readout` 중 하나여야 한다(`modeling/llm/llm_config.py`). 질문 type 은 `choice`, `noul`, `score` 만 받는다. 학습 행이 2개 미만이면 거부한다(`modeling/llm/methods/decision/decision_method.py`).

---

### llm_dpo: 선호 최적화

**설명**: 건드리지 않은 기준 모델보다 `chosen` 을 `rejected` 보다 더 선호하도록 학습한다. 기준 모델의 로그 확률은 캐시한다.

**진입점**: `llmclick run configs/llm/dpo.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"prompt", "chosen", "rejected"}`(예: `samples/llm_dpo.jsonl`), `method.beta` | `train` 체크포인트, `validation.json`(accuracy, margin) |

**처리 흐름**: `DPOPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/dpo_method.py` | method | DPO 손실, 기준 로그 확률 캐시 |
| `modeling/llm/methods/preference_method.py` | method | 선호 행 검사, 길이, accuracy/margin 평가(`llm_orpo`, `llm_simpo` 와 공유) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_dpo_dpo_method.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: `chosen`, `rejected` 는 빈 문자열이 아니고 서로 달라야 하며, `prompt` 는 문자열이나 메시지 목록이어야 한다(`modeling/llm/methods/preference_method.py`).

---

### llm_grpo: 보상 기반 강화 학습

**설명**: 프롬프트마다 완성문 그룹을 샘플링해 보상 함수로 점수 매기고, 그룹 평균을 넘는 완성문의 가능도를 높인다. 보상은 정답 비교(`contains`, `exact_match`, `last_number`), 형식(`regex`), 길이(`length`), 교사 판정(`judge`), 이들의 가중합(`weighted`)이다.

**진입점**: `llmclick run configs/llm/grpo.yaml`, `llmclick run configs/llm/grpo_gsm8k.yaml`, `llmclick run configs/llm/grpo_weighted.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"prompt", ...보상이 읽는 키(예: "answer")}`(예: `samples/llm_grpo.jsonl`), `method`(`reward`, `group_size`, `beta`, `clip`, `clip_high`, `iterations`, `max_new_tokens`, `temperature`, `loss_norm`, `scale_rewards`, `reward_workers`, `policy_loss`) | `train` 체크포인트, `validation.json`(reward) |

**처리 흐름**: `GRPOPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/grpo_method.py` | method | GRPO 손실 |
| `modeling/llm/methods/grpo_reward.py` | method | 보상 레지스트리 `REWARDS` 와 규칙 보상, `weighted` 가중합(`data_synthetic` 의 verify 도 읽음) |
| `data/judge_reward.py` | reward | `judge` 보상: 교사가 루브릭으로 1-10 점, 0-1 로 환산, 프로세스 메모리 캐시. data 채널에서 등록해 modeling 이 data 를 import 하지 않는다 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_grpo_grpo_method.py` |
| 단위 | `tests/unit/test_llm_grpo_grpo_reward.py` |
| 단위 | `tests/unit/test_llm_grpo_judge_reward.py` |
| 통합 | `tests/integ/test_llm_grpo.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: 등록되지 않은 보상은 거부하고, `weighted` 는 각 `parts` 의 이름도 검사하며 `weighted` 를 중첩하지 않는다(`modeling/llm/methods/grpo_reward.py`). `method.beta > 0` 이면 `training.adapter` 가 필요하다: KL 기준이 어댑터 아래의 기준 모델이다(`modeling/llm/llm_config.py`). `reward_model` 은 `llm_reward` 체크포인트가 완성문을 채점한다([llm_reward](#llm_reward-보상-모델bradley-terry)). `judge` 는 새 완성문마다 교사를 한 번 부른다(스텝당 최대 `group_size` x `batch_size` 회, 순차 호출). 판정 응답은 신뢰하지 않는 입력이라 1-10 범위 밖의 숫자나 숫자 없는 응답은 최저점이다. `reward_workers` 가 1보다 크면 한 배치의 보상을 스레드로 동시에 계산하고 결과 순서와 값은 순차 계산과 같다. `local` 교사는 프로세스 안의 모델 하나라 호출이 잠금으로 차례를 지킨다(`data/teacher_client.py`). `loss_norm: token` 은 배치의 채점 토큰 전체로 평균을 내 긴 완성문의 토큰이 짧은 것과 같은 무게를 갖는다(Dr. GRPO, DAPO). 평균은 마이크로 배치 안에서 내므로 `accumulation` 이 1보다 크면 스텝 전체의 토큰 평균과 조금 다르다. `scale_rewards: false` 는 그룹 표준편차로 나누지 않는다. `policy_loss` 는 `ppo`(토큰마다 비율 클립), `gspo`(완성문마다 토큰 평균 로그 비의 지수 하나를 클립, Qwen3), `cispo`(토큰 비율을 위에서만 자르고 그래디언트 없는 가중치로 씀, MiniMax-M1) 중 하나이고, `clip_high` 는 위쪽 클립만 넓힌다(DAPO 의 clip-higher). 이 레시피는 샘플을 만든 가중치로 바로 학습하므로 그룹을 처음 쓸 때 비율이 1 이고 세 손실의 그래디언트가 같다. 차이는 `iterations` 가 1보다 클 때 재사용하는 스텝에서만 나고, 그때 `clipped`(클립된 토큰이나 완성문 비율)를 기록한다. `gspo` 는 `loss_norm: sequence` 만 받는다. MPS 에서 Qwen3-0.6B(lr 2e-6, `iterations: 2`)로 돌리면 재사용 스텝의 clipped 가 ppo(clip 0.2) 0.07에서 0.32, gspo(clip 3e-4, clip_high 4e-4) 0.38에서 1.0, cispo(clip_high 4) 0에서 0.01 이었다. 논문의 gspo 클립 값은 이 lr 에서 재사용 스텝을 대부분 멈추므로 `clipped` 를 보고 고른다. 이 다섯 키는 기본값이면 지문에서 빠진다.

---

### llm_instruction: 지시 튜닝

**설명**: instruction/input/output 레코드를 대화로 바꿔 SFT 하고, 손실은 output 에만 건다. `method.system` 이 있으면 시스템 메시지로 붙인다.

**진입점**: `llmclick run configs/llm/instruction.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"instruction", "input"?, "output"}`(예: `samples/llm_instruction.jsonl`), `method.system` | `train` 체크포인트, `validation.json`(loss, perplexity, tokens) |

**처리 흐름**: `InstructionPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/instruction_method.py` | method | 레코드를 대화로 바꾸는 SFT 확장(`modeling/llm/methods/sft_method.py` 의 `SFT` 상속) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | 없음: 이 기능의 모듈 검사는 통합 테스트 파일이 함께 한다 |
| 통합 | `tests/integ/test_tuning.py` |

단위 테스트 없음: 방법 코드가 `llm_sft` 의 SFT 를 그대로 쓴다.

**제약과 미구현**: `instruction`, `output` 은 문자열이어야 한다(`modeling/llm/methods/instruction_method.py`).

---

### llm_kto: 라벨 선호 최적화(KTO)

**설명**: 답 하나마다 바람직함(`true`) 또는 아님(`false`) 라벨만 있으면 학습한다. chosen, rejected 짝이 필요 없어 평점이나 좋아요/싫어요 기록을 그대로 쓴다. 기준 모델 대비 로그 확률 비를 바람직한 답은 올리고 아닌 답은 내리며, 기준점은 행끼리 답을 맞바꾼 쌍에서 추정한 KL 이다(KTO 논문).

**진입점**: `llmclick run configs/llm/kto.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"prompt", "completion", "label"}`(예: `samples/llm_kto.jsonl`, `data_synthetic` 의 `kto` 조립), `method.beta`, `method.desirable_weight`, `method.undesirable_weight` | `train` 체크포인트, `validation.json`(desirable_logp, undesirable_logp, gap: 토큰 평균 로그 확률 차) |

**처리 흐름**: `KTOPipeline` 에서 `data`, `train`, `validate` 순. `train` 이 학습 전에 기준 모델의 로그 확률(행의 답, 다음 행의 답)을 한 번 계산해 `reference_logps.json` 에 캐시한다.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/kto_method.py` | method | KTO 손실, 기준 로그 확률 캐시, 라벨별 평가 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_kto_kto_method.py` |
| 통합 | `tests/integ/test_tuning.py` |
| 통합 | `tests/integ/test_data_synthetic.py`(kto 조립) |

**제약과 미구현**: `label` 은 bool, `completion` 은 빈 문자열이 아니어야 한다. KL 추정용 맞바꾼 쌍은 학습 행 순서로 정해지고 `max_length` 에서 잘린다. validate 단계에는 기준 모델이 없어 지표는 절대 로그 확률이고, held-out 행에 한쪽 라벨이 없으면 그 지표와 `gap` 은 빠진다. 짝이 없어 행끼리 공유하는 턴 끝 토큰을 바람직하지 않은 행이 함께 내리므로 lr 에 민감하다: Qwen3.5-0.8B(MPS, 6 스텝)에서 2e-5 는 모델이 무너졌고(gap 2.87 → -0.56), 5e-6 은 바람직한 답의 확률도 내렸고, 1e-6 은 gap 을 7.69 로 넓히며 유지했다.

---

### llm_merge: 모델 병합

**설명**: 같은 기준 모델에서 갈라진 체크포인트 여럿을 학습 없이 하나로 합치고, 같은 held-out 행에서 기준 모델과 loss 를 비교한다. 규칙은 `linear`(가중 평균, model soup), `slerp`(두 모델 사이 구면 보간), `task_arithmetic`(기준 + 변화량의 가중합), `ties`(변화량을 큰 값만 남기고 부호를 선출해 같은 부호끼리 평균), `dare_linear`, `dare_ties`(변화량을 무작위로 버리고 남은 값을 키워 더하거나 TIES 로 합침)다. 병합하는 스테이지 이름이 `train` 이라 `validate/checkpoint` 링크, `evaluation_*` 레시피, 다른 실험의 `model.init` 이 학습된 모델처럼 읽는다.

**진입점**: `llmclick run configs/llm/merge_ties.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(기준 모델: task 규칙이 변화량을 재는 기준이고 held-out loss 비교 대상), `merge.rule`, `merge.models`(`path`: 체크포인트 디렉터리, 또는 `name`+`revision`: Hub 모델, `weight`), `merge.t`(slerp), `merge.density`(ties, dare), SFT 대화 행(held-out 몫이 측정) | `train` 체크포인트(병합 safetensors, 원본의 config 와 토크나이저), `validation.json`(loss, perplexity, base_loss, loss_delta) |

**처리 흐름**: `MergePipeline` 에서 `data`(`DataStage` 재사용), `train`(기준 모델 held-out loss 측정 후 safetensors 를 텐서 단위로 읽어 병합, 임시 디렉터리에 쓰고 끝나면 이름 변경), `validate`(병합 모델 loss 와 `loss_delta`) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/merge/__init__.py` | package | 병합 패키지, import 시 레시피 등록 |
| `modeling/merge/merge_pipeline.py` | pipeline | `MergePipeline` 등록, catalogue 에 규칙 목록 |
| `modeling/merge/merge_config.py` | config | `MergeConfig`(`merge:` 섹션, 병합할 모델의 출처와 고정), 규칙별 모델 수 검사, adapter 거부 |
| `modeling/merge/merge_rule.py` | rule | `RULES` 레지스트리와 여섯 규칙, 텐서 하나의 병합 |
| `modeling/merge/merge_stages.py` | stage | `MergeStage`, `MergeMeasureStage`, 파일 단위 병합(텐서 이름 대조, tie 된 출력층, DARE 시드) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_merge_merge_rule.py` |
| 통합 | `tests/integ/test_llm_merge.py` |
| 통합 | `tests/integ/test_tuning.py`(설정 검증) |

**제약과 미구현**: 병합할 모델은 같은 아키텍처라 텐서 이름과 shape 가 같아야 하고, 다르면 첫 차이를 들어 거부한다. tie 된 출력층(`lm_head.weight`)은 원본 파일에 있어도 대조와 병합에서 빼고, 불러올 때 다시 묶인다. task 규칙의 기준 모델에만 있는 텐서는 병합 결과에서 빠진다. Qwen3.5 공개 파일의 multi-token prediction 층(`mtp.*`)이 그렇다: transformers 가 읽지 않아 학습 체크포인트에 없다. 양자화된 체크포인트와 decision 헤드가 있는 체크포인트는 거부한다. 메모리에는 모델마다 텐서 하나씩만 올라오고, 출력 파일 하나 분량의 병합 결과가 쌓였다가 쓰인다. 병합 텐서는 첫 모델의 dtype(학습 체크포인트는 FP32)을 따르고 config 의 dtype 도 그렇게 바꾼다. bf16 기준 모델의 dtype 으로 쓰면 작은 변화량이 반올림으로 사라진다. DARE 가 버리는 위치는 `pipeline.seed` 와 텐서 이름으로 정해져 다시 실행해도 같다. `path` 는 실행할 때 확인하므로 아직 돌지 않은 실험을 가리킬 수 있고, 로컬 디렉터리면 그 내용이 train 지문에 들어간다. 저장소 안의 구현이고 mergekit 은 쓰지 않는다. MPS 에서 Qwen3-0.6B 의 SFT 와 distill 파일럿 체크포인트를 `ties` 로 합치자 SFT 행 held-out loss 가 9.9e-6(SFT 체크포인트 1.06e-5, 기준 0.147)이었다. Qwen3.5-0.8B 에서는 같은 체크포인트끼리의 `linear` 와 모델 하나의 `task_arithmetic` 이 그 체크포인트의 loss(0.703)를 그대로 냈다.

---

### llm_multi_teacher_on_policy_distillation: 다중 교사 on-policy distillation(MOPD)

**설명**: 행마다 `domain` 을 달고 도메인마다 교사를 하나씩 둔다. 학생이 직접 샘플링한 답을 그 행 도메인의 교사가 토큰마다 채점하고, [llm_on_policy_distillation](#llm_on_policy_distillation-on-policy-distillationopd) 과 같은 reverse KL 손실로 학습한다. 도메인별로 따로 학습한 전문 교사들의 능력을 학생 하나에 모은다(Xiaomi MiMo-V2-Flash 의 MOPD). `method.reward` 를 주면 답마다 정답 보상을 매기고, 같은 프롬프트의 답끼리 정규화한 값(평균을 빼고 표준편차로 나눔)에 `reward_weight` 를 곱해 그 답의 모든 토큰에 더한다. 보상이 정답을 아는 자리에서는 학생이 교사보다 나아질 수 있다.

**진입점**: `llmclick run configs/llm/multi_teacher_on_policy_distillation.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"prompt", "domain", ...보상이 읽는 키(예: "answer")}`(예: `samples/llm_multi_teacher_on_policy_distillation.jsonl`), `method.teachers`(도메인마다 `architecture`, `name`, `revision`), `method.samples`, `method.max_new_tokens`, `method.temperature`, 선택 `method.reward`(`llm_grpo` 의 보상 이름), `method.reward_weight` | `train` 체크포인트, `validation.json`(teacher_logp, reverse_kl 전체와 `teacher_logp/<domain>`, `reverse_kl/<domain>`, 보상이 있으면 reward: greedy 답의 평균 보상) |

**처리 흐름**: `MultiTeacherOnPolicyDistillationPipeline` 에서 `data`, `train`, `validate` 순. `train` 이 학습 전에 교사를 전부 학생과 같은 장치에 올리고 학습이 끝나면 내린다. 한 배치의 답을 도메인별로 나눠 각 교사가 자기 도메인의 답만 채점한다.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/multi_teacher_on_policy_distillation_method.py` | method | 도메인별 교사 지정, 행의 domain 검사, 그룹 정규화 보상 advantage, 보상 평가 |
| `modeling/llm/methods/on_policy_distillation_method.py` | method | 교사 로드, 도메인별 채점, reverse KL 손실, 도메인별 평가(상속해 씀) |
| `modeling/llm/methods/grpo_reward.py` | method | 보상 레지스트리 `REWARDS` |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_multi_teacher_on_policy_distillation_multi_teacher_on_policy_distillation_method.py` |
| 통합 | `tests/integ/test_llm_multi_teacher_on_policy_distillation.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: `domain` 이 `method.teachers` 에 없는 행은 data 단계에서 거부한다. 모든 교사는 학생과 토크나이저 어휘가 같아야 하고, 하나라도 다르면 로드할 때 거부하며 이미 올린 교사를 내린다. 교사는 학습 내내 전부 장치에 있어 메모리가 교사들의 합이다(FP32 기준 Qwen3-4B 약 16GB, Qwen3-1.7B 약 7GB). 보상은 같은 프롬프트의 답끼리 비교하므로 `method.reward` 가 있으면 `method.samples` 가 2 이상이어야 하고, 한 그룹의 답이 모두 같은 보상을 받으면 보상 항은 0이다. validate 단계는 보상을 매기려고 greedy 답을 한 번 더 생성한다. 교사가 하나이고 보상이 없으면 `llm_on_policy_distillation` 과 같은 손실이다(통합 테스트가 학습 로그로 비교한다). 교사 `name` 이 로컬 디렉터리면(예: 이 저장소에서 도메인별로 학습한 체크포인트) 그 내용이 train 지문에 들어가고, `reward_model` 보상의 체크포인트도 마찬가지다. 어휘가 다른 교사, 원격 서빙 교사, 학생을 다시 교사로 쓰는 반복은 없다. Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B 는 어휘가 같다. MPS 에서 Qwen3-1.7B 학생, Qwen3-4B(math)와 Qwen3-1.7B(chat) 교사, GPT-5.2 judge 보상으로 LoRA 20 스텝을 끝까지 돌렸고, 그 규모에서는 기준선 대비 성능 향상이 오차 안이었다.

---

### llm_on_policy_distillation: on-policy distillation(OPD)

**설명**: 학생 모델이 프롬프트에 직접 답을 샘플링하고, 같은 어휘를 쓰는 큰 교사 모델이 그 답의 토큰마다 로그 확률을 매긴다. 토큰마다 학생과 교사의 로그 확률 차(reverse KL 추정)를 그 토큰의 손실 가중치로 써서, 학생이 쓰지 않을 텍스트를 흉내 내는 대신 자기 답이 교사와 갈라지는 자리를 고친다(Qwen3 보고서, Thinking Machines 의 on-policy distillation).

**진입점**: `llmclick run configs/llm/on_policy_distillation.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"prompt"}`(예: `samples/llm_grpo.jsonl`, 다른 키는 읽지 않음), `method.teacher`(`architecture`, `name`, `revision`), `method.samples`, `method.max_new_tokens`, `method.temperature` | `train` 체크포인트, `validation.json`(teacher_logp: 학생 greedy 답의 교사 토큰 평균 로그 확률, reverse_kl: 같은 토큰의 학생과 교사 로그 확률 차 평균) |

**처리 흐름**: `OnPolicyDistillationPipeline` 에서 `data`, `train`, `validate` 순. `train` 이 학습 전에 교사를 학생과 같은 장치에 올리고 학습이 끝나면 내린다. validate 단계는 교사를 다시 올려 채점한 뒤 내린다.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/on_policy_distillation_method.py` | method | 교사 로드와 어휘 검사, 샘플링, 도메인별 교사 채점, reverse KL 손실, 평가(`llm_multi_teacher_on_policy_distillation` 이 상속) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_on_policy_distillation_on_policy_distillation_method.py` |
| 통합 | `tests/integ/test_llm_on_policy_distillation.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: 교사와 학생의 토크나이저 어휘가 다르면 로드할 때 거부한다(Qwen3-0.6B 와 Qwen3-1.7B 는 같고, Qwen3 와 Qwen3.5 는 다르다). 교사는 학생의 `model.template` 으로 같은 토큰을 읽는다. 교사는 학습 내내 학생 옆 메모리에 있다(Qwen3-1.7B FP32 약 7GB). 교사 `name` 이 로컬 디렉터리면 그 내용이 train 지문에 들어간다(`modeling/tuning/tuning_config.py` 의 `local_models`). 토큰마다 자기 차이만 가중치로 쓰고 뒤 토큰의 차이를 앞으로 할인해 더하지 않는다. MPS 에서 Qwen3-0.6B 를 Qwen3-1.7B 로 18 스텝(lr 5e-6, 샘플 프롬프트) 학습하자 held-out reverse_kl 이 1.65 에서 0.59 로, teacher_logp 가 -1.79 에서 -0.60 으로 움직였다.

---

### llm_orpo: 기준 모델 없는 선호 최적화(ORPO)

**설명**: chosen 답의 토큰당 NLL 에 chosen 대 rejected 의 log-odds 비 항을 `lam` 만큼 더해 학습한다. SFT 와 선호 정렬을 한 손실로 하고 기준 모델 패스가 없다.

**진입점**: `llmclick run configs/llm/orpo.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| DPO 와 같은 행 `{"prompt", "chosen", "rejected"}`(예: `samples/llm_dpo.jsonl`), `method.lam` | `train` 체크포인트, `validation.json`(accuracy, margin: log-odds 차) |

**처리 흐름**: `ORPOPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/orpo_method.py` | method | ORPO 손실, 토큰 평균 로그 확률의 log-odds |
| `modeling/llm/methods/preference_method.py` | method | 선호 행 검사, 길이, 평가 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_orpo_orpo_method.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: 행 규칙은 `llm_dpo` 와 같다(`modeling/llm/methods/preference_method.py`).

---

### llm_quantize: 학습 후 양자화

**설명**: 학습된 체크포인트나 Hub 모델을 양자화하고, 같은 held-out 행에서 양자화 전후 loss 를 비교한다. 양자화하는 스테이지 이름이 `train` 이라 `validate/checkpoint` 링크, `evaluation_*` 레시피, 다른 실험의 `model.name` 이 학습된 모델처럼 읽는다.

**진입점**: `llmclick run configs/llm/quantize_awq.yaml`, `llmclick run configs/llm/quantize_gguf.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(디렉터리나 Hub ID+revision), SFT 대화 행(`data.sources`: train 몫이 보정, held-out 몫이 측정), `quantization.name`(`awq`, `gptq`, `w8a8`, `fp8`, `bnb_nf4`, `bnb_int8`, `gguf`), `quantization.rows`, 그 밖의 키는 scheme 인자(`scheme`, `smoothing`, gptq 와 w8a8 의 `dampening`, gguf 의 `type`) | `train/checkpoint` 양자화 모델(compressed-tensors, bitsandbytes 직렬화, 또는 `model.gguf` 와 tokenizer), `summary.json`(base_loss, base_perplexity, size_mb), `validation.json`(loss, perplexity, tokens, base_loss, loss_delta, size_mb) |

**처리 흐름**: `QuantizePipeline` 에서 `data`(`DataStage` 재사용), `train`(기준 모델 held-out loss 측정 후 scheme 실행, 결과는 임시 디렉터리에 쓰고 끝나면 이름 변경), `validate`(양자화 모델 loss 와 `loss_delta`) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/quantize/__init__.py` | package | 양자화 패키지, import 시 레시피 등록 |
| `modeling/quantize/quantize_pipeline.py` | pipeline | `QuantizePipeline` 등록, catalogue 에 scheme 목록 |
| `modeling/quantize/quantize_config.py` | config | `QuantizeConfig`(SFT 행, `quantization:` 섹션), adapter 거부 |
| `modeling/quantize/quantize_scheme.py` | scheme | `SCHEMES` 레지스트리, llm-compressor 레시피(AWQ, GPTQ, SmoothQuant+GPTQ, FP8), bitsandbytes 직렬화, llama.cpp 변환기 호출(GGUF) |
| `environment/llama_cpp/setup.sh` | environment | llama.cpp v0.7.0 소스를 sha256 확인 후 `LLAMA_CPP_DIR` 에 받는다. 다시 실행하면 아무것도 하지 않는다 |
| `modeling/quantize/quantize_stages.py` | stage | `QuantizeStage`, `QuantizeMeasureStage` |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_quantize_quantize_scheme.py` |
| 통합 | `tests/integ/test_llm_quantize.py` |

**제약과 미구현**: `quantize` extra(llm-compressor, bitsandbytes)가 필요하다. `bnb_nf4`, `bnb_int8`, `fp8` 은 CUDA 에서만 돈다(다른 장치는 시작할 때 거부). `awq`, `gptq`, `w8a8` 은 보정 행이 필요하고 순서를 섞지 않는다. GPTQ(`gptq`, `w8a8`)는 레이어 Hessian 이 양의 정부호가 아니면 `quantization.dampening` 을 올리라는 에러로 멈춘다: Qwen3-0.6B 는 샘플 행에서 기본값 0.01 로 실패하고 0.1 로 통과한다. `evaluation_benchmark`, `evaluation_compare` 는 lm-eval 이 compressed-tensors 체크포인트를 직접 읽어 따로 처리하지 않는다(MPS, CPU 에서 AWQ 로 확인). validate 단계는 compressed-tensors 체크포인트를 dense 로 풀어 로드하므로 측정 loss 는 양자화 오차를 반영하지만 속도는 반영하지 않는다(`modeling/llm/models/llm_backbone.py`). 출력층(`lm_head`)과 백본의 `frozen` 모듈(Qwen3.5 비전 타워)은 양자화하지 않는다. `gguf` 는 llama.cpp 의 Python 변환기를 앱 환경의 별도 프로세스로 실행하고(`environment/llama_cpp/setup.sh` 가 고정 릴리스를 받음), `type` 은 `q8_0`, `f16`, `bf16` 이다. k-quant(q4_k_m 등)는 llama.cpp 의 C++ 도구가 필요해 없다. transformers 가 GGUF 를 다시 읽어 validate 하므로 그 목록에 없는 아키텍처(Qwen3.5 hybrid)는 거부한다. 고정한 llama.cpp 커밋이 지문에 들어간다. `evaluation_benchmark` 와 `evaluation_compare` 는 `gguf_file` 로 GGUF 체크포인트를 읽는다(MPS 에서 q8_0 의 arc_challenge 40 문항 acc_norm 0.40, 원본 0.425). `training.adapter` 는 거부한다.

---

### llm_reward: 보상 모델(Bradley-Terry)

**설명**: DPO 와 같은 chosen, rejected 짝으로 답마다 점수 하나를 내는 보상 모델을 학습한다. 손실은 `-logsigmoid(r_chosen - r_rejected)` 다. 체크포인트는 출력 하나짜리 sequence classifier(`AutoModelForSequenceClassification`)라 보상 모델 서버나 다른 학습기가 그대로 읽고, `llm_grpo` 는 `reward_model` 보상으로 읽는다.

**진입점**: `llmclick run configs/llm/reward.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"prompt", "chosen", "rejected"}`(예: `samples/llm_dpo.jsonl`) | `train` 체크포인트(sequence classifier, `num_labels: 1`, `pad_token_id` 기록), `validation.json`(accuracy: chosen 점수가 더 높은 짝의 비율, margin: 점수 차 평균) |

**처리 흐름**: `RewardPipeline` 에서 `data`, `train`, `validate` 순. 백본을 sequence classifier 로 올리고(`LLMBackbone.scorer`), 각 답의 마지막 토큰 hidden state 에 `score` 층을 씌워 점수를 읽는다. LoRA 를 쓰면 새로 만든 `score` 층은 어댑터 옆에서 전부 학습하고(`modules_to_save`), 저장할 때 어댑터와 함께 합친다.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/reward_method.py` | method | 짝별 점수, Bradley-Terry 손실 |
| `modeling/llm/methods/scorer_reward.py` | reward | `llm_grpo` 의 `reward_model` 보상: 체크포인트를 프로세스당 하나 올려 완성문을 채점 |
| `modeling/llm/models/llm_backbone.py` | model | `scorer`, `sequence_scores`, sequence classifier 로드와 저장 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_reward_reward_method.py` |
| 통합 | `tests/integ/test_llm_reward.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: 점수는 범위가 없고, GRPO 는 그룹 안에서 비교하므로 순서와 간격만 쓴다. `reward_model` 보상은 프로세스당 보상 모델 하나를 최적 장치에 올려 두고 다른 `path` 를 요청받으면 바꾼다. Job 서버에서는 다음 요청까지 메모리에 남는다. 완성문마다 forward 한 번씩 순서대로 채점한다(`reward_workers` 를 늘려도 잠금으로 차례를 지킨다). `path` 가 로컬 디렉터리면 그 내용이 `llm_grpo` 의 train 지문에 들어간다. 과정 보상 모델(PRM)은 없다. MPS 에서 Qwen3.5-0.8B 를 LoRA 로 9 스텝 학습하자 held-out 8 짝의 accuracy 1.0, margin 1.66 이었고, 그 체크포인트를 보상으로 쓴 GRPO 6 스텝이 돌았다(보상 6.4 안팎).

---

### llm_pretrain: continued pretraining

**설명**: 평문 문서로 다음 토큰 예측을 이어서 학습한다. 문서를 끝 토큰으로 이어 붙여 `training.max_length` 블록으로 잘라 학습하므로 너무 긴 행이나 패딩으로 버리는 토큰이 없다. 모든 토큰이 학습 대상이다. `model.tokenizer` 로 어휘를 넓힌 뒤 새 토큰을 익히는 단계로 쓴다([llm_tokenizer](#llm_tokenizer-토크나이저-어휘-확장)).

**진입점**: `llmclick run configs/llm/pretrain_ko.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"text"}`(예: `samples/llm_pretrain_ko.jsonl`, 길이 제한 없음), `model.tokenizer`(선택), `training.adapter`(선택) | `train` 체크포인트, `validation.json`(loss, perplexity, tokens, nll_per_char: 글자당 손실로 토크나이저가 달라도 비교 가능) |

**처리 흐름**: `PretrainPipeline` 에서 `data`, `train`(학습 행을 블록으로 묶은 뒤 학습), `validate`(held-out 행을 같은 방식으로 묶어 측정) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/pretrain_method.py` | method | 텍스트 행 검사, packing, 모든 토큰 loss, nll_per_char 평가(`llm_tokenizer` 가 행 검사를 같이 씀) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_pretrain_pretrain_method.py` |
| 통합 | `tests/integ/test_llm_pretrain.py` |

**제약과 미구현**: 코퍼스 전체의 토큰을 메모리에 올린다(스트리밍 없음). 한 블록 안의 문서끼리 attention 을 막지 않는다. 원래 분포의 데이터를 섞는 replay 는 `data.sources` 에 소스를 더해 하고, 비율은 소스별 `limit` 으로 정한다. 행 길이 검사(`overflow`)는 적용되지 않는다. MPS 에서 Qwen3-0.6B 를 LoRA(r 16)로 12 스텝 학습하자 한국어 held-out 의 글자당 NLL 이 토크나이저 그대로 1.82 에서 1.25, 단어 91 개를 추가한 경우 1.63 에서 1.27 이었고, 같은 텍스트의 토큰은 1768 에서 676 으로 줄었다.

---

### llm_tokenizer: 토크나이저 어휘 확장

**설명**: 한국어나 도메인 코퍼스에서 기준 토크나이저가 여러 조각으로 쪼개는 단어를 세고, 줄어드는 토큰 수(빈도 x (조각 수 - 1))가 큰 순서로 고른다. 고른 단어를 BPE merge 로 덧붙인 토크나이저를 쓰고, held-out 행에서 글자당 토큰 수를 확장 전후로 잰다. 학습은 하지 않는다. 고른 단어는 학습 레시피의 `model.tokenizer` 가 적용한다.

**`model.tokenizer`(모든 `llm_*` 학습 레시피)**: `tokens`(단어나 용어), `tokens_file`(한 줄에 하나, `llm_tokenizer` 의 `tokens.txt`), `special_tokens`(쪼개지지 않는 제어 토큰, 예: 새 도구 형식의 표지), `chat_template`(교체할 Jinja 파일). 기준 모델이나 `model.init` 을 올릴 때 적용하고 체크포인트에 토크나이저와 template 이 함께 저장되므로, 다음 레시피와 서빙이 같은 토큰과 template 을 쓴다.
- 단어는 added token 이 아니라 BPE merge 로 넣는다. byte-level BPE 는 앞 공백을 단어와 한 토큰으로 묶는데, added token 으로 넣으면 공백이 따로 떨어져 오히려 토큰이 늘 수 있다. merge 는 기존 merge 뒤에 붙으므로 다른 텍스트는 전과 같이 나뉜다. 단어마다 문장 앞과 공백 뒤 두 형태를 넣는다.
- 새 임베딩 행은 그 토큰이 합치는 조각들의 행 평균으로 시작한다(출력층이 tie 되지 않았으면 출력층도). 어휘가 임베딩 행보다 많아지면 행을 늘린다.
- LoRA 를 쓰면 config 가 이름 붙인 토큰의 임베딩 행이 어댑터 옆에서 학습된다(peft `trainable_token_indices`). 다른 행은 그대로다.

**진입점**: `llmclick run configs/llm/tokenizer_ko.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `model`(확장할 토크나이저의 모델), 행 `{"text"}`(예: `samples/llm_pretrain_ko.jsonl`), `vocabulary.count`, `vocabulary.min_frequency` | `train/tokens.txt`(고른 단어), `train/candidates.json`(단어, 빈도, 절감 토큰), `train/checkpoint/`(확장된 토크나이저), `validation.json`(base_chars_per_token, chars_per_token, token_reduction: held-out 토큰이 줄어든 비율, words) |

**처리 흐름**: `VocabularyPipeline` 에서 `data`(`DataStage` 재사용), `train`(단어 집계, 선택, 확장 토크나이저 저장), `validate`(확장 전후 글자당 토큰) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/vocabulary/__init__.py` | package | 패키지, import 시 레시피 등록 |
| `modeling/vocabulary/vocabulary_pipeline.py` | pipeline | `VocabularyPipeline` 등록 |
| `modeling/vocabulary/vocabulary_config.py` | config | `TokenizerConfig`, `vocabulary:` 섹션, 행 검사는 `llm_pretrain` 의 것, `model.tokenizer` 와 adapter 거부 |
| `modeling/vocabulary/vocabulary_stages.py` | stage | `VocabularyStage`, `VocabularyMeasureStage` |
| `modeling/llm/models/vocabulary_extender.py` | model | 단어를 BPE merge 로 추가, 후보 집계, 글자당 토큰 |
| `modeling/llm/models/backbone_config.py` | config | `model.tokenizer`(`VocabularyConfig`) |
| `modeling/llm/models/llm_backbone.py` | model | `extend_vocabulary`, `grow_embeddings`, LoRA 가 학습할 토큰 id |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_tokenizer_vocabulary_extender.py` |
| 통합 | `tests/integ/test_llm_tokenizer.py` |

**제약과 미구현**: byte-level BPE 토크나이저(Qwen, Llama 3, GPT-2 계열)만 확장한다. 다른 종류는 거부한다. 단어는 사전 토큰화(pre-tokenize)했을 때 한 조각이어야 하고, 안에 구두점이 있으면 건너뛴다. 후보는 공백으로 나뉜 단어 단위이고, 단어 안의 하위 조각(어미, 조사)은 따로 고르지 않는다. 새 merge 끼리 겹치면 나중 단어가 끝까지 합쳐지지 않을 수 있지만, 디코딩은 항상 원문과 같다. 같은 단어를 다시 적용하면 아무것도 바뀌지 않는다. `tokens_file` 과 `chat_template` 파일의 내용이 train 지문에 들어간다. 어휘가 바뀐 모델은 `llm_on_policy_distillation`, `llm_multi_teacher_on_policy_distillation`(교사와 어휘가 같아야 함)과 `llm_merge`(텐서 shape 가 같아야 함)가 거부한다. MPS 에서 Qwen3-0.6B 와 `samples/llm_pretrain_ko.jsonl` 로 91 단어를 골랐더니 held-out 글자당 토큰이 1.40 에서 3.74 로, 토큰 수가 1412 에서 540 으로 줄었다. 학습 전 held-out 글자당 NLL 은 기준 2.02, 평균 초기화 1.97, 무작위 초기화 3.36 이었다(샘플 문장이 반복적이라 실제 코퍼스의 절감은 이보다 작다).

---

### llm_sft: 지도 미세조정

**설명**: 대화 데이터의 모든 assistant 턴에 교차 엔트로피를 걸어 LLM 을 미세조정한다. assistant 턴에 `reasoning_content` 가 있으면 thinking SFT 다: template 이 추론을 답 앞의 thinking 블록(Qwen: `<think>`)으로 쓰고 추론과 답을 함께 학습한다. 행에 `tools`(호출할 수 있는 함수의 JSON 스키마)와 assistant 턴의 `tool_calls` 가 있으면 tool calling 을 학습한다: 모델의 chat template 이 호출을 자기 형식(Qwen3 는 JSON, Qwen3.5 는 XML 형태)으로 쓰고, 호출 턴은 학습 대상이며 `tool` 턴(함수 결과)은 문맥으로만 쓴다. 하이브리드(Qwen3.5)와 일반 트랜스포머(Qwen3) 백본, 전체 미세조정, LoRA 어댑터, QLoRA(`training.adapter.quantize: nf4 | int8`), gradient checkpointing(`training.gradient_checkpointing`), 한 서버 여러 GPU 의 데이터 병렬 학습(`training.devices`)을 config 로 고른다. QLoRA 는 모든 `llm_*` 학습 레시피에 같은 키로 적용된다.

**진입점**: `llmclick run configs/llm/sft.yaml`, `llmclick run configs/llm/sft_tools.yaml`, `llmclick run configs/llm/sft_thinking.yaml`, `llmclick run configs/llm/sft_lora.yaml`, `llmclick run configs/llm/sft_qlora.yaml`, `llmclick run configs/llm/sft_transformer.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 행 `{"messages": [...], "tools"?: [...]}`(예: `samples/llm_sft.jsonl`, `samples/llm_tool_sft.jsonl`, `samples/llm_think_sft.jsonl`), 메시지 role 은 `system`, `user`, `assistant`, `tool`, assistant 턴은 `tool_calls`, `reasoning_content`(선택), `model.architecture`(`hybrid`, `transformer`), `training.adapter`(선택) | `train` 체크포인트, `validation.json`(loss, perplexity, tokens, held-out 행에 tool call 이 있으면 tool_call_exact: 앞 대화를 주고 greedy 로 쓴 호출 턴이 template 이 렌더링한 정답과 토큰까지 같은 비율, held-out 행에 추론이 있으면 reasoning_loss: thinking 블록 끝 토큰까지, answer_loss: 그 뒤) |

**처리 흐름**: `SFTPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/sft_method.py` | method | 대화 행 검증(pydantic: role, tool_calls, tool 결과의 순서), assistant 턴 교차 엔트로피, loss, perplexity, tool_call_exact 평가(`llm_instruction` 이 상속) |
| `modeling/llm/methods/llm_method.py` | method | 턴별 채점 위치, template 이 마지막 턴만 다르게 렌더링하는 턴의 분리(`encode_turns`) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_sft_sft_method.py` |
| 단위 | `tests/unit/test_llm_sft_training_loop.py` |
| 단위 | `tests/unit/test_llm_sft_training_method.py` |
| 단위 | `tests/unit/test_llm_sft_tuning_backbone.py` |
| 단위 | `tests/unit/test_llm_sft_data_parallel.py` |
| 통합 | `tests/integ/test_llm_sft.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: 대화는 assistant 턴으로 끝나야 하고 모든 메시지는 허용된 role 과 문자열 content 를 가져야 한다. `tool_calls` 는 assistant 턴에만, `tool` 턴은 호출 턴이나 다른 `tool` 턴 뒤에만 오고, 호출이 있는 행은 `tools` 가 있어야 한다(`modeling/llm/methods/sft_method.py`). Qwen3 와 Qwen3.5 의 template 은 마지막 assistant 턴에만 빈 thinking 블록을 붙이고 생성 프롬프트도 그 블록을 연다. 그래서 대화 중간 턴은 한 시퀀스 안에서는 추론 때와 다른 모양이 된다. 이런 턴은 그 턴에서 끝나는 별도 시퀀스로 한 번씩 채점한다(`encode_turns`). 이전에는 이런 턴이 채점되지 않았고 method 버전이 2 로 올라 기존 `llm_sft`, `llm_quantize` 실험은 한 번 다시 만들어진다. 대화 중간 턴을 한 시퀀스에서 채점하면 Qwen3-0.6B 가 tool call 대신 바로 답하는 쪽으로 기울었다(MPS, 8 스텝, held-out tool_call_exact 1.0 에서 0.4). 분리한 뒤에는 1.0 을 유지했고, Qwen3.5-0.8B 는 0.6 에서 1.0 으로 올랐다(`configs/llm/sft_tools.yaml`). `tool_call_exact` 는 호출 턴마다 greedy 생성을 한 번 하므로 tool 행이 많으면 validate 가 길어진다. Qwen3, Qwen3.5 template 은 마지막 사용자 질문 앞 턴의 추론을 지운다. 그런 턴은 같은 `encode_turns` 규칙으로 추론을 포함한 별도 시퀀스가 된다. Qwen3.5 는 `model.template: {enable_thinking: true}` 여야 생성 프롬프트가 thinking 블록을 연다(기본은 빈 블록으로 닫음). `reasoning_loss`, `answer_loss` 는 thinking 블록 끝 토큰(`</think>`)으로 나누므로 decision 마커가 있는 아키텍처(Qwen 계열)에서만 낸다. MPS 에서 Qwen3.5-0.8B 를 `samples/llm_think_sft.jsonl` 로 8 스텝 학습하자 reasoning_loss 1.75 에서 0.029, answer_loss 0.57 에서 0.0002 였고, greedy 생성이 thinking 블록 뒤에 답을 썼다(파일럿이라 산수는 틀리기도 했다). decision 이 아닌 레시피에 `model.head` 를 주면 거부한다(`modeling/llm/llm_config.py`). QLoRA 는 CUDA 에서만 로드하고(다른 장치는 학습 전에 거부), 저장할 때 기준 모델을 `dtype`(FP32)로 CPU 에 다시 올려 어댑터를 병합하므로 체크포인트는 일반 모델이다. 병합하는 동안 기준 모델 전체가 호스트 메모리에 올라간다(`modeling/llm/models/llm_backbone.py`). QLoRA 는 `quantize` extra(bitsandbytes)가 필요하다. 키를 비워 두면 config 지문에서 빠져 이전 LoRA 실험의 지문이 그대로다(`modeling/tuning/tuning_config.py`). gradient checkpointing 은 non-reentrant 방식이라 LoRA, QLoRA 에서도 그대로 동작하고, 같은 config 의 가중치는 켜고 끈 것이 같다. Qwen3-0.6B LoRA, 1832 토큰 배치의 MPS 측정에서 forward activation 메모리가 9645MB 에서 2011MB 로 줄었다. 모든 `llm_*` 학습 레시피와 `embedding_contrastive` 에 같은 키로 적용된다(`modeling/tuning/tuning_backbone.py`). `training.devices` 가 1보다 크면 train 단계가 장치마다 프로세스를 띄운다(CUDA 는 NCCL, CPU 는 gloo, MPS 는 거부). 각 프로세스가 배치를 `rows[rank::devices]` 로 나눠 받고, 손실에 몫의 행 수 비율을 곱한 뒤 gradient 를 평균한다. 그래서 행 평균 손실(DPO, ORPO, SimPO)은 단일 프로세스와 같은 가중치가 나오고(CPU 2 프로세스, DPO 로 확인), 토큰 평균(SFT, instruction, GRPO `loss_norm: token`)이나 배치 통계(KTO 의 KL 기준점)를 쓰는 손실은 근사다. 준비(DPO, KTO 기준값)와 파일 쓰기, 중간 평가, 진행 보고는 첫 프로세스만 하고 진행과 스텝 지표는 큐로 부모에 전달한다. 취소하면 모든 프로세스를 멈춘다. 프로세스마다 모델 전체를 올리므로 한 장에 들어가는 모델만 빨라진다. NCCL 경로와 다중 프로세스 재개는 확인하지 않았다(`modeling/tuning/data_parallel.py`).

---

### llm_simpo: 기준 모델 없는 선호 최적화(SimPO)

**설명**: chosen 답의 토큰 평균 로그 확률이 rejected 의 것보다 마진 `gamma` 이상 크도록 학습한다. 합이 아닌 평균이라 긴 답이 길이로 이기지 않고, 기준 모델 패스가 없다.

**진입점**: `llmclick run configs/llm/simpo.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| DPO 와 같은 행 `{"prompt", "chosen", "rejected"}`(예: `samples/llm_dpo.jsonl`, `data_synthetic` 의 `dpo` 조립), `method.beta`, `method.gamma` | `train` 체크포인트, `validation.json`(accuracy, margin: 토큰 평균 로그 확률 차) |

**처리 흐름**: `SimPOPipeline` 에서 `data`, `train`, `validate` 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/llm/methods/simpo_method.py` | method | SimPO 손실, 토큰 평균 마진 |
| `modeling/llm/methods/preference_method.py` | method | 선호 행 검사, 길이, 평가 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_llm_simpo_simpo_method.py` |
| 통합 | `tests/integ/test_tuning.py` |

**제약과 미구현**: 행 규칙은 `llm_dpo` 와 같다(`modeling/llm/methods/preference_method.py`). 손실에 SFT 항은 없다.

---

### run_monitor: 실행 진행도 화면

**설명**: 원격 서버에서 돌고 있는 llmclick 실행이 지금 어디까지 왔는지 브라우저로 본다. `llmclick run` 과 `POST /api/jobs` 중 무엇으로 시작했든 같은 화면에 나온다. 터미널의 진행 막대는 실행한 터미널에서만 보이고 Job API 의 진행률은 서버가 살아 있는 동안만 있으므로, 둘과 별개로 파일에 남긴다.

이 기능은 네 부분이다.

- **진행 기록**: 모든 실행이 자기 진행 상태를 실험 디렉터리에 파일로 남긴다. 화면이 없거나 서버가 꺼져 있어도 남긴다.
- **실험별 모니터링**: 서버가 그 파일을 읽어 고른 실험의 진행률, 지표, 로그를 `/monitor` 화면에 보여준다. 실행에 영향을 주지 않는다. 끝난 실험은 Category 로 묶고 Experiment ID 와 Task Type 을 보여준다.
- **분류 정보**: 실행할 때 `name`(Experiment ID 의 앞부분)과 `task_type` 을 반드시 받고, `organization`(기본 `Personal`)과 `category`(기본 없음)를 함께 받는다. 없으면 CLI 는 터미널에서 묻고, 물을 수 없거나 HTTP 요청이면 시작하지 않는다.
- **파이프라인 가시화**: 한 실험 안의 단계와, 데이터 생성에서 학습, 평가로 이어지는 실험 사이의 연결을 그래프로 보여준다.
- **실험 비교**: 레시피가 같은 실험을 기준 하나와 나란히 놓고 최종 지표의 차이, 값이 다른 설정, 겹친 학습 곡선을 보여준다.

**진입점**: 서버에서 `llmclick serve`, 로컬에서 `ssh -L 8000:localhost:8000 <서버>`, 브라우저에서 `http://localhost:8000/monitor`. 화면 정의는 [view_spec.md](view_spec.md).

**입력과 결과**

| 보고 싶은 것 | 읽는 곳 | 결과 |
|---|---|---|
| 단계별 상태와 현재 단계의 완료 수, 전체 수, 메모 | 진행 기록 | 단계 목록과 진행 막대. 전체 수를 모르는 구간(모델 로딩 등)은 막대 대신 메모와 경과 시간 |
| 단계 그래프: 무엇이 무엇을 읽는지 | 진행 기록에 함께 남기는 단계 의존 관계(`Stage.dependencies()`) | 단계 노드와 연결선. 이름의 `:` 앞부분이 같은 단계(`score:gsm8k`, `score:mmlu`)는 한 노드로 묶어 `3/9` 로 표시. 비교 평가는 단계가 50개를 넘는다 |
| 실험 그래프: 어느 데이터로 무엇을 학습하고 평가했는지 | 이미 있는 실험별 `config.yaml` 의 `output/<실험>/...` 경로 | 고른 실험의 앞(입력)과 뒤(이 실험을 읽은 실험)에 있는 실험. 실험이 아닌 파일을 읽었으면 파일 노드 |
| 남은 시간 | 진행 기록의 최근 속도 | 현재 단계의 남은 시간. 전체 실행의 남은 시간은 다음 단계의 양을 미리 알 수 없어 보여주지 않음 |
| loss 와 `eval/*` 곡선 | 이미 있는 `training.jsonl` | 스텝별 곡선. 이 파일을 쓰지 않는 레시피(`data_*`, `tts_*`, `wakeword` 등)는 곡선 없음 |
| 기준 실험과의 차이 | `manifest.json` 의 `validate`(학습) 또는 `report`(평가) 결과, `config.yaml`, `training.jsonl` | 지표마다 값과 기준 대비 차이, 값이 다른 설정, 스텝이나 진행률로 겹친 곡선. 데이터 단계의 지문이 기준과 다르면 경고 |
| GPU 사용률과 메모리 | `nvidia-smi` | GPU 마다 현재 값. 명령이 없는 장비(Mac)에서는 영역을 숨김 |
| 최근 로그 | 이미 있는 `pipeline.log` | 마지막 부분만. 성공한 HTTP 요청과 404 는 기본으로 빼고, 429 나 500 은 남김 |
| 실패 이유 | 진행 기록 | 예외 종류와 메시지. `pipeline.log` 에는 예외가 남지 않는다 |

**실행 상태**

| 상태 | 판정 |
|---|---|
| 실행 중 | 생존 신호가 최근에 갱신됨 |
| 다른 실행을 기다림 | 같은 단계를 다른 실행이 만들고 있어 잠금을 기다림 |
| 완료 | 계획한 단계가 모두 끝남 |
| 실패 | 단계가 예외로 끝남 |
| 취소됨 | Ctrl+C 또는 Job 취소로 멈춤 |
| 프로세스 종료됨 | 실행 중으로 기록됐지만 생존 신호가 25초 넘게 없고, 실행이 쥐고 있던 `progress.json.lock` 이 풀려 있음(강제 종료, 메모리 부족, 서버 재부팅) |
| 응답 없음 | 생존 신호가 60초 넘게 없지만 잠금이 남아 있거나 잠금 파일이 없어 끝났는지 확인되지 않음 |
| 정체 의심 | 살아 있지만 진행이 3분과 평소 한 단위 시간의 10배 중 긴 쪽보다 오래 멈춤. 속도를 모르거나 마지막 저장 중이면 판정하지 않음 |
| 알 수 없음 | 화면이 서버와 연결되지 않아 마지막에 받은 상태가 실행 중이던 것. 화면에서만 판정하고, 실패나 종료로 바꾸지 않음 |
| 예전 실행 | 진행 기록이 없는 예전 실험. 레시피의 마지막 단계(`select`, `validate`, `report`)의 결과가 있으면 화면에 완료로, 없으면 미완료로 표시. 미완료가 중단인지 실패인지는 기록이 없어 구분하지 않음. 시작과 종료는 `config.yaml` 과 `manifest.json` 의 파일 시각이고, 여러 번 실행했을 수 있어 걸린 시간은 보여주지 않음 |

생존 신호는 진행률과 별개로 10초마다 남긴다. Piper 학습이나 벤치마크처럼 오래 진행률을 보내지 않는 구간을 죽은 것으로 잘못 표시하지 않기 위해서다. 화면에는 마지막 진행 시각도 함께 보여 살아 있지만 멈춘 실행을 알아볼 수 있게 한다.

**지켜야 할 조건**

- 진행 기록에 실패해도(디스크 부족 등) 학습은 계속된다. 경고 로그만 남긴다.
- 기록은 초당 한 번 이하로, 학습과 다른 스레드에서 쓴다. 스텝이 빠른 학습을 늦추지 않는다.
- 진행 기록은 실험 지문에 들어가지 않는다. 기존 실험 키와 캐시가 그대로 유효하다.
- 같은 실험을 다시 실행하면 그 실험의 기록을 새 실행의 것으로 바꾼다. 잠금을 기다리는 두 번째 실행이 앞선 실행의 진행률을 덮어쓰면 안 된다.
- 남은 시간은 시작 이후 평균이 아니라 최근 속도로 계산한다. 첫 스텝의 커널 컴파일과 중간부터 재개한 실행이 평균을 왜곡한다.
- 화면에 나오는 값은 모두 텍스트로만 넣는다. 로그와 메모에는 모델 출력이 섞일 수 있다.
- 조회 API 는 기존 `API_TOKEN` 과 `API_PATHS` 규칙을 따른다.

**범위 밖**

- 실행, 취소, 재시도 버튼.
- 아직 시작하지 않은 실험과 실험 사이의 순서. 쉘 스크립트나 에이전트가 정하는 순서는 llmclick 이 알지 못한다.
- 여러 서버를 한 화면에 모으기, 알림.
- 레시피가 다른 실험의 비교, 같은 항목끼리 짝지은 비교. 뒤의 것은 `evaluation_compare` 가 맡는다.
- 이 기능이 들어가기 전에 시작한 실행의 진행률과 단계 연결선. 완료한 단계와 실험 그래프는 기존 `manifest.json` 과 `config.yaml` 로 보여준다.
- 화면에서 파이프라인을 만들거나 고치기. 그래프는 보기 전용이고 정본은 YAML config 다.

**처리 흐름**

쓰는 쪽(실행 프로세스)과 읽는 쪽(서버)은 파일로만 만난다. 서로를 import 하거나 호출하지 않는다.

```
llmclick run  --+
                +-- Pipeline.run -- RunRecorder --+-- 기존 보고(터미널 막대, Job 상태)
POST /api/jobs -+                                 +-- output/<실험>/progress.json
                    training_loop ------------------- output/_stages/train-<지문>/training.jsonl
                    Experiment.logging -------------- output/<실험>/pipeline.log
                                                              |
/monitor (정적 파일) -- /api/runs, /api/system/gpus -- RunStore (읽기만)
```

- **쓰기**: `Pipeline` 이 받은 `Progress` 를 `RunRecorder` 로 감싼다. 단계 코드는 지금처럼 `self.progress.update` 만 부른다. `update` 는 메모리의 값만 바꾸고, 기록 스레드가 1초마다 바뀐 것이 있으면, 없어도 10초마다 파일을 원자적으로 교체한다. 시작과 끝은 바로 쓴다. 다중 GPU 학습은 첫 프로세스의 진행률이 부모로 모이므로 따로 할 일이 없다.
- **같은 실험의 중복 실행**: 실행이 `progress.json.lock` 을 기다리지 않고 잡아 본다. 못 잡은 실행은 평소대로 돌되 기록하지 않으므로 앞선 실행의 진행률이 남는다. 프로세스가 죽으면 운영체제가 잠금을 푼다.
- **읽기**: `RunStore` 가 기록을 읽어 상태, 남은 시간, 그래프의 열 위치까지 계산한다. 화면은 받은 값을 그리기만 한다. 시각 비교를 서버에서만 하므로 브라우저 시계가 달라도 맞는다.
- **실험 연결**: `config.yaml` 의 문자열 중 `/` 가 있고 300자 이하인 것만 경로 후보로 본다(판정 문장 같은 긴 프롬프트가 섞여 있음). `output/<실험>/select` 는 `_stages` 로 가는 심볼릭 링크라서, 링크를 풀지 않은 경로로 실험 이름을 찾는다. 존재하지 않는 경로는 버린다. 결과는 파일의 수정 시각을 키로 메모리에 둔다.

**진행 기록 형식**: `output/<실험>/progress.json`. 시각은 UTC ISO 8601.

| 필드 | 값 |
|---|---|
| `experiment`, `recipe` | 실험 키, 레시피 |
| `started_at`, `heartbeat_at`, `progressed_at`, `ended_at` | 시작, 마지막 생존 신호, 마지막 진행, 끝(실행 중이면 null) |
| `outcome` | `running`, `waiting`, `done`, `failed`, `cancelled` |
| `error` | 실패했을 때 예외 종류와 메시지, 2,000자까지 |
| `stages` | 순서대로 `{name, reads, status, directory, started_at, ended_at}`. `reads` 는 이 단계가 읽는 단계, `directory` 는 단계가 시작된 뒤에 채움 |
| `current`, `done`, `total`, `note` | 실행 중인 단계와 그 안의 진행 |
| `rate` | 최근 기록 60개(최대 약 1분, 스텝이 느리면 더 긴 구간)에서 잰 초당 처리량. 단계가 바뀌거나 `done` 이 줄면 다시 재고, `total` 마다 따로 재서 학습 중간의 평가가 학습 속도를 지우지 않음 |

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `core/run_record.py` | schema | `RunRecord`, `StageRecord`: 쓰는 쪽과 읽는 쪽이 공유하는 `progress.json` 의 형식 |
| `core/run_recorder.py` | service | `RunRecorder(Progress)`: 받은 보고를 원래 보고 대상에 넘기고 기록 스레드로 `progress.json` 을 씀 |
| `core/progress_reporter.py` | service | `begin` 이 단계 이름과 읽는 단계를, `stage_started` 가 단계 디렉터리를, `end` 가 예외를 받음 |
| `core/pipeline_runner.py` | service | 진행 보고를 `RunRecorder` 로 감싸고 위 세 값을 넘김 |
| `core/file_store.py` | common | 기다리지 않고 잠금을 시도하는 `try_locked` |
| `core/config/experiment_store.py` | common | 파일 이름 상수 `PROGRESS`, `TRAINING_LOG` |
| `modeling/tuning/training_loop.py` | service | `training.jsonl` 이름을 위 상수로 |
| `core/api/run_store.py` | service | `RunStore`: 실행 목록, 상태와 남은 시간 판정, 지표와 로그를 끝에서부터 읽기 |
| `core/api/experiment_graph.py` | service | `ExperimentGraph`: `config.yaml` 의 경로로 실험이 읽은 것과 읽힌 곳을 찾음 |
| `core/api/experiment_groups.py` | service | `groups`: 분류 정보가 없는 예전 실험의 묶음 추정. 서로 읽고 읽힌 실험을 한 묶음으로, 혼자 남은 실험은 이름의 앞부분으로 묶음 |
| `core/api/stage_graph.py` | service | `stage_graph`: 단계 노드의 열 위치와 같은 종류(`score:*`) 묶기 |
| `core/api/stage_description.py` | service | `stage_description`: 레시피와 단계 이름으로 그 단계가 하는 일 한 문장 |
| `core/api/gpu_reader.py` | client | `GpuReader`: `nvidia-smi` 호출(5초 타임아웃, 5초 동안 결과 재사용) |
| `core/api/run_comparison.py` | service | `RunComparison`: 실험들의 최종 지표와 기준 대비 차이, 다른 설정, 데이터가 같은지 |
| `core/score_verdict.py` | common | `verdict`: 차이가 95% 구간을 넘는지. `evaluation_compare` 와 같은 규칙 |
| `core/api/api_schema.py` | schema | `RunSummary`, `ListedRun`, `RunDetail`, `Graph`, `RunMetrics`, `RunLog`, `Comparison`, `GpuStatus` |
| `core/api/routers/run_channel.py` | api | `/api/runs` 조회 네 개, `/api/comparison` |
| `core/api/routers/system_channel.py` | api | `/api/system/gpus` |
| `core/api/routers/__init__.py` | api | `run_channel_router`, `comparison_router` 추가 |
| `core/api/api_app.py` | api | 라우터 등록, `/monitor` 에 정적 파일 연결 |
| `core/api/monitor/index.html`, `core/api/monitor/monitor.css` | view | 화면 뼈대와 모양 |
| `core/api/monitor/monitor.js` | view | 주기적 조회, 실행 목록, 카드, 로그 |
| `core/api/monitor/pipeline_graph.js` | view | 실험 그래프와 단계 그래프를 같은 함수로 그림. 노드는 HTML, 연결선은 SVG |
| `core/api/monitor/metric_chart.js` | view | 지표 하나의 카드. 기록한 값과 이동 평균을 겹친 SVG 곡선, 여러 실험을 겹친 곡선 |
| `core/api/monitor/comparison_view.js` | view | 비교 화면: 실험 고르기, 지표 표, 다른 설정 표, 겹친 곡선 |
| `core/api/monitor/page_text.js` | view | 화면의 부분들이 함께 쓰는 요소 만들기와 시각 표기 |
| `core/api/monitor/icon_set.js` | view | 아이콘과, 레시피 이름으로 고르는 종류(데이터, 학습, 평가, 내보내기) |

화면은 빌드 과정과 외부 라이브러리 없이 브라우저의 ES 모듈과 SVG 로 만든다. 화면이 하나이고 그래프가 작아서 React 와 그래프 라이브러리가 필요 없고, 원격 서버에 Node 를 설치하지 않아도 되며, 인터넷이 막힌 서버에서도 열린다. 새 Python 의존성도 없다.

**테스트**

| 종류 | 파일 | 보장하는 것 |
|---|---|---|
| 단위 | `tests/unit/test_run_monitor_run_recorder.py` | 원래 보고로 전달, 초당 처리량, 쓰기 실패에도 실행 계속, 중복 실행이 덮어쓰지 않음 |
| 단위 | `tests/unit/test_run_monitor_run_store.py` | 상태 판정(프로세스 종료됨, 응답 없음, 정체 의심, 예전 실행 포함), 예전 실행의 완료 여부, 이어 읽기, 쓰는 중인 마지막 줄 제외, HTTP 요청 로그 제외 |
| 단위 | `tests/unit/test_run_monitor_experiment_graph.py` | 심볼릭 링크 경로와 긴 프롬프트, 파일, 읽을 수 없는 config |
| 단위 | `tests/unit/test_run_monitor_experiment_groups.py` | 읽는 관계로 묶기와 묶음의 이름, 이름의 앞부분으로 묶기 |
| 단위 | `tests/unit/test_run_monitor_stage_description.py` | 모든 레시피의 모든 단계에 설명이 있는지, 이름이 같아도 하는 일이 다르면 설명도 다른지 |
| 단위 | `tests/unit/test_run_monitor_stage_graph.py` | 열 위치, 단계 묶기와 묶음의 상태 |
| 단위 | `tests/unit/test_run_monitor_run_comparison.py` | 차이와 판정, 표준오차가 없을 때, 다른 설정만, 데이터가 다름, 다른 레시피 거부 |
| 단위 | `tests/unit/test_run_monitor_gpu_reader.py` | `nvidia-smi` 없음, 타임아웃, `[N/A]` 값(명령은 mock) |
| 통합 | `tests/integ/test_run_monitor.py` | 작은 파이프라인 실행을 `/api/runs` 로 조회, 실패와 취소, 두 학습의 비교, 401 과 경로 이탈, `/monitor` 응답 |

화면 스크립트는 자동 테스트가 없다. 계산을 서버에 두어 Python 테스트로 검증하고, 화면은 고칠 때 브라우저로 확인한다.

**제약과 미구현**:
- `kill` 로 받은 SIGTERM 은 Python 이 정리 없이 끝나므로 취소가 아니라 25초 뒤 프로세스 종료됨으로 보인다.
- Job API 에서 워커를 기다리는 Job 은 아직 시작하지 않은 실행이라 나오지 않는다.
- 실험 그래프는 경로로만 연결을 안다. 실험의 결과를 손으로 옮기거나 고친 파일(`output/gateway_review/reviewed.jsonl` 등)을 읽으면 그 파일에서 연결이 끊긴다.
- 유의한 차이인지는 표준오차가 있는 지표(벤치마크 평가)만 판정한다. 학습의 검증 결과에는 표준오차가 없어 차이만 보여준다. 어느 방향이 좋은지는 지표마다 달라 표시하지 않는다.
- 분류 정보는 실험 키와 지문에 들어가지 않는다. Category 를 바꿔 다시 실행해도 만든 단계를 재사용하고, 적지 않고 다시 실행하면 앞서 적은 값이 남는다.
- 평가 레시피가 예전 실험의 `config.yaml` 을 다시 읽으므로, `task_type` 은 스키마가 아니라 실행을 받는 입구(CLI, HTTP)에서 필수로 검사한다(`BaseConfig.require_labels`).
- 분류 정보가 없는 예전 실험의 묶음은 읽는 관계와 이름으로 정한다. 관계없는 두 작업이 같은 데이터를 읽거나 한 비교 평가에 들어가면 한 묶음이 된다.
- 비교할 실험은 목록에 나오는 200개 안에서 고른다. 표의 이름이 다르면(지표 이름을 바꾼 버전 등) 다른 지표로 본다.
- 첫 버전은 서버를 실행한 디렉터리의 `output/` 만 본다. config 의 `output_dir` 을 다른 곳으로 바꾼 실행은 나오지 않는다.

---

### tts_piper: Piper 음성 미세조정

**설명**: 녹음과 텍스트로 Piper(VITS) 음성을 시작 가중치에서 미세조정해 음성 파일로 내보내고, 검증 텍스트를 읽혀 Whisper WER, 길이 비, UTMOS, DNSMOS, 화자 유사도로 청취 검증한다. `validation.phrases` 의 고정 응답은 잡음 제거 필터를 건 버전과 원본 중 잘 들리는 쪽을 `phrases/` 에 남긴다.

**진입점**: `llmclick run configs/tts/piper_jarvis.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `audio`, `text` 행 소스, 시작 가중치(`init`, Hub 파일은 커밋 `revision`), `quality`(`medium`, `high`), `training`, `validation.phrases` | `train` 의 음성 체크포인트, `validation.json`(wer, reference_wer, duration_ratio, utmos, dnsmos, speaker_similarity, phrase_wer), `phrases/`, `phrases.json` |

**처리 흐름**: `PiperPipeline` 에서 `data`(`VoiceDataStage`), `train`(`FitStage`), `validate`(`PiperListenStage`) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/tts/piper_process.py` | program | `PIPER_PYTHON` 프로세스로 Piper speak, fit, export 실행(`data_speech` 도 speak 사용) |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_tts_piper_audio_file.py` |
| 단위 | `tests/unit/test_tts_piper_piper_process.py` |
| 단위 | `tests/unit/test_tts_piper_quality_rater.py` |
| 통합 | `tests/integ/test_tts_piper.py` |

**제약과 미구현**:
- Hub 파일은 `file` 과 40자 커밋 `revision` 이 필요하다. `training.args` 로 레시피가 정하는 키를 덮어쓸 수 없다. `validation.phrases` 이름은 영문자, 숫자, `_`, `-` 만 쓴다(`modeling/tts/tts_config.py`).
- `# idempotent:` Piper 가 cudnn.deterministic 을 꺼 GPU 실행은 비트 단위로 같지 않다. 중단된 실행은 마지막 epoch 스냅샷에서 이어간다(`modeling/tts/tts_stages.py`).
- `# idempotent:` Piper speak 는 시드 없는 노이즈라 같은 텍스트도 매번 다른 파일이 된다(`modeling/tts/piper_process.py`).
- `# ponytail:` 취소된 API Job 은 fit 이 끝나야 멈춘다(`modeling/tts/tts_stages.py`).
- `# ponytail:` Piper 의 export_onnx 를 torch 의 이전 ONNX exporter(`dynamo=False`)로 실행한다. Piper 가 이 옵션을 스스로 정하면 감싼 코드를 지운다(`modeling/tts/piper_process.py`).
- `# ponytail:` 오디오 지문을 매 실행 디렉터리에서 다시 계산한다. 느려지면 해시 manifest 로 바꾼다(`modeling/tts/tts_stages.py`).
- `# ponytail:` WER 에 숫자, 약어 정규화가 없고 Whisper 는 앞 30초만 듣는다(`modeling/tts/asr_listener.py`).

---

### tts_qwen: Qwen3-TTS 음성 복제

**설명**: 학습 없이 Qwen3-TTS 가 녹음 하나와 그 텍스트로 음성을 복제한다. 설정한 길이 안에서 UTMOS 가 가장 자연스럽다고 매긴 학습 클립을 참조로 고르고, `tts_piper` 와 같은 청취 검증을 한다.

**진입점**: `llmclick run configs/tts/qwen_jarvis.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| `audio`, `text` 행 소스, `model.revision`(40자 커밋), `reference`(`min_seconds`, `max_seconds`), `validation.phrases` | `train` 의 복제 설정과 참조 클립, `validation.json`(tts_piper 와 같은 지표), `phrases/`, `phrases.json` |

**처리 흐름**: `QwenPipeline` 에서 `data`(`VoiceDataStage`), `train`(`CloneStage`), `validate`(`QwenListenStage`) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/tts/qwen_process.py` | program | `QWEN_PYTHON` 프로세스로 `environment/qwen/speak.py` 실행, 배치당 모델 1회 로드 |
| `environment/qwen/speak.py` | program | stdin JSON 요청으로 복제 음성 wav 생성 |
| `environment/qwen/pyproject.toml` | env | Qwen3-TTS 실행 환경 의존성 |
| `environment/qwen/uv.lock` | env | 위 환경 잠금 파일 |
| `environment/qwen/setup.sh` | env | `QWEN_PYTHON` 환경 구성 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | 없음: 이 기능의 모듈 검사는 통합 테스트 파일이 함께 한다 |
| 통합 | `tests/integ/test_tts_qwen.py` |

**제약과 미구현**:
- `model.revision` 은 40자 커밋이어야 하고 `reference.min_seconds` 는 `max_seconds` 보다 작아야 한다(`modeling/tts/tts_config.py`).
- `QWEN_PYTHON` 기본 환경은 MLX 기반 Qwen3-TTS 로 Apple silicon 용이다(`core/settings.py`).
- `# ponytail:` 오디오 지문을 매 실행 다시 계산한다(`modeling/tts/tts_stages.py`). WER 정규화 없음, Whisper 30초 제한(`modeling/tts/asr_listener.py`).

---

### wakeword: 웨이크워드 검출기 학습

**설명**: 문구 녹음과 그 밖의 녹음을 잡음 섞인 창으로 잘라 openWakeWord 의 고정 특징으로 바꾸고, 작은 DNN 검출기를 학습해 ONNX 로 내보낸 뒤, 잡음 속 보류 녹음 스트림과 "문구 뒤 명령" 시나리오로 검증한다. 창의 무작위성은 시드와 녹음에서 나와 재실행해도 같은 파일이 된다.

**진입점**: `llmclick run configs/wakeword/jarvis.yaml`, `POST /api/jobs`.

**입력과 결과**

| 입력 | 결과 |
|---|---|
| 문구(positive)와 그 밖(negative) 녹음 소스, 배경 잡음, `augment`(`rounds`, `snr`, `gain`), 검출기 학습 설정 | `features` 의 임베딩, `train` 의 `<slug>.onnx` 와 두 특징 모델 번들, `validation.json`(recall, false_accepts, scenario) |

**처리 흐름**: `WakewordPipeline` 에서 `data`(`ClipsStage`), `features`(`WindowsStage`), `train`(`FitDetectorStage`), `validate`(`StreamTestStage`) 순.

**구현 파일**

| 파일 | 층 | 역할 |
|---|---|---|
| `modeling/wakeword/__init__.py` | package | 웨이크워드 패밀리 |
| `modeling/wakeword/wakeword_pipeline.py` | pipeline | `WakewordPipeline` 등록 |
| `modeling/wakeword/wakeword_config.py` | config | `WakewordConfig`: 문구, 녹음, 증강, 검출기, 스트리밍 테스트 |
| `modeling/wakeword/wakeword_stages.py` | stage | `data`, `features`, `train`, `validate` 스테이지와 스트림 판정(`evaluation_wakeword` 도 재사용) |
| `modeling/wakeword/feature_embedder.py` | model | openWakeWord 고정 전처리: 16kHz 오디오를 80ms 마다 96차원 임베딩으로 |
| `modeling/wakeword/wakeword_detector.py` | model | DNN 검출기 학습과 ONNX 내보내기 |

**테스트**

| 종류 | 파일 |
|---|---|
| 단위 | `tests/unit/test_wakeword_wakeword_detector.py` |
| 통합 | `tests/integ/test_wakeword.py` |

**제약과 미구현**:
- `augment.snr`, `augment.gain` 은 `[low, high]` 범위여야 한다(`modeling/wakeword/wakeword_config.py`).
- `# ponytail:` ONNX 내보내기에 torch 2.9 부터 deprecated 인 TorchScript exporter 를 쓴다. torch 가 지우면 `dynamo=True` 로 옮긴다(`modeling/wakeword/wakeword_detector.py`).
- `# ponytail:` 배경 파일 전부를 16kHz 로 메모리에 올린다. 잡음셋이 GB 단위가 되면 디스크에서 스트리밍한다(`modeling/wakeword/wakeword_stages.py`).

---

## 공통 모듈

여러 기능이 함께 쓰는 파일.

| 파일 | 역할 | 쓰는 기능 |
|---|---|---|
| `core/__init__.py` | 프레임워크 패키지 | 전체 |
| `core/cli_app.py` | `llmclick run`, `validate`, `recipes`, `serve` | 전체 |
| `core/config/experiment_store.py` | 지문으로 이름 붙인 공유 스테이지 디렉터리와 실험 디렉터리 | 전체 |
| `core/run_questions.py` | `llmclick run` 이 터미널에서 config 에 없는 이름과 분류 정보를 물음 | 전체 |
| `core/config/config_schema.py` | 모든 레시피가 공유하는 config 키(`BaseConfig`)와 분류 정보(`Labels`), 나중에 더한 키는 기본값이면 지문에서 빼는 `added_keys` | 전체 |
| `core/logger.py` | structlog 로깅, `LOG_FORMAT` 에 따라 콘솔 또는 JSON | 전체 |
| `core/pipeline_runner.py` | 스테이지를 순서대로 실행하고 이미 만든 것은 건너뛰는 러너, `@recipe` 등록 | 전체 |
| `core/progress_reporter.py` | 진행률 보고(터미널 바, Job 상태), 취소. 파일 기록은 `run_monitor` 의 `core/run_recorder.py` | 전체 |
| `core/recipe_registry.py` | 이름 레지스트리, `RECIPES`, `catalogue()` | 전체 |
| `core/settings.py` | 환경 변수와 `LLMCLICK_ENV` 파일 설정(`PIPER_PYTHON`, `LLAMA_CPP_DIR` 등) | 전체 |
| `core/stage_base.py` | 입력으로 지문을 매기고 두 번 실행해도 안전한 스테이지 단위 | 전체 |
| `core/device_selector.py` | cuda, mps, cpu 순 장치 선택 | 전체 |
| `core/file_store.py` | 내용 해시, 원자적 쓰기, JSON, 잠금 | 전체 |
| `data/__init__.py` | data 채널 패키지, import 시 레시피와 `judge` 보상 등록 | `data_speech`, `data_synthetic`, `llm_grpo` |
| `data/data_pipeline.py` | `SyntheticData`, `SpeechData` 레시피 | `data_speech`, `data_synthetic` |
| `data/data_config.py` | 교사, 시드, 스테이지별 config(`SyntheticConfig`, `SeedConfig`) | `data_speech`, `data_synthetic` |
| `data/seeds_stage.py` | `seeds` 스테이지: 시드마다 안정적인 id 를 가진 행 | `data_speech`, `data_synthetic` |
| `data/prompts_stage.py` | `prompts` 스테이지와 생성기 레지스트리 `GENERATORS` | `data_speech`, `data_synthetic` |
| `data/teacher_client.py` | 교사 모델 6종(`TEACHERS`: anthropic, claude_cli, codex_cli, local, ollama, openai), 토큰과 비용 보고 | `data_speech`, `data_synthetic`, `gateway_routing`, `llm_grpo`(`judge`) |
| `data/row_store.py` | 자연 키와 원자적 행 파일 | `data_speech`, `data_synthetic` |
| `evaluation/__init__.py` | evaluation 채널 패키지, import 시 레시피 등록 | `evaluation_*` 전체 |
| `evaluation/evaluation_pipeline.py` | 평가 레시피 6종과 리포트 트래커 전송 | `evaluation_*` 전체 |
| `evaluation/evaluation_config.py` | 평가 대상 모델(`SourceModel`), 행, 측정 설정 | `evaluation_*` 전체 |
| `evaluation/source_model.py` | 실험 config 재구성과 체크포인트 위치, 또는 Hub 모델 로드 | `evaluation_benchmark`, `evaluation_compare`, `evaluation_custom`, `evaluation_decision`, `evaluation_embedding` |
| `evaluation/contamination_check.py` | 학습 행과 평가 항목의 정확 일치, n-gram 근사 중복 측정 | `data_synthetic`, `evaluation_benchmark`, `evaluation_compare`, `evaluation_custom`, `evaluation_decision` |
| `modeling/__init__.py` | modeling 채널 패키지, import 시 레시피 등록 | `asr_cohere`, `llm_*`, `embedding_contrastive`, `tts_*`, `wakeword` |
| `modeling/modeling_pipeline.py` | 학습하면 반드시 검증하는 `ModelingPipeline` | `llm_*`, `embedding_contrastive`, `tts_*`, `wakeword` |
| `modeling/modeling_stages.py` | `TrainStage`, 통과해야 체크포인트 링크를 남기는 `ValidateStage` | `llm_*`, `embedding_contrastive`, `tts_*`, `wakeword` |
| `modeling/modeling_config.py` | 트래커와 검증 범위 config, 소스 키 | `llm_*`, `embedding_contrastive`, `tts_*`, `wakeword`, `data_*`, `evaluation_*` |
| `modeling/metric_tracker.py` | wandb 로 학습 지표와 평가 리포트 전송 | `llm_*`, `embedding_contrastive`, `tts_*`, `wakeword`, `evaluation_*` |
| `modeling/tuning/__init__.py` | 프로세스 내 미세조정 패키지 | `llm_*`, `embedding_contrastive` |
| `modeling/tuning/tuning_pipeline.py` | `TuningPipeline`: `data`, `train`, `validate` | `llm_*`, `embedding_contrastive` |
| `modeling/tuning/tuning_stages.py` | `DataStage`, `TuneStage`, `MeasureStage`, 한 프로세스나 여러 프로세스에서 같은 학습 본문 `tune` | `asr_cohere`, `llm_*`, `embedding_contrastive` |
| `modeling/tuning/training_loop.py` | 결정적 배치, 누적, 워밍업 후 선형 감쇠, 재개 스냅샷, 프로세스별 배치 몫과 gradient 평균 | `llm_*`, `embedding_contrastive` |
| `modeling/tuning/data_parallel.py` | `training.devices` 프로세스 실행, 장치 배정, gradient 평균, 첫 프로세스의 진행 전달 | `llm_*`, `embedding_contrastive` |
| `modeling/tuning/training_method.py` | 학습 방법 기반: 행 검사, 손실, 평가 | `llm_*`, `embedding_contrastive`, `evaluation_custom`, `evaluation_decision` |
| `modeling/tuning/tuning_backbone.py` | 모델 카탈로그 기반: 로드, 저장, 학습 가중치 | `llm_*`, `embedding_contrastive`, `evaluation_*`(wakeword 제외) |
| `modeling/tuning/tuning_config.py` | 백본, 행, 최적화 설정(`gradient_checkpointing` 포함), LoRA 어댑터와 QLoRA `quantize` 키, 지문에 들어가는 추가 로컬 모델(`local_models`) | `llm_*`, `embedding_contrastive`, `tts_*` |
| `modeling/tuning/row_sources.py` | 행 소스 레지스트리(`delimited`, `huggingface`, `local_jsonl`; `jevbench` 는 `evaluation/decision_evaluation.py`, `decision_requests` 는 `data/request_source.py` 가 등록) | 전체 레시피 |
| `modeling/llm/__init__.py` | LLM 패밀리 패키지 | `llm_*` |
| `modeling/llm/llm_pipeline.py` | LLM 학습 레시피 9종 등록 | `llm_*` |
| `modeling/llm/llm_config.py` | 레시피별 config 와 head 검사 | `llm_*` |
| `modeling/llm/methods/__init__.py` | LLM 학습 방법 패키지 | `llm_*` |
| `modeling/llm/methods/llm_method.py` | 대화를 토큰 id 와 채점 위치로, 샘플링한 완성문의 채점 표시와 토큰별 로그 확률 | `llm_sft`, `llm_instruction`, `llm_dpo`, `llm_orpo`, `llm_simpo`, `llm_grpo`, `llm_on_policy_distillation`, `llm_multi_teacher_on_policy_distillation`, `llm_decision_*`, `llm_quantize` |
| `modeling/llm/models/__init__.py` | `LLM_BACKBONES` 카탈로그 | `llm_*`, `evaluation_*` |
| `modeling/llm/models/llm_backbone.py` | LLM 백본 기반: 채팅 렌더링, 로짓, 생성, `model.tokenizer` 적용(어휘 확장, 임베딩 행 추가, template 교체), QLoRA 4/8bit 로드와 병합 저장, 양자화된 체크포인트 로드, 보상 모델(sequence classifier) 로드, 파일을 읽는 도구용 로컬 스냅숏(`local_snapshot`) | `llm_*`, `data_synthetic`, `evaluation_benchmark`, `evaluation_decision` |
| `modeling/llm/models/backbone_config.py` | LLM `model:` 섹션 | `llm_*`, `evaluation_*` |
| `modeling/llm/models/hybrid_backbone.py` | 하이브리드 디코더(Qwen3.5-0.8B, 2B) | `llm_*` |
| `modeling/llm/models/transformer_backbone.py` | 일반 디코더 트랜스포머(Qwen3-0.6B, 1.7B) | `llm_*` |
| `modeling/llm/methods/decision/__init__.py` | decision 방법 패키지 | `llm_decision_sft`, `llm_decision_cispo`, `llm_decision_export` |
| `modeling/llm/methods/decision/decision_method.py` | Jev 행 형식, 헤드 손실, 보정 지표(ECE), 온도 맞춤 | `llm_decision_sft`, `llm_decision_cispo`, `llm_decision_export`, `evaluation_decision` |
| `modeling/llm/models/heads/__init__.py` | `HEADS` 레지스트리 | `llm_decision_sft`, `llm_decision_cispo`, `llm_decision_export` |
| `modeling/llm/models/heads/decision_head.py` | 선택지마다 점수를 내는 decision 헤드 기반 | `llm_decision_sft`, `llm_decision_cispo`, `llm_decision_export` |
| `modeling/llm/models/heads/pointer_head.py` | pointer 헤드(Jeeves) | `llm_decision_sft`, `llm_decision_cispo` |
| `modeling/llm/models/heads/readout_head.py` | readout 헤드(Jev, jeff) | `llm_decision_sft`, `llm_decision_cispo`, `llm_decision_export` |
| `modeling/tts/__init__.py` | TTS 패밀리 패키지 | `tts_piper`, `tts_qwen` |
| `modeling/tts/tts_pipeline.py` | `PiperPipeline`, `QwenPipeline` 등록 | `tts_piper`, `tts_qwen` |
| `modeling/tts/tts_config.py` | `PiperConfig`, `QwenConfig`, ASR, Hub 파일 설정 | `tts_piper`, `tts_qwen`, `data_speech` |
| `modeling/tts/tts_stages.py` | `VoiceDataStage`, `FitStage`, `CloneStage`, `ListenStage` 와 하위 2종 | `tts_piper`, `tts_qwen` |
| `modeling/tts/quality_rater.py` | UTMOS, DNSMOS P.835, 화자 유사도 | `tts_piper`, `tts_qwen` |
| `modeling/tts/asr_listener.py` | Whisper 받아쓰기, WER, 편집 거리 | `asr_cohere`, `tts_piper`, `tts_qwen`, `data_speech`, `wakeword` |
| `modeling/tts/audio_file.py` | WAV 위치, 샘플, 리샘플링, 음성 검사 측정 | `asr_cohere`, `tts_piper`, `tts_qwen`, `data_speech`, `wakeword`, `evaluation_wakeword` |
| `environment/piper/pyproject.toml` | Piper 실행 환경 의존성 | `tts_piper`, `data_speech` |
| `environment/piper/uv.lock` | Piper 환경 잠금 파일 | `tts_piper`, `data_speech` |
| `environment/piper/setup.sh` | `PIPER_PYTHON` 환경 구성 | `tts_piper`, `data_speech` |
| `environment/Dockerfile` | 서비스 이미지 빌드, `EXTRAS` 빌드 인자로 선택 의존성 그룹 설치(`quantize` 면 llama.cpp 변환기도) | 전체 |
| `compose.yaml` | 커밋 태그 이미지로 서비스 실행, `/health` 헬스체크, 포트는 loopback 만 | 전체 |
| `compose.gpu.yaml` | NVIDIA GPU 를 서비스에 붙이고 `quantize` extra 로 빌드하는 compose 덧붙임 파일 | 전체, QLoRA, `llm_quantize` |
| `environment/.env.sample` | 환경 변수 예시 | 전체 |
| `website/scripts/sync.py` | 문서 사이트 생성: `website/intros/` 의 글, README 의 절, 코드에서 뽑은 레퍼런스, `website/data/*.yaml` 의 점수로 그린 다각형 차트 | 전체 |

공통 모듈의 테스트: 단위 `tests/unit/test_framework_file_store.py`, `tests/unit/test_framework_logger.py`, `tests/unit/test_framework_recipe_registry.py`, `tests/unit/test_framework_settings.py`, `tests/unit/test_framework_config_schema.py`, `tests/unit/test_framework_run_questions.py`, `tests/unit/test_framework_modeling_stages.py`, `tests/unit/test_framework_website_pages.py`(모든 레시피에 문서 페이지가 있는지, 메뉴와 페이지 목록이 같은지), 통합 `tests/integ/test_framework.py`. 테스트 보조: `tests/conftest.py`(외부 접속 차단, `CORPUS` 에 고정한 샘플 파일로 만든 작은 무작위 LM, 공유 fixture), `tests/recipe_inputs.py`(레시피별 config 와 입력 행), `tests/recipe_fakes.py`(가짜 wandb, lm-evaluation-harness), `tests/speech_fakes.py`(가짜 Piper, Whisper, openWakeWord 전처리).
