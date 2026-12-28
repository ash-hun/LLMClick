# LLMClick API 명세

| 항목 | 값 |
|---|---|
| Last Updated | 2026-12-28 |
| Base URL | `http://localhost:8000` |
| 데이터 포맷 | JSON (UTF-8) |
| 인증 | `API_TOKEN` 이 설정되면 `/api/*` 전부 `Authorization: Bearer <token>`, 비어 있으면 없음 |

> `Last Updated`는 **문서 내용이 실제로 바뀐 날**만 적는다. 코드가 그대로인 채로 문서를
> 다시 생성했다면 이 값도 그대로다. 시각은 적지 않는다.

---

## 목차

1. [개요](#개요)
2. [공통 규약](#공통-규약)
3. [세부 API 명세](#세부-api-명세)
   - [POST /api/config/load](#post-apiconfigload)
   - [POST /api/config/validate](#post-apiconfigvalidate)
   - [GET /api/jobs](#get-apijobs)
   - [POST /api/jobs](#post-apijobs)
   - [GET /api/jobs/{job_id}](#get-apijobsjob_id)
   - [DELETE /api/jobs/{job_id}](#delete-apijobsjob_id)
   - [GET /api/runs](#get-apiruns)
   - [GET /api/runs/{experiment}](#get-apirunsexperiment)
   - [GET /api/runs/{experiment}/log](#get-apirunsexperimentlog)
   - [GET /api/runs/{experiment}/metrics](#get-apirunsexperimentmetrics)
   - [GET /api/comparison](#get-apicomparison)
   - [GET /api/evaluations](#get-apievaluations)
   - [GET /api/evaluations/{experiment}](#get-apievaluationsexperiment)
   - [GET /api/system/gpus](#get-apisystemgpus)
   - [GET /api/system/recipes](#get-apisystemrecipes)
   - [GET /health](#get-health)
4. [데이터 모델](#데이터-모델)

---

## 개요

YAML 설정 하나를 커스텀 모델 하나로 실행하는 서버. config 의 `pipeline.recipe` 가 레시피(서브모델)를 고르고,
`pipeline.stages` 가 수행 단계를 고른다. 정본은 `output/_stages/<stage>-<fingerprint>/` 의 스테이지 산출물과
`output/<name>-<hash>/manifest.json` 이며, API 는 파이프라인(`core/pipeline_runner.py`)을 백그라운드 워커(`JOB_WORKERS`, 기본 1)로 실행하고
상태와 진행률을 돌려준다. 라우터: `core/api/routers/`.

---

## 공통 규약

**에러 응답**

```json
{ "detail": "사람이 읽을 수 있는 메시지" }
```

| 상태 코드 | 언제 |
|---|---|
| 200 | 정상 |
| 202 | Job 접수 (대기 중이거나 실행 중인 같은 Job 이 있으면 그 Job 을 반환), 또는 취소 접수 |
| 401 | `API_TOKEN` 이 설정된 서버에 토큰 없이, 또는 틀린 토큰으로 호출 |
| 403 | `config_path`, 또는 config 가 적은 경로(`output_dir`, `model.name`, `model.init`, `data.sources[*].path`)가 `API_PATHS` 밖 |
| 404 | config 파일 또는 job_id 없음 |
| 409 | 끝난 Job 을 취소하려 함 |
| 422 | 요청 본문 또는 config 가 스키마에 안 맞음 (Pydantic 메시지가 `detail`) |
| 500 | 서버 처리 실패 |

**페이지네이션** — `GET /api/jobs` 의 `limit` 가 최근 N 건으로 줄인다. Job 은 SQLite 테이블(`JOBS_DB`, 기본
`./output/_jobs.sqlite`)에 있고 접수 순으로 돌려준다.

**공통 헤더** — `API_TOKEN` 이 설정된 서버에서는 `/api/*` 전부 `Authorization: Bearer <API_TOKEN>`. `/health` 는 예외.

**경로 제한** — API 가 읽거나 쓰는 모든 경로는 `API_PATHS`(콜론으로 구분한 디렉토리 목록, 기본 `.` 즉 서버의 작업
디렉토리) 안에 있어야 한다. `..` 과 심볼릭 링크를 푼 실제 위치로 판정하며, 밖이면 403. CLI 에는 적용되지 않는다.

---

## 세부 API 명세

경로 알파벳순.

### POST /api/config/load

서버 안의 YAML 파일을 읽어 검증하고 실험 키를 돌려준다.

#### Endpoint

```
POST /api/config/load?config_path=configs/llm/sft.yaml
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `POST` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `config_path` | query | string | 예 | — | 서버 작업 디렉토리 기준 YAML 경로 |

#### Response Body

[ConfigSummary](#configsummary).

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | ConfigSummary |
| `404` | 파일 없음 | `{"detail": "No such config: ..."}` |
| `422` | 스키마 위반, `task_type` 이 없거나 레시피와 맞지 않음 | `{"detail": "..."}` |

#### 호출 예시

```bash
$ curl -s -X POST 'http://localhost:8000/api/config/load?config_path=configs/llm/sft.yaml'
{"valid":true,"recipe":"llm_sft","experiment":"sft-qwen3.5-0.8b-<hash>","directory":"output/sft-qwen3.5-0.8b-<hash>","stages":["data","train","validate"],"config":{...}}
$ curl -s -X POST 'http://localhost:8000/api/config/load?config_path=configs/none.yaml'
{"detail":"No such config: configs/none.yaml"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. 파일만 읽는다.

---

### POST /api/config/validate

본문으로 받은 config 를 검증한다. YAML 과 같은 구조(`pipeline` 섹션 포함)를 JSON 으로 보낸다.

#### Endpoint

```
POST /api/config/validate
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `POST` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | `application/json` |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

[Config](#config) 와 같은 구조의 객체. `pipeline` 섹션은 최상위로 병합된다.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| — | — | — | — | — | 없음 |

#### Response Body

[ConfigSummary](#configsummary).

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | ConfigSummary |
| `422` | 스키마 위반, `task_type` 이 없거나 레시피와 맞지 않음 | `{"detail": "..."}` |

#### 호출 예시

```bash
$ curl -s -X POST http://localhost:8000/api/config/validate -H 'content-type: application/json' \
  -d '{"pipeline":{"recipe":"llm_sft","name":"x","task_type":"Model Tuning"},"model":{"architecture":"nope","name":"Qwen/Qwen3.5-0.8B","revision":"2fc06364715b967f1860aea9cf38778875588b17"},"data":{"sources":[{"name":"local_jsonl","path":"samples/llm_sft.jsonl"}]}}'
{"detail":"1 validation error for SFTConfig\n  Value error, Unknown architecture 'nope'; registered: ['hybrid', 'transformer'] [type=value_error, input_value={'recipe': 'llm_sft', 'na...mples/llm_sft.jsonl'}]}}, input_type=dict] ..."}
$ curl -s -X POST http://localhost:8000/api/config/validate -H 'content-type: application/json' -d '{"pipeline":{"name":"x"}}'
{"detail":"pipeline.recipe is None; registered: ['asr_cohere', 'data_speech', 'data_synthetic', 'embedding_contrastive', 'evaluation_benchmark', 'evaluation_compare', 'evaluation_custom', 'evaluation_decision', 'evaluation_embedding', 'evaluation_wakeword', 'llm_agent_rl', 'llm_decision_cispo', 'llm_decision_export', 'llm_decision_sft', 'llm_dpo', 'llm_grpo', 'llm_instruction', 'llm_kto', 'llm_merge', 'llm_multi_teacher_on_policy_distillation', 'llm_on_policy_distillation', 'llm_orpo', 'llm_pretrain', 'llm_quantize', 'llm_reward', 'llm_sft', 'llm_simpo', 'llm_tokenizer', 'tts_piper', 'tts_qwen', 'wakeword']"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음.

---

### GET /api/jobs

접수된 Job 목록. 상태로 거르거나 최근 N 건으로 줄일 수 있다.

#### Endpoint

```
GET /api/jobs
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `status` | query | string | 아니오 | 없음 | 이 상태의 Job 만. `pending` / `running` / `done` / `failed` / `cancelled` / `interrupted` 중 하나, 그 외는 422 |
| `limit` | query | int (1 이상) | 아니오 | 없음 | 접수 순으로 마지막 N 건만 |

#### Response Body

[JobResponse](#jobresponse) 배열.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | 배열 (비어 있을 수 있음) |
| `422` | `status` 가 목록에 없는 값이거나 `limit` 가 1 미만 | `{"detail": "..."}` |

#### 호출 예시

```bash
$ curl -s 'http://localhost:8000/api/jobs?status=running&limit=5'
[]
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. Job 은 서버를 재시작해도 남는다. 서버가 멈출 때 대기 중이거나 실행 중이던 Job 은
`interrupted` 로 표시되며, 다시 제출하면 이미 만들어진 스테이지를 건너뛰고 이어서 실행된다.

---

### POST /api/jobs

config 로 파이프라인을 백그라운드에서 실행한다. 수행 단계는 config 의 `pipeline.stages` 로 정한다(없으면 전부).

#### Endpoint

```
POST /api/jobs
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `POST` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | `application/json` |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

| 필드 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|
| `config_path` | string | `config` 와 택일 | null | 서버 안 YAML 경로 |
| `config` | object | `config_path` 와 택일 | null | 인라인 config (YAML 과 같은 구조) |

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| — | — | — | — | — | 없음 |

#### Response Body

[JobResponse](#jobresponse).

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `202` | 접수 (대기 중이거나 실행 중인 같은 Job 이 있으면 그 Job) | JobResponse |
| `404` | config 파일 없음 | `{"detail": "..."}` |
| `422` | 본문이나 config 스키마 위반, `task_type` 이 없거나 레시피와 맞지 않음 | `{"detail": "..."}` |

#### 호출 예시

```bash
$ curl -s -X POST http://localhost:8000/api/jobs -H 'content-type: application/json' \
  -d '{"config_path":"configs/llm/sft.yaml"}'
{"job_id":"sft-qwen3.5-0.8b-<hash>-<stages>","status":"pending","recipe":"llm_sft","experiment":"sft-qwen3.5-0.8b-<hash>","directory":"output/sft-qwen3.5-0.8b-<hash>","stages":["data","train","validate"],"progress":{"experiment":null,"stages":{},"current":null,"done":0,"total":null,"note":""},"result":null,"error":null}
```

#### 특이사항

**재호출** — `job_id` 는 `실험 키 + 스테이지 계획 해시` 이므로 같은 config 를 다시 보내면 같은 `job_id` 를 받는다.
대기 중이거나 실행 중인 Job 이 있으면 그 Job 을 그대로 돌려준다. 완료되었거나 실패한 Job 은 다시 실행된다.
파이프라인이 유효한 스테이지를 지문으로 건너뛰므로, 바뀐 것이 없으면 즉시 같은 결과로 끝나고, 입력 파일이
바뀌었거나 산출물이 지워졌으면 그 스테이지부터 다시 만든다(CLI 를 다시 실행한 것과 같다). validate 스테이지가 기준 미달로 실패한 Job 은
재호출해도 같은 이유로 실패한다(config 의 `validation` 기준이나 학습 설정을 바꿔야 한다).

동시성: Job 은 `JOB_WORKERS` 개의 워커가 접수 순서대로 실행한다(기본 1, 학습 두 개가 가속기 하나를 나눠 쓰지 않도록).
워커는 Job 하나를 실행하는 동안 가속기 하나를 맡는다. GPU 가 여러 개인 서버에서는 `JOB_WORKERS` 를 GPU 수로 두면
워커 N 이 `cuda:N` 에서 학습한다. GPU 하나나 Mac 에서 값을 올리면 여러 Job 이 같은 가속기를 나눠 쓴다. 스테이지
디렉토리는 파일 잠금으로 보호되므로 CLI 와 서버가 같은 스테이지를 동시에 요청하면 한쪽이 기다렸다가 결과를 재사용한다.

---

### GET /api/jobs/{job_id}

Job 하나의 상태·결과.

#### Endpoint

```
GET /api/jobs/{job_id}
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `job_id` | path | string | 예 | — | `POST /api/jobs` 가 돌려준 값 |

#### Response Body

[JobResponse](#jobresponse). `status` 가 `done` 이면 `result` 에 스테이지별 출력, `failed` 면 `error` 에 traceback.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | JobResponse |
| `404` | 없음 | `{"detail": "No such job: ..."}` |

#### 호출 예시

```bash
$ curl -s http://localhost:8000/api/jobs/nope
{"detail":"No such job: nope"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음.

---

### DELETE /api/jobs/{job_id}

대기 중이거나 실행 중인 Job 을 취소한다.

#### Endpoint

```
DELETE /api/jobs/{job_id}
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `DELETE` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `job_id` | path | string | 예 | — | `POST /api/jobs` 가 돌려준 값 |

#### Response Body

[JobResponse](#jobresponse). 취소 요청 직후의 상태이므로 아직 `pending` 이나 `running` 일 수 있다.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `202` | 취소 접수 (이미 `cancelled` 인 Job 도 202) | JobResponse |
| `404` | 없음 | `{"detail": "No such job: ..."}` |
| `409` | `done` / `failed` / `interrupted` 인 Job 은 취소할 수 없음 | `{"detail": "..."}` |

#### 호출 예시

```bash
$ curl -s -X DELETE http://localhost:8000/api/jobs/sft-qwen3.5-0.8b-<hash>-<stages>
{"job_id":"sft-qwen3.5-0.8b-<hash>-<stages>","status":"running",...}
```

#### 특이사항

**취소 시점** — 스레드는 밖에서 멈출 수 없으므로 파이프라인이 다음 진행 보고(학습이면 다음 스텝, 검사면 다음 묶음)에서
스스로 멈춘다. 모델 다운로드처럼 진행을 보고하지 않는 구간은 그 구간이 끝난 뒤 멈춘다. 멈추면 `status` 가
`cancelled` 가 되고 `error` 는 null 이다. `GET /api/jobs/{job_id}` 로 확인한다.

**산출물** — 끝난 스테이지와 학습 중 `resume.pt` 는 남는다. 같은 config 를 다시 제출하면 거기서 이어서 실행된다.

**재호출** — 취소 중이거나 이미 취소된 Job 에 다시 보내도 202, 상태는 그대로.

---

### GET /api/runs

서버를 실행한 디렉터리의 `./output` 에 있는 실행 목록. CLI 로 시작한 것과 Job 으로 시작한 것이 모두 나온다. 실행 중인 것이 먼저, 그다음 최근 순.

#### Endpoint

```
GET /api/runs
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `limit` | query | int (1에서 200) | 아니오 | 50 | 앞에서부터 이만큼만 |

#### Response Body

[RunSummary](#runsummary) 의 필드에 `group` 을 더한 객체의 배열. `group`(string)은 화면이 실험을 묶는 이름으로, `category` 이고 없으면 `None`. config 에 `task_type` 이 없는 예전 실험은 서로 읽고 읽힌 관계와 이름의 앞부분으로 추정한 이름을 갖는다.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | 배열 (비어 있을 수 있음) |
| `422` | `limit` 이 범위 밖 | `{"detail": [...]}` |

#### 호출 예시

```bash
$ curl -s 'http://localhost:8000/api/runs?limit=1'
[{"experiment":"abl-model-compare-gpt-741c76e5","recipe":"data_synthetic","organization":null,"category":null,"task_type":"Generate Data","state":"unrecorded","current":null,"done":0,"total":null,"remaining_seconds":null,"finished":true,"stalled":false,"started_at":"2026-12-28T08:49:33.629761Z","ended_at":"2026-12-28T09:18:31.325290Z","group":"abl-model-compare"}]
$ curl -s 'http://localhost:8000/api/runs?limit=0'
{"detail":[{"type":"greater_than_equal","loc":["query","limit"],"msg":"Input should be greater than or equal to 1","input":"0","ctx":{"ge":1}}]}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. 실험마다 작은 파일 하나를 읽고, 묶음을 정하려고 `config.yaml` 이 가리키는 경로가 있는지 확인한다. 워커를 기다리는 Job 은 아직 시작하지 않았으므로 나오지 않는다.

---

### GET /api/runs/{experiment}

실행 하나의 진행률과, 단계 그래프, 실험 그래프.

#### Endpoint

```
GET /api/runs/{experiment}
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `experiment` | path | string | 예 | 없음 | 실험 키 (`GET /api/runs` 의 `experiment`). `output/` 바로 아래 실험 디렉터리만 |

#### Response Body

[RunDetail](#rundetail).

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | RunDetail |
| `404` | 그런 실험 없음 | `{"detail": "No such experiment: ..."}` |

#### 호출 예시

```bash
$ curl -s http://localhost:8000/api/runs/route-qwen3-0.6b-47da1d7d
{"experiment":"route-qwen3-0.6b-47da1d7d","recipe":"llm_decision_sft","state":"unrecorded",...,"has_metrics":true,"stages":{"nodes":[{"id":"data","label":"data","kind":"stage","state":"done","description":"데이터를 읽어 형식을 확인하고, 학습용과 검증용으로 나눕니다.","column":0,"members":[]},...],"edges":[]},"experiments":{"nodes":[{"id":"route-5ca5a6d2","label":"route-5ca5a6d2","kind":"experiment","state":"unrecorded","description":null,"column":0,"members":[]},...],"edges":[{"source":"route-5ca5a6d2","target":"route-qwen3-0.6b-47da1d7d"},...]}}
$ curl -s http://localhost:8000/api/runs/nope
{"detail":"No such experiment: nope"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. 실험 그래프는 각 실험의 `config.yaml` 에 적힌 경로로 만들고, 파일이 바뀐 config 만 다시 읽는다.

---

### GET /api/runs/{experiment}/log

실행의 `pipeline.log` 마지막 부분.

#### Endpoint

```
GET /api/runs/{experiment}/log
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `experiment` | path | string | 예 | 없음 | 실험 키 (`GET /api/runs` 의 `experiment`). `output/` 바로 아래 실험 디렉터리만 |
| `http` | query | bool | 아니오 | false | 성공한 HTTP 요청과 404 도 포함 |
| `lines` | query | int (1에서 1000) | 아니오 | 200 | 마지막 몇 줄 |

#### Response Body

[RunLog](#runlog).

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상. 로그가 없으면 빈 배열 | RunLog |
| `404` | 그런 실험 없음 | `{"detail": "No such experiment: ..."}` |
| `422` | `lines` 가 범위 밖 | `{"detail": [...]}` |

#### 호출 예시

```bash
$ curl -s 'http://localhost:8000/api/runs/route-qwen3-0.6b-47da1d7d/log?lines=1'
{"lines":["2026-10-18 03:44:06,132 core.pipeline INFO [route-qwen3-0.6b-47da1d7d] validate: cached"],"hidden":3}
$ curl -s http://localhost:8000/api/runs/nope/log
{"detail":"No such experiment: nope"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. 파일 끝 256 KiB 안에서만 읽는다.

---

### GET /api/runs/{experiment}/metrics

학습 스텝마다 남긴 지표. 받은 `offset` 을 다음 호출에 넘기면 새로 늘어난 줄만 받는다.

#### Endpoint

```
GET /api/runs/{experiment}/metrics
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `experiment` | path | string | 예 | 없음 | 실험 키 (`GET /api/runs` 의 `experiment`). `output/` 바로 아래 실험 디렉터리만 |
| `offset` | query | int (0 이상) | 아니오 | 0 | 지난 응답의 `offset` |

#### Response Body

[RunMetrics](#runmetrics).

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상. 학습 기록이 없는 실행은 빈 배열 | RunMetrics |
| `404` | 그런 실험 없음 | `{"detail": "No such experiment: ..."}` |
| `422` | `offset` 이 음수 | `{"detail": [...]}` |

#### 호출 예시

```bash
$ curl -s http://localhost:8000/api/runs/route-qwen3-0.6b-47da1d7d/metrics
{"points":[{"step":1.0,"loss":0.5887070894241333,"lr":2.380952380952381e-06,"accuracy":0.5},...],"offset":34446,"more":false,"reset":false}
$ curl -s http://localhost:8000/api/runs/nope/metrics
{"detail":"No such experiment: nope"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. 같은 `offset` 이면 그 뒤로 늘어난 줄까지 돌려준다. 한 번에 1 MiB 까지 읽고 쓰는 중인 마지막 줄은 뺀다. 학습을 재개하면 파일이 다시 쓰이므로, `reset` 이 참이거나 실행의 `started_at` 이 바뀌면 받은 값을 버리고 처음부터 읽는다.

---

### GET /api/comparison

레시피가 같은 실험들을 기준 실험 하나와 비교한다. 이미 있는 `manifest.json` 과 `config.yaml` 만 읽는다. 학습 곡선은 [GET /api/runs/{experiment}/metrics](#get-apirunsexperimentmetrics) 로 받는다.

#### Endpoint

```
GET /api/comparison
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `baseline` | query | string | 예 | 없음 | 기준 실험 키 |
| `experiment` | query | string, 1개에서 3개까지 반복 | 예 | 없음 | 비교할 실험 키. 기준이나 앞의 것과 같으면 한 번만 |

#### Response Body

[Comparison](#comparison).

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상. 끝나지 않은 실험은 지표가 null | Comparison |
| `404` | 없는 실험 | `{"detail": "No such experiment: ..."}` |
| `422` | 레시피가 다름, `experiment` 가 없거나 셋을 넘음 | `{"detail": "..."}` 또는 `{"detail": [...]}` |

#### 호출 예시

```bash
$ curl -s 'http://localhost:8000/api/comparison?baseline=gateway-routing-qwen3-0.6b-909503bb&experiment=gateway-routing-qwen3.5-0.8b-88e7a275'
{"recipe":"llm_decision_sft","runs":[...],"metrics":[{"name":"accuracy","scores":[{"value":0.853515625,"stderr":null,"delta":null,"margin":null,"decided":null},{"value":0.8828125,"stderr":null,"delta":0.029296875,"margin":null,"decided":null}]},...],"settings":[{"key":"model.architecture","values":["transformer","hybrid"]},...],"same_settings":39,"same_data":[true,true]}
$ curl -s 'http://localhost:8000/api/comparison?baseline=preset-mps-a4f9a448&experiment=jarvis-qwen-f9168de6'
{"detail":"jarvis-qwen-f9168de6 was built by tts_qwen, the baseline preset-mps-a4f9a448 by evaluation_benchmark"}
```

#### 특이사항

**재호출**: 상태를 바꾸지 않음. 실험마다 작은 파일 세 개를 읽는다. 이름과 실행 방법만 정하는 설정(`name`, `output_dir`, `stages`, `tracker`)은 비교하지 않는다.

---

### GET /api/evaluations

평가 레시피가 쓴 보고서 목록. `output_dir` 아래 실험 디렉토리의 `manifest.json` 을 훑어 레시피가 `evaluation_` 으로
시작하고 `report` 스테이지가 끝난 것만 돌려준다.

#### Endpoint

```
GET /api/evaluations
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `output_dir` | query | string | 아니오 | `./output` | 실험 디렉토리들이 있는 곳. `API_PATHS` 안이어야 함 |
| `recipe` | query | string | 아니오 | 없음 | 이 평가 레시피만 (`evaluation_custom`, `evaluation_benchmark`, ...) |
| `experiment` | query | string | 아니오 | 없음 | 이 모델링 실험 디렉토리를 평가한 것만 (비교는 run 중 하나가 맞으면 포함) |

#### Response Body

[EvaluationSummary](#evaluationsummary) 배열.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | 배열 (비어 있을 수 있음) |
| `403` | `output_dir` 가 `API_PATHS` 밖 | `{"detail": "..."}` |

#### 호출 예시

```bash
$ curl -s 'http://localhost:8000/api/evaluations?recipe=evaluation_custom'
[{"experiment":"sft-qwen3.5-0.8b-on-samples-<hash>","recipe":"evaluation_custom","directory":"output/...","report":"output/_stages/report-<fp>/report.json","model":{"experiment":"output/sft-qwen3.5-0.8b-<hash>","checkpoint":"output/sft-qwen3.5-0.8b-<hash>/validate/checkpoint","recipe":"llm_sft"},"scores":{"loss":2.1,"perplexity":8.2,"tokens":512.0},"contamination":{"training_rows":64,"items":16,"exact":0,"near":0,...}}]
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. 보고서 파일을 매번 읽는다.

---

### GET /api/evaluations/{experiment}

평가 보고서 하나를 전부.

#### Endpoint

```
GET /api/evaluations/{experiment}
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| `experiment` | path | string | 예 | — | 평가 실험 키 (`GET /api/evaluations` 의 `experiment`) |
| `output_dir` | query | string | 아니오 | `./output` | 실험 디렉토리들이 있는 곳 |

#### Response Body

[EvaluationSummary](#evaluationsummary) 의 필드에 더해 `report` 가 경로 대신 `report.json` 의 내용.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | 위 스키마 |
| `403` | `output_dir` 가 `API_PATHS` 밖 | `{"detail": "..."}` |
| `404` | 그런 평가 실험 없음 | `{"detail": "No evaluation report for experiment ..."}` |

#### 호출 예시

```bash
$ curl -s http://localhost:8000/api/evaluations/nope
{"detail":"No evaluation report for experiment 'nope' under ./output"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음.

---

### GET /api/system/gpus

서버의 NVIDIA GPU 상태. `nvidia-smi` 로 읽는다.

#### Endpoint

```
GET /api/system/gpus
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| — | — | — | — | — | 없음 |

#### Response Body

[GpuStatus](#gpustatus) 배열.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상. `nvidia-smi` 가 없거나 5초 안에 답하지 않으면 빈 배열 | 배열 |
| `401` | 토큰 없음 또는 틀림 | `{"detail": "..."}` |

#### 호출 예시

```bash
$ curl -s http://localhost:8000/api/system/gpus   # Mac
[]
$ curl -s http://localhost:8000/api/system/gpus   # API_TOKEN 이 설정된 서버
{"detail":"Authorization: Bearer <API_TOKEN> is required"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음. 5초 안에 다시 부르면 지난 결과를 돌려준다.

---

### GET /api/system/recipes

이 서버가 만들 수 있는 레시피와, 레시피별 스테이지 순서 및 YAML 의 `name:` 키로 쓸 수 있는 값 목록.

#### Endpoint

```
GET /api/system/recipes
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | `API_TOKEN` 설정 시 Bearer |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | `API_TOKEN` 설정 시 `Authorization` |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| — | — | — | — | — | 없음 |

#### Response Body

레시피 키(`pipeline.recipe` 값)마다 객체 하나. 모든 레시피에 `stages` 가 있고, 나머지 필드는 레시피가 정한다.

LLM, Embedding, 음성 인식 계열 레시피(`asr_cohere`, `llm_pretrain`, `llm_sft`, `llm_agent_rl`, `llm_instruction`, `llm_dpo`, `llm_kto`, `llm_orpo`, `llm_simpo`, `llm_grpo`, `llm_on_policy_distillation`, `llm_multi_teacher_on_policy_distillation`, `llm_reward`, `llm_decision_sft`,
`llm_decision_cispo`, `llm_decision_export`, `llm_quantize`, `llm_merge`, `embedding_contrastive`)의 필드:

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `stages` | string[] | 아니오 | `["data","train","validate"]` |
| `architecture` | string[] | 아니오 | `model.architecture` 에 쓸 수 있는 모델 카탈로그 키 |
| `source` | string[] | 아니오 | `data.sources[*].name` 에 쓸 수 있는 키 |
| `method_keys` | string[] | 아니오 | `method` 섹션에 쓸 수 있는 키 |
| `reward` | string[] | 아니오 | `llm_grpo` 에만 있음. `method.reward.name` 에 쓸 수 있는 키 |
| `head` | string[] | 아니오 | `llm_decision_sft`, `llm_decision_cispo`, `llm_decision_export` 에만 있음. `model.head` 에 쓸 수 있는 키(`llm_decision_export` 는 `readout` 만) |
| `quantization` | string[] | 아니오 | `llm_quantize` 에만 있음. `quantization.name` 에 쓸 수 있는 키(`awq`, `bnb_int8`, `bnb_nf4`, `fp8`, `gguf`, `gptq`, `w8a8`) |

Evaluation 채널 레시피의 필드: `evaluation_custom` 은 `stages`(`["rows","score","report"]`), `source`, `checkpoint`
(`model.checkpoint` 에 쓸 수 있는 값: `validate`, `train`, `base`, 또는 체크포인트 디렉토리). `evaluation_benchmark` 는
`stages`(`["benchmark","report"]`; 실제 실행에서는 벤치마크마다 `score:<task>` 스테이지 하나), `checkpoint`, `preset`
(`benchmarks.preset` 에 쓸 수 있는 값). `evaluation_compare` 는 `stages`(`["rows","score","benchmark","report"]`; 실제
실행에서는 run 마다 `score:<label>:<task>` 와 `rows:<label>`), `checkpoint`, `preset`, `source`. `evaluation_decision` 은
`stages`(`["rows","score","report"]`), `checkpoint`, `source`(`jevbench` 포함), `think`. `evaluation_embedding` 은
`stages`(`["mteb","report"]`; 실제 실행에서는 태스크마다 `score:<task>`), `checkpoint`. `evaluation_wakeword` 는
`stages`(`["clips","traces","report"]`), `checkpoint`(`validate`, `train`, 또는 번들 디렉토리; `base` 없음). 평가 config 의 `model` 은 실험
(`experiment` + `checkpoint`) 또는 Hub 모델(`name` + `revision`, 임베딩은 `architecture` 추가) 중 하나다.

Data 채널 레시피(`data_synthetic`)의 필드: `stages`(`["seeds","prompts","evolve","respond","verify","select"]`; `evolve`
섹션이 없으면 그 스테이지는 빠진다), `teacher`(`anthropic`, `claude_cli`, `codex_cli`, `local`, `ollama`, `openai`), `generator`, `evolver`.
`data_speech` 는 `stages`(`["seeds","prompts","synthesize","verify","select"]`), `teacher`, `generator`.

TTS 계열 레시피(`tts_piper`)의 필드: `stages`(`["data","train","validate"]`), `quality`(`model.quality` 에 쓸 수 있는
값: `high`, `medium`), `source`.

Wake word 레시피(`wakeword`)의 필드: `stages`(`["data","features","train","validate"]`), `source`.

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | 위 스키마 |

#### 호출 예시

```bash
$ curl -s http://localhost:8000/api/system/recipes
{"embedding_contrastive":{"stages":["data","train","validate"],"architecture":["bi_encoder"],"source":["decision_requests","delimited","huggingface","jevbench","local_jsonl"],"method_keys":["query_instruction","temperature"]},"llm_on_policy_distillation":{"stages":["data","train","validate"],"architecture":["hybrid","transformer"],"source":["decision_requests","delimited","huggingface","jevbench","local_jsonl"],"method_keys":["max_new_tokens","samples","teacher","temperature"]},"llm_multi_teacher_on_policy_distillation":{...,"method_keys":["max_new_tokens","reward","reward_weight","samples","teachers","temperature"],"reward":["contains","exact_match","last_number"]},"llm_dpo":{"stages":["data","train","validate"],"architecture":["hybrid","transformer"],"source":["decision_requests","delimited","huggingface","jevbench","local_jsonl"],"method_keys":["beta"]},"llm_grpo":{...,"method_keys":["beta","clip","clip_high","group_size","iterations","loss_norm","max_new_tokens","policy_loss","reward","reward_workers","scale_rewards","temperature"],"reward":["contains","exact_match","last_number"]},"llm_decision_sft":{...,"method_keys":["calibration","eval_think","head_lr","max_think","think_fraction"],"head":["pointer","readout"]},"llm_decision_cispo":{...,"head":["pointer","readout"]},"llm_instruction":{...,"method_keys":["system"]},"llm_sft":{...,"method_keys":[]},"tts_piper":{"stages":["data","train","validate"],"quality":["high","medium"],"source":["decision_requests","delimited","huggingface","jevbench","local_jsonl"]},"wakeword":{"stages":["data","features","train","validate"],"source":["decision_requests","delimited","huggingface","jevbench","local_jsonl"]},"data_speech":{"stages":["seeds","prompts","synthesize","verify","select"],...}}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음.

---

### GET /health

서버 생존 확인.

#### Endpoint

```
GET /health
```

#### 호출 규약

| 항목 | 값 |
|---|---|
| Method | `GET` |
| 인증 | 없음 (컨테이너 healthcheck 가 부름) |
| 요청 Content-Type | 없음 (본문 없음) |
| 응답 Content-Type | `application/json` |
| 필수 헤더 | 없음 |

#### Request Body

없음.

#### Query / Path 파라미터

| 파라미터 | 위치 | 타입 | 필수 | 기본값 | 설명 |
|---|---|---|---|---|---|
| — | — | — | — | — | 없음 |

#### Response Body

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `status` | string | 아니오 | 항상 `"ok"` |

#### 응답 코드

| 코드 | 의미 | 본문 |
|---|---|---|
| `200` | 정상 | `{"status":"ok"}` |

#### 호출 예시

```bash
$ curl -s http://localhost:8000/health
{"status":"ok"}
```

#### 특이사항

**재호출** — 상태를 바꾸지 않음.

---

## 데이터 모델

### Comparison

배열의 순서는 모두 `runs` 와 같고, 첫째가 기준이다.

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `recipe` | string | 아니오 | 모든 실험의 레시피 |
| `runs` | object[] | 아니오 | [RunSummary](#runsummary) |
| `metrics[].name` | string | 아니오 | 지표. 중첩된 결과는 점으로 이음(`gsm8k.exact_match`) |
| `metrics[].scores[]` | object | 예 | `value`, `stderr`(있을 때), 기준 대비 차이 `delta`, 95% 구간의 절반 `margin`, 차이가 그보다 큰지 `decided`. 두 표준오차가 다 있어야 `margin` 과 `decided` 가 나옴. 그 실험이 재지 않은 지표는 null |
| `settings[]` | object | 아니오 | 값이 다른 설정의 `key`(`training.lr`)와 `values`. 그 설정이 없는 실험은 null |
| `same_settings` | int | 아니오 | 모든 실험에서 같은 설정의 수 |
| `same_data[]` | bool | 예 | 데이터 단계의 지문이 기준과 같은지. 데이터 단계가 없으면 null |

### ConfigSummary

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `valid` | bool | 아니오 | 항상 true (실패는 422) |
| `recipe` | string | 아니오 | config 의 `pipeline.recipe` |
| `experiment` | string | 아니오 | `<name>-<config sha256[:8]>`. `stages`, `output_dir`, `tracker` 는 해시에 넣지 않는다 |
| `directory` | string | 아니오 | `output_dir/experiment` |
| `stages` | string[] | 아니오 | 실행하거나 재사용할 스테이지, 순서대로. 요청한 스테이지가 읽는 상위 스테이지와 `train` 에 따라붙는 `validate` 포함 |
| `config` | object | 아니오 | 기본값이 채워진 정규화 config |

### EvaluationSummary

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `experiment` | string | 아니오 | 평가 실험 키 |
| `recipe` | string | 아니오 | 평가 레시피 |
| `directory` | string | 아니오 | 평가 실험 디렉토리 |
| `report` | string | 아니오 | `report.json` 경로 |
| `model` | object | 아니오 | 평가한 모델(`experiment`, `checkpoint`, `recipe`), 비교는 `runs` 와 `base` |
| `scores` | object | 아니오 | 대표 수치: custom 과 decision 은 레시피 지표, benchmark 는 벤치마크별 점수, embedding 은 태스크별 주 점수, compare 는 `comparison` 과 `axes` |
| `contamination` | object | 예 | 학습 행과의 겹침(`exact`, `near`, `share_mean`, ...). `base` 체크포인트와 MTEB 는 null |

### JobResponse

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `job_id` | string | 아니오 | `<experiment>-<stages sha256[:6]>` |
| `status` | string | 아니오 | `pending` / `running` / `done` / `failed` / `cancelled`(`DELETE /api/jobs/{job_id}` 로 멈춤) / `interrupted`(서버가 멈춰 끝나지 못함) |
| `recipe` | string | 아니오 | 레시피 키 |
| `experiment` | string | 아니오 | 실험 키 |
| `directory` | string | 아니오 | 실험 디렉토리 |
| `stages` | string[] | 아니오 | 스테이지 계획 (ConfigSummary 의 `stages` 와 같음) |
| `progress` | object | 아니오 | [Progress](#progress). 실행 중에는 실시간 값, 끝난 뒤에는 마지막 값 |
| `device_slot` | int | 예 | Job 을 실행한 워커 번호. GPU 가 여러 개면 `cuda:<번호>` 를 씀. 대기 중에는 null |
| `result` | object | 예 | `done` 일 때 `{"experiment","directory","stages":{stage: outputs}}` |
| `error` | string | 예 | `failed` 일 때 메시지 + traceback, `interrupted` 일 때 안내문 |

### Progress

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `experiment` | string | 예 | 실행이 시작되기 전에는 null |
| `stages` | object | 아니오 | 스테이지 이름 → `pending` / `running` / `done` / `cached` / `failed` |
| `current` | string | 예 | 실행 중인 스테이지. 대기 중이거나 끝났으면 null |
| `done` | int | 아니오 | 현재 스테이지 안에서 끝난 단위 (학습이면 업데이트 스텝) |
| `total` | int | 예 | 현재 스테이지의 전체 단위. 스테이지가 알리지 않으면 null |
| `note` | string | 아니오 | 현재 스테이지의 부가 정보 (예: `loss 0.4312`, 처리 중인 벤치마크 이름) |

### GpuStatus

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `index`, `name` | int, string | 아니오 | GPU 번호와 이름 |
| `utilization` | float | 예 | 사용률(%). 이 아래 값은 장비가 알리지 않으면 null |
| `memory_used_mib`, `memory_total_mib` | float | 예 | 메모리(MiB) |
| `temperature` | float | 예 | 섭씨 온도 |
| `power_watts`, `power_limit_watts` | float | 예 | 전력과 한도(W) |

### Graph

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `nodes[].id`, `nodes[].label` | string | 아니오 | 단계 이름, 실험 키 또는 파일 경로와 화면에 쓸 이름 |
| `nodes[].kind` | string | 아니오 | `stage` / `experiment` / `file` |
| `nodes[].state` | string | 예 | 단계는 `pending` / `running` / `done` / `cached` / `failed` / `cancelled`, 실험은 RunSummary 의 `state`, 파일은 null |
| `nodes[].description` | string | 예 | 그 단계가 하는 일 한 문장. 같은 이름이라도 레시피마다 다름. 실험과 파일 노드, 설명이 없는 단계는 null |
| `nodes[].column` | int | 아니오 | 왼쪽부터의 위치. 읽는 것보다 항상 오른쪽 |
| `nodes[].members` | object[] | 아니오 | 이름의 `:` 앞부분이 같아 한 노드로 묶인 단계들의 `id`, `state` |
| `edges[]` | object | 아니오 | `source` 를 `target` 이 읽음 |

### RunDetail

[RunSummary](#runsummary) 의 필드에 더해:

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `note` | string | 아니오 | 현재 단계가 하고 있는 일 |
| `error` | string | 예 | `failed` 일 때 예외 종류와 메시지, 2,000자까지 |
| `rate` | float | 예 | 최근 속도로 잰 초당 처리량 |
| `elapsed_seconds` | float | 예 | 실행 중이면 현재 단계의 경과, 끝났으면 전체 시간 |
| `seconds_since_progress`, `seconds_since_heartbeat` | float | 예 | 마지막 진행과 마지막 생존 신호 뒤로 지난 시간 |
| `has_metrics` | bool | 아니오 | 학습 스텝 기록이 있는지 |
| `stages` | object | 아니오 | 단계의 [Graph](#graph). `unrecorded` 면 `edges` 가 비어 있음 |
| `experiments` | object | 아니오 | 이 실험이 읽은 실험과 파일, 이 실험을 읽은 실험의 [Graph](#graph). 없으면 빈 그래프 |

### RunLog

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `lines` | string[] | 아니오 | 오래된 줄부터 |
| `hidden` | int | 아니오 | 읽은 부분에서 뺀 HTTP 요청 줄 수 |

### RunMetrics

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `points` | object[] | 아니오 | `training.jsonl` 의 줄: `step`, `loss`, `lr`, `grad_norm`(자르기 전 크기), 학습 방법의 지표, `eval/*`. NaN 과 무한대는 null |
| `offset` | int | 아니오 | 다음 호출에 넘길 값 |
| `more` | bool | 아니오 | 남은 줄이 있어 바로 다시 불러야 함 |
| `reset` | bool | 아니오 | 넘긴 `offset` 이 지금 파일과 맞지 않아 처음부터 읽었음 |

### RunSummary

| 필드 | 타입 | 널 허용 | 설명 |
|---|---|---|---|
| `experiment`, `recipe` | string | 아니오 | 실험 키, 레시피 |
| `organization` | string | 예 | `Personal` / `Company`. 이 값을 받기 전의 실험은 null |
| `category` | string | 예 | 실험이 속한 작업. 적지 않았으면 null |
| `task_type` | string | 아니오 | `Generate Data` / `Model Tuning` / `Evaluation`. 예전 실험은 레시피로 정함 |
| `state` | string | 아니오 | `running` / `waiting`(같은 단계를 만드는 다른 실행을 기다림) / `done` / `failed` / `cancelled` / `died`(실행 중으로 기록됐지만 프로세스가 없음) / `lost`(실행 중이라는데 60초 넘게 신호가 없고 프로세스가 끝났는지 모름) / `unrecorded`(진행 기록이 없는 예전 실험) |
| `current` | string | 예 | 실행 중인 단계, 멈춘 실행이면 멈춘 단계 |
| `done`, `total` | int | `total` 만 | 현재 단계에서 끝난 단위와 전체 |
| `remaining_seconds` | float | 예 | 현재 단계의 남은 시간. 속도를 모르면 null |
| `finished` | bool | 아니오 | 하려던 일을 끝냈는지. `unrecorded` 는 레시피의 마지막 단계(`select`, `validate`, `report`)의 결과가 있는지로 판단 |
| `stalled` | bool | 아니오 | 살아 있지만 평소 속도로 설명되지 않을 만큼 진행이 없음(3분과 한 단위 시간의 10배 중 긴 쪽) |
| `started_at`, `ended_at` | string | 예 | UTC 시각. `unrecorded` 는 파일 시각으로, `started_at` 은 처음 시작할 때 쓴 `config.yaml`, `ended_at` 은 단계가 끝날 때마다 바뀌는 `manifest.json` 의 시각. 여러 번 실행한 실험이면 둘 사이가 걸린 시간이 아님. `died` 는 마지막 생존 신호 |

### Config

공통 키는 `core/config/config_schema.py` 의 `BaseConfig`(recipe, name, organization, category, task_type, seed, output_dir, device, stages), 모델링 공통 키는
`modeling/modeling_config.py` 의 `ModelingConfig`(tracker, validation), 레시피 고유 섹션은 레시피의 스키마가 정본이다.
`task_type` 은 필수이고 레시피와 맞아야 한다(`data_*` 는 `Generate Data`, `evaluation_*` 는 `Evaluation`, 나머지는 `Model Tuning`).
`organization`(기본 `Personal`)과 `category`(60자까지, 기본 없음)는 선택이다. 세 값은 실험 키와 지문에 들어가지 않고, 적지 않으면 같은 실험의
앞선 실행에서 적은 값을 이어 쓴다.
스키마에 없는 키는 최상위든 섹션 안이든 422 (`data.sources[*]` 와 `method.reward` 처럼 `name` + 임의 파라미터인 항목 제외).

LLM, Embedding, 음성 인식 계열 레시피는 `modeling/tuning/tuning_config.py` 의 `TuningConfig` 를 공유한다: `model`(architecture, name,
revision, init. LLM 계열은 여기에 template, head 가 더 있고 임베딩 계열에서 쓰면 422), `data`(sources, validation), `training`(epochs, lr, weight_decay, batch_size, accumulation,
warmup_ratio, max_grad_norm, max_length, overflow, max_steps, resume_every, adapter), `validation`(min, max, batch_size), `method`.
`training.adapter`(name, r, alpha, dropout, targets)가 있으면 LoRA 로 학습하고, 없으면 전체 가중치를 학습한다.
`method` 섹션의 키는 레시피마다 다르며 `modeling/llm/llm_config.py`, `modeling/embedding/embedding_config.py`, `modeling/asr/asr_config.py` 가 정본이다.
`validation.min/max` 에 쓸 수 있는 지표도 레시피마다 다르다: `llm_sft` 와 `llm_instruction` 은 `loss`,
`perplexity`, `llm_dpo` 는 `accuracy`, `margin`, `llm_grpo` 는 `reward`, `llm_decision_sft` 는 `accuracy`, `nll`, `ece`
(레코드가 질문 여럿을 물으면 질문 키마다 `accuracy/<키>` 도), `llm_decision_cispo` 는 여기에 `think_accuracy`,
`llm_decision_export` 는 `llm_decision_sft` 의 지표에 `base_accuracy`, `base_nll`, `accuracy_delta`, `nll_delta`,
`embedding_contrastive` 는 `accuracy`, `mrr`, `asr_cohere` 는 `wer`, `cer`.
`model.head` 는 결정 레시피에서 필수이고 다른 레시피에서 쓰면 422. `model.init` 은 이전 실험의 체크포인트 폴더이며,
폴더가 없어도 config 검증은 통과하고 train 스테이지에서 실패한다.
