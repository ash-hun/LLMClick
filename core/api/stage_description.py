"""What each stage does, in one sentence for the monitor page; a name that means something else in a recipe has its own."""

DESCRIPTIONS = {
    "data": "데이터를 읽어 형식을 확인하고, 학습용과 검증용으로 나눕니다.",
    "train": "시작 모델을 학습용 데이터로 학습시키고 체크포인트를 저장합니다.",
    "validate": "학습에 쓰지 않은 검증용 데이터로 학습한 모델의 성능을 잽니다.",
    "seeds": "데이터를 만들 바탕 자료를 읽어 한 줄씩 정리합니다.",
    "prompts": "바탕 자료를 바탕으로 생성 모델이 질문을 만듭니다.",
    "evolve": "생성 모델이 질문을 더 어렵거나 다양하게 고쳐 씁니다. 원래 질문도 남깁니다.",
    "respond": "생성 모델이 질문마다 답변을 만듭니다.",
    "verify": "답변의 형식과 품질을 검사해 기준에 못 미치는 것을 뺍니다.",
    "select": "중복과 평가 문제가 섞인 것을 빼고, 학습에 쓸 데이터셋으로 저장합니다.",
    "synthesize": "문장마다 음성을 합성해 녹음 파일로 저장합니다.",
    "rows": "평가할 문제를 읽고 형식을 확인합니다.",
    "score": "모델에게 문제를 풀게 하고 채점합니다.",
    "report": "채점 결과를 모아 보고서로 정리합니다.",
}

OF_RECIPE = {
    "asr_cohere": {
        "data": "녹음과 받아쓴 글을 읽어 확인하고, 학습용과 검증용으로 나눕니다.",
    },
    "data_speech": {
        "prompts": "생성 모델이 음성으로 읽을 문장을 만듭니다.",
        "verify": "녹음의 길이, 잡음, 무음을 검사하고, 받아쓰기 결과가 원래 문장과 맞는지 확인합니다.",
        "select": "문장마다 쓸 녹음을 골라 학습용 음성 데이터셋으로 저장합니다.",
    },
    "evaluation_benchmark": {
        "score": "모델에게 공개 벤치마크를 풀게 하고 채점합니다.",
    },
    "evaluation_compare": {
        "rows": "준비한 문제를 읽고, 비교할 모델마다 풀게 해 채점합니다.",
        "score": "비교할 모델마다 공개 벤치마크를 풀게 하고 채점합니다.",
        "questions": "모든 모델이 똑같이 풀 분류 문제를 읽고 형식을 확인합니다.",
        "decision": "비교할 모델마다 같은 분류 문제를 풀게 하고 채점합니다.",
        "embedding": "비교할 모델마다 임베딩 벤치마크(MTEB)로 점수를 잽니다.",
        "report": "모델별 점수를 모아 기준 모델과의 차이를 표로 정리합니다.",
    },
    "evaluation_decision": {
        "score": "모델에게 분류 문제를 풀게 하고 채점합니다.",
    },
    "evaluation_embedding": {
        "score": "임베딩 벤치마크(MTEB)로 모델의 점수를 잽니다.",
    },
    "evaluation_wakeword": {
        "clips": "평가에 쓸 녹음과 배경 소리, 잡음 파일을 찾아 정리합니다.",
        "traces": "녹음과 배경 소리를 들려주며 호출어 감지 점수를 80ms마다 기록합니다.",
        "report": "감지 기준값마다 호출어를 놓친 비율과 잘못 반응한 횟수를 정리합니다.",
    },
    "llm_decision_export": {
        "train": "학습은 하지 않습니다. 학습된 분류 모델을 vLLM에서 쓸 수 있는 모델 하나로 저장합니다.",
        "validate": "내보낸 모델의 답이 원래 모델과 얼마나 달라졌는지 검증용 데이터로 확인합니다.",
    },
    "llm_merge": {
        "train": "학습은 하지 않습니다. 여러 모델의 가중치를 하나로 합칩니다.",
        "validate": "합친 모델의 loss를 검증용 데이터로 재고 기준 모델과 비교합니다.",
    },
    "llm_quantize": {
        "train": "학습은 하지 않습니다. 모델을 양자화해 크기를 줄입니다.",
        "validate": "양자화한 모델의 loss를 검증용 데이터로 재고 원래 모델과 비교합니다.",
    },
    "llm_tokenizer": {
        "train": "모델은 학습하지 않습니다. 데이터에 자주 나오는 단어를 골라 토크나이저에 추가합니다.",
        "validate": "단어를 추가하기 전과 후에 토큰 하나가 담는 글자 수를 비교합니다.",
    },
    "tts_piper": {
        "data": "녹음과 대본을 읽어 확인하고, 학습용과 검증용으로 나눕니다.",
        "train": "녹음으로 음성 합성 모델을 학습시키고 목소리 파일로 저장합니다.",
        "validate": "검증용 문장을 읽게 한 뒤, 받아쓰기 정확도와 자연스러움을 잽니다.",
    },
    "tts_qwen": {
        "data": "녹음과 대본을 읽어 확인하고, 기준 녹음 후보와 검증용으로 나눕니다.",
        "train": "학습은 하지 않습니다. 목소리를 따라 할 기준 녹음으로 가장 자연스러운 하나를 고릅니다.",
        "validate": "검증용 문장을 읽게 한 뒤, 받아쓰기 정확도와 자연스러움을 잽니다.",
    },
    "wakeword": {
        "data": "호출어 녹음과 호출어가 아닌 녹음을 확인하고, 학습용과 검증용으로 나눕니다.",
        "features": "학습용 녹음에 잡음을 섞고 잘게 잘라, 모델이 읽을 특징값으로 바꿉니다.",
        "train": "특징값으로 호출어 감지 모델을 학습시키고 ONNX 파일로 저장합니다.",
        "validate": "검증용 녹음을 잡음과 함께 들려주며, 호출어를 알아듣는 비율과 잘못 반응한 비율을 잽니다.",
    },
}


def stage_description(recipe: str, stage: str) -> str | None:
    """Of a stage or of a group of them (`score` for `score:gsm8k`); none for a stage nobody has described."""
    kind = stage.split(":")[0]
    return OF_RECIPE.get(recipe, {}).get(kind) or DESCRIPTIONS.get(kind)
