"""`asr_cohere` modeling/asr/methods/transcription_method.py: which rows it accepts, and error rates over all rows."""

import unicodedata
from typing import Any
from pathlib import Path

import pytest

from modeling.asr.methods.transcription_method import Transcription
from modeling.tuning.tuning_config import TrainingConfig
from core.progress_reporter import Progress
from tests.speech_fakes import tone


class ParrotBackbone:
    def __init__(self, heard: list[str]) -> None:
        self.heard, self.languages = heard, []

    def transcribe(self, recordings: list[Any], languages: list[str | None], mode: str, max_length: int) -> list[str]:
        self.languages += languages
        return [self.heard.pop(0) for _ in recordings]


@pytest.fixture
def method() -> Transcription:
    return Transcription(Transcription.Config(language="ko"), TrainingConfig())


def test_rows_that_cannot_be_trained_on_are_refused(method: Transcription, tmp_path: Path) -> None:
    tone(tmp_path / "short.wav", 1.0)
    tone(tmp_path / "long.wav", 30.5)
    (tmp_path / "song.wav").write_text("not audio")
    row = {"audio": str(tmp_path / "short.wav"), "text": "안녕하세요."}
    method.check(row)
    for change, message in (({"text": "..."}, "letter or digit"), ({"language": "xx"}, "is not one of"),
                            ({"audio": str(tmp_path / "long.wav")}, "at most 30 s"), ({"audio": str(tmp_path / "song.wav")}, "not a PCM WAV")):
        with pytest.raises(ValueError, match=message):
            method.check({**row, **change})


def test_error_rates_count_edits_over_all_rows(method: Transcription, tmp_path: Path) -> None:
    tone(tmp_path / "a.wav", 0.2)
    audio = str(tmp_path / "a.wav")
    rows = [{"audio": audio, "text": unicodedata.normalize("NFD", "에어로스미스는 왔다")}, {"audio": audio, "text": "yes", "language": "en"}]
    backbone: Any = ParrotBackbone(["에어로 스미스는 왔다.", "yet"])
    assert method.evaluate(backbone, rows, 1, Progress()) == {"wer": pytest.approx(3 / 3), "cer": pytest.approx(1 / 12)}
    assert backbone.languages == ["ko", "en"]
