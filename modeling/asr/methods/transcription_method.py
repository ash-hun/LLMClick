"""Transcription: cross-entropy on the text of a recording, measured by word and character error rate."""

import wave
import unicodedata
from typing import Any, Literal, get_args
from pathlib import Path

import torch
import numpy as np
from pydantic import Field

from modeling.asr.models.cohere_backbone import CohereTranscribe
from modeling.tuning.training_method import Row, TrainingMethod, chunks
from core.config.config_schema import Section
from modeling.tts.asr_listener import characters, edits, words
from core.progress_reporter import Progress
from modeling.tts import audio_file

Language = Literal["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
RATE = 16000
MAX_SECONDS = 30.0  # the processor splits anything longer into chunks, which a transcript cannot follow


def transcript(row: Row) -> str:
    """The row's text on one line, composed: macOS writes Hangul decomposed, which tokenizes and compares differently."""
    return " ".join(unicodedata.normalize("NFC", row["text"]).split())


class Transcription(TrainingMethod[CohereTranscribe]):
    """Rows: {"audio": path of a 16-bit PCM WAV, "text": str, "language"?: str}."""

    class Config(Section):
        language: Language | None = Field(default=None, description="Language of rows without their own `language`; "
                                                                    "null lets the model detect it")
        transcript_mode: Literal["verbatim", "clean"] = Field(default="verbatim", description="Whether the texts keep fillers "
                                                                                              "and repetitions (verbatim) or not")

    def check(self, row: Row) -> None:
        if not characters(transcript(row)):
            raise ValueError("text must contain at least one letter or digit")
        if row.get("language") is not None and row["language"] not in get_args(Language):
            raise ValueError(f"language {row['language']!r} is not one of {list(get_args(Language))}")
        path = Path(row["audio"])
        if not path.is_file():
            raise ValueError(f"audio {str(path)!r} does not exist")
        try:
            samples, rate = audio_file.read(path)
        except (wave.Error, EOFError) as error:
            raise ValueError(f"{path}: not a PCM WAV file ({error})") from None
        if not 0 < len(samples) / rate <= MAX_SECONDS:
            raise ValueError(f"{path}: {len(samples) / rate:.1f} s of audio; a recording must be longer than 0 s and at "
                             f"most {MAX_SECONDS:.0f} s")

    def language(self, row: Row) -> str | None:
        language: str | None = row.get("language") or self.config.language
        return language

    def recordings(self, rows: list[Row]) -> list[np.ndarray]:
        return [audio_file.resample(*audio_file.read(Path(row["audio"])), RATE) for row in rows]

    def lengths(self, backbone: CohereTranscribe, row: Row) -> list[int]:
        return [backbone.length(transcript(row), self.language(row), self.config.transcript_mode)]

    def loss(self, backbone: CohereTranscribe, rows: list[Row]) -> torch.Tensor:
        return backbone.loss(self.recordings(rows), [transcript(row) for row in rows], [self.language(row) for row in rows],
                             self.config.transcript_mode)

    def evaluate(self, backbone: CohereTranscribe, rows: list[Row], batch_size: int, progress: Progress) -> dict[str, float]:
        """Edits over all held-out rows per reference word (`wer`) and per letter or digit (`cer`). Spacing and
        punctuation do not count in `cer`: Korean texts space the same words differently."""
        heard: list[str] = []
        for batch in chunks(rows, batch_size):
            progress.update(len(heard), len(rows), "transcribing")
            heard += backbone.transcribe(self.recordings(batch), [self.language(row) for row in batch],
                                         self.config.transcript_mode, self.training.max_length)
        progress.update(len(rows), len(rows))
        pairs = [(transcript(row), unicodedata.normalize("NFC", text)) for row, text in zip(rows, heard, strict=True)]

        def rate(units: Any) -> float:
            return sum(edits(units(said), units(text)) for said, text in pairs) / sum(len(units(said)) for said, _ in pairs)

        return {"wer": rate(words), "cer": rate(characters)}
