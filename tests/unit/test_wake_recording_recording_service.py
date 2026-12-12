"""`wake_recording` data/recording/recording_service.py: what is refused, where speech is, and plans that cannot train."""

import numpy as np
import pytest
from pydantic import ValidationError

from data.recording.recording_service import RATE, Rejected, judged, samples_of, speech_span
from data.recording.recording_schema import RecordingPlan


def spoken(before: float, speech: float, after: float, level: float = 0.3, noise: float = 0.002) -> np.ndarray:
    rng = np.random.default_rng(0)
    samples = rng.standard_normal(int((before + speech + after) * RATE)) * noise
    start, end = int(before * RATE), int((before + speech) * RATE)
    samples[start:end] += level * np.sin(np.arange(end - start) * 0.2)
    return samples.astype(np.float32)


def test_speech_is_cut_to_where_the_word_is() -> None:
    start, end = speech_span(spoken(0.5, 0.6, 0.9))
    assert abs(start / RATE - 0.46) < 0.03 and abs(end / RATE - 1.14) < 0.03
    assert judged(spoken(0.5, 0.6, 0.9), "word")[1] is False
    assert judged(spoken(0.0, 0.6, 1.4), "word")[1] is True


@pytest.mark.parametrize("samples, reason", [
    (spoken(0, 0, 2.0), "들리지"), (np.zeros(2 * RATE, dtype=np.float32), "들어오지"), (spoken(0.5, 0.05, 1.0), "짧습니다"),
    (np.ones(2 * RATE, dtype=np.float32), "잘렸습니다"), (spoken(1, 3, 1), "4초"),
])
def test_useless_takes_are_refused(samples: np.ndarray, reason: str) -> None:
    with pytest.raises(Rejected, match=reason):
        judged(samples, "word")


def test_quiet_background_is_kept() -> None:
    assert judged(spoken(0, 0, 2.0), "background")[0] > 0


def test_bytes_that_are_not_a_wav_are_refused() -> None:
    with pytest.raises(Rejected, match="WAV"):
        samples_of(b"not audio")


def test_a_plan_whose_negative_says_a_word_is_refused() -> None:
    word = {"id": "nova", "phrase": "Nova", "spoken": ["노바"], "near": ["노래"]}
    assert RecordingPlan.model_validate({"words": [word]}).words[0].near == ["노래"]
    with pytest.raises(ValidationError, match="would be a negative"):
        RecordingPlan.model_validate({"words": [{**word, "near": ["헤이 노바"]}]})
