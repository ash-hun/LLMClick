"""`wake_recording` data/recording/recording_store.py: a take is found by its id, deleted twice without error, and the plan must exist."""

from pathlib import Path

import pytest

from data.recording.recording_schema import Take
from data.recording.recording_store import RecordingStore


def take(**keys: object) -> Take:
    return Take.model_validate({"kind": "background", "split": "train", "scene": "room", "id": "a" * 32, "day": "2026-01-01",
                                "sha256": "b" * 64, "seconds": 2.0, "peak": 0.1, "touches_edge": False, **keys})


def test_a_take_is_found_until_it_is_deleted(tmp_path: Path) -> None:
    store = RecordingStore(tmp_path)
    store.save(take(), b"audio")
    assert store.find("a" * 32) == take() and store.all() == [take()] and store.audio(take()).read_bytes() == b"audio"
    store.delete("a" * 32)
    store.delete("a" * 32)
    assert store.find("a" * 32) is None and not list((tmp_path / "takes").iterdir())


def test_without_a_plan_it_says_where_one_goes(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"configs/recording/wake\.yaml"):
        RecordingStore(tmp_path).plan()
