"""`wake_recording` through the API: takes stored, retried, deleted and exported, and the export trained on and evaluated."""

import io
import json
import wave
from pathlib import Path
from typing import Any
from datetime import date
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from data.recording.recording_service import RATE
from tests.recipe_inputs import wakeword_config
from core.settings import get_settings
from core.api.routers import recording_channel
from core.api.api_app import app
from core import pipeline_runner

client = TestClient(app, base_url="http://localhost:8000")
PLAN = """
words:
  - {id: nova, phrase: Nova, spoken: [노바], near: [노래]}
  - {id: echo, phrase: Echo, spoken: [에코], near: []}
scenes: [room]
"""
TONES = {"노바": 900, "에코": 2000, "노래": 3000}


class Clock(date):
    day = "2026-01-01"

    @classmethod
    def today(cls) -> "Clock":
        return cls.fromisoformat(cls.day)


@pytest.fixture(autouse=True)
def recordings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("RECORDINGS_DIR", str(tmp_path / "recordings"))
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setattr(recording_channel, "date", Clock)
    monkeypatch.setattr(Clock, "day", "2026-01-01")
    get_settings.cache_clear()
    (tmp_path / "recordings").mkdir()
    (tmp_path / "recordings" / "plan.yaml").write_text(PLAN, encoding="utf-8")
    yield tmp_path / "recordings"
    get_settings.cache_clear()


def wav(text: str, seconds: float = 2.0, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal(int(seconds * RATE)) * 0.001
    if text:
        start, length = int(0.5 * RATE), int((0.6 + 0.02 * seed) * RATE)
        samples[start:start + length] += 0.3 * np.sin(2 * np.pi * TONES[text] * np.arange(length) / RATE)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes((samples * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def send(number: int, body: bytes, **query: Any) -> Any:
    return client.put(f"/api/recordings/{number:032x}", params={"split": "train", "scene": "room", **query}, content=body)


def word(number: int, text: str, seed: int = 0, **query: Any) -> Any:
    kind = "near" if text == "노래" else "word"
    return send(number, wav(text, seed=seed), kind=kind, word="echo" if text == "에코" else "nova", text=text, **query)


def test_a_retry_returns_the_stored_take_and_another_recording_is_refused(recordings: Path) -> None:
    first = word(1, "노바")
    assert first.status_code == 200 and first.json()["day"] == "2026-01-01"
    Clock.day = "2026-01-02"
    assert word(1, "노바").json() == first.json()
    assert word(1, "노바", seed=3).status_code == 409
    assert len(list((recordings / "takes").glob("*.wav"))) == 1
    assert client.get(f"/api/recordings/{1:032x}/audio").content == wav("노바")
    progress = client.get("/api/recordings/plan").json()["progress"]
    assert next(item for item in progress if (item["kind"], item["word"], item["split"]) == ("word", "nova", "train"))["done"] == 1


def test_test_takes_need_another_day() -> None:
    assert word(1, "노바").status_code == 200
    assert word(2, "노바", seed=1, split="test").status_code == 409
    Clock.day = "2026-01-02"
    assert word(2, "노바", seed=1, split="test").status_code == 200


def test_delete_is_repeatable_and_useless_takes_are_refused(recordings: Path) -> None:
    word(1, "노바")
    assert [client.delete(f"/api/recordings/{1:032x}").status_code for _ in range(2)] == [204, 204]
    assert client.get(f"/api/recordings/{1:032x}/audio").status_code == 404
    assert send(2, b"noise", kind="background").status_code == 422
    assert send(2, wav("노바"), kind="word", word="nova", text="다른 말").status_code == 422
    assert send(2, b"0" * (5 * 1024 * 1024), kind="background").status_code == 413
    assert client.put("/api/recordings/..%2Fx", content=b"").status_code in (404, 405, 422)
    assert client.post("/api/recordings/export").status_code == 422
    (recordings / "plan.yaml").unlink()
    assert client.get("/api/recordings/plan").status_code == 404


def test_only_the_local_page_may_call_it(monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.get("/recorder/").status_code == 200
    assert client.get("/api/recordings/plan", headers={"Origin": "http://localhost:8000"}).status_code == 200
    assert client.get("/api/recordings/plan", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/recordings/plan", headers={"Host": "evil.example"}).status_code == 403
    monkeypatch.setenv("API_TOKEN", "secret")
    get_settings.cache_clear()
    assert client.get("/api/recordings/plan").status_code == 401


def record_everything() -> None:
    for index in range(10):
        word(index, "노바", seed=index)
        word(100 + index, "에코", seed=index)
        word(200 + index, "노래", seed=index)
    send(300, wav("", 7.0), kind="conversation")
    send(301, wav("", 5.0, seed=1), kind="background")
    Clock.day = "2026-01-02"
    word(400, "노바", seed=20, split="test")
    word(401, "에코", seed=20, split="test")
    send(402, wav("", 5.0, seed=2), kind="conversation", split="test")


def test_an_export_is_made_once_and_keeps_the_splits_apart() -> None:
    record_everything()
    first = client.post("/api/recordings/export").json()
    assert client.post("/api/recordings/export").json() == first
    root = Path(first["directory"])
    rows = {split: [json.loads(line) for line in (root / split / "nova" / "negative.jsonl").read_text().splitlines()] for split in ("train", "test")}
    assert len(rows["train"]) == 10 + 10 + 3 and len(rows["test"]) == 1
    assert all((root / "train" / "nova" / row["audio"]).is_file() for row in rows["train"])
    assert len(list((root / "test" / "conversation").iterdir())) == 1 and not (root / "test" / "segments").exists()
    word(403, "노바", seed=21, split="test")
    assert client.post("/api/recordings/export").json()["directory"] != first["directory"]


@pytest.mark.usefixtures("wakeword_front_end")
def test_the_export_trains_and_evaluates(tmp_path: Path) -> None:
    record_everything()
    root = Path(client.post("/api/recordings/export").json()["directory"])

    def sources(split: str, name: str) -> list[dict[str, str]]:
        return [{"name": "local_jsonl", "path": str(root / split / "nova" / f"{name}.jsonl")}]

    config = wakeword_config(tmp_path / "data", phrase="Nova", aliases=["노바"],
                             data={"positive": sources("train", "positive"), "negative": sources("train", "negative"),
                                   "background": [str(root / "train" / "background")], "validation": 0.3},
                             validation={"threshold": 0.5})
    built = pipeline_runner.build(config)
    result = built.run()
    assert result["stages"]["data"]["rows"]["train"]["positive"] == 7
    assert json.dumps(pipeline_runner.build(config).run()) == json.dumps(result)
    with pytest.raises(ValueError, match="not the phrase"):
        pipeline_runner.build({**config, "aliases": []}).run()
    evaluation = {"pipeline": {"recipe": "evaluation_wakeword", "name": "eval", "seed": 1, "output_dir": str(tmp_path / "output")},
                  "model": {"experiment": str(built.experiment.root)},
                  "data": {"positive": sources("test", "positive"), "negative": sources("test", "negative"),
                           "ambient": [str(root / "test" / "conversation")]}, "conditions": [None]}
    assert pipeline_runner.build(evaluation).run()["stages"]["report"]
