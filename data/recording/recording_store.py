"""Takes on disk: one WAV and one JSON per take, the JSON written last so a take exists whole or not at all."""

from pathlib import Path
from collections.abc import Iterator
from contextlib import contextmanager

import yaml

from data.recording.recording_schema import RecordingPlan, Take
from core.file_store import atomic_path, locked, read_json, write_json


class RecordingStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @contextmanager
    def lock(self) -> Iterator[None]:
        with locked(self.root / ".lock"):
            yield

    def plan(self) -> RecordingPlan:
        path = self.root / "plan.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist; copy configs/recording/wake.yaml there and edit it")
        return RecordingPlan.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def audio(self, take: Take) -> Path:
        # the content is in the name: a re-recorded take is a new input to the recipes
        return self.root / "takes" / f"{take.id}-{take.sha256[:12]}.wav"

    def find(self, take_id: str) -> Take | None:
        path = self.root / "takes" / f"{take_id}.json"
        return Take.model_validate(read_json(path)) if path.is_file() else None

    def all(self) -> list[Take]:
        return [Take.model_validate(read_json(path)) for path in sorted((self.root / "takes").glob("*.json"))]

    def save(self, take: Take, wav: bytes) -> None:
        with atomic_path(self.audio(take)) as temporary:
            temporary.write_bytes(wav)
        write_json(self.root / "takes" / f"{take.id}.json", take.model_dump(mode="json"))

    def delete(self, take_id: str) -> None:
        (self.root / "takes" / f"{take_id}.json").unlink(missing_ok=True)
        for path in (self.root / "takes").glob(f"{take_id}-*.wav"):
            path.unlink(missing_ok=True)
