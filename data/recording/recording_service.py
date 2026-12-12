"""Takes judged, counted against the plan and exported as rows of the `wakeword` and `evaluation_wakeword` recipes."""

import io
import wave
import shutil
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from data.recording.recording_schema import ExportSummary, Goal, Kind, PlanStatus, Progress, RecordingPlan, Split, Take, TakeRequest
from core.file_store import sha256_file, sha256_json, staged_directory, write_jsonl
from data.recording.recording_store import RecordingStore

RATE = 16000
SEGMENT = 2 * RATE        # what one training window of the recipe covers: a longer negative would mostly go unread
FRAME = RATE // 50
QUIET = 0.004             # peak 20 ms RMS below this: nothing was said
CLIPPED, CLIPPED_SHARE = 0.999, 0.001
SPEECH_SHARE = 0.1        # a frame this loud against the loudest one belongs to the word
PAD = 2 * FRAME           # kept around the word
SHORT = {"word": (0.3, 4.0), "near": (0.3, 4.0), "conversation": (2.0, 61.0), "background": (2.0, 61.0)}
LEAST_SPEECH = 0.15
SPLITS: tuple[Split, ...] = ("train", "test")
EXPORT_VERSION = 1


class Rejected(ValueError):
    """The recording is no use: the reason is for the person to read."""


class Conflict(ValueError):
    """It contradicts what is already stored."""


def samples_of(wav: bytes) -> np.ndarray:
    """16 kHz mono 16-bit PCM samples in [-1, 1), or Rejected."""
    try:
        with wave.open(io.BytesIO(wav)) as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, RATE):
                raise Rejected("16kHz, 모노, 16비트 WAV 가 아닙니다")
            declared, raw = stream.getnframes(), stream.readframes(stream.getnframes())
    except (wave.Error, EOFError) as error:
        raise Rejected("WAV 파일이 아닙니다") from error
    if len(raw) != declared * 2 or not declared:
        raise Rejected("WAV 가 중간에 끊겼거나 비어 있습니다")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def loudness(samples: np.ndarray) -> np.ndarray:
    """Pure: RMS of every 20 ms."""
    frames = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME)
    return np.asarray(np.sqrt(np.mean(frames ** 2, axis=1)))


def speech_span(samples: np.ndarray) -> tuple[int, int]:
    """Pure: where the word starts and ends. The recipe takes a recording's end for the word's end."""
    level = loudness(samples)
    heard = np.flatnonzero(level >= max(float(level.max()) * SPEECH_SHARE, float(np.percentile(level, 10)) * 2, QUIET / 2))
    if not len(heard):
        return 0, len(samples)
    return max(0, int(heard[0]) * FRAME - PAD), min(len(samples), (int(heard[-1]) + 1) * FRAME + PAD)


def judged(samples: np.ndarray, kind: Kind) -> tuple[float, bool]:
    """Pure: the peak and whether speech touches an edge, or Rejected."""
    seconds, (least, most) = len(samples) / RATE, SHORT[kind]
    if not least <= seconds <= most:
        raise Rejected(f"{seconds:.1f}초입니다. {least:g}초에서 {most:g}초여야 합니다")
    peak = float(np.abs(samples).max())
    if peak == 0:
        raise Rejected("마이크에서 소리가 들어오지 않았습니다")
    if float(np.mean(np.abs(samples) >= CLIPPED)) > CLIPPED_SHARE:
        raise Rejected("소리가 너무 커서 잘렸습니다")
    if kind not in ("word", "near"):
        return peak, False
    if float(loudness(samples).max()) < QUIET:
        raise Rejected("말소리가 들리지 않습니다")
    start, end = speech_span(samples)
    if (end - start - 2 * PAD) / RATE < LEAST_SPEECH:
        raise Rejected("말소리가 너무 짧습니다")
    return peak, start == 0 or end == len(samples)


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(np.round(samples * 32768.0).clip(-32768, 32767).astype("<i2").tobytes())


class RecordingService:
    def __init__(self, store: RecordingStore) -> None:
        self.store = store

    def status(self) -> PlanStatus:
        plan, takes = self.store.plan(), self.store.all()
        progress: list[Progress] = []
        for split in SPLITS:
            for word in plan.words:
                said: list[tuple[Kind, Goal, list[str]]] = [("word", plan.word_takes, word.spoken), ("near", plan.near_takes, word.near)]
                for kind, goal, lines in said:
                    if not lines:
                        continue
                    done = sum((take.kind, take.split, take.word) == (kind, split, word.id) for take in takes)
                    progress.append(Progress(kind=kind, split=split, word=word.id, done=done, goal=getattr(goal, split),
                                             next_text=lines[done % len(lines)]))
            longs: list[tuple[Kind, Goal]] = [("conversation", plan.conversation_minutes), ("background", plan.background_minutes)]
            for kind, goal in longs:
                minutes = sum(take.seconds for take in takes if (take.kind, take.split) == (kind, split)) / 60
                progress.append(Progress(kind=kind, split=split, word=None, done=round(minutes, 2), goal=getattr(goal, split), next_text=""))
        return PlanStatus(words=plan.words, scenes=plan.scenes, progress=progress)

    def put(self, take_id: str, request: TakeRequest, wav: bytes, day: str) -> Take:
        """The same take again returns the stored one; another recording under its id is a Conflict."""
        plan = self.store.plan()
        self._planned(plan, request)
        samples = samples_of(wav)
        peak, touches = judged(samples, request.kind)
        take = Take(**request.model_dump(), id=take_id, day=day, sha256=hashlib.sha256(wav).hexdigest(),
                    seconds=len(samples) / RATE, peak=peak, touches_edge=touches)
        with self.store.lock():
            stored = self.store.find(take_id)
            if stored is not None:
                # the day is the server's clock: a retry after midnight is still the same take
                if stored.model_dump(exclude={"day"}) != take.model_dump(exclude={"day"}):
                    raise Conflict("같은 id 로 다른 녹음이 이미 저장돼 있습니다")
                return stored
            if any(other.day == day and other.split != take.split for other in self.store.all()):
                raise Conflict("오늘은 이미 다른 용도(학습용, 시험용)로 녹음했습니다. 시험용은 다른 날에 녹음합니다")
            self.store.save(take, wav)
        return take

    def _planned(self, plan: RecordingPlan, request: TakeRequest) -> None:
        if request.scene not in plan.scenes:
            raise Rejected(f"계획에 없는 환경입니다: {request.scene}")
        if request.kind in ("conversation", "background"):
            if request.word or request.text:
                raise Rejected("긴 녹음에는 낱말과 문장을 적지 않습니다")
            return
        word = next((word for word in plan.words if word.id == request.word), None)
        if word is None or request.text not in (word.spoken if request.kind == "word" else word.near):
            raise Rejected(f"계획에 없는 문장입니다: {request.text}")

    def delete(self, take_id: str) -> None:
        with self.store.lock():
            self.store.delete(take_id)

    def export(self) -> ExportSummary:
        """A directory named by what it holds, so the same takes and plan give the same directory, built once."""
        with self.store.lock():
            plan, takes = self.store.plan(), self.store.all()
            if not takes:
                raise Rejected("내보낼 녹음이 없습니다")
            key = sha256_json([EXPORT_VERSION, plan.model_dump(mode="json"), [take.model_dump(mode="json") for take in takes]])[:12]
            directory = self.store.root / "export" / key
            if not directory.is_dir():
                with staged_directory(directory) as staging:
                    for split in SPLITS:
                        self._export_split(plan, [take for take in takes if take.split == split], staging / split)
        return ExportSummary(directory=str(directory), takes=len(takes), words=[word.id for word in plan.words])

    def _export_split(self, plan: RecordingPlan, takes: list[Take], root: Path) -> None:
        """train: conversation cut into SEGMENT pieces, as negatives. test: kept whole, as ambient audio per hour."""
        clips: list[tuple[Take, dict[str, Any]]] = []
        segments: list[dict[str, Any]] = []
        for take in takes:
            source = self.store.audio(take)
            if sha256_file(source) != take.sha256:
                raise Conflict(f"{source.name} 파일이 저장된 뒤 바뀌었습니다")
            if take.kind in ("word", "near"):
                samples = samples_of(source.read_bytes())
                start, end = speech_span(samples)
                write_wav(root / "clips" / source.name, samples[start:end])
                clips.append((take, {"audio": f"../clips/{source.name}", "text": take.text}))
            elif take.kind == "conversation" and take.split == "train":
                samples = samples_of(source.read_bytes())
                for index in range(len(samples) // SEGMENT):
                    piece = samples[index * SEGMENT:(index + 1) * SEGMENT]
                    if not np.any(piece):
                        continue
                    name = f"{source.stem}-{index:02d}.wav"
                    write_wav(root / "segments" / name, piece)
                    segments.append({"audio": f"../segments/{name}"})
            else:
                (root / take.kind).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, root / take.kind / source.name)
        for word in plan.words:
            positive = [row for take, row in clips if take.kind == "word" and take.word == word.id]
            negative = [row for take, row in clips if not (take.kind == "word" and take.word == word.id)]
            (root / word.id).mkdir(parents=True, exist_ok=True)
            write_jsonl(root / word.id / "positive.jsonl", positive)
            write_jsonl(root / word.id / "negative.jsonl", [*negative, *segments])
