"""Writes a run's progress to `progress.json` from a thread of its own, so any process can watch it and none slows it."""

import threading
from typing import IO
from time import monotonic, sleep
from pathlib import Path
from collections import deque
from datetime import UTC, datetime

from core.progress_reporter import Cancelled, Progress
from core.config.experiment_store import PROGRESS, PROGRESS_LOCK
from core.run_record import RunRecord, StageRecord
from core.file_store import atomic_path, try_locked
from core.logger import get_logger

logger = get_logger(__name__)
WRITE_SECONDS = 1.0
HEARTBEAT_SECONDS = 10.0
RATE_SAMPLES = 60
ERROR_LENGTH = 2000
LOCK_ATTEMPTS = 3           # a reader asking whether the last run is alive holds the lock for an instant


class RunRecorder(Progress):
    """Passes every report on to `reporter` and keeps a record of it. The record is a view of the run, never a part
    of it: when it cannot be written the run goes on. A second run of an experiment that is already being recorded
    records nothing, so it does not overwrite the progress of the first."""

    def __init__(self, reporter: Progress, root: Path, recipe: str) -> None:
        self.reporter = reporter
        self.root = root
        self.recipe = recipe
        self.guard = threading.Lock()
        self.record: RunRecord | None = None
        self.lock: IO[str] | None = None
        # (when, done) by `total`: an evaluation in the middle of training counts to a total of its own, and must not
        # make the pace of the training start over
        self.samples: dict[int | None, deque[tuple[float, int]]] = {}
        self.changed = False
        self.written = 0.0
        self.unwritable = False

    def begin(self, experiment: str, stages: dict[str, tuple[str, ...]]) -> None:
        self.reporter.begin(experiment, stages)
        try:
            for _ in range(LOCK_ATTEMPTS):
                self.lock = try_locked(self.root / PROGRESS_LOCK)
                if self.lock is not None:
                    break
                sleep(0.05)
        except OSError as error:
            logger.warning("progress_not_recorded", experiment=experiment, reason=str(error))
            return
        if self.lock is None:
            logger.info("progress_not_recorded", experiment=experiment, reason="another run of this experiment is recorded")
            return
        now = datetime.now(UTC)
        self.record = RunRecord(experiment=experiment, recipe=self.recipe, started_at=now, heartbeat_at=now, progressed_at=now,
                                stages=[StageRecord(name=name, reads=list(reads)) for name, reads in stages.items()])
        self._write()
        self.finished = threading.Event()
        self.writer = threading.Thread(target=self._keep_writing, name="run-recorder", daemon=True)
        self.writer.start()

    def stage_started(self, stage: str, directory: Path) -> None:
        self.reporter.stage_started(stage, directory)
        with self.guard:
            if self.record is None:
                return
            started = self.record.stage(stage)
            started.status, started.directory, started.started_at = "running", str(directory), datetime.now(UTC)
            self.record.current = stage
            self.samples.clear()
            self._progressed(0, None, "")

    def stage_blocked(self) -> None:
        self.reporter.stage_blocked()
        with self.guard:
            if self.record is not None:
                self._progressed(0, None, "")
                self.record.outcome = "waiting"

    def update(self, done: int, total: int | None = None, note: str = "") -> None:
        self.reporter.update(done, total, note)
        with self.guard:
            if self.record is not None:
                self._progressed(done, total, note)

    def stage_finished(self, stage: str, status: str) -> None:
        self.reporter.stage_finished(stage, status)
        with self.guard:
            if self.record is None:
                return
            finished = self.record.stage(stage)
            finished.status = "cached" if status == "cached" else "done" if status == "done" else "failed"
            finished.ended_at = datetime.now(UTC)
            self.record.outcome, self.changed = "running", True

    def end(self, error: BaseException | None = None) -> None:
        try:
            if self.record is not None:
                self.finished.set()
                self.writer.join()
                self._close(self.record, error)
                self._write()
                self.record = None
        finally:
            if self.lock is not None:
                self.lock.close()
                self.lock = None
            self.reporter.end(error)

    def _close(self, record: RunRecord, error: BaseException | None) -> None:
        record.ended_at = datetime.now(UTC)
        if error is None:
            record.outcome, record.current = "done", None
        elif isinstance(error, (Cancelled, KeyboardInterrupt)):
            record.outcome = "cancelled"
            for stage in record.stages:
                stage.status = "cancelled" if stage.status == "failed" else stage.status
        else:
            record.outcome, record.error = "failed", f"{type(error).__name__}: {error}"[:ERROR_LENGTH]

    def _progressed(self, done: int, total: int | None, note: str) -> None:
        record, now = self.record, monotonic()
        assert record is not None
        samples = self.samples.setdefault(total, deque(maxlen=RATE_SAMPLES))
        if samples and done < samples[-1][1]:
            samples.clear()   # the same amount of work again, from the start
        # one sample a second at most: a fast loop would otherwise measure its pace over a few milliseconds
        if not samples or now - samples[-1][0] >= WRITE_SECONDS:
            samples.append((now, done))
        (since, first), (until, last) = samples[0], samples[-1]
        record.rate = (last - first) / (until - since) if last > first else None
        record.done, record.total, record.note, record.outcome = done, total, note, "running"
        record.progressed_at, self.changed = datetime.now(UTC), True

    def _keep_writing(self) -> None:
        while not self.finished.wait(WRITE_SECONDS):
            if self.changed or monotonic() - self.written >= HEARTBEAT_SECONDS:
                self._write()

    def _write(self) -> None:
        with self.guard:
            assert self.record is not None
            self.record.heartbeat_at = datetime.now(UTC)
            text = self.record.model_dump_json(indent=2)
            self.changed, self.written = False, monotonic()
        try:
            with atomic_path(self.root / PROGRESS) as temporary:
                temporary.write_text(text + "\n")
            self.unwritable = False
        except OSError as error:
            if not self.unwritable:   # once, not every second
                logger.warning("progress_not_recorded", experiment=self.root.name, reason=str(error))
            self.unwritable = True
