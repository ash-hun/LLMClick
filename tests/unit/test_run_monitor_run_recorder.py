"""`run_monitor`: the recorder passes reports on, measures the pace, and never stops or overwrites a run."""

import time
from pathlib import Path

import pytest

from core.progress_reporter import Cancelled, StateProgress
from core.run_recorder import RunRecorder
from core.run_record import RunRecord
from core import run_recorder

STAGES: dict[str, tuple[str, ...]] = {"data": (), "train": ("data",)}


def recorded(root: Path) -> RunRecord:
    return RunRecord.model_validate_json((root / "progress.json").read_text())


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_recorder, "WRITE_SECONDS", 0.02)
    monkeypatch.setattr(run_recorder, "HEARTBEAT_SECONDS", 0.05)


def test_reports_reach_the_reporter_and_the_file(tmp_path: Path) -> None:
    state = StateProgress()
    recorder = RunRecorder(state, tmp_path, "toy")
    recorder.begin("toy-1", STAGES)
    recorder.stage_started("train", tmp_path / "_stages" / "train-1")
    recorder.update(3, 10, "loss 1.0")
    time.sleep(0.2)
    record = recorded(tmp_path)
    assert (record.outcome, record.current, record.done, record.total, record.note) == ("running", "train", 3, 10, "loss 1.0")
    assert [(stage.name, stage.reads, stage.status) for stage in record.stages] == [("data", [], "pending"), ("train", ["data"], "running")]
    assert state.snapshot()["done"] == 3
    recorder.stage_finished("train", "done")
    recorder.end()
    assert recorded(tmp_path).outcome == "done" and recorded(tmp_path).ended_at is not None


def test_a_silent_stage_still_sends_heartbeats(tmp_path: Path) -> None:
    recorder = RunRecorder(StateProgress(), tmp_path, "toy")
    recorder.begin("toy-1", STAGES)
    recorder.stage_started("data", tmp_path)
    time.sleep(0.1)
    before = recorded(tmp_path)
    time.sleep(0.3)
    after = recorded(tmp_path)
    recorder.end()
    assert after.heartbeat_at > before.heartbeat_at and after.progressed_at == before.progressed_at


def test_the_pace_is_the_recent_one_and_starts_over_with_new_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(run_recorder, "monotonic", lambda: now[0])
    recorder = RunRecorder(StateProgress(), tmp_path, "toy")
    recorder.begin("toy-1", STAGES)
    recorder.stage_started("train", tmp_path)
    assert recorder.record is not None
    recorder.update(100, 1000)          # resumed at step 100
    now[0] = 500.0
    recorder.update(101, 1000)          # a slow first step
    for step in range(102, 102 + run_recorder.RATE_SAMPLES):
        now[0] += 2.0
        recorder.update(step, 1000)
    assert recorder.record.rate == pytest.approx(0.5)
    recorder.update(0, 40)              # an evaluation in between
    assert recorder.record.rate is None
    now[0] += 2.0
    recorder.update(162, 1000)
    assert recorder.record.rate == pytest.approx(0.5)
    recorder.update(0, 1000)
    assert recorder.record.rate is None
    recorder.end()


@pytest.mark.parametrize(("error", "outcome"), [(ValueError("bad row"), "failed"), (Cancelled("stop"), "cancelled"), (KeyboardInterrupt(), "cancelled")])
def test_how_a_run_ended(tmp_path: Path, error: BaseException, outcome: str) -> None:
    recorder = RunRecorder(StateProgress(), tmp_path, "toy")
    recorder.begin("toy-1", STAGES)
    recorder.stage_started("data", tmp_path)
    recorder.stage_finished("data", "failed")
    recorder.end(error)
    record = recorded(tmp_path)
    assert (record.outcome, record.current, record.stages[0].status) == (outcome, "data", outcome)
    assert record.error == ("ValueError: bad row" if outcome == "failed" else None)


def test_a_second_run_of_the_experiment_leaves_the_record_alone(tmp_path: Path) -> None:
    first, second, state = RunRecorder(StateProgress(), tmp_path, "toy"), RunRecorder(StateProgress(), tmp_path, "toy"), StateProgress()
    second.reporter = state
    first.begin("toy-1", STAGES)
    first.stage_started("train", tmp_path)
    first.update(7, 10)
    second.begin("toy-1", STAGES)
    second.stage_started("data", tmp_path)
    second.update(1, 2)
    second.end()
    first.end()
    assert recorded(tmp_path).done == 7 and state.snapshot()["done"] == 1


def test_a_record_that_cannot_be_written_does_not_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(path: Path) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(run_recorder, "atomic_path", full)
    state = StateProgress()
    recorder = RunRecorder(state, tmp_path, "toy")
    recorder.begin("toy-1", STAGES)
    recorder.stage_started("data", tmp_path)
    recorder.update(1, 2)
    recorder.end()
    assert state.snapshot()["done"] == 1 and not (tmp_path / "progress.json").exists()
