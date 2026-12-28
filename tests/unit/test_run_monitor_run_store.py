"""`run_monitor`: a run's state, order, metrics and log as read back from its files."""

import json
import os
import fcntl
from pathlib import Path
from datetime import UTC, datetime, timedelta

import pytest

from core.run_record import RunRecord, StageRecord
from core.api.run_store import LAST_STAGES, RunStore
from core.api import run_store
from core.config.experiment_store import DONE, PROGRESS_LOCK
from core.recipe_registry import catalogue
from core.file_store import try_locked

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


def add(root: Path, name: str, silent: float = 0, **fields: object) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "manifest.json").write_text(json.dumps({"key": name, "recipe": "toy", "stages": {}}))
    seen = NOW - timedelta(seconds=silent)
    record = RunRecord(experiment=name, recipe="toy", stages=[StageRecord(name="train", reads=[], status="running", directory="elsewhere/_stages/train-1",
                                                                          started_at=NOW - timedelta(minutes=5))],
                       started_at=NOW - timedelta(minutes=9), heartbeat_at=seen, progressed_at=seen, current="train")
    (root / name / "progress.json").write_text(record.model_copy(update=fields).model_dump_json())


def store(root: Path) -> RunStore:
    return RunStore(root, lambda: NOW)


def test_states_and_order(tmp_path: Path) -> None:
    add(tmp_path, "ended", outcome="done", ended_at=NOW - timedelta(hours=1))
    add(tmp_path, "killed", silent=61)
    add(tmp_path, "alive", silent=59, done=40, total=100, rate=0.5)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "manifest.json").write_text('{"key": "old", "recipe": "toy", "stages": {"data": {"directory": "x", "outputs": {}}}}')
    runs = {run.experiment: run for run in store(tmp_path).all(10)}
    assert {name: run.state for name, run in runs.items()} == {"alive": "running", "ended": "done", "killed": "lost", "old": "unrecorded"}
    assert runs["alive"].remaining_seconds == 120 and runs["killed"].remaining_seconds is None
    assert store(tmp_path).all(1)[0].experiment == "alive"
    detail = store(tmp_path).detail("alive")
    assert (detail.elapsed_seconds, detail.seconds_since_progress) == (300, 59)
    assert [node.state for node in store(tmp_path).detail("old").stages.nodes] == ["done"]


def test_an_old_run_is_finished_when_its_last_stage_is(tmp_path: Path) -> None:
    for name, stages in (("whole", ["data", "train", "validate"]), ("part", ["data", "train"])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps({"key": name, "recipe": "toy", "stages": dict.fromkeys(stages, {})}))
    config = tmp_path / "whole" / "config.yaml"
    config.write_text("name: whole")
    os.utime(config, (NOW.timestamp(), NOW.timestamp()))
    assert store(tmp_path).summary("whole").started_at == NOW and store(tmp_path).summary("part").started_at is None
    add(tmp_path, "broken", outcome="failed", ended_at=NOW)
    assert {run.experiment: run.finished for run in store(tmp_path).all(10)} == {"whole": True, "part": False, "broken": False}
    assert {recipe["stages"][-1] for recipe in catalogue().values()} == LAST_STAGES


def test_a_process_that_is_gone_is_told_from_one_that_is_silent(tmp_path: Path) -> None:
    for name in ("gone", "hung"):
        add(tmp_path, name, silent=30)
    (tmp_path / "gone" / PROGRESS_LOCK).touch()
    held = try_locked(tmp_path / "hung" / PROGRESS_LOCK)
    assert {run.experiment: run.state for run in store(tmp_path).all(10)} == {"gone": "died", "hung": "running"}
    add(tmp_path, "silent", silent=61)
    with (tmp_path / "silent" / PROGRESS_LOCK).open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        assert store(tmp_path).summary("silent").state == "lost"
    assert held is not None
    held.close()
    detail = store(tmp_path).detail("gone")
    assert detail.ended_at == NOW - timedelta(seconds=30) and [node.state for node in detail.stages.nodes] == ["died"]


@pytest.mark.parametrize(("quiet", "fields", "stalled"), [
    (181, {"rate": 1.0}, True), (179, {"rate": 1.0}, False), (400, {"rate": 0.02}, False), (501, {"rate": 0.02}, True),
    (9999, {"rate": None}, False), (9999, {"rate": 1.0, "done": 100}, False)])
def test_stalled_is_measured_against_the_pace(tmp_path: Path, quiet: int, fields: dict[str, object], stalled: bool) -> None:
    add(tmp_path, "run", **{"done": 40, "total": 100, "progressed_at": NOW - timedelta(seconds=quiet), **fields})
    run = store(tmp_path).summary("run")
    assert (run.state, run.stalled) == ("running", stalled)


def test_requests_that_went_well_are_left_out_of_the_log(tmp_path: Path) -> None:
    add(tmp_path, "run")
    request = 'HTTP Request: GET https://huggingface.co/x "HTTP/1.1 {}"'
    lines = ["stage_started", request.format("200 OK"), request.format("404 Not Found"), request.format("429 Too Many Requests")]
    (tmp_path / "run" / "pipeline.log").write_text("\n".join(lines) + "\n")
    log = store(tmp_path).log("run", 10)
    assert (log.lines, log.hidden) == ([lines[0], lines[3]], 2)
    assert store(tmp_path).log("run", 10, http=True).lines == lines


def test_stages_of_an_old_run_stand_in_the_order_they_finished(tmp_path: Path) -> None:
    (tmp_path / "old").mkdir()
    stages = {name: {"directory": f"output/_stages/{name}-1", "outputs": {}} for name in ("prompts", "seeds", "select")}
    (tmp_path / "old" / "manifest.json").write_text(json.dumps({"key": "old", "recipe": "toy", "stages": stages}))
    for when, name in enumerate(("seeds", "prompts", "select")):
        marker = tmp_path / "_stages" / f"{name}-1" / DONE
        marker.parent.mkdir(parents=True)
        marker.write_text("{}")
        os.utime(marker, (when, when))
    assert [node.id for node in store(tmp_path).detail("old").stages.nodes] == ["seeds", "prompts", "select"]


def test_a_record_of_another_shape_counts_as_none(tmp_path: Path) -> None:
    add(tmp_path, "run")
    (tmp_path / "run" / "progress.json").write_text('{"version": 9}')
    assert store(tmp_path).summary("run").state == "unrecorded"


@pytest.mark.parametrize("name", ["..", ".", "", "a/b", "_stages"])
def test_only_experiments_exist(tmp_path: Path, name: str) -> None:
    root = tmp_path / "output"
    add(root, "run")
    (tmp_path / "manifest.json").write_text("{}")
    assert store(root).exists("run") and not store(root).exists(name)


def test_metrics_continue_and_start_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add(tmp_path, "run")
    log = tmp_path / "_stages" / "train-1" / "training.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"step": 1, "loss": 2.0}\n{"step": 2, "loss": NaN}\n{"step": 3, "lo')
    first = store(tmp_path).metrics("run", 0)
    assert first.points == [{"step": 1, "loss": 2.0}, {"step": 2, "loss": None}] and not first.more
    log.write_text(log.read_text() + 'ss": 1.0}\n')
    assert store(tmp_path).metrics("run", first.offset).points == [{"step": 3, "loss": 1.0}]
    log.write_text('{"step": 1, "loss": 5.0}\n')   # a resumed training rewrote it, shorter
    again = store(tmp_path).metrics("run", first.offset)
    assert again.reset and again.points == [{"step": 1, "loss": 5.0}]
    monkeypatch.setattr(run_store, "METRICS_BYTES", 30)
    log.write_text('{"step": 1, "loss": 5.0}\n{"step": 2, "loss": 4.0}\n')
    part = store(tmp_path).metrics("run", 0)
    assert part.more and [point["step"] for point in part.points] == [1]
    assert [point["step"] for point in store(tmp_path).metrics("run", part.offset).points] == [2]


def test_the_log_is_its_last_whole_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add(tmp_path, "run")
    assert store(tmp_path).log("run", 5).lines == []
    (tmp_path / "run" / "pipeline.log").write_text("first line\nsecond\nthird\n")
    assert store(tmp_path).log("run", 2).lines == ["second", "third"]
    monkeypatch.setattr(run_store, "LOG_BYTES", 16)
    assert store(tmp_path).log("run", 5).lines == ["second", "third"]


def test_labels_and_the_group_guessed_without_them(tmp_path: Path) -> None:
    configs = {"route-a-00000001": "recipe: data_toy", "route-a-00000002": "recipe: data_toy",
               "route-new-00000003": "{task_type: Evaluation, category: Routing}", "route-new-00000004": "{task_type: Evaluation}",
               "broken-00000005": "{task_type: Nonsense, category: Routing}"}
    for name, text in configs.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps({"key": name, "recipe": "data_toy", "stages": {}}))
        (tmp_path / name / "config.yaml").write_text(text)
    runs = {run.experiment: (run.group, run.task_type, run.organization) for run in store(tmp_path).all(10)}
    assert runs == {"route-a-00000001": ("route-a", "Generate Data", None), "route-a-00000002": ("route-a", "Generate Data", None),
                    "route-new-00000003": ("Routing", "Evaluation", None), "route-new-00000004": ("None", "Evaluation", None),
                    "broken-00000005": ("None", "Generate Data", None)}
