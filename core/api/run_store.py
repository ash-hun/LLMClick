"""The runs under one output directory, read from the files they leave there; nothing here writes."""

import re
import json
import math
from typing import Any
from pathlib import Path
from datetime import UTC, datetime
from collections.abc import Callable

from pydantic import ValidationError

from core.api.api_schema import Graph, GraphEdge, GraphNode, ListedRun, RunDetail, RunLog, RunMetrics, RunState, RunSummary
from core.config.experiment_store import DONE, PROGRESS, PROGRESS_LOCK, STORE, TRAINING_LOG, labels_in, read_config
from core.api.experiment_graph import ExperimentGraph
from core.api.experiment_groups import groups
from core.config.config_schema import task_type_of
from core.run_record import RunRecord, StageRecord
from core.api.stage_graph import stage_graph
from core.file_store import is_locked, read_json

LOST_SECONDS = 60          # six missed heartbeats
SILENT_SECONDS = 25        # two: long enough to ask whether the process is still there
STALLED_SECONDS = 180      # a checkpoint or an evaluation may take this long without a report
STALLED_UNITS = 10         # and slow work this many times its usual pace
# a request that went well, or asked the Hub for an optional file; a 429 or a 500 stays in the log
HTTP = re.compile(r'HTTP Request: .*HTTP/[\d.]+ (?:[123]\d\d|404)\b')
METRICS_BYTES = 1 << 20
LOG_BYTES = 256 << 10
ACTIVE = {"running", "waiting"}
UNFILED = "None"   # as the page shows an experiment without a category
LAST_STAGES = {"select", "validate", "report"}   # every recipe ends in one of them


def now() -> datetime:
    return datetime.now(UTC)


def finite(value: Any) -> float | None:
    """JSON has no NaN or infinity, but a training log may."""
    return float(value) if isinstance(value, int | float) and math.isfinite(value) else None


class RunStore:
    def __init__(self, root: Path, clock: Callable[[], datetime] = now) -> None:
        self.root = root
        self.clock = clock
        self.graph = ExperimentGraph(root)
        self.manifests: dict[Path, tuple[int, dict[str, Any]]] = {}
        self.configs: dict[Path, tuple[int, dict[str, Any]]] = {}

    def all(self, limit: int) -> list[ListedRun]:
        """Active runs first, then the latest."""
        names = [path.parent.name for path in self.root.glob("*/manifest.json")]
        guessed = groups({name: self.graph.sources(name).experiments for name in names if "task_type" not in self.config(name)})
        summaries = [self.summary(name) for name in names]
        runs = [ListedRun(**run.model_dump(), group=guessed.get(run.experiment) or run.category or UNFILED) for run in summaries]
        oldest = datetime.min.replace(tzinfo=UTC)
        return sorted(runs, key=lambda run: (run.state in ACTIVE, run.ended_at or run.started_at or oldest), reverse=True)[:limit]

    def exists(self, experiment: str) -> bool:
        return experiment not in {"", ".", ".."} and "/" not in experiment and (self.root / experiment / "manifest.json").is_file()

    def summary(self, experiment: str) -> RunSummary:
        record = self._record(experiment)
        if record is None:
            manifest = self.manifest(experiment)
            return RunSummary(experiment=experiment, recipe=str(manifest.get("recipe", "")), state="unrecorded",
                              **self._labels(experiment, str(manifest.get("recipe", ""))),
                              started_at=self._changed(experiment, "config.yaml"), ended_at=self._changed(experiment, "manifest.json"),
                              finished=not LAST_STAGES.isdisjoint(manifest.get("stages", {})))
        state = self._state(record)
        ended = record.heartbeat_at if state == "died" else record.ended_at
        remaining = (record.total - record.done) / record.rate if state == "running" and record.total and record.rate else None
        return RunSummary(experiment=experiment, recipe=record.recipe, **self._labels(experiment, record.recipe), state=state, current=record.current, done=record.done, total=record.total,
                          remaining_seconds=remaining, finished=state == "done", stalled=state == "running" and self._stalled(record), started_at=record.started_at, ended_at=ended)

    def detail(self, experiment: str) -> RunDetail:
        summary, record = self.summary(experiment), self._record(experiment)
        common = {**summary.model_dump(), "has_metrics": self._training_log(experiment) is not None, "experiments": self._neighbours(experiment, summary.state)}
        if record is None:   # what a stage read was not recorded: these stages stand side by side, without edges
            graph = stage_graph(summary.recipe, [StageRecord(name=name, reads=[], status="done") for name in self._finished_stages(experiment)])
            for column, node in enumerate(graph.nodes):
                node.column = column
            return RunDetail(**common, stages=graph)
        began = record.started_at
        if record.ended_at is None and record.current is not None:
            began = record.stage(record.current).started_at or began
        until = record.ended_at or (self.clock() if summary.state in ACTIVE else record.heartbeat_at)
        graph = stage_graph(record.recipe, record.stages)
        if summary.state not in ACTIVE:   # nobody was left to say that the stage stopped too
            for node in graph.nodes:
                node.state = summary.state if node.state == "running" else node.state
                for member in node.members:
                    member.state = summary.state if member.state == "running" else member.state
        return RunDetail(**common, note=record.note, error=record.error, rate=record.rate, elapsed_seconds=(until - began).total_seconds(),
                         seconds_since_progress=(self.clock() - record.progressed_at).total_seconds(),
                         seconds_since_heartbeat=(self.clock() - record.heartbeat_at).total_seconds(), stages=graph)

    def metrics(self, experiment: str, offset: int) -> RunMetrics:
        """The complete lines after `offset`, a bounded number of bytes at a time. A resumed training rewrites its log,
        so an offset that is past the end or inside a line belongs to the old one: reading starts over."""
        path = self._training_log(experiment)
        if path is None:
            return RunMetrics(points=[], offset=0, more=False, reset=offset > 0)
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start = offset if offset <= size else 0
            if start:
                stream.seek(start - 1)
                start = start if stream.read(1) == b"\n" else 0
            stream.seek(start)
            chunk = stream.read(METRICS_BYTES)
        complete = chunk[:chunk.rfind(b"\n") + 1]   # the last line may still be being written
        points = [{key: finite(value) for key, value in json.loads(line).items()} for line in complete.splitlines() if line.strip()]
        return RunMetrics(points=points, offset=start + len(complete), more=bool(complete) and start + len(chunk) < size, reset=start != offset)

    def log(self, experiment: str, lines: int, http: bool = False) -> RunLog:
        path = self.root / experiment / "pipeline.log"
        if not path.is_file():
            return RunLog(lines=[])
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - LOG_BYTES))
            text = stream.read().decode(errors="replace")
        found = text.splitlines()[1 if size > LOG_BYTES else 0:]   # the first line of a tail is cut
        kept = found if http else [line for line in found if not HTTP.search(line)]
        return RunLog(lines=kept[-lines:], hidden=len(found) - len(kept))

    def _changed(self, experiment: str, name: str) -> datetime | None:
        """A run writes its config once, when it first starts, and its manifest after every stage."""
        path = self.root / experiment / name
        return datetime.fromtimestamp(path.stat().st_mtime, UTC) if path.is_file() else None

    def _state(self, record: RunRecord) -> RunState:
        silent = (self.clock() - record.heartbeat_at).total_seconds()
        if record.outcome not in ACTIVE or silent <= SILENT_SECONDS:
            return record.outcome
        lock = self.root / record.experiment / PROGRESS_LOCK
        if lock.is_file() and not is_locked(lock):
            return "died"
        return "lost" if silent > LOST_SECONDS else record.outcome

    def _stalled(self, record: RunRecord) -> bool:
        """Work of unknown pace, or that is finished and being saved, is never called stalled."""
        if not record.rate or record.total is None or record.done >= record.total:
            return False
        return (self.clock() - record.progressed_at).total_seconds() > max(STALLED_SECONDS, STALLED_UNITS / record.rate)

    def _record(self, experiment: str) -> RunRecord | None:
        try:
            return RunRecord.model_validate_json((self.root / experiment / PROGRESS).read_bytes())
        except (FileNotFoundError, ValidationError):   # never recorded, or by a version that wrote another shape
            return None

    def manifest(self, experiment: str) -> dict[str, Any]:
        path = self.root / experiment / "manifest.json"
        changed = path.stat().st_mtime_ns
        if path not in self.manifests or self.manifests[path][0] != changed:
            self.manifests[path] = (changed, read_json(path))
        return self.manifests[path][1]

    def _finished_stages(self, experiment: str) -> list[str]:
        """In the order they finished: the manifest keeps them by name."""
        stages = self.manifest(experiment).get("stages", {})

        def finished(name: str) -> float:
            marker = self.root / STORE / Path(stages[name].get("directory", "")).name / DONE
            return marker.stat().st_mtime if marker.is_file() else math.inf

        return sorted(stages, key=finished)

    def config(self, experiment: str) -> dict[str, Any]:
        path = self.root / experiment / "config.yaml"
        changed = path.stat().st_mtime_ns if path.is_file() else 0
        if path not in self.configs or self.configs[path][0] != changed:
            self.configs[path] = (changed, read_config(path))
        return self.configs[path][1]

    def _labels(self, experiment: str, recipe: str) -> dict[str, Any]:
        labels = labels_in(self.config(experiment))
        return {"organization": labels.organization if "organization" in labels.model_fields_set else None,
                "category": labels.category, "task_type": labels.task_type or task_type_of(recipe)}

    def _training_log(self, experiment: str) -> Path | None:
        record = self._record(experiment)
        directories = [stage.directory for stage in record.stages] if record is not None else \
            [stage.get("directory") for stage in self.manifest(experiment).get("stages", {}).values()]
        # only the name is used: a stage directory is always in this store, whatever path the file claims
        logs = [self.root / STORE / Path(directory).name / TRAINING_LOG for directory in directories if directory]
        return next((log for log in logs if log.is_file()), None)

    def _neighbours(self, experiment: str, state: RunState) -> Graph:
        sources, readers = self.graph.sources(experiment), self.graph.readers(experiment)
        if not (sources.experiments or sources.files or readers):
            return Graph()

        def node(name: str, column: int) -> GraphNode:
            return GraphNode(id=name, label=name, kind="experiment", state=self.summary(name).state, column=column)

        nodes = [node(name, 0) for name in sources.experiments]
        nodes += [GraphNode(id=file, label=Path(file).name, kind="file", column=0) for file in sources.files]
        reads = [GraphEdge(source=source.id, target=experiment) for source in nodes]
        nodes.append(GraphNode(id=experiment, label=experiment, kind="experiment", state=state, column=1 if nodes else 0))
        after = nodes[-1].column + 1
        return Graph(nodes=nodes + [node(name, after) for name in readers],
                     edges=reads + [GraphEdge(source=experiment, target=name) for name in readers])
