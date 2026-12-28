"""Request and response bodies of the API; the config itself is the recipe's schema (core.config.config_schema.BaseConfig)."""

from typing import Any, Literal
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.config.config_schema import Organization, TaskType

EXAMPLE_CONFIG: dict[str, Any] = {"pipeline": {"recipe": "llm_sft", "name": "sft-qwen3.5-0.8b", "organization": "Personal", "category": "Chat model",
                                               "task_type": "Model Tuning", "seed": 20260920, "output_dir": "./output"},
                                  "model": {"architecture": "hybrid", "name": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"},
                                  "data": {"sources": [{"name": "local_jsonl", "path": "samples/llm_sft.jsonl"}], "validation": 0.1},
                                  "training": {"epochs": 1, "lr": 1.0e-5, "batch_size": 4, "accumulation": 2, "max_length": 512, "max_steps": 4},
                                  "validation": {"max": {"loss": 5.0}}}
EXAMPLE_PLAN: dict[str, Any] = {"recipe": "llm_sft", "experiment": "sft-qwen3.5-0.8b-14fc97a0", "directory": "output/sft-qwen3.5-0.8b-14fc97a0",
                              "stages": ["data", "train", "validate"]}


class ConfigSummary(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"valid": True, **EXAMPLE_PLAN, "config": EXAMPLE_CONFIG}]})
    valid: bool = Field(default=True, description="Always true here: an invalid config is a 422 instead")
    recipe: str = Field(description="The recipe the config names (`pipeline.recipe`)")
    experiment: str = Field(description="Experiment key: the config's name and a hash of what decides its result")
    directory: str = Field(description="Where the experiment's files go")
    stages: list[str] = Field(description="Stages a run would execute or reuse, in order")
    config: dict[str, Any] = Field(description="The config with every default filled in")


class JobRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"config_path": "configs/llm/sft.yaml"}, {"config": EXAMPLE_CONFIG}]})
    config_path: str | None = Field(default=None, description="YAML path on the server, relative to the working directory")
    config: dict[str, Any] | None = Field(default=None, description="Inline config with the same shape as the YAML")

    @model_validator(mode="after")
    def _one_source(self) -> "JobRequest":
        if (self.config_path is None) == (self.config is None):
            raise ValueError("Give exactly one of config_path or config")
        return self


class EvaluationSummary(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "experiment": "sft-qwen3.5-0.8b-benchmarks-e7b8dffd", "recipe": "evaluation_benchmark",
        "directory": "output/sft-qwen3.5-0.8b-benchmarks-e7b8dffd", "report": "output/sft-qwen3.5-0.8b-benchmarks-e7b8dffd/report/report.json",
        "model": {"experiment": "output/sft-qwen3.5-0.8b-14fc97a0", "checkpoint": "validate", "recipe": "llm_sft"},
        "scores": {"arc_easy": 0.41}, "contamination": None}]})
    experiment: str = Field(description="The evaluation experiment's key")
    recipe: str = Field(description="The evaluation recipe that wrote the report")
    directory: str = Field(description="The evaluation experiment's directory")
    report: str = Field(description="Path of report.json")
    model: dict[str, Any] = Field(description="The evaluated model (experiment, checkpoint, recipe), or the runs of a comparison")
    scores: dict[str, Any] = Field(description="The headline numbers; the report holds everything")
    contamination: dict[str, Any] | None = None


class JobResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "job_id": "sft-qwen3.5-0.8b-14fc97a0-1f2e3d", "status": "running", **EXAMPLE_PLAN,
        "progress": {"stage": "train", "done": 2, "total": 4, "note": "loss 1.9831"}, "device_slot": 0, "result": None, "error": None}]})
    job_id: str = Field(description="The experiment key plus a hash of the stages run: the same request gives the same job")
    status: str = Field(description="pending, running, done, failed, cancelled or interrupted")
    recipe: str = Field(description="The recipe the config names")
    experiment: str = Field(description="Experiment key")
    directory: str = Field(description="Where the experiment's files go")
    stages: list[str] = Field(description="Stages this job runs or reuses, in order")
    progress: dict[str, Any] = Field(description="The running stage and how far it is")
    device_slot: int | None = Field(default=None, description="Which worker, and so which accelerator, ran the job")
    result: dict[str, Any] | None = Field(default=None, description="Every stage's outputs, once the job is done")
    error: str | None = Field(default=None, description="Why the job failed")


RunState = Literal["running", "waiting", "done", "failed", "cancelled", "died", "lost", "unrecorded"]


class RunSummary(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "experiment": "sft-qwen3.5-0.8b-14fc97a0", "recipe": "llm_sft", "organization": "Personal", "category": "Chat model",
        "task_type": "Model Tuning", "state": "running", "current": "train", "done": 198, "total": 320,
        "remaining_seconds": 1080.0, "started_at": "2026-12-28T05:02:11Z", "ended_at": None}]})
    experiment: str = Field(description="Experiment key")
    recipe: str = Field(description="The recipe the config names")
    organization: Organization | None = Field(description="Null for an experiment from before the labels")
    category: str | None = Field(description="The work it belongs to, as its config says")
    task_type: TaskType
    state: RunState = Field(description="died: its process is gone without having said how it ended; lost: said to be running, but silent for a minute; unrecorded: ran before runs were recorded")
    current: str | None = Field(default=None, description="The running stage, or the one a stopped run was in")
    done: int = Field(default=0, description="Finished units of the current stage")
    total: int | None = Field(default=None, description="All units of the current stage, when it says")
    remaining_seconds: float | None = Field(default=None, description="For the current stage, at its latest pace")
    finished: bool = Field(default=False, description="Whether it built what it was started for; known of an unrecorded run too, by the result of its recipe's last stage")
    stalled: bool = Field(default=False, description="Alive, but far longer without progress than its pace explains")
    started_at: datetime | None = None
    ended_at: datetime | None = None


class ListedRun(RunSummary):
    group: str = Field(description="Its category, or `None`; for an experiment from before the labels, a guess from what it reads and its name")


class GraphMember(BaseModel):
    id: str
    state: str


class GraphNode(BaseModel):
    id: str
    label: str
    kind: Literal["stage", "experiment", "file"]
    state: str | None = Field(default=None, description="A stage's status or an experiment's state; none for a file")
    description: str | None = Field(default=None, description="What a stage does, in a sentence")
    column: int = Field(description="Position from left to right: after everything it reads")
    members: list[GraphMember] = Field(default=[], description="The stages one node stands for (`score:gsm8k`, `score:mmlu`, ...)")


class GraphEdge(BaseModel):
    source: str
    target: str


class Graph(BaseModel):
    nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []


class RunDetail(RunSummary):
    note: str = Field(default="", description="What the current stage says it is doing")
    error: str | None = Field(default=None, description="Why the run failed")
    rate: float | None = Field(default=None, description="Units per second, over the latest reports")
    elapsed_seconds: float | None = Field(default=None, description="Of the current stage while it runs, of the whole run once it ended")
    seconds_since_progress: float | None = None
    seconds_since_heartbeat: float | None = None
    has_metrics: bool = Field(description="Whether a stage of this run logs its training steps")
    stages: Graph = Field(description="The run's stages and what each reads")
    experiments: Graph = Field(description="The experiments and files this one reads, and the experiments that read it")


class RunMetrics(BaseModel):
    points: list[dict[str, float | None]] = Field(description="Training steps in order: `step`, `loss`, `lr` and the method's own numbers")
    offset: int = Field(description="Pass it to the next call to get only what is new")
    more: bool = Field(description="More steps are already there: call again")
    reset: bool = Field(description="The log was rewritten since `offset`: these points start from the first step")


class RunLog(BaseModel):
    lines: list[str]
    hidden: int = Field(default=0, description="HTTP requests left out of the part of the log that was read")


class Score(BaseModel):
    value: float
    stderr: float | None = None
    delta: float | None = Field(default=None, description="To the baseline")
    margin: float | None = Field(default=None, description="Half the 95% interval of the difference; null without two standard errors")
    decided: bool | None = Field(default=None, description="Whether the difference is larger than `margin`; null when that is unknown")


class MetricRow(BaseModel):
    name: str
    scores: list[Score | None] = Field(description="In the order of `runs`; null where a run did not measure it")


class SettingRow(BaseModel):
    key: str = Field(examples=["training.lr"])
    values: list[Any] = Field(description="In the order of `runs`; null where a config does not have it")


class Comparison(BaseModel):
    recipe: str
    runs: list[RunSummary] = Field(description="The baseline first")
    metrics: list[MetricRow] = Field(description="What the last stage measured: `validate` of a training, `report` of an evaluation")
    settings: list[SettingRow] = Field(description="Only settings that differ")
    same_settings: int = Field(description="How many settings are the same in all runs")
    same_data: list[bool | None] = Field(description="Whether a run's data stage had the baseline's inputs; null when unknown")


class GpuStatus(BaseModel):
    index: int
    name: str
    utilization: float | None = Field(description="Percent; like every figure here, null when the device does not report it")
    memory_used_mib: float | None
    memory_total_mib: float | None
    temperature: float | None
    power_watts: float | None
    power_limit_watts: float | None
