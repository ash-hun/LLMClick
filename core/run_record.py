"""What a run writes about itself while it works (`progress.json`): the contract between the recorder and its readers."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

Outcome = Literal["running", "waiting", "done", "failed", "cancelled"]
StageStatus = Literal["pending", "running", "done", "cached", "failed", "cancelled"]


class StageRecord(BaseModel):
    name: str
    reads: list[str]
    status: StageStatus = "pending"
    directory: str | None = None   # known once the stage starts
    started_at: datetime | None = None
    ended_at: datetime | None = None


class RunRecord(BaseModel):
    experiment: str
    recipe: str
    stages: list[StageRecord]
    started_at: datetime
    heartbeat_at: datetime         # the process is alive
    progressed_at: datetime        # the work moved
    ended_at: datetime | None = None
    outcome: Outcome = "running"
    error: str | None = None
    current: str | None = None
    done: int = 0
    total: int | None = None
    note: str = ""
    rate: float | None = None      # units of `done` per second, measured over the latest reports

    def stage(self, name: str) -> StageRecord:
        return next(stage for stage in self.stages if stage.name == name)
