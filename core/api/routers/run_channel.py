"""Run Channel: every run under ./output, started by the CLI or as a job: how far it is, its numbers and its log."""

import os
from pathlib import Path
from typing import Annotated
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Path as Segment, Query

from core.api.api_schema import Comparison, ListedRun, RunDetail, RunLog, RunMetrics
from core.api.run_comparison import OtherRecipe, RunComparison
from core.api.access_guard import confined
from core.api.run_store import RunStore

comparison_router = APIRouter(prefix="/api/comparison", tags=["Run Channel"])
run_channel_router = APIRouter(prefix="/api/runs", tags=["Run Channel"])
OUTPUT = "./output"


@lru_cache(maxsize=4)
def store_at(root: Path) -> RunStore:
    return RunStore(root)


def run_store() -> RunStore:
    confined(OUTPUT, "output directory")
    return store_at(Path(os.path.abspath(OUTPUT)))


def known(experiment: Annotated[str, Segment(description="Experiment key, as the list shows it", examples=["sft-qwen3.5-0.8b-14fc97a0"])],
          store: Annotated[RunStore, Depends(run_store)]) -> str:
    if not store.exists(experiment):
        raise HTTPException(status_code=404, detail=f"No such experiment: {experiment}")
    return experiment


Store = Annotated[RunStore, Depends(run_store)]
Known = Annotated[str, Depends(known)]


@run_channel_router.get("", response_model=list[ListedRun], summary="List runs", description="Active runs first, then the latest.")
def index(store: Store, limit: Annotated[int, Query(ge=1, le=200, description="At most this many")] = 50) -> list[ListedRun]:
    return store.all(limit)


@run_channel_router.get("/{experiment}", response_model=RunDetail, summary="Get one run's progress and graphs")
def show(experiment: Known, store: Store) -> RunDetail:
    return store.detail(experiment)


@run_channel_router.get("/{experiment}/metrics", response_model=RunMetrics, summary="Get training steps",
                        description="Start at 0 and pass the returned `offset` on to get only new steps.")
def metrics(experiment: Known, store: Store, offset: Annotated[int, Query(ge=0, description="Where the last call stopped")] = 0) -> RunMetrics:
    return store.metrics(experiment, offset)


@run_channel_router.get("/{experiment}/log", response_model=RunLog, summary="Get the end of a run's log")
def log(experiment: Known, store: Store, lines: Annotated[int, Query(ge=1, le=1000, description="At most this many lines")] = 200,
        http: Annotated[bool, Query(description="Also the HTTP requests that went well")] = False) -> RunLog:
    return store.log(experiment, lines, http)


@comparison_router.get("", response_model=Comparison, summary="Compare experiments of one recipe with a baseline",
                       description="Final scores with their difference to the baseline, and the settings that differ.")
def compare(store: Store, baseline: Annotated[str, Query(description="Experiment key the others are held against")],
            experiment: Annotated[list[str], Query(min_length=1, max_length=3, description="The experiments to compare, one to three")]) -> Comparison:
    for name in [baseline, *experiment]:
        known(name, store)
    try:
        return RunComparison(store).compare(baseline, experiment)
    except OtherRecipe as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
