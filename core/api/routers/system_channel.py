"""System Channel: what this server can build (recipes, their stages and registry keys) and the GPUs it has."""

from fastapi import APIRouter

from core.recipe_registry import catalogue
from core.api.gpu_reader import GpuReader
from core.api.api_schema import GpuStatus

system_channel_router = APIRouter(prefix="/api/system", tags=["System Channel"])
gpu_reader = GpuReader()


@system_channel_router.get("/recipes", summary="List the recipes",
                           description="Per recipe: its stages and the keys its registries accept (sources, teachers, ...).")
def recipes() -> dict[str, dict[str, list[str]]]:
    return catalogue()


@system_channel_router.get("/gpus", response_model=list[GpuStatus], summary="Show how busy the GPUs are",
                           description="Empty on a machine without `nvidia-smi`.")
def gpus() -> list[GpuStatus]:
    return gpu_reader.read()
