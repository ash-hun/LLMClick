"""The API's routers, one per channel: config, job, run, evaluation, system."""

from core.api.routers.config_channel import config_channel_router
from core.api.routers.evaluation_channel import evaluation_channel_router
from core.api.routers.job_channel import job_channel_router
from core.api.routers.run_channel import comparison_router, run_channel_router
from core.api.routers.system_channel import system_channel_router

__all__ = ["comparison_router", "config_channel_router", "evaluation_channel_router", "job_channel_router", "run_channel_router", "system_channel_router"]
