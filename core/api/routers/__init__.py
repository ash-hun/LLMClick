"""The API's routers, one per channel: config, job, evaluation, recording, system."""

from core.api.routers.config_channel import config_channel_router
from core.api.routers.evaluation_channel import evaluation_channel_router
from core.api.routers.job_channel import job_channel_router
from core.api.routers.recording_channel import recording_channel_router
from core.api.routers.system_channel import system_channel_router

__all__ = ["config_channel_router", "evaluation_channel_router", "job_channel_router", "recording_channel_router", "system_channel_router"]
