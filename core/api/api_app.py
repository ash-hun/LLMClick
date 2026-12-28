"""The FastAPI application: `llmclick serve`, or `uvicorn core.api.api_app:app --host 0.0.0.0 --port 8000`."""

from typing import Any
from pathlib import Path

from fastapi import Depends, FastAPI, Response
from fastapi.staticfiles import StaticFiles

from core.settings import prepare_process

prepare_process()  # before the routers import the channels: uvicorn starts here, not in the CLI

from core.api.access_guard import authorized  # noqa: E402
from core.api.routers import (  # noqa: E402
    comparison_router, config_channel_router, evaluation_channel_router, job_channel_router, run_channel_router, system_channel_router,
)


class PageFiles(StaticFiles):
    """The browser asks each time whether a file changed: scripts of two versions together would leave the page empty."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app = FastAPI(title="LLMClick Pipeline", version="0.1.0",
              description="Config-driven custom model building: one YAML per model, one pipeline per recipe.")


@app.get("/health", tags=["Health"], summary="Liveness check",
         description="Open without a token, for the container healthcheck.")
def health() -> dict[str, str]:
    return {"status": "ok"}


for router in (config_channel_router, job_channel_router, run_channel_router, comparison_router, evaluation_channel_router, system_channel_router):
    app.include_router(router, dependencies=[Depends(authorized)])  # /health stays open for the container healthcheck

# The page itself holds no data and asks for the token when /api needs one, so it opens without it.
app.mount("/monitor", PageFiles(directory=Path(__file__).parent / "monitor", html=True), name="monitor")
