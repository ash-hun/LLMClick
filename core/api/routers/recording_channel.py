"""Recording Channel: the wake word recorder's plan, takes and export, for the page at /recorder."""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path as Segment, Query, Request, Response
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError

from data.recording.recording_schema import TAKE_ID, ExportSummary, PlanStatus, Take, TakeRequest
from data.recording.recording_service import Conflict, RecordingService, Rejected
from data.recording.recording_store import RecordingStore
from core.settings import get_settings

recording_channel_router = APIRouter(prefix="/api/recordings", tags=["Recording Channel"])
MOST_BYTES = 4 * 1024 * 1024
TakeId = Annotated[str, Segment(pattern=TAKE_ID, description="32 hex digits the page made for the take")]


def service() -> RecordingService:
    return RecordingService(RecordingStore(get_settings().recordings_root))


def failed(error: Exception) -> HTTPException:
    status = {Conflict: 409, Rejected: 422, FileNotFoundError: 404}.get(type(error), 422)
    detail = "; ".join(item["msg"] for item in error.errors()) if isinstance(error, ValidationError) else str(error)
    return HTTPException(status_code=status, detail=detail)


FAILURES = (Conflict, Rejected, FileNotFoundError, ValidationError)


@recording_channel_router.get("/plan", response_model=PlanStatus, summary="What to record and how far it is")
def plan() -> PlanStatus:
    try:
        return service().status()
    except FAILURES as error:
        raise failed(error) from error


@recording_channel_router.put("/{take_id}", response_model=Take, summary="Store a take",
                              description="The body is a 16 kHz mono 16-bit WAV. Sending the same take again returns the stored "
                                          "one; another recording under its id, or the other split on the same day, is a 409.")
async def put(take_id: TakeId, take: Annotated[TakeRequest, Query()], request: Request) -> Take:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MOST_BYTES:
            raise HTTPException(status_code=413, detail=f"A take is at most {MOST_BYTES} bytes")
    try:
        return await run_in_threadpool(service().put, take_id, take, bytes(body), date.today().isoformat())
    except FAILURES as error:
        raise failed(error) from error


@recording_channel_router.get("/{take_id}/audio", response_class=FileResponse, summary="Listen to a take")
def audio(take_id: TakeId) -> FileResponse:
    store = service().store
    take = store.find(take_id)
    if take is None:
        raise HTTPException(status_code=404, detail=f"No such take: {take_id}")
    return FileResponse(store.audio(take), media_type="audio/wav", headers={"Cache-Control": "no-store"})


@recording_channel_router.delete("/{take_id}", status_code=204, summary="Delete a take",
                                 description="204 also when it is not there. Copies in exports already made stay.")
def delete(take_id: TakeId) -> Response:
    service().delete(take_id)
    return Response(status_code=204)


@recording_channel_router.post("/export", response_model=ExportSummary, summary="Export the takes as training and test rows",
                               description="The same takes and plan give the same directory.")
def export() -> ExportSummary:
    try:
        return service().export()
    except FAILURES as error:
        raise failed(error) from error
