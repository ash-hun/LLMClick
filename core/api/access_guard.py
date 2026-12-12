"""What the API lets a caller do: a shared token when one is configured, the directories in `API_PATHS`, local pages."""

from pathlib import Path
from typing import Annotated

from fastapi import Header, HTTPException, Request

from core.settings import get_settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def authorized(authorization: Annotated[str | None, Header(description="`Bearer <API_TOKEN>`; needed only when the server sets API_TOKEN")] = None) -> None:
    """Dependency of every /api route: with `API_TOKEN` set, the request must carry `Authorization: Bearer <token>`;
    without it the API is open, as on a machine only its owner can reach."""
    token = get_settings().API_TOKEN
    if token and authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="Authorization: Bearer <API_TOKEN> is required",
                            headers={"WWW-Authenticate": "Bearer"})


def local_page(request: Request) -> None:
    """403 unless the request is addressed to this machine and, from a browser, sent by its own page: recordings of a
    person's voice must not be read or written by another site (its Origin differs) or a rebound DNS name (its Host does)."""
    if request.url.hostname not in LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="Recordings are served on localhost only")
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.headers.get('host')}":
        raise HTTPException(status_code=403, detail="Recordings are for this server's own page")


def confined(path: str, what: str) -> None:
    """403 unless `path` resolves inside one of `API_PATHS`. Resolving follows `..` and symlinks, so a config cannot
    name a file or directory outside the roots however it spells the path."""
    roots = get_settings().api_roots
    real = Path(path).resolve()
    if not any(real == root or root in real.parents for root in roots):
        raise HTTPException(status_code=403, detail=f"{what} {path!r} is outside API_PATHS {[str(r) for r in roots]}")
