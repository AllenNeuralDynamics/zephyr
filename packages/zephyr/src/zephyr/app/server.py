"""The HTTP server: :func:`create_app` builds the FastAPI app on an :class:`AppState`.

Every ``/api`` route needs the session token (``Authorization: Bearer`` or
``?token=``); any other path is the built front end (``static/``), its
``index.html`` for every page, or a page saying how to build it. A ``5xx`` answer is
logged (:mod:`.log`) and carries a string ``detail`` like every other error.
"""

import asyncio
import functools
import json
import secrets
import shutil
import socket
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from pydantic import BaseModel

from . import files
from .labels import labels_router
from .lists import Lists, lists_router
from .measure import measure_router
from .project import Project
from .state import ApiError, AppState, TourSettings, project_info
from .train import train_router

STATIC = Path(__file__).parent / "static"
KEEPALIVE = 15.0
"""Seconds of quiet after which the log stream sends a comment (it finds a closed tab
and keeps an SSH tunnel open)."""
NOT_BUILT = (
    "<!doctype html><html><head><meta charset='utf-8'><title>zephyr</title></head>"
    "<body style='background:#0D0E10;color:#E9ECEF;font-family:sans-serif;"
    "padding:2em'><p>zephyr app: front end not built: run "
    "<code>npm run build</code> in app/</p></body></html>"
)


def zephyr_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("zephyr")
    except PackageNotFoundError:
        return "unknown"


@functools.cache
def device() -> tuple[bool, str | None]:
    """Whether torch sees CUDA, and the device's name (torch loads once, slowly)."""
    try:
        import torch
    except ImportError:
        return False, None
    if not torch.cuda.is_available():
        return False, None
    return True, torch.cuda.get_device_name(0)


def session(state: AppState) -> dict:
    """The contract's ``Session``."""
    cuda, name = device()
    return {
        "version": zephyr_version(),
        "host": socket.gethostname(),
        "cuda": cuda,
        "device": name,
        "ffmpeg": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
        "project": None if state.project is None else project_info(state.project),
        "recent": state.recent(),
    }


class OpenProject(BaseModel):
    path: str
    create: bool = False


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _entry(entry: dict) -> str:
    return f"id: {entry['seq']}\n{_event('entry', entry)}"


def api_router(state: AppState) -> APIRouter:
    """The routes of the contract down to ``POST /jobs/{id}/cancel``."""
    router = APIRouter()
    manager = state.jobs

    def record(id: str):
        found = manager.get(id)
        if found is None:
            raise ApiError(404, f"no job {id!r}")
        return found

    @router.get("/session")
    def get_session() -> dict:
        return session(state)

    @router.get("/files")
    def get_files(path: str | None = None) -> dict:
        folder = None if path is None else files.checked_path(path)
        return files.listing(folder)

    @router.get("/files/frame-rate")
    def get_frame_rate(path: str) -> dict:
        return {"frame_rate": files.frame_rate(files.checked_path(path, "video"))}

    @router.post("/project/open")
    def open_project(body: OpenProject) -> dict:
        path = files.checked_path(body.path)
        if not body.create and not Project.exists(path):
            raise ApiError(
                409, f"{path.as_posix()} is not a zephyr project", "not_a_project"
            )
        try:
            project = state.open_project(path, create=body.create)
        except OSError as exc:
            raise ApiError(400, f"cannot open {path.as_posix()}: {exc}") from exc
        return project_info(project)

    @router.get("/settings/tours")
    def get_tours() -> dict:
        return state.tours().model_dump()

    @router.put("/settings/tours")
    def put_tours(body: TourSettings) -> dict:
        return state.save_tours(body).model_dump()

    @router.get("/jobs")
    def get_jobs() -> list[dict]:
        return [r.to_json() for r in manager.all()]

    @router.get("/jobs/{id}/log")
    def get_log(id: str, start: int = 0) -> dict:
        record(id)
        lines, next_ = manager.log(id, start)
        return {"lines": lines, "next": next_}

    @router.get("/jobs/{id}/snippets")
    def get_snippets(id: str) -> dict:
        found = record(id)
        return {"snippets": list(found.snippets)}

    @router.get("/jobs/{id}/events")
    def get_events(id: str) -> StreamingResponse:
        record(id)

        async def stream():
            queue, backlog = manager.subscribe(id)
            try:
                for name, data in backlog:
                    yield _event(name, data)
                while (item := await queue.get()) is not None:
                    yield _event(*item)
            finally:
                manager.unsubscribe(id, queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/log")
    def get_activity(after: int = 0) -> dict:
        entries, next_ = state.log.since(after)
        return {"entries": entries, "next": next_}

    @router.get("/log/events")
    def get_activity_events(request: Request, after: int | None = None):
        last = request.headers.get("last-event-id", "")
        if after is None and last.isdigit():  # EventSource reconnecting
            after = int(last)

        async def stream():
            queue, backlog = state.log.subscribe(after)
            try:
                for entry in backlog:
                    yield _entry(entry)
                while True:
                    try:
                        entry = await asyncio.wait_for(queue.get(), KEEPALIVE)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if entry is None:
                        break
                    yield _entry(entry)
            finally:
                state.log.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/jobs/{id}/cancel")
    async def cancel(id: str) -> dict:
        record(id)
        found = await asyncio.to_thread(manager.cancel, id)
        return found.to_json()

    return router


def _authorised(request: Request, token: str) -> bool:
    given = request.query_params.get("token")
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        given = header[7:].strip()
    return given is not None and secrets.compare_digest(
        given.encode("utf-8"), token.encode("utf-8")
    )


def create_app(state: AppState, static_dir: Path | None = None) -> FastAPI:
    """The server for *state*, serving the front end from *static_dir* (default:
    the package's ``static/``)."""
    static = Path(static_dir or STATIC).resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threading.Thread(target=device, daemon=True).start()  # warm torch
        yield
        state.log.close()
        await asyncio.to_thread(state.jobs.close)

    app = FastAPI(  # no route list: it would be served without the token
        title="zephyr",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.zephyr = state

    @app.middleware("http")
    async def need_token(request: Request, call_next):
        path = request.url.path
        if (path == "/api" or path.startswith("/api/")) and not _authorised(
            request, state.token
        ):
            return JSONResponse(
                {"detail": "open the link `zephyr app` printed", "reason": "token"},
                status_code=401,
            )
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001 - answered and logged, not hidden
            problem = f"{type(exc).__name__}: {exc}"
            state.log.add(
                "app", f"{request.method} {path} failed: {problem}", level="error"
            )
            return JSONResponse({"detail": f"server error: {problem}"}, 500)
        if response.status_code >= 500:
            state.log.add(
                "app",
                f"{request.method} {path} answered {response.status_code}",
                level="error",
            )
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        """A malformed request: ``400`` with the contract's string ``detail``."""
        problems = [
            f"{'.'.join(str(p) for p in e.get('loc', ()) if p != 'body')}: {e['msg']}"
            for e in exc.errors()
        ]
        return JSONResponse({"detail": "; ".join(problems)}, status_code=400)

    app.include_router(api_router(state), prefix="/api")
    app.include_router(measure_router(state), prefix="/api")
    lists = Lists(state)  # the Train path's lists, shared by its three routers
    app.include_router(lists_router(state, lists), prefix="/api")
    app.include_router(labels_router(state, lists), prefix="/api")
    app.include_router(train_router(state, lists), prefix="/api")

    @app.get("/{path:path}", include_in_schema=False)
    def front_end(path: str):
        if path == "api" or path.startswith("api/"):
            raise ApiError(404, f"no route /{path}")
        index = static / "index.html"
        if not index.is_file():
            return HTMLResponse(NOT_BUILT)
        wanted = (static / path).resolve()
        if path and wanted.is_relative_to(static) and wanted.is_file():
            return FileResponse(wanted)
        return FileResponse(index)

    return app
