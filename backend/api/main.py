"""HTTP API and static files. Run from backend/: uvicorn api.main:app"""

import logging
import os
import threading
from pathlib import Path

from fastapi import APIRouter, FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.data_loader import IncidentFileError

from .incidents import build_overview, read_incidents
from .insights import stream_insights
from .limits import LimitReached, RateLimiter, client_id

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = MAX_FILE_BYTES + 64 * 1024  # multipart headers
MAX_CONCURRENT_INSIGHTS = 4
DOCS_URL = "/api/docs"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DEMO_DATASETS = {
    "retail": {
        "label": "Retail / E-commerce",
        "description": "Checkout slowdowns, payment latency and login trouble.",
        "file": "sample_incidents_org1.csv",
        "media_type": "text/csv",
    },
    "healthcare": {
        "label": "Healthcare / Hospital",
        "description": "Unstable health records and late lab results.",
        "file": "sample_incidents_org2.xlsx",
        "media_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    },
    "saas": {
        "label": "B2B SaaS Platform",
        "description": "Kubernetes pressure, API degradation and OAuth issues.",
        "file": "sample_incidents_org3.csv",
        "media_type": "text/csv",
    },
}

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
}
CSP = (
    "default-src 'self'; img-src 'self' data:; font-src 'self' data:; "
    "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)

router = APIRouter(prefix="/api")


def error_response(status: int, code: str, message: str, **extra: object) -> JSONResponse:
    retry_after = extra.get("retry_after_seconds")
    return JSONResponse(
        {"error": {"code": code, "message": message, **extra}},
        status_code=status,
        headers={"Retry-After": str(retry_after)} if retry_after else None,
    )


async def _read_upload(file: UploadFile):
    content = await file.read()
    if len(content) > MAX_FILE_BYTES:
        raise IncidentFileError("file_too_large", "The file is larger than 10 MB.")
    if not content:
        raise IncidentFileError("empty_file", "The file is empty.")
    return await run_in_threadpool(read_incidents, file.filename or "", content)


def _client(request: Request) -> str:
    return client_id(request, os.getenv("TRUSTED_IP_HEADER"))


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/demos")
def demos() -> list[dict]:
    return [
        {"id": key, **{k: demo[k] for k in ("label", "description", "file")}}
        for key, demo in DEMO_DATASETS.items()
    ]


@router.get("/demos/{demo_id}/file")
def demo_file(demo_id: str):
    demo = DEMO_DATASETS.get(demo_id)
    if demo is None:
        return error_response(404, "not_found", "Unknown demo dataset.")
    return FileResponse(
        DATA_DIR / demo["file"], media_type=demo["media_type"], filename=demo["file"]
    )


@router.post("/incidents/overview")
async def overview(request: Request, file: UploadFile = File()) -> dict:
    request.app.state.uploads.hit(_client(request))
    enriched = await _read_upload(file)
    return await run_in_threadpool(build_overview, enriched)


@router.post("/incidents/insights")
async def insights(request: Request, file: UploadFile = File()):
    """Nothing is stored on the server, so the browser sends the export again."""
    enriched = await _read_upload(file)
    slots: threading.BoundedSemaphore = request.app.state.insight_slots
    if not slots.acquire(blocking=False):
        raise LimitReached("server_busy", "Several analyses are already running.", 10)
    try:
        request.app.state.insights.hit(_client(request))
    except LimitReached:
        slots.release()
        raise
    return StreamingResponse(
        stream_insights(enriched, on_finish=slots.release),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def create_app(static_dir: str | None = None) -> FastAPI:
    app = FastAPI(
        title="AI Service Intelligence Hub API", version="2.0.0", docs_url=DOCS_URL, redoc_url=None
    )
    app.state.uploads = RateLimiter(per_client=60, window_seconds=600)
    app.state.insights = RateLimiter(
        per_client=int(os.getenv("AI_REQUESTS_PER_10_MINUTES", "10")),
        window_seconds=600,
        per_day=int(os.getenv("AI_REQUESTS_PER_DAY", "300")),
    )
    app.state.insight_slots = threading.BoundedSemaphore(MAX_CONCURRENT_INSIGHTS)

    @app.exception_handler(IncidentFileError)
    async def on_file_error(_: Request, error: IncidentFileError):
        status = 413 if error.code == "file_too_large" else 422
        return error_response(status, error.code, str(error), columns=error.columns)

    @app.exception_handler(LimitReached)
    async def on_limit(_: Request, error: LimitReached):
        status = 503 if error.code == "server_busy" else 429
        return error_response(
            status, error.code, error.message, retry_after_seconds=error.retry_after
        )

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, __: RequestValidationError):
        return error_response(422, "no_file", "Send one incident export in the 'file' field.")

    @app.exception_handler(Exception)
    async def on_unexpected(_: Request, error: Exception):
        logger.error("Unhandled %s", type(error).__name__)
        return error_response(500, "internal_error", "Something failed on the server.")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return error_response(411, "length_required", "Content-Length is required.")
            if int(length) > MAX_BODY_BYTES:
                return error_response(413, "file_too_large", "The file is larger than 10 MB.")
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        if request.url.path != DOCS_URL:  # Swagger UI loads its assets from a CDN
            response.headers["Content-Security-Policy"] = CSP
        if request.url.path.startswith("/assets/"):  # file names carry a content hash
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:  # ask the server first, so a new deployment shows at once
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    app.include_router(router)
    static_dir = static_dir or os.getenv("STATIC_DIR")
    if static_dir and Path(static_dir).is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
    return app


app = create_app()
