"""The FastAPI application: ``POST /api/v1/assess`` and its error contract (SRS IF-03, IF-04; SDD 5).

Request: ``multipart/form-data`` with one file field named ``image``. No session id is
accepted; every request is independent and gets its own request id.

HTTP 200 body:

    {"request_id": "...", "decision": "Continue" | "Unsure" | "Retake",
     "scores": {"blur": .., "darkness": .., "unrecognizability": .., "framing": ..,
                "rotation": .., "overexposure": .., "obstruction": ..},
     "issues": ["blur", "framing"], "advice": ["..."], "model_version": "1.0",
     "conditions": {"rain": {"confidence": .., "detected": false}, "dust": .., "water": ..,
                    "old": .., "blurry": .., "degraded": ..},
     "detected_conditions": ["water"]}

``advice`` holds the exact SRS Table 5 text for the decision. Scores are not rounded.
``conditions`` (SRS 1.7 EXT-09) are present when condition analysis is on (``RR_FEATURE_CONDITIONS``,
default on); they never change the decision.

Error body, for every non-200 status, never with a decision or scores:

    {"request_id": "...", "error": {"code": "INVALID_IMAGE", "message": "..."}}

Two read-only endpoints are added to the SDD's contract (docs/DECISIONS.md, D-02):
``GET /api/v1/health`` reports readiness, and ``GET /api/v1/config`` gives the browser the
limits, the frozen thresholds (the three-capture blur tracking needs TB) and timeouts.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import ClientDisconnect
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .. import __version__, errors
from ..conditions import CONDITION_LABELS, CONDITIONS
from ..constants import API_PREFIX, MSG_REPEATED_BLUR, REPEATED_BLUR_COUNT, TEMP_FILE_MAX_AGE_SECONDS
from ..errors import AssessmentError
from ..imaging import inspect_image
from . import logs, spool
from .settings import Settings
from .supervisor import ClientGone, InferenceSupervisor

READ_CHUNK = 64 * 1024
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' blob:; "
        "media-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
}


# Response schemas (also the OpenAPI documentation)
class Scores(BaseModel):
    blur: float = Field(ge=0, le=1)
    darkness: float = Field(ge=0, le=1)
    unrecognizability: float = Field(ge=0, le=1)
    framing: float = Field(ge=0, le=1)
    rotation: float = Field(ge=0, le=1)
    overexposure: float = Field(ge=0, le=1)
    obstruction: float = Field(ge=0, le=1)


ConditionName = Literal["rain", "dust", "water", "old", "blurry", "degraded"]


class ConditionScore(BaseModel):
    confidence: float = Field(ge=0, le=1, description="0 to 1; ranks photos, not a real-world frequency.")
    detected: bool = Field(description="True when the confidence reaches the condition's threshold.")


class AssessmentResponse(BaseModel):
    request_id: str
    decision: Literal["Continue", "Unsure", "Retake"]
    scores: Scores
    issues: list[Literal["blur", "darkness", "overexposure", "obstruction", "framing", "rotation"]] = Field(
        description="Flaws whose score reaches their threshold, reported with every decision (SRS 1.6)."
    )
    advice: list[str] = Field(
        min_length=1,
        description="Exact feedback text for the decision; with Retake, up to two messages for the detected flaws.",
    )
    model_version: str
    conditions: dict[ConditionName, ConditionScore] | None = Field(
        default=None,
        description="Rain, dust, water on the lens, an old photo, blur and degradation, each with a confidence "
        "(SRS 1.7 EXT-09). Reported beside the decision; never changes it. Absent when switched off.",
    )
    detected_conditions: list[ConditionName] | None = Field(
        default=None, description="The detected conditions, most confident first."
    )


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    request_id: str
    error: ErrorBody


# Helpers
class BodyTooLarge(Exception):
    pass


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex


def request_id_of(request: Request) -> str:
    return getattr(request.state, "request_id", None) or new_request_id()


def error_response(request_id: str, error: AssessmentError) -> JSONResponse:
    headers = {"X-Request-ID": request_id, "Cache-Control": "no-store"}
    if error.retry_after is not None:
        headers["Retry-After"] = str(error.retry_after)
    body = {"request_id": request_id, "error": {"code": error.code, "message": error.message}}
    return JSONResponse(body, status_code=error.status, headers=headers)


class RequestContextMiddleware:
    """Request id, total body limit, security headers and one log line per request."""

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings
        self.drain_cap = 4 * settings.max_body_bytes  # beyond this the connection is simply closed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = new_request_id()
        scope.setdefault("state", {})["request_id"] = request_id
        path, method = scope.get("path", ""), scope.get("method", "")
        is_api = path.startswith("/api/")
        limit = self.settings.max_body_bytes if method in ("POST", "PUT", "PATCH") else None
        started = time.perf_counter()
        status = 0
        received = 0
        response_started = False

        async def drain(more_body: bool) -> None:
            """Discard the rest of an oversized body (up to a cap) so that the client can read
            the 413 answer instead of seeing its upload cut off."""
            nonlocal received
            while more_body and received <= self.drain_cap:
                message = await receive()
                if message["type"] != "http.request":
                    return
                received += len(message.get("body", b""))
                more_body = bool(message.get("more_body", False))

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if limit is not None and received > limit:
                    await drain(bool(message.get("more_body", False)))
                    raise BodyTooLarge
            return message

        async def send_with_headers(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                # API answers must never be stored; static files are revalidated on each load.
                headers["Cache-Control"] = "no-store" if is_api else "no-cache"
            await send(message)

        try:
            declared = _content_length(scope)
            if limit is not None and declared is not None and declared > limit:
                if declared <= self.drain_cap:
                    await drain(True)
                raise BodyTooLarge
            await self.app(scope, limited_receive, send_with_headers)
        except BodyTooLarge:
            if not response_started:
                response = error_response(
                    request_id, errors.file_too_large(self.settings.limits.max_file_bytes)
                )
                response.headers["Connection"] = "close"
                await response(scope, receive, send_with_headers)
        finally:
            logs.event(
                "request",
                request_id=request_id,
                method=method,
                path=path if is_api else "(static)",
                status=status,
                duration_ms=(time.perf_counter() - started) * 1000,
                bytes_in=received,
            )


def _content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


def _origin_allowed(request: Request, settings: Settings) -> bool:
    """Browsers send ``Origin`` on cross-site POSTs. Same-origin and listed origins pass."""
    origin = request.headers.get("origin")
    if not origin or origin == "null":
        return origin != "null"
    if origin.rstrip("/") in settings.allowed_origins:
        return True
    host = request.headers.get("host", "")
    return urlsplit(origin).netloc.lower() == host.lower()


async def _read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read the uploaded file while counting its actual bytes; Content-Length is not trusted."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise errors.file_too_large(max_bytes)
        chunks.append(chunk)
    return b"".join(chunks)


# Application factory
def create_app(settings: Settings | None = None, supervisor: InferenceSupervisor | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    supervisor = supervisor or InferenceSupervisor(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logs.configure(settings.log_level)
        previous_tempdir = spool.configure(settings.spool_dir)
        removed = spool.cleanup(settings.spool_dir, 0.0)  # orphans from an abnormal stop
        logs.event(
            "service_starting",
            version=__version__,
            orphaned_temp_files_removed=removed,
            queue_size=settings.queue_size,
        )
        sweeper = asyncio.create_task(spool.sweep_forever(settings.spool_dir, TEMP_FILE_MAX_AGE_SECONDS))
        await supervisor.start()
        try:
            yield
        finally:
            sweeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sweeper
            await supervisor.stop()
            spool.cleanup(settings.spool_dir, 0.0)
            spool.restore(previous_tempdir)

    app = FastAPI(
        title="Retake or Read",
        version=__version__,
        description="Photo feedback for blind and low-vision users: Continue, Unsure or Retake.",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=f"{API_PREFIX}/openapi.json",
    )
    app.state.settings = settings
    app.state.supervisor = supervisor

    if settings.allowed_origins:
        # Explicit allowlist, no credentials, never a wildcard (SDD 7.2).
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            allow_credentials=False,
            expose_headers=["X-Request-ID", "Retry-After"],
        )
    app.add_middleware(RequestContextMiddleware, settings=settings)

    # -- error handlers: one envelope for every failure ----------------------------------
    @app.exception_handler(AssessmentError)
    async def _assessment_error(request: Request, exc: AssessmentError) -> JSONResponse:
        return error_response(request_id_of(request), exc)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {
            404: ("NOT_FOUND", "This address does not exist."),
            405: ("METHOD_NOT_ALLOWED", "This method is not allowed here."),
        }
        code, message = codes.get(exc.status_code, ("REQUEST_FAILED", "The request could not be handled."))
        return error_response(request_id_of(request), AssessmentError(code, exc.status_code, message))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(request_id_of(request), errors.missing_image())

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logs.event(
            "unexpected_error", level=40, request_id=request_id_of(request), error_type=type(exc).__name__
        )
        return error_response(request_id_of(request), errors.internal_error())

    error_docs: dict[int | str, dict[str, Any]] = {
        status: {"model": ErrorResponse, "description": text}
        for status, text in {
            400: "Missing image field.",
            403: "Request from an origin that is not allowed.",
            413: "File exceeds the 10 MB limit or the request body limit.",
            415: "Unsupported file format.",
            422: "Corrupted or animated image, invalid dimensions or pixel count.",
            500: "Unexpected server-side failure.",
            503: "Model not loaded, invalid model configuration, or inference queue full.",
            504: "The server processing deadline expired.",
        }.items()
    }

    # -- POST /api/v1/assess -------------------------------------------------------------
    @app.post(
        f"{API_PREFIX}/assess",
        response_model=AssessmentResponse,
        responses=error_docs,
        summary="Assess one photograph",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["image"],
                            "properties": {
                                "image": {
                                    "type": "string",
                                    "format": "binary",
                                    "description": "One JPEG or PNG file.",
                                }
                            },
                        }
                    }
                },
            }
        },
    )
    async def assess(request: Request) -> JSONResponse:
        request_id = request_id_of(request)
        if not _origin_allowed(request, settings):
            raise errors.forbidden_origin()
        if not supervisor.ready:
            raise errors.model_not_ready()

        data = b""
        form = None
        try:
            try:
                form = await request.form(max_files=1, max_fields=8)
            except BodyTooLarge:
                raise errors.file_too_large(settings.limits.max_file_bytes) from None
            except ClientDisconnect:
                return JSONResponse(None, status_code=499)
            except (MultiPartException, ValueError, AssertionError):
                raise errors.invalid_request() from None  # malformed multipart body or too many parts
            upload = form.get("image")
            if not isinstance(upload, UploadFile):
                raise errors.missing_image()
            data = await _read_upload(upload, settings.limits.max_file_bytes)
            if not data and not (upload.filename or "").strip():
                raise errors.missing_image()  # a form submitted without choosing a file
        finally:
            if form is not None:
                await form.close()  # closes the spooled temporary file, which deletes it

        # The 15-second processing deadline starts once the upload is complete.
        deadline = time.monotonic() + settings.deadline_seconds
        started = time.perf_counter()
        info = inspect_image(data, settings.limits)  # 413 / 415 / 422 before anything is queued
        try:
            result = await supervisor.assess(data, deadline, request.is_disconnected)
        except ClientGone:
            logs.event("client_disconnected", request_id=request_id)
            return JSONResponse(None, status_code=499)
        finally:
            del data
        model_version = str((supervisor.info or {}).get("model_version", ""))
        body = AssessmentResponse(request_id=request_id, model_version=model_version, **result).model_dump(
            exclude_none=True
        )
        logs.event(
            "assessment",
            request_id=request_id,
            decision=body["decision"],
            width=info.width,
            height=info.height,
            image_format=info.pil_format,
            processing_ms=(time.perf_counter() - started) * 1000,
        )
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.api_route(f"{API_PREFIX}/assess", methods=["GET", "PUT", "PATCH", "DELETE"], include_in_schema=False)
    async def assess_wrong_method(request: Request) -> JSONResponse:
        response = error_response(
            request_id_of(request), AssessmentError("METHOD_NOT_ALLOWED", 405, "Send the photo with POST.")
        )
        response.headers["Allow"] = "POST"
        return response

    # -- readiness and client configuration ----------------------------------------------
    @app.get(f"{API_PREFIX}/health", summary="Readiness of the model worker")
    async def health() -> JSONResponse:
        info = supervisor.info or {}
        body = {
            "status": supervisor.state,
            "ready": supervisor.ready,
            "model_version": info.get("model_version"),
            "queue": supervisor.queue_status(),
        }
        if supervisor.failure and not supervisor.ready:
            body["reason"] = supervisor.failure
        return JSONResponse(body, status_code=200 if supervisor.ready else 503)

    @app.get(f"{API_PREFIX}/config", summary="Limits, thresholds and timeouts for the browser client")
    async def config() -> JSONResponse:
        info = supervisor.info or {}
        return JSONResponse(
            {
                "ready": supervisor.ready,
                "model_version": info.get("model_version"),
                "synthetic_model": bool(info.get("synthetic", False)),
                "limits": {
                    "max_file_bytes": settings.limits.max_file_bytes,
                    "min_side_pixels": settings.limits.min_side,
                    "max_pixels": settings.limits.max_pixels,
                    "accepted_types": ["image/jpeg", "image/png"],
                },
                "thresholds": info.get("thresholds"),
                "timeouts": {
                    "response_seconds": settings.browser_timeout_seconds,
                    "upload_seconds": settings.upload_timeout_seconds,
                    "server_deadline_seconds": settings.deadline_seconds,
                },
                "session": {
                    "inactivity_seconds": settings.session_inactivity_seconds,
                    "warning_seconds": settings.session_warning_seconds,
                },
                "repeated_blur": {
                    "enabled": settings.feature_repeated_blur,
                    "count": REPEATED_BLUR_COUNT,
                    "message": MSG_REPEATED_BLUR,
                },
                "conditions": {
                    "enabled": bool((info.get("conditions") or {}).get("enabled", False)),
                    "names": list(CONDITIONS),
                    "labels": CONDITION_LABELS,
                },
            }
        )

    # -- the browser client, served from the same origin so that no CORS is needed --------
    if settings.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.web_dir, html=True), name="web")
    return app
