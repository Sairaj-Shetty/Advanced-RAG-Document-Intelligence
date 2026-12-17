"""Error handling: uniform JSON error envelopes."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ragdoc.conversation.manager import NotFoundError
from ragdoc.ingestion.pipeline import ProcessingError
from ragdoc.ingestion.validators import ValidationError

logger = logging.getLogger("ragdoc.api")


def _envelope(status: int, code: str, message: str, detail: object = None) -> JSONResponse:
    body = {"error": {"code": code, "message": message}}
    if detail is not None:
        body["error"]["detail"] = detail
    return JSONResponse(status_code=status, content=body)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ValidationError)
    async def _validation(request: Request, exc: ValidationError) -> JSONResponse:
        return _envelope(400, "validation_error", str(exc))

    @app.exception_handler(NotFoundError)
    async def _not_found(request: Request, exc: NotFoundError) -> JSONResponse:
        return _envelope(404, "not_found", str(exc))

    @app.exception_handler(ProcessingError)
    async def _processing(request: Request, exc: ProcessingError) -> JSONResponse:
        return _envelope(422, "processing_error", str(exc))

    @app.exception_handler(ValueError)
    async def _value(request: Request, exc: ValueError) -> JSONResponse:
        return _envelope(400, "bad_request", str(exc))

    @app.exception_handler(RequestValidationError)
    async def _req_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = []
        for err in exc.errors():
            err = dict(err)
            if isinstance(err.get("ctx"), dict):
                err["ctx"] = {k: str(v) for k, v in err["ctx"].items()}
            detail.append(err)
        return _envelope(
            422, "request_validation_error", "Request body/parameters failed validation",
            detail=detail,
        )

    @app.exception_handler(HTTPException)
    async def _http(request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, str):
            return _envelope(exc.status_code, "http_error", detail)
        return _envelope(exc.status_code, "http_error", "Request failed", detail=detail)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _envelope(500, "internal_error", "Internal server error")
