"""FastAPI application factory."""

from __future__ import annotations

import logging
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from ragdoc import __version__
from ragdoc.api.errors import register_exception_handlers
from ragdoc.api.routers import analysis, ask, conversations, documents, evaluation, search, system
from ragdoc.config import get_settings
from ragdoc.logging_conf import configure_logging

logger = logging.getLogger("ragdoc.api")


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="RAG Document Intelligence Platform",
        version=__version__,
        description=(
            "Production-style RAG backend: document ingestion, chunking, embeddings, "
            "hybrid retrieval with reranking, grounded answers with citations, "
            "conversations, document analysis and an executed evaluation framework."
        ),
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _request_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - started) * 1000
        if not request.url.path.startswith(("/api/docs", "/api/openapi")):
            logger.info(
                "%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, duration_ms
            )
        return response

    register_exception_handlers(app)

    prefix = "/api/v1"
    app.include_router(system.router, prefix=prefix)
    app.include_router(documents.router, prefix=prefix)
    app.include_router(search.router, prefix=prefix)
    app.include_router(ask.router, prefix=prefix)
    app.include_router(conversations.router, prefix=prefix)
    app.include_router(analysis.router, prefix=prefix)
    app.include_router(evaluation.router, prefix=prefix)

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {
            "name": "RAG Document Intelligence Platform",
            "version": __version__,
            "docs": "/api/docs",
            "health": "/api/v1/health",
        }

    return app


app = create_app()
