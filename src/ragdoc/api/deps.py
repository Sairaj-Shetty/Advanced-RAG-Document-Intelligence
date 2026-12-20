"""FastAPI dependencies: database sessions, auth, shared services."""

from __future__ import annotations

import hmac
from collections.abc import Iterator

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session

from ragdoc.config import Settings, get_settings
from ragdoc.db.session import get_session_factory
from ragdoc.generation.answering import GroundedAnswerer
from ragdoc.retrieval.pipeline import RetrievalPipeline

_answerer: GroundedAnswerer | None = None
_pipeline: RetrievalPipeline | None = None


def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_owner(
    x_owner_id: str | None = Header(default=None, alias="X-Owner-Id"),
    settings: Settings = Depends(get_settings),
) -> str:
    owner = (x_owner_id or "").strip()
    if not owner:
        return settings.default_owner
    if len(owner) > 128:
        raise HTTPException(status_code=400, detail="X-Owner-Id header too long (max 128)")
    return owner


def check_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.api_key:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


def get_pipeline() -> RetrievalPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RetrievalPipeline()
    return _pipeline


def get_answerer() -> GroundedAnswerer:
    global _answerer
    if _answerer is None:
        _answerer = GroundedAnswerer(pipeline=get_pipeline())
    return _answerer


def reset_services() -> None:
    global _answerer, _pipeline
    _answerer = None
    _pipeline = None
