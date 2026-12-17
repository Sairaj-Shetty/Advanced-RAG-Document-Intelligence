"""Shared pytest fixtures.

The suite runs against a real (embedded) PostgreSQL server from the `pgserver`
package, a real ChromaDB directory and the real ONNX embedding/reranker models
(run `python scripts/download_models.py` first). External LLM calls are mocked.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"


@pytest.fixture(scope="session")
def test_env(tmp_path_factory):
    """Isolated DATABASE_URL / CHROMA_DIR / UPLOAD_DIR for the whole session."""
    base = tmp_path_factory.mktemp("ragdoc_test_env")
    chroma_dir = base / "chroma"
    upload_dir = base / "uploads"
    pg_dir = base / "pgdata"
    chroma_dir.mkdir()
    upload_dir.mkdir()

    # --- real PostgreSQL via pgserver ---------------------------------
    pg_uri = None
    if os.environ.get("RAGDOC_TEST_DATABASE_URL"):
        pg_uri = os.environ["RAGDOC_TEST_DATABASE_URL"]
    else:
        try:
            import pgserver

            server = pgserver.get_server(str(pg_dir))
            pg_uri = server.get_uri()
            setattr(test_env, "pgserver", server)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"PostgreSQL (pgserver) unavailable: {exc}")

    # Strip driver prefix -> add psycopg
    if pg_uri.startswith("postgres://"):
        pg_uri = "postgresql://" + pg_uri[len("postgres://") :]
    if pg_uri.startswith("postgresql://"):
        database_url = "postgresql+psycopg://" + pg_uri[len("postgresql://") :]
    else:
        database_url = pg_uri

    os.environ["DATABASE_URL"] = database_url
    os.environ["CHROMA_DIR"] = str(chroma_dir)
    os.environ["UPLOAD_DIR"] = str(upload_dir)
    os.environ["LLM_PROVIDER"] = "extractive"
    os.environ["DEFAULT_OWNER"] = "test-owner"
    os.environ.setdefault("LOG_LEVEL", "WARNING")

    from ragdoc.config import reset_settings_cache
    from ragdoc.db.session import reset_engine
    from ragdoc.vectorstore import reset_vector_store_cache

    reset_settings_cache()
    reset_engine()
    reset_vector_store_cache()

    from ragdoc.db.session import create_all

    create_all()

    yield {
        "database_url": database_url,
        "chroma_dir": chroma_dir,
        "upload_dir": upload_dir,
        "base": base,
    }

    reset_engine()
    reset_vector_store_cache()
    reset_settings_cache()
    if getattr(test_env, "pgserver", None) is not None:
        try:
            test_env.pgserver.cleanup()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture()
def db(test_env):
    """Fresh database state (all rows removed) per test."""
    from sqlalchemy import delete

    from ragdoc.db.models import Base, Chunk, Conversation, Document, EvalResult, EvalRun, Message
    from ragdoc.db.session import get_engine, get_session_factory

    factory = get_session_factory()
    session = factory()
    try:
        for table in (EvalResult, EvalRun, Message, Conversation, Chunk, Document):
            session.execute(delete(table))
        session.commit()
        yield session
    finally:
        session.close()


@pytest.fixture()
def settings(test_env):
    from ragdoc.config import get_settings

    return get_settings()


@pytest.fixture(scope="session")
def embedder(test_env):
    if not (MODELS_DIR / "embedding" / "model.onnx").exists():
        pytest.skip("embedding model missing - run: python scripts/download_models.py")
    from ragdoc.embeddings import get_embedder

    return get_embedder()


@pytest.fixture(scope="session")
def reranker(test_env):
    if not (MODELS_DIR / "reranker" / "ms-marco-MiniLM-L-6-v2" / "onnx" / "model.onnx").exists():
        pytest.skip("reranker model missing - run: python scripts/download_models.py")
    from ragdoc.retrieval.reranker import get_reranker

    return get_reranker()


@pytest.fixture()
def client(test_env):
    """FastAPI TestClient with per-test database cleanup."""
    from fastapi.testclient import TestClient

    from ragdoc.api.app import create_app

    app = create_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def clean_vector_store(test_env):
    """Empty Chroma collection for the current test."""
    from ragdoc.vectorstore import get_vector_store

    store = get_vector_store()
    store.reset()
    yield store
    store.reset()


@pytest.fixture()
def index_doc(db, settings, clean_vector_store):
    """Register + index a document in the test database; returns (doc_id, outcome)."""

    def _index(
        filename: str,
        data: bytes,
        owner: str = "test-owner",
        source_url: str | None = None,
        strategy: str | None = None,
        document_id: str | None = None,
    ):
        from ragdoc.ingestion.pipeline import process_document, register_upload

        if isinstance(data, str):
            data = data.encode("utf-8")
        cfg = settings
        if strategy is not None:
            cfg = settings.model_copy(update={"chunking_strategy": strategy})
        result = register_upload(
            db,
            owner_id=owner,
            filename=filename,
            data=data,
            source_url=source_url,
            settings=cfg,
            document_id=document_id,
        )
        db.commit()
        if result.duplicate:
            return result.document.id, None
        outcome = process_document(db, result.document.id, settings=cfg, raise_errors=True)
        db.commit()
        return result.document.id, outcome

    return _index


# ---------------------------------------------------------------------------
# Document factories
# ---------------------------------------------------------------------------
def make_txt(title: str, body: str) -> bytes:
    return f"{title}\n\n{body}".encode("utf-8")


def make_csv() -> bytes:
    return (
        "station,month,pm25\n"
        "alpha,January,12.5\n"
        "alpha,February,14.1\n"
        "beta,January,9.8\n"
        "beta,February,11.2\n"
    ).encode("utf-8")


def make_docx() -> bytes:
    import io

    import docx

    document = docx.Document()
    document.add_heading("Quarterly Report", level=1)
    document.add_paragraph(
        "The municipal water quality index reached 87 points in March 2021, "
        "the highest value recorded since monitoring began."
    )
    document.add_heading("Recommendations", level=2)
    document.add_paragraph(
        "Replace the chlorine dosing pump at the north station before June 2022 "
        "to avoid exceedance of the residual limit."
    )
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_pdf(pages: list[tuple[str, list[tuple[str, float, bool]]]]) -> bytes:
    """Build a small PDF.

    ``pages`` is a list of (page_text_lines) where each line is
    (text, font_size, is_bold) so heading detection can be exercised.
    """
    import pymupdf

    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for text, size, bold in lines:
            font = "hebo" if bold else "helv"
            page.insert_text((72, y), text, fontsize=size, fontname=font)
            y += size + 8
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def sample_docs(tmp_path):
    """Small generated documents used by several tests."""
    return {
        "txt": make_txt(
            "Water Quality Bulletin",
            "The city council published the annual water quality report on "
            "14 March 2021. The report shows that lead levels stayed below "
            "10 micrograms per litre in all sampling points.\n\n"
            "Chlorine residual measurements were taken weekly at the north "
            "station and biweekly at the south station.",
        ),
        "csv": make_csv(),
        "docx": make_docx(),
        "pdf": make_pdf(
            [
                [
                    ("Annual Environmental Report", 20, True),
                    ("Introduction", 14, True),
                    ("Air quality monitoring continued throughout 2020.", 10, False),
                    ("The ozone season recorded 12 exceedance days.", 10, False),
                    ("Results", 14, True),
                    ("Fine particulate matter averaged 8.4 micrograms per cubic meter.", 10, False),
                ]
            ]
        ),
    }
