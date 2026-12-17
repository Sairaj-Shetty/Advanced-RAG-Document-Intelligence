"""Alembic migration test: fresh database upgraded from scratch."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_upgrade_head_creates_schema(test_env, tmp_path_factory):
    """Run `alembic upgrade head` against a separate fresh database."""
    pg_dir = tmp_path_factory.mktemp("alembic_pg")
    try:
        import pgserver
    except ImportError:
        pytest.skip("pgserver not installed")

    server = pgserver.get_server(str(pg_dir))
    try:
        uri = server.get_uri()
        if uri.startswith("postgres://"):
            uri = "postgresql://" + uri[len("postgres://") :]
        database_url = (
            "postgresql+psycopg://" + uri[len("postgresql://") :]
            if uri.startswith("postgresql://")
            else uri
        )
        env = dict(os.environ)
        env["DATABASE_URL"] = database_url
        env.pop("CHROMA_DIR", None)

        proc = subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, f"alembic failed:\n{proc.stdout}\n{proc.stderr}"

        # verify the schema, including the generated tsv column + GIN index
        import psycopg

        raw = database_url.replace("postgresql+psycopg://", "postgres://")
        with psycopg.connect(raw) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT is_generated, generation_expression FROM information_schema.columns "
                "WHERE table_name = 'chunks' AND column_name = 'tsv'"
            )
            row = cur.fetchone()
            assert row is not None, "chunks.tsv column missing"
            assert row[0] == "ALWAYS", "tsv must be a generated column"
            assert "to_tsvector" in row[1]

            cur.execute(
                "SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'"
            )
            indexes = {r[0] for r in cur.fetchall()}
            assert any("tsv" in i for i in indexes), f"missing tsv GIN index: {indexes}"

            cur.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            )
            tables = {r[0] for r in cur.fetchall()}
            assert {"documents", "chunks", "conversations", "messages", "eval_runs", "eval_results"} <= tables
    finally:
        server.cleanup()
