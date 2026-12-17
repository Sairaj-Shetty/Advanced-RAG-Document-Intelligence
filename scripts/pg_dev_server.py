#!/usr/bin/env python3
"""Start an embedded PostgreSQL server (via the `pgserver` package) for local
development and tests, and write its connection URI to a file.

Usage:
    python scripts/pg_dev_server.py [datadir] [uri_file]

Defaults: data/pgdata and data/pg_uri. The process stays in the foreground;
stop it with Ctrl+C (or SIGTERM). This uses a real PostgreSQL server binary
bundled with the `pgserver` wheel - no system installation required.
"""

from __future__ import annotations

import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    datadir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "data" / "pgdata"
    uri_file = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO_ROOT / "data" / "pg_uri"
    datadir.mkdir(parents=True, exist_ok=True)

    import pgserver

    print(f"[pg] starting PostgreSQL in {datadir} ...", flush=True)
    server = pgserver.get_server(str(datadir))
    uri = server.get_uri()
    # Create the application database on first boot.
    import psycopg

    with psycopg.connect(uri, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = 'ragdoc'"
        ).fetchone()
        if not exists:
            conn.execute("CREATE DATABASE ragdoc")
            print("[pg] created database 'ragdoc'", flush=True)
        else:
            print("[pg] database 'ragdoc' already exists", flush=True)
        conn.execute(
            "SELECT name FROM pg_settings WHERE name = 'server_version'"
        )

    app_uri = uri.replace("/postgres?", "/ragdoc?") if "/postgres?" in uri else uri
    # psycopg URI from pgserver looks like postgresql://user:@/postgres?host=...
    if "/postgres?" in uri:
        app_uri = uri.replace("/postgres?", "/ragdoc?")
    else:
        app_uri = uri
    uri_file.write_text(app_uri + "\n", encoding="utf-8")
    print(f"[pg] ready: {app_uri}", flush=True)
    print(f"[pg] URI written to {uri_file}", flush=True)

    stopping = {"flag": False}

    def _stop(signum, frame):  # type: ignore[no-untyped-def]
        stopping["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    while not stopping["flag"]:
        time.sleep(1)
    print("[pg] shutting down ...", flush=True)
    try:
        server.cleanup()
    except Exception:  # noqa: BLE001
        pass
    if uri_file.exists():
        uri_file.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
