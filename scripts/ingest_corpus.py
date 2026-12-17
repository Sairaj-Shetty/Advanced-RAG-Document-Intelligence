#!/usr/bin/env python3
"""Register and index the public evaluation corpus (data/corpus) into the
running application database + vector index.

Usage:
    python scripts/ingest_corpus.py [--owner OWNER] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragdoc.config import get_settings  # noqa: E402
from ragdoc.db.session import session_scope  # noqa: E402
from ragdoc.ingestion.pipeline import process_document, register_upload  # noqa: E402
from ragdoc.logging_conf import configure_logging  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--owner", default=None, help="owner id (default: settings.default_owner)")
    ap.add_argument("--force", action="store_true", help="reprocess even if already indexed")
    args = ap.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    owner = args.owner or settings.default_owner

    manifest_path = REPO_ROOT / "data" / "corpus" / "manifest.json"
    if not manifest_path.exists():
        print(f"manifest not found: {manifest_path} (run scripts/fetch_corpus.py first)")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_dir = manifest_path.parent / "files"

    ok, skipped, failed = 0, 0, 0
    for entry in manifest["documents"]:
        path = files_dir / entry["filename"]
        if not path.exists():
            print(f"[FAIL] {entry['id']}: file missing ({path})")
            failed += 1
            continue
        data = path.read_bytes()
        try:
            # 1) register/validate in its own transaction (committed first so a
            #    later indexing failure keeps the document row for inspection)
            with session_scope() as session:
                result = register_upload(
                    session=session,
                    owner_id=owner,
                    filename=entry["filename"],
                    data=data,
                    source_url=entry["canonical_url"],
                    settings=settings,
                    document_id=entry["id"],
                )
                doc_id = result.document.id
                duplicate = result.duplicate
                status = result.document.status
            if duplicate and status == "indexed" and not args.force:
                print(f"[skip] {entry['id']} ({doc_id}) already indexed")
                skipped += 1
                continue

            # 2) index in a second transaction
            with session_scope() as session:
                outcome = process_document(
                    session, doc_id, settings=settings, raise_errors=True
                )
            print(
                f"[ok  ] {entry['id']:<32} -> {outcome.chunk_count:4d} chunks "
                f"({entry['filename']})"
            )
            ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {entry['id']}: {exc}")
            failed += 1

    print(f"\nIndexed: {ok}  skipped: {skipped}  failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
