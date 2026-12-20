#!/usr/bin/env python3
"""Validate the evaluation dataset against the indexed corpus.

Every anchor must be supported by at least one indexed chunk of the labelled
document (under the same rule used by the metrics), and every expected
document id must exist in the database. Exits non-zero on problems.

Usage:
    python scripts/validate_dataset.py [--dataset PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sqlalchemy import select  # noqa: E402

from ragdoc.config import get_settings  # noqa: E402
from ragdoc.db.models import Chunk, Document  # noqa: E402
from ragdoc.db.session import session_scope  # noqa: E402
from ragdoc.evaluation.dataset import load_dataset  # noqa: E402
from ragdoc.evaluation.metrics import anchor_supported  # noqa: E402
from ragdoc.retrieval.types import RetrievedChunk  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()

    settings = get_settings()
    path = Path(args.dataset) if args.dataset else settings.eval_dataset_path
    questions = load_dataset(path)

    problems: list[str] = []
    with session_scope() as session:
        docs = {
            d.id: d
            for d in session.execute(select(Document)).scalars().all()
        }
        for q in questions:
            for doc_id in q.expected_document_ids:
                if doc_id not in docs:
                    problems.append(f"{q.id}: expected document '{doc_id}' not indexed")
            for anchor in q.expected_anchors:
                if anchor.document_id not in docs:
                    problems.append(
                        f"{q.id}: anchor document '{anchor.document_id}' not indexed"
                    )
                    continue
                rows = session.execute(
                    select(Chunk).where(Chunk.document_id == anchor.document_id)
                ).scalars().all()
                candidates = [
                    RetrievedChunk(
                        chunk_id=r.id,
                        document_id=r.document_id,
                        filename="",
                        title=None,
                        text=r.text,
                        chunk_index=r.chunk_index,
                        page_start=r.page_start,
                        page_end=r.page_end,
                        section=r.section,
                    )
                    for r in rows
                ]
                if not any(anchor_supported(anchor, c) for c in candidates):
                    problems.append(
                        f"{q.id}: anchor {anchor.document_id!r} p{anchor.page} "
                        f"{anchor.text[:60]!r} not found in any indexed chunk"
                    )

    print(f"Validated {len(questions)} questions against the indexed corpus.")
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for p in problems:
            print("  -", p)
        return 1
    print("All anchors and document ids check out.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
