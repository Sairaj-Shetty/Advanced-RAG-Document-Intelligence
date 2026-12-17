"""Evaluation runner: re-indexes the corpus per chunking configuration,
executes every dataset question against each retrieval configuration and
computes all metrics from :mod:`ragdoc.evaluation.metrics`."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ragdoc.chunking import ChunkingConfig
from ragdoc.config import Settings, get_settings
from ragdoc.db.models import Chunk, Document, DocumentStatus, EvalResult, EvalRun, utcnow
from ragdoc.evaluation.dataset import EvalQuestion, load_dataset
from ragdoc.evaluation.metrics import (
    aggregate,
    compute_answer_metrics,
    compute_retrieval_metrics,
    percentiles,
)
from ragdoc.generation.answering import GroundedAnswerer
from ragdoc.generation.llm import ExtractiveProvider, LLMProvider
from ragdoc.ingestion.pipeline import process_document
from ragdoc.logging_conf import get_logger
from ragdoc.retrieval.pipeline import RetrievalConfig

logger = get_logger(__name__)


@dataclass
class EvalConfigSpec:
    name: str
    retrieval_name: str  # dense | keyword | hybrid | hybrid_rerank
    chunking_strategy: str  # fixed | recursive | structure
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int | None = None
    description: str = ""

    @property
    def chunking_key(self) -> str:
        return f"{self.chunking_strategy}:{self.chunk_size}:{self.chunk_overlap}"


DEFAULT_CONFIGS: list[EvalConfigSpec] = [
    EvalConfigSpec(
        name="fixed_dense",
        retrieval_name="dense",
        chunking_strategy="fixed",
        description="Fixed-size chunking (800/150), dense vector retrieval only",
    ),
    EvalConfigSpec(
        name="recursive_hybrid",
        retrieval_name="hybrid",
        chunking_strategy="recursive",
        description="Recursive chunking (800/150), dense+keyword RRF fusion",
    ),
    EvalConfigSpec(
        name="recursive_hybrid_rerank",
        retrieval_name="hybrid_rerank",
        chunking_strategy="recursive",
        description="Recursive chunking (800/150), hybrid + cross-encoder reranking",
    ),
    EvalConfigSpec(
        name="structure_hybrid_rerank",
        retrieval_name="hybrid_rerank",
        chunking_strategy="structure",
        description="Structure-aware chunking (800/150), hybrid + cross-encoder reranking",
    ),
]


def _owner_documents(session: Session, owner_id: str) -> list[Document]:
    stmt = (
        select(Document)
        .where(Document.owner_id == owner_id, Document.status == DocumentStatus.INDEXED.value)
        .order_by(Document.created_at.asc())
    )
    return list(session.execute(stmt).scalars().all())


def reindex_for_spec(
    session: Session, owner_id: str, settings: Settings, spec: EvalConfigSpec
) -> dict[str, int]:
    """Re-process every indexed document with ONE spec's chunking strategy."""
    docs = _owner_documents(session, owner_id)
    if not docs:
        raise RuntimeError(
            f"no indexed documents for owner '{owner_id}'. "
            "Run `python scripts/ingest_corpus.py` first."
        )
    cfg = settings.model_copy(
        update={
            "chunking_strategy": spec.chunking_strategy,
            "chunk_size": spec.chunk_size,
            "chunk_overlap": spec.chunk_overlap,
        }
    )
    ChunkingConfig.from_settings(cfg)  # validates the combination
    total = 0
    for doc in docs:
        outcome = process_document(session, doc.id, settings=cfg, raise_errors=True)
        session.commit()  # per-document commit keeps PG and vector store in step
        total += outcome.chunk_count
    logger.info(
        "Re-indexed %d documents with chunking %s -> %d chunks",
        len(docs), spec.chunking_key, total,
    )
    session.commit()
    return {spec.chunking_key: total}


def reindex_documents(
    session: Session, owner_id: str, settings: Settings, specs: list[EvalConfigSpec]
) -> dict[str, int]:
    """Re-process documents for every distinct chunking key in ``specs``."""
    counts: dict[str, int] = {}
    for spec in specs:
        if spec.chunking_key in counts:
            continue
        counts.update(reindex_for_spec(session, owner_id, settings, spec))
    return counts


def run_single_config(
    session: Session,
    spec: EvalConfigSpec,
    questions: list[EvalQuestion],
    owner_id: str,
    settings: Settings,
    provider: LLMProvider | None = None,
) -> dict[str, Any]:
    provider = provider or ExtractiveProvider()
    answerer = GroundedAnswerer(provider=provider)
    rcfg = RetrievalConfig.from_settings(settings, spec.retrieval_name)
    if spec.top_k is not None:
        rcfg.top_k = spec.top_k

    per_question: list[dict[str, Any]] = []
    latencies: list[float] = []
    agg: dict[str, list[float]] = {
        "precision_at_k": [],
        "recall_at_k": [],
        "hit_at_k": [],
        "doc_recall_at_k": [],
        "faithfulness": [],
        "answer_relevance": [],
        "query_term_coverage": [],
        "citation_correctness": [],
        "citation_coverage": [],
    }
    abstention_correct = 0
    abstained = 0

    embedder = None
    try:
        from ragdoc.embeddings import get_embedder

        embedder = get_embedder()
    except Exception:  # noqa: BLE001 - relevance falls back to lexical coverage
        logger.warning("embedder unavailable; answer_relevance will be lexical-only")

    for q in questions:
        started = time.perf_counter()
        answer = answerer.answer(q.question, owner_id=owner_id, retrieval_config=rcfg)
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(latency_ms)

        r_metrics = compute_retrieval_metrics(q, answer.retrieval.chunks)
        a_metrics = compute_answer_metrics(q, answer, embedder=embedder)
        am = a_metrics.to_dict()
        rm = r_metrics.to_dict()

        for key in (
            "faithfulness",
            "answer_relevance",
            "query_term_coverage",
            "citation_correctness",
            "citation_coverage",
        ):
            agg[key].append(float(am[key]))
        for key in ("precision_at_k", "recall_at_k", "hit_at_k", "doc_recall_at_k"):
            agg[key].append(float(rm[key]))
        if a_metrics.abstention_correct:
            abstention_correct += 1
        if a_metrics.abstained:
            abstained += 1

        per_question.append(
            {
                "question_id": q.id,
                "type": q.type,
                "answerable": q.answerable,
                "question": q.question,
                "answer": answer.answer_text,
                "provider": answer.provider,
                "insufficient": answer.insufficient,
                "latency_ms": round(latency_ms, 2),
                "retrieval_config": rcfg.name,
                "retrieved_chunk_ids": [c.chunk_id for c in answer.retrieval.chunks],
                "retrieval": r_metrics.to_dict(),
                "answer_metrics": a_metrics.to_dict(),
                "citations": [c.to_dict() for c in answer.citations],
                "notes": answer.notes,
            }
        )

    # de-duplicate keys appended twice (retrieval + answer lists share names)
    summary: dict[str, Any] = {
        "config": spec.name,
        "retrieval_config": rcfg.name,
        "chunking": {
            "strategy": spec.chunking_strategy,
            "chunk_size": spec.chunk_size,
            "overlap": spec.chunk_overlap,
        },
        "question_count": len(questions),
        "abstained_count": abstained,
        "abstention_accuracy": round(abstention_correct / len(questions), 4) if questions else 0.0,
        "latency_ms": percentiles(latencies),
        "metrics": {},
    }
    # aggregate means (values were appended once per metric per question)
    for key, values in agg.items():
        # each metric list may contain exactly len(questions) entries
        summary["metrics"][key] = round(sum(values) / len(values), 4) if values else 0.0
    return {"summary": summary, "per_question": per_question}


def run_evaluation(
    owner_id: str,
    specs: list[EvalConfigSpec] | None = None,
    questions: list[EvalQuestion] | None = None,
    settings: Settings | None = None,
    session: Session | None = None,
    provider: LLMProvider | None = None,
    persist: bool = True,
    run_name: str | None = None,
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full evaluation matrix and optionally persist to PostgreSQL."""
    settings = settings or get_settings()
    specs = specs or DEFAULT_CONFIGS
    questions = questions or load_dataset(dataset_path or settings.eval_dataset_path)

    own_session = session is None
    if own_session:
        from ragdoc.db.session import session_scope

        cm = session_scope()
        session = cm.__enter__()
    try:
        reindex_counts: dict[str, int] = {}
        last_chunking_key: str | None = None

        run = None
        if persist:
            run = EvalRun(
                id=uuid.uuid4().hex,
                name=run_name or f"eval-{utcnow().strftime('%Y%m%d-%H%M%S')}",
                status="running",
                config={
                    "configs": [vars(s) for s in specs],
                    "owner_id": owner_id,
                    "provider": provider.name if provider else ExtractiveProvider().name,
                },
                dataset_path=str(settings.eval_dataset_path),
                dataset_size=len(questions),
                started_at=utcnow(),
            )
            session.add(run)
            session.commit()

        results: list[dict[str, Any]] = []
        try:
            for spec in specs:
                # Re-index right before evaluating so each config runs against
                # ITS OWN chunking strategy (never a stale/foreign index).
                if spec.chunking_key != last_chunking_key:
                    reindex_counts = reindex_for_spec(session, owner_id, settings, spec)
                    last_chunking_key = spec.chunking_key
                logger.info("Evaluating config %s ...", spec.name)
                result = run_single_config(
                    session, spec, questions, owner_id, settings, provider=provider
                )
                result["config_spec"] = vars(spec)
                result["reindex_chunk_counts"] = dict(reindex_counts)
                results.append(result)
                if persist and run is not None:
                    for pq in result["per_question"]:
                        session.add(
                            EvalResult(
                                run_id=run.id,
                                question_id=pq["question_id"],
                                config_name=spec.name,
                                payload=pq,
                            )
                        )
                    session.commit()
            if persist and run is not None:
                run.status = "completed"
                run.finished_at = utcnow()
                run.summary = {"configs": [r["summary"] for r in results]}
                session.commit()
        except Exception as exc:  # noqa: BLE001
            if persist and run is not None:
                run.status = "failed"
                run.error_message = str(exc)[:4000]
                run.finished_at = utcnow()
                session.commit()
            raise

        return {
            "run_id": run.id if run else None,
            "run_name": run.name if run else None,
            "dataset_size": len(questions),
            "results": results,
        }
    finally:
        if own_session:
            cm.__exit__(None, None, None)  # type: ignore[possibly-undefined]
