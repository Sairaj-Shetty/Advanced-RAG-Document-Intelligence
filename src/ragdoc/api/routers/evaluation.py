"""Evaluation execution and result retrieval endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ragdoc.api.deps import check_api_key, get_db, get_owner
from ragdoc.api.schemas import EvalRunCreate, EvalRunListResponse, EvalRunOut
from ragdoc.config import Settings, get_settings
from ragdoc.db.models import EvalResult, EvalRun
from ragdoc.evaluation.dataset import load_dataset
from ragdoc.evaluation.report import render_report
from ragdoc.evaluation.runner import DEFAULT_CONFIGS, run_evaluation
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/evaluation", tags=["evaluation"], dependencies=[Depends(check_api_key)]
)


@router.post("/runs", response_model=EvalRunOut, status_code=201)
def start_run(
    body: EvalRunCreate,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EvalRunOut:
    specs = DEFAULT_CONFIGS
    if body.config_names:
        by_name = {s.name: s for s in DEFAULT_CONFIGS}
        unknown = [n for n in body.config_names if n not in by_name]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"unknown config names {unknown}; valid: {sorted(by_name)}",
            )
        specs = [by_name[n] for n in body.config_names]

    started = time.perf_counter()
    outcome = run_evaluation(
        owner_id=owner_id,
        specs=specs,
        settings=settings,
        session=db,
        persist=True,
        run_name=body.name,
    )
    logger.info(
        "Evaluation run %s finished in %.1fs", outcome["run_name"], time.perf_counter() - started
    )
    run = db.get(EvalRun, outcome["run_id"])
    if run is None:  # pragma: no cover
        raise HTTPException(status_code=500, detail="run disappeared after execution")
    return EvalRunOut.model_validate(run)


@router.get("/runs", response_model=EvalRunListResponse)
def list_runs(
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> EvalRunListResponse:
    rows = db.execute(select(EvalRun).order_by(EvalRun.created_at.desc()).limit(50)).scalars().all()
    return EvalRunListResponse(items=[EvalRunOut.model_validate(r) for r in rows])


@router.get("/runs/{run_id}", response_model=EvalRunOut)
def get_run(
    run_id: str,
    db: Session = Depends(get_db),
) -> EvalRunOut:
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return EvalRunOut.model_validate(run)


@router.get("/runs/{run_id}/results")
def get_results(
    run_id: str,
    config_name: str | None = None,
    db: Session = Depends(get_db),
) -> dict:
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    stmt = select(EvalResult).where(EvalResult.run_id == run_id)
    if config_name:
        stmt = stmt.where(EvalResult.config_name == config_name)
    rows = db.execute(stmt.order_by(EvalResult.question_id.asc())).scalars().all()
    return {
        "run_id": run_id,
        "items": [
            {
                "question_id": r.question_id,
                "config_name": r.config_name,
                **r.payload,
            }
            for r in rows
        ],
    }


@router.get("/runs/{run_id}/report")
def get_report(
    run_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict:
    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    rows = db.execute(
        select(EvalResult).where(EvalResult.run_id == run_id)
    ).scalars().all()

    # Reconstruct per-config rows in the same shape used by render_report.
    by_config: dict[str, list] = {}
    for r in rows:
        by_config.setdefault(r.config_name, []).append(r.payload)
    results = []
    summary_list = (run.summary or {}).get("configs", [])
    summary_by_name = {s.get("config"): s for s in summary_list}
    for config_name, per_question in by_config.items():
        summary = summary_by_name.get(config_name)
        if summary is None:
            summary = {"config": config_name, "metrics": {}, "chunking": {}, "retrieval_config": ""}
        results.append({"summary": summary, "per_question": per_question})

    report_md = render_report(
        {
            "run_name": run.name,
            "dataset_path": run.dataset_path,
            "dataset_size": run.dataset_size,
            "provider": (run.config or {}).get("provider", "extractive"),
            "generated_at": run.finished_at.isoformat() if run.finished_at else "",
            "results": results,
        }
    )
    return {"run_id": run_id, "markdown": report_md}
