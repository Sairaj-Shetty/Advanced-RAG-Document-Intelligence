#!/usr/bin/env python3
"""Execute the RAG evaluation pipeline and write JSON + Markdown reports.

Runs the configured comparison matrix (see ragdoc.evaluation.runner
DEFAULT_CONFIGS): each chunking strategy re-indexes the corpus, then every
question is executed against each retrieval configuration. All metrics come
from actually executing the pipeline - nothing is hardcoded.

Usage:
    python scripts/run_evaluation.py [--name RUN_NAME] [--owner OWNER]
                                     [--configs name1,name2]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ragdoc.config import get_settings  # noqa: E402
from ragdoc.evaluation.report import save_run_files  # noqa: E402
from ragdoc.evaluation.runner import DEFAULT_CONFIGS, run_evaluation  # noqa: E402
from ragdoc.logging_conf import configure_logging  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default=None, help="run name (default: timestamped)")
    ap.add_argument("--owner", default=None)
    ap.add_argument("--configs", default=None, help="comma-separated subset of config names")
    args = ap.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    owner = args.owner or settings.default_owner

    specs = DEFAULT_CONFIGS
    if args.configs:
        wanted = [c.strip() for c in args.configs.split(",") if c.strip()]
        by_name = {s.name: s for s in DEFAULT_CONFIGS}
        unknown = [w for w in wanted if w not in by_name]
        if unknown:
            print(f"unknown configs {unknown}; valid: {sorted(by_name)}")
            return 2
        specs = [by_name[w] for w in wanted]

    started = time.perf_counter()
    outcome = run_evaluation(
        owner_id=owner,
        specs=specs,
        settings=settings,
        persist=True,
        run_name=args.name,
    )
    elapsed = time.perf_counter() - started

    run_data = {
        "run_name": outcome["run_name"],
        "run_id": outcome["run_id"],
        "dataset_path": str(settings.eval_dataset_path),
        "dataset_size": outcome["dataset_size"],
        "provider": "extractive",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(elapsed, 1),
        "results": outcome["results"],
    }
    paths = save_run_files(run_data, settings.eval_results_dir)

    print(f"\nEvaluation finished in {elapsed:.1f}s")
    print(f"  JSON report:     {paths['json']}")
    print(f"  Markdown report: {paths['markdown']}")
    print("\nSummary:")
    for res in outcome["results"]:
        s = res["summary"]
        m = s["metrics"]
        print(
            f"  {s['config']:<26} P@k={m['precision_at_k']:.3f} "
            f"R@k={m['recall_at_k']:.3f} hit={m['hit_at_k']:.3f} "
            f"faith={m['faithfulness']:.3f} cite={m['citation_correctness']:.3f} "
            f"abstain_acc={s['abstention_accuracy']:.3f} "
            f"p50={s['latency_ms']['p50']:.0f}ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
