#!/usr/bin/env python3
"""Download the pre-trained ONNX models used by the platform.

The models are vendored inside public npm packages (registry.npmjs.org), which
keeps the download reproducible and independent of model hubs:

* ``@maycombhq/embed-model``  - all-MiniLM-L6-v2 sentence embedding model
  (fp32 ONNX + WordPiece tokenizer + Apache-2.0 license), described by its
  package metadata as "all-MiniLM-L6-v2 as fp32 ONNX, its tokenizer and licence".

* ``kontexta-reranker-model`` - bundles the official Xenova export of
  ``cross-encoder/ms-marco-MiniLM-L-6-v2`` (ONNX + tokenizer), the classic
  MS MARCO passage-ranking cross-encoder used for reranking.

Both source models are Apache-2.0 licensed derivative works of Microsoft
MiniLM checkpoints; see models/ATTRIBUTION.md written by this script.

Usage:
    python scripts/download_models.py            # download if missing
    python scripts/download_models.py --force    # re-download
    python scripts/download_models.py --verify   # check existing files
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PACKAGES = [
    {
        "name": "@maycombhq/embed-model",
        "version": "2.0.0-beta.1",
        "tarball": "https://registry.npmjs.org/@maycombhq/embed-model/-/embed-model-2.0.0-beta.1.tgz",
        "sha256": "28e79c29a7009339caaa0e04976b3c7774aaeb8a968bdce48d02e6f32aa2d824",
        "members": {
            "package/model.onnx": "embedding/model.onnx",
            "package/tokenizer.json": "embedding/tokenizer.json",
            "package/LICENSE": "embedding/LICENSE",
            "package/MODEL-CARD.md": "embedding/MODEL-CARD.md",
            "package/package.json": "embedding/source-package.json",
        },
    },
    {
        "name": "kontexta-reranker-model",
        "version": "1.1.0",
        "tarball": "https://registry.npmjs.org/kontexta-reranker-model/-/kontexta-reranker-model-1.1.0.tgz",
        "sha256": "36cad4891b0c0c806d945f427099307e14f41fd5241f56581491cfa1ea3f4d33",
        "members": {
            "package/models/Xenova/ms-marco-MiniLM-L-6-v2/onnx/model.onnx": "reranker/ms-marco-MiniLM-L-6-v2/onnx/model.onnx",
            "package/models/Xenova/ms-marco-MiniLM-L-6-v2/tokenizer.json": "reranker/ms-marco-MiniLM-L-6-v2/tokenizer.json",
            "package/models/Xenova/ms-marco-MiniLM-L-6-v2/tokenizer_config.json": "reranker/ms-marco-MiniLM-L-6-v2/tokenizer_config.json",
            "package/models/Xenova/ms-marco-MiniLM-L-6-v2/config.json": "reranker/ms-marco-MiniLM-L-6-v2/config.json",
            "package/README.md": "reranker/README.md",
            "package/package.json": "reranker/source-package.json",
        },
    },
]

ATTRIBUTION = """# Model attribution

This directory is populated by `scripts/download_models.py` and is **not**
committed to git.

## Embedding model - `embedding/`

* Model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, mean-pooled, L2-normalised)
* Format: fp32 ONNX export + HuggingFace `tokenizer.json`
* Obtained from: npm package `@maycombhq/embed-model@2.0.0-beta.1`
  (https://www.npmjs.com/package/@maycombhq/embed-model)
* Upstream license: Apache License 2.0 (see `embedding/LICENSE`)
* Upstream model card: `embedding/MODEL-CARD.md`

## Reranker - `reranker/ms-marco-MiniLM-L-6-v2/`

* Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (logits over query/passage pairs)
* Format: ONNX export from the Xenova conversion + HuggingFace `tokenizer.json`
* Obtained from: npm package `kontexta-reranker-model@1.1.0`
  (https://www.npmjs.com/package/kontexta-reranker-model)
* Upstream model: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2
* Upstream license: Apache License 2.0
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ragdoc-setup/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def install_package(pkg: dict, models_dir: Path, force: bool) -> list[str]:
    problems: list[str] = []
    targets = {rel: models_dir / rel for rel in pkg["members"].values()}
    if not force and all(p.exists() for p in targets.values()):
        print(f"  [skip] {pkg['name']} already installed")
        return problems

    print(f"  [get ] {pkg['tarball']}")
    blob = download(pkg["tarball"])
    digest = hashlib.sha256(blob).hexdigest()
    if digest != pkg["sha256"]:
        problems.append(f"{pkg['name']}: sha256 mismatch ({digest})")
        return problems

    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        names = set(tar.getnames())
        for member, dest_rel in pkg["members"].items():
            if member not in names:
                problems.append(f"{pkg['name']}: missing member {member}")
                continue
            dest = targets[dest_rel]
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            assert src is not None
            dest.write_bytes(src.read())
            print(f"  [ok  ] {dest_rel} ({dest.stat().st_size:,} bytes)")
    return problems


def verify(models_dir: Path) -> int:
    missing = []
    for pkg in PACKAGES:
        for rel in pkg["members"].values():
            if not (models_dir / rel).exists():
                missing.append(rel)
    for rel in ("embedding/model.onnx", "reranker/ms-marco-MiniLM-L-6-v2/onnx/model.onnx"):
        p = models_dir / rel
        if p.exists() and p.stat().st_size < 1_000_000:
            missing.append(f"{rel} (suspiciously small - LFS pointer?)")
    if missing:
        print("MISSING/INVALID:")
        for m in missing:
            print("  -", m)
        return 1
    print("All model files present.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--verify", action="store_true", help="only verify existing files")
    ap.add_argument("--models-dir", default=None, help="override models directory")
    args = ap.parse_args()

    models_dir = Path(args.models_dir) if args.models_dir else REPO_ROOT / "models"

    if args.verify:
        return verify(models_dir)

    print(f"Installing models into {models_dir}")
    problems: list[str] = []
    for pkg in PACKAGES:
        problems.extend(install_package(pkg, models_dir, args.force))

    (models_dir / "ATTRIBUTION.md").write_text(ATTRIBUTION, encoding="utf-8")
    state = {
        "packages": [
            {"name": p["name"], "version": p["version"], "tarball": p["tarball"], "sha256": p["sha256"]}
            for p in PACKAGES
        ]
    }
    (models_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  -", p)
        return 1
    print("Done. Run `python scripts/download_models.py --verify` to re-check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
