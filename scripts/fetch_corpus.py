#!/usr/bin/env python3
"""Fetch the reproducible public-domain / open-licence evaluation corpus.

Every file listed below is fetched from a public GitHub mirror of an
originally public source (IETF RFC texts, U.S. government reports and data).
The script records, for each document:

* canonical source URL (where the document is published by its issuer),
* the exact URL the bytes were fetched from,
* retrieval date, byte size and SHA-256,
* licensing information.

Usage:
    python scripts/fetch_corpus.py            # download into data/corpus/files
    python scripts/fetch_corpus.py --verify   # re-hash local files vs manifest
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "data" / "corpus"
FILES_DIR = CORPUS_DIR / "files"
MANIFEST = CORPUS_DIR / "manifest.json"

TODAY = "2026-12-17"

IETF_LICENSE = (
    "IETF Trust - RFC text may be reproduced and redistributed with attribution "
    "(RFC 5378 / BCP 78). Canonical text at rfc-editor.org."
)
USGOV_LICENSE = (
    "U.S. Government work - not subject to copyright in the United States "
    "(17 U.S.C. 105). Public domain."
)

DOCUMENTS = [
    # ---------------------------------------------------------------- RFCs
    {
        "id": "rfc0791-internet-protocol",
        "filename": "rfc791.txt",
        "title": "RFC 791 - Internet Protocol",
        "type": "txt",
        "repo": "scriptzteam/rfcs",
        "path": "rfcs/rfc791.txt",
        "canonical_url": "https://www.rfc-editor.org/rfc/rfc791.txt",
        "license": IETF_LICENSE,
        "source_kind": "public standard",
    },
    {
        "id": "rfc1035-domain-names",
        "filename": "rfc1035.txt",
        "title": "RFC 1035 - Domain Names: Implementation and Specification",
        "type": "txt",
        "repo": "scriptzteam/rfcs",
        "path": "rfcs/rfc1035.txt",
        "canonical_url": "https://www.rfc-editor.org/rfc/rfc1035.txt",
        "license": IETF_LICENSE,
        "source_kind": "public standard",
    },
    {
        "id": "rfc8259-json",
        "filename": "rfc8259.txt",
        "title": "RFC 8259 - The JavaScript Object Notation (JSON) Data Interchange Format",
        "type": "txt",
        "repo": "scriptzteam/rfcs",
        "path": "rfcs/rfc8259.txt",
        "canonical_url": "https://www.rfc-editor.org/rfc/rfc8259.txt",
        "license": IETF_LICENSE,
        "source_kind": "public standard",
    },
    {
        "id": "rfc3339-timestamps",
        "filename": "rfc3339.txt",
        "title": "RFC 3339 - Date and Time on the Internet: Timestamps",
        "type": "txt",
        "repo": "scriptzteam/rfcs",
        "path": "rfcs/rfc3339.txt",
        "canonical_url": "https://www.rfc-editor.org/rfc/rfc3339.txt",
        "license": IETF_LICENSE,
        "source_kind": "public standard",
    },
    {
        "id": "rfc4180-csv",
        "filename": "rfc4180.txt",
        "title": "RFC 4180 - Common Format and MIME Type for Comma-Separated Values (CSV) Files",
        "type": "txt",
        "repo": "scriptzteam/rfcs",
        "path": "rfcs/rfc4180.txt",
        "canonical_url": "https://www.rfc-editor.org/rfc/rfc4180.txt",
        "license": IETF_LICENSE,
        "source_kind": "public standard",
    },
    {
        "id": "rfc6455-websocket",
        "filename": "rfc6455.txt",
        "title": "RFC 6455 - The WebSocket Protocol",
        "type": "txt",
        "repo": "scriptzteam/rfcs",
        "path": "rfcs/rfc6455.txt",
        "canonical_url": "https://www.rfc-editor.org/rfc/rfc6455.txt",
        "license": IETF_LICENSE,
        "source_kind": "public standard",
    },
    # ------------------------------------------------------ U.S. gov (EPA)
    {
        "id": "epa-hem4-qaqc-report",
        "filename": "hem4_qaqc_report_2020.pdf",
        "title": "HEM4 QA/QC Report (U.S. EPA, November 2020)",
        "type": "pdf",
        "repo": "USEPA/HEM5",
        "path": "HEM4_QA-QC_Report_11-9-2020.pdf",
        "canonical_url": "https://github.com/USEPA/HEM5/blob/main/HEM4_QA-QC_Report_11-9-2020.pdf",
        "license": USGOV_LICENSE,
        "source_kind": "government report",
    },
    {
        "id": "epa-anaconda-setup",
        "filename": "how_to_setup_anaconda.docx",
        "title": "How to setup Anaconda (U.S. EPA HEM5 environment notes)",
        "type": "docx",
        "repo": "USEPA/HEM5",
        "path": "environment/How to setup Anaconda.docx",
        "canonical_url": "https://github.com/USEPA/HEM5/blob/main/environment/How%20to%20setup%20Anaconda.docx",
        "license": USGOV_LICENSE,
        "source_kind": "government technical documentation",
    },
    {
        "id": "epa-alt-rec-receptors",
        "filename": "alt_rec_receptors.csv",
        "title": "HEM4 alternative receptor input file (alt_rec.csv, U.S. EPA)",
        "type": "csv",
        "repo": "USEPA/HEM5",
        "path": "fixtures/input/alt_rec.csv",
        "canonical_url": "https://github.com/USEPA/HEM5/blob/main/fixtures/input/alt_rec.csv",
        "license": USGOV_LICENSE,
        "source_kind": "government reference data",
    },
    # ------------------------------------------------------ U.S. gov (NASA)
    {
        "id": "nasa-gfr-overview-paper",
        "filename": "overview_of_gfr_aiaa_2016_1061.pdf",
        "title": "Overview of the Generalized Fluid System (GFR) Framework (AIAA 2016-1061, NASA)",
        "type": "pdf",
        "repo": "nasa/GFR",
        "path": "doc/Overview_of_GFR_AIAA-2016-1061.pdf",
        "canonical_url": "https://github.com/nasa/GFR/blob/master/doc/Overview_of_GFR_AIAA-2016-1061.pdf",
        "license": USGOV_LICENSE,
        "source_kind": "government technical paper",
    },
    {
        "id": "nasa-gfr-inputs",
        "filename": "gfr_inputs_documentation.pdf",
        "title": "GFR Inputs Documentation (NASA)",
        "type": "pdf",
        "repo": "nasa/GFR",
        "path": "doc/inputs.pdf",
        "canonical_url": "https://github.com/nasa/GFR/blob/master/doc/inputs.pdf",
        "license": USGOV_LICENSE,
        "source_kind": "government technical documentation",
    },
]


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "ragdoc-corpus/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def default_branch(repo: str) -> str:
    data = json.loads(_http_get(f"https://api.github.com/repos/{repo}"))
    return data.get("default_branch", "main")


def fetch_entry(entry: dict, branch_cache: dict[str, str]) -> tuple[bytes, str]:
    repo, path = entry["repo"], entry["path"]
    if repo not in branch_cache:
        branch_cache[repo] = default_branch(repo)
    branch = branch_cache[repo]
    quoted_path = urllib.parse.quote(path)
    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{quoted_path}"
    try:
        blob = _http_get(raw_url)
        fetched_from = raw_url
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        # Fallback for restricted networks: GitHub contents API (raw media type).
        quoted = "/".join(urllib.parse.quote(p, safe="") for p in path.split("/"))
        api_url = f"https://api.github.com/repos/{repo}/contents/{quoted}?ref={branch}"
        blob = _http_get(api_url, headers={
            "User-Agent": "ragdoc-corpus/1.0",
            "Accept": "application/vnd.github.raw",
        })
        fetched_from = api_url
    return blob, fetched_from


def cmd_fetch() -> int:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    branch_cache: dict[str, str] = {}
    manifest_docs = []
    failures = []
    for entry in DOCUMENTS:
        dest = FILES_DIR / entry["filename"]
        try:
            blob, fetched_from = fetch_entry(entry, branch_cache)
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append(f"{entry['id']}: {exc}")
            continue
        if len(blob) < 200:
            failures.append(f"{entry['id']}: suspiciously small ({len(blob)} bytes)")
            continue
        dest.write_bytes(blob)
        manifest_docs.append({
            "id": entry["id"],
            "filename": entry["filename"],
            "title": entry["title"],
            "type": entry["type"],
            "source_kind": entry["source_kind"],
            "canonical_url": entry["canonical_url"],
            "fetched_from": fetched_from,
            "mirror_repo": entry["repo"],
            "mirror_path": entry["path"],
            "retrieved_at": TODAY,
            "license": entry["license"],
            "byte_size": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        })
        print(f"[ok] {entry['filename']:<40} {len(blob):>10,} bytes")

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        return 1

    manifest = {
        "name": "ragdoc-public-eval-corpus",
        "generated_by": "scripts/fetch_corpus.py",
        "retrieved_at": TODAY,
        "document_count": len(manifest_docs),
        "documents": manifest_docs,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {MANIFEST} ({len(manifest_docs)} documents)")
    return 0


def cmd_verify() -> int:
    if not MANIFEST.exists():
        print("manifest.json missing; run without --verify first")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = []
    for doc in manifest["documents"]:
        path = FILES_DIR / doc["filename"]
        if not path.exists():
            bad.append(f"{doc['filename']}: missing")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != doc["sha256"]:
            bad.append(f"{doc['filename']}: sha256 mismatch")
    if bad:
        print("VERIFY FAILED:")
        for b in bad:
            print("  -", b)
        return 1
    print(f"Verified {len(manifest['documents'])} documents against manifest.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    return cmd_verify() if args.verify else cmd_fetch()


if __name__ == "__main__":
    sys.exit(main())
