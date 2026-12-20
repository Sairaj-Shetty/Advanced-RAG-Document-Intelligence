# Windows setup (PowerShell)

Step-by-step setup on a clean Windows 10/11 machine with PowerShell.

## 1. Install Python 3.11

- Download the **64-bit** installer from python.org (3.11.x).
- During setup tick **“Add python.exe to PATH”**.
- Verify:

```powershell
py -3.11 --version    # Python 3.11.x
```

> The project pins `tokenizers<1` and uses ONNX Runtime; Python 3.11 is the tested
> version.3.12 generally works but is not the CI target.

## 2. Clone the repository

```powershell
git clone https://github.com/Sairaj-Shetty/RAG-document.git
cd RAG-document
```

## 3. Virtual environment

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned   # if activation is blocked
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Deactivate later with `deactivate`.

## 4. Environment file

```powershell
Copy-Item .env.example .env
notepad .env
```

Set at least:

```dotenv
LLM_PROVIDER=extractive          # or "openai" + OPENAI_API_KEY=sk-...
DEFAULT_OWNER=default-user
```

`DATABASE_URL` is unnecessary for the embedded dev database (the dev server writes
`data/pg_uri` for you). For Docker/production set it explicitly, always with the
`+psycopg` driver prefix:

```dotenv
DATABASE_URL=postgresql+psycopg://ragdoc:ragdoc@localhost:5432/ragdoc
```

Secrets stay in `.env` (git-ignored) — never commit them.

## 5. Download models (~175 MB)

```powershell
python scripts\download_models.py
```

Expected output: both tarballs fetched from the npm registry, sha256 verified,
extracted to `models\embedding\` and `models\reranker\...`, and an ONNX smoke test
passed.

## 6. Corpus

The 11 public documents are committed under `data\corpus\files\` with provenance in
`data\corpus\manifest.json`. To re-fetch or verify:

```powershell
python scripts\fetch_corpus.py --verify
```

## 7. Database + migrations + ingest

```powershell
# terminal A — embedded PostgreSQL (no system install needed)
python scripts\pg_dev_server.py

# terminal B — apply schema and index the corpus
$env:DATABASE_URL = (Get-Content data\pg_uri -Raw).Trim() -replace '^postgresql://', 'postgresql+psycopg://'
alembic upgrade head
python scripts\ingest_corpus.py
```

Success line: `Indexed: 11  skipped: 0  failed: 0`.

> If PowerShell blocks script execution: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## 8. Run the stack

```powershell
# terminal B — REST API
uvicorn ragdoc.api.app:app --host 0.0.0.0 --port 8000

# terminal C — frontend
$env:RAGDOC_API_URL = 'http://127.0.0.1:8000'
streamlit run frontend\app.py --server.address 0.0.0.0 --server.port 8501
```

Open <http://localhost:8501> (API docs at <http://localhost:8000/api/openapi.json>).

## 9. Tests

```powershell
pytest -q
```

Notes for Windows:

- Tests start an **embedded PostgreSQL** (`pgserver` wheel) in a temp folder — no
  service installation, no ports to configure (Unix-socket only).
- If the port/socket is in use by another test run, simply re-run; each session gets
  its own data directory.
- Models are loaded once per session; the first run is slower (~30–60 s).

## 10. Evaluation run (optional)

```powershell
$env:DATABASE_URL = (Get-Content data\pg_uri -Raw).Trim() -replace '^postgresql://', 'postgresql+psycopg://'
python scripts\run_evaluation.py --name win-smoke --configs recursive_hybrid_rerank
```

Reports land in `data\eval\results\win-smoke.json` / `.md`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded … scripts disabled` | `Set-ExecutionPolicy -Scope Process RemoteSigned` |
| `python` opens Microsoft Store | Install Python from python.org and re-open PowerShell; use `py -3.11` explicitly |
| `Permission denied` writing `data\pgdata` | Close programs locking the folder; delete `data\pgdata` to let the dev server recreate it |
| `psycopg` import error | Confirm `DATABASE_URL` starts with `postgresql+psycopg://` |
| Streamlit “Backend unreachable” | Start uvicorn first; check `RAGDOC_API_URL` in Settings page |
| Models missing | `python scripts\download_models.py` (needs internet once) |
