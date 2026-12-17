"""Server-side REST client for the RAG backend.

All requests are made from the Streamlit server process (not the browser),
so the frontend works both on a local machine and behind a reverse proxy.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_BASE_URL = os.environ.get("RAGDOC_API_URL", "http://127.0.0.1:8000")
API_PREFIX = "/api/v1"


class ApiError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class ApiClient:
    def __init__(self, base_url: str | None = None, owner_id: str | None = None, api_key: str | None = None) -> None:
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.owner_id = owner_id
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.owner_id:
            headers["X-Owner-Id"] = self.owner_id
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{API_PREFIX}{path}"
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.request(method, url, headers=self._headers(), **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"Cannot reach backend at {self.base_url}: {exc}") from exc
        if resp.status_code >= 400:
            message = resp.text[:800]
            try:
                data = resp.json()
                message = data.get("error", {}).get("message") or data.get("detail") or message
            except ValueError:
                pass
            raise ApiError(resp.status_code, message)
        if resp.status_code == 204 or not resp.content:
            return None
        return resp.json()

    # -- system ---------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/health")

    def settings(self) -> dict:
        return self._request("GET", "/settings")

    # -- documents ------------------------------------------------------
    def upload(self, filename: str, content: bytes, source_url: str | None = None) -> dict:
        files = {"file": (filename, content)}
        data = {"source_url": source_url} if source_url else {}
        return self._request("POST", "/documents/upload", files=files, data=data)

    def documents(self, page: int = 1, page_size: int = 50, q: str | None = None) -> dict:
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if q:
            params["q"] = q
        return self._request("GET", "/documents", params=params)

    def document(self, document_id: str) -> dict:
        return self._request("GET", f"/documents/{document_id}")

    def chunks(self, document_id: str, page: int = 1, page_size: int = 100) -> dict:
        return self._request(
            "GET", f"/documents/{document_id}/chunks", params={"page": page, "page_size": page_size}
        )

    def index_document(self, document_id: str) -> dict:
        return self._request("POST", f"/documents/{document_id}/index")

    def delete_document(self, document_id: str) -> dict:
        return self._request("DELETE", f"/documents/{document_id}")

    # -- search / ask ---------------------------------------------------
    def search(self, query: str, top_k: int = 8, retrieval_config: str = "hybrid_rerank",
               document_ids: list[str] | None = None) -> dict:
        return self._request(
            "POST",
            "/search",
            json={
                "query": query,
                "top_k": top_k,
                "retrieval_config": retrieval_config,
                "document_ids": document_ids or None,
            },
        )

    def ask(self, question: str, conversation_id: str | None = None,
            document_ids: list[str] | None = None, retrieval_config: str = "hybrid_rerank",
            top_k: int | None = None) -> dict:
        return self._request(
            "POST",
            "/ask",
            json={
                "question": question,
                "conversation_id": conversation_id,
                "document_ids": document_ids or None,
                "retrieval_config": retrieval_config,
                "top_k": top_k,
            },
        )

    # -- conversations --------------------------------------------------
    def create_conversation(self, title: str = "New conversation",
                            document_ids: list[str] | None = None) -> dict:
        return self._request(
            "POST", "/conversations", json={"title": title, "document_ids": document_ids or []}
        )

    def conversations(self) -> list[dict]:
        return self._request("GET", "/conversations")

    def conversation_messages(self, conversation_id: str) -> dict:
        return self._request("GET", f"/conversations/{conversation_id}/messages")

    def delete_conversation(self, conversation_id: str) -> dict:
        return self._request("DELETE", f"/conversations/{conversation_id}")

    # -- analysis -------------------------------------------------------
    def summarize(self, document_id: str, max_sentences: int = 8) -> dict:
        return self._request(
            "POST", "/analysis/summarize", json={"document_id": document_id, "max_sentences": max_sentences}
        )

    def compare(self, document_a: str, document_b: str) -> dict:
        return self._request(
            "POST", "/analysis/compare", json={"document_a": document_a, "document_b": document_b}
        )

    def entities(self, document_id: str) -> dict:
        return self._request("POST", "/analysis/entities", json={"document_id": document_id})

    # -- evaluation -----------------------------------------------------
    def eval_runs(self) -> dict:
        return self._request("GET", "/evaluation/runs")

    def eval_start(self, name: str | None, config_names: list[str] | None) -> dict:
        return self._request(
            "POST", "/evaluation/runs", json={"name": name, "config_names": config_names or None}
        )

    def eval_report(self, run_id: str) -> dict:
        return self._request("GET", f"/evaluation/runs/{run_id}/report")

    def eval_results(self, run_id: str, config_name: str | None = None) -> dict:
        params = {"config_name": config_name} if config_name else {}
        return self._request("GET", f"/evaluation/runs/{run_id}/results", params=params)
