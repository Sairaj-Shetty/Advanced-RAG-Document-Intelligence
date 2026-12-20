"""Pydantic request/response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------- documents
class DocumentOut(ORMModel):
    id: str
    owner_id: str
    filename: str
    doc_type: str
    content_type: str
    byte_size: int
    sha256: str
    title: str | None = None
    source_url: str | None = None
    page_count: int | None = None
    language: str | None = None
    status: str
    error_message: str | None = None
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_")
    created_at: datetime
    updated_at: datetime


class UploadResponse(BaseModel):
    document: DocumentOut
    duplicate: bool = False
    warnings: list[str] = Field(default_factory=list)
    queued_for_indexing: bool = True
    message: str = ""


class DocumentListResponse(BaseModel):
    items: list[DocumentOut]
    total: int
    page: int
    page_size: int


class ChunkOut(ORMModel):
    id: str
    chunk_index: int
    text: str
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    char_start: int
    char_end: int
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_")


class ChunkListResponse(BaseModel):
    document_id: str
    items: list[ChunkOut]
    total: int


class IndexResponse(BaseModel):
    document_id: str
    status: str
    chunk_count: int
    warnings: list[str] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    deleted: bool
    document_id: str


# ------------------------------------------------------------------ search
class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=50)
    retrieval_config: Literal["dense", "keyword", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    document_ids: list[str] | None = None

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query must not be blank")
        return v


class SearchChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    title: str | None = None
    text: str
    chunk_index: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    rank: int
    scores: dict[str, float] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    config: str
    candidate_count: int
    dense_hits: int
    keyword_hits: int
    reranked: bool
    timings_ms: dict[str, float]
    notes: list[str]
    chunks: list[SearchChunk]


# -------------------------------------------------------------------- ask
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    document_ids: list[str] | None = None
    retrieval_config: Literal["dense", "keyword", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int | None = Field(default=None, ge=1, le=50)
    persist: bool = True

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v


class CitationOut(BaseModel):
    key: str
    chunk_id: str
    document_id: str
    filename: str
    title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    excerpt: str
    scores: dict[str, float] = Field(default_factory=dict)


class EvidenceOut(BaseModel):
    key: str
    header: str
    text: str
    chunk_id: str
    document_id: str
    filename: str
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None


class RetrievalInfo(BaseModel):
    query: str
    config: str
    candidate_count: int = 0
    dense_hits: int = 0
    keyword_hits: int = 0
    reranked: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    question: str
    answer: str
    insufficient_evidence: bool
    provider: str
    latency_ms: float
    rewritten_query: str | None = None
    notes: list[str] = Field(default_factory=list)
    citations: list[CitationOut]
    evidence: list[EvidenceOut]
    retrieval: RetrievalInfo
    conversation_id: str | None = None


# ------------------------------------------------------------ conversations
class ConversationCreate(BaseModel):
    title: str = "New conversation"
    document_ids: list[str] = Field(default_factory=list)


class ConversationOut(BaseModel):
    id: str
    title: str
    owner_id: str
    document_ids: list[str]
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime


class MessageListResponse(BaseModel):
    conversation_id: str
    items: list[MessageOut]


# ---------------------------------------------------------------- analysis
class SummarizeRequest(BaseModel):
    document_id: str
    max_sentences: int = Field(default=8, ge=1, le=20)


class CompareRequest(BaseModel):
    document_a: str
    document_b: str
    max_points: int = Field(default=6, ge=1, le=15)


class EntitiesRequest(BaseModel):
    document_id: str


# -------------------------------------------------------------- evaluation
class EvalRunCreate(BaseModel):
    name: str | None = None
    config_names: list[str] | None = None  # subset of DEFAULT_CONFIGS names


class EvalRunOut(BaseModel):
    id: str
    name: str
    status: str
    config: dict[str, Any]
    dataset_path: str
    dataset_size: int
    summary: dict[str, Any]
    error_message: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime


class EvalRunListResponse(BaseModel):
    items: list[EvalRunOut]


# ----------------------------------------------------------------- system
class HealthOut(BaseModel):
    status: str
    version: str
    database: bool
    vector_store_count: int | None = None
    embedding_model_ready: bool
    reranker_ready: bool
    llm_provider: str
    corpus_documents: int | None = None
