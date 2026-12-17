"""Evaluation dataset loading and validation.

The dataset is a JSONL file where each line is one question:

.. code-block:: json

    {
      "id": "q001",
      "question": "...",
      "type": "factoid",
      "answerable": true,
      "expected_document_ids": ["rfc0791-internet-protocol"],
      "expected_anchors": [
        {"document_id": "rfc0791-internet-protocol", "page": 5, "text": "minimum reassembly buffer size"}
      ],
      "reference_answer": "..."
    }

Anchors are checked against retrieved chunk text (substring match after
whitespace normalisation) with an optional page constraint, which makes the
labels robust to any chunking strategy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class DatasetError(ValueError):
    pass


@dataclass
class Anchor:
    document_id: str
    text: str
    page: int | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Anchor":
        if "document_id" not in data or "text" not in data:
            raise DatasetError(f"anchor missing document_id/text: {data}")
        return cls(document_id=data["document_id"], text=data["text"], page=data.get("page"))

    def to_dict(self) -> dict:
        return {"document_id": self.document_id, "text": self.text, "page": self.page}


@dataclass
class EvalQuestion:
    id: str
    question: str
    type: str
    answerable: bool
    reference_answer: str
    expected_document_ids: list[str] = field(default_factory=list)
    expected_anchors: list[Anchor] = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "EvalQuestion":
        for key in ("id", "question", "type", "answerable", "reference_answer"):
            if key not in data:
                raise DatasetError(f"question missing required field '{key}': {data.get('id')}")
        return cls(
            id=str(data["id"]),
            question=data["question"],
            type=data["type"],
            answerable=bool(data["answerable"]),
            reference_answer=data["reference_answer"],
            expected_document_ids=list(data.get("expected_document_ids", [])),
            expected_anchors=[Anchor.from_dict(a) for a in data.get("expected_anchors", [])],
            notes=data.get("notes", ""),
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "question": self.question,
            "type": self.type,
            "answerable": self.answerable,
            "reference_answer": self.reference_answer,
            "expected_document_ids": self.expected_document_ids,
            "expected_anchors": [a.to_dict() for a in self.expected_anchors],
            "notes": self.notes,
        }


def load_dataset(path: str | Path) -> list[EvalQuestion]:
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset not found: {path}")
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if "_meta" in data:
            continue
        q = EvalQuestion.from_dict(data)
        if q.id in seen:
            raise DatasetError(f"duplicate question id {q.id}")
        seen.add(q.id)
        if q.answerable and not q.expected_document_ids and not q.expected_anchors:
            raise DatasetError(f"{q.id}: answerable question needs anchors or expected docs")
        questions.append(q)
    if not questions:
        raise DatasetError(f"dataset {path} contains no questions")
    return questions
