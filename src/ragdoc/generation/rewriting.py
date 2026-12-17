"""Query rewriting for context-aware follow-up questions."""

from __future__ import annotations

import re

from ragdoc.generation import prompts
from ragdoc.generation.llm import LLMProvider
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")


def _content_words(text: str, limit: int = 12) -> list[str]:
    words = []
    seen: set[str] = set()
    for w in _WORD_RE.findall(text.lower()):
        if len(w) < 3 or w in seen:
            continue
        seen.add(w)
        words.append(w)
        if len(words) >= limit:
            break
    return words


def deterministic_rewrite(question: str, history: list[dict]) -> str:
    """Offline follow-up resolution: keep the current question and append
    distinctive content words from earlier user turns so that dense and
    keyword retrieval still see the conversation context."""
    if not history:
        return question
    current_words = set(_content_words(question, limit=100))
    extra: list[str] = []
    for turn in history[::-1]:
        if turn.get("role") != "user":
            continue
        for w in _content_words(turn.get("content", ""), limit=10):
            if w not in current_words and w not in extra:
                extra.append(w)
    if not extra:
        return question
    return f"{question} {' '.join(extra[:8])}"


def rewrite_query(
    question: str,
    history: list[dict],
    provider: LLMProvider | None = None,
) -> tuple[str, str | None]:
    """Return ``(search_query, strategy)``.

    ``strategy`` is ``None`` for first turns, otherwise ``"llm"`` or
    ``"lexical"`` depending on how the rewrite was produced.
    """
    if not history:
        return question, None

    if provider is not None and provider.name in ("openai", "mock"):
        try:
            history_text = "\n".join(
                f"{t.get('role')}: {t.get('content', '')[:400]}" for t in history[-8:]
            )
            raw = provider.complete(
                prompts.SYSTEM_REWRITE,
                prompts.USER_REWRITE.format(history=history_text, question=question),
                max_tokens=80,
            )
            rewritten = (raw or "").strip().strip('"')
            if rewritten and len(rewritten) <= 400:
                return rewritten, "llm"
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM query rewrite failed (%s); using lexical rewrite", exc)

    rewritten = deterministic_rewrite(question, history)
    return rewritten, "lexical" if rewritten != question else None
