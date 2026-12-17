"""Cross-encoder reranking with ONNX Runtime (ms-marco-MiniLM-L-6-v2)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ragdoc.config import get_settings
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)


class RerankerNotFoundError(FileNotFoundError):
    pass


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a cross-encoder language model.

    The model is ``cross-encoder/ms-marco-MiniLM-L-6-v2`` (Apache-2.0), which
    outputs a single relevance logit per pair. Scores are converted to a
    pseudo-probability with the logistic function so thresholds are comparable
    across queries.
    """

    def __init__(self, model_dir: str | Path, max_length: int = 512, batch_size: int = 16) -> None:
        model_dir = Path(model_dir)
        model_path = model_dir / "onnx" / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if not model_path.exists() or not tokenizer_path.exists():
            raise RerankerNotFoundError(
                f"Reranker model not found in {model_dir}. "
                "Run `python scripts/download_models.py` first."
            )

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=max_length)
        self.batch_size = batch_size

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        logger.info("Loaded cross-encoder reranker from %s", model_dir)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Return sigmoid relevance scores (0..1) for each passage."""
        if not passages:
            return np.zeros((0,), dtype=np.float32)
        logits: list[np.ndarray] = []
        pairs = [(query, p) for p in passages]
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            token_types = np.array([e.type_ids for e in encodings], dtype=np.int64)
            feed: dict[str, np.ndarray] = {}
            for name in self.input_names:
                if name == "input_ids":
                    feed[name] = input_ids
                elif name == "attention_mask":
                    feed[name] = attention
                elif name == "token_type_ids":
                    feed[name] = token_types
                else:  # pragma: no cover
                    raise RuntimeError(f"Unsupported reranker input '{name}'")
            out = self.session.run(None, feed)[0]
            logits.append(np.asarray(out).reshape(-1))
        raw = np.concatenate(logits)
        # logistic transform -> pseudo probability of relevance
        return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(get_settings().reranker_model_path)


def reranker_ready() -> bool:
    settings = get_settings()
    model = Path(settings.reranker_model_path) / "onnx" / "model.onnx"
    tok = Path(settings.reranker_model_path) / "tokenizer.json"
    return model.exists() and tok.exists()
