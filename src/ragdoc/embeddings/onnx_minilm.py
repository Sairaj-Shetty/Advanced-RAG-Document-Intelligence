"""Local ONNX embedding backend (all-MiniLM-L6-v2, 384 dimensions).

Real pre-trained sentence-transformer weights are executed with ONNX Runtime;
vectors are mean-pooled with the attention mask and L2-normalised, matching
the standard sentence-transformers configuration for this model.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ragdoc.config import Settings, get_settings
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

EMBEDDING_DIM = 384


class ModelNotFoundError(FileNotFoundError):
    pass


class OnnxMiniLMEmbedder:
    def __init__(self, model_dir: str | Path, max_length: int = 512, batch_size: int = 32) -> None:
        model_dir = Path(model_dir)
        model_path = model_dir / "model.onnx"
        tokenizer_path = model_dir / "tokenizer.json"
        if not model_path.exists() or not tokenizer_path.exists():
            raise ModelNotFoundError(
                f"Embedding model not found in {model_dir}. "
                "Run `python scripts/download_models.py` first."
            )

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=max_length)
        self.max_length = max_length
        self.batch_size = batch_size

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        logger.info("Loaded embedding model from %s (dim=%d)", model_dir, EMBEDDING_DIM)

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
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
            else:  # pragma: no cover - unexpected input
                raise RuntimeError(f"Unsupported model input '{name}'")

        outputs = self.session.run(None, feed)
        hidden = outputs[0]
        if hidden.ndim == 3:  # (batch, seq, dim) -> masked mean pooling
            mask = attention[:, :, None].astype(hidden.dtype)
            summed = (hidden * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts
        else:  # already pooled (batch, dim)
            pooled = hidden
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        return (pooled / norms).astype(np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, 384) float32 array of L2-normalised embeddings."""
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            cleaned = [t.replace("\x00", " ").strip() or " " for t in chunk]
            batches.append(self._encode_batch(cleaned))
        return np.vstack(batches)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> OnnxMiniLMEmbedder:
    settings = get_settings()
    return OnnxMiniLMEmbedder(
        settings.embedding_model_path, batch_size=settings.embedding_batch_size
    )


def embedder_ready(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    model = Path(settings.embedding_model_path) / "model.onnx"
    tok = Path(settings.embedding_model_path) / "tokenizer.json"
    return model.exists() and tok.exists()
