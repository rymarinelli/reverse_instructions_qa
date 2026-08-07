"""Embedding backends for the retrieval benchmark.

Every embedder implements `embed(texts, kind)` and returns L2-normalized
float32 vectors, so a plain FAISS inner-product index doubles as cosine
similarity search regardless of which backend produced the vectors.
"""

from __future__ import annotations

import abc
import hashlib
import os
from pathlib import Path

import numpy as np

CACHE_DIR = Path("embedding_cache")


class Embedder(abc.ABC):
    name: str
    requires_env: str | None = None
    batch_size: int = 32
    max_chars: int | None = None

    def is_available(self) -> bool:
        return self.requires_env is None or bool(os.environ.get(self.requires_env))

    def embed(
        self,
        texts: list[str],
        kind: str = "passage",
        cache_key: str | None = None,
        use_cache: bool = True,
    ) -> np.ndarray:
        """Embed `texts` (kind is "query" or "passage") and L2-normalize."""
        if use_cache and cache_key:
            cached = self._load_cache(cache_key)
            if cached is not None:
                return cached

        texts = self._truncate(texts)
        chunks = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            chunks.append(np.asarray(self._embed_batch(batch, kind), dtype="float32"))
        vectors = np.vstack(chunks) if chunks else np.zeros((0, 1), dtype="float32")
        vectors = _l2_normalize(vectors)

        if use_cache and cache_key:
            self._save_cache(cache_key, vectors)
        return vectors

    def _truncate(self, texts: list[str]) -> list[str]:
        if self.max_chars is None:
            return texts
        return [t[: self.max_chars] for t in texts]

    @abc.abstractmethod
    def _embed_batch(self, texts: list[str], kind: str) -> np.ndarray: ...

    def _cache_path(self, cache_key: str) -> Path:
        digest = hashlib.sha1(f"{self.name}:{cache_key}".encode()).hexdigest()
        return CACHE_DIR / f"{digest}.npy"

    def _load_cache(self, cache_key: str) -> np.ndarray | None:
        path = self._cache_path(cache_key)
        return np.load(path) if path.exists() else None

    def _save_cache(self, cache_key: str, vectors: np.ndarray) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(self._cache_path(cache_key), vectors)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class SentenceTransformerEmbedder(Embedder):
    """Local, no API key required."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        max_chars: int | None = None,
        prefix_query: str | None = None,
        prefix_passage: str | None = None,
        device: str | None = None,
        trust_remote_code: bool = False,
        local_only: bool = False,
        max_seq_length: int | None = None,
    ):
        self.model_name = model_name
        self.name = f"st:{model_name}"
        self.batch_size = batch_size
        self.max_chars = max_chars
        self.prefix_query = prefix_query
        self.prefix_passage = prefix_passage
        self._device = device
        self._trust_remote_code = trust_remote_code
        self._local_only = local_only
        self._max_seq_length = max_seq_length
        self._model = None

    def is_available(self) -> bool:
        if self._local_only:
            return Path(self.model_name).exists()
        return super().is_available()

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                device=self._device,
                trust_remote_code=self._trust_remote_code,
            )
            if self._max_seq_length is not None:
                self._model.max_seq_length = self._max_seq_length
        return self._model

    def _embed_batch(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = self.prefix_query if kind == "query" else self.prefix_passage
        if prefix:
            texts = [prefix + t for t in texts]
        return self.model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            convert_to_numpy=True,
        )


class OpenAIEmbedder(Embedder):
    requires_env = "OPENAI_API_KEY"

    def __init__(self, model_name: str, batch_size: int = 64, max_chars: int = 20000):
        self.model_name = model_name
        self.name = f"openai:{model_name}"
        self.batch_size = batch_size
        self.max_chars = max_chars
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()
        return self._client

    def _embed_batch(self, texts: list[str], kind: str) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model_name, input=texts)
        return np.array([d.embedding for d in resp.data])


class CohereEmbedder(Embedder):
    requires_env = "COHERE_API_KEY"

    def __init__(self, model_name: str, batch_size: int = 96, max_chars: int = 1800):
        self.model_name = model_name
        self.name = f"cohere:{model_name}"
        self.batch_size = batch_size
        self.max_chars = max_chars
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import cohere

            self._client = cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])
        return self._client

    def _embed_batch(self, texts: list[str], kind: str) -> np.ndarray:
        input_type = "search_query" if kind == "query" else "search_document"
        resp = self.client.embed(
            texts=texts,
            model=self.model_name,
            input_type=input_type,
            embedding_types=["float"],
        )
        return np.array(resp.embeddings.float_)


class VoyageEmbedder(Embedder):
    requires_env = "VOYAGE_API_KEY"

    def __init__(self, model_name: str, batch_size: int = 64, max_chars: int = 20000):
        self.model_name = model_name
        self.name = f"voyage:{model_name}"
        self.batch_size = batch_size
        self.max_chars = max_chars
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import voyageai

            self._client = voyageai.Client()
        return self._client

    def _embed_batch(self, texts: list[str], kind: str) -> np.ndarray:
        input_type = "query" if kind == "query" else "document"
        resp = self.client.embed(texts, model=self.model_name, input_type=input_type)
        return np.array(resp.embeddings)
