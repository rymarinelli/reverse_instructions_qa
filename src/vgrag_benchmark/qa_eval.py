"""Compare QA ability across strategies that share one Claude generator:

- "closed-book": Claude alone, no retrieved context (its parametric knowledge)
- "oracle": Claude given the real source passage (upper bound on generation
  quality, isolated from retrieval quality)
- "retrieved:<registry-key>": Claude given the top-k passage(s) an embedding
  model (nb-sbert, pplx-embed-0.6b, ...) retrieved for the question

All four are scored the same way — SQuAD-style EM/F1 against NorQuAD's real
answer text — so retriever choice and "Anthropic alone" land on one
comparable axis instead of apples-to-oranges retrieval-vs-generation metrics.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .data import BenchmarkData
from .embedders import Embedder
from .generate import generate_answer
from .index import FaissIndex
from .qa_metrics import best_exact_match, best_f1


@dataclass
class QAResult:
    query_id: object
    question: str
    prediction: str
    references: list[str]
    exact_match: float
    f1: float


@dataclass
class StrategyResult:
    strategy: str
    num_questions: int
    mean_exact_match: float
    mean_f1: float
    seconds: float
    examples: list[QAResult]

    def as_row(self) -> dict:
        return {
            "strategy": self.strategy,
            "questions": self.num_questions,
            "exact_match": round(self.mean_exact_match, 4),
            "f1": round(self.mean_f1, 4),
            "seconds": round(self.seconds, 1),
        }


def retrieve_top_k_context(
    registry_key: str, embedder: Embedder, data: BenchmarkData, top_k: int = 1, dataset_tag: str = "default"
) -> dict[object, str]:
    """query_id -> concatenated top-k retrieved passage text, for every query in `data`.

    `registry_key` (e.g. "nb-sbert") + `dataset_tag` must match
    benchmark.run_benchmark's embedding_cache/ keying convention
    (f"{registry_key}:{dataset_tag}:corpus/query:{len(texts)}") exactly, so a
    prior `vgrag-benchmark --dataset norquad` run on the same split already
    warms this cache -- skips re-embedding a 0.6B-parameter model on CPU for
    minutes when the vectors are sitting on disk.
    """
    corpus_vectors = embedder.embed(
        data.corpus_texts,
        kind="passage",
        cache_key=f"{registry_key}:{dataset_tag}:corpus:{len(data.corpus_texts)}",
    )
    query_vectors = embedder.embed(
        data.query_texts,
        kind="query",
        cache_key=f"{registry_key}:{dataset_tag}:query:{len(data.query_texts)}",
    )
    index = FaissIndex(corpus_vectors, data.corpus_ids)
    ranked = index.search(query_vectors, top_k=top_k)
    passage_by_id = dict(zip(data.corpus_ids, data.corpus_texts))
    return {
        query_id: "\n\n".join(passage_by_id[pid] for pid in ranked_ids)
        for query_id, ranked_ids in zip(data.query_ids, ranked)
    }


def _sample_indices(n: int, sample_size: int | None, seed: int) -> list[int]:
    indices = list(range(n))
    if sample_size is not None and sample_size < n:
        indices = random.Random(seed).sample(indices, sample_size)
    return indices


def run_qa_strategy(
    strategy: str,
    data: BenchmarkData,
    answers: dict[object, list[str]],
    model: str,
    client,
    sample_size: int | None = 30,
    seed: int = 42,
    context_by_query: dict[object, str] | None = None,
) -> StrategyResult:
    """`context_by_query` is required for "retrieved:*" strategies (from
    `retrieve_top_k_context`); omit it for "closed-book"; for "oracle" pass
    the gold passage per query (built by the caller from `data.gold_ids`)."""
    indices = _sample_indices(len(data.query_ids), sample_size, seed)

    examples = []
    t0 = time.perf_counter()
    for i in indices:
        query_id = data.query_ids[i]
        question = data.query_texts[i]
        context = context_by_query.get(query_id) if context_by_query else None
        prediction = generate_answer(client, model, question, context=context)
        references = answers.get(query_id, [])
        examples.append(
            QAResult(
                query_id=query_id,
                question=question,
                prediction=prediction,
                references=references,
                exact_match=best_exact_match(prediction, references),
                f1=best_f1(prediction, references),
            )
        )
    seconds = time.perf_counter() - t0

    n = len(examples) or 1
    return StrategyResult(
        strategy=strategy,
        num_questions=len(examples),
        mean_exact_match=sum(e.exact_match for e in examples) / n,
        mean_f1=sum(e.f1 for e in examples) / n,
        seconds=seconds,
        examples=examples,
    )
