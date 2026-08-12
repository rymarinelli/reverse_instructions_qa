"""Loading and framing the VG RAG QA dataset as a retrieval benchmark.

Each row of zrmarine/vg-rag-benchmark pairs a Norwegian-language question with
the single news article it was written about (one article per row, all ids
and urls unique). That makes the natural retrieval task: index every article
as the corpus and, for each question, check whether retrieval surfaces the
article it came from.
"""

from __future__ import annotations

from dataclasses import dataclass

DATASET_ID = "zrmarine/vg-rag-benchmark"
NORQUAD_DATASET_ID = "ltg/norquad"


@dataclass
class BenchmarkData:
    corpus_ids: list[int]
    corpus_texts: list[str]
    query_ids: list[int]
    query_texts: list[str]
    gold_ids: list[int]

    def __post_init__(self) -> None:
        if len(self.corpus_ids) != len(self.corpus_texts):
            raise ValueError("corpus_ids and corpus_texts must be the same length")
        if not (len(self.query_ids) == len(self.query_texts) == len(self.gold_ids)):
            raise ValueError("query_ids, query_texts and gold_ids must be the same length")


def load_benchmark_data(
    limit: int | None = None,
    seed: int = 42,
    cache_dir: str | None = None,
) -> BenchmarkData:
    """Load the dataset from the Hugging Face Hub and shape it for retrieval.

    Args:
        limit: if set, subsample this many rows (shuffled with `seed`) so
            local smoke tests don't have to embed the full 30k-article corpus.
        seed: shuffle seed used when `limit` is set.
        cache_dir: passed through to `datasets.load_dataset` (defaults to the
            standard HF cache, e.g. controlled via `HF_HOME`).
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="train", cache_dir=cache_dir)
    if limit is not None and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))

    df = ds.to_pandas()
    ids = df["id"].tolist()
    return BenchmarkData(
        corpus_ids=ids,
        corpus_texts=df["article"].tolist(),
        query_ids=ids,
        query_texts=df["question"].tolist(),
        gold_ids=ids,
    )


def load_norquad_data(
    split: str = "validation",
    limit: int | None = None,
    seed: int = 42,
    cache_dir: str | None = None,
) -> BenchmarkData:
    """Load NorQuAD (ltg/norquad) and shape it for retrieval.

    Unlike vg-rag-benchmark, NorQuAD's Wikipedia/news passages are shared by
    several questions each (~747 passages / 3808 questions on `train`), so
    the corpus is built by deduplicating `context` and each question's gold
    id points back to the passage it was asked about. Use `split="train"`
    for fine-tuning data and `"validation"`/`"test"` for held-out scoring so
    a tuned model isn't evaluated on its own training passages.
    """
    from datasets import load_dataset

    ds = load_dataset(NORQUAD_DATASET_ID, split=split, cache_dir=cache_dir)
    if limit is not None and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))

    return _dedupe_contexts(ds.to_pandas())


def load_vg_rag_metadata(cache_dir: str | None = None) -> dict[int, dict]:
    """Map vg-rag-benchmark question id -> {"section", "subtopic", "published"}.

    section: primary/first comma-separated tag in `classes`, e.g.
    "nyheter,meninger" -> "nyheter". subtopic: the second tag when present
    ("nyheter,innenriks" -> "innenriks"), "(none)" otherwise -- the label
    the paper's news sub-topic analysis groups by. published: the raw
    "YYYY-MM-DD HH:MM" string as stored (parse the year yourself, e.g.
    `row["published"][:4]`), kept as-is here since callers want different
    granularities (year vs. year-month) for time-trend bucketing.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="train", cache_dir=cache_dir)
    metadata = {}
    for row in ds:
        parts = row["classes"].split(",")
        metadata[row["id"]] = {
            "section": parts[0] or "ukjent",
            "subtopic": parts[1] if len(parts) > 1 and parts[1] else "(none)",
            "published": row["published"],
        }
    return metadata


def vg_rag_corpus_stats(cache_dir: str | None = None) -> dict:
    """Corpus-level descriptive statistics quoted in paper Sections 3 and 3.2.

    Includes the duplicate-question accounting. Because identical question
    strings embed identically, every member of a duplicate group gets the
    same ranking, so at most one of them can place its own article first:
    the achievable R@k is capped at sum(min(group_size, k)) / n_questions,
    and MRR@10 at sum over each group of the first min(m, 10) reciprocal
    ranks. These ceilings sit far above any measured score but bound what
    the benchmark can ever report.
    """
    from collections import Counter

    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="train", cache_dir=cache_dir)
    n = len(ds)
    question_counts = Counter(ds["question"])
    section_counts = Counter((row.split(",")[0] or "ukjent") for row in ds["classes"])
    most_common_question, most_common_count = question_counts.most_common(1)[0]

    return {
        "n_articles": n,
        "n_distinct_ids": len(set(ds["id"])),
        "n_distinct_urls": len(set(ds["url"])),
        "n_distinct_class_combinations": len(set(ds["classes"])),
        "section_counts": dict(section_counts.most_common()),
        "published_range": [min(ds["published"]), max(ds["published"])],
        "n_distinct_questions": len(question_counts),
        "n_records_with_duplicated_question": sum(m for m in question_counts.values() if m > 1),
        "most_common_question": {"text": most_common_question, "count": most_common_count},
        "recall_ceiling": {
            str(k): sum(min(m, k) for m in question_counts.values()) / n for k in (1, 5, 10)
        },
        "mrr10_ceiling": sum(
            sum(1 / (rank + 1) for rank in range(min(m, 10))) for m in question_counts.values()
        )
        / n,
    }


def load_norquad_answers(split: str = "validation", cache_dir: str | None = None) -> dict[str, list[str]]:
    """Map NorQuAD question id -> list of acceptable gold answer strings.

    Separate from `load_norquad_data` because BenchmarkData is shaped for
    retrieval (one gold *passage* id per question); this is for scoring
    generated answers, which NorQuAD supports and vg-rag-benchmark doesn't
    (it has no answer-text field at all, only the source article).
    """
    from datasets import load_dataset

    ds = load_dataset(NORQUAD_DATASET_ID, split=split, cache_dir=cache_dir)
    return {row["id"]: list(row["answers"]["text"]) for row in ds}


def _dedupe_contexts(df) -> BenchmarkData:
    """Collapse a NorQuAD-shaped DataFrame (id, context, question, ...) into
    a (deduplicated passage corpus, questions with gold passage id) pair."""
    context_id, unique_contexts = df["context"].factorize(sort=False)
    return BenchmarkData(
        corpus_ids=list(range(len(unique_contexts))),
        corpus_texts=list(unique_contexts),
        query_ids=df["id"].tolist(),
        query_texts=df["question"].tolist(),
        gold_ids=context_id.tolist(),
    )
