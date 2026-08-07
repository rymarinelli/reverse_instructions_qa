import pandas as pd
import pytest

from vgrag_benchmark.data import BenchmarkData, _dedupe_contexts


def test_benchmark_data_rejects_mismatched_corpus_lengths():
    with pytest.raises(ValueError):
        BenchmarkData(corpus_ids=[1, 2], corpus_texts=["a"], query_ids=[1], query_texts=["q"], gold_ids=[1])


def test_benchmark_data_rejects_mismatched_query_lengths():
    with pytest.raises(ValueError):
        BenchmarkData(
            corpus_ids=[1],
            corpus_texts=["a"],
            query_ids=[1, 2],
            query_texts=["q"],
            gold_ids=[1],
        )


def test_benchmark_data_accepts_aligned_lengths():
    data = BenchmarkData(corpus_ids=[1], corpus_texts=["a"], query_ids=[1], query_texts=["q"], gold_ids=[1])
    assert data.corpus_ids == [1]


def test_dedupe_contexts_shares_one_gold_id_across_questions_on_same_passage():
    df = pd.DataFrame(
        {
            "id": ["q1", "q2", "q3"],
            "context": ["passage A", "passage B", "passage A"],
            "question": ["about A?", "about B?", "also about A?"],
        }
    )

    data = _dedupe_contexts(df)

    assert data.corpus_texts == ["passage A", "passage B"]
    assert data.query_texts == ["about A?", "about B?", "also about A?"]
    assert data.gold_ids[0] == data.gold_ids[2]
    assert data.gold_ids[0] != data.gold_ids[1]
    assert data.corpus_ids[data.gold_ids[0]] in data.corpus_ids


def test_dedupe_contexts_corpus_size_matches_unique_passages():
    df = pd.DataFrame(
        {
            "id": ["q1", "q2"],
            "context": ["same passage", "same passage"],
            "question": ["q one", "q two"],
        }
    )

    data = _dedupe_contexts(df)

    assert len(data.corpus_ids) == 1
    assert data.gold_ids == [0, 0]
