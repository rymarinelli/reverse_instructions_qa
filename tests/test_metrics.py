from vgrag_benchmark.metrics import mean_reciprocal_rank, recall_at_k


def test_recall_at_k_counts_hits_within_cutoff():
    ranked = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    gold = [1, 6, 100]

    assert recall_at_k(ranked, gold, k=1) == 1 / 3
    assert recall_at_k(ranked, gold, k=3) == 2 / 3


def test_recall_at_k_empty_input():
    assert recall_at_k([], [], k=5) == 0.0


def test_mrr_uses_reciprocal_of_first_hit_rank():
    ranked = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    gold = [2, 4, 100]

    # hit at rank 2 -> 1/2, hit at rank 1 -> 1/1, miss -> 0
    expected = (1 / 2 + 1 / 1 + 0) / 3
    assert mean_reciprocal_rank(ranked, gold) == expected


def test_mrr_respects_k_window():
    ranked = [[1, 2, 3]]
    gold = [3]

    assert mean_reciprocal_rank(ranked, gold, k=2) == 0.0
    assert mean_reciprocal_rank(ranked, gold, k=3) == 1 / 3
