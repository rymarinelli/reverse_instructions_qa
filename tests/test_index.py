import numpy as np

from vgrag_benchmark.index import FaissIndex


def test_search_returns_nearest_ids_ranked_first():
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype="float32",
    )
    ids = [10, 20, 30]
    index = FaissIndex(vectors, ids)

    query = np.array([[0.9, 0.1]], dtype="float32")
    [ranked] = index.search(query, top_k=2)

    assert ranked[0] == 10
    assert set(ranked) == {10, 20}


def test_search_caps_top_k_to_corpus_size():
    vectors = np.eye(2, dtype="float32")
    index = FaissIndex(vectors, [1, 2])

    [ranked] = index.search(np.array([[1.0, 0.0]], dtype="float32"), top_k=50)

    assert len(ranked) == 2
