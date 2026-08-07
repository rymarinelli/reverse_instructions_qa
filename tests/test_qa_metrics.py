from vgrag_benchmark.qa_metrics import best_exact_match, best_f1, exact_match_score, f1_score, normalize_answer


def test_normalize_answer_lowercases_strips_punctuation_and_collapses_whitespace():
    assert normalize_answer("  Oslo,   Norge!  ") == "oslo norge"


def test_exact_match_ignores_case_and_punctuation():
    assert exact_match_score("Oslo.", "oslo") == 1.0
    assert exact_match_score("Bergen", "Oslo") == 0.0


def test_f1_score_partial_overlap():
    assert f1_score("den norske regjeringen", "regjeringen") == 0.5
    assert f1_score("Oslo", "Oslo") == 1.0
    assert f1_score("noe helt annet", "Oslo") == 0.0


def test_best_exact_match_and_f1_take_max_over_references():
    references = ["Bergen", "Oslo"]
    assert best_exact_match("oslo", references) == 1.0
    assert best_f1("oslo", references) == 1.0
    assert best_exact_match("Trondheim", references) == 0.0


def test_empty_prediction_or_reference():
    assert f1_score("", "Oslo") == 0.0
    assert exact_match_score("", "") == 1.0
