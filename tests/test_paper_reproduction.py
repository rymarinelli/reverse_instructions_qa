"""Guard the numbers the NLDL paper quotes.

These are regression tests against the committed result files: if the
analysis code changes in a way that moves a published number, these fail
rather than silently invalidating the paper.
"""

import json
from pathlib import Path

import pytest

from vgrag_benchmark.paper_stats import large_sample_stats, layer11_stats, stratified_109_stats
from vgrag_benchmark.stats_utils import benjamini_hochberg

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _judgments(name):
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} not present")
    return json.loads(path.read_text())["judgments"]


@pytest.fixture(scope="module")
def stats_109():
    return stratified_109_stats(_judgments("vg-rag-question-judge-by-section.json"))


@pytest.fixture(scope="module")
def stats_large():
    return large_sample_stats(_judgments("vg-rag-question-judge-partial-5277.json"), metadata_by_id=None)


def test_benjamini_hochberg_matches_worked_example():
    # classic BH: p*(n/rank), then enforced monotone from the largest down
    adjusted = benjamini_hochberg([0.01, 0.02, 0.03, 0.04])
    assert adjusted == pytest.approx([0.04, 0.04, 0.04, 0.04])


def test_benjamini_hochberg_preserves_input_order():
    adjusted = benjamini_hochberg([0.9, 0.001, 0.5])
    assert adjusted[1] < adjusted[2] < adjusted[0]


def test_paper_section4_109_question_pass(stats_109):
    """Paper Section 4: mean 3.84, t=5.39, p=4.1e-7, Wilcoxon p=1.6e-6."""
    assert stats_109["n"] == 109
    assert stats_109["mean_match_score"] == pytest.approx(3.84, abs=0.01)
    assert stats_109["one_sample_t"]["t"] == pytest.approx(5.39, abs=0.01)
    assert stats_109["one_sample_t"]["p"] == pytest.approx(4.1e-7, rel=0.05)
    assert stats_109["wilcoxon_vs_neutral"]["p"] == pytest.approx(1.6e-6, rel=0.05)


def test_paper_section4_food_and_travel_corrections(stats_109):
    """Paper Section 4: raw p 0.011/0.015, BH 0.106 both, Bonferroni 0.157/0.212."""
    food = stats_109["one_vs_rest"]["mat-og-drikke"]
    travel = stats_109["one_vs_rest"]["reise"]

    assert food["mean"] == pytest.approx(2.38, abs=0.01)
    assert travel["mean"] == pytest.approx(2.88, abs=0.01)
    assert food["raw_p"] == pytest.approx(0.011, abs=0.001)
    assert travel["raw_p"] == pytest.approx(0.015, abs=0.001)
    assert food["bh_p"] == pytest.approx(0.106, abs=0.001)
    assert travel["bh_p"] == pytest.approx(0.106, abs=0.001)
    assert food["bonferroni_p"] == pytest.approx(0.157, abs=0.001)
    assert travel["bonferroni_p"] == pytest.approx(0.212, abs=0.001)


def test_paper_section4_kruskal_wallis_across_sections(stats_109):
    """Paper Section 4: H=17.63, p=0.172."""
    kw = stats_109["kruskal_wallis"]
    assert kw["H"] == pytest.approx(17.63, abs=0.01)
    assert kw["p"] == pytest.approx(0.172, abs=0.001)


def test_paper_section4_large_sample_means(stats_large):
    """Paper Section 4: quality 4.23 (t=99.0), groundedness 3.69 (p=4.8e-201)."""
    assert stats_large["n"] == 5277
    assert stats_large["quality"]["mean"] == pytest.approx(4.23, abs=0.01)
    assert stats_large["quality"]["t"] == pytest.approx(99.0, abs=0.1)
    assert stats_large["groundedness"]["mean"] == pytest.approx(3.69, abs=0.005)
    assert stats_large["groundedness"]["p"] == pytest.approx(4.8e-201, rel=0.05)


def test_paper_section4_large_sample_groundedness_t(stats_large):
    """Paper Section 4 quotes t=31.6 for groundedness (an earlier draft
    said 30.6, which no slice of the data supports)."""
    assert stats_large["groundedness"]["t"] == pytest.approx(31.6, abs=0.05)


def test_paper_section31_answerable_split(stats_109):
    """Paper Section 3.1: 79 of 109 answerable, averaging 4.81, against
    1.30 for the 30 unanswerable ones. The sample mean is 3.84 -- the
    answerable-only figure is emphatically not 3.6."""
    assert stats_109["n_answerable"] == 79
    assert stats_109["mean_match_score_answerable_only"] == pytest.approx(4.81, abs=0.01)

    unanswerable = [
        j["match_score"]
        for j in _judgments("vg-rag-question-judge-by-section.json")
        if not j["answerable_from_article"]
    ]
    assert len(unanswerable) == 30
    assert sum(unanswerable) / len(unanswerable) == pytest.approx(1.30, abs=0.01)


def test_paper_section31_temporal_trend(stats_large):
    """Paper Section 3.1/4: answerable 68.3% (2012) rising to 77.2% in
    2018 but not monotonically; groundedness 3.60 (2012) -> 3.92 (2018)
    -> 3.71 (2019); Mann-Kendall p=0.06."""
    by_year = stats_large["by_year"]
    assert by_year["2012"]["groundedness_mean"] == pytest.approx(3.60, abs=0.01)
    assert by_year["2018"]["groundedness_mean"] == pytest.approx(3.92, abs=0.01)
    assert by_year["2019"]["groundedness_mean"] == pytest.approx(3.71, abs=0.01)
    assert by_year["2018"]["answerable_pct"] == pytest.approx(77.2, abs=0.1)
    assert by_year["2012"]["answerable_pct"] == pytest.approx(68.3, abs=0.1)
    assert stats_large["mann_kendall_groundedness"]["p"] == pytest.approx(0.06, abs=0.005)

    # the paper says the rise is *not* monotone: 2013 and 2016 dip below
    # the preceding year, and 2019 falls back from the 2018 peak.
    pct = [by_year[str(y)]["answerable_pct"] for y in range(2012, 2020)]
    assert pct[1] < pct[0] and pct[4] < pct[3] and pct[7] < pct[6]


def test_paper_section33_layer11_significance():
    """Paper Section 3.3 / Figure 7: sport significantly low, helse and
    forbruker significantly high, after BH correction."""
    sat_path = RESULTS / "normistral-saturation-20.json"
    if not sat_path.exists():
        pytest.skip("saturation results not present")
    stats = layer11_stats(
        json.loads(sat_path.read_text()), _judgments("vg-rag-question-judge-by-section.json")
    )

    significant = {c for c, v in stats["one_vs_rest_bh"].items() if v["bh_p"] < 0.05}
    assert significant == {"sport", "helse", "forbruker"}
    assert stats["kruskal_wallis"]["p"] < 0.001


def test_paper_section33_correlation_is_not_significant():
    """Section 3.3 claims quality correlates with activations. It does
    directionally, but at n=13 categories neither test reaches p<0.05 --
    this test pins that so the caveat isn't quietly lost."""
    sat_path = RESULTS / "normistral-saturation-20.json"
    if not sat_path.exists():
        pytest.skip("saturation results not present")
    stats = layer11_stats(
        json.loads(sat_path.read_text()), _judgments("vg-rag-question-judge-by-section.json")
    )
    corr = stats["correlation_with_109_match_score"]

    assert corr["spearman_rho"] == pytest.approx(0.477, abs=0.01)
    assert corr["spearman_p"] > 0.05
    assert corr["pearson_p"] > 0.05


def test_paper_section33_correlation_peaks_mid_stack():
    """Section 3.3: the quality/activation correlation is negative at the
    embedding layer, peaks at rho=0.77 on layer 19, and is gone by layer
    22 -- layer 11 (Figure 7) sits on the rising flank, not the peak."""
    import statistics
    from collections import defaultdict

    from scipy import stats as st

    sat_path = RESULTS / "normistral-saturation-20.json"
    if not sat_path.exists():
        pytest.skip("saturation results not present")
    saturation = json.loads(sat_path.read_text())
    per_article = {
        r["category"]: r["per_text_layer_norms"]
        for r in saturation["results"]
        if r["category"] != "mangler-seksjon"
    }

    by_section = defaultdict(list)
    for j in _judgments("vg-rag-question-judge-by-section.json"):
        by_section[j["group"]].append(j["match_score"])
    common = [s for s in by_section if len(by_section[s]) >= 8 and s in per_article]
    judge_means = [statistics.mean(by_section[s]) for s in common]

    def rho(layer):
        act = [statistics.mean(a[layer] for a in per_article[s]) for s in common]
        return st.spearmanr(judge_means, act).statistic

    assert rho(0) == pytest.approx(-0.72, abs=0.01)
    assert rho(19) == pytest.approx(0.77, abs=0.01)
    assert abs(rho(22)) < 0.15
    assert rho(11) < rho(19)
