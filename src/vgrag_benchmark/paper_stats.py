"""Reproduce every statistic quoted in the NLDL paper from the committed
result files under results/.

The judge scores themselves come from live LLM calls and are inherently
non-deterministic to *regenerate*, so the JSON files in results/ are the
data of record; this script recomputes all downstream statistics from
them deterministically. Run as `vgrag-paper-stats`; each printed block
names the paper section/claim it corresponds to, and the full set of
numbers is also written to results/paper-stats.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .stats_utils import benjamini_hochberg


def load_judgments(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())["judgments"]


def stratified_109_stats(judgments: list[dict]) -> dict:
    """Paper Sections 3.1 & 4: the 109-question rubric-1 pass."""
    from scipy import stats

    scores = [j["match_score"] for j in judgments]
    n = len(scores)
    t_stat, t_p = stats.ttest_1samp(scores, 3)
    w_stat, w_p = stats.wilcoxon([s - 3 for s in scores])

    answerable = [j["match_score"] for j in judgments if j["answerable_from_article"]]

    by_section: dict[str, list[int]] = defaultdict(list)
    for j in judgments:
        by_section[j["group"]].append(j["match_score"])

    section_means = {s: statistics.mean(v) for s, v in by_section.items()}

    # one-vs-rest Mann-Whitney for every section (>=4 samples), BH + Bonferroni
    testable = [s for s in by_section if len(by_section[s]) >= 4]
    raw_p = {}
    for s in testable:
        rest = [v for sec, vals in by_section.items() if sec != s for v in vals]
        _, p = stats.mannwhitneyu(by_section[s], rest, alternative="two-sided")
        raw_p[s] = float(p)
    bh = dict(zip(testable, benjamini_hochberg([raw_p[s] for s in testable])))
    bonf = {s: min(1.0, raw_p[s] * len(testable)) for s in testable}

    kw_groups = [v for v in by_section.values() if len(v) > 1]
    h_stat, h_p = stats.kruskal(*kw_groups)

    return {
        "n": n,
        "mean_match_score": statistics.mean(scores),
        "one_sample_t": {"t": float(t_stat), "p": float(t_p)},
        "wilcoxon_vs_neutral": {"W": float(w_stat), "p": float(w_p)},
        "mean_match_score_answerable_only": statistics.mean(answerable),
        "n_answerable": len(answerable),
        "section_means": section_means,
        "one_vs_rest": {
            s: {"raw_p": raw_p[s], "bh_p": bh[s], "bonferroni_p": bonf[s], "mean": section_means[s]}
            for s in testable
        },
        "kruskal_wallis": {"H": float(h_stat), "df": len(kw_groups) - 1, "p": float(h_p)},
    }


def large_sample_stats(judgments: list[dict], metadata_by_id: dict | None) -> dict:
    """Paper Sections 3.1 (temporal/sub-topic) & 4: the 5,277-question rubric-2 pass."""
    from scipy import stats

    quality = [j["quality_score"] for j in judgments]
    grounded = [j["groundedness_score"] for j in judgments]
    n = len(judgments)

    tq, tq_p = stats.ttest_1samp(quality, 3)
    tg, tg_p = stats.ttest_1samp(grounded, 3)

    by_year: dict[str, list[dict]] = defaultdict(list)
    for j in judgments:
        if j.get("published"):
            by_year[j["published"][:4]].append(j)
    years = sorted(by_year)
    yearly = {
        y: {
            "n": len(by_year[y]),
            "groundedness_mean": statistics.mean(jj["groundedness_score"] for jj in by_year[y]),
            "quality_mean": statistics.mean(jj["quality_score"] for jj in by_year[y]),
            "answerable_pct": 100 * sum(jj["answerable_from_article"] for jj in by_year[y]) / len(by_year[y]),
        }
        for y in years
    }
    year_means = [yearly[y]["groundedness_mean"] for y in years]
    tau, mk_p = stats.kendalltau([int(y) for y in years], year_means)
    slope, _, r, lr_p, _ = stats.linregress([int(y) for y in years], year_means)

    result = {
        "n": n,
        "quality": {"mean": statistics.mean(quality), "t": float(tq), "p": float(tq_p)},
        "groundedness": {"mean": statistics.mean(grounded), "t": float(tg), "p": float(tg_p)},
        "by_year": yearly,
        "mann_kendall_groundedness": {"tau": float(tau), "p": float(mk_p)},
        "linear_regression_groundedness": {"slope_per_year": float(slope), "r": float(r), "p": float(lr_p)},
    }

    if metadata_by_id is not None:
        by_subtopic: dict[str, list[dict]] = defaultdict(list)
        for j in judgments:
            meta = metadata_by_id.get(j["query_id"])
            if meta:
                by_subtopic[meta["subtopic"]].append(j)
        result["by_subtopic"] = {
            s: {
                "n": len(items),
                "groundedness_mean": statistics.mean(jj["groundedness_score"] for jj in items),
                "quality_mean": statistics.mean(jj["quality_score"] for jj in items),
                "answerable_pct": 100 * sum(jj["answerable_from_article"] for jj in items) / len(items),
            }
            for s, items in by_subtopic.items()
        }
        big3 = [
            [jj["groundedness_score"] for jj in by_subtopic[s]]
            for s in ("innenriks", "utenriks", "meninger")
            if s in by_subtopic
        ]
        if len(big3) == 3:
            h, p = stats.kruskal(*big3)
            result["subtopic_kruskal_wallis_big3"] = {"H": float(h), "df": 2, "p": float(p)}

    return result


def layer11_stats(saturation: dict, judgments_109: list[dict]) -> dict:
    """Paper Section 3.3 (Figure 7 and the claimed correlation), tested."""
    from scipy import stats

    per_article = {
        r["category"]: r["per_text_layer_norms"] for r in saturation["results"] if r["category"] != "mangler-seksjon"
    }
    layer = 11
    layer_vals = {cat: [a[layer] for a in arts] for cat, arts in per_article.items()}

    h, kw_p = stats.kruskal(*layer_vals.values())

    cats = list(layer_vals)
    raw_p = {}
    for cat in cats:
        rest = [v for c, vals in layer_vals.items() if c != cat for v in vals]
        _, p = stats.mannwhitneyu(layer_vals[cat], rest, alternative="two-sided")
        raw_p[cat] = float(p)
    bh = dict(zip(cats, benjamini_hochberg([raw_p[c] for c in cats])))

    by_section: dict[str, list[int]] = defaultdict(list)
    for j in judgments_109:
        by_section[j["group"]].append(j["match_score"])
    common = [s for s in by_section if len(by_section[s]) >= 8 and s in layer_vals]
    judge_means = [statistics.mean(by_section[s]) for s in common]
    act_means = [statistics.mean(layer_vals[s]) for s in common]
    rho, rho_p = stats.spearmanr(judge_means, act_means)
    r, r_p = stats.pearsonr(judge_means, act_means)

    return {
        "layer": layer,
        "category_means": {c: statistics.mean(v) for c, v in layer_vals.items()},
        "kruskal_wallis": {"H": float(h), "df": len(layer_vals) - 1, "p": float(kw_p)},
        "one_vs_rest_bh": {c: {"raw_p": raw_p[c], "bh_p": bh[c]} for c in cats},
        "correlation_with_109_match_score": {
            "n_categories": len(common),
            "spearman_rho": float(rho),
            "spearman_p": float(rho_p),
            "pearson_r": float(r),
            "pearson_p": float(r_p),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-109", default="results/vg-rag-question-judge-by-section.json")
    parser.add_argument("--judge-large", default="results/vg-rag-question-judge-partial-5277.json")
    parser.add_argument("--saturation", default="results/normistral-saturation-20.json")
    parser.add_argument("--retrieval", default="results/vg-rag-full-comparison.json")
    parser.add_argument("--output", default="results/paper-stats.json")
    parser.add_argument(
        "--no-subtopic",
        action="store_true",
        help="Skip the sub-topic block (it needs the HF dataset for class tags; everything else is offline)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    judgments_109 = load_judgments(args.judge_109)
    judgments_large = load_judgments(args.judge_large)
    saturation = json.loads(Path(args.saturation).read_text())
    retrieval = json.loads(Path(args.retrieval).read_text())

    metadata_by_id = None
    corpus = None
    if not args.no_subtopic:
        from .data import load_vg_rag_metadata, vg_rag_corpus_stats

        print("Loading vg-rag-benchmark metadata for sub-topic labels and corpus stats...")
        metadata_by_id = load_vg_rag_metadata()
        corpus = vg_rag_corpus_stats()

    report = {
        "table3_retrieval": retrieval["results"],
        "stratified_109": stratified_109_stats(judgments_109),
        "large_sample": large_sample_stats(judgments_large, metadata_by_id),
        "layer11": layer11_stats(saturation, judgments_109),
    }
    if corpus is not None:
        report["corpus"] = corpus

    s109 = report["stratified_109"]
    if corpus is not None:
        print("\n=== Section 3 (corpus description) ===")
        print(
            f"  {corpus['n_articles']} articles, {corpus['n_distinct_class_combinations']} distinct "
            f"class-tag combinations, published {corpus['published_range'][0][:10]} to "
            f"{corpus['published_range'][1][:10]}"
        )
        print(
            f"  {corpus['n_distinct_questions']} distinct questions; "
            f"{corpus['n_records_with_duplicated_question']} records share a question "
            f"({100 * corpus['n_records_with_duplicated_question'] / corpus['n_articles']:.1f}%); "
            f"most common appears {corpus['most_common_question']['count']}x"
        )
        ceil = corpus["recall_ceiling"]
        print(
            f"  duplicate-induced ceilings: R@1<={ceil['1']:.3f} R@5<={ceil['5']:.3f} "
            f"R@10<={ceil['10']:.3f} MRR@10<={corpus['mrr10_ceiling']:.3f}"
        )

    print("\n=== Table 3 (full-corpus retrieval; from committed results) ===")
    for r in report["table3_retrieval"]:
        print(f"  {r['model']:12s} R@1={r['recall@1']:.3f} R@5={r['recall@5']:.3f} R@10={r['recall@10']:.3f} MRR={r['mrr']:.3f}")

    print("\n=== Section 4, 109-question pass (rubric 1) ===")
    print(f"  n={s109['n']}, mean match score={s109['mean_match_score']:.2f}")
    print(f"  one-sample t vs 3: t={s109['one_sample_t']['t']:.2f}, p={s109['one_sample_t']['p']:.2e}")
    print(f"  Wilcoxon vs 3: p={s109['wilcoxon_vs_neutral']['p']:.2e}")
    print(f"  answerable-only mean={s109['mean_match_score_answerable_only']:.2f} (n={s109['n_answerable']})")
    for sec in ("mat-og-drikke", "reise"):
        ovr = s109["one_vs_rest"][sec]
        print(
            f"  {sec}: mean={ovr['mean']:.2f}, raw p={ovr['raw_p']:.3f}, "
            f"BH p={ovr['bh_p']:.3f}, Bonferroni p={ovr['bonferroni_p']:.3f}"
        )
    kw = s109["kruskal_wallis"]
    print(f"  Kruskal-Wallis across sections: H={kw['H']:.2f}, p={kw['p']:.3f}")

    large = report["large_sample"]
    print("\n=== Section 4, large-sample pass (rubric 2) ===")
    print(f"  n={large['n']}")
    print(f"  quality: mean={large['quality']['mean']:.2f}, t={large['quality']['t']:.1f}, p={large['quality']['p']:.2e}")
    print(
        f"  groundedness: mean={large['groundedness']['mean']:.2f}, "
        f"t={large['groundedness']['t']:.1f}, p={large['groundedness']['p']:.2e}"
    )
    for y, row in large["by_year"].items():
        print(
            f"  {y}: n={row['n']}, groundedness={row['groundedness_mean']:.2f}, "
            f"answerable={row['answerable_pct']:.1f}%"
        )
    print(f"  Mann-Kendall (groundedness by year): tau={large['mann_kendall_groundedness']['tau']:.3f}, "
          f"p={large['mann_kendall_groundedness']['p']:.3f}")
    if "subtopic_kruskal_wallis_big3" in large:
        skw = large["subtopic_kruskal_wallis_big3"]
        print(f"  sub-topic KW (innenriks/utenriks/meninger): H={skw['H']:.2f}, p={skw['p']:.3f}")
    if "by_subtopic" in large and "utrolige-historier" in large["by_subtopic"]:
        uh = large["by_subtopic"]["utrolige-historier"]
        print(f"  utrolige-historier: n={uh['n']}, answerable={uh['answerable_pct']:.1f}%")

    l11 = report["layer11"]
    print("\n=== Section 3.3, layer-11 exploratory analysis ===")
    print(f"  Kruskal-Wallis across categories: H={l11['kruskal_wallis']['H']:.2f}, p={l11['kruskal_wallis']['p']:.4f}")
    sig = {c: v for c, v in l11["one_vs_rest_bh"].items() if v["bh_p"] < 0.05}
    print(f"  BH-significant one-vs-rest categories: { {c: round(v['bh_p'], 4) for c, v in sig.items()} }")
    corr = l11["correlation_with_109_match_score"]
    print(
        f"  correlation (109 match score vs layer-11 norm, {corr['n_categories']} categories): "
        f"Spearman rho={corr['spearman_rho']:.3f} (p={corr['spearman_p']:.3f}), "
        f"Pearson r={corr['pearson_r']:.3f} (p={corr['pearson_p']:.3f})"
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
