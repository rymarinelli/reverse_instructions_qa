"""Persist benchmark runs as JSON and bar-chart plots under results/."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .benchmark import ModelResult
from .data import DATASET_ID
from .judge import JudgeResult
from .mech_interp import SaturationResult
from .qa_eval import StrategyResult


def save_results_json(results: list[ModelResult], path: str | Path, top_k: int) -> None:
    payload = {
        "dataset": DATASET_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "results": [r.to_json_dict() for r in results],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def save_results_plot(results: list[ModelResult], path: str | Path) -> None:
    """Grouped Recall@K bars plus an MRR bar, one figure, one PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not results:
        return

    models = [r.model for r in results]
    ks = sorted({k for r in results for k in r.recall_at_k})

    fig, (ax_recall, ax_mrr) = plt.subplots(1, 2, figsize=(4 + 1.6 * len(models), 4.5))

    x = np.arange(len(models))
    width = 0.8 / max(len(ks), 1)
    for i, k in enumerate(ks):
        values = [r.recall_at_k.get(k, 0.0) for r in results]
        ax_recall.bar(x + i * width, values, width, label=f"Recall@{k}")
    ax_recall.set_xticks(x + width * (len(ks) - 1) / 2)
    ax_recall.set_xticklabels(models, rotation=30, ha="right")
    ax_recall.set_ylim(0, 1)
    ax_recall.set_ylabel("Recall")
    ax_recall.set_title("Retrieval recall by model")
    ax_recall.legend()

    ax_mrr.bar(x, [r.mrr for r in results], color="steelblue")
    ax_mrr.set_xticks(x)
    ax_mrr.set_xticklabels(models, rotation=30, ha="right")
    ax_mrr.set_ylim(0, 1)
    ax_mrr.set_ylabel("MRR")
    ax_mrr.set_title("Mean reciprocal rank by model")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_judge_results_json(results: list[JudgeResult], path: str | Path, model: str, dataset_tag: str) -> None:
    def row(r: JudgeResult) -> dict:
        base = {
            "query_id": r.query_id,
            "question": r.question,
            "answerable_from_article": r.answerable_from_article,
            "issues": r.issues,
            "rationale": r.rationale,
            "group": r.group,
            "published": r.published,
        }
        # emit whichever rubric's scores this run produced (match_score for
        # rubric 1, quality/groundedness for rubric 2), matching the field
        # layout of the historical result files
        if r.match_score is not None:
            base["match_score"] = r.match_score
        if r.quality_score is not None:
            base["quality_score"] = r.quality_score
        if r.groundedness_score is not None:
            base["groundedness_score"] = r.groundedness_score
        return base

    payload = {
        "dataset": dataset_tag,
        "judge_model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "num_judged": len(results),
        "judgments": [row(r) for r in results],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def save_judge_results_by_section_plot(results: list[JudgeResult], path: str | Path, title: str | None = None) -> None:
    """Mean quality + groundedness score per group/section (sorted by
    groundedness, n annotated) plus the issue-frequency bar chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import Counter, defaultdict

    if not results:
        return

    by_group: dict[str, list[JudgeResult]] = defaultdict(list)
    for r in results:
        by_group[r.group or "ukjent"].append(r)

    def mean(attr, group):
        items = by_group[group]
        return sum(getattr(r, attr) for r in items) / len(items)

    sections = sorted(by_group, key=lambda g: -mean("groundedness_score", g))
    quality_means = [mean("quality_score", s) for s in sections]
    grounded_means = [mean("groundedness_score", s) for s in sections]
    counts = [len(by_group[s]) for s in sections]

    fig, (ax_sections, ax_issues) = plt.subplots(1, 2, figsize=(6 + 0.9 * len(sections), 4.5))

    x = np.arange(len(sections))
    width = 0.35
    ax_sections.bar(x - width / 2, quality_means, width, label="Quality", color="steelblue")
    bars = ax_sections.bar(x + width / 2, grounded_means, width, label="Groundedness", color="darkorange")
    for bar, n in zip(bars, counts):
        ax_sections.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"n={n}", ha="center", fontsize=8)
    ax_sections.set_xticks(x)
    ax_sections.set_xticklabels(sections, rotation=30, ha="right")
    ax_sections.set_ylim(0, 5.5)
    ax_sections.set_ylabel("Mean score (1-5)")
    ax_sections.set_title(title or f"Question quality & groundedness by section ({len(results)} judged)")
    ax_sections.legend()

    issue_counts = Counter(issue for r in results for issue in r.issues)
    if issue_counts:
        labels, counts_ = zip(*sorted(issue_counts.items(), key=lambda kv: -kv[1]))
        ax_issues.barh(labels, counts_, color="indianred")
        ax_issues.invert_yaxis()
    ax_issues.set_xlabel("Occurrences")
    ax_issues.set_title("Flagged issues (all sections)")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_judge_results_plot(results: list[JudgeResult], path: str | Path) -> None:
    """Quality + groundedness score histograms side by side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not results:
        return

    fig, (ax_quality, ax_grounded) = plt.subplots(1, 2, figsize=(10, 4.5))
    scores = list(range(1, 6))

    for ax, attr, title, color in [
        (ax_quality, "quality_score", "Question quality", "steelblue"),
        (ax_grounded, "groundedness_score", "Groundedness in article", "darkorange"),
    ]:
        from collections import Counter

        counts = Counter(getattr(r, attr) for r in results)
        ax.bar(scores, [counts.get(s, 0) for s in scores], color=color)
        ax.set_xticks(scores)
        ax.set_xlabel(f"{title} score (1-5)")
        ax.set_ylabel("Number of questions")
        ax.set_title(f"{title} distribution (n={len(results)})")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_judge_results_over_time_plot(results: list[JudgeResult], path: str | Path) -> None:
    """Mean quality + groundedness score per publication year, as a line
    chart, plus the number of judged questions per year as a bar behind it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import defaultdict

    dated = [r for r in results if r.published]
    if not dated:
        return

    by_year: dict[str, list[JudgeResult]] = defaultdict(list)
    for r in dated:
        by_year[r.published[:4]].append(r)
    years = sorted(by_year)
    counts = [len(by_year[y]) for y in years]
    quality_means = [sum(r.quality_score for r in by_year[y]) / len(by_year[y]) for y in years]
    grounded_means = [sum(r.groundedness_score for r in by_year[y]) / len(by_year[y]) for y in years]

    fig, ax = plt.subplots(figsize=(2 + 0.6 * len(years), 4.5))
    ax_n = ax.twinx()
    ax_n.bar(years, counts, color="lightgray", alpha=0.6, label="Questions judged", zorder=1)
    ax_n.set_ylabel("Questions judged")

    ax.plot(years, quality_means, marker="o", color="steelblue", label="Quality", zorder=2)
    ax.plot(years, grounded_means, marker="o", color="darkorange", label="Groundedness", zorder=2)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, rotation=45, ha="right")
    ax.set_ylim(0, 5.5)
    ax.set_ylabel("Mean score (1-5)")
    ax.set_title(f"Quality & groundedness over publication year (n={len(dated)})")
    ax.legend(loc="lower left")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_qa_compare_json(results: list[StrategyResult], path: str | Path, model: str, split: str) -> None:
    payload = {
        "dataset": f"norquad:{split}",
        "generator_model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "results": [
            {
                "strategy": r.strategy,
                "num_questions": r.num_questions,
                "mean_exact_match": r.mean_exact_match,
                "mean_f1": r.mean_f1,
                "seconds": r.seconds,
                "examples": [
                    {
                        "query_id": e.query_id,
                        "question": e.question,
                        "prediction": e.prediction,
                        "references": e.references,
                        "exact_match": e.exact_match,
                        "f1": e.f1,
                    }
                    for e in r.examples
                ],
            }
            for r in results
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def save_qa_compare_plot(results: list[StrategyResult], path: str | Path) -> None:
    """EM and F1 bars, one per strategy (closed-book / oracle / retrieved:*)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not results:
        return

    strategies = [r.strategy for r in results]
    x = np.arange(len(strategies))
    width = 0.35

    fig, ax = plt.subplots(figsize=(2 + 1.8 * len(strategies), 4.5))
    ax.bar(x - width / 2, [r.mean_exact_match for r in results], width, label="Exact Match")
    ax.bar(x + width / 2, [r.mean_f1 for r in results], width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("QA ability by strategy (shared Claude generator)")
    ax.legend()

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_saturation_json(results: list["SaturationResult"], path, model: str) -> None:
    payload = {
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "results": [
            {
                "category": r.category,
                "num_texts": r.num_texts,
                "mean_layer_norms": r.mean_layer_norms,
                "per_text_layer_norms": r.per_text_layer_norms,
            }
            for r in results
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def save_saturation_plot(results: list["SaturationResult"], path) -> None:
    """Activation-norm-by-layer, one line per category."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not results:
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for r in results:
        ax.plot(
            range(len(r.mean_layer_norms)),
            r.mean_layer_norms,
            marker="o",
            markersize=3,
            label=f"{r.category} (n={r.num_texts})",
        )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean activation L2 norm")
    ax.set_title("Activation-norm saturation by vg-rag-benchmark section")
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_saturation_bar_plots(results: list["SaturationResult"], path, layers: list[int] | None = None) -> None:
    """One bar-chart panel per layer in `layers` (default: an early, a
    mid-depth, and the two peak-divergence layers seen in exploratory runs),
    mean activation norm per category with std-dev error bars, sorted by
    mean so any real outlier is easy to spot -- and the error bars make
    clear whether an apparent difference is bigger than the within-category
    spread, the same honesty check used for the LLM-judge section results.
    """
    import statistics

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not results:
        return

    num_layers = len(results[0].mean_layer_norms)
    if layers is None:
        layers = sorted({max(0, num_layers // 3), 2 * num_layers // 3, num_layers - 2, num_layers - 1})

    fig, axes = plt.subplots(1, len(layers), figsize=(5.5 * len(layers), 5.5), squeeze=False)
    axes = axes[0]

    for ax, layer in zip(axes, layers):
        rows = []
        for r in results:
            per_text = [norms[layer] for norms in r.per_text_layer_norms]
            mean = sum(per_text) / len(per_text)
            std = statistics.pstdev(per_text) if len(per_text) > 1 else 0.0
            rows.append((r.category, r.num_texts, mean, std))
        rows.sort(key=lambda row: -row[2])

        categories = [row[0] for row in rows]
        means = [row[2] for row in rows]
        stds = [row[3] for row in rows]
        counts = [row[1] for row in rows]

        bars = ax.bar(categories, means, yerr=stds, capsize=3, color="steelblue")
        for bar, n in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) * 0.15 + 1, f"n={n}", ha="center", fontsize=7)
        ax.set_xticks(range(len(categories)))
        ax.set_xticklabels(categories, rotation=45, ha="right")
        ax.set_ylabel("Mean activation L2 norm")
        ax.set_title(f"Layer {layer}")

    fig.suptitle("Activation-norm saturation by section (mean ± std across articles)")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_judge_results_plot_rubric1(results: list["JudgeResult"], path) -> None:
    """Rubric-1 counterpart of save_judge_results_plot: match-score
    histogram plus the issue-frequency bar chart (the paper's first
    judging pass has one score axis, not two)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter

    if not results:
        return

    fig, (ax_scores, ax_issues) = plt.subplots(1, 2, figsize=(10, 4.5))

    score_counts = Counter(r.match_score for r in results)
    scores = list(range(1, 6))
    ax_scores.bar(scores, [score_counts.get(s, 0) for s in scores], color="steelblue")
    ax_scores.set_xticks(scores)
    ax_scores.set_xlabel("Question-article match score (1-5)")
    ax_scores.set_ylabel("Number of questions")
    ax_scores.set_title(f"Match score distribution (n={len(results)})")

    issue_counts = Counter(issue for r in results for issue in r.issues)
    if issue_counts:
        labels, counts = zip(*sorted(issue_counts.items(), key=lambda kv: -kv[1]))
        ax_issues.barh(labels, counts, color="indianred")
        ax_issues.invert_yaxis()
    ax_issues.set_xlabel("Occurrences")
    ax_issues.set_title("Flagged issues")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_judge_results_by_section_plot_rubric1(results: list["JudgeResult"], path, title: str | None = None) -> None:
    """Rubric-1 by-section plot (the paper's Figure 4): mean match score
    per section, sorted, n annotated, plus the issue-frequency chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter, defaultdict

    if not results:
        return

    by_group: dict[str, list] = defaultdict(list)
    for r in results:
        by_group[r.group or "ukjent"].append(r)
    sections = sorted(by_group, key=lambda g: -sum(r.match_score for r in by_group[g]) / len(by_group[g]))
    means = [sum(r.match_score for r in by_group[s]) / len(by_group[s]) for s in sections]
    counts = [len(by_group[s]) for s in sections]

    fig, (ax_sections, ax_issues) = plt.subplots(1, 2, figsize=(6 + 0.9 * len(sections), 4.5))

    bars = ax_sections.bar(sections, means, color="steelblue")
    for bar, n in zip(bars, counts):
        ax_sections.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"n={n}", ha="center", fontsize=8)
    ax_sections.set_xticks(range(len(sections)))
    ax_sections.set_xticklabels(sections, rotation=30, ha="right")
    ax_sections.set_ylim(0, 5.5)
    ax_sections.set_ylabel("Mean match score (1-5)")
    ax_sections.set_title(title or f"Question-article match quality by section ({len(results)} judged)")

    issue_counts = Counter(issue for r in results for issue in r.issues)
    if issue_counts:
        labels, counts_ = zip(*sorted(issue_counts.items(), key=lambda kv: -kv[1]))
        ax_issues.barh(labels, counts_, color="indianred")
        ax_issues.invert_yaxis()
    ax_issues.set_xlabel("Occurrences")
    ax_issues.set_title("Flagged issues (all sections)")

    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
