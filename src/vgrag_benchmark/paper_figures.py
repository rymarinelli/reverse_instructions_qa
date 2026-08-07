"""Regenerate every figure in the NLDL paper from the committed result
files under results/.

Deterministic: reads the JSON files of record, writes PNGs. Run as
`vgrag-paper-figures`. Figure numbers below match the paper.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .judge import JudgeResult
from .mech_interp import SaturationResult
from .report import (
    save_judge_results_by_section_plot_rubric1,
    save_judge_results_over_time_plot,
    save_saturation_bar_plots,
    save_saturation_plot,
)


def _judge_results_from_json(path: str | Path) -> list[JudgeResult]:
    payload = json.loads(Path(path).read_text())
    return [
        JudgeResult(
            query_id=j["query_id"],
            question=j["question"],
            answerable_from_article=j["answerable_from_article"],
            issues=j["issues"],
            rationale=j["rationale"],
            quality_score=j.get("quality_score"),
            groundedness_score=j.get("groundedness_score"),
            match_score=j.get("match_score"),
            group=j.get("group"),
            published=j.get("published"),
        )
        for j in payload["judgments"]
    ]


def _saturation_results_from_json(path: str | Path) -> list[SaturationResult]:
    payload = json.loads(Path(path).read_text())
    return [
        SaturationResult(
            category=r["category"],
            num_texts=r["num_texts"],
            mean_layer_norms=r["mean_layer_norms"],
            per_text_layer_norms=r["per_text_layer_norms"],
        )
        for r in payload["results"]
    ]


def figure4_match_quality_by_category(judge_109_path: str | Path, out: Path) -> Path:
    """Figure 4: question-article match quality by category (rubric 1)."""
    results = _judge_results_from_json(judge_109_path)
    save_judge_results_by_section_plot_rubric1(
        results, out, title="Question-article match quality by category"
    )
    return out


def figure5_quality_groundedness_over_time(judge_large_path: str | Path, out: Path) -> Path:
    """Figure 5: quality and groundedness over publication year (rubric 2)."""
    results = _judge_results_from_json(judge_large_path)
    save_judge_results_over_time_plot(results, out)
    return out


def figure6_by_subtopic(judge_large_path: str | Path, out: Path, metadata_by_id: dict) -> Path:
    """Figure 6: quality and groundedness by news sub-topic (rubric 2).

    Sub-topic is the second `classes` tag (innenriks/utenriks/meninger/...);
    the large-sample pass is all one *section* (nyheter), so the sub-topic
    tag is what varies within it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    payload = json.loads(Path(judge_large_path).read_text())
    by_topic: dict[str, list[dict]] = defaultdict(list)
    for j in payload["judgments"]:
        meta = metadata_by_id.get(j["query_id"])
        if meta:
            by_topic[meta["subtopic"]].append(j)

    # roll sub-topics with very few articles into one "other" bar rather
    # than plotting a dozen n=1 bars
    MIN_N = 16
    rows = [(topic, items) for topic, items in by_topic.items() if len(items) >= MIN_N]
    other = [j for topic, items in by_topic.items() if len(items) < MIN_N for j in items]
    if other:
        rows.append(("other", other))
    rows.sort(key=lambda r: -statistics.mean(j["groundedness_score"] for j in r[1]))

    topics = [r[0] for r in rows]
    counts = [len(r[1]) for r in rows]
    quality = [statistics.mean(j["quality_score"] for j in r[1]) for r in rows]
    grounded = [statistics.mean(j["groundedness_score"] for j in r[1]) for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(topics))
    width = 0.35
    ax.bar(x - width / 2, quality, width, label="Quality", color="steelblue")
    bars = ax.bar(x + width / 2, grounded, width, label="Groundedness", color="darkorange")
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"n={n}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(topics, rotation=20, ha="right")
    ax.set_ylim(0, 5.5)
    ax.set_ylabel("Mean score (1-5)")
    ax.set_title(f"Quality & groundedness by nyheter sub-topic (n={len(payload['judgments'])} total)")
    ax.legend()

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def figure7_layer11_activation(saturation_path: str | Path, out: Path, layer: int = 11) -> Path:
    """Figure 7: mean layer-11 activation norms in NorMistral-7B by section."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = _saturation_results_from_json(saturation_path)
    rows = []
    for r in results:
        if r.category == "mangler-seksjon":
            continue
        vals = [a[layer] for a in r.per_text_layer_norms]
        rows.append((r.category, len(vals), statistics.mean(vals), statistics.pstdev(vals) if len(vals) > 1 else 0.0))
    rows.sort(key=lambda r: -r[2])

    categories = [r[0] for r in rows]
    counts = [r[1] for r in rows]
    means = [r[2] for r in rows]
    stds = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bars = ax.bar(categories, means, yerr=stds, capsize=4, color="steelblue", edgecolor="black", linewidth=0.5)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) * 0.2 + 0.5, f"n={n}", ha="center", fontsize=9)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=40, ha="right", fontsize=10)
    ax.set_ylabel("Mean L2 Activation Norm (± SD)", fontsize=11)
    ax.set_title(f"Layer-{layer} Hidden-State Activation Norm by Article Category in NorMistral-7B", fontsize=13)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-109", default="results/vg-rag-question-judge-by-section.json")
    parser.add_argument("--judge-large", default="results/vg-rag-question-judge-partial-5277.json")
    parser.add_argument("--saturation", default="results/normistral-saturation-20.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--no-subtopic",
        action="store_true",
        help="Skip Figure 6 (it needs the HF dataset for class tags; the other figures are offline)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.results_dir)
    written = []

    written.append(figure4_match_quality_by_category(args.judge_109, out_dir / "paper-figure4-match-by-category.png"))
    written.append(figure5_quality_groundedness_over_time(args.judge_large, out_dir / "paper-figure5-over-time.png"))

    if not args.no_subtopic:
        from .data import load_vg_rag_metadata

        print("Loading vg-rag-benchmark metadata for sub-topic labels...")
        metadata_by_id = load_vg_rag_metadata()
        written.append(figure6_by_subtopic(args.judge_large, out_dir / "paper-figure6-by-subtopic.png", metadata_by_id))

    written.append(figure7_layer11_activation(args.saturation, out_dir / "paper-figure7-layer11.png"))

    # supporting figures: all-layer trajectory + multi-layer bars behind Figure 7
    saturation = _saturation_results_from_json(args.saturation)
    save_saturation_plot(saturation, out_dir / "paper-figure7-supporting-all-layers.png")
    save_saturation_bar_plots(saturation, out_dir / "paper-figure7-supporting-bars.png")
    written += [out_dir / "paper-figure7-supporting-all-layers.png", out_dir / "paper-figure7-supporting-bars.png"]

    for p in written:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
