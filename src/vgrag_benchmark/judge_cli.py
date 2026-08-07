"""CLI entry point: `vgrag-judge-questions --dataset vg-rag --sample-size 50`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import load_benchmark_data, load_norquad_data, load_vg_rag_metadata
from .judge import DEFAULT_MODEL, run_question_judge
from .report import (
    save_judge_results_by_section_plot,
    save_judge_results_by_section_plot_rubric1,
    save_judge_results_json,
    save_judge_results_over_time_plot,
    save_judge_results_plot,
    save_judge_results_plot_rubric1,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-as-judge: question quality and groundedness in its source article.",
    )
    parser.add_argument("--dataset", choices=["vg-rag", "norquad"], default="vg-rag")
    parser.add_argument("--split", default="validation", help="Dataset split for --dataset norquad (ignored for vg-rag)")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Questions to judge (0 = all, costly). With --by-section, this is a PER-SECTION cap instead.",
    )
    parser.add_argument(
        "--by-section",
        action="store_true",
        help="Stratify by vg-rag-benchmark's news section (nyheter/sport/rampelys/...) instead of one flat sample "
        "(vg-rag only — NorQuAD has no section field)",
    )
    parser.add_argument(
        "--rubric",
        type=int,
        choices=[1, 2],
        default=2,
        help="1 = single match_score (paper Table 1); 2 = separate quality + groundedness scores (paper Table 2, default)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Anthropic model id used as judge")
    parser.add_argument("--max-workers", type=int, default=16, help="Concurrent judge API calls")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--run-name", default=None, help="Filename stem (default: '<dataset>-question-judge')")
    return parser


def main(argv: list[str] | None = None) -> int:
    import os

    args = build_parser().parse_args(argv)

    if "ANTHROPIC_API_KEY" not in os.environ:
        print("Set $ANTHROPIC_API_KEY to run the judge (never pass it on the command line).", file=sys.stderr)
        return 1

    if args.by_section and args.dataset != "vg-rag":
        print("--by-section only applies to --dataset vg-rag (NorQuAD has no section field).", file=sys.stderr)
        return 1

    published_dates = None
    if args.dataset == "norquad":
        print(f"Loading ltg/norquad split={args.split}...")
        data = load_norquad_data(split=args.split)
        dataset_tag = f"norquad:{args.split}"
        groups = None
    else:
        print("Loading zrmarine/vg-rag-benchmark...")
        data = load_benchmark_data()
        dataset_tag = "vg-rag"
        metadata_by_id = load_vg_rag_metadata()
        published_dates = [metadata_by_id[qid]["published"] for qid in data.query_ids]
        groups = [metadata_by_id[qid]["section"] for qid in data.query_ids] if args.by_section else None

    passage_by_id = dict(zip(data.corpus_ids, data.corpus_texts))
    gold_texts = [passage_by_id[g] for g in data.gold_ids]
    sample_size = None if args.sample_size == 0 else args.sample_size
    if groups is not None:
        print(f"Judging up to {sample_size} questions per section (sections: {sorted(set(groups))}) with {args.model}...")
    else:
        print(f"Judging {sample_size or len(data.query_ids)} of {len(data.query_ids)} questions with {args.model}...")

    results = run_question_judge(
        query_ids=data.query_ids,
        query_texts=data.query_texts,
        gold_texts=gold_texts,
        model=args.model,
        sample_size=sample_size,
        seed=args.seed,
        groups=groups,
        published_dates=published_dates,
        max_workers=args.max_workers,
        rubric=args.rubric,
    )

    if args.rubric == 1:
        match = [r.match_score for r in results]
        print(f"Judged {len(results)} questions. Mean match score: {sum(match) / len(match):.2f}/5")
    else:
        quality = [r.quality_score for r in results]
        grounded = [r.groundedness_score for r in results]
        print(
            f"Judged {len(results)} questions. Mean quality: {sum(quality) / len(quality):.2f}/5, "
            f"mean groundedness: {sum(grounded) / len(grounded):.2f}/5"
        )

    run_name = args.run_name or f"{args.dataset}-question-judge" + ("-by-section" if args.by_section else "")
    results_dir = Path(args.results_dir)
    json_path = results_dir / f"{run_name}.json"
    plot_path = results_dir / f"{run_name}.png"
    save_judge_results_json(results, json_path, model=args.model, dataset_tag=dataset_tag)
    if args.by_section:
        plot_fn = save_judge_results_by_section_plot_rubric1 if args.rubric == 1 else save_judge_results_by_section_plot
    else:
        plot_fn = save_judge_results_plot_rubric1 if args.rubric == 1 else save_judge_results_plot
    plot_fn(results, plot_path)

    written = [json_path, plot_path]
    # the over-time plot needs both rubric-2 axes; rubric-1 runs skip it
    if published_dates is not None and args.rubric == 2:
        time_plot_path = results_dir / f"{run_name}-over-time.png"
        save_judge_results_over_time_plot(results, time_plot_path)
        written.append(time_plot_path)

    print(f"Wrote {', '.join(str(p) for p in written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
