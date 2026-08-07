"""CLI entry point: `vgrag-eval-qa --compare` (NorQuAD only — it's the only
dataset here with real gold answer text to score against)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import load_norquad_answers, load_norquad_data
from .generate import DEFAULT_MODEL, make_client
from .models import resolve_models
from .qa_eval import retrieve_top_k_context, run_qa_strategy
from .report import save_qa_compare_json, save_qa_compare_plot

DEFAULT_RETRIEVERS = ["nb-sbert", "pplx-embed-0.6b"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare QA ability across a shared Claude generator: closed-book, oracle "
            "(gold passage), and retrieval-augmented with each embedding model."
        ),
    )
    parser.add_argument("--split", default="validation", help="NorQuAD split (train/validation/test)")
    parser.add_argument(
        "--retrievers",
        default=",".join(DEFAULT_RETRIEVERS),
        help="Comma-separated registry keys to use as retrievers alongside closed-book/oracle",
    )
    parser.add_argument("--top-k", type=int, default=1, help="Passages retrieved per question")
    parser.add_argument("--sample-size", type=int, default=30, help="Questions to evaluate (shared across strategies)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Anthropic model id used as the generator")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--run-name", default="norquad-qa-compare")
    return parser


def main(argv: list[str] | None = None) -> int:
    import os

    args = build_parser().parse_args(argv)

    if "ANTHROPIC_API_KEY" not in os.environ:
        print("Set $ANTHROPIC_API_KEY to run this (never pass it on the command line).", file=sys.stderr)
        return 1

    retriever_keys = [k.strip() for k in args.retrievers.split(",") if k.strip()]
    retrievers = resolve_models(retriever_keys)

    print(f"Loading ltg/norquad split={args.split}...")
    data = load_norquad_data(split=args.split)
    answers = load_norquad_answers(split=args.split)
    passage_by_id = dict(zip(data.corpus_ids, data.corpus_texts))
    print(f"{len(data.corpus_ids)} passages, {len(data.query_ids)} questions.\n")

    client = make_client()
    results = []

    print("Running closed-book (no retrieval)...")
    results.append(
        run_qa_strategy("closed-book", data, answers, args.model, client, sample_size=args.sample_size, seed=args.seed)
    )

    print("Running oracle (real source passage)...")
    oracle_context = {qid: passage_by_id[gold_id] for qid, gold_id in zip(data.query_ids, data.gold_ids)}
    results.append(
        run_qa_strategy(
            "oracle", data, answers, args.model, client,
            sample_size=args.sample_size, seed=args.seed, context_by_query=oracle_context,
        )
    )

    for name, embedder in retrievers.items():
        if not embedder.is_available():
            print(f"skipping retriever {name}: not available")
            continue
        print(f"Retrieving with {name} (top-{args.top_k}) and generating...")
        context_by_query = retrieve_top_k_context(
            name, embedder, data, top_k=args.top_k, dataset_tag=f"norquad:{args.split}"
        )
        results.append(
            run_qa_strategy(
                f"retrieved:{name}", data, answers, args.model, client,
                sample_size=args.sample_size, seed=args.seed, context_by_query=context_by_query,
            )
        )

    from tabulate import tabulate

    print()
    print(tabulate([r.as_row() for r in results], headers="keys", tablefmt="github"))

    results_dir = Path(args.results_dir)
    json_path = results_dir / f"{args.run_name}.json"
    plot_path = results_dir / f"{args.run_name}.png"
    save_qa_compare_json(results, json_path, model=args.model, split=args.split)
    save_qa_compare_plot(results, plot_path)
    print(f"\nWrote {json_path}, {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
