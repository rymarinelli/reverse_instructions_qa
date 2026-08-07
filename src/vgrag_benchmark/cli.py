"""CLI entry point: `vgrag-benchmark --models e5-small,openai-3-small`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .benchmark import DEFAULT_RECALL_KS, run_benchmark
from .data import load_benchmark_data, load_norquad_data
from .models import MODEL_REGISTRY, resolve_models
from .report import save_results_json, save_results_plot


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark embedding models on the VG RAG QA article-retrieval task.",
    )
    parser.add_argument(
        "--models",
        default="all-local",
        help=(
            "Comma-separated registry keys, 'all-local' (default, no API keys "
            "needed) or 'all'. See --list-models for the full registry."
        ),
    )
    parser.add_argument(
        "--dataset",
        choices=["vg-rag", "norquad"],
        default="vg-rag",
        help="vg-rag (zrmarine/vg-rag-benchmark, full corpus) or norquad (ltg/norquad, has real answer spans)",
    )
    parser.add_argument(
        "--split",
        default="validation",
        help="Dataset split for --dataset norquad (train/validation/test; ignored for vg-rag)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Subsample N rows (default: full dataset/split)")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed used with --limit")
    parser.add_argument("--top-k", type=int, default=10, help="Depth used for MRR")
    parser.add_argument(
        "--recall-ks",
        default=",".join(str(k) for k in DEFAULT_RECALL_KS),
        help="Comma-separated cutoffs for Recall@K",
    )
    parser.add_argument("--no-cache", action="store_true", help="Don't read/write embedding_cache/")
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory to write <run-name>.csv/.json/.png into (default: results/)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Filename stem for saved results (default: '<dataset>-latest')",
    )
    parser.add_argument("--no-save", action="store_true", help="Only print the table, don't write results-dir files")
    parser.add_argument("--list-models", action="store_true", help="List registered models and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_models:
        for key, embedder in MODEL_REGISTRY.items():
            flag = "local" if embedder.requires_env is None else f"needs ${embedder.requires_env}"
            print(f"{key:20s} {embedder.name:45s} ({flag})")
        return 0

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    models = resolve_models(model_keys)
    if not models:
        print("No models selected.", file=sys.stderr)
        return 1

    recall_ks = tuple(int(k) for k in args.recall_ks.split(","))

    if args.dataset == "norquad":
        print(f"Loading ltg/norquad split={args.split} (limit={args.limit or 'all'})...")
        data = load_norquad_data(split=args.split, limit=args.limit, seed=args.seed)
        dataset_tag = f"norquad:{args.split}"
    else:
        print(f"Loading zrmarine/vg-rag-benchmark (limit={args.limit or 'all'})...")
        data = load_benchmark_data(limit=args.limit, seed=args.seed)
        dataset_tag = "vg-rag"
    print(f"{len(data.corpus_ids)} passages, {len(data.query_ids)} questions.\n")

    results = run_benchmark(
        models,
        data,
        top_k=args.top_k,
        recall_ks=recall_ks,
        use_cache=not args.no_cache,
        dataset_tag=dataset_tag,
    )
    if not results:
        print("No models produced results (missing API keys?).", file=sys.stderr)
        return 1

    rows = [r.as_row() for r in results]
    _print_table(rows)

    if not args.no_save:
        run_name = args.run_name or f"{args.dataset}-latest"
        results_dir = Path(args.results_dir)
        csv_path = results_dir / f"{run_name}.csv"
        json_path = results_dir / f"{run_name}.json"
        plot_path = results_dir / f"{run_name}.png"
        _write_csv(rows, csv_path)
        save_results_json(results, json_path, top_k=args.top_k)
        save_results_plot(results, plot_path)
        print(f"\nWrote {csv_path}, {json_path}, {plot_path}")
    return 0


def _print_table(rows: list[dict]) -> None:
    from tabulate import tabulate

    print(tabulate(rows, headers="keys", tablefmt="github"))


def _write_csv(rows: list[dict], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
