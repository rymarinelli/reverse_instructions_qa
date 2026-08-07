"""CLI entry point: `vgrag-saturation --articles-per-section 5`.

Loads NorMistral-7b (norallm/normistral-7b-warm) and computes per-layer
activation-norm "saturation" for a small sample of vg-rag-benchmark
articles from each news section.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_benchmark_data, load_vg_rag_metadata
from .mech_interp import run_saturation_analysis
from .report import save_saturation_bar_plots, save_saturation_json, save_saturation_plot

DEFAULT_MODEL = "norallm/normistral-7b-warm"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Per-layer activation-norm saturation by vg-rag-benchmark section.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--articles-per-section", type=int, default=5)
    parser.add_argument("--max-chars", type=int, default=1500, help="Truncate article text before tokenizing")
    parser.add_argument("--sections", default=None, help="Comma-separated section subset (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--run-name", default="normistral-saturation")
    return parser


def main(argv: list[str] | None = None) -> int:
    import random

    args = build_parser().parse_args(argv)

    print("Loading zrmarine/vg-rag-benchmark...")
    data = load_benchmark_data()
    metadata_by_id = load_vg_rag_metadata()
    article_by_id = dict(zip(data.corpus_ids, data.corpus_texts))

    by_section: dict[str, list[int]] = {}
    for qid in data.query_ids:
        by_section.setdefault(metadata_by_id[qid]["section"], []).append(qid)

    wanted_sections = args.sections.split(",") if args.sections else sorted(by_section)
    rng = random.Random(args.seed)
    texts_by_category = {}
    for section in wanted_sections:
        ids = by_section.get(section, [])
        sample_ids = rng.sample(ids, min(args.articles_per_section, len(ids)))
        texts_by_category[section] = [article_by_id[qid] for qid in sample_ids]
        print(f"  {section}: {len(sample_ids)} articles")

    print(f"\nLoading {args.model} (this is a ~7B parameter model; expect this to take a while on CPU)...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
    model.eval()

    print("Running saturation analysis...")
    results = run_saturation_analysis(model, tokenizer, texts_by_category, max_chars=args.max_chars)

    for r in results:
        print(f"  {r.category:15s} n={r.num_texts} final-layer norm={r.mean_layer_norms[-1]:.2f}")

    results_dir = Path(args.results_dir)
    json_path = results_dir / f"{args.run_name}.json"
    plot_path = results_dir / f"{args.run_name}.png"
    bars_path = results_dir / f"{args.run_name}-bars.png"
    save_saturation_json(results, json_path, model=args.model)
    save_saturation_plot(results, plot_path)
    save_saturation_bar_plots(results, bars_path)
    print(f"\nWrote {json_path}, {plot_path}, {bars_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
