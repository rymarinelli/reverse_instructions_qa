"""Fine-tune an embedding model on NorQuAD (question -> source passage) pairs.

Produces the checkpoint that `models.PPLX_NORQUAD_TUNED_PATH` /
`pplx-embed-0.6b-norquad-tuned` in the registry expects, so it can be
benchmarked head-to-head against the untuned base model:

    vgrag-tune-norquad
    vgrag-benchmark --dataset norquad --models pplx-embed-0.6b,pplx-embed-0.6b-norquad-tuned
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_norquad_data
from .models import PPLX_NORQUAD_TUNED_PATH

BASE_MODEL = "perplexity-ai/pplx-embed-v1-0.6B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune an embedding model on NorQuAD's train split with in-batch-negative contrastive loss.",
    )
    parser.add_argument("--base-model", default=BASE_MODEL, help="HF model id or local path to start from")
    parser.add_argument("--output-dir", default=PPLX_NORQUAD_TUNED_PATH)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=384,
        help="Truncate inputs to this many tokens (bounds activation memory; NorQuAD passages can be long)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Subsample training pairs for a quick run")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.sentence_transformer import losses

    print("Loading NorQuAD train split...")
    data = load_norquad_data(split="train", limit=args.limit, seed=args.seed)
    passage_by_id = dict(zip(data.corpus_ids, data.corpus_texts))
    train_dataset = Dataset.from_dict(
        {
            "anchor": data.query_texts,
            "positive": [passage_by_id[gold_id] for gold_id in data.gold_ids],
        }
    )
    print(f"{len(train_dataset)} (question, passage) pairs from {len(data.corpus_ids)} unique passages.")

    print(f"Loading base model {args.base_model}...")
    model = SentenceTransformer(args.base_model, trust_remote_code=True)
    model.max_seq_length = args.max_seq_length

    # AdamW's two fp32 moment buffers roughly quadruple a 0.6B model's memory
    # footprint on top of params+grads, which OOMs on a CPU-only box with
    # ~15GB RAM. Adafactor factors the second moment and fits comfortably.
    training_args = SentenceTransformerTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        warmup_ratio=0.1,
        optim="adafactor",
        save_strategy="no",
        report_to=[],
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=losses.MultipleNegativesRankingLoss(model),
    )

    print(f"Training {args.epochs} epoch(s), batch size {args.batch_size}, max_seq_length {args.max_seq_length}...")
    trainer.train()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model.save(args.output_dir)
    _fix_remote_code_module_paths(Path(args.output_dir))
    print(f"Saved tuned model to {args.output_dir}")
    return 0


def _fix_remote_code_module_paths(output_dir: Path) -> None:
    """Work around a sentence-transformers save/load mismatch for
    pplx-embed's custom quantizer module: `model.save()` writes
    `st_quantize.py` into `2_FlexibleQuantizer/`, but reloading from a local
    path does `import_module("st_quantize")` against the *root* of
    `output_dir`, not that submodule directory, so it 404s unless the file
    is also copied up top-level (as it effectively is when loaded straight
    from the Hub cache, which adds each module's own folder to sys.path)."""
    import shutil

    for module_dir in output_dir.glob("*_*"):
        for py_file in module_dir.glob("*.py"):
            target = output_dir / py_file.name
            if not target.exists():
                shutil.copy(py_file, target)


if __name__ == "__main__":
    raise SystemExit(main())
