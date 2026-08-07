# reverse_instructions_qa

Code and results for **"Model Interrogation: A Reverse Instruction
Approach"** (NLDL 2027 submission #42) — benchmarking QA and retrieval in
Norwegian news.

## Reproducing the paper

Every number and figure in the paper is regenerated from the committed
JSON files in `results/` by two commands:

```bash
pip install -e .
vgrag-paper-stats      # all statistics quoted in Sections 3.1, 3.3 and 4
vgrag-paper-figures    # Figures 4, 5, 6, 7
```

Both are deterministic and read only from `results/`. Add `--no-subtopic`
to either to skip the one analysis that needs the Hugging Face dataset
(sub-topic class tags for Figure 6); everything else runs fully offline.
`pytest tests/test_paper_reproduction.py` asserts the published numbers
directly against the committed result files.

### Where each paper artifact comes from

| Paper artifact | Command | Data of record |
|---|---|---|
| Table 3 (full-corpus retrieval) | `vgrag-benchmark --dataset vg-rag --models <model>` | `results/vg-rag-{nbsbert,e5small,mpnet}-full.json`, merged in `vg-rag-full-comparison.json` |
| Table 1 rubric / Figure 4 | `vgrag-judge-questions --by-section --rubric 1 --sample-size 8` | `results/vg-rag-question-judge-by-section.json` |
| Table 2 rubric / Figures 5, 6 | `vgrag-judge-questions --by-section --rubric 2 --sample-size 0` | `results/vg-rag-question-judge-partial-5277.json` |
| Figure 7 (activations) | `vgrag-saturation --articles-per-section 20` | `results/normistral-saturation-20.json` |
| Section 4 statistics | `vgrag-paper-stats` | all of the above |

The judging and generation steps call the Anthropic API, so re-running
them produces *new* samples rather than byte-identical output; the JSON
files above are the data of record for the published numbers.

## Article-retrieval benchmark

Two datasets, both framed the same way: index a corpus of passages, embed
each question, and check whether the model's nearest-neighbor search
surfaces the passage it came from.

- [`zrmarine/vg-rag-benchmark`](https://huggingface.co/datasets/zrmarine/vg-rag-benchmark)
  (`--dataset vg-rag`, default) — 30,300 Norwegian questions, one VG news
  article each. Retrieval-only (no gold-answer field).
- [`ltg/norquad`](https://huggingface.co/datasets/ltg/norquad)
  (`--dataset norquad`) — SQuAD-style Norwegian QA with extractive answer
  spans, `train`/`validation`/`test` splits (3808/472/472 questions).

### Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### Usage

```bash
# Local models only (no API keys needed) — the default
vgrag-benchmark

# Specific models, on a small sample for a quick check
vgrag-benchmark --models e5-small,nb-sbert --limit 500

# NorQuAD instead of vg-rag-benchmark
vgrag-benchmark --dataset norquad --models nb-sbert,pplx-embed-0.6b

# Everything, including API-backed models (reads OPENAI_API_KEY /
# COHERE_API_KEY / VOYAGE_API_KEY from the environment)
vgrag-benchmark --models all

# See the full model registry and which ones need an API key
vgrag-benchmark --list-models
```

Each run prints a table (Recall@1/5/10 and MRR@10 by default) and writes
`results/<dataset>-latest.{csv,json,png}` (override with `--run-name`,
`--results-dir`, or skip with `--no-save`). Embeddings are cached under
`embedding_cache/` (gitignored) keyed by model + dataset + text count.

### Models

Local, no API key (`sentence-transformers`):
- `e5-small` / `e5-large` — `intfloat/multilingual-e5-*`
- `mpnet-multi` — `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
- `nb-sbert` — `NbAiLab/nb-sbert-base` (Norwegian National Library)
- `pplx-embed-0.6b` — [`perplexity-ai/pplx-embed-v1-0.6B`](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6B)
  (loads with `trust_remote_code=True`)
- `pplx-embed-0.6b-norquad-tuned` — the above, fine-tuned on NorQuAD's
  `train` split (see below)

API-backed (need the matching env var set):
- `openai-3-small` / `openai-3-large`
- `cohere-multi-v3`
- `voyage-multi-2`

### Fine-tuning pplx-embed on NorQuAD

```bash
vgrag-tune-norquad --limit 400 --epochs 1 --batch-size 8 --max-seq-length 256   # what produced results/norquad-pplx-comparison.*
vgrag-tune-norquad                      # full 3808-example train split, 1 epoch
```

Trains with in-batch-negative contrastive loss (`MultipleNegativesRankingLoss`,
Adafactor optimizer) on (question, source passage) pairs from NorQuAD
`train`, saves to `models/pplx-embed-v1-0.6b-norquad/` (gitignored).

Then compare against the untuned base model on held-out data:

```bash
vgrag-benchmark --dataset norquad --split validation \
  --models pplx-embed-0.6b,pplx-embed-0.6b-norquad-tuned,nb-sbert
```

Results: `results/norquad-pplx-comparison.{csv,json,png}`.

## QA ability: NB-SBERT vs. Perplexity vs. Anthropic alone

`vgrag-eval-qa` scores retrievers on NorQuAD (which has gold answer text)
by having a fixed Claude generator answer each question under closed-book,
oracle, and retrieval-augmented conditions, scored with SQuAD-style
Exact-Match/F1.

```bash
export ANTHROPIC_API_KEY=...
vgrag-eval-qa --sample-size 30                                    # nb-sbert + pplx-embed-0.6b, the default retrievers
vgrag-eval-qa --retrievers nb-sbert,pplx-embed-0.6b-norquad-tuned --sample-size 50
```

Run `vgrag-benchmark --dataset norquad --split <split>` with the same
retrievers first to warm `embedding_cache/` and speed this up.

Results: `results/norquad-qa-compare.{json,png}`.

## LLM-as-judge: question/article quality and bias

`vgrag-judge-questions` asks a Claude model to score each question
directly against its source article — does the article support the
question, and does the question show any quality/bias red flags?

```bash
export ANTHROPIC_API_KEY=...
vgrag-judge-questions --sample-size 50            # default: 50 sampled questions, vg-rag-benchmark
vgrag-judge-questions --dataset norquad --split validation --sample-size 100
vgrag-judge-questions --sample-size 0             # judge every question (costly — 30.3k Claude calls for vg-rag)
vgrag-judge-questions --by-section --sample-size 8   # per-section stratified (vg-rag only)
```

Each judged question gets a forced tool-call response (`match_score` 1-5,
`answerable_from_article`, an `issues` list, and a rationale), written to
`results/<dataset>-question-judge.{json,png}`. Judge model defaults to
`claude-haiku-4-5-20251001` (`--model` to change it).

`--by-section` stratifies by vg-rag-benchmark's `classes` field instead of
one flat random sample, with `--sample-size` as a **per-section** cap.
Output goes to `results/<dataset>-question-judge-by-section.{json,png}`.

Results: `results/vg-rag-question-judge.{json,png}`,
`results/vg-rag-question-judge-by-section.{json,png}`.

## Activation analysis (paper Section 3.3, Figure 7)

`vgrag-saturation` measures activation magnitude for NorMistral-7B across
news sections: for each article it runs one forward pass with
`output_hidden_states=True`, takes the L2 norm of every token's hidden
state at every layer, and averages over tokens, then over articles within
a category.

```bash
vgrag-saturation --articles-per-section 20        # what produced the paper's figure
vgrag-saturation --articles-per-section 5 --sections nyheter,sport   # quick check
```

Writes `results/<run-name>.json` (including `per_text_layer_norms`, the
raw per-article norms), a per-layer trajectory plot, and multi-layer bar
charts with ±1 SD error bars. Model is `norallm/normistral-7b-warm`
(~14 GB download).

Results: `results/normistral-saturation-20.{json,png}`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Unit tests cover metrics, the FAISS index wrapper, the NorQuAD
passage-dedup logic, the LLM-judge response parsing (mocked Anthropic
client), and the activation-norm computation with synthetic tensors.
`tests/test_paper_reproduction.py` additionally asserts every statistic
quoted in the paper against the committed result files.
