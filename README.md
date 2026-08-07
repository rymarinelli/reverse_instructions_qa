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
directly, so a change that would invalidate the paper fails the suite.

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
files above are the data of record for the published numbers, and
`vgrag-paper-stats` recomputes every downstream statistic from them
deterministically.

### Known discrepancies between the draft and the data

Two numbers in the current draft don't match the result files:

1. **Section 3.1** says "the average score of the answerable questions was
   3.6". 3.66 is the mean of the *flat 50-question* run
   (`results/vg-rag-question-judge.json`), across all questions, not the
   answerable subset. In the 109-question by-section run the mean over all
   questions is 3.84, and over the answerable subset only it is 4.81. The
   sentence appears to merge two different runs.
2. **Section 4** gives the large-sample groundedness t-statistic as
   ≈30.6; recomputing from `vg-rag-question-judge-partial-5277.json`
   gives **31.6** (the p-value, 4.8×10⁻²⁰¹, matches).

A third point is a framing rather than an arithmetic issue. Section 3.3
says questions that scored lower "(sport, travel, etc.)" also have lower
activations. Travel fits; sport does not — sport is mid-pack on question
quality (3.88, 7th of 13) despite having the lowest layer-11 activation,
and `forbruker` runs the other way (low quality, second-highest
activation). Across the 13 comparable categories the correlation is
positive but not significant (Spearman ρ=0.477, p=0.099; Pearson r=0.497,
p=0.084), which `vgrag-paper-stats` prints and
`test_paper_reproduction.py` pins.

## Article-retrieval benchmark

Two datasets, both framed the same way: index a corpus of passages, embed
each question, and check whether the model's nearest-neighbor search
surfaces the passage it came from.

- [`zrmarine/vg-rag-benchmark`](https://huggingface.co/datasets/zrmarine/vg-rag-benchmark)
  (`--dataset vg-rag`, default) — 30,300 Norwegian questions, one VG news
  article each (article, ingress, title, url, classes, published date; all
  ids unique). No separate gold-answer field, so this dataset only supports
  scoring **retrieval** (does the correct article come back in the top-k?),
  not free-text answer generation.
- [`ltg/norquad`](https://huggingface.co/datasets/ltg/norquad)
  (`--dataset norquad`) — a SQuAD-style Norwegian QA dataset with real
  extractive answer spans, Wikipedia + news passages, `train`/`validation`/`test`
  splits (3808/472/472 questions). Several questions per passage, so the
  corpus is built by deduplicating `context`.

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

# NorQuAD instead of vg-rag-benchmark (scores on held-out validation by
# default, since `train` is what vgrag-tune-norquad fine-tunes on)
vgrag-benchmark --dataset norquad --models nb-sbert,pplx-embed-0.6b

# Everything, including API-backed models (reads OPENAI_API_KEY /
# COHERE_API_KEY / VOYAGE_API_KEY from the environment; never pass keys on
# the command line or in code)
vgrag-benchmark --models all

# See the full model registry and which ones need an API key
vgrag-benchmark --list-models
```

Each run prints a table (Recall@1/5/10 and MRR@10 by default) and writes
`results/<dataset>-latest.{csv,json,png}` (override with `--run-name`,
`--results-dir`, or skip with `--no-save`). The PNG is a grouped Recall@K
bar chart plus an MRR bar chart. Embeddings are cached under
`embedding_cache/` (gitignored) keyed by model + dataset + text count, so
re-running with the same `--limit` is fast after the first pass.

### Models

Local, no API key (`sentence-transformers`):
- `e5-small` / `e5-large` — `intfloat/multilingual-e5-*`
- `mpnet-multi` — `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
- `nb-sbert` — `NbAiLab/nb-sbert-base` (Norwegian National Library)
- `pplx-embed-0.6b` — [`perplexity-ai/pplx-embed-v1-0.6B`](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6B)
  (loads with `trust_remote_code=True` — Perplexity's own modeling code runs
  locally; MIT licensed, but review it if that trust model matters to you)
- `pplx-embed-0.6b-norquad-tuned` — the above, fine-tuned on NorQuAD's
  `train` split (see below). Registered but skipped as "not found locally
  yet" until you've actually run the fine-tune.

API-backed (need the matching env var set):
- `openai-3-small` / `openai-3-large`
- `cohere-multi-v3`
- `voyage-multi-2`

### Fine-tuning pplx-embed on NorQuAD

```bash
vgrag-tune-norquad --limit 400 --epochs 1 --batch-size 8 --max-seq-length 256   # what produced the results below
vgrag-tune-norquad                      # full 3808-example train split, 1 epoch (see caveat)
```

Trains with in-batch-negative contrastive loss (`MultipleNegativesRankingLoss`,
Adafactor optimizer — AdamW's two fp32 moment buffers roughly quadruple a
0.6B model's memory footprint, which OOM-killed this on a 15GB CPU box) on
(question, source passage) pairs from NorQuAD `train`, saves to
`models/pplx-embed-v1-0.6b-norquad/` (gitignored — it's a full ~2.4GB model
checkpoint, not something to commit).

**CPU-only caveat:** on 4 CPU cores this ran at ~35-70s/training step. A
400-example, batch-8 run (50 steps) took ~32 minutes; the full 3808-example
train split at the same batch size would be ~19 hours. Run the full split
on a GPU machine if you want the complete tune — the CLI/script are the
same either way, just faster.

Then compare it against the untuned base model on held-out data:

```bash
vgrag-benchmark --dataset norquad --split validation \
  --models pplx-embed-0.6b,pplx-embed-0.6b-norquad-tuned,nb-sbert
```

### Results: NorQuAD validation, nb-sbert vs. pplx-embed (untuned vs. tuned)

`results/norquad-pplx-comparison.{csv,json,png}` — 353 passages, 472
questions, `ltg/norquad` `validation` split. The tuned checkpoint was
fine-tuned on 400 sampled `train` pairs (1 epoch, batch size 8, max
sequence length 256, Adafactor optimizer — see below); evaluation is on
the held-out validation split, so this isn't testing on training data.

| model | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| nb-sbert | 0.640 | 0.788 | 0.858 | 0.704 |
| pplx-embed-0.6b | 0.778 | 0.900 | 0.934 | 0.832 |
| pplx-embed-0.6b-norquad-tuned | 0.805 | 0.915 | 0.947 | 0.854 |

Untuned pplx-embed-0.6b already clears nb-sbert by a wide margin on this
task, and NorQuAD fine-tuning adds a further, smaller improvement on top
(Recall@1 +2.8pt, MRR +0.022) from a fairly small/short tune. Not a full
sweep — one seed, one epoch, a 400-example subsample of `train` (see
"Fine-tuning" below for why) — so treat the tuned-vs-untuned gap as
suggestive rather than definitive.

## QA ability: NB-SBERT vs. Perplexity vs. Anthropic alone

NB-SBERT and pplx-embed are retrievers, not answer generators — they can't
be scored on "QA ability" the same way a generative model can. NorQuAD has
real gold answer text (vg-rag-benchmark doesn't), so `vgrag-eval-qa` puts
all three on one shared axis: a fixed Claude generator answers each
question under closed-book (no context), oracle (real source passage), and
retrieval-augmented (context from a given embedder) conditions, scored
with SQuAD-style Exact-Match/F1 against NorQuAD's actual answers.

```bash
export ANTHROPIC_API_KEY=...
vgrag-eval-qa --sample-size 30                                    # nb-sbert + pplx-embed-0.6b, the default retrievers
vgrag-eval-qa --retrievers nb-sbert,pplx-embed-0.6b-norquad-tuned --sample-size 50
```

Run `vgrag-benchmark --dataset norquad --split <split>` with the same
retrievers first if you want this to be fast — it reuses `embedding_cache/`
under the exact same keying convention, so a cold run re-embeds a
0.6B-parameter model on CPU (tens of minutes) while a warm one finishes in
under a minute.

### Results: NorQuAD validation, 30-question sample, Claude Sonnet generator

`results/norquad-qa-compare.{json,png}`:

| strategy | Exact Match | F1 |
|---|---|---|
| closed-book (Claude alone) | 0.000 | 0.152 |
| oracle (real source passage) | 0.567 | 0.857 |
| retrieved: nb-sbert | 0.467 | 0.592 |
| retrieved: pplx-embed-0.6b | 0.500 | 0.706 |

Claude alone essentially can't answer these — they're specific factual
details from Norwegian news/Wikipedia passages, outside its parametric
knowledge, hence near-zero EM. Grounding in the real passage (oracle)
closes almost all of that gap, which is the honest upper bound for this
generator regardless of retriever quality. Between the two retrievers,
pplx-embed-0.6b's context gets noticeably closer to that ceiling than
nb-sbert's (F1 0.706 vs. 0.592) — consistent with pplx-embed's advantage
in the pure-retrieval Recall/MRR comparison above. 30 questions is a small
sample; scale up `--sample-size` for a tighter estimate.

## LLM-as-judge: question/article quality and bias

Neither dataset has a gold-answer field (just a source article), so answer
correctness can't be scored by string match against a reference. Instead,
`vgrag-judge-questions` asks a Claude model to score each question directly
against its source article — does the article actually support this
question, and does the question show any quality/bias red flags?

```bash
export ANTHROPIC_API_KEY=...   # never pass it on the command line
vgrag-judge-questions --sample-size 50            # default: 50 sampled questions, vg-rag-benchmark
vgrag-judge-questions --dataset norquad --split validation --sample-size 100
vgrag-judge-questions --sample-size 0             # judge every question (costly — 30.3k Claude calls for vg-rag)
vgrag-judge-questions --by-section --sample-size 8   # per-section stratified (vg-rag only, see below)
```

Each judged question gets a forced tool-call response (`match_score` 1-5,
`answerable_from_article`, an `issues` list, and a one-sentence rationale),
written to `results/<dataset>-question-judge.{json,png}` — a match-score
histogram plus an issue-frequency bar chart. Judge model defaults to
`claude-haiku-4-5-20251001` (`--model` to change it).

`--by-section` stratifies by vg-rag-benchmark's `classes` field (e.g.
"nyheter,meninger" -> primary section "nyheter") instead of one flat random
sample. vg-rag-benchmark is heavily skewed — nyheter 15.4k and sport 10.2k
out of 30.3k questions, with the remaining dozen sections in the tens to
low thousands — so a flat sample barely touches most sections; here
`--sample-size` is a **per-section** cap instead of a global one. Output
goes to `results/<dataset>-question-judge-by-section.{json,png}` with a
mean-score-by-section bar chart in place of the histogram.

### Results: vg-rag-benchmark, 50-question sample

`results/vg-rag-question-judge.{json,png}` — mean match score 3.66/5,
clearly bimodal: 26/50 questions scored 5 (cleanly answerable from the
article) but 10/50 scored 1 (essentially unanswerable/unrelated). The most
common flagged issue was `requires_outside_knowledge` (11/50), e.g. a
question asking who was fired from a position when the article discusses
the firing without ever naming the person. That's a real signal about the
dataset, not just embedding-model quality — worth keeping in mind when
interpreting retrieval scores, since a ~20% unanswerable-question tail
caps how high any retrieval/generation pipeline can score regardless of
model choice. A 50-question sample is small (see `--sample-size 0` above
for the full pass, at real API cost).

### Results: vg-rag-benchmark by section, 8-per-section sample

`results/vg-rag-question-judge-by-section.{json,png}` — 109 questions
across 15 sections, mean 3.84/5. `mat-og-drikke` (food/drink, 2.4/5) and
`reise` (travel, 2.9/5) score notably lower than the two dominant sections,
`nyheter` and `sport` (both ~4.0/5); `requires_outside_knowledge` is again
the most common flagged issue overall. n=8 per section is small and noisy
— directional signal about where question quality is weaker, not a
definitive ranking; increase `--sample-size` for a tighter read on any
section you care about.

## Activation analysis (paper Section 3.3, Figure 7)

`vgrag-saturation` measures how much activation "energy" NorMistral-7B
spends representing articles from each news section: for each article it
runs one forward pass with `output_hidden_states=True`, takes the L2 norm
of every token's hidden state at every layer, and averages over tokens,
then over articles within a category.

```bash
vgrag-saturation --articles-per-section 20        # what produced the paper's figure
vgrag-saturation --articles-per-section 5 --sections nyheter,sport   # quick check
```

Writes `results/<run-name>.json` (including `per_text_layer_norms`, the raw
per-article norms needed for error bars and significance tests), a
per-layer trajectory plot, and multi-layer bar charts with ±1 SD error
bars. The model is `norallm/normistral-7b-warm` (~14 GB download); the
paper's 20-articles-per-section run took ~89 minutes on CPU.

Note this is a coarse proxy, not full mechanistic interpretability — no
causal tracing, sparse autoencoders, or probing classifiers. It answers
"does the model allocate more representational magnitude to some
categories" and nothing stronger.

### What the activation analysis found

Activation norm rises near-exponentially from ~layer 15 to a peak at layer
31, then drops sharply at the final layer (an artifact of the final
normalization before the output head, not a category effect). Relative
spread *between* categories is largest in early layers (CV 4.1% at layer
2) and smallest around layer 20 (0.74%).

At layer 11, categories differ significantly (Kruskal-Wallis H=42.87,
p<0.0001, n=20 articles/category). After BH correction over all 14
one-vs-rest tests, three survive: `helse` (81.7) and `forbruker` (80.2)
significantly high, `sport` (75.3) significantly low. The other eleven sit
in a tight 76.6–79.4 band. This replicated when the sample was quadrupled
from 5 to 20 articles per category.

### Tests

```bash
pip install -e ".[dev]"
pytest
```

Unit tests cover metrics, the FAISS index wrapper, the NorQuAD
passage-dedup logic, the LLM-judge response parsing (mocked Anthropic
client), and the activation-norm computation with synthetic tensors — they
don't hit the network, call a real API, or download models.
`tests/test_paper_reproduction.py` additionally asserts every statistic
quoted in the paper against the committed result files.
