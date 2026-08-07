"""Registry of embedding models available to the benchmark CLI."""

from __future__ import annotations

from .embedders import CohereEmbedder, Embedder, OpenAIEmbedder, SentenceTransformerEmbedder, VoyageEmbedder

# Where finetune.py writes the NorQuAD-tuned Perplexity checkpoint; read here
# too so the registry can offer it once it exists (skipped as unavailable
# until then, same as any other API-key-gated model).
PPLX_NORQUAD_TUNED_PATH = "models/pplx-embed-v1-0.6b-norquad"

# Local sentence-transformers models need no API key, so these are what
# `--models all-local` and the CLI default run out of the box. The
# e5 models expect "query: " / "passage: " prefixes per their model card.
MODEL_REGISTRY: dict[str, Embedder] = {
    "e5-small": SentenceTransformerEmbedder(
        "intfloat/multilingual-e5-small",
        prefix_query="query: ",
        prefix_passage="passage: ",
    ),
    "e5-large": SentenceTransformerEmbedder(
        "intfloat/multilingual-e5-large",
        prefix_query="query: ",
        prefix_passage="passage: ",
    ),
    "mpnet-multi": SentenceTransformerEmbedder(
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    ),
    "nb-sbert": SentenceTransformerEmbedder("NbAiLab/nb-sbert-base"),
    "pplx-embed-0.6b": SentenceTransformerEmbedder(
        "perplexity-ai/pplx-embed-v1-0.6B",
        trust_remote_code=True,
        # Setting max_seq_length alone doesn't work here -- this custom
        # model's tokenizer path ignores it (confirmed: it still processed
        # all 16,001 tokens of a test string with max_seq_length=512 set).
        # A batch gets padded to its longest member, so one 23.5k-char
        # vg-rag article dragged an entire batch to a pathological length
        # and a 20-article CPU pass didn't finish in 5 minutes. max_chars
        # truncates the raw string before tokenization, which the model
        # can't opt out of. 2500 chars ~ same order of magnitude as
        # e5-small's native 512-token cap for Norwegian text.
        max_seq_length=512,
        max_chars=2500,
    ),
    "pplx-embed-0.6b-norquad-tuned": SentenceTransformerEmbedder(
        PPLX_NORQUAD_TUNED_PATH,
        trust_remote_code=True,
        local_only=True,
    ),
    "openai-3-small": OpenAIEmbedder("text-embedding-3-small"),
    "openai-3-large": OpenAIEmbedder("text-embedding-3-large"),
    "cohere-multi-v3": CohereEmbedder("embed-multilingual-v3.0"),
    "voyage-multi-2": VoyageEmbedder("voyage-multilingual-2"),
}

LOCAL_MODELS = [k for k, v in MODEL_REGISTRY.items() if v.requires_env is None]


def resolve_models(keys: list[str]) -> dict[str, Embedder]:
    """Expand CLI `--models` selection into a name -> Embedder mapping.

    Accepts registry keys, "all" (every registered model) or "all-local"
    (only models that don't need an API key).
    """
    if keys == ["all"]:
        keys = list(MODEL_REGISTRY)
    elif keys == ["all-local"]:
        keys = LOCAL_MODELS

    unknown = [k for k in keys if k not in MODEL_REGISTRY]
    if unknown:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model(s) {unknown}. Available: {available}")

    return {k: MODEL_REGISTRY[k] for k in keys}
