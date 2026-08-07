"""Activation-norm "saturation" analysis: how hard is a model working to
represent text from different vg-rag-benchmark sections?

Not full mechanistic interpretability (no causal tracing, no sparse
autoencoders, no probing classifiers) -- a cheaper, well-defined proxy:
mean L2 norm of the hidden-state activations at each transformer layer,
averaged over a text's tokens, then averaged again over several texts per
category. A category whose articles produce higher activation norms at a
given layer is one the model represents with more "energy" there, which
is the sense of "saturation" used here.
"""

from __future__ import annotations

from dataclasses import dataclass


def mean_layer_norms(hidden_states) -> list[float]:
    """hidden_states: the tuple `output_hidden_states=True` returns --
    one (batch, seq_len, hidden_dim) tensor per layer (plus the input
    embedding layer at index 0). Returns the token-and-batch-averaged L2
    norm per layer, as a plain list of floats (no torch objects), so this
    is usable/testable independent of any actual model.
    """
    norms = []
    for layer_states in hidden_states:
        # norm per token, then mean over tokens and batch
        token_norms = layer_states.norm(dim=-1)
        norms.append(token_norms.mean().item())
    return norms


@dataclass
class SaturationResult:
    category: str
    num_texts: int
    mean_layer_norms: list[float]
    per_text_layer_norms: list[list[float]]


def run_saturation_analysis(
    model,
    tokenizer,
    texts_by_category: dict[str, list[str]],
    max_chars: int = 1500,
    device: str = "cpu",
) -> list[SaturationResult]:
    import torch

    results = []
    for category, texts in texts_by_category.items():
        per_text_norms = []
        for text in texts:
            inputs = tokenizer(text[:max_chars], return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                out = model(**inputs, output_hidden_states=True)
            per_text_norms.append(mean_layer_norms(out.hidden_states))

        num_layers = len(per_text_norms[0])
        avg_per_layer = [sum(n[layer] for n in per_text_norms) / len(per_text_norms) for layer in range(num_layers)]
        results.append(
            SaturationResult(
                category=category,
                num_texts=len(texts),
                mean_layer_norms=avg_per_layer,
                per_text_layer_norms=per_text_norms,
            )
        )
    return results
