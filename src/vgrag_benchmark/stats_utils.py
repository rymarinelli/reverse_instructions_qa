"""Small statistics helpers shared by the paper-reproduction scripts."""

from __future__ import annotations


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """BH-adjusted p-values (FDR step-up), returned in the input's order.

    Each adjusted value is min over larger ranks of p*(n/rank), clipped so
    the sequence is monotone -- the standard construction, kept dependency-
    free because statsmodels isn't otherwise needed in this project.
    """
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adjusted = [0.0] * n
    running_min = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        running_min = min(running_min, pvals[i] * n / rank)
        adjusted[i] = running_min
    return adjusted
