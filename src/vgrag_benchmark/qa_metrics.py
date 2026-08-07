"""SQuAD-style Exact-Match / token-F1, scored against the best of several
acceptable reference answers (NorQuAD gives one or more per question).
"""

from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return re.sub(r"\s+", " ", text).strip()


def exact_match_score(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def f1_score(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def best_exact_match(prediction: str, references: list[str]) -> float:
    return max((exact_match_score(prediction, ref) for ref in references), default=0.0)


def best_f1(prediction: str, references: list[str]) -> float:
    return max((f1_score(prediction, ref) for ref in references), default=0.0)
