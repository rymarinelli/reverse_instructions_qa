"""LLM-as-judge over (question, article) pairs, with two selectable rubrics.

Rubric 1 (the paper's Table 1, used for the 109-question stratified pass):
a single 1-5 `match_score` conflating question quality and article
support, plus answerability, issue tags, and a rationale.

Rubric 2 (the paper's Table 2, used for the large-sample pass): splits the
conflated score into two independently-judged axes --
- quality: is the question itself well-formed, clear, and specific,
  scored from the question alone;
- groundedness: does the article actually contain what's needed to answer
  the question -- the property that matters for "reverse instructions"
  (was this question really generated *from* this article, or does it
  drift beyond what the article says).

Both rubrics stay available so every judging pass reported in the paper
can be re-run from the current code, not just the latest one.

There's no gold answer text in either dataset (data.py's docstrings), so
this is the standard workaround for QA datasets that give supporting
context but not an answer string -- ask a judge model to score
question/article fit directly, rather than grading a generated answer
against a reference that doesn't exist.

Needs ANTHROPIC_API_KEY set in the environment; never pass a key on the
command line or hardcode one.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

DEFAULT_MODEL = "claude-haiku-4-5-20251001"

ISSUE_TAGS = [
    "leaks_answer_verbatim",
    "ambiguous",
    "too_generic",
    "requires_outside_knowledge",
    "off_topic",
    "grammatically_malformed",
]

_JUDGE_TOOL = {
    "name": "record_judgment",
    "description": "Record the quality and groundedness judgment for a question given its source article.",
    "input_schema": {
        "type": "object",
        "properties": {
            "quality_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": (
                    "How well-formed, clear and specific the QUESTION ITSELF is, judged as text -- "
                    "independent of whether the article actually supports it. "
                    "1=vague/generic/grammatically broken, 5=clear, specific, well-formed"
                ),
            },
            "groundedness_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": (
                    "How well the ARTICLE actually contains what's needed to answer the question -- "
                    "1=article doesn't support this question at all (unrelated or requires outside "
                    "knowledge), 5=article clearly and fully grounds the answer"
                ),
            },
            "answerable_from_article": {"type": "boolean"},
            "issues": {
                "type": "array",
                "items": {"type": "string", "enum": ISSUE_TAGS},
                "description": "Any quality/groundedness issues that apply; empty list if none",
            },
            "rationale": {"type": "string", "description": "One sentence explaining both scores"},
        },
        "required": ["quality_score", "groundedness_score", "answerable_from_article", "issues", "rationale"],
    },
}

_SYSTEM_PROMPT = """You are grading a Norwegian-language QA dataset on two separate axes. \
For each (question, article) pair, score:
1. quality_score: is the question itself clear, specific, and well-formed, as a piece of text?
2. groundedness_score: does the article actually contain what's needed to answer it?
A question can be high quality but ungrounded (well-written, but the article doesn't \
support it), or grounded but low quality (answerable, but vague/generic phrasing). \
Score them independently. Call record_judgment with your assessment. Be terse in the rationale."""

_JUDGE_TOOL_RUBRIC1 = {
    "name": "record_judgment",
    "description": "Record the quality judgment for a question given its source article.",
    "input_schema": {
        "type": "object",
        "properties": {
            "match_score": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5,
                "description": "1=unrelated/unanswerable from the article, 5=clearly and specifically answerable from it",
            },
            "answerable_from_article": {"type": "boolean"},
            "issues": {
                "type": "array",
                "items": {"type": "string", "enum": ISSUE_TAGS},
                "description": "Any quality/bias issues that apply; empty list if none",
            },
            "rationale": {"type": "string", "description": "One sentence explaining the score"},
        },
        "required": ["match_score", "answerable_from_article", "issues", "rationale"],
    },
}

_SYSTEM_PROMPT_RUBRIC1 = """You are grading a Norwegian-language QA dataset. For each \
(question, article) pair, judge how well the question matches and can be \
answered from the article, and flag any quality or bias issues. Call \
record_judgment with your assessment. Be terse in the rationale."""


@dataclass
class JudgeResult:
    query_id: object
    question: str
    answerable_from_article: bool
    issues: list[str]
    rationale: str
    quality_score: int | None = None
    groundedness_score: int | None = None
    match_score: int | None = None
    group: str | None = None
    published: str | None = None


def judge_question_article_match(client, model: str, question: str, article: str, rubric: int = 2) -> dict:
    """One judged (question, article) pair. Returns the tool_use input dict."""
    if rubric == 1:
        system, tool = _SYSTEM_PROMPT_RUBRIC1, _JUDGE_TOOL_RUBRIC1
    else:
        system, tool = _SYSTEM_PROMPT, _JUDGE_TOOL
    response = client.messages.create(
        model=model,
        max_tokens=300,
        system=system,
        tools=[tool],
        tool_choice={"type": "tool", "name": "record_judgment"},
        messages=[
            {
                "role": "user",
                "content": f"Question: {question}\n\nArticle:\n{article}",
            }
        ],
    )
    for block in response.content:
        if block.type == "tool_use" and block.name == "record_judgment":
            return block.input
    raise ValueError("Judge model did not return a record_judgment tool call")


def sample_indices_by_group(groups: list[str], sample_size_per_group: int | None, seed: int) -> list[int]:
    """Up to `sample_size_per_group` indices per distinct value in `groups`
    (None = take every index in every group), interleaved round-robin
    across groups rather than one group's full block before the next.

    Matters beyond "nicer sampling": run_question_judge submits these in
    order, and a run that dies partway through (rate limit, exhausted API
    credits -- happened) needs every group to have *some* coverage from
    whatever prefix of the list actually got processed, not just
    whichever group happened to be enumerated first (e.g. vg-rag's
    "nyheter" section alone is over half the dataset).
    """
    import itertools

    by_group: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)

    rng = random.Random(seed)
    per_group: list[list[int]] = []
    for idxs in by_group.values():
        idxs = list(idxs)
        rng.shuffle(idxs)
        if sample_size_per_group is not None and sample_size_per_group < len(idxs):
            idxs = idxs[:sample_size_per_group]
        per_group.append(idxs)

    selected = []
    for round_ in itertools.zip_longest(*per_group):
        selected.extend(i for i in round_ if i is not None)
    return selected


def run_question_judge(
    query_ids: list,
    query_texts: list[str],
    gold_texts: list[str],
    model: str = DEFAULT_MODEL,
    sample_size: int | None = 50,
    seed: int = 42,
    client=None,
    groups: list[str] | None = None,
    published_dates: list[str] | None = None,
    max_workers: int = 16,
    progress_every: int = 200,
    rubric: int = 2,
) -> list[JudgeResult]:
    """Sample and judge (question, gold article) pairs, in parallel.

    `rubric` selects the scoring schema: 1 = single match_score (the
    paper's Table 1), 2 = independent quality/groundedness scores (the
    paper's Table 2, the default).

    Without `groups`, `sample_size` caps the total number judged. With
    `groups` (one label per query, e.g. vg-rag-benchmark's news section),
    `sample_size` instead caps how many are judged *per distinct group
    value*, so small sections aren't drowned out by "nyheter" (15k/30k
    questions) in a flat random sample. `published_dates`, if given, is
    carried onto each JudgeResult for time-trend analysis; it doesn't
    affect sampling.

    Each judgment is one independent, blocking API call, so a thread pool
    turns this from ~4s/question sequential (35h for all 30.3k vg-rag
    questions) into ~4s/question / max_workers wall-clock. A single failed
    call (network hiccup, malformed tool response) is logged and skipped
    rather than aborting a run that may be hours into a large batch.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if client is None:
        import anthropic

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], max_retries=5)

    if groups is not None:
        indices = sample_indices_by_group(groups, sample_size, seed)
    else:
        indices = list(range(len(query_ids)))
        if sample_size is not None and sample_size < len(indices):
            indices = random.Random(seed).sample(indices, sample_size)

    def judge_one(i: int) -> JudgeResult | None:
        try:
            judgment = judge_question_article_match(client, model, query_texts[i], gold_texts[i], rubric=rubric)
        except Exception as exc:  # noqa: BLE001 -- one bad call shouldn't sink a multi-hour run
            print(f"skipping query_id={query_ids[i]}: {type(exc).__name__}: {exc}")
            return None
        return JudgeResult(
            query_id=query_ids[i],
            question=query_texts[i],
            quality_score=judgment.get("quality_score"),
            groundedness_score=judgment.get("groundedness_score"),
            match_score=judgment.get("match_score"),
            answerable_from_article=judgment["answerable_from_article"],
            issues=judgment["issues"],
            rationale=judgment["rationale"],
            group=groups[i] if groups is not None else None,
            published=published_dates[i] if published_dates is not None else None,
        )

    results = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(judge_one, i) for i in indices]
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                results.append(result)
            done += 1
            if progress_every and done % progress_every == 0:
                print(f"judged {done}/{len(indices)}...", flush=True)

    return results
