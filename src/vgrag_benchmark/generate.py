"""Claude answer generation, closed-book or grounded in a passage."""

from __future__ import annotations

import os

DEFAULT_MODEL = "claude-sonnet-5"

_GROUNDED_PROMPT = """Artikkel:
{context}

Spørsmål: {question}

Svar så kort som mulig (helst noen få ord), kun basert på artikkelen over. \
Hvis svaret ikke finnes i artikkelen, svar nøyaktig: Ukjent."""

_CLOSED_BOOK_PROMPT = """Spørsmål: {question}

Svar så kort som mulig (helst noen få ord)."""


def make_client():
    import anthropic

    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def generate_answer(client, model: str, question: str, context: str | None = None, max_tokens: int = 60) -> str:
    prompt = _GROUNDED_PROMPT.format(context=context, question=question) if context else _CLOSED_BOOK_PROMPT.format(
        question=question
    )
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text").strip()
