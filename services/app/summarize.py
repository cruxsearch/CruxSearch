"""Goal-oriented page summarization.

Uses an OpenAI-compatible endpoint when one is configured, otherwise falls back
to a deterministic extractive summary so the service works out of the box.
"""

from __future__ import annotations

import logging
import re
from typing import List

from .config import settings

logger = logging.getLogger(__name__)

_PROMPT = (
    "You are reading a web page on behalf of a search agent.\n"
    "Goal: {goal}\n\n"
    "Summarize only the information relevant to the goal. Preserve exact names, "
    "numbers, dates and units. Do not speculate or add facts that are not in the "
    "page. If the page does not contain relevant information, say so briefly.\n\n"
    "Page content:\n{content}"
)

_MAX_CHARS = 120000
_FALLBACK_CHARS = 2000


async def summarize(content: str, goal: str) -> str:
    content = content[:_MAX_CHARS]
    if settings.summary_api_key and settings.summary_base_url:
        try:
            return await _llm_summary(content, goal)
        except Exception as exc:  # noqa: BLE001 - degrade instead of failing the tool
            logger.warning("LLM summary failed (%s), using extractive fallback", exc)
    return _extractive_summary(content, goal)


async def _llm_summary(content: str, goal: str) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.summary_api_key, base_url=settings.summary_base_url)
    response = await client.chat.completions.create(
        model=settings.summary_model,
        messages=[{"role": "user", "content": _PROMPT.format(goal=goal, content=content)}],
        temperature=0,
    )
    return (response.choices[0].message.content or "").strip()


def _tokens(text: str) -> set:
    return {token for token in re.findall(r"[A-Za-z0-9]{3,}", text.lower())}


def _extractive_summary(content: str, goal: str) -> str:
    paragraphs: List[str] = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]
    if not paragraphs:
        return content.strip()[:_FALLBACK_CHARS]

    goal_tokens = _tokens(goal)
    scored = []
    for index, paragraph in enumerate(paragraphs):
        overlap = len(goal_tokens & _tokens(paragraph))
        scored.append((overlap, index, paragraph))

    chosen = sorted(sorted(scored, key=lambda item: (-item[0], item[1]))[:8], key=lambda item: item[1])
    text = "\n\n".join(item[2] for item in chosen)
    return text[:_FALLBACK_CHARS]