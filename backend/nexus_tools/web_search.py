"""Free live web search via DuckDuckGo (ddgs) with untrusted-context framing."""

from __future__ import annotations

import re
from typing import Any

from ddgs import DDGS

_REALTIME_RE = re.compile(
    r"\b(?:latest|recent|recently|today|tonight|yesterday|this week|this month|this year|"
    r"news|weather|temperature|forecast|price|stock|score|match|released|release|"
    r"current|currently|now|live|who won|winner|2025|2026|search|"
    r"who is|who was|what is|what are|when did|when was|where is|how many|tell me about)\b",
    re.IGNORECASE,
)


def needs_web_search(user_text: str) -> bool:
    """Heuristic check for queries that likely require live online information."""
    return bool(_REALTIME_RE.search(user_text))


def search_web_snippets(query: str, max_results: int = 5) -> list[dict[str, str]]:
    """Fetch top DuckDuckGo text snippets without any paid API key."""
    results: list[dict[str, str]] = []
    with DDGS(timeout=4) as ddgs:
        for row in ddgs.text(query, max_results=max_results):
            title = str(row.get("title", "")).strip()[:120]
            body = str(row.get("body", "")).strip()[:320]
            href = str(row.get("href", "")).strip()
            if title or body:
                results.append({"title": title, "body": body, "url": href})
    return results


def format_search_context(snippets: list[dict[str, Any]]) -> str:
    """Format snippets as factual reference context for the LLM."""
    if not snippets:
        return ""
    lines = ["LIVE WEB RESULTS (use these facts to answer the user's question clearly):"]
    for idx, item in enumerate(snippets, start=1):
        lines.append(f"[{idx}] {item['title']} — {item['body']}")
    return "\n".join(lines)
