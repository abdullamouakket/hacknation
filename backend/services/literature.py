"""Semantic Scholar search + Claude Haiku relevance filtering."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx
from anthropic import AsyncAnthropic

SEMANTIC_SCHOLAR_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"

STOPWORDS = frozenset(
    "a an the and or but if in on at to for of as is was are were be been being "
    "with from by into through over under than then this that these those it its "
    "we our you your they their not no may might can could should would will "
    "when where which who how does do did has have had".split()
)


def _extract_keywords(hypothesis: str, max_terms: int = 8) -> str:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-]{1,}", hypothesis.lower())
    scored: list[tuple[int, str]] = []
    for t in tokens:
        if t in STOPWORDS or len(t) < 3:
            continue
        scored.append((len(t), t))
    scored.sort(reverse=True)
    seen: set[str] = set()
    picked: list[str] = []
    for _, t in scored:
        if t not in seen:
            seen.add(t)
            picked.append(t)
        if len(picked) >= max_terms:
            break
    if not picked:
        return hypothesis[:200].strip() or "biology experiment"
    return " ".join(picked[:max_terms])


def _haiku_model() -> str:
    return os.getenv("ANTHROPIC_MODEL_HAIKU", "claude-3-5-haiku-20241022")


def _authors_str(authors: Any) -> str:
    if not authors:
        return ""
    names: list[str] = []
    for a in authors[:6]:
        if isinstance(a, dict) and a.get("name"):
            names.append(str(a["name"]))
        elif isinstance(a, str):
            names.append(a)
    return ", ".join(names)


async def search_semantic_scholar(query: str, limit: int = 10) -> list[dict[str, Any]]:
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,authors,year,externalIds,abstract,citationCount",
    }
    headers = {"User-Agent": "BioForge/0.1 (hackathon; contact: local)"}
    async with httpx.AsyncClient(timeout=30.0, headers=headers) as client:
        r = await client.get(SEMANTIC_SCHOLAR_SEARCH, params=params)
        r.raise_for_status()
        data = r.json()
    return list(data.get("data") or [])


async def classify_papers_with_haiku(
    client: AsyncAnthropic,
    hypothesis: str,
    papers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not papers:
        return []

    compact = []
    for i, p in enumerate(papers):
        doi = (p.get("externalIds") or {}).get("doi") or ""
        compact.append(
            {
                "idx": i,
                "title": (p.get("title") or "")[:400],
                "year": p.get("year"),
                "abstract": ((p.get("abstract") or "")[:1200]),
                "doi": doi,
            }
        )

    user = json.dumps({"hypothesis": hypothesis, "papers": compact}, ensure_ascii=False)
    msg = await client.messages.create(
        model=_haiku_model(),
        max_tokens=1200,
        temperature=0,
        system=(
            "You classify literature search results for a biotech hypothesis. "
            'For each paper (by idx), respond with JSON only: '
            '{"classifications":[{"idx":int,"label":"relevant|partially relevant|not relevant",'
            '"exact_match_hypothesis":bool}]} '
            "exact_match_hypothesis is true only if the paper appears to test the same core claim. "
            "Be conservative on exact_match_hypothesis."
        ),
        messages=[{"role": "user", "content": user}],
    )
    text = ""
    for block in msg.content:
        if block.type == "text":
            text += block.text
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    out: list[dict[str, Any]] = []
    for row in parsed.get("classifications") or []:
        idx = row.get("idx")
        if not isinstance(idx, int) or idx < 0 or idx >= len(papers):
            continue
        label = row.get("label") or "not relevant"
        if label not in ("relevant", "partially relevant", "not relevant"):
            label = "not relevant"
        out.append(
            {
                "idx": idx,
                "label": label,
                "exact_match_hypothesis": bool(row.get("exact_match_hypothesis")),
            }
        )
    return out


def _novelty_badge(
    classifications: list[dict[str, Any]],
    papers: list[dict[str, Any]],
) -> str:
    by_idx = {c["idx"]: c for c in classifications}
    has_exact = any(c.get("exact_match_hypothesis") for c in classifications)
    has_rel = any(by_idx.get(i, {}).get("label") == "relevant" for i in range(len(papers)))
    has_partial = any(by_idx.get(i, {}).get("label") == "partially relevant" for i in range(len(papers)))

    if has_exact:
        return "Exact match"
    if has_rel or has_partial:
        return "Similar work"
    return "Not found"


def _build_references(
    papers: list[dict[str, Any]],
    classifications: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    order = ("relevant", "partially relevant", "not relevant")
    rank = {lab: i for i, lab in enumerate(order)}
    cls_map = {c["idx"]: c for c in classifications}

    def sort_key(i: int) -> tuple[int, int]:
        c = cls_map.get(i, {})
        lab = c.get("label", "not relevant")
        return (rank.get(lab, 99), -int(papers[i].get("citationCount") or 0))

    indices = sorted(range(len(papers)), key=sort_key)
    refs: list[dict[str, Any]] = []
    for i in indices:
        c = cls_map.get(i, {})
        if c.get("label") not in ("relevant", "partially relevant"):
            continue
        p = papers[i]
        doi = (p.get("externalIds") or {}).get("doi") or ""
        note = "Classified as relevant to the hypothesis."
        if c.get("label") == "partially relevant":
            note = "Partially relevant background or methods overlap."
        refs.append(
            {
                "title": p.get("title") or "Untitled",
                "authors": _authors_str(p.get("authors")),
                "year": int(p.get("year") or 0) or 2000,
                "doi": doi,
                "relevance_note": note,
            }
        )
        if len(refs) >= 3:
            break
    return refs[:3]


async def run_qc_pipeline(hypothesis: str) -> dict[str, Any]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    query = _extract_keywords(hypothesis)
    papers = await search_semantic_scholar(query, limit=10)
    client = AsyncAnthropic(api_key=api_key)
    classifications = await classify_papers_with_haiku(client, hypothesis, papers)
    badge = _novelty_badge(classifications, papers)
    references = _build_references(papers, classifications)
    return {"novelty_badge": badge, "references": references}
