"""Ground hypotheses to catalog items via intent extraction + TF-IDF matching."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from anthropic import AsyncAnthropic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BACKEND_ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = BACKEND_ROOT / "data" / "catalog.json"


@lru_cache(maxsize=1)
def load_catalog() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    by_id = {str(item["id"]): item for item in raw}
    return raw, by_id


def _haiku_model() -> str:
    return os.getenv("ANTHROPIC_MODEL_HAIKU", "claude-3-5-haiku-20241022")


def _catalog_doc(item: dict[str, Any]) -> str:
    tags = " ".join(item.get("tags") or [])
    return f"{item.get('name','')} {tags} {item.get('category','')} {item.get('supplier','')}"


async def extract_reagent_intents(hypothesis: str, client: AsyncAnthropic) -> list[str]:
    msg = await client.messages.create(
        model=_haiku_model(),
        max_tokens=400,
        temperature=0,
        system=(
            "Extract concrete lab reagents, kits, enzymes, antibodies, buffers, plastics, "
            "and major equipment implied by the hypothesis for an experiment plan. "
            'Return JSON only: {"intents":["..."]} with 8-20 short strings, no prose.'
        ),
        messages=[{"role": "user", "content": hypothesis}],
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
        data = json.loads(text)
    except json.JSONDecodeError:
        return [hypothesis]
    intents = data.get("intents") or []
    out = [str(x).strip() for x in intents if str(x).strip()]
    return out or [hypothesis]


def _tfidf_top_matches(
    catalog: list[dict[str, Any]],
    queries: list[str],
    top_k: int = 22,
) -> list[dict[str, Any]]:
    docs = [_catalog_doc(c) for c in catalog]
    vec = TfidfVectorizer(max_features=4096, ngram_range=(1, 2))
    mat = vec.fit_transform(docs)
    scores = np.zeros(len(catalog))
    for q in queries:
        qv = vec.transform([q])
        sim = cosine_similarity(qv, mat).flatten()
        scores = np.maximum(scores, sim)
    order = np.argsort(-scores)
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx in order:
        i = int(idx)
        if scores[i] <= 0:
            break
        cid = str(catalog[i]["id"])
        if cid in seen:
            continue
        seen.add(cid)
        picked.append(catalog[i])
        if len(picked) >= top_k:
            break
    return picked


async def ground_hypothesis_to_catalog(hypothesis: str) -> list[dict[str, Any]]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    catalog, _ = load_catalog()
    if not api_key:
        return _tfidf_top_matches(catalog, [hypothesis], top_k=22)

    client = AsyncAnthropic(api_key=api_key)
    intents = await extract_reagent_intents(hypothesis, client)
    queries = list({hypothesis, *intents})
    return _tfidf_top_matches(catalog, queries, top_k=22)


def strip_materials_to_catalog(
    materials: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    _, by_id = load_catalog()
    kept: list[dict[str, Any]] = []
    for m in materials:
        cid = str(m.get("catalog_id") or "")
        if cid in by_id:
            kept.append(m)
    return kept
