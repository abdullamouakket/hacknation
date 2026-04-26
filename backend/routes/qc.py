"""Literature QC: Semantic Scholar + Haiku, with sample hypothesis cache."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.literature import run_qc_pipeline

router = APIRouter()
BACKEND_ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = BACKEND_ROOT / "data" / "cached_qc.json"


class QCHypothesisRequest(BaseModel):
    hypothesis: str = Field(min_length=3, max_length=8000)


def _load_cache() -> dict[str, dict]:
    if not CACHE_PATH.exists():
        return {}
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


@router.post("/")
async def qc_hypothesis(body: QCHypothesisRequest) -> dict:
    key = body.hypothesis.strip()
    cache = _load_cache()
    if key in cache:
        return cache[key]
    try:
        return await run_qc_pipeline(key)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=502, detail=f"QC pipeline failed: {e!s}") from e
