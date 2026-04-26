"""Append-only feedback store for few-shot correction retrieval on /plan."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter()
BACKEND_ROOT = Path(__file__).resolve().parents[1]
STORE_PATH = BACKEND_ROOT / "data" / "feedback_store.json"


class FeedbackRequest(BaseModel):
    hypothesis_type: str = Field(min_length=1, max_length=2000)
    section: str = Field(min_length=1, max_length=200)
    original: str = Field(min_length=0, max_length=8000)
    correction: str = Field(min_length=1, max_length=8000)


def _load_store() -> list[dict]:
    if not STORE_PATH.exists():
        return []
    try:
        data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


@router.post("/")
async def submit_feedback(body: FeedbackRequest) -> dict:
    rows = _load_store()
    row = {
        "hypothesis_type": body.hypothesis_type.strip(),
        "section": body.section.strip(),
        "original": body.original,
        "correction": body.correction.strip(),
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }
    rows.append(row)
    STORE_PATH.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return {"status": "stored", "count": len(rows)}
