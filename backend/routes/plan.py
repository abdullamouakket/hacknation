"""Experiment plan generation with NDJSON section streaming."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from services.plan_generator import build_validated_plan, stream_plan_sections

router = APIRouter()


class PlanRequest(BaseModel):
    hypothesis: str = Field(min_length=3, max_length=8000)
    qc_result: dict = Field(default_factory=dict)


@router.post("/")
async def generate_plan(
    body: PlanRequest,
    stream: bool = Query(
        True,
        description="If true, returns application/x-ndjson with one JSON object per line per section, "
        "ending with section _final containing the full validated plan.",
    ),
):
    qc = body.qc_result or {}
    if "novelty_badge" not in qc:
        raise HTTPException(
            status_code=400,
            detail="qc_result must include novelty_badge (run /qc first or pass through client).",
        )
    try:
        if stream:
            return StreamingResponse(
                stream_plan_sections(body.hypothesis.strip(), qc),
                media_type="application/x-ndjson",
            )
        plan = await build_validated_plan(body.hypothesis.strip(), qc)
        return JSONResponse(plan)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=502, detail=f"Plan generation failed: {e!s}") from e
