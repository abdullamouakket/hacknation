"""Strict Pydantic models for CRO-ready experiment plan output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ProtocolStep(BaseModel):
    step_number: int = Field(ge=1)
    action: str
    duration: str
    notes: str = ""


class PlanMaterial(BaseModel):
    name: str
    catalog_id: str
    catalog_number: str
    supplier: str
    quantity: str
    unit: str
    estimated_cost_usd: float = Field(ge=0)


class BudgetLine(BaseModel):
    category: str
    item: str
    cost_usd: float = Field(ge=0)


class PlanBudget(BaseModel):
    line_items: list[BudgetLine] = Field(default_factory=list)
    total_usd: float = Field(ge=0)


class TimelinePhase(BaseModel):
    phase: str
    duration: str
    description: str


class ValidationCriterion(BaseModel):
    metric: str
    method: str
    success_threshold: str


NoveltyBadge = Literal["Not found", "Similar work", "Exact match"]


class PlanReference(BaseModel):
    title: str
    authors: str
    year: int = Field(ge=1900, le=2100)
    doi: str = ""
    relevance_note: str = ""


class ExperimentPlan(BaseModel):
    protocol: list[ProtocolStep]
    materials: list[PlanMaterial]
    budget: PlanBudget
    timeline: list[TimelinePhase]
    validation: list[ValidationCriterion]
    novelty_badge: NoveltyBadge
    references: list[PlanReference] = Field(default_factory=list)

    @field_validator("references")
    @classmethod
    def max_three_refs(cls, v: list[PlanReference]) -> list[PlanReference]:
        return v[:3]
