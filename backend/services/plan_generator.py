"""Claude Sonnet plan generation with catalog grounding and schema validation."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
from anthropic import AsyncAnthropic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from schemas.plan_schema import ExperimentPlan
from services.catalog_matcher import ground_hypothesis_to_catalog, load_catalog, strip_materials_to_catalog

BACKEND_ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_PATH = BACKEND_ROOT / "data" / "feedback_store.json"


def _sonnet_model() -> str:
    return os.getenv("ANTHROPIC_MODEL_SONNET", "claude-3-5-sonnet-20241022")


def _load_feedback_rows() -> list[dict[str, Any]]:
    if not FEEDBACK_PATH.exists():
        return []
    try:
        data = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def _top_feedback_for_hypothesis(hypothesis: str, k: int = 3) -> list[dict[str, Any]]:
    rows = _load_feedback_rows()
    if not rows:
        return []
    texts: list[str] = []
    for r in rows:
        ht = str(r.get("hypothesis_type", ""))
        sec = str(r.get("section", ""))
        corr = str(r.get("correction", ""))
        texts.append(f"{ht} {sec} {corr}")
    vec = TfidfVectorizer(max_features=2048, ngram_range=(1, 2))
    X = vec.fit_transform(texts + [hypothesis])
    sim = cosine_similarity(X[-1], X[:-1]).flatten()
    idx = np.argsort(-sim)
    out: list[dict[str, Any]] = []
    for i in idx:
        if sim[int(i)] < 0.08:
            break
        out.append(rows[int(i)])
        if len(out) >= k:
            break
    return out


FEW_SHOT_A_USER = (
    "Hypothesis: Treating A549 cells with 10 µM cisplatin for 24 h increases cleaved caspase-3 "
    "detectable by western blot.\n"
    "Grounded catalog subset (use only these catalog_id values for materials): "
    '[{"id":"CAT-028","name":"NuPAGE gel"},{"id":"CAT-030","name":"West Pico ECL"},'
    '{"id":"CAT-119","name":"anti-actin"}]'
)

FEW_SHOT_A_ASSISTANT = json.dumps(
    {
        "protocol": [
            {
                "step_number": 1,
                "action": "Seed A549 cells and culture to 70% confluence.",
                "duration": "48 h",
                "notes": "DMEM + 10% FBS, 37°C, 5% CO2.",
            },
            {
                "step_number": 2,
                "action": "Treat with cisplatin or vehicle control.",
                "duration": "24 h",
                "notes": "10 µM working concentration in fresh media.",
            },
            {
                "step_number": 3,
                "action": "Lyse cells, quantify protein, run SDS-PAGE, transfer, probe for cleaved caspase-3 and loading control.",
                "duration": "2 d",
                "notes": "Include positive apoptosis control if available.",
            },
        ],
        "materials": [
            {
                "name": "NuPAGE 4-12% Bis-Tris Protein Gels, 1.0 mm",
                "catalog_id": "CAT-028",
                "catalog_number": "NP0321BOX",
                "supplier": "Thermo Fisher Scientific",
                "quantity": "1",
                "unit": "box",
                "estimated_cost_usd": 185.0,
            },
            {
                "name": "SuperSignal West Pico PLUS Chemiluminescent Substrate",
                "catalog_id": "CAT-030",
                "catalog_number": "34580",
                "supplier": "Thermo Fisher Scientific",
                "quantity": "1",
                "unit": "kit",
                "estimated_cost_usd": 285.0,
            },
            {
                "name": "Anti-beta Actin antibody [AC-15]",
                "catalog_id": "CAT-119",
                "catalog_number": "A5441",
                "supplier": "Sigma-Aldrich",
                "quantity": "1",
                "unit": "vial",
                "estimated_cost_usd": 185.0,
            },
        ],
        "budget": {
            "line_items": [
                {"category": "consumables", "item": "Gels and western reagents", "cost_usd": 470.0},
                {"category": "reagents", "item": "Antibodies", "cost_usd": 185.0},
            ],
            "total_usd": 655.0,
        },
        "timeline": [
            {"phase": "Culture + treatment", "duration": "3 d", "description": "Expand cells and apply drug."},
            {"phase": "Western blot", "duration": "2 d", "description": "Electrophoresis, transfer, immunoblotting, imaging."},
        ],
        "validation": [
            {
                "metric": "Cleaved caspase-3 / total protein",
                "method": "Western blot densitometry",
                "success_threshold": "≥2-fold increase vs vehicle (p<0.05).",
            },
            {
                "metric": "Loading control stability",
                "method": "Beta-actin band intensity",
                "success_threshold": "No >20% drift across lanes.",
            },
        ],
    }
)

FEW_SHOT_B_USER = (
    "Hypothesis: LPS stimulation of THP-1 derived macrophages increases secreted IL-6 measured by ELISA.\n"
    "Grounded catalog subset: "
    '[{"id":"CAT-041","name":"Human IL-6 ELISA"},{"id":"CAT-011","name":"PBS"},'
    '{"id":"CAT-050","name":"15 mL conical tubes"}]'
)

FEW_SHOT_B_ASSISTANT = json.dumps(
    {
        "protocol": [
            {
                "step_number": 1,
                "action": "Differentiate THP-1 cells to macrophage-like cells.",
                "duration": "48 h",
                "notes": "PMA protocol per lab SOP.",
            },
            {
                "step_number": 2,
                "action": "Rest overnight, then stimulate with LPS vs control.",
                "duration": "24 h",
                "notes": "Collect supernatants on ice.",
            },
            {
                "step_number": 3,
                "action": "Run human IL-6 ELISA on clarified supernatants.",
                "duration": "1 d",
                "notes": "Run standards and duplicates.",
            },
        ],
        "materials": [
            {
                "name": "Human IL-6 Uncoated ELISA Kit",
                "catalog_id": "CAT-041",
                "catalog_number": "88-7066-88",
                "supplier": "Thermo Fisher Scientific",
                "quantity": "1",
                "unit": "kit",
                "estimated_cost_usd": 385.0,
            },
            {
                "name": "Phosphate Buffered Saline (1X), pH 7.4",
                "catalog_id": "CAT-011",
                "catalog_number": "10010023",
                "supplier": "Thermo Fisher Scientific",
                "quantity": "2",
                "unit": "500 mL",
                "estimated_cost_usd": 24.0,
            },
            {
                "name": "15 mL Conical Centrifuge Tubes, sterile",
                "catalog_id": "CAT-050",
                "catalog_number": "339650",
                "supplier": "Thermo Fisher Scientific",
                "quantity": "1",
                "unit": "case",
                "estimated_cost_usd": 185.0,
            },
        ],
        "budget": {
            "line_items": [
                {"category": "kits", "item": "IL-6 ELISA", "cost_usd": 385.0},
                {"category": "consumables", "item": "Tubes and PBS", "cost_usd": 209.0},
            ],
            "total_usd": 594.0,
        },
        "timeline": [
            {"phase": "Differentiation", "duration": "2 d", "description": "THP-1 to adherent macrophages."},
            {"phase": "Stimulation + ELISA", "duration": "2 d", "description": "LPS treatment and cytokine quantification."},
        ],
        "validation": [
            {
                "metric": "IL-6 concentration",
                "method": "ELISA (pg/mL)",
                "success_threshold": "LPS > control by ≥3-fold with low replicate CV.",
            }
        ],
    }
)


def _system_prompt(grounded_catalog: list[dict[str, Any]], feedback_rows: list[dict[str, Any]]) -> str:
    allowed = [
        {
            "id": x["id"],
            "name": x["name"],
            "supplier": x["supplier"],
            "catalog_number": x["catalog_number"],
            "unit": x["unit"],
            "price_usd": x["price_usd"],
            "category": x["category"],
        }
        for x in grounded_catalog
    ]
    fb = ""
    if feedback_rows:
        fb = "\n\nSimilar user corrections (prefer aligned wording):\n" + json.dumps(feedback_rows, indent=2)

    return (
        "You are BioForge, generating a CRO-ready experiment plan as STRICT JSON only.\n"
        "Rules:\n"
        "- Output a single JSON object with keys: protocol, materials, budget, timeline, validation.\n"
        "- Do NOT include novelty_badge or references (the server merges QC outputs).\n"
        "- protocol: array of {step_number, action, duration, notes}.\n"
        "- materials: each item MUST use catalog_id copied EXACTLY from the grounded catalog list below. "
        "Use the matching catalog_number and supplier from that catalog row. quantity is a human string.\n"
        "- budget: {line_items:[{category,item,cost_usd}], total_usd} where total_usd equals the sum of line_items.\n"
        "- timeline and validation arrays must be non-empty and realistic.\n"
        "- Never invent catalog numbers or ids outside the grounded list.\n\n"
        "Grounded catalog (only source for materials):\n"
        + json.dumps(allowed, indent=2)
        + fb
        + "\n\nFew-shot example 1 (format only; do not reuse items unless applicable):\nUser:\n"
        + FEW_SHOT_A_USER
        + "\nAssistant JSON:\n"
        + FEW_SHOT_A_ASSISTANT
        + "\n\nFew-shot example 2:\nUser:\n"
        + FEW_SHOT_B_USER
        + "\nAssistant JSON:\n"
        + FEW_SHOT_B_ASSISTANT
    )


def _parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _reconcile_budget(budget: dict[str, Any]) -> dict[str, Any]:
    items = budget.get("line_items") or []
    total = sum(float(x.get("cost_usd") or 0) for x in items)
    budget = dict(budget)
    budget["total_usd"] = round(total, 2)
    return budget


async def _call_sonnet(system: str, user: str) -> dict[str, Any]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    client = AsyncAnthropic(api_key=api_key)
    msg = await client.messages.create(
        model=_sonnet_model(),
        max_tokens=8000,
        temperature=0.2,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    text = ""
    for block in msg.content:
        if block.type == "text":
            text += block.text
    return _parse_json_object(text)


async def build_validated_plan(hypothesis: str, qc_result: dict[str, Any]) -> dict[str, Any]:
    catalog, _ = load_catalog()
    grounded = await ground_hypothesis_to_catalog(hypothesis)
    if not grounded:
        grounded = catalog[:25]

    feedback = _top_feedback_for_hypothesis(hypothesis, k=3)
    system = _system_prompt(grounded, feedback)
    user = json.dumps(
        {
            "hypothesis": hypothesis,
            "qc_novelty_badge": qc_result.get("novelty_badge"),
            "qc_references": qc_result.get("references", []),
        },
        ensure_ascii=False,
    )

    try:
        raw = await _call_sonnet(system, user)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model returned invalid JSON: {e}") from e
    raw["materials"] = strip_materials_to_catalog(raw.get("materials") or [])
    if "budget" in raw and isinstance(raw["budget"], dict):
        raw["budget"] = _reconcile_budget(raw["budget"])

    raw["novelty_badge"] = qc_result.get("novelty_badge", "Not found")
    raw["references"] = (qc_result.get("references") or [])[:3]

    plan = ExperimentPlan.model_validate(raw)
    return plan.model_dump()


async def stream_plan_sections(hypothesis: str, qc_result: dict[str, Any]) -> AsyncIterator[bytes]:
    """Yield NDJSON lines: protocol, materials, budget, timeline, validation, then _final full plan."""
    plan_dict = await build_validated_plan(hypothesis, qc_result)
    order = ["protocol", "materials", "budget", "timeline", "validation"]
    for key in order:
        line = json.dumps({"section": key, "payload": plan_dict[key]}, ensure_ascii=False) + "\n"
        yield line.encode("utf-8")
    final = json.dumps({"section": "_final", "payload": plan_dict}, ensure_ascii=False) + "\n"
    yield final.encode("utf-8")
