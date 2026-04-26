"""BioForge API — FastAPI entrypoint."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes.feedback import router as feedback_router
from routes.plan import router as plan_router
from routes.qc import router as qc_router

# Load .env from backend directory regardless of cwd
_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(_env_path)

app = FastAPI(title="BioForge API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(qc_router, prefix="/qc", tags=["qc"])
app.include_router(plan_router, prefix="/plan", tags=["plan"])
app.include_router(feedback_router, prefix="/feedback", tags=["feedback"])


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
