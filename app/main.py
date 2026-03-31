from __future__ import annotations

from fastapi import FastAPI

from app.routers.ranking import router as ranking_router


app = FastAPI(title="Generic CSV MCDM Ranking API", version="1.0.0")
app.include_router(ranking_router)
