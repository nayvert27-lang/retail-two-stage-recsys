"""Приложение FastAPI: ``uvicorn recsys.serving.app:app`` (путь к конфигу — ``RECSYS_CONFIG``)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from recsys.config import load_config
from recsys.serving.service import RecommenderService


class Item(BaseModel):
    item_id: int
    score: float
    category_id: int
    semantic_id: list[int] | None = None


class RecommendResponse(BaseModel):
    user_id: int
    strategy: str
    latency_ms: float
    items: list[Item]


class Health(BaseModel):
    status: str
    reranker_backend: str
    n_users: int
    n_items: int
    as_of: int


def create_app(config_path: str | None = None) -> FastAPI:
    path = config_path or os.environ.get("RECSYS_CONFIG", "configs/default.yaml")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = RecommenderService(load_config(path))
        yield

    app = FastAPI(title="Two-stage retail recommender", version="0.1.0", lifespan=lifespan)

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        s: RecommenderService = request.app.state.service
        return Health(
            status="ok",
            reranker_backend=s.backend,
            n_users=s.n_users,
            n_items=s.n_items,
            as_of=s.as_of,
        )

    @app.get("/recommend", response_model=RecommendResponse)
    def recommend(
        request: Request,
        user_id: int = Query(..., ge=0),
        k: int = Query(10, ge=1, le=100),
    ) -> RecommendResponse:
        s: RecommenderService = request.app.state.service
        if k > s.n_candidates:
            raise HTTPException(422, f"k must be <= n_candidates ({s.n_candidates})")
        strategy, recs, ms = s.recommend(user_id, k)
        return RecommendResponse(
            user_id=user_id,
            strategy=strategy,
            latency_ms=round(ms, 2),
            items=[Item(**r.__dict__) for r in recs],
        )

    return app


app = create_app()
