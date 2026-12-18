"""Онлайн-сервис рекомендаций: retrieve -> rerank, с fallback на популярность.

Сервис работает со *снимком*: история и признаки фиксируются на
``as_of = последнее событие + 1`` при старте (признаки обновляются батчем — обычная схема для
GBDT-reranker). На каждый запрос выполняются только user tower Two-Tower, один HNSW-запрос и
предсказание GBDT по <= ``n_candidates`` строкам.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.artifacts import load_stage1, models_dir
from recsys.config import Config
from recsys.data.loaders import load_dataset
from recsys.data.schema import CATEGORY, ITEM, TS, USER
from recsys.eval.baselines import PopularityBaseline
from recsys.models.reranker import FeatureStore, Reranker
from recsys.retrieval.candidates import generate_candidates

STRATEGIES = ("reranker", "retrieval", "popularity_cold_start")


@dataclass
class Recommendation:
    item_id: int
    score: float
    category_id: int
    semantic_id: list[int] | None


class RecommenderService:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        interactions, self.items = load_dataset(cfg)
        self.as_of = int(interactions[TS].max()) + 1
        self.stage1 = load_stage1(cfg, need_semantic_ids=True)
        self.n_candidates = cfg.reranker.n_candidates

        self.reranker: Reranker | None = None
        self.store: FeatureStore | None = None
        for use_sid in (True, False):
            path = models_dir(cfg) / ("reranker_sid" if use_sid else "reranker_nosid")
            if path.with_suffix(".json").exists():
                self.reranker = Reranker.load(path, cfg.reranker)
                sid = self.stage1.semantic_ids if use_sid else None
                self.store = FeatureStore(interactions, self.items, self.as_of, cfg.features, sid)
                break

        # история по пользователям для быстрой генерации кандидатов для одного пользователя
        self._history = {int(u): g for u, g in interactions.groupby(USER)}
        self._pop = PopularityBaseline(exclude_seen=cfg.split.exclude_seen).fit(
            interactions, self.as_of
        )
        self._category = self.items.set_index(ITEM)[CATEGORY]
        sid_df = self.stage1.semantic_ids
        self._sid = (
            sid_df.set_index(ITEM)[[c for c in sid_df.columns if c.startswith("c")]]
            if sid_df is not None
            else None
        )
        self.n_users, self.n_items = len(self._history), len(self.items)

    @property
    def backend(self) -> str:
        return self.reranker.cfg.backend if self.reranker else "none"

    def _decorate(self, ids: np.ndarray, scores: np.ndarray) -> list[Recommendation]:
        out = []
        for item, score in zip(ids.tolist(), scores.tolist(), strict=True):
            sid = self._sid.loc[item].astype(int).tolist() if self._sid is not None else None
            out.append(Recommendation(int(item), float(score), int(self._category[item]), sid))
        return out

    def recommend(self, user_id: int, k: int = 10) -> tuple[str, list[Recommendation], float]:
        """Возвращает ``(strategy, recommendations, latency_ms)``."""
        t0 = time.perf_counter()
        hist = self._history.get(user_id)
        if hist is None:
            ids = self._pop.recommend([user_id], k)[user_id]
            recs = self._decorate(ids, np.linspace(1.0, 0.0, num=len(ids), endpoint=False))
            return "popularity_cold_start", recs, (time.perf_counter() - t0) * 1e3

        cands = generate_candidates(
            self.stage1.model,
            self.stage1.index,
            self.items,
            hist,
            np.array([user_id]),
            self.as_of,
            self.n_candidates,
            exclude_seen=self.cfg.split.exclude_seen,
        )
        if self.reranker is None or self.store is None or cands.empty:
            top = cands.head(k)
            recs = self._decorate(top["item_id"].to_numpy(), top["score"].to_numpy())
            return "retrieval", recs, (time.perf_counter() - t0) * 1e3

        feats = self.store.build(cands.assign(rank=cands["rank"]))
        feats["_s"] = self.reranker.predict(feats)
        top = feats.sort_values(["_s", "ret_rank"], ascending=[False, True]).head(k)
        recs = self._decorate(top[ITEM].to_numpy(), top["_s"].to_numpy())
        return "reranker", recs, (time.perf_counter() - t0) * 1e3


def to_frame(recs: list[Recommendation]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in recs])
