"""Неперсонализированные бейзлайны — нижняя граница в таблице бенчмарка."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from recsys.data.schema import DAY, ITEM, TS, USER


class PopularityBaseline:
    """Рекомендует глобально самые популярные товары (опционально в недавнем окне).

    ``fit`` видит только события с ``ts < as_of``, поэтому не может утечь будущая популярность.
    С ``exclude_seen`` товары, с которыми пользователь уже взаимодействовал, пропускаются.
    """

    def __init__(self, window_days: int | None = None, exclude_seen: bool = False) -> None:
        self.window_days = window_days
        self.exclude_seen = exclude_seen
        self.ranked_items_: np.ndarray | None = None
        self._seen: dict[int, set[int]] = {}

    def fit(self, interactions: pd.DataFrame, as_of: int) -> PopularityBaseline:
        hist = interactions[interactions[TS] < as_of]
        recent = hist
        if self.window_days is not None:
            recent = hist[hist[TS] >= as_of - self.window_days * DAY]
        counts = recent.groupby(ITEM).size().rename("n").reset_index()
        # Детерминированный tie-break по item_id.
        counts = counts.sort_values(["n", ITEM], ascending=[False, True])
        self.ranked_items_ = counts[ITEM].to_numpy()
        if self.exclude_seen:
            self._seen = {int(u): set(g.tolist()) for u, g in hist.groupby(USER)[ITEM]}
        return self

    def recommend(self, user_ids: Iterable[int], k: int) -> dict[int, np.ndarray]:
        if self.ranked_items_ is None:
            raise RuntimeError("call fit() first")
        ranked = self.ranked_items_
        out: dict[int, np.ndarray] = {}
        for u in user_ids:
            if self.exclude_seen and (seen := self._seen.get(int(u))):
                mask = ~np.isin(ranked, list(seen))
                out[int(u)] = ranked[mask][:k]
            else:
                out[int(u)] = ranked[:k]
        return out
