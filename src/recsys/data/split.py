"""Строгое разбиение train / val / test по глобальному таймстемпу (никогда не случайное).

    |------------- train -------------|---- val ----|---- test ----|
    ts < val_start                    val_start <= ts < test_start <= ts

Каждое событие попадает в сплит только по своему таймстемпу, поэтому порядок строк не важен,
а будущее событие не может оказаться в более раннем сплите. Признаки сплита дополнительно
должны считаться *на момент* его начала (см. ``recsys.data.features``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.data.schema import DAY, EVENT, ITEM, TS, USER, validate_interactions


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_start: int  # первая секунда val-окна (== конец train, не включительно)
    test_start: int  # первая секунда test-окна (== конец val, не включительно)
    end: int  # конец test-окна, не включительно

    def assert_no_leakage(self) -> None:
        """Бросает ``AssertionError``, если сплиты пересекаются или нарушен временной порядок."""
        if len(self.train) and self.train[TS].max() >= self.val_start:
            raise AssertionError("train contains events at/after val_start")
        if len(self.val):
            if self.val[TS].min() < self.val_start:
                raise AssertionError("val contains events before val_start")
            if self.val[TS].max() >= self.test_start:
                raise AssertionError("val contains events at/after test_start")
        if len(self.test) and self.test[TS].min() < self.test_start:
            raise AssertionError("test contains events before test_start")
        if not self.val_start < self.test_start < self.end:
            raise AssertionError("split boundaries are not strictly increasing")

    def summary(self) -> dict[str, int]:
        return {
            "train_events": len(self.train),
            "val_events": len(self.val),
            "test_events": len(self.test),
            "train_users": self.train[USER].nunique(),
            "val_users": self.val[USER].nunique(),
            "test_users": self.test[USER].nunique(),
            "val_start": self.val_start,
            "test_start": self.test_start,
        }


def temporal_split(interactions: pd.DataFrame, val_days: int, test_days: int) -> TemporalSplit:
    """Разбиение по времени: последние ``test_days`` — test, ``val_days`` перед ними — val."""
    validate_interactions(interactions)
    if val_days <= 0 or test_days <= 0:
        raise ValueError("val_days and test_days must be positive")

    end = int(interactions[TS].max()) + 1
    test_start = end - test_days * DAY
    val_start = test_start - val_days * DAY

    ts = interactions[TS]
    train = interactions[ts < val_start]
    val = interactions[(ts >= val_start) & (ts < test_start)]
    test = interactions[ts >= test_start]
    if train.empty or val.empty or test.empty:
        raise ValueError(
            f"Empty split (train={len(train)}, val={len(val)}, test={len(test)}): "
            "data span is too short for the requested val_days/test_days"
        )
    split = TemporalSplit(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
        val_start=val_start,
        test_start=test_start,
        end=end,
    )
    split.assert_no_leakage()
    return split


def ground_truth(
    window: pd.DataFrame,
    positive_events: tuple[str, ...] | list[str],
    exclude_seen: pd.DataFrame | None = None,
) -> dict[int, np.ndarray]:
    """Релевантные товары по пользователям в ``window`` (датафрейм val или test).

    ``exclude_seen``: более ранняя история; товары, с которыми пользователь там уже
    взаимодействовал,
    удаляются, чтобы оценка измеряла *новые* открытия (пользователи, у которых не осталось новых
    товаров, удаляются).
    """
    pos = window[window[EVENT].isin(list(positive_events))][[USER, ITEM]].drop_duplicates()
    if exclude_seen is not None:
        seen = exclude_seen[[USER, ITEM]].drop_duplicates().assign(_seen=True)
        pos = pos.merge(seen, on=[USER, ITEM], how="left")
        pos = pos[pos["_seen"].isna()][[USER, ITEM]]
    return {int(u): g[ITEM].to_numpy() for u, g in pos.groupby(USER)}
