"""Общий контракт данных для синтетического генератора и загрузчика RetailRocket.

interactions: одна строка на событие
    user_id      int32   плотные id 0..n_users-1
    item_id      int32   плотные id 0..n_items-1
    ts           int64   unix-секунды (UTC)
    event_type   str     одно из ``view`` / ``cart`` / ``purchase``

items: одна строка на товар каталога (item_id уникален)
    item_id            int32
    category_id        int32   плотные id 0..n_categories-1
    parent_category_id int32
    price              float32
"""

from __future__ import annotations

import pandas as pd

USER, ITEM, TS, EVENT = "user_id", "item_id", "ts", "event_type"
CATEGORY, PARENT, PRICE = "category_id", "parent_category_id", "price"

INTERACTION_COLUMNS = [USER, ITEM, TS, EVENT]
ITEM_COLUMNS = [ITEM, CATEGORY, PARENT, PRICE]

DAY = 86_400  # секунды


def validate_interactions(df: pd.DataFrame) -> None:
    missing = set(INTERACTION_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"interactions missing columns: {sorted(missing)}")
    if df[INTERACTION_COLUMNS].isna().any().any():
        raise ValueError("interactions contain nulls")


def validate_items(items: pd.DataFrame, interactions: pd.DataFrame | None = None) -> None:
    missing = set(ITEM_COLUMNS) - set(items.columns)
    if missing:
        raise ValueError(f"items missing columns: {sorted(missing)}")
    if items[ITEM].duplicated().any():
        raise ValueError("items.item_id must be unique")
    if interactions is not None and not interactions[ITEM].isin(items[ITEM]).all():
        raise ValueError("interactions reference items missing from the catalog")
