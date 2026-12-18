"""Feature engineering «на момент времени» (point-in-time).

Каждый билдер принимает ``as_of`` (unix-секунды) и использует **только события с ts < as_of**.
Это контракт против утечек: признаки для val-окна строятся с ``as_of=split.val_start``,
для test-окна — с ``as_of=split.test_start``. Передача полного лога или только train-лога даёт
одинаковые признаки (проверено тестами).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.config import FeatureConfig
from recsys.data.schema import CATEGORY, DAY, EVENT, ITEM, PARENT, PRICE, TS, USER


def _history(interactions: pd.DataFrame, items: pd.DataFrame, as_of: int) -> pd.DataFrame:
    """События строго до ``as_of``, обогащённые категорией товара."""
    hist = interactions[interactions[TS] < as_of]
    cat = items.set_index(ITEM)[CATEGORY]
    hist = hist.assign(**{CATEGORY: hist[ITEM].map(cat)})
    if hist[CATEGORY].isna().any():
        raise ValueError("interactions reference items missing from the catalog")
    return hist.astype({CATEGORY: "int32"})


def build_user_category_affinity(
    interactions: pd.DataFrame, items: pd.DataFrame, as_of: int, cfg: FeatureConfig
) -> pd.DataFrame:
    """Доля категории у пользователя с экспоненциальным затуханием по времени и весами событий.

    Возвращает long-формат ``[user_id, category_id, affinity]``; affinity суммируются в 1 по
    пользователю.
    """
    hist = _history(interactions, items, as_of)
    age_days = (as_of - hist[TS]) / DAY
    decay = 0.5 ** (age_days / cfg.half_life_days)
    weight = hist[EVENT].map(cfg.event_weights).astype(float) * decay
    aff = (
        hist.assign(_w=weight)
        .groupby([USER, CATEGORY], as_index=False)["_w"]
        .sum()
        .rename(columns={"_w": "affinity"})
    )
    aff["affinity"] /= aff.groupby(USER)["affinity"].transform("sum")
    return aff


def build_user_features(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    as_of: int,
    cfg: FeatureConfig,
    user_ids: np.ndarray | None = None,
) -> pd.DataFrame:
    """Поведенческие признаки пользователей с индексом ``user_id``.

    recency / tenure / frequency (всего, по окнам, по типам событий) / разнообразие /
    category affinity (топ-категория, её доля, энтропия).
    Пользователи без истории отсутствуют, если не передан ``user_ids``; тогда они добавляются
    через reindex: счётчики = 0, ``u_top_cat`` = -1, остальное NaN.
    """
    hist = _history(interactions, items, as_of)
    g = hist.groupby(USER)
    feats = pd.DataFrame(
        {
            "u_n_events": g.size(),
            "u_n_unique_items": g[ITEM].nunique(),
            "u_n_unique_cats": g[CATEGORY].nunique(),
            "u_recency_days": (as_of - g[TS].max()) / DAY,
            "u_tenure_days": (as_of - g[TS].min()) / DAY,
        }
    )
    for ev in cfg.event_weights:
        feats[f"u_n_{ev}"] = hist[hist[EVENT] == ev].groupby(USER).size()
    for w in cfg.windows_days:
        recent = hist[hist[TS] >= as_of - w * DAY]
        feats[f"u_n_events_{w}d"] = recent.groupby(USER).size()

    aff = build_user_category_affinity(interactions, items, as_of, cfg)
    ordered = aff.sort_values([USER, "affinity", CATEGORY], ascending=[True, False, True])
    top = ordered.drop_duplicates(USER).set_index(USER)
    feats["u_top_cat"] = top[CATEGORY]
    feats["u_top_cat_share"] = top["affinity"]
    plogp = aff["affinity"] * np.log(aff["affinity"])
    feats["u_cat_entropy"] = -plogp.groupby(aff[USER]).sum()

    if user_ids is not None:
        feats = feats.reindex(pd.Index(np.asarray(user_ids), name=USER))
    count_cols = [c for c in feats.columns if c.startswith("u_n_")]
    feats[count_cols] = feats[count_cols].fillna(0).astype("int32")
    feats["u_top_cat"] = feats["u_top_cat"].fillna(-1).astype("int32")
    feats.index.name = USER
    return feats


def build_item_features(
    interactions: pd.DataFrame, items: pd.DataFrame, as_of: int, cfg: FeatureConfig
) -> pd.DataFrame:
    """Признаки популярности и каталога для *каждого* товара каталога с индексом ``item_id``.

    Товары, не встречавшиеся до ``as_of`` (cold items), получают нулевые счётчики и NaN в
    recency/age.
    """
    hist = _history(interactions, items, as_of)
    g = hist.groupby(ITEM)
    feats = pd.DataFrame(
        {
            "i_pop_total": g.size(),
            "i_n_users": g[USER].nunique(),
            "i_recency_days": (as_of - g[TS].max()) / DAY,
            "i_age_days": (as_of - g[TS].min()) / DAY,
        }
    )
    for w in cfg.windows_days:
        feats[f"i_pop_{w}d"] = hist[hist[TS] >= as_of - w * DAY].groupby(ITEM).size()
    n_buy = hist[hist[EVENT] == "purchase"].groupby(ITEM).size()
    feats["_buys"] = n_buy

    catalog = items.set_index(ITEM)[[CATEGORY, PARENT, PRICE]]
    feats = catalog.join(feats, how="left")
    count_cols = [c for c in feats.columns if c.startswith("i_pop_") or c == "i_n_users"]
    feats[count_cols] = feats[count_cols].fillna(0).astype("int32")
    buys = feats.pop("_buys").fillna(0)

    # Сглаженная доля покупок (сжатие к глобальной доле с 10 псевдособытиями).
    global_rate = float((hist[EVENT] == "purchase").mean()) if len(hist) else 0.0
    feats["i_purchase_rate"] = (buys + 10 * global_rate) / (feats["i_pop_total"] + 10)
    feats["i_pop_rank_pct"] = feats["i_pop_total"].rank(pct=True, method="average")

    cat_pop = feats.groupby(CATEGORY)["i_pop_total"].transform("sum")
    feats["i_cat_pop_share"] = cat_pop / max(int(feats["i_pop_total"].sum()), 1)
    feats["i_price_rel_cat"] = feats[PRICE] / feats.groupby(CATEGORY)[PRICE].transform("median")
    feats.index.name = ITEM
    return feats
