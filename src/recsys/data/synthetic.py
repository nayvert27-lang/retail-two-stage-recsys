"""Генератор синтетических ритейл-взаимодействий с *обучаемой* латентной структурой.

Генеративная история (чтобы у Two-Tower retrieval был реальный сигнал для восстановления):

* Категории образуют двухуровневую иерархию (parent -> category). У каждой категории есть
  латентный центроид; товар = центроид категории + шум.
* Каждый пользователь предпочитает 1..``max_taste_categories`` категорий; вектор пользователя —
  смесь этих центроидов (в духе Дирихле) плюс шум.
* Событие выбирает товар с вероятностью ``softmax(affinity_scale * cos(u, i) +
  popularity_weight * log_pop(i))``. Популярность товаров подчиняется закону Ципфа.
* Поздние пользователи / товары (``late_user_frac`` / ``late_item_frac``) появляются после дня 0,
  поэтому в val/test есть cold users и cold items, как в реальном каталоге.
* День события следует недельной сезонности, время суток — вечернему профилю. Тип события
  (view / cart / purchase) зависит от affinity пользователь-товар.

Всё определяется одним seed -> побайтово идентичный результат.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.config import SyntheticConfig
from recsys.data.schema import (
    CATEGORY,
    DAY,
    EVENT,
    ITEM,
    PARENT,
    PRICE,
    TS,
    USER,
)

_WEEKDAY_WEIGHTS = np.array([1.00, 0.95, 0.95, 1.00, 1.10, 1.25, 1.20])  # Пн..Вс
_HOUR_WEIGHTS = np.array(
    [1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 7, 7, 6, 6, 7, 8, 9, 10, 10, 8, 5, 3], dtype=float
)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def generate_synthetic(cfg: SyntheticConfig, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает ``(interactions, items)`` в формате ``recsys.data.schema``."""
    rng = np.random.default_rng(seed)
    n_u, n_i, n_c, n_p, d = (
        cfg.n_users,
        cfg.n_items,
        cfg.n_categories,
        cfg.n_parent_categories,
        cfg.latent_dim,
    )

    # ---- каталог -------------------------------------------------------------------
    parent_of_cat = np.concatenate([np.arange(n_p), rng.integers(0, n_p, n_c - n_p)])
    parent_vec = rng.normal(size=(n_p, d))
    cat_vec = _unit(0.8 * parent_vec[parent_of_cat] + 0.6 * rng.normal(size=(n_c, d)))

    cat_share = rng.dirichlet(np.full(n_c, 2.0))
    cat_of_item = np.concatenate([np.arange(n_c), rng.choice(n_c, n_i - n_c, p=cat_share)])
    cat_of_item = rng.permutation(cat_of_item)  # в каждой категории >= 1 товара
    item_vec = _unit(cat_vec[cat_of_item] + 0.5 * rng.normal(size=(n_i, d)) / np.sqrt(d))

    cat_price = rng.lognormal(3.0, 0.6, n_c)
    price = np.round(cat_price[cat_of_item] * rng.lognormal(0.0, 0.3, n_i), 2)

    log_pop = -cfg.popularity_skew * np.log(rng.permutation(n_i) + 1.0)
    late_item = rng.random(n_i) < cfg.late_item_frac
    item_launch = np.where(late_item, rng.integers(1, max(2, int(0.8 * cfg.n_days)), n_i), 0)

    items = pd.DataFrame(
        {
            ITEM: np.arange(n_i, dtype=np.int32),
            CATEGORY: cat_of_item.astype(np.int32),
            PARENT: parent_of_cat[cat_of_item].astype(np.int32),
            PRICE: price.astype(np.float32),
        }
    )

    # ---- пользователи --------------------------------------------------------------
    k_max = cfg.max_taste_categories
    n_taste = rng.integers(1, k_max + 1, n_u)
    taste_cats = np.argsort(rng.random((n_u, n_c)), axis=1)[:, :k_max]
    w = rng.random((n_u, k_max)) * (np.arange(k_max)[None, :] < n_taste[:, None])
    w = w / w.sum(axis=1, keepdims=True)
    user_vec = _unit(
        np.einsum("uk,ukd->ud", w, cat_vec[taste_cats])
        + 0.5 * rng.normal(size=(n_u, d)) / np.sqrt(d)
    )

    late_user = rng.random(n_u) < cfg.late_user_frac
    user_start = np.where(late_user, rng.integers(1, cfg.n_days, n_u), 0)
    activity = rng.lognormal(0.0, 0.8, n_u)
    activity /= activity.mean()
    active_frac = (cfg.n_days - user_start) / cfg.n_days
    n_events = np.maximum(1, rng.poisson(cfg.mean_events_per_user * activity * active_frac))

    # ---- выбор товара --------------------------------------------------------------
    cos = (user_vec @ item_vec.T).astype(np.float32)
    logits = cfg.affinity_scale * cos + cfg.popularity_weight * log_pop[None, :].astype(np.float32)
    item_chunks: list[np.ndarray] = []
    for u in range(n_u):
        p = np.exp(logits[u] - logits[u].max())
        cdf = np.cumsum(p)
        cdf /= cdf[-1]
        item_chunks.append(np.searchsorted(cdf, rng.random(n_events[u])).clip(0, n_i - 1))
    user_ids = np.repeat(np.arange(n_u), n_events)
    item_ids = np.concatenate(item_chunks)

    # ---- таймстемпы (с учётом дня прихода пользователя и дня запуска товара) -------
    start = pd.Timestamp(cfg.start_date, tz="UTC")
    day_idx = np.arange(cfg.n_days)
    day_w = _WEEKDAY_WEIGHTS[(start.day_of_week + day_idx) % 7]
    day_cdf = np.concatenate([[0.0], np.cumsum(day_w)])
    lo = np.maximum(user_start[user_ids], item_launch[item_ids])
    u01 = day_cdf[lo] + rng.random(len(lo)) * (day_cdf[-1] - day_cdf[lo])
    day = np.clip(np.searchsorted(day_cdf, u01, side="right") - 1, lo, cfg.n_days - 1)
    hour = rng.choice(24, size=len(day), p=_HOUR_WEIGHTS / _HOUR_WEIGHTS.sum())
    ts = int(start.timestamp()) + day * DAY + hour * 3600 + rng.integers(0, 3600, len(day))

    # ---- тип события: выше affinity -> больше cart / purchase ----------------------
    aff = (user_vec[user_ids] * item_vec[item_ids]).sum(axis=1)
    z = (aff - aff.mean()) / max(aff.std(), 1e-9)
    sig = 1.0 / (1.0 + np.exp(-z))
    r = rng.random(len(z))
    p_buy, p_cart = 0.12 * sig, 0.15 * sig
    event = np.where(r < p_buy, "purchase", np.where(r < p_buy + p_cart, "cart", "view"))

    interactions = pd.DataFrame(
        {
            USER: user_ids.astype(np.int32),
            ITEM: item_ids.astype(np.int32),
            TS: ts.astype(np.int64),
            EVENT: event,
        }
    )
    interactions = interactions.sort_values(TS, kind="stable").reset_index(drop=True)
    return interactions, items
