"""Генерация кандидатов Stage 1: эмбеддинг пользователя Two-Tower -> ANN-поиск -> top-K товаров."""

from __future__ import annotations

import faiss
import numpy as np
import pandas as pd

from recsys.data.datasets import build_user_inputs
from recsys.data.schema import ITEM, TS, USER
from recsys.models.two_tower import TwoTower, embed_users
from recsys.retrieval.index import search


def generate_candidates(
    model: TwoTower,
    index: faiss.Index,
    items: pd.DataFrame,
    history: pd.DataFrame,
    user_ids: np.ndarray,
    as_of: int,
    k: int,
    exclude_seen: bool = False,
) -> pd.DataFrame:
    """Top-``k`` кандидатов на пользователя в виде ``[user_id, item_id, score, rank]`` (rank с 1).

    Представление пользователя использует только события ``history`` с ``ts < as_of``. С
    ``exclude_seen`` товары, с которыми пользователь уже взаимодействовал, удаляются (с запасом
    при выборке, чтобы осталось ``k`` кандидатов).
    """
    user_ids = np.asarray(user_ids)
    past = history[history[TS] < as_of]
    inputs = build_user_inputs(past, items, user_ids, as_of, model.cfg.history_len)
    emb = embed_users(model, inputs)

    fetch = k
    seen_pairs = None
    if exclude_seen:
        seen_pairs = past[past[USER].isin(user_ids)][[USER, ITEM]].drop_duplicates()
        fetch = k + int(seen_pairs.groupby(USER).size().max() if len(seen_pairs) else 0)
    scores, ids = search(index, emb, fetch)

    df = pd.DataFrame(
        {
            USER: np.repeat(user_ids, ids.shape[1]).astype(np.int64),
            ITEM: ids.ravel().astype(np.int64),
            "score": scores.ravel().astype(np.float32),
        }
    )
    df = df[df[ITEM] >= 0]
    if seen_pairs is not None and len(seen_pairs):
        marked = df.merge(seen_pairs.assign(_seen=1), on=[USER, ITEM], how="left")
        df = marked[marked["_seen"].isna()].drop(columns="_seen")
    df = df.groupby(USER, sort=False).head(k).reset_index(drop=True)
    df["rank"] = df.groupby(USER).cumcount().to_numpy() + 1
    return df
