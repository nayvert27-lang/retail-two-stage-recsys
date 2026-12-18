"""Данные для Two-Tower модели на стороне torch.

Обучающий пример — это ``(история пользователя до события, позитивный товар)``. История содержит
последние ``L`` товаров пользователя *строго до* события (сначала самые свежие), поэтому строка
обучения никогда не видит собственный лейбл и более поздние события. ``build_user_inputs``
строит то же самое представление на этапе инференса для произвольной отсечки ``as_of``.

Паддинг: pad id товара = ``n_items``; pad id категории = ``n_categories``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

from recsys.config import FeatureConfig
from recsys.data.features import build_item_features
from recsys.data.schema import CATEGORY, ITEM, PARENT, TS, USER

N_USER_DENSE = 3
N_ITEM_DENSE = 2
_HOUR = 3600.0


# ------------------------------------------------------------------ тензоры каталога
@dataclass(frozen=True)
class ItemTable:
    """Статические входы item tower для каждого товара, выровненные по item_id 0..n_items-1."""

    cat: torch.Tensor  # (n_items,) long
    parent: torch.Tensor  # (n_items,) long
    dense: torch.Tensor  # (n_items, N_ITEM_DENSE) float
    n_categories: int
    n_parents: int

    @property
    def n_items(self) -> int:
        return int(self.cat.shape[0])


def _check_dense_ids(items: pd.DataFrame) -> pd.DataFrame:
    items = items.sort_values(ITEM).reset_index(drop=True)
    if not np.array_equal(items[ITEM].to_numpy(), np.arange(len(items))):
        raise ValueError("item_id must be dense 0..n_items-1")
    return items


def build_item_table(
    items: pd.DataFrame, history: pd.DataFrame, as_of: int, cfg: FeatureConfig
) -> ItemTable:
    """Входы item tower. Популярность считается только по ``history`` (``ts < as_of``)."""
    items = _check_dense_ids(items)
    feats = build_item_features(history, items, as_of, cfg).loc[items[ITEM]]
    pop = np.log1p(feats["i_pop_total"].to_numpy(dtype=np.float64))
    pop = pop / max(pop.max(), 1.0)
    price = np.log(feats["i_price_rel_cat"].to_numpy(dtype=np.float64)).clip(-2, 2) / 2
    dense = np.stack([pop, price], axis=1).astype(np.float32)
    return ItemTable(
        cat=torch.as_tensor(items[CATEGORY].to_numpy().copy(), dtype=torch.long),
        parent=torch.as_tensor(items[PARENT].to_numpy().copy(), dtype=torch.long),
        dense=torch.as_tensor(dense),
        n_categories=int(items[CATEGORY].max()) + 1,
        n_parents=int(items[PARENT].max()) + 1,
    )


# ------------------------------------------------------------------- входы пользователя
@dataclass
class UserInputs:
    hist_items: torch.Tensor  # (B, L) long, сначала самые свежие, pad = n_items
    hist_cats: torch.Tensor  # (B, L) long, pad = n_categories
    last_cat: torch.Tensor  # (B,)  long, категория последнего товара (pad, если истории нет)
    dense: torch.Tensor  # (B, N_USER_DENSE) float

    def __len__(self) -> int:
        return int(self.hist_items.shape[0])

    def to(self, device: torch.device | str) -> UserInputs:
        return UserInputs(
            *(t.to(device) for t in (self.hist_items, self.hist_cats, self.last_cat, self.dense))
        )

    def index(self, idx: np.ndarray | torch.Tensor) -> UserInputs:
        return UserInputs(
            self.hist_items[idx], self.hist_cats[idx], self.last_cat[idx], self.dense[idx]
        )


def _user_dense(
    n_prior: np.ndarray, hours_since_last: np.ndarray, hist_len: np.ndarray, history_len: int
) -> np.ndarray:
    """Поведенческие признаки с фиксированным масштабом (без обученных статистик): частота,
    recency, заполненность.
    """
    return np.stack(
        [
            np.log1p(n_prior) / np.log(1000.0),
            np.log1p(hours_since_last) / np.log(24.0 * 100.0),
            hist_len / history_len,
        ],
        axis=1,
    ).astype(np.float32)


def _cat_lookup(items: pd.DataFrame) -> np.ndarray:
    items = _check_dense_ids(items)
    n_cat = int(items[CATEGORY].max()) + 1
    return np.append(items[CATEGORY].to_numpy(), n_cat)  # индекс n_items (pad) -> pad-категория


def _to_inputs(hist: np.ndarray, cat_of: np.ndarray, dense: np.ndarray) -> UserInputs:
    hist_cats = cat_of[hist]
    return UserInputs(
        hist_items=torch.as_tensor(hist, dtype=torch.long),
        hist_cats=torch.as_tensor(hist_cats, dtype=torch.long),
        last_cat=torch.as_tensor(hist_cats[:, 0], dtype=torch.long),
        dense=torch.as_tensor(dense),
    )


def build_user_inputs(
    interactions: pd.DataFrame,
    items: pd.DataFrame,
    user_ids: np.ndarray,
    as_of: int,
    history_len: int,
) -> UserInputs:
    """Входы на этапе инференса для ``user_ids`` только по событиям с ``ts < as_of``.

    Пользователи без истории получают историю из одних pad-значений и нулевые dense-признаки
    (Cold Start).
    """
    user_ids = np.asarray(user_ids)
    cat_of = _cat_lookup(items)
    pad = len(cat_of) - 1
    hist = np.full((len(user_ids), history_len), pad, dtype=np.int64)
    n_prior = np.zeros(len(user_ids))
    hours = np.zeros(len(user_ids))

    past = interactions[(interactions[TS] < as_of) & interactions[USER].isin(user_ids)]
    past = past.sort_values([USER, TS], kind="stable")
    if len(past):
        rk = past.groupby(USER).cumcount(ascending=False).to_numpy()  # 0 = самое свежее
        row = pd.Index(user_ids).get_indexer(past[USER])
        keep = rk < history_len
        hist[row[keep], rk[keep]] = past[ITEM].to_numpy()[keep]
        stats = past.groupby(USER)[TS].agg(["size", "max"])
        r = pd.Index(user_ids).get_indexer(stats.index)
        n_prior[r] = stats["size"].to_numpy()
        hours[r] = (as_of - stats["max"].to_numpy()) / _HOUR
    dense = _user_dense(n_prior, hours, np.minimum(n_prior, history_len), history_len)
    return _to_inputs(hist, cat_of, dense)


# -------------------------------------------------------------- обучающие примеры
@dataclass
class TrainingExamples:
    user_id: np.ndarray  # (N,)
    pos_item: np.ndarray  # (N,)
    inputs: UserInputs
    n_items: int

    def __len__(self) -> int:
        return len(self.user_id)

    def item_log_q(self) -> torch.Tensor:
        """логарифм (сглаженной) вероятности того, что товар окажется in-batch позитивом"""
        counts = np.bincount(self.pos_item, minlength=self.n_items).astype(np.float64) + 1.0
        return torch.as_tensor(np.log(counts / counts.sum()), dtype=torch.float32)


def build_training_examples(
    interactions: pd.DataFrame, items: pd.DataFrame, history_len: int, min_history: int = 1
) -> TrainingExamples:
    """По одному примеру на событие, у которого есть как минимум ``min_history`` более ранних
    событий пользователя.
    """
    df = interactions.sort_values([USER, TS], kind="stable").reset_index(drop=True)
    u, it, ts = df[USER].to_numpy(), df[ITEM].to_numpy(), df[TS].to_numpy()
    cat_of = _cat_lookup(items)
    pad = len(cat_of) - 1

    pos = df.groupby(USER).cumcount().to_numpy()  # число событий до текущего у того же пользователя
    hist = np.full((len(df), history_len), pad, dtype=np.int64)
    for o in range(1, history_len + 1):
        rows = np.flatnonzero(pos >= o)
        hist[rows, o - 1] = it[rows - o]

    gap_h = np.zeros(len(df))
    has_prev = pos >= 1
    gap_h[has_prev] = (ts[has_prev] - ts[np.flatnonzero(has_prev) - 1]) / _HOUR
    dense = _user_dense(pos.astype(np.float64), gap_h, np.minimum(pos, history_len), history_len)

    keep = pos >= min_history
    inputs = _to_inputs(hist, cat_of, dense).index(torch.as_tensor(np.flatnonzero(keep)))
    return TrainingExamples(u[keep], it[keep].astype(np.int64), inputs, n_items=len(cat_of) - 1)


class InteractionDataset(Dataset):
    """Map-style датасет, индексируемый *списком* индексов (один полный батч)."""

    def __init__(self, examples: TrainingExamples) -> None:
        self.ex = examples
        self.pos = torch.as_tensor(examples.pos_item, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.ex)

    def __getitem__(self, idx: list[int]) -> tuple[UserInputs, torch.Tensor]:
        sel = torch.as_tensor(idx, dtype=torch.long)
        return self.ex.inputs.index(sel), self.pos[sel]


def make_loader(
    examples: TrainingExamples, batch_size: int, seed: int = 0, shuffle: bool = True
) -> DataLoader:
    """Загрузчик батчей для обучения с in-batch negatives: только полные батчи (drop_last)."""
    ds = InteractionDataset(examples)
    gen = torch.Generator().manual_seed(seed)
    base = RandomSampler(ds, generator=gen) if shuffle else range(len(ds))
    sampler = BatchSampler(base, batch_size=batch_size, drop_last=True)  # type: ignore[arg-type]
    return DataLoader(ds, sampler=sampler, batch_size=None, collate_fn=lambda x: x)
