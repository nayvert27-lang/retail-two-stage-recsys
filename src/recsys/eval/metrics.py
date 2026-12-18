"""Top-K метрики ранжирования с бинарной релевантностью.

Соглашения (всё считается по пользователю, затем macro-усредняется по пользователям,
у которых >= 1 релевантный товар):

* ``recommended``: одномерный массив item id, лучшие первыми. Дубликаты сворачиваются
  к первому вхождению; используются только первые ``k`` элементов.
* ``relevant``: ground-truth товары пользователя (массив, как множество).
* Recall@K    = hits / |relevant|
* HitRate@K   = 1, если hits > 0, иначе 0
* Precision@K = hits / K
* NDCG@K      = DCG / IDCG, gain 1/log2(rank+1) (rank с 1), IDCG по min(|rel|, K) попаданиям
* MAP@K       = sum_{i<=K} P@i * rel_i / min(|relevant|, K)

Пользователь без рекомендаций получает 0; пользователи без релевантных товаров пропускаются.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

_METRIC_NAMES = ("recall", "hit_rate", "precision", "ndcg", "map")


def _hits(recommended: np.ndarray, relevant: np.ndarray, k: int) -> np.ndarray:
    """Бинарный вектор попаданий (длина <= k) по top-k списку после удаления дубликатов."""
    rec = np.asarray(recommended)
    if len(rec) > 1:
        _, first = np.unique(rec, return_index=True)
        rec = rec[np.sort(first)]
    rec = rec[:k]
    return np.isin(rec, relevant).astype(np.float64)


def recall_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    return float(_hits(recommended, relevant, k).sum() / len(relevant))


def hit_rate_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    return float(_hits(recommended, relevant, k).any())


def precision_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    return float(_hits(recommended, relevant, k).sum() / k)


def ndcg_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    hits = _hits(recommended, relevant, k)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((hits * discounts[: len(hits)]).sum())
    idcg = float(discounts[: min(len(relevant), k)].sum())
    return dcg / idcg


def map_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    hits = _hits(recommended, relevant, k)
    if not hits.any():
        return 0.0
    precision_at_i = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision_at_i * hits).sum() / min(len(relevant), k))


_FUNCS: dict[str, Callable[[np.ndarray, np.ndarray, int], float]] = {
    "recall": recall_at_k,
    "hit_rate": hit_rate_at_k,
    "precision": precision_at_k,
    "ndcg": ndcg_at_k,
    "map": map_at_k,
}


def per_user_scores(
    recommendations: Mapping[int, np.ndarray],
    ground_truth: Mapping[int, np.ndarray],
    ks: Sequence[int] = (10,),
    metrics: Sequence[str] = ("recall", "hit_rate", "ndcg", "map"),
) -> tuple[list[int], dict[str, np.ndarray]]:
    """Векторы метрик по пользователям (выровнены с возвращаемым списком пользователей)."""
    unknown = set(metrics) - set(_METRIC_NAMES)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; choose from {_METRIC_NAMES}")
    if any(k <= 0 for k in ks):
        raise ValueError("all k must be positive")
    users = [u for u, rel in ground_truth.items() if len(rel) > 0]
    if not users:
        raise ValueError("ground_truth has no users with relevant items")
    empty = np.empty(0, dtype=np.int64)
    scores = {f"{m}@{k}": np.zeros(len(users)) for m in metrics for k in ks}
    for i, u in enumerate(users):
        rec, rel = recommendations.get(u, empty), np.asarray(ground_truth[u])
        for k in ks:
            for m in metrics:
                scores[f"{m}@{k}"][i] = _FUNCS[m](rec, rel, k)
    return users, scores


def evaluate_rankings(
    recommendations: Mapping[int, np.ndarray],
    ground_truth: Mapping[int, np.ndarray],
    ks: Sequence[int] = (10,),
    metrics: Sequence[str] = ("recall", "hit_rate", "ndcg", "map"),
) -> dict[str, float]:
    """Macro-усреднение ``metrics`` для каждого ``k`` по пользователям из ``ground_truth``.

    Возвращает, например, ``{"recall@10": 0.12, "ndcg@10": 0.08, "n_users": 4200.0}``.
    """
    users, scores = per_user_scores(recommendations, ground_truth, ks, metrics)
    out = {name: float(v.mean()) for name, v in scores.items()}
    out["n_users"] = float(len(users))
    return out


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Процентильный bootstrap-доверительный интервал среднего по пользователям."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean(a - b) по *одним и тем же* пользователям с процентильным bootstrap-ДИ."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    diff = np.asarray(a) - np.asarray(b)
    lo, hi = bootstrap_ci(diff, n_boot, seed, alpha)
    return float(diff.mean()), lo, hi
