"""Проверки метрик с ручным расчётом, а также поведения бейзлайна."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from recsys.config import load_config
from recsys.data.schema import EVENT, ITEM, TS, USER
from recsys.data.split import ground_truth
from recsys.eval.baselines import PopularityBaseline
from recsys.eval.metrics import (
    evaluate_rankings,
    hit_rate_at_k,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

REC = np.array([5, 3, 9, 1, 7])
REL = np.array([3, 1, 8])  # попадания на рангах 2 и 4; товар 8 никогда не рекомендуется


def test_recall() -> None:
    assert recall_at_k(REC, REL, 5) == pytest.approx(2 / 3)
    assert recall_at_k(REC, REL, 2) == pytest.approx(1 / 3)
    assert recall_at_k(REC, REL, 1) == 0.0


def test_hit_rate_and_precision() -> None:
    assert hit_rate_at_k(REC, REL, 1) == 0.0
    assert hit_rate_at_k(REC, REL, 2) == 1.0
    assert precision_at_k(REC, REL, 5) == pytest.approx(2 / 5)
    assert precision_at_k(REC, REL, 4) == pytest.approx(2 / 4)


def test_ndcg_hand_computed() -> None:
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # ранги 2 и 4
    idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)  # 3 релевантных, k=5
    assert ndcg_at_k(REC, REL, 5) == pytest.approx(dcg / idcg)


def test_ndcg_perfect_and_zero() -> None:
    assert ndcg_at_k(np.array([3, 1, 8, 0]), REL, 4) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([0, 2, 4]), REL, 3) == 0.0


def test_ndcg_idcg_capped_by_k() -> None:
    # 5 релевантных товаров, но k=2: идеальный top-2 обязан дать ровно 1.
    assert ndcg_at_k(np.array([1, 2]), np.arange(1, 6), 2) == pytest.approx(1.0)


def test_map_hand_computed() -> None:
    # P@2 = 1/2 на ранге 2, P@4 = 2/4 на ранге 4; знаменатель min(3, 5) = 3
    assert map_at_k(REC, REL, 5) == pytest.approx((0.5 + 0.5) / 3)


def test_map_perfect_and_capped_denominator() -> None:
    assert map_at_k(np.array([1, 2]), np.arange(1, 6), 2) == pytest.approx(1.0)
    assert map_at_k(np.array([0, 9]), REL, 2) == 0.0


def test_duplicates_in_recommendations_are_collapsed() -> None:
    assert recall_at_k(np.array([3, 3, 3, 1]), REL, 4) == pytest.approx(2 / 3)
    assert precision_at_k(np.array([3, 3, 1]), REL, 2) == pytest.approx(1.0)


def test_short_recommendation_list() -> None:
    assert recall_at_k(np.array([3]), REL, 10) == pytest.approx(1 / 3)
    assert ndcg_at_k(np.array([3]), np.array([3]), 10) == pytest.approx(1.0)


def test_evaluate_rankings_macro_average_and_missing_users() -> None:
    truth = {0: np.array([1]), 1: np.array([2]), 2: np.array([3])}
    recs = {0: np.array([1, 9]), 1: np.array([9, 2])}  # у пользователя 2 нет рекомендаций
    out = evaluate_rankings(recs, truth, ks=(1, 2), metrics=("recall", "hit_rate"))
    assert out["recall@1"] == pytest.approx(1 / 3)
    assert out["recall@2"] == pytest.approx(2 / 3)
    assert out["hit_rate@2"] == pytest.approx(2 / 3)
    assert out["n_users"] == 3.0


def test_evaluate_rankings_skips_users_without_relevant_items() -> None:
    out = evaluate_rankings({0: np.array([1])}, {0: np.array([1]), 1: np.array([], dtype=int)})
    assert out["n_users"] == 1.0
    assert out["recall@10"] == 1.0


def test_evaluate_rankings_validates_inputs() -> None:
    with pytest.raises(ValueError, match="unknown metrics"):
        evaluate_rankings({}, {0: np.array([1])}, metrics=("auc",))
    with pytest.raises(ValueError, match="no users"):
        evaluate_rankings({}, {})


def test_metrics_bounded_and_monotone_in_k(split, cfg) -> None:
    truth = ground_truth(split.val, cfg.split.positive_events)
    base = PopularityBaseline().fit(split.train, split.val_start)
    recs = base.recommend(truth, 100)
    out = evaluate_rankings(recs, truth, ks=(10, 50, 100), metrics=("recall", "hit_rate", "ndcg"))
    for v in out.values():
        assert 0.0 <= v
    assert out["recall@10"] <= out["recall@50"] <= out["recall@100"]
    assert out["hit_rate@10"] <= out["hit_rate@100"] <= 1.0


# --------------------------------------------------------------------- бейзлайн
def _log(rows: list[tuple[int, int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[USER, ITEM, TS, EVENT])


def test_popularity_orders_by_count_with_deterministic_ties() -> None:
    df = _log([(0, 2, 1, "view"), (1, 2, 2, "view"), (0, 5, 3, "view"), (1, 4, 4, "view")])
    base = PopularityBaseline().fit(df, as_of=100)
    np.testing.assert_array_equal(base.ranked_items_, [2, 4, 5])  # 4 перед 5 при равенстве


def test_popularity_ignores_events_at_or_after_as_of() -> None:
    df = _log([(0, 1, 10, "view"), (0, 2, 50, "view"), (1, 2, 60, "view"), (2, 2, 70, "view")])
    base = PopularityBaseline().fit(df, as_of=50)
    np.testing.assert_array_equal(base.ranked_items_, [1])


def test_popularity_window_prefers_recent_items() -> None:
    day = 86_400
    df = _log([(0, 1, 0, "view")] * 5 + [(0, 2, 9 * day, "view")])
    assert PopularityBaseline().fit(df, 10 * day).ranked_items_[0] == 1
    assert PopularityBaseline(window_days=3).fit(df, 10 * day).ranked_items_[0] == 2


def test_popularity_exclude_seen_flag() -> None:
    df = _log([(0, 1, 1, "view"), (1, 1, 2, "view"), (1, 2, 3, "view"), (2, 3, 4, "view")])
    keep = PopularityBaseline(exclude_seen=False).fit(df, 100).recommend([0], 2)
    skip = PopularityBaseline(exclude_seen=True).fit(df, 100).recommend([0], 2)
    np.testing.assert_array_equal(keep[0], [1, 2])
    np.testing.assert_array_equal(skip[0], [2, 3])  # пользователь 0 уже видел товар 1


def test_popularity_requires_fit() -> None:
    with pytest.raises(RuntimeError):
        PopularityBaseline().recommend([0], 5)


def test_exclude_seen_config_default_is_false() -> None:
    assert load_config(path=None).split.exclude_seen is False
    assert load_config().split.exclude_seen is False
