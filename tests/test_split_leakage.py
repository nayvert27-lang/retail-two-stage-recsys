"""Тесты утечек во временном сплите и в point-in-time признаках."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.config import Config
from recsys.data.features import (
    build_item_features,
    build_user_category_affinity,
    build_user_features,
)
from recsys.data.schema import DAY, EVENT, ITEM, TS, USER
from recsys.data.split import TemporalSplit, ground_truth, temporal_split


# --------------------------------------------------------------------------- сплит
def test_splits_are_disjoint_and_exhaustive(dataset, split: TemporalSplit) -> None:
    interactions, _ = dataset
    assert len(split.train) + len(split.val) + len(split.test) == len(interactions)


def test_strict_temporal_ordering(split: TemporalSplit) -> None:
    assert split.train[TS].max() < split.val_start <= split.val[TS].min()
    assert split.val[TS].max() < split.test_start <= split.test[TS].min()
    split.assert_no_leakage()


def test_window_lengths(cfg: Config, split: TemporalSplit) -> None:
    assert split.test_start - split.val_start == cfg.split.val_days * DAY
    assert split.end - split.test_start == cfg.split.test_days * DAY


def test_split_is_independent_of_row_order(dataset, cfg: Config, split: TemporalSplit) -> None:
    interactions, _ = dataset
    shuffled = interactions.sample(frac=1.0, random_state=0)
    other = temporal_split(shuffled, cfg.split.val_days, cfg.split.test_days)
    key = [USER, ITEM, TS, EVENT]
    for a, b in [(split.train, other.train), (split.val, other.val), (split.test, other.test)]:
        pd.testing.assert_frame_equal(
            a.sort_values(key).reset_index(drop=True),
            b.sort_values(key).reset_index(drop=True),
        )


def test_too_short_history_is_rejected(dataset) -> None:
    interactions, _ = dataset
    with pytest.raises(ValueError, match="Empty split"):
        temporal_split(interactions, val_days=500, test_days=500)


def test_leakage_check_catches_violations(split: TemporalSplit) -> None:
    # Train-фрейм, содержащий событие val-периода, должен быть помечен как нарушение.
    bad = TemporalSplit(
        train=pd.concat([split.train, split.val.head(1)]),
        val=split.val,
        test=split.test,
        val_start=split.val_start,
        test_start=split.test_start,
        end=split.end,
    )
    with pytest.raises(AssertionError, match="train"):
        bad.assert_no_leakage()


# ------------------------------------------------------- point-in-time признаки
def test_user_features_ignore_future_events(dataset, split: TemporalSplit, cfg: Config) -> None:
    interactions, items = dataset
    full = build_user_features(interactions, items, split.val_start, cfg.features)
    train_only = build_user_features(split.train, items, split.val_start, cfg.features)
    pd.testing.assert_frame_equal(full, train_only)


def test_item_features_ignore_future_events(dataset, split: TemporalSplit, cfg: Config) -> None:
    interactions, items = dataset
    full = build_item_features(interactions, items, split.val_start, cfg.features)
    train_only = build_item_features(split.train, items, split.val_start, cfg.features)
    pd.testing.assert_frame_equal(full, train_only)


def test_affinity_ignores_future_events(dataset, split: TemporalSplit, cfg: Config) -> None:
    interactions, items = dataset
    full = build_user_category_affinity(interactions, items, split.val_start, cfg.features)
    train_only = build_user_category_affinity(split.train, items, split.val_start, cfg.features)
    pd.testing.assert_frame_equal(full, train_only)


def test_features_robust_to_corrupted_future(dataset, split: TemporalSplit, cfg: Config) -> None:
    """Уничтожение всех событий после отсечки не должно менять as-of признаки."""
    interactions, items = dataset
    corrupted = interactions.copy()
    future = corrupted[TS] >= split.val_start
    corrupted.loc[future, ITEM] = 0
    corrupted.loc[future, EVENT] = "purchase"
    a = build_user_features(interactions, items, split.val_start, cfg.features)
    b = build_user_features(corrupted, items, split.val_start, cfg.features)
    pd.testing.assert_frame_equal(a, b)


def test_features_do_change_when_cutoff_moves(dataset, split: TemporalSplit, cfg: Config) -> None:
    """Sanity-проверка: тесты инвариантности выше не тривиальны."""
    interactions, items = dataset
    early = build_user_features(interactions, items, split.val_start, cfg.features)
    late = build_user_features(interactions, items, split.test_start, cfg.features)
    common = early.index.intersection(late.index)
    assert (late.loc[common, "u_n_events"] >= early.loc[common, "u_n_events"]).all()
    assert (late.loc[common, "u_n_events"] > early.loc[common, "u_n_events"]).any()


def test_user_features_reindex_cold_users(dataset, split: TemporalSplit, cfg: Config) -> None:
    interactions, items = dataset
    all_users = np.arange(interactions[USER].max() + 1)
    feats = build_user_features(interactions, items, split.val_start, cfg.features, all_users)
    assert len(feats) == len(all_users)
    cold = feats[feats["u_n_events"] == 0]
    assert (cold["u_top_cat"] == -1).all()
    assert cold["u_recency_days"].isna().all()


def test_recency_is_non_negative(dataset, split: TemporalSplit, cfg: Config) -> None:
    interactions, items = dataset
    feats = build_user_features(interactions, items, split.val_start, cfg.features)
    assert (feats["u_recency_days"] >= 0).all()
    assert (feats["u_tenure_days"] >= feats["u_recency_days"]).all()


def test_affinity_sums_to_one(dataset, split: TemporalSplit, cfg: Config) -> None:
    interactions, items = dataset
    aff = build_user_category_affinity(interactions, items, split.val_start, cfg.features)
    np.testing.assert_allclose(aff.groupby(USER)["affinity"].sum().to_numpy(), 1.0)


def test_item_features_cover_whole_catalog(dataset, split: TemporalSplit, cfg: Config) -> None:
    interactions, items = dataset
    feats = build_item_features(interactions, items, split.val_start, cfg.features)
    assert len(feats) == len(items)
    assert feats["i_pop_total"].sum() == len(split.train)
    assert not feats["i_pop_rank_pct"].isna().any()


# ----------------------------------------------------------------- ground truth
def test_ground_truth_excludes_seen_items(split: TemporalSplit, cfg: Config) -> None:
    pos = cfg.split.positive_events
    with_seen = ground_truth(split.val, pos)
    new_only = ground_truth(split.val, pos, exclude_seen=split.train)
    seen = split.train.groupby(USER)[ITEM].apply(set).to_dict()
    for u, targets in new_only.items():
        assert not (set(targets) & seen.get(u, set()))
    assert sum(len(v) for v in new_only.values()) <= sum(len(v) for v in with_seen.values())


def test_ground_truth_respects_positive_events(split: TemporalSplit) -> None:
    purchases = ground_truth(split.val, ["purchase"])
    everything = ground_truth(split.val, ["view", "cart", "purchase"])
    assert sum(len(v) for v in purchases.values()) < sum(len(v) for v in everything.values())
