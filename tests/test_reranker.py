from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.artifacts import load_stage1, models_dir
from recsys.config import RerankerConfig
from recsys.data.loaders import load_dataset
from recsys.data.schema import EVENT, ITEM, TS, USER
from recsys.data.split import temporal_split
from recsys.eval.metrics import bootstrap_ci, evaluate_rankings, paired_bootstrap_diff
from recsys.models.reranker import (
    SID_COLS,
    FeatureStore,
    Reranker,
    add_labels,
    feature_columns,
    rank_candidates,
    sort_for_ranking,
)
from recsys.retrieval.candidates import generate_candidates


@pytest.fixture(scope="module")
def env(tiny_run):
    cfg, _ = tiny_run
    interactions, items = load_dataset(cfg)
    split = temporal_split(interactions, cfg.split.val_days, cfg.split.test_days)
    stage1 = load_stage1(cfg)
    users = np.array(sorted(split.val[USER].unique()))[:60]
    cands = generate_candidates(
        stage1.model, stage1.index, items, split.train, users, split.val_start, 20
    )
    return cfg, interactions, items, split, stage1, cands


# ------------------------------------------------------------------- кандидаты
def test_candidates_shape_ranks_and_scores(env) -> None:
    _, _, _, _, _, cands = env
    assert {"user_id", "item_id", "score", "rank"} <= set(cands.columns)
    assert cands.groupby(USER).size().max() <= 20
    assert not cands.duplicated([USER, ITEM]).any()
    for _, g in cands.groupby(USER):
        assert g["rank"].tolist() == list(range(1, len(g) + 1))
        assert (np.diff(g["score"].to_numpy()) <= 1e-6).all()


def test_candidates_use_only_history_before_cutoff(env) -> None:
    cfg, interactions, items, split, stage1, cands = env
    users = cands[USER].unique()
    # Полный лог (включая val + test события) должен давать тех же кандидатов, что и только train.
    again = generate_candidates(
        stage1.model, stage1.index, items, interactions, users, split.val_start, 20
    )
    pd.testing.assert_frame_equal(cands, again)


def test_candidates_exclude_seen(env) -> None:
    _, _, items, split, stage1, _ = env
    users = np.array(sorted(split.train[USER].unique()))[:40]
    cands = generate_candidates(
        stage1.model,
        stage1.index,
        items,
        split.train,
        users,
        split.val_start,
        15,
        exclude_seen=True,
    )
    seen = set(map(tuple, split.train[[USER, ITEM]].drop_duplicates().to_numpy()))
    assert not any((u, i) in seen for u, i in cands[[USER, ITEM]].to_numpy())
    assert cands.groupby(USER).size().min() >= 1


# ----------------------------------------------------------------- feature store
def test_features_match_declared_columns(env) -> None:
    cfg, _, items, split, stage1, cands = env
    for use_sid in (True, False):
        store = FeatureStore(
            split.train,
            items,
            split.val_start,
            cfg.features,
            stage1.semantic_ids if use_sid else None,
        )
        df = store.build(cands)
        feats, cats = feature_columns(
            use_sid, tuple(cfg.features.event_weights), cfg.features.windows_days
        )
        assert set(feats) <= set(df.columns)
        assert set(cats) <= set(feats)
        assert (set(SID_COLS) <= set(feats)) == use_sid
        assert "label" not in feats
        assert len(df) == len(cands)
        assert not df[SID_COLS].isna().any().any() if use_sid else True


def test_feature_store_ignores_future_events(env) -> None:
    cfg, interactions, items, split, stage1, cands = env
    clean = FeatureStore(split.train, items, split.val_start, cfg.features, stage1.semantic_ids)
    corrupted = interactions.copy()
    future = corrupted[TS] >= split.val_start
    corrupted.loc[future, ITEM] = 0
    corrupted.loc[future, EVENT] = "purchase"
    dirty = FeatureStore(corrupted, items, split.val_start, cfg.features, stage1.semantic_ids)
    pd.testing.assert_frame_equal(clean.build(cands), dirty.build(cands))


def test_user_item_cross_features(env) -> None:
    cfg, _, items, split, stage1, cands = env
    store = FeatureStore(split.train, items, split.val_start, cfg.features, stage1.semantic_ids)
    df = store.build(cands)
    pairs = split.train.groupby([USER, ITEM]).size()
    row = df.sample(1, random_state=0).iloc[0]
    expected = pairs.get((int(row[USER]), int(row[ITEM])), 0)
    assert row["ui_n_events"] == expected
    assert df["u_cat_affinity"].between(0, 1).all()
    assert df["u_sid_1_share"].between(0, 1).all()
    assert df["cat_match"].isin([0, 1]).all()


def test_labels_come_only_from_target_set() -> None:
    cands = pd.DataFrame({USER: [1, 1, 2], ITEM: [5, 6, 5], "score": 0.0, "rank": [1, 2, 1]})
    out = add_labels(cands, {1: np.array([6]), 2: np.array([9])})
    assert out["label"].tolist() == [0, 1, 0]


def test_rank_candidates_orders_by_score_with_rank_tiebreak() -> None:
    df = pd.DataFrame(
        {USER: [1, 1, 1, 2, 2], ITEM: [10, 11, 12, 20, 21], "ret_rank": [1, 2, 3, 1, 2]}
    )
    recs = rank_candidates(df, np.array([0.1, 0.9, 0.5, 0.3, 0.3]), 2)
    assert recs[1].tolist() == [11, 12]
    assert recs[2].tolist() == [20, 21]  # равенство -> выше retrieval rank


# ---------------------------------------------------------------------- модель
def _synthetic_ranking(n_users: int = 300, per: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_users * per
    df = pd.DataFrame(
        {
            USER: np.repeat(np.arange(n_users), per),
            ITEM: np.arange(n),
            "ret_rank": np.tile(np.arange(1, per + 1), n_users),
        }
    )
    df["signal"], df["noise"] = rng.normal(size=n), rng.normal(size=n)
    df["cat"] = rng.integers(0, 4, n)
    p = 1 / (1 + np.exp(-(2.5 * df["signal"] - 2.5)))
    df["label"] = (rng.random(n) < p).astype("int8")
    return df


@pytest.mark.parametrize("backend", ["catboost", "lightgbm"])
def test_backends_learn_signal_and_roundtrip(backend, tmp_path) -> None:
    df = _synthetic_ranking()
    train, valid = df[df[USER] < 220], df[df[USER] >= 220]
    cfg = RerankerConfig(
        backend=backend,
        iterations=60,
        depth=3,
        num_leaves=8,
        learning_rate=0.1,
        early_stopping_rounds=20,
    )
    model = Reranker(cfg, ["signal", "noise", "cat"], ["cat"]).fit(train, valid)
    truth = {int(u): g[ITEM][g["label"] == 1].to_numpy() for u, g in valid.groupby(USER)}
    truth = {u: v for u, v in truth.items() if len(v)}
    trained = evaluate_rankings(
        rank_candidates(valid, model.predict(valid), 5), truth, ks=(5,), metrics=("ndcg",)
    )["ndcg@5"]
    random = evaluate_rankings(
        rank_candidates(valid, np.random.default_rng(0).random(len(valid)), 5),
        truth,
        ks=(5,),
        metrics=("ndcg",),
    )["ndcg@5"]
    assert trained > random + 0.1
    assert model.feature_importance().idxmax() == "signal"

    model.save(tmp_path / "m")
    loaded = Reranker.load(tmp_path / "m", cfg)
    np.testing.assert_allclose(model.predict(valid), loaded.predict(valid), rtol=1e-5)


def test_trained_models_exist_and_load(tiny_run) -> None:
    cfg, _ = tiny_run
    model = Reranker.load(models_dir(cfg) / "reranker_sid", cfg.reranker)
    assert set(SID_COLS) <= set(model.features)
    nosid = Reranker.load(models_dir(cfg) / "reranker_nosid", cfg.reranker)
    assert not set(SID_COLS) & set(nosid.features)


def test_sort_for_ranking_makes_groups_contiguous() -> None:
    df = pd.DataFrame({USER: [2, 1, 2, 1], "ret_rank": [2, 2, 1, 1], ITEM: [0, 1, 2, 3]})
    out = sort_for_ranking(df)
    assert out[USER].tolist() == [1, 1, 2, 2] and out["ret_rank"].tolist() == [1, 2, 1, 2]


# ------------------------------------------------------------------- bootstrap
def test_bootstrap_ci_brackets_mean_and_is_seeded() -> None:
    x = np.random.default_rng(0).normal(0.5, 1.0, 400)
    lo, hi = bootstrap_ci(x, 500, seed=1)
    assert lo < x.mean() < hi and hi - lo < 0.5
    assert bootstrap_ci(x, 500, seed=1) == (lo, hi)


def test_paired_bootstrap_detects_shift_and_validates() -> None:
    rng = np.random.default_rng(0)
    b = rng.normal(size=500)
    mean, lo, hi = paired_bootstrap_diff(b + 0.3 + 0.05 * rng.normal(size=500), b, 500)
    assert lo > 0 and mean == pytest.approx(0.3, abs=0.02)
    mean0, lo0, hi0 = paired_bootstrap_diff(b, b, 200)
    assert mean0 == 0.0 and lo0 == hi0 == 0.0
    with pytest.raises(ValueError):
        paired_bootstrap_diff(b, b[:10])
