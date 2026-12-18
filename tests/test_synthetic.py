from __future__ import annotations

import pandas as pd

from recsys.config import Config, load_config
from recsys.data.features import build_user_category_affinity
from recsys.data.schema import (
    EVENT,
    ITEM,
    USER,
    validate_interactions,
    validate_items,
)
from recsys.data.synthetic import generate_synthetic


def test_schema_and_referential_integrity(dataset) -> None:
    interactions, items = dataset
    validate_interactions(interactions)
    validate_items(items, interactions)
    assert set(interactions[EVENT].unique()) == {"view", "cart", "purchase"}
    assert interactions["ts"].is_monotonic_increasing


def test_every_category_has_items(dataset, cfg: Config) -> None:
    _, items = dataset
    assert items["category_id"].nunique() == cfg.synthetic.n_categories
    assert items["parent_category_id"].nunique() == cfg.synthetic.n_parent_categories


def test_same_seed_same_data_different_seed_differs(cfg: Config) -> None:
    a, _ = generate_synthetic(cfg.synthetic, seed=1)
    b, _ = generate_synthetic(cfg.synthetic, seed=1)
    c, _ = generate_synthetic(cfg.synthetic, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_users_have_concentrated_tastes(dataset, split, cfg: Config) -> None:
    """Обучаемый сигнал: доля топ-категории намного выше равномерной (1 / n_categories)."""
    interactions, items = dataset
    aff = build_user_category_affinity(interactions, items, split.test_start, cfg.features)
    top_share = aff.groupby(USER)["affinity"].max().mean()
    assert top_share > 3.0 / cfg.synthetic.n_categories


def test_popularity_is_long_tailed(dataset) -> None:
    interactions, _ = dataset
    counts = interactions[ITEM].value_counts()
    top10_share = counts.head(int(0.1 * len(counts))).sum() / counts.sum()
    assert top10_share > 0.2


def test_config_rejects_unknown_keys() -> None:
    import pytest

    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(path=None, overrides={"split": {"val_dayz": 3}})
