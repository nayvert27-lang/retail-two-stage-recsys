from __future__ import annotations

import pandas as pd
import pytest

from recsys.config import Config, load_config
from recsys.data.split import TemporalSplit, temporal_split
from recsys.data.synthetic import generate_synthetic

SMALL = {
    "synthetic": {
        "n_users": 300,
        "n_items": 150,
        "n_categories": 12,
        "n_parent_categories": 4,
        "n_days": 40,
        "mean_events_per_user": 25.0,
    },
    "split": {"val_days": 7, "test_days": 7},
}


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(path=None, overrides=SMALL)


@pytest.fixture(scope="session")
def dataset(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_synthetic(cfg.synthetic, seed=cfg.seed)


@pytest.fixture(scope="session")
def split(cfg: Config, dataset: tuple[pd.DataFrame, pd.DataFrame]) -> TemporalSplit:
    interactions, _ = dataset
    return temporal_split(interactions, cfg.split.val_days, cfg.split.test_days)


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory: pytest.TempPathFactory):
    """Прогоняет весь пайплайн (retrieval -> RQ-VAE -> reranker -> evaluate) на мини-конфиге."""
    from recsys.pipelines import evaluate, train_reranker, train_retrieval, train_rqvae

    root = tmp_path_factory.mktemp("tiny")
    cfg = load_config(
        path=None,
        overrides={
            "artifacts_dir": str(root / "art"),
            "data": {"processed_dir": str(root / "data")},
            **SMALL,
            "two_tower": {
                "embed_dim": 16,
                "id_dim": 8,
                "cat_dim": 4,
                "hidden_dim": 16,
                "history_len": 5,
                "batch_size": 64,
                "epochs": 2,
            },
            "index": {"ivf_nlist": 8, "ivf_nprobe": 4, "n_latency_queries": 30},
            "rqvae": {
                "codebook_size": 16,
                "latent_dim": 8,
                "hidden_dim": 16,
                "epochs": 6,
                "batch_size": 64,
                "kmeans_iters": 3,
                "dead_code_every": 2,
            },
            "reranker": {
                "n_candidates": 30,
                "iterations": 20,
                "depth": 3,
                "holdout_frac": 0.3,
                "early_stopping_rounds": 10,
            },
            "evaluate": {"bootstrap_samples": 50, "results_path": str(root / "results.md")},
            "mlflow": {"enabled": False},
        },
    )
    out = {
        "retrieval": train_retrieval.run(cfg),
        "rqvae": train_rqvae.run(cfg),
        "reranker": train_reranker.run(cfg),
        "evaluate": evaluate.run(cfg),
    }
    return cfg, out
