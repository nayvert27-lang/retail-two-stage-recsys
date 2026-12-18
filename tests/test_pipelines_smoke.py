"""Сквозной smoke-тест каждой стадии пайплайна на крошечном конфиге (см. conftest.tiny_run)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def test_retrieval_artifacts(tiny_run) -> None:
    cfg, out = tiny_run
    art = Path(cfg.artifacts_dir)
    for f in (
        "models/two_tower.pt",
        "models/item_embeddings.npy",
        "models/hnsw.faiss",
        "reports/index_benchmark.csv",
        "reports/retrieval_metrics.json",
    ):
        assert (art / f).exists(), f
    m = out["retrieval"]
    assert {"hnsw_recall@50", "hnsw_p95_ms", "popularity_recall@50"} <= set(m)
    assert 0.0 <= m["hnsw_recall@100"] <= 1.0
    assert np.load(art / "models/item_embeddings.npy").shape == (150, 16)


def test_rqvae_artifacts(tiny_run) -> None:
    cfg, out = tiny_run
    art = Path(cfg.artifacts_dir)
    sid = pd.read_parquet(art / "models/semantic_ids.parquet")
    assert list(sid.columns) == ["item_id", "c1", "c2", "c3", "sid_1", "sid_12", "sid_123"]
    assert len(sid) == 150 and sid[["c1", "c2", "c3"]].max().max() < 16
    r = out["rqvae"]
    assert {"relative_recon_error", "utilization_l1", "perplexity_l3"} <= set(r)
    assert json.loads((art / "reports/rqvae_metrics.json").read_text()).keys() == r.keys()


def test_reranker_artifacts(tiny_run) -> None:
    cfg, out = tiny_run
    art = Path(cfg.artifacts_dir) / "models"
    for name in ("reranker_sid", "reranker_nosid"):
        assert (art / f"{name}.cbm").exists() and (art / f"{name}.json").exists()
        assert f"{name}_holdout_ndcg@10" in out["reranker"]
