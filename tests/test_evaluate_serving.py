from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recsys.pipelines.evaluate import SYSTEMS, render_results
from recsys.serving.app import create_app


def test_results_report_is_written_with_all_systems(tiny_run) -> None:
    cfg, out = tiny_run
    md = Path(cfg.evaluate.results_path).read_text()
    assert "# Benchmark results (test window)" in md
    for label in SYSTEMS.values():
        assert label.replace("CatBoost ", "CatBoost ") in md
    for key in ("popularity", "two_tower", "reranker_nosid", "reranker_sid"):
        for m in ("ndcg@10", "map@10", "hit_rate@10", "recall@50"):
            assert 0.0 <= out["evaluate"][f"{key}_{m}"] <= 1.0
    # вложенные метрики: recall может только расти с глубиной
    assert out["evaluate"]["two_tower_recall@10"] <= out["evaluate"]["two_tower_recall@50"]
    # reranker лишь переупорядочивает пул: recall на глубине пула совпадает с retrieval
    depth = cfg.reranker.n_candidates
    assert out["evaluate"][f"reranker_sid_recall@{depth}"] == pytest.approx(
        out["evaluate"][f"two_tower_recall@{depth}"]
    )


def test_render_results_sections() -> None:
    table = pd.DataFrame({"System": ["a"], "NDCG@10": ["0.1 [0.0, 0.2]"]})
    md = render_results(
        table,
        pd.DataFrame({"Comparison": ["x"]}),
        {"Data": "d"},
        None,
        {"relative_recon_error": 0.1},
        pd.Series({"f": 1.0}),
        10,
    )
    assert "## Ranking quality @ 10" in md and "RQ-VAE" in md and "feature importances" in md


@pytest.fixture(scope="module")
def client(tiny_run):
    cfg, _ = tiny_run
    import yaml

    from recsys.config import Config  # noqa: F401  (config is rebuilt from the fixture)

    path = Path(cfg.artifacts_dir) / "serve.yaml"
    import dataclasses

    path.write_text(yaml.safe_dump(dataclasses.asdict(cfg)))
    with TestClient(create_app(str(path))) as c:
        yield c


def test_health(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["reranker_backend"] == "catboost"
    assert body["n_items"] == 150


def test_recommend_returns_ranked_unique_items_with_semantic_ids(client) -> None:
    r = client.get("/recommend", params={"user_id": 5, "k": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] == "reranker" and len(body["items"]) == 7
    ids = [i["item_id"] for i in body["items"]]
    assert len(set(ids)) == 7
    scores = [i["score"] for i in body["items"]]
    assert scores == sorted(scores, reverse=True)
    assert all(len(i["semantic_id"]) == 3 for i in body["items"])
    assert client.get("/recommend", params={"user_id": 5, "k": 7}).json()["items"] == body["items"]


def test_cold_start_user_falls_back_to_popularity(client) -> None:
    body = client.get("/recommend", params={"user_id": 10_000_000, "k": 5}).json()
    assert body["strategy"] == "popularity_cold_start" and len(body["items"]) == 5


@pytest.mark.parametrize(
    "params",
    [
        {"user_id": 1, "k": 0},
        {"user_id": 1, "k": 101},
        {"user_id": 1, "k": 31},
        {"user_id": -1},
        {},
    ],
)
def test_invalid_requests_are_rejected(client, params) -> None:
    assert client.get("/recommend", params=params).status_code == 422
