from __future__ import annotations

import numpy as np
import pytest

from recsys.config import IndexConfig
from recsys.retrieval.index import (
    ann_recall,
    benchmark_indices,
    build_flat,
    build_hnsw,
    build_indices,
    build_ivf,
    drop_seen,
    load_index,
    measure_latency,
    save_index,
    search,
)


@pytest.fixture(scope="module")
def vectors() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    items = rng.normal(size=(3000, 32)).astype(np.float32)
    queries = rng.normal(size=(200, 32)).astype(np.float32)
    items /= np.linalg.norm(items, axis=1, keepdims=True)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return items, queries


def test_flat_matches_numpy_brute_force(vectors) -> None:
    items, queries = vectors
    _, ids = search(build_flat(items), queries, 10)
    expected = np.argsort(-(queries @ items.T), axis=1)[:, :10]
    np.testing.assert_array_equal(ids, expected)


def test_hnsw_recall_vs_exact(vectors) -> None:
    items, queries = vectors
    exact = search(build_flat(items), queries, 50)[1]
    approx = search(build_hnsw(items, m=32, ef_construction=200, ef_search=128), queries, 50)[1]
    assert ann_recall(approx, exact, 50) >= 0.9


def test_ivf_recall_grows_with_nprobe_and_is_exact_when_probing_all(vectors) -> None:
    items, queries = vectors
    exact = search(build_flat(items), queries, 20)[1]
    low = ann_recall(search(build_ivf(items, 32, 1), queries, 20)[1], exact, 20)
    high = ann_recall(search(build_ivf(items, 32, 8), queries, 20)[1], exact, 20)
    full = ann_recall(search(build_ivf(items, 32, 32), queries, 20)[1], exact, 20)
    assert low < high <= full
    assert full == pytest.approx(1.0)


def test_scores_are_sorted_descending_and_cosine(vectors) -> None:
    items, queries = vectors
    scores, ids = search(build_hnsw(items, 16, 100, 64), queries[:5], 10)
    assert (np.diff(scores, axis=1) <= 1e-6).all()
    np.testing.assert_allclose(scores[:, 0], (queries[:5] * items[ids[:, 0]]).sum(1), atol=1e-5)


def test_ann_recall_hand_computed() -> None:
    approx = np.array([[1, 2, 3, 4]])
    exact = np.array([[1, 2, 9, 8]])
    assert ann_recall(approx, exact, 4) == 0.5
    assert ann_recall(approx, exact, 2) == 1.0


def test_k_larger_than_index_is_clamped(vectors) -> None:
    items, queries = vectors
    _, ids = search(build_flat(items[:10]), queries[:2], 50)
    assert ids.shape == (2, 10)


def test_latency_percentiles_are_ordered_and_positive(vectors) -> None:
    items, queries = vectors
    lat = measure_latency(build_hnsw(items, 16, 100, 64), queries, 50, n_queries=100)
    assert 0 < lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]


def test_benchmark_table_structure(vectors) -> None:
    items, queries = vectors
    cfg = IndexConfig(ivf_nlist=16, ivf_nprobe=4, n_latency_queries=50)
    truth = {i: np.argsort(-(queries[i] @ items.T))[:30] for i in range(len(queries))}
    df = benchmark_indices(
        items, queries, cfg, ks=(10, 50), query_user_ids=range(len(queries)), truth=truth
    )
    assert list(df["index"]) == ["flat", "hnsw", "ivf"]
    assert {
        "build_s",
        "ann_recall@10",
        "ann_recall@50",
        "recall@10",
        "recall@50",
        "p50_ms",
        "p95_ms",
        "p99_ms",
    } <= set(df.columns)
    flat = df.set_index("index").loc["flat"]
    assert flat["ann_recall@50"] == 1.0
    assert flat["recall@50"] == pytest.approx(1.0)  # truth — точный top-30 из 50
    hnsw = df.set_index("index").loc["hnsw"]
    assert hnsw["recall@50"] >= 0.9


def test_build_indices_names(vectors) -> None:
    items, _ = vectors
    built = build_indices(items, IndexConfig(ivf_nlist=16, ivf_nprobe=4))
    assert set(built) == {"flat", "hnsw", "ivf"}
    assert all(idx.ntotal == len(items) for idx, _ in built.values())


def test_drop_seen_filters_padding_and_seen_items() -> None:
    ids = np.array([[5, 1, 7, 3, -1], [2, 4, -1, -1, -1]])
    out = drop_seen(ids, {10: {1, 3}}, [10, 11], k=2)
    assert out[10].tolist() == [5, 7]
    assert out[11].tolist() == [2, 4]


def test_save_and_load_roundtrip(vectors, tmp_path) -> None:
    items, queries = vectors
    index = build_hnsw(items, 16, 100, 64)
    save_index(index, tmp_path / "x" / "hnsw.faiss")
    loaded = load_index(tmp_path / "x" / "hnsw.faiss")
    np.testing.assert_array_equal(search(index, queries, 5)[1], search(loaded, queries, 5)[1])
