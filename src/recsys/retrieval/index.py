"""Индексы Faiss по L2-нормализованным эмбеддингам товаров (скалярное произведение == cosine).

* ``flat``  - точный brute force (ground truth для ANN recall)
* ``hnsw``  - графовый индекс ``IndexHNSWFlat`` (M, efConstruction, efSearch)
* ``ivf``   - ``IndexIVFFlat`` (nlist крупных ячеек, nprobe просматриваемых ячеек на запрос)

``benchmark_indices`` строит сравнительную таблицу из README: ANN recall относительно точного
поиска, сквозной Recall@K относительно ground truth и латентность p50/p95/p99 для
*одиночного* запроса (один поток, как в онлайн-пути запроса).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from recsys.config import IndexConfig
from recsys.eval.metrics import evaluate_rankings

if sys.platform == "darwin":  # см. recsys/__init__.py: две копии libomp в одном процессе
    import torch

    faiss.omp_set_num_threads(1)
    torch.set_num_threads(1)


def _f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def build_flat(emb: np.ndarray) -> faiss.Index:
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(_f32(emb))
    return index


def build_hnsw(emb: np.ndarray, m: int, ef_construction: int, ef_search: int) -> faiss.Index:
    index = faiss.IndexHNSWFlat(emb.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    index.add(_f32(emb))
    return index


def build_ivf(emb: np.ndarray, nlist: int, nprobe: int) -> faiss.Index:
    nlist = max(1, min(nlist, len(emb)))
    quantizer = faiss.IndexFlatIP(emb.shape[1])
    index = faiss.IndexIVFFlat(quantizer, emb.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(_f32(emb))
    index.add(_f32(emb))
    index.nprobe = min(nprobe, nlist)
    return index


def build_indices(emb: np.ndarray, cfg: IndexConfig) -> dict[str, tuple[faiss.Index, float]]:
    """Строит flat / hnsw / ivf; возвращает ``{name: (index, build_seconds)}``."""
    builders = {
        "flat": lambda: build_flat(emb),
        "hnsw": lambda: build_hnsw(emb, cfg.hnsw_m, cfg.hnsw_ef_construction, cfg.hnsw_ef_search),
        "ivf": lambda: build_ivf(emb, cfg.ivf_nlist, cfg.ivf_nprobe),
    }
    out: dict[str, tuple[faiss.Index, float]] = {}
    for name, build in builders.items():
        t0 = time.perf_counter()
        index = build()
        out[name] = (index, time.perf_counter() - t0)
    return out


def search(index: faiss.Index, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает ``(scores, ids)``; ``ids`` могут содержать -1, если найдено меньше k попаданий."""
    k = min(k, index.ntotal)
    scores, ids = index.search(_f32(queries), k)
    return scores, ids


def drop_seen(
    ids: np.ndarray, seen: Mapping[int, set[int]], user_ids: Sequence[int], k: int
) -> dict[int, np.ndarray]:
    """Top-k по пользователю после удаления паддинга -1 и уже виденных пользователем товаров."""
    out: dict[int, np.ndarray] = {}
    for row, u in enumerate(user_ids):
        banned = seen.get(int(u), set())
        keep = [i for i in ids[row] if i >= 0 and int(i) not in banned]
        out[int(u)] = np.asarray(keep[:k], dtype=np.int64)
    return out


def ann_recall(approx_ids: np.ndarray, exact_ids: np.ndarray, k: int) -> float:
    """Средняя доля точного top-k, которую восстанавливает приближённый top-k."""
    hits = [
        len(set(a[:k].tolist()) & set(e[:k].tolist())) / k
        for a, e in zip(approx_ids, exact_ids, strict=True)
    ]
    return float(np.mean(hits))


def measure_latency(
    index: faiss.Index, queries: np.ndarray, k: int, n_queries: int = 500, warmup: int = 20
) -> dict[str, float]:
    """Латентность одиночного запроса (мс) с одним потоком OpenMP."""
    q = _f32(queries)
    n = min(n_queries, len(q))
    prev = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        for i in range(min(warmup, len(q))):
            index.search(q[i : i + 1], k)
        times = np.empty(n)
        for i in range(n):
            t0 = time.perf_counter()
            index.search(q[i : i + 1], k)
            times[i] = (time.perf_counter() - t0) * 1e3
    finally:
        faiss.omp_set_num_threads(prev)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
    }


def benchmark_indices(
    item_emb: np.ndarray,
    queries: np.ndarray,
    cfg: IndexConfig,
    ks: Sequence[int] = (50, 100),
    query_user_ids: Sequence[int] | None = None,
    truth: Mapping[int, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Одна строка на индекс: время построения, ANN recall относительно точного поиска, опционально
    recall относительно ground truth (нужны ``query_user_ids`` + ``truth``) и перцентили латентности
    одиночного запроса.
    """
    ks = sorted(ks)
    k_max = min(max(ks), len(item_emb))
    indices = build_indices(item_emb, cfg)
    exact_ids = search(indices["flat"][0], queries, k_max)[1]

    rows = []
    for name, (index, build_s) in indices.items():
        ids = search(index, queries, k_max)[1]
        row: dict[str, float | str] = {"index": name, "build_s": build_s}
        for k in ks:
            row[f"ann_recall@{k}"] = ann_recall(ids, exact_ids, min(k, k_max))
        if truth is not None and query_user_ids is not None:
            recs = {int(u): ids[i][ids[i] >= 0] for i, u in enumerate(query_user_ids)}
            gt = evaluate_rankings(recs, truth, ks=ks, metrics=("recall",))
            row.update({f"recall@{k}": gt[f"recall@{k}"] for k in ks})
        row.update(measure_latency(index, queries, k_max, cfg.n_latency_queries))
        rows.append(row)
    return pd.DataFrame(rows)


def save_index(index: faiss.Index, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: str | Path) -> faiss.Index:
    return faiss.read_index(str(path))
