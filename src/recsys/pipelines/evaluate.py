"""Сквозной бенчмарк на отложенном *test*-окне.

    python -m recsys.pipelines.evaluate [--config configs/default.yaml]

Сравниваемые системы (одни и те же пользователи, таргеты и пул кандидатов):
  1. Popularity baseline (события < test_start)
  2. Только Two-Tower retrieval (top-K по retrieval score)
  3. Two-stage: Two-Tower -> reranker без Semantic IDs   (абляция)
  4. Two-stage: Two-Tower -> reranker с Semantic IDs

Retriever остаётся замороженным (обучен только на train). История пользователей и все признаки
reranker обновляются до ``as_of = test_start`` (события train + val). Пишет ``results.md``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.artifacts import load_stage1, models_dir, reports_dir
from recsys.config import Config, load_config
from recsys.data.loaders import load_dataset
from recsys.data.schema import USER
from recsys.data.split import ground_truth, temporal_split
from recsys.eval.baselines import PopularityBaseline
from recsys.eval.metrics import bootstrap_ci, paired_bootstrap_diff, per_user_scores
from recsys.models.reranker import FeatureStore, Reranker, rank_candidates, sort_for_ranking
from recsys.pipelines.train_reranker import variant_name
from recsys.retrieval.candidates import generate_candidates
from recsys.tracking import tracking_run
from recsys.utils import get_logger, set_seed

log = get_logger("evaluate")

SYSTEMS = {
    "popularity": "Popularity baseline",
    "two_tower": "Two-Tower retrieval (HNSW)",
    "reranker_nosid": "Two-stage + CatBoost reranker, no Semantic IDs",
    "reranker_sid": "Two-stage + reranker with Semantic IDs",
}
HEADLINE = ("ndcg", "map", "hit_rate", "recall")


def _system_names(cfg: Config) -> dict[str, str]:
    names = dict(SYSTEMS)
    if cfg.reranker.backend == "lightgbm":
        names = {k: v.replace("CatBoost", "LightGBM") for k, v in names.items()}
    return names


def render_results(
    table: pd.DataFrame,
    diffs: pd.DataFrame,
    setup: Mapping[str, object],
    index_bench: pd.DataFrame | None,
    rqvae: Mapping[str, float] | None,
    importance: pd.Series | None,
    k: int,
) -> str:
    """Markdown-отчёт (без I/O, чтобы его можно было покрыть unit-тестом)."""
    lines = ["# Benchmark results (test window)", ""]
    lines += [f"- {key}: {val}" for key, val in setup.items()]
    lines += ["", f"## Ranking quality @ {k} (mean over users, 95% bootstrap CI)", ""]
    lines += [table.to_markdown(index=False), ""]
    lines += ["## Paired differences (mean over the same users, 95% bootstrap CI)", ""]
    lines += [diffs.to_markdown(index=False), ""]
    if index_bench is not None:
        lines += ["## Stage-1 ANN indices (val window, single-query latency, 1 thread)", ""]
        lines += [index_bench.round(4).to_markdown(index=False), ""]
    if rqvae is not None:
        lines += ["## RQ-VAE Semantic IDs", ""]
        lines += [pd.Series(rqvae, name="value").round(4).to_frame().to_markdown(), ""]
    if importance is not None:
        lines += ["## Reranker top-10 feature importances (with Semantic IDs)", ""]
        lines += [importance.head(10).round(4).rename("importance").to_frame().to_markdown(), ""]
    return "\n".join(lines)


def _fmt(mean: float, lo: float, hi: float) -> str:
    return f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"


def run(cfg: Config) -> dict[str, float]:
    set_seed(cfg.seed)
    ev, rr, k = cfg.evaluate, cfg.reranker, cfg.evaluate.k
    names = _system_names(cfg)
    interactions, items = load_dataset(cfg)
    split = temporal_split(interactions, cfg.split.val_days, cfg.split.test_days)
    stage1 = load_stage1(cfg, need_semantic_ids=True)

    history = pd.concat([split.train, split.val], ignore_index=True)  # всё, что < test_start
    exclude = history if cfg.split.exclude_seen else None
    truth = ground_truth(split.test, cfg.split.positive_events, exclude_seen=exclude)
    users = np.array(sorted(truth))
    log.info("test: %d users with targets", len(users))

    # ---- общий пул кандидатов (замороженный retriever, обновлённая история) -----------------
    cands = generate_candidates(
        stage1.model,
        stage1.index,
        items,
        history,
        users,
        split.test_start,
        rr.n_candidates,
        exclude_seen=cfg.split.exclude_seen,
    )
    ks = sorted({k, 50, rr.n_candidates})
    cands_sorted = sort_for_ranking(cands.assign(ret_rank=cands["rank"]))

    # ---- ранжирования по системам (каждое глубиной до n_candidates) ---------------------
    recs: dict[str, dict[int, np.ndarray]] = {}
    pop = PopularityBaseline(exclude_seen=cfg.split.exclude_seen).fit(history, split.test_start)
    recs["popularity"] = pop.recommend(users.tolist(), rr.n_candidates)
    recs["two_tower"] = rank_candidates(
        cands_sorted, -cands_sorted["ret_rank"].to_numpy(dtype=float), rr.n_candidates
    )
    importance = None
    for use_sid in (False, True):
        name = variant_name(use_sid)
        path = models_dir(cfg) / name
        if not path.with_suffix(".json").exists():
            log.warning("%s not found, skipping", name)
            continue
        model = Reranker.load(path, rr)
        store = FeatureStore(
            history,
            items,
            split.test_start,
            cfg.features,
            semantic_ids=stage1.semantic_ids if use_sid else None,
        )
        feats = store.build(cands_sorted)
        recs[name] = rank_candidates(feats, model.predict(feats), rr.n_candidates)
    imp_path = reports_dir(cfg) / "reranker_sid_importance.csv"
    if imp_path.exists():
        importance = pd.read_csv(imp_path, index_col=0)["importance"]

    # ---- метрики ---------------------------------------------------------------------------
    per_user: dict[str, dict[str, np.ndarray]] = {}
    for sys_key, r in recs.items():
        users_eval, per_user[sys_key] = per_user_scores(r, truth, ks=ks, metrics=HEADLINE)
        assert users_eval == users.tolist()

    rows, flat = [], {}
    for sys_key, scores in per_user.items():
        row: dict[str, object] = {"System": names[sys_key]}
        for m, label in (("ndcg", "NDCG"), ("map", "MAP"), ("hit_rate", "HitRate")):
            v = scores[f"{m}@{k}"]
            row[f"{label}@{k}"] = _fmt(v.mean(), *bootstrap_ci(v, ev.bootstrap_samples, cfg.seed))
        for kk in sorted({k, 50, rr.n_candidates}):
            row[f"Recall@{kk}"] = f"{scores[f'recall@{kk}'].mean():.4f}"
        rows.append(row)
        for name, v in scores.items():
            flat[f"{sys_key}_{name}"] = float(v.mean())
    table = pd.DataFrame(rows)

    def diff_row(a: str, b: str, label: str) -> dict[str, object] | None:
        if a not in per_user or b not in per_user:
            return None
        out: dict[str, object] = {"Comparison": label}
        for m, nice in (("ndcg", "NDCG"), ("map", "MAP"), ("hit_rate", "HitRate")):
            d = paired_bootstrap_diff(
                per_user[a][f"{m}@{k}"], per_user[b][f"{m}@{k}"], ev.bootstrap_samples, cfg.seed
            )
            out[f"Δ{nice}@{k}"] = _fmt(*d)
        return out

    diff_rows = [
        diff_row("two_tower", "popularity", "Two-Tower − Popularity"),
        diff_row("reranker_sid", "two_tower", "Reranker (+SID) − Two-Tower"),
        diff_row("reranker_sid", "reranker_nosid", "Reranker (+SID) − Reranker (no SID)"),
    ]
    diffs = pd.DataFrame([d for d in diff_rows if d])

    pos_in_pool = add_hit_ceiling(cands, truth)
    flat["candidate_users_with_positive"] = pos_in_pool
    setup = {
        "Data": f"synthetic retail, seed {cfg.seed}; {len(interactions):,} events, "
        f"{interactions[USER].nunique():,} users, {len(items):,} items",
        "Windows": f"train {len(split.train):,} events | val {len(split.val):,} "
        f"({cfg.split.val_days} d) | test {len(split.test):,} ({cfg.split.test_days} d)",
        "Test users evaluated": f"{len(users):,} (repeat purchases "
        f"{'excluded' if cfg.split.exclude_seen else 'counted as relevant'})",
        "Candidate pool": f"top-{rr.n_candidates} from HNSW; "
        f"{pos_in_pool:.1%} of users have ≥1 relevant item in the pool",
        "Reranker": f"{rr.backend} ({rr.loss if rr.backend == 'catboost' else 'lambdarank'}), "
        "trained on val-window candidates only",
    }
    rq_path, idx_path = (
        reports_dir(cfg) / "rqvae_metrics.json",
        reports_dir(cfg) / "index_benchmark.csv",
    )
    rqvae = json.loads(rq_path.read_text()) if rq_path.exists() else None
    index_bench = pd.read_csv(idx_path) if idx_path.exists() else None
    md = render_results(table, diffs, setup, index_bench, rqvae, importance, k)

    for path in (Path(ev.results_path), reports_dir(cfg) / "results.md"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md)
    table.to_csv(reports_dir(cfg) / "benchmark.csv", index=False)
    log.info("\n%s", table.to_string(index=False))

    with tracking_run(cfg, "evaluate_test") as run_:
        run_.log_params({"k": k, "n_test_users": len(users), "backend": rr.backend})
        run_.log_metrics(flat)
        run_.log_artifact(Path(ev.results_path))
        run_.log_artifact(reports_dir(cfg) / "benchmark.csv")
    return flat


def add_hit_ceiling(cands: pd.DataFrame, truth: Mapping[int, np.ndarray]) -> float:
    """Доля пользователей хотя бы с одним релевантным товаром в пуле кандидатов (потолок recall)."""
    pool = cands.groupby(USER)["item_id"].apply(set).to_dict()
    hits = [bool(pool.get(u, set()) & set(t.tolist())) for u, t in truth.items()]
    return float(np.mean(hits))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
