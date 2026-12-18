"""Stage 2: обучение GBDT-reranker строго на кандидатах *val-окна*.

    python -m recsys.pipelines.train_reranker [--config configs/default.yaml]

Протокол (против утечек, см. README):
  * retriever Stage 1 обучен только на ``ts < val_start``;
  * для каждого val-пользователя генерируем top-K кандидатов этим retriever по истории
    ``ts < val_start`` и строим признаки ``as_of=val_start``;
  * лейблы берутся из val-окна (``val_start <= ts < test_start``) — события, которых
    retriever и признаки никогда не видели;
  * для early stopping используется отложенная часть val-пользователей (по пользователям).
    Test не затрагивается.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from recsys.artifacts import load_stage1, models_dir, reports_dir
from recsys.config import Config, load_config
from recsys.data.loaders import load_dataset
from recsys.data.schema import USER
from recsys.data.split import ground_truth, temporal_split
from recsys.eval.baselines import PopularityBaseline
from recsys.eval.metrics import evaluate_rankings
from recsys.models.reranker import (
    FeatureStore,
    Reranker,
    add_labels,
    feature_columns,
    rank_candidates,
    sort_for_ranking,
)
from recsys.retrieval.candidates import generate_candidates
from recsys.tracking import flatten, tracking_run
from recsys.utils import ensure_dir, get_logger, set_seed

log = get_logger("train_reranker")

K_EVAL = 10


def variant_name(use_sid: bool) -> str:
    return "reranker_sid" if use_sid else "reranker_nosid"


def run(cfg: Config) -> dict[str, float]:
    set_seed(cfg.seed)
    rr = cfg.reranker
    ensure_dir(models_dir(cfg))
    ensure_dir(reports_dir(cfg))
    interactions, items = load_dataset(cfg)
    split = temporal_split(interactions, cfg.split.val_days, cfg.split.test_days)
    stage1 = load_stage1(cfg, need_semantic_ids=True)

    # ---- обучающий датафрейм val-окна: кандидаты от retriever, обученного только на TRAIN ---
    exclude = split.train if cfg.split.exclude_seen else None
    truth = ground_truth(split.val, cfg.split.positive_events, exclude_seen=exclude)
    users = np.array(sorted(truth))
    cands = generate_candidates(
        stage1.model,
        stage1.index,
        items,
        split.train,
        users,
        split.val_start,
        rr.n_candidates,
        exclude_seen=cfg.split.exclude_seen,
    )
    log.info("val: %d users x <=%d candidates = %d rows", len(users), rr.n_candidates, len(cands))

    rng = np.random.default_rng(cfg.seed)
    shuffled = rng.permutation(users)
    n_hold = max(1, int(round(rr.holdout_frac * len(users))))
    hold_users, fit_users = set(shuffled[:n_hold].tolist()), set(shuffled[n_hold:].tolist())

    metrics: dict[str, float] = {}
    variants = [True] + ([False] if rr.train_ablation else [])
    if not rr.use_semantic_ids:
        variants = [False]
    with tracking_run(cfg, f"reranker_{rr.backend}") as run_:
        run_.log_params(flatten("reranker", rr) | {"seed": cfg.seed})
        for use_sid in variants:
            name = variant_name(use_sid)
            store = FeatureStore(
                split.train,
                items,
                split.val_start,
                cfg.features,
                semantic_ids=stage1.semantic_ids if use_sid else None,
            )
            frame = add_labels(store.build(cands), truth)
            frame = sort_for_ranking(frame)
            feats, cats = feature_columns(
                use_sid, tuple(cfg.features.event_weights), cfg.features.windows_days
            )

            has_pos = frame.groupby(USER)["label"].transform("max") > 0  # иначе сигнала нет
            fit_df = frame[frame[USER].isin(fit_users) & has_pos]
            val_df = frame[frame[USER].isin(hold_users) & has_pos]
            log.info(
                "[%s] %d features; fit %d groups / holdout %d groups",
                name,
                len(feats),
                fit_df[USER].nunique(),
                val_df[USER].nunique(),
            )
            model = Reranker(rr, feats, cats, seed=cfg.seed).fit(fit_df, val_df)
            model.save(models_dir(cfg) / name)

            # метрики на holdout (все holdout-пользователи, включая тех, у кого нет позитивных
            # кандидатов)
            hold_frame = frame[frame[USER].isin(hold_users)]
            hold_truth = {u: v for u, v in truth.items() if u in hold_users}
            recs = rank_candidates(hold_frame, model.predict(hold_frame), K_EVAL)
            m = evaluate_rankings(
                recs, hold_truth, ks=(K_EVAL,), metrics=("recall", "hit_rate", "ndcg", "map")
            )
            metrics |= {f"{name}_holdout_{k}": v for k, v in m.items()}
            metrics[f"{name}_best_iteration"] = float(model.best_iteration)
            imp = model.feature_importance()
            log.info(
                "[%s] holdout %s | top features: %s",
                name,
                {k: round(v, 4) for k, v in m.items() if "@" in k},
                imp.head(6).round(3).to_dict(),
            )
            imp.to_csv(reports_dir(cfg) / f"{name}_importance.csv", header=["importance"])
            run_.log_metrics({k: v for k, v in metrics.items() if k.startswith(name)})

        # референсные точки на тех же holdout-пользователях
        # (у всех вариантов одни и те же кандидаты, поэтому в качестве референса подходит последний
        # frame)
        hold_truth = {u: v for u, v in truth.items() if u in hold_users}
        hold_frame = frame[frame[USER].isin(hold_users)]
        ret = rank_candidates(hold_frame, -hold_frame["ret_rank"].to_numpy(), K_EVAL)
        pop = PopularityBaseline(exclude_seen=cfg.split.exclude_seen).fit(
            split.train, split.val_start
        )
        pop_recs = pop.recommend(sorted(hold_users), K_EVAL)
        for label, r in (("two_tower", ret), ("popularity", pop_recs)):
            m = evaluate_rankings(r, hold_truth, ks=(K_EVAL,), metrics=("ndcg", "map", "hit_rate"))
            metrics |= {f"{label}_holdout_{k}": v for k, v in m.items()}
        run_.log_metrics({k: v for k, v in metrics.items() if not k.startswith("reranker")})

    out = reports_dir(cfg) / "reranker_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    log.info("holdout summary: %s", {k: round(v, 4) for k, v in metrics.items() if "ndcg" in k})
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
