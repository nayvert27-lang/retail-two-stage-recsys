"""Stage 1: обучение Two-Tower только на *train*-окне, затем бенчмарк ANN-индексов.

    python -m recsys.pipelines.train_retrieval [--config configs/default.yaml]

Артефакты (``<artifacts_dir>/``): ``models/two_tower.pt``, ``models/item_embeddings.npy``,
``models/hnsw.faiss``, ``reports/index_benchmark.csv``, ``reports/retrieval_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from recsys.config import Config, load_config
from recsys.data.datasets import (
    build_item_table,
    build_training_examples,
    build_user_inputs,
    make_loader,
)
from recsys.data.loaders import load_dataset
from recsys.data.split import ground_truth, temporal_split
from recsys.eval.baselines import PopularityBaseline
from recsys.eval.metrics import evaluate_rankings
from recsys.models.two_tower import (
    TwoTower,
    embed_items,
    embed_users,
    info_nce_loss,
    save_checkpoint,
)
from recsys.retrieval.index import benchmark_indices, build_indices, save_index
from recsys.tracking import flatten, tracking_run
from recsys.utils import ensure_dir, get_device, get_logger, set_seed

log = get_logger("train_retrieval")


def _exact_topk(user_emb: np.ndarray, item_emb: np.ndarray, k: int) -> np.ndarray:
    scores = torch.as_tensor(user_emb) @ torch.as_tensor(item_emb).T
    return scores.topk(min(k, item_emb.shape[0]), dim=1).indices.numpy()


def run(cfg: Config) -> dict[str, float]:
    tt = cfg.two_tower
    set_seed(cfg.seed)
    device = get_device(tt.device)
    out = ensure_dir(Path(cfg.artifacts_dir))
    models_dir, reports_dir = ensure_dir(out / "models"), ensure_dir(out / "reports")

    interactions, items = load_dataset(cfg)
    split = temporal_split(interactions, cfg.split.val_days, cfg.split.test_days)
    log.info("split: %s", split.summary())

    # --- всё ниже видит только TRAIN-события (ts < val_start) --------------------------
    table = build_item_table(items, split.train, split.val_start, cfg.features)
    examples = build_training_examples(split.train, items, tt.history_len)
    log_q = examples.item_log_q().to(device)
    model = TwoTower(table, tt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tt.lr, weight_decay=tt.weight_decay)
    loader = make_loader(examples, tt.batch_size, seed=cfg.seed)
    log.info("%d training examples, %d batches/epoch", len(examples), len(loader))

    # --- протокол валидации (таргеты из val-окна; в обучении не используются) ----------
    if cfg.split.exclude_seen:
        log.warning("exclude_seen only filters targets here; retrieved lists are not filtered")
    seen = split.train if cfg.split.exclude_seen else None
    truth = ground_truth(split.val, cfg.split.positive_events, exclude_seen=seen)
    val_users = np.array(sorted(truth))
    val_inputs = build_user_inputs(split.train, items, val_users, split.val_start, tt.history_len)
    k_main = tt.eval_ks[0]

    def val_recall() -> float:
        u, v = embed_users(model, val_inputs), embed_items(model)
        recs = dict(zip(val_users.tolist(), _exact_topk(u, v, k_main), strict=True))
        return evaluate_rankings(recs, truth, ks=(k_main,), metrics=("recall",))[f"recall@{k_main}"]

    with tracking_run(cfg, "two_tower") as run_:
        run_.log_params(flatten("two_tower", tt) | {"seed": cfg.seed})
        for epoch in range(1, tt.epochs + 1):
            model.train()
            t0, losses = time.perf_counter(), []
            for x, pos in loader:
                x, pos = x.to(device), pos.to(device)
                u, v = model(x, pos)
                loss = info_nce_loss(
                    u, v, tt.temperature, pos, log_q[pos] if tt.logq_correction else None
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            rec = val_recall()
            log.info(
                "epoch %2d  loss %.4f  val recall@%d %.4f  (%.1fs)",
                epoch,
                np.mean(losses),
                k_main,
                rec,
                time.perf_counter() - t0,
            )
            run_.log_metrics(
                {"train_loss": float(np.mean(losses)), f"val_recall@{k_main}": rec}, step=epoch
            )

        model.cpu()
        save_checkpoint(model, models_dir / "two_tower.pt")
        item_emb = embed_items(model)
        np.save(models_dir / "item_embeddings.npy", item_emb)
        user_emb = embed_users(model, val_inputs)

        # --- бенчмарк Stage 1: popularity vs exact vs ANN ------------------------------
        ks = tt.eval_ks
        pop = PopularityBaseline(exclude_seen=cfg.split.exclude_seen).fit(
            split.train, split.val_start
        )
        metrics: dict[str, float] = {
            f"popularity_{k}": v
            for k, v in evaluate_rankings(
                pop.recommend(val_users.tolist(), max(ks)),
                truth,
                ks=ks,
                metrics=("recall", "hit_rate", "ndcg"),
            ).items()
        }
        bench = benchmark_indices(item_emb, user_emb, cfg.index, ks, val_users.tolist(), truth)
        bench.to_csv(reports_dir / "index_benchmark.csv", index=False)
        for _, r in bench.iterrows():
            metrics |= {f"{r['index']}_{c}": float(r[c]) for c in bench.columns if c != "index"}
        save_index(build_indices(item_emb, cfg.index)["hnsw"][0], models_dir / "hnsw.faiss")
        (reports_dir / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2))
        run_.log_metrics({k: v for k, v in metrics.items() if k != "n_users"})
        run_.log_artifact(reports_dir / "index_benchmark.csv")

    log.info("index benchmark:\n%s", bench.round(4).to_string(index=False))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
