"""Обучает RQ-VAE на эмбеддингах товаров Stage 1 и экспортирует Semantic IDs.

    python -m recsys.pipelines.train_rqvae [--config configs/default.yaml]

Требует ``models/item_embeddings.npy`` из ``train_retrieval``. Пишет
``models/rqvae.pt``, ``models/semantic_ids.parquet`` (item_id, c1..cL, sid_1, sid_12, ...)
и ``reports/rqvae_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import normalized_mutual_info_score

from recsys.config import Config, load_config
from recsys.data.loaders import load_dataset
from recsys.data.schema import CATEGORY, ITEM
from recsys.models.rq_vae import (
    RQVAE,
    codebook_stats,
    fit_rqvae,
    save_rqvae,
    semantic_id_prefixes,
)
from recsys.tracking import flatten, tracking_run
from recsys.utils import ensure_dir, get_device, get_logger, set_seed

log = get_logger("train_rqvae")


def cluster_purity(clusters: np.ndarray, labels: np.ndarray) -> float:
    """Доля товаров, чей лейбл совпадает с мажоритарным лейблом их кластера."""
    df = pd.DataFrame({"c": clusters, "y": labels})
    return float(df.groupby("c")["y"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df))


def run(cfg: Config) -> dict[str, float]:
    rq = cfg.rqvae
    set_seed(cfg.seed)
    device = get_device(rq.device)
    out = Path(cfg.artifacts_dir)
    models_dir, reports_dir = ensure_dir(out / "models"), ensure_dir(out / "reports")

    emb_path = models_dir / "item_embeddings.npy"
    if not emb_path.exists():
        raise FileNotFoundError(
            f"{emb_path} not found - run recsys.pipelines.train_retrieval first"
        )
    emb = np.load(emb_path).astype(np.float32)
    _, items = load_dataset(cfg)
    categories = items.sort_values(ITEM)[CATEGORY].to_numpy()

    x = torch.as_tensor(emb, device=device)
    model = RQVAE(emb.shape[1], rq).to(device)

    with tracking_run(cfg, "rq_vae") as run_:
        run_.log_params(flatten("rqvae", rq) | {"seed": cfg.seed, "n_items": len(emb)})

        def on_epoch(s: dict[str, float]) -> None:
            if int(s["epoch"]) % 10 == 0 or int(s["epoch"]) == 1:
                log.info(
                    "epoch %3d  recon %.4f  codebook %.4f  commit %.4f  reset %d",
                    s["epoch"],
                    s["recon"],
                    s["codebook"],
                    s["commit"],
                    s["dead_codes_reset"],
                )
            run_.log_metrics({k: v for k, v in s.items() if k != "epoch"}, step=int(s["epoch"]))

        fit_rqvae(model, x, rq, seed=cfg.seed, on_epoch=on_epoch)

        codes = model.encode_ids(x).cpu()
        recon = model.decode_ids(codes)
        xn, rn = model.normalize(x), model.normalize(recon)
        rel_err = float(((xn - rn) ** 2).sum() / ((xn - xn.mean(0)) ** 2).sum())
        codes_np = codes.numpy()
        prefixes = semantic_id_prefixes(codes_np, rq.codebook_size)

        metrics = {"relative_recon_error": rel_err, **codebook_stats(codes_np, rq.codebook_size)}
        metrics["nmi_level1_vs_category"] = float(
            normalized_mutual_info_score(categories, codes_np[:, 0])
        )
        metrics["purity_level1_vs_category"] = cluster_purity(codes_np[:, 0], categories)
        log.info("metrics: %s", {k: round(v, 4) for k, v in metrics.items()})

        n_levels = codes_np.shape[1]
        sid = pd.DataFrame({ITEM: np.arange(len(codes_np), dtype=np.int32)})
        for lvl in range(n_levels):
            sid[f"c{lvl + 1}"] = codes_np[:, lvl].astype(np.int16)
        for lvl in range(n_levels):
            name = "sid_" + "".join(str(i + 1) for i in range(lvl + 1))
            sid[name] = prefixes[:, lvl]
        sid.to_parquet(models_dir / "semantic_ids.parquet")
        save_rqvae(model.cpu(), models_dir / "rqvae.pt")
        (reports_dir / "rqvae_metrics.json").write_text(json.dumps(metrics, indent=2))
        run_.log_metrics(metrics)
        run_.log_artifact(reports_dir / "rqvae_metrics.json")

    example = sid.iloc[0][[f"c{i + 1}" for i in range(n_levels)]].tolist()
    log.info("example Semantic ID for item 0: %s", example)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
