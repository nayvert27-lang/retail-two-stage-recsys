"""Точка входа для датасета: ``load_dataset(cfg)`` -> ``(interactions, items)``.

Синтетический датасет кэшируется в parquet вместе с отпечатком конфига, поэтому изменение
``synthetic.*`` или ``seed`` прозрачно приводит к перегенерации.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pandas as pd

from recsys.config import Config
from recsys.data.schema import validate_interactions, validate_items
from recsys.data.synthetic import generate_synthetic
from recsys.utils import ensure_dir, get_logger

log = get_logger(__name__)


def _fingerprint(cfg: Config) -> str:
    payload = json.dumps({"synthetic": dataclasses.asdict(cfg.synthetic), "seed": cfg.seed})
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def load_dataset(cfg: Config, use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    if cfg.data.source == "retailrocket":
        raise NotImplementedError(
            "The RetailRocket loader is not implemented yet; use data.source: synthetic."
        )
    out = ensure_dir(cfg.data.processed_dir)
    inter_p, items_p, meta_p = (
        out / "interactions.parquet",
        out / "items.parquet",
        out / "meta.json",
    )
    fp = _fingerprint(cfg)
    if use_cache and all(p.exists() for p in (inter_p, items_p, meta_p)):
        if json.loads(meta_p.read_text()).get("fingerprint") == fp:
            return pd.read_parquet(inter_p), pd.read_parquet(items_p)

    log.info("generating synthetic dataset (%s)", fp)
    interactions, items = generate_synthetic(cfg.synthetic, seed=cfg.seed)
    validate_interactions(interactions)
    validate_items(items, interactions)
    interactions.to_parquet(inter_p)
    items.to_parquet(items_p)
    Path(meta_p).write_text(json.dumps({"fingerprint": fp, "n_events": len(interactions)}))
    return interactions, items
