"""Загрузка обученных артефактов Stage 1 / Semantic IDs, общих для пайплайнов и сервиса."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import pandas as pd

from recsys.config import Config
from recsys.models.two_tower import TwoTower, load_checkpoint
from recsys.retrieval.index import load_index


@dataclass
class Stage1:
    model: TwoTower
    index: faiss.Index
    semantic_ids: pd.DataFrame | None


def models_dir(cfg: Config) -> Path:
    return Path(cfg.artifacts_dir) / "models"


def reports_dir(cfg: Config) -> Path:
    return Path(cfg.artifacts_dir) / "reports"


def load_stage1(cfg: Config, need_semantic_ids: bool = True) -> Stage1:
    d = models_dir(cfg)
    for name, hint in (("two_tower.pt", "train_retrieval"), ("hnsw.faiss", "train_retrieval")):
        if not (d / name).exists():
            raise FileNotFoundError(f"{d / name} missing - run recsys.pipelines.{hint} first")
    sid = None
    sid_path = d / "semantic_ids.parquet"
    if need_semantic_ids:
        if not sid_path.exists():
            raise FileNotFoundError(f"{sid_path} missing - run recsys.pipelines.train_rqvae first")
        sid = pd.read_parquet(sid_path)
    return Stage1(load_checkpoint(d / "two_tower.pt"), load_index(d / "hnsw.faiss"), sid)
