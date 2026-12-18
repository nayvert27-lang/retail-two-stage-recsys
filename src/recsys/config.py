"""Типизированная конфигурация: YAML -> вложенные frozen dataclass-ы.

Неизвестные ключи отклоняются, поэтому опечатки в ``configs/*.yaml`` приводят к явной ошибке,
а не к тихому откату на значения по умолчанию.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml

T = TypeVar("T")

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


@dataclass(frozen=True)
class DataConfig:
    source: Literal["synthetic", "retailrocket"] = "synthetic"
    raw_dir: str = "artifacts/data/raw"
    processed_dir: str = "artifacts/data/processed"


@dataclass(frozen=True)
class SyntheticConfig:
    start_date: str = "2024-01-01"
    n_users: int = 5000
    n_items: int = 2000
    n_parent_categories: int = 8
    n_categories: int = 40
    n_days: int = 90
    latent_dim: int = 16
    mean_events_per_user: float = 40.0
    max_taste_categories: int = 3
    affinity_scale: float = 6.0
    popularity_skew: float = 0.8
    popularity_weight: float = 1.0
    late_user_frac: float = 0.3
    late_item_frac: float = 0.2


@dataclass(frozen=True)
class SplitConfig:
    val_days: int = 14
    test_days: int = 14
    positive_events: tuple[str, ...] = ("view", "cart", "purchase")
    # False (по умолчанию): повторные покупки считаются релевантными (ключевой сценарий ритейла).
    exclude_seen: bool = False


@dataclass(frozen=True)
class FeatureConfig:
    windows_days: tuple[int, ...] = (7, 30)
    half_life_days: float = 14.0
    event_weights: dict[str, float] = field(
        default_factory=lambda: {"view": 1.0, "cart": 3.0, "purchase": 5.0}
    )


@dataclass(frozen=True)
class TwoTowerConfig:
    embed_dim: int = 64  # размер выходного (retrieval) эмбеддинга
    id_dim: int = 64  # размер эмбеддинга item id
    cat_dim: int = 16  # размер эмбеддинга категории
    hidden_dim: int = 128
    history_len: int = 20  # последние N товаров, подаваемых в user tower
    batch_size: int = 1024  # == число in-batch кандидатов
    epochs: int = 6
    lr: float = 2e-3
    weight_decay: float = 1e-6
    temperature: float = 0.07
    logq_correction: bool = True  # поправка смещения популярности для sampled softmax
    id_dropout: float = 0.2  # случайно обнулять эмбеддинг item id (помогает cold items)
    eval_ks: tuple[int, ...] = (50, 100)
    device: str = "cpu"  # cpu | cuda | mps | auto


@dataclass(frozen=True)
class IndexConfig:
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    ivf_nlist: int = 32
    ivf_nprobe: int = 8
    n_latency_queries: int = 500


@dataclass(frozen=True)
class RQVAEConfig:
    n_levels: int = 3
    codebook_size: int = 256
    latent_dim: int = 32
    hidden_dim: int = 128
    beta: float = 0.25  # вес commitment loss
    epochs: int = 300
    batch_size: int = 256
    lr: float = 1e-3
    kmeans_iters: int = 25
    dead_code_every: int = 10  # число эпох между сбросами «мёртвых» кодов (0 — выключено)
    device: str = "cpu"


@dataclass(frozen=True)
class RerankerConfig:
    backend: Literal["catboost", "lightgbm"] = "catboost"
    n_candidates: int = 100  # число кандидатов Stage 1 на пользователя
    holdout_frac: float = 0.2  # доля val-пользователей, отложенных для early stopping
    use_semantic_ids: bool = True
    train_ablation: bool = True  # также обучать модель без Semantic IDs для бенчмарка
    iterations: int = 400
    depth: int = 6
    learning_rate: float = 0.08
    early_stopping_rounds: int = 50
    loss: str = "YetiRank"  # ranking loss в catboost (lightgbm всегда использует lambdarank)
    num_leaves: int = 63  # только для lightgbm
    thread_count: int = -1


@dataclass(frozen=True)
class EvaluateConfig:
    k: int = 10  # отсечка K основных ранжирующих метрик
    bootstrap_samples: int = 1000
    results_path: str = "results.md"


@dataclass(frozen=True)
class MLflowConfig:
    enabled: bool = True
    tracking_uri: str = "sqlite:///artifacts/mlflow.db"
    experiment: str = "recsys-semantic-ids"


@dataclass(frozen=True)
class Config:
    seed: int = 42
    artifacts_dir: str = "artifacts"
    data: DataConfig = field(default_factory=DataConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    two_tower: TwoTowerConfig = field(default_factory=TwoTowerConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    rqvae: RQVAEConfig = field(default_factory=RQVAEConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)


def _coerce(tp: Any, value: Any, path: str) -> Any:
    """Приводит значение из YAML к аннотированному типу ``tp`` (dataclass / tuple / скаляр)."""
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping, got {type(value).__name__}")
        return _build(tp, value, path)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{path}: expected a list, got {type(value).__name__}")
        args = [a for a in typing.get_args(tp) if a is not Ellipsis]
        return tuple(_coerce(args[0], v, f"{path}[]") for v in value)
    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"{path}: expected a mapping, got {type(value).__name__}")
        kt, vt = typing.get_args(tp)
        return {_coerce(kt, k, path): _coerce(vt, v, f"{path}.{k}") for k, v in value.items()}
    if origin is Literal:
        if value not in typing.get_args(tp):
            raise ValueError(f"{path}: {value!r} not in {typing.get_args(tp)}")
        return value
    if origin in (typing.Union, types.UnionType):  # например, ``str | None``
        if value is None:
            return None
        non_none = [a for a in typing.get_args(tp) if a is not type(None)]
        return _coerce(non_none[0], value, path)
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if tp in (int, float, str, bool) and not isinstance(value, tp):
        raise TypeError(f"{path}: expected {tp.__name__}, got {type(value).__name__}")
    return value


def _build(cls: type[T], data: dict[str, Any], path: str = "") -> T:
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - known
    if unknown:
        where = path or "<root>"
        raise ValueError(f"Unknown config keys in {where}: {sorted(unknown)}")
    kwargs = {k: _coerce(hints[k], v, f"{path}.{k}".lstrip(".")) for k, v in data.items()}
    return cls(**kwargs)


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    path: str | Path | None = DEFAULT_CONFIG_PATH,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """Загружает конфиг. ``path=None`` даёт значения по умолчанию; ``overrides`` — вложенный dict,
    накладываемый поверх YAML (удобно в тестах: ``{"synthetic": {"n_users": 200}}``).
    """
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    if overrides:
        raw = _deep_update(raw, overrides)
    cfg = _build(Config, raw)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    s, sp = cfg.synthetic, cfg.split
    if sp.val_days <= 0 or sp.test_days <= 0:
        raise ValueError("split.val_days and split.test_days must be positive")
    if s.n_days <= sp.val_days + sp.test_days:
        raise ValueError("synthetic.n_days must exceed split.val_days + split.test_days")
    if s.n_categories < s.n_parent_categories:
        raise ValueError("synthetic.n_categories must be >= n_parent_categories")
    if s.n_items < s.n_categories:
        raise ValueError("synthetic.n_items must be >= n_categories")
    if cfg.rqvae.n_levels < 1 or cfg.rqvae.codebook_size < 2:
        raise ValueError("rqvae needs n_levels >= 1 and codebook_size >= 2")
    unknown = set(sp.positive_events) - set(cfg.features.event_weights)
    if unknown:
        raise ValueError(f"split.positive_events not in features.event_weights: {sorted(unknown)}")
