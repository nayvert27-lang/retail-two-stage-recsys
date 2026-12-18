"""Тонкая обёртка над MLflow: no-op, если ``mlflow.enabled`` выключен (тесты, быстрые запуски)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from recsys.config import Config
from recsys.utils import ensure_dir


class Run:
    """Хэндл, возвращаемый :func:`tracking_run`. Все методы — безопасные no-op, если трекинг
    выключен.
    """

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def log_params(self, params: Mapping[str, Any]) -> None:
        if self.enabled:
            import mlflow

            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        if self.enabled:
            import mlflow

            mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in metrics.items()}, step)

    def log_artifact(self, path: str | Path) -> None:
        if self.enabled and Path(path).exists():
            import mlflow

            mlflow.log_artifact(str(path))


def flatten(prefix: str, obj: Any) -> dict[str, Any]:
    return {f"{prefix}.{k}": v for k, v in dataclasses.asdict(obj).items()}


@contextmanager
def tracking_run(cfg: Config, run_name: str) -> Iterator[Run]:
    if not cfg.mlflow.enabled:
        yield Run(False)
        return
    import mlflow

    ensure_dir(cfg.artifacts_dir)
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    if mlflow.get_experiment_by_name(cfg.mlflow.experiment) is None:
        art = (Path(cfg.artifacts_dir) / "mlartifacts").resolve().as_uri()
        mlflow.create_experiment(cfg.mlflow.experiment, artifact_location=art)
    mlflow.set_experiment(cfg.mlflow.experiment)
    with mlflow.start_run(run_name=run_name):
        yield Run(True)
