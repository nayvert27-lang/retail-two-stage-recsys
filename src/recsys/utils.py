"""Небольшие общие утилиты: seed, выбор устройства, логирование, файловая система."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Фиксирует seed в python, numpy и (если установлен) torch для воспроизводимых запусков."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # окружения только для данных
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> str:
    """Возвращает 'cuda' | 'mps' | 'cpu'. ``prefer`` принудительно задаёт устройство, если не
    'auto'.
    """
    if prefer != "auto":
        return prefer
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
