"""Генерирует (или перезагружает) датасет и печатает сводку по сплитам: ``make data``."""

from __future__ import annotations

import argparse

from recsys.config import load_config
from recsys.data.loaders import load_dataset
from recsys.data.split import temporal_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(ap.parse_args().config)
    interactions, items = load_dataset(cfg)
    split = temporal_split(interactions, cfg.split.val_days, cfg.split.test_days)
    print(
        f"{len(interactions):,} events, {interactions['user_id'].nunique():,} users, "
        f"{len(items):,} items -> {cfg.data.processed_dir}"
    )
    print(split.summary())


if __name__ == "__main__":
    main()
