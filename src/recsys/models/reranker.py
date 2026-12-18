"""Stage 2: GBDT-reranker поверх кандидатов Stage 1.

``FeatureStore`` фиксирует всё, что известно *на момент* отсечки (таблицы пользователей /
товаров / affinity / истории user-item / affinity по Semantic IDs — всё по событиям с
``ts < as_of``) и превращает датафрейм кандидатов ``[user_id, item_id, score, rank]``
в признаки модели. ``Reranker`` оборачивает CatBoost (YetiRank) или LightGBM (lambdarank)
в единый интерфейс.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.config import FeatureConfig, RerankerConfig
from recsys.data.features import (
    build_item_features,
    build_user_category_affinity,
    build_user_features,
)
from recsys.data.schema import CATEGORY, DAY, EVENT, ITEM, PARENT, PRICE, TS, USER

SID_COLS = ["sid_1", "sid_12", "sid_123"]
SID_AFFINITY_COLS = [
    "sid_1",
    "sid_12",
]  # достаточно крупные префиксы, чтобы агрегировать по истории

_USER_CAT_FEATURES = ["u_top_cat"]
_ITEM_CAT_FEATURES = [CATEGORY, PARENT]


class FeatureStore:
    """Таблицы признаков «на момент времени». ``build`` векторизован (батч) и дёшев для одного
    пользователя (serving): каждый поиск — это hash-reindex по MultiIndex (user, key).
    """

    def __init__(
        self,
        history: pd.DataFrame,
        items: pd.DataFrame,
        as_of: int,
        cfg: FeatureConfig,
        semantic_ids: pd.DataFrame | None = None,
    ) -> None:
        self.as_of = int(as_of)
        self.cfg = cfg
        self.use_sid = semantic_ids is not None
        hist = history[history[TS] < as_of]

        self.user_feats = build_user_features(hist, items, as_of, cfg)
        self.item_feats = build_item_features(hist, items, as_of, cfg)
        aff = build_user_category_affinity(hist, items, as_of, cfg)
        self.cat_affinity = aff.set_index([USER, CATEGORY])["affinity"]

        w = hist[EVENT].map(cfg.event_weights).astype(float)
        ui = hist.assign(_w=w, _buy=(hist[EVENT] == "purchase").astype(int))
        self.user_item = ui.groupby([USER, ITEM]).agg(
            ui_n_events=(TS, "size"), ui_n_purchases=("_buy", "sum"), ui_last_ts=(TS, "max")
        )

        self.sid: pd.DataFrame | None = None
        self.sid_share: dict[str, pd.Series] = {}
        if semantic_ids is not None:
            self.sid = semantic_ids.set_index(ITEM)[SID_COLS]
            h = ui.merge(semantic_ids[[ITEM, *SID_AFFINITY_COLS]], on=ITEM, how="left")
            total = h.groupby(USER)["_w"].sum()
            for col in SID_AFFINITY_COLS:
                per = h.groupby([USER, col])["_w"].sum()
                self.sid_share[col] = per / per.index.get_level_values(USER).map(total).to_numpy()

    # ------------------------------------------------------------------ признаки
    def build(self, cands: pd.DataFrame) -> pd.DataFrame:
        """Признаки для ``cands`` (``user_id, item_id, score, rank``); столбцы id сохраняются."""
        df = cands[[USER, ITEM, "score", "rank"]].reset_index(drop=True).copy()
        df = df.rename(columns={"score": "ret_score", "rank": "ret_rank"})
        df["ret_score_gap"] = df["ret_score"] - df.groupby(USER)["ret_score"].transform("max")

        df = df.join(self.user_feats, on=USER)
        df = df.join(self.item_feats, on=ITEM)
        for c in [c for c in df.columns if c.startswith("u_n_")]:
            df[c] = df[c].fillna(0)  # cold users
        df["u_top_cat"] = df["u_top_cat"].fillna(-1).astype("int32")

        pair = pd.MultiIndex.from_frame(df[[USER, ITEM]])
        ui = self.user_item.reindex(pair)
        df["ui_n_events"] = ui["ui_n_events"].fillna(0).to_numpy()
        df["ui_n_purchases"] = ui["ui_n_purchases"].fillna(0).to_numpy()
        df["ui_days_since_last"] = ((self.as_of - ui["ui_last_ts"]) / DAY).to_numpy()

        cat_pair = pd.MultiIndex.from_frame(df[[USER, CATEGORY]])
        df["u_cat_affinity"] = self.cat_affinity.reindex(cat_pair).fillna(0.0).to_numpy()
        df["cat_match"] = (df["u_top_cat"] == df[CATEGORY]).astype("int8")

        if self.sid is not None:
            df = df.join(self.sid, on=ITEM)
            for col in SID_COLS:  # cold / неизвестные товары -> -1
                df[col] = df[col].fillna(-1).astype("int64")
            for col in SID_AFFINITY_COLS:
                key = pd.MultiIndex.from_frame(df[[USER, col]])
                share = self.sid_share[col].reindex(key).fillna(0.0).to_numpy()
                df[f"u_{col}_share"] = share
        return df


def feature_columns(
    use_sid: bool,
    event_types: Sequence[str] = ("view", "cart", "purchase"),
    windows: Sequence[int] = (7, 30),
) -> tuple[list[str], list[str]]:
    """``(все столбцы признаков, категориальные столбцы)`` в фиксированном порядке."""
    user = (
        ["u_n_events", "u_n_unique_items", "u_n_unique_cats", "u_recency_days", "u_tenure_days"]
        + [f"u_n_{e}" for e in event_types]
        + [f"u_n_events_{w}d" for w in windows]
        + ["u_top_cat", "u_top_cat_share", "u_cat_entropy"]
    )
    item = (
        [CATEGORY, PARENT, PRICE, "i_pop_total", "i_n_users", "i_recency_days", "i_age_days"]
        + [f"i_pop_{w}d" for w in windows]
        + ["i_purchase_rate", "i_pop_rank_pct", "i_cat_pop_share", "i_price_rel_cat"]
    )
    cross = [
        "ret_score",
        "ret_rank",
        "ret_score_gap",
        "ui_n_events",
        "ui_n_purchases",
        "ui_days_since_last",
        "u_cat_affinity",
        "cat_match",
    ]
    feats = user + item + cross
    cats = _USER_CAT_FEATURES + _ITEM_CAT_FEATURES
    if use_sid:
        feats += SID_COLS + [f"u_{c}_share" for c in SID_AFFINITY_COLS]
        cats += SID_COLS
    return feats, cats


def add_labels(df: pd.DataFrame, truth: dict[int, np.ndarray]) -> pd.DataFrame:
    """Бинарный лейбл релевантности: кандидат входит в целевое множество пользователя."""
    pairs = pd.MultiIndex.from_arrays(
        [
            np.repeat(list(truth), [len(v) for v in truth.values()]),
            np.concatenate(list(truth.values())) if truth else np.empty(0, dtype=np.int64),
        ]
    )
    out = df.copy()
    out["label"] = pd.MultiIndex.from_frame(out[[USER, ITEM]]).isin(pairs).astype("int8")
    return out


def sort_for_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Группы должны быть непрерывными для ранжирования в CatBoost / LightGBM."""
    return df.sort_values([USER, "ret_rank"], kind="stable").reset_index(drop=True)


def rank_candidates(df: pd.DataFrame, scores: np.ndarray, k: int) -> dict[int, np.ndarray]:
    """Top-``k`` товаров на пользователя по скору модели (при равенстве — выше retrieval rank)."""
    tmp = pd.DataFrame(
        {
            USER: df[USER].to_numpy(),
            ITEM: df[ITEM].to_numpy(),
            "s": scores,
            "r": df["ret_rank"].to_numpy(),
        }
    ).sort_values([USER, "s", "r"], ascending=[True, False, True], kind="stable")
    top = tmp.groupby(USER, sort=False).head(k)
    return {int(u): g[ITEM].to_numpy() for u, g in top.groupby(USER, sort=False)}


# --------------------------------------------------------------------------- модель
def _lgb_threads(requested: int) -> int:
    """LightGBM поставляется со своей libomp; рядом с torch/faiss на macOS он падает с segfault,
    если не работает в один поток (та же причина, что в ``recsys/__init__.py``). На Linux проблемы
    нет.
    """
    return 1 if sys.platform == "darwin" else requested


class Reranker:
    def __init__(
        self, cfg: RerankerConfig, features: list[str], cat_features: list[str], seed: int = 0
    ) -> None:
        self.cfg, self.features, self.cat_features, self.seed = cfg, features, cat_features, seed
        self.model = None

    # -- подготовка данных
    def _x(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.features].copy()
        for c in self.cat_features:
            x[c] = x[c].astype("int64")
        if self.cfg.backend == "lightgbm":
            for c in self.cat_features:
                x[c] = x[c].astype("category")
        return x

    @staticmethod
    def _group_sizes(df: pd.DataFrame) -> np.ndarray:
        return df.groupby(USER, sort=False).size().to_numpy()

    # -- обучение
    def fit(self, train: pd.DataFrame, valid: pd.DataFrame) -> Reranker:
        if self.cfg.backend == "catboost":
            from catboost import CatBoostRanker, Pool

            def pool(d: pd.DataFrame) -> Pool:
                return Pool(
                    self._x(d),
                    label=d["label"],
                    group_id=d[USER].to_numpy(),
                    cat_features=self.cat_features,
                )

            self.model = CatBoostRanker(
                loss_function=self.cfg.loss,
                eval_metric="NDCG:top=10",
                iterations=self.cfg.iterations,
                depth=self.cfg.depth,
                learning_rate=self.cfg.learning_rate,
                random_seed=self.seed,
                thread_count=self.cfg.thread_count,
                early_stopping_rounds=self.cfg.early_stopping_rounds,
                verbose=50,
                allow_writing_files=False,
            )
            self.model.fit(pool(train), eval_set=pool(valid), use_best_model=True)
        else:
            import lightgbm as lgb

            self.model = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=self.cfg.iterations,
                learning_rate=self.cfg.learning_rate,
                num_leaves=self.cfg.num_leaves,
                random_state=self.seed,
                n_jobs=_lgb_threads(self.cfg.thread_count),
                verbose=-1,
            )
            self.model.fit(
                self._x(train),
                train["label"],
                group=self._group_sizes(train),
                eval_set=[(self._x(valid), valid["label"])],
                eval_group=[self._group_sizes(valid)],
                eval_at=[10],
                categorical_feature=self.cat_features,
                callbacks=[
                    lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False),
                    lgb.log_evaluation(50),
                ],
            )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model is not fitted")
        x = self._x(df)
        if self.cfg.backend == "lightgbm":
            return np.asarray(
                self.model.predict(x, num_threads=_lgb_threads(self.cfg.thread_count)),
                dtype=np.float64,
            )
        return np.asarray(self.model.predict(x), dtype=np.float64)

    def feature_importance(self) -> pd.Series:
        if self.cfg.backend == "catboost":
            imp = self.model.get_feature_importance(type="PredictionValuesChange")
        else:
            imp = self.model.booster_.feature_importance(importance_type="gain")
        s = pd.Series(imp, index=self.features, dtype=float)
        return (s / s.sum()).sort_values(ascending=False)

    @property
    def best_iteration(self) -> int:
        if self.cfg.backend == "catboost":
            return int(self.model.get_best_iteration() or 0)
        return int(self.model.best_iteration_ or 0)

    # -- сохранение
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.cfg.backend == "catboost":
            self.model.save_model(str(path.with_suffix(".cbm")))
        else:
            self.model.booster_.save_model(str(path.with_suffix(".txt")))
        meta = {
            "backend": self.cfg.backend,
            "features": self.features,
            "cat_features": self.cat_features,
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path, cfg: RerankerConfig) -> Reranker:
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        cfg = RerankerConfig(**{**cfg.__dict__, "backend": meta["backend"]})
        self = cls(cfg, meta["features"], meta["cat_features"])
        if meta["backend"] == "catboost":
            from catboost import CatBoostRanker

            self.model = CatBoostRanker().load_model(str(path.with_suffix(".cbm")))
        else:
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(path.with_suffix(".txt")))
            self.model = booster
        return self
