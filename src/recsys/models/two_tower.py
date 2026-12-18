"""Two-Tower retrieval модель на чистом PyTorch.

    user history + categories + dense  ->  UserTower --\\
                                                         L2-normalised  ->  dot / tau -> InfoNCE
    item id + category + parent + dense -> ItemTower --/

Обучение использует in-batch negatives: для батча из B пар (пользователь, позитивный товар)
каждый другой позитив в батче является негативом для каждого пользователя (матрица логитов
B x B, лейблы на диагонали). Применяются две стандартные поправки:

* **маскирование false negatives** — если другая строка батча содержит *тот же* товар, что и
  позитив, она не считается негативом;
* **logQ correction** (Yi et al., 2019) — in-batch негативы сэмплируются пропорционально
  популярности, поэтому ``log q(item)`` вычитается из логитов, чтобы убрать смещение softmax.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recsys.config import TwoTowerConfig
from recsys.data.datasets import N_ITEM_DENSE, N_USER_DENSE, ItemTable, UserInputs


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.GELU(), nn.LayerNorm(d_hidden), nn.Linear(d_hidden, d_out)
    )


def _masked_mean(emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Среднее по валидным (mask=True) позициям. emb: (B, L, D), mask: (B, L)."""
    m = mask.unsqueeze(-1).to(emb.dtype)
    return (emb * m).sum(1) / m.sum(1).clamp(min=1.0)


class UserTower(nn.Module):
    def __init__(self, n_items: int, n_categories: int, cfg: TwoTowerConfig) -> None:
        super().__init__()
        self.item_pad, self.cat_pad = n_items, n_categories
        self.item_emb = nn.Embedding(n_items + 1, cfg.id_dim, padding_idx=n_items)
        self.cat_emb = nn.Embedding(n_categories + 1, cfg.cat_dim, padding_idx=n_categories)
        d_in = 2 * cfg.id_dim + 2 * cfg.cat_dim + N_USER_DENSE
        self.mlp = _mlp(d_in, cfg.hidden_dim, cfg.embed_dim)

    def forward(self, x: UserInputs) -> torch.Tensor:
        mask = x.hist_items != self.item_pad
        h_items = self.item_emb(x.hist_items)  # (B, L, id_dim)
        h_cats = self.cat_emb(x.hist_cats)  # (B, L, cat_dim)
        feats = torch.cat(
            [
                _masked_mean(h_items, mask),  # долгосрочные вкусы
                h_items[:, 0],  # самый свежий товар (нули, если истории нет)
                _masked_mean(h_cats, mask),  # профиль категорий
                self.cat_emb(x.last_cat),
                x.dense,
            ],
            dim=-1,
        )
        return F.normalize(self.mlp(feats), dim=-1)


class ItemTower(nn.Module):
    def __init__(self, table: ItemTable, cfg: TwoTowerConfig) -> None:
        super().__init__()
        self.register_buffer("cat", table.cat)
        self.register_buffer("parent", table.parent)
        self.register_buffer("dense", table.dense)
        self.id_dropout = cfg.id_dropout
        self.id_emb = nn.Embedding(table.n_items, cfg.id_dim)
        self.cat_emb = nn.Embedding(table.n_categories, cfg.cat_dim)
        self.parent_emb = nn.Embedding(table.n_parents, cfg.cat_dim)
        self.mlp = _mlp(cfg.id_dim + 2 * cfg.cat_dim + N_ITEM_DENSE, cfg.hidden_dim, cfg.embed_dim)

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        id_vec = self.id_emb(item_ids)
        if self.training and self.id_dropout > 0:
            keep = torch.rand(item_ids.shape[0], 1, device=id_vec.device) >= self.id_dropout
            id_vec = id_vec * keep.to(id_vec.dtype)
        feats = torch.cat(
            [
                id_vec,
                self.cat_emb(self.cat[item_ids]),
                self.parent_emb(self.parent[item_ids]),
                self.dense[item_ids],
            ],
            dim=-1,
        )
        return F.normalize(self.mlp(feats), dim=-1)


class TwoTower(nn.Module):
    def __init__(self, table: ItemTable, cfg: TwoTowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_items, self.n_categories, self.n_parents = (
            table.n_items,
            table.n_categories,
            table.n_parents,
        )
        self.user_tower = UserTower(table.n_items, table.n_categories, cfg)
        self.item_tower = ItemTower(table, cfg)

    def forward(self, x: UserInputs, pos_items: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.user_tower(x), self.item_tower(pos_items)


def info_nce_loss(
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    temperature: float,
    pos_items: torch.Tensor | None = None,
    log_q: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-batch sampled-softmax / InfoNCE loss.

    ``user_emb``/``item_emb``: (B, D), оба L2-нормализованы, строка i — позитивная пара.
    ``pos_items``: (B,) item id; дубликаты товара строки i в других строках маскируются.
    ``log_q``: (B,) логарифм вероятности сэмплирования каждого товара батча (logQ correction).
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = user_emb @ item_emb.T / temperature  # (B, B)
    if log_q is not None:
        logits = logits - log_q.unsqueeze(0)
    if pos_items is not None:
        same = pos_items.unsqueeze(0) == pos_items.unsqueeze(1)
        eye = torch.eye(len(logits), dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(same & ~eye, torch.finfo(logits.dtype).min)
    labels = torch.arange(len(logits), device=logits.device)
    return F.cross_entropy(logits, labels)


# ------------------------------------------------------------------- инференс
@torch.no_grad()
def embed_items(model: TwoTower, batch_size: int = 8192) -> np.ndarray:
    """(n_items, D) float32 эмбеддинги всего каталога."""
    model.eval()
    device = next(model.parameters()).device
    ids = torch.arange(model.n_items, device=device)
    out = [model.item_tower(ids[i : i + batch_size]) for i in range(0, len(ids), batch_size)]
    return torch.cat(out).cpu().numpy().astype(np.float32)


@torch.no_grad()
def embed_users(model: TwoTower, inputs: UserInputs, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(inputs), batch_size):
        sel = torch.arange(i, min(i + batch_size, len(inputs)))
        out.append(model.user_tower(inputs.index(sel).to(device)))
    return torch.cat(out).cpu().numpy().astype(np.float32)


# ----------------------------------------------------------------- чекпоинты
def save_checkpoint(model: TwoTower, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": dataclasses.asdict(model.cfg),
            "n_items": model.n_items,
            "n_categories": model.n_categories,
            "n_parents": model.n_parents,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu") -> TwoTower:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg_d = dict(ckpt["cfg"])
    cfg_d["eval_ks"] = tuple(cfg_d["eval_ks"])
    cfg = TwoTowerConfig(**cfg_d)
    n = ckpt["n_items"]
    dummy = ItemTable(
        cat=torch.zeros(n, dtype=torch.long),
        parent=torch.zeros(n, dtype=torch.long),
        dense=torch.zeros(n, N_ITEM_DENSE),
        n_categories=ckpt["n_categories"],
        n_parents=ckpt["n_parents"],
    )
    model = TwoTower(dummy, cfg)
    model.load_state_dict(ckpt["state_dict"])  # реальные буферы cat/parent/dense приходят отсюда
    return model.to(device).eval()
