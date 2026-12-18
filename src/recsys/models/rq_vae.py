"""3-уровневый Residual-Quantised VAE: плотный эмбеддинг товара -> дискретный Semantic ID.

    x --encoder--> z --- level 1: nearest code c1,  r1 = z  - e1[c1]
                         level 2: nearest code c2,  r2 = r1 - e2[c2]
                         level 3: nearest code c3,  r3 = r2 - e3[c3]
    z_q = e1[c1] + e2[c2] + e3[c3]  --decoder--> x_hat          Semantic ID = (c1, c2, c3)

Coarse-to-fine: c1 описывает крупный кластер, c2 уточняет остаток, c3 — то, что осталось,
поэтому товары с общим префиксом семантически близки.

Loss (как в TIGER / RQ-VAE):  ||x - x_hat||^2
                            + sum_l [ ||sg(r_l) - e_l||^2  +  beta * ||r_l - sg(e_l)||^2 ]
со straight-through estimator от z_q к z. Кодбуки инициализируются k-means, а коды, не
использованные за целое окно, пересеваются из живых остатков (dead-code reset).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recsys.config import RQVAEConfig


# ------------------------------------------------------------------------ k-means
def kmeans(x: torch.Tensor, k: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    """Алгоритм Ллойда (случайная инициализация, пустые кластеры пересеваются). Возвращает
    центроиды (k, D).
    """
    n = x.shape[0]
    if n >= k:
        cent = x[torch.randperm(n, generator=gen)[:k]].clone()
    else:  # точек меньше, чем кодов: сэмплируем с возвращением + шум
        cent = x[torch.randint(0, n, (k,), generator=gen)].clone()
        cent += 1e-3 * torch.randn(cent.shape, generator=gen) * x.std().clamp(min=1e-6)
    for _ in range(iters):
        assign = torch.cdist(x, cent).argmin(1)
        sums = torch.zeros_like(cent).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).to(x.dtype)
        empty = counts == 0
        cent = torch.where(empty.unsqueeze(1), cent, sums / counts.clamp(min=1).unsqueeze(1))
        if empty.any():
            cent[empty] = x[torch.randint(0, n, (int(empty.sum()),), generator=gen)]
    return cent


# ------------------------------------------------------------------- квантизатор
class ResidualQuantizer(nn.Module):
    def __init__(self, n_levels: int, codebook_size: int, dim: int, beta: float) -> None:
        super().__init__()
        self.n_levels, self.codebook_size, self.beta = n_levels, codebook_size, beta
        self.codebooks = nn.Parameter(torch.randn(n_levels, codebook_size, dim) * 0.1)
        self.register_buffer("usage", torch.zeros(n_levels, codebook_size))

    @staticmethod
    def _nearest(r: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
        return torch.cdist(r, codebook).argmin(1)

    def forward(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает ``(z_q, codes (B, L), codebook_loss, commit_loss)``."""
        residual, quantized = z, torch.zeros_like(z)
        codes, cb_loss, commit = [], z.new_zeros(()), z.new_zeros(())
        for lvl in range(self.n_levels):
            idx = self._nearest(residual.detach(), self.codebooks[lvl].detach())
            q = self.codebooks[lvl][idx]
            cb_loss = cb_loss + F.mse_loss(q, residual.detach())
            commit = commit + F.mse_loss(residual, q.detach())
            if self.training:
                self.usage[lvl] += torch.bincount(idx, minlength=self.codebook_size).to(z.dtype)
            codes.append(idx)
            quantized = quantized + q
            residual = residual - q.detach()
        z_q = z + (quantized - z).detach()  # straight-through
        return z_q, torch.stack(codes, dim=1), cb_loss, commit

    @torch.no_grad()
    def init_from_data(self, z: torch.Tensor, iters: int, gen: torch.Generator) -> None:
        """K-means на каждом уровне по остаткам, оставшимся после предыдущих уровней."""
        residual = z.clone()
        for lvl in range(self.n_levels):
            cent = kmeans(residual, self.codebook_size, iters, gen)
            self.codebooks.data[lvl] = cent
            residual = residual - cent[self._nearest(residual, cent)]
        self.usage.zero_()

    @torch.no_grad()
    def reset_dead_codes(
        self, z: torch.Tensor, gen: torch.Generator, min_usage: float = 1.0
    ) -> int:
        """Пересевает коды, использованные < ``min_usage`` раз с прошлого сброса, случайными живыми
        остатками (плюс небольшой шум), затем начинает новое окно подсчёта. Возвращает число
        сброшенных кодов.
        """
        residual, n_reset = z.clone(), 0
        for lvl in range(self.n_levels):
            dead = self.usage[lvl] < min_usage
            if dead.any():
                pick = torch.randint(0, residual.shape[0], (int(dead.sum()),), generator=gen)
                noise = (
                    1e-2 * residual.std() * torch.randn(len(pick), residual.shape[1], generator=gen)
                )
                self.codebooks.data[lvl][dead] = residual[pick] + noise
                n_reset += int(dead.sum())
            cb = self.codebooks.data[lvl]
            residual = residual - cb[self._nearest(residual, cb)]
        self.usage.zero_()
        return n_reset

    def lookup(self, codes: torch.Tensor) -> torch.Tensor:
        """Сумма векторов кодбуков по уровням для ``codes`` (B, L)."""
        return sum(self.codebooks[lvl][codes[:, lvl]] for lvl in range(self.n_levels))


# ------------------------------------------------------------------------ модель
@dataclass
class RQVAEOutput:
    recon: torch.Tensor  # (B, D_in) в нормализованном пространстве
    z: torch.Tensor  # (B, latent)
    codes: torch.Tensor  # (B, L) long
    loss: torch.Tensor
    recon_loss: torch.Tensor
    codebook_loss: torch.Tensor
    commit_loss: torch.Tensor


class RQVAE(nn.Module):
    def __init__(self, in_dim: int, cfg: RQVAEConfig) -> None:
        super().__init__()
        self.in_dim, self.cfg = in_dim, cfg
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_dim), nn.GELU(), nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim), nn.GELU(), nn.Linear(cfg.hidden_dim, in_dim)
        )
        self.quantizer = ResidualQuantizer(
            cfg.n_levels, cfg.codebook_size, cfg.latent_dim, cfg.beta
        )
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))

    def set_normalization(self, x: torch.Tensor) -> None:
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0).clamp(min=1e-6))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> RQVAEOutput:
        xn = self.normalize(x)
        z = self.encoder(xn)
        z_q, codes, cb_loss, commit = self.quantizer(z)
        recon = self.decoder(z_q)
        recon_loss = F.mse_loss(recon, xn)
        loss = recon_loss + cb_loss + self.cfg.beta * commit
        return RQVAEOutput(recon, z, codes, loss, recon_loss, cb_loss, commit)

    @torch.no_grad()
    def encode_ids(self, x: torch.Tensor) -> torch.Tensor:
        """Semantic IDs (B, L) для сырых эмбеддингов ``x``."""
        self.eval()
        return self.quantizer(self.encoder(self.normalize(x)))[1]

    @torch.no_grad()
    def decode_ids(self, codes: torch.Tensor) -> torch.Tensor:
        """Восстанавливает эмбеддинги (в исходном масштабе) по Semantic IDs."""
        self.eval()
        return self.decoder(self.quantizer.lookup(codes)) * self.std + self.mean


def fit_rqvae(
    model: RQVAE,
    x: torch.Tensor,
    cfg: RQVAEConfig,
    seed: int = 0,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> list[dict[str, float]]:
    """Обучение на сырых эмбеддингах ``x`` (N, D). Возвращает dict метрик на каждую эпоху."""
    gen = torch.Generator().manual_seed(seed)
    model.set_normalization(x)
    with torch.no_grad():
        model.quantizer.init_from_data(model.encoder(model.normalize(x)), cfg.kmeans_iters, gen)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    history: list[dict[str, float]] = []
    n = x.shape[0]
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        agg = {"loss": 0.0, "recon": 0.0, "codebook": 0.0, "commit": 0.0}
        n_batches = 0
        for i in range(0, n, cfg.batch_size):
            out = model(x[perm[i : i + cfg.batch_size]])
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            opt.step()
            parts = (out.loss, out.recon_loss, out.codebook_loss, out.commit_loss)
            for key, val in zip(agg, parts, strict=True):
                agg[key] += val.item()
            n_batches += 1
        sched.step()
        n_reset = 0
        if cfg.dead_code_every and epoch % cfg.dead_code_every == 0 and epoch < cfg.epochs:
            with torch.no_grad():
                n_reset = model.quantizer.reset_dead_codes(model.encoder(model.normalize(x)), gen)
        stats = {k: v / n_batches for k, v in agg.items()} | {"dead_codes_reset": float(n_reset)}
        history.append(stats)
        if on_epoch:
            on_epoch(stats | {"epoch": float(epoch)})
    return history


# --------------------------------------------------------------------- анализ
def codebook_stats(codes: np.ndarray, codebook_size: int) -> dict[str, float]:
    """Utilization (доля использованных кодов) и perplexity (exp от энтропии, максимум = K) по
    уровням,
    а также сколько полных Semantic IDs уникальны / коллизируют.
    """
    stats: dict[str, float] = {}
    for lvl in range(codes.shape[1]):
        counts = np.bincount(codes[:, lvl], minlength=codebook_size).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        stats[f"utilization_l{lvl + 1}"] = float((counts > 0).mean())
        stats[f"perplexity_l{lvl + 1}"] = float(np.exp(-(p * np.log(p)).sum()))
    _, inverse, bucket = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
    bucket_of_item = bucket[inverse.ravel()]
    stats["unique_id_fraction"] = float(len(bucket) / len(codes))
    stats["collision_rate"] = float((bucket_of_item > 1).mean())  # товары, делящие свой ID
    stats["max_bucket_size"] = float(bucket.max())
    return stats


def semantic_id_prefixes(codes: np.ndarray, codebook_size: int) -> np.ndarray:
    """Целочисленный id каждого префикса: столбец j кодирует (c_1..c_{j+1}) как число в смешанной
    системе счисления.
    Для L=3 столбцы — ``sid_1``, ``sid_12``, ``sid_123`` (категориальные признаки для GBDT).
    """
    codes = codes.astype(np.int64)
    out = np.zeros_like(codes)
    acc = np.zeros(len(codes), dtype=np.int64)
    for lvl in range(codes.shape[1]):
        acc = acc * codebook_size + codes[:, lvl]
        out[:, lvl] = acc
    return out


# ------------------------------------------------------------------ сохранение
def save_rqvae(model: RQVAE, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": dataclasses.asdict(model.cfg),
            "in_dim": model.in_dim,
        },
        path,
    )


def load_rqvae(path: str | Path, device: str = "cpu") -> RQVAE:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = RQVAE(ckpt["in_dim"], RQVAEConfig(**ckpt["cfg"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
