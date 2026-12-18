from __future__ import annotations

import numpy as np
import pytest
import torch

from recsys.config import RQVAEConfig
from recsys.models.rq_vae import (
    RQVAE,
    ResidualQuantizer,
    codebook_stats,
    fit_rqvae,
    kmeans,
    load_rqvae,
    save_rqvae,
    semantic_id_prefixes,
)

CFG = RQVAEConfig(
    n_levels=3,
    codebook_size=16,
    latent_dim=8,
    hidden_dim=32,
    epochs=40,
    batch_size=64,
    lr=3e-3,
    kmeans_iters=10,
    dead_code_every=5,
)
D_IN = 24


@pytest.fixture(scope="module")
def clustered() -> torch.Tensor:
    """600 точек в 12 хорошо разделённых кластерах (чтобы было что квантизовать)."""
    g = torch.Generator().manual_seed(0)
    centers = torch.randn(12, D_IN, generator=g) * 3
    which = torch.randint(0, 12, (600,), generator=g)
    return centers[which] + 0.3 * torch.randn(600, D_IN, generator=g)


# --------------------------------------------------------------------- формы тензоров
def test_forward_shapes_and_code_ranges(clustered) -> None:
    model = RQVAE(D_IN, CFG)
    model.set_normalization(clustered)
    out = model(clustered[:50])
    assert out.recon.shape == (50, D_IN)
    assert out.z.shape == (50, CFG.latent_dim)
    assert out.codes.shape == (50, CFG.n_levels)
    assert out.codes.dtype == torch.long
    assert 0 <= int(out.codes.min()) and int(out.codes.max()) < CFG.codebook_size
    for t in (out.loss, out.recon_loss, out.codebook_loss, out.commit_loss):
        assert t.shape == () and torch.isfinite(t)


def test_loss_decomposition(clustered) -> None:
    model = RQVAE(D_IN, CFG)
    out = model(clustered[:32])
    expected = out.recon_loss + out.codebook_loss + CFG.beta * out.commit_loss
    torch.testing.assert_close(out.loss, expected)


def test_quantised_vector_is_sum_of_codebook_entries_and_residual_shrinks(clustered) -> None:
    model = RQVAE(D_IN, CFG)
    model.set_normalization(clustered)
    gen = torch.Generator().manual_seed(0)
    z = model.encoder(model.normalize(clustered))
    model.quantizer.init_from_data(z.detach(), 10, gen)
    model.eval()
    z_q, codes, _, _ = model.quantizer(z)
    torch.testing.assert_close(z_q, model.quantizer.lookup(codes), atol=1e-5, rtol=1e-5)
    errs = [
        (z - sum(model.quantizer.codebooks[j][codes[:, j]] for j in range(lvl + 1)))
        .pow(2)
        .mean()
        .item()
        for lvl in range(CFG.n_levels)
    ]
    assert errs[0] > errs[1] > errs[2]  # каждый уровень уточняет предыдущий


def test_straight_through_gradient_reaches_encoder(clustered) -> None:
    model = RQVAE(D_IN, CFG)
    model.set_normalization(clustered)
    out = model(clustered[:32])
    out.loss.backward()
    assert model.encoder[0].weight.grad is not None
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert model.quantizer.codebooks.grad.abs().sum() > 0  # кодбуки обучаются через codebook loss


def test_encode_decode_shapes(clustered) -> None:
    model = RQVAE(D_IN, CFG)
    model.set_normalization(clustered)
    codes = model.encode_ids(clustered[:20])
    assert codes.shape == (20, 3)
    assert model.decode_ids(codes).shape == (20, D_IN)
    torch.testing.assert_close(codes, model.encode_ids(clustered[:20]))  # детерминировано


# ---------------------------------------------------------- инициализация / мёртвые коды
def test_kmeans_recovers_clusters() -> None:
    g = torch.Generator().manual_seed(1)
    centers = torch.tensor([[0.0, 0.0], [10.0, 10.0], [-10.0, 10.0]])
    x = centers[torch.randint(0, 3, (300,), generator=g)] + 0.1 * torch.randn(300, 2, generator=g)
    cent = kmeans(x, 3, 20, g)
    dists = torch.cdist(centers, cent).min(1).values
    assert dists.max() < 0.5


def test_kmeans_handles_fewer_points_than_codes() -> None:
    g = torch.Generator().manual_seed(0)
    assert kmeans(torch.randn(5, 4), 16, 3, g).shape == (16, 4)


def test_kmeans_init_uses_many_codes_at_level_one(clustered) -> None:
    model = RQVAE(D_IN, CFG)
    model.set_normalization(clustered)
    z = model.encoder(model.normalize(clustered)).detach()
    model.quantizer.init_from_data(z, 10, torch.Generator().manual_seed(0))
    codes = model.quantizer(z)[1]
    assert codes[:, 0].unique().numel() >= 0.75 * CFG.codebook_size


def test_dead_code_reset_reseeds_only_unused_codes() -> None:
    q = ResidualQuantizer(n_levels=2, codebook_size=8, dim=4, beta=0.25)
    g = torch.Generator().manual_seed(0)
    z = torch.randn(64, 4)
    q.usage.fill_(5.0)
    q.usage[0, 3] = 0.0  # уровень 1, код 3 мёртв
    q.usage[1, 6] = 0.0  # уровень 2, код 6 мёртв
    before = q.codebooks.detach().clone()
    n = q.reset_dead_codes(z, g, min_usage=1.0)
    after = q.codebooks.detach()
    assert n == 2
    assert not torch.allclose(before[0, 3], after[0, 3])
    assert not torch.allclose(before[1, 6], after[1, 6])
    alive = torch.ones(2, 8, dtype=torch.bool)
    alive[0, 3] = alive[1, 6] = False
    assert torch.equal(before[alive], after[alive])  # нетронутые коды не изменились
    assert float(q.usage.sum()) == 0.0  # новое окно подсчёта


def test_no_reset_when_all_codes_alive() -> None:
    q = ResidualQuantizer(2, 8, 4, 0.25)
    q.usage.fill_(3.0)
    assert q.reset_dead_codes(torch.randn(32, 4), torch.Generator().manual_seed(0)) == 0


# ------------------------------------------------------------------- обучение
def test_training_reduces_reconstruction_and_keeps_codebooks_alive(clustered) -> None:
    torch.manual_seed(0)
    model = RQVAE(D_IN, CFG)
    history = fit_rqvae(model, clustered, CFG, seed=0)
    assert len(history) == CFG.epochs
    assert history[-1]["recon"] < 0.5 * history[0]["recon"]
    codes = model.encode_ids(clustered).numpy()
    stats = codebook_stats(codes, CFG.codebook_size)
    assert stats["utilization_l1"] >= 0.75
    assert stats["perplexity_l1"] > 8  # >> коллапса (1) на 12 истинных кластерах / 16 кодах


def test_similar_points_share_prefix(clustered) -> None:
    """Coarse-to-fine: члены одного истинного кластера в основном делят код первого уровня."""
    torch.manual_seed(0)
    model = RQVAE(D_IN, CFG)
    fit_rqvae(model, clustered, CFG, seed=0)
    codes = model.encode_ids(clustered)[:, 0]
    g = torch.Generator().manual_seed(
        0
    )  # тот же draw, что и в фикстуре -> восстанавливаем лейблы кластеров
    torch.randn(12, D_IN, generator=g)  # потребляем draw центров, чтобы остаться синхронными
    which = torch.randint(0, 12, (600,), generator=g)
    purity = np.mean(
        [
            torch.bincount(codes[which == c]).max().item() / (which == c).sum().item()
            for c in range(12)
        ]
    )
    assert purity > 0.7


def test_save_load_roundtrip(clustered, tmp_path) -> None:
    model = RQVAE(D_IN, CFG)
    fit_rqvae(model, clustered, RQVAEConfig(**{**CFG.__dict__, "epochs": 2}), seed=0)
    save_rqvae(model, tmp_path / "rq.pt")
    clone = load_rqvae(tmp_path / "rq.pt")
    torch.testing.assert_close(model.encode_ids(clustered), clone.encode_ids(clustered))


# ------------------------------------------------------------------- анализ
def test_codebook_stats_hand_computed() -> None:
    codes = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1], [2, 2, 2]])  # K=4
    s = codebook_stats(codes, 4)
    assert s["utilization_l1"] == 0.75
    p = np.array([0.5, 0.25, 0.25])
    assert s["perplexity_l1"] == pytest.approx(np.exp(-(p * np.log(p)).sum()))
    assert s["unique_id_fraction"] == 0.75
    assert s["collision_rate"] == 0.5
    assert s["max_bucket_size"] == 2.0


def test_perplexity_bounds() -> None:
    uniform = np.tile(np.arange(8), (4, 1)).T  # каждый код используется одинаково часто
    assert codebook_stats(uniform, 8)["perplexity_l1"] == pytest.approx(8.0)
    collapsed = np.zeros((10, 3), dtype=int)
    s = codebook_stats(collapsed, 8)
    assert s["perplexity_l1"] == pytest.approx(1.0)
    assert s["utilization_l1"] == 1 / 8


def test_semantic_id_prefixes_mixed_radix() -> None:
    codes = np.array([[14, 82, 5], [0, 0, 1]])
    out = semantic_id_prefixes(codes, 256)
    assert out[0].tolist() == [14, 14 * 256 + 82, (14 * 256 + 82) * 256 + 5]
    assert out[1].tolist() == [0, 0, 1]
    assert len(np.unique(semantic_id_prefixes(codes, 256)[:, 2])) == 2
