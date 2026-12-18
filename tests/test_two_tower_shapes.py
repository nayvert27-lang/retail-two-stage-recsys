"""Формы тензоров, нормализация, поведение loss и проверки утечек истории для Stage 1."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from recsys.config import Config, TwoTowerConfig
from recsys.data.datasets import (
    N_ITEM_DENSE,
    N_USER_DENSE,
    build_item_table,
    build_training_examples,
    build_user_inputs,
    make_loader,
)
from recsys.data.schema import EVENT, ITEM, TS, USER
from recsys.models.two_tower import (
    TwoTower,
    embed_items,
    embed_users,
    info_nce_loss,
    load_checkpoint,
    save_checkpoint,
)

TT = TwoTowerConfig(embed_dim=16, id_dim=8, cat_dim=4, hidden_dim=16, history_len=5, batch_size=32)


def _toy() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Пользователь 0: товары 3,4,5 в ts 100,200,300. Пользователь 1: товар 3 в ts 150, товар 0 в
    250.
    """
    inter = pd.DataFrame(
        {
            USER: [0, 0, 0, 1, 1],
            ITEM: [3, 4, 5, 3, 0],
            TS: [100, 200, 300, 150, 250],
            EVENT: ["view"] * 5,
        }
    )
    items = pd.DataFrame(
        {
            ITEM: range(6),
            "category_id": [0, 0, 1, 1, 2, 2],
            "parent_category_id": [0, 0, 0, 1, 1, 1],
            "price": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    return inter, items


@pytest.fixture(scope="module")
def trained_inputs(dataset, split, cfg: Config):
    _, items = dataset
    ex = build_training_examples(split.train, items, TT.history_len)
    table = build_item_table(items, split.train, split.val_start, cfg.features)
    return ex, table, items


# ------------------------------------------------------------- построение истории
def test_history_is_strictly_past_and_most_recent_first() -> None:
    inter, items = _toy()
    ex = build_training_examples(inter, items, history_len=3, min_history=1)
    pad = 6  # n_items
    # События с >=1 более ранним событием: (u0,item4,ts200), (u0,item5,ts300), (u1,item0,ts250)
    assert ex.pos_item.tolist() == [4, 5, 0]
    assert ex.inputs.hist_items.tolist() == [[3, pad, pad], [4, 3, pad], [3, pad, pad]]
    assert ex.inputs.hist_cats.tolist() == [[1, 3, 3], [2, 1, 3], [1, 3, 3]]  # pad категории = 3
    assert ex.inputs.last_cat.tolist() == [1, 2, 1]


def test_no_example_contains_its_own_label_or_future(split, dataset) -> None:
    """Заново выводит историю каждого примера перебором и сравнивает."""
    _, items = dataset
    ex = build_training_examples(split.train.head(3000), items, history_len=4)
    df = split.train.head(3000).sort_values([USER, TS], kind="stable").reset_index(drop=True)
    rows = df.groupby(USER).cumcount() >= 1
    df = df[rows.to_numpy()].reset_index(drop=True)
    assert len(df) == len(ex)
    pad = ex.n_items
    full = split.train.head(3000).sort_values([USER, TS], kind="stable")
    for j in np.random.default_rng(0).choice(len(df), 50, replace=False):
        u, ts = df.loc[j, USER], df.loc[j, TS]
        past = full[(full[USER] == u)].reset_index(drop=True)
        n_before = int((past.index < past.index[(past[TS] == ts)].min()).sum())
        expected = past[ITEM].iloc[:n_before].to_numpy()[::-1][:4]
        got = ex.inputs.hist_items[j].numpy()
        got = got[got != pad]
        np.testing.assert_array_equal(got, expected)


def test_inference_inputs_match_training_inputs_at_same_cutoff() -> None:
    """build_user_inputs(as_of=ts_j) должен воспроизводить обучающую строку события j."""
    inter, items = _toy()
    ex = build_training_examples(inter, items, history_len=3)
    for j in range(len(ex)):
        u = int(ex.user_id[j])
        ts_j = int(inter[(inter[USER] == u) & (inter[ITEM] == ex.pos_item[j])][TS].iloc[0])
        inf = build_user_inputs(inter, items, np.array([u]), ts_j, history_len=3)
        assert inf.hist_items[0].tolist() == ex.inputs.hist_items[j].tolist()
        assert inf.last_cat[0].item() == ex.inputs.last_cat[j].item()
        torch.testing.assert_close(inf.dense[0], ex.inputs.dense[j])


def test_build_user_inputs_ignores_events_at_or_after_cutoff() -> None:
    inter, items = _toy()
    inp = build_user_inputs(inter, items, np.array([0, 1, 99]), as_of=250, history_len=3)
    assert inp.hist_items.tolist() == [
        [4, 3, 6],
        [3, 6, 6],
        [6, 6, 6],
    ]  # пользователь 99 — cold (Cold Start)
    assert inp.dense[2].tolist() == [0.0, 0.0, 0.0]


# ----------------------------------------------------------------------- формы тензоров
def test_example_and_loader_shapes(trained_inputs) -> None:
    ex, table, _ = trained_inputs
    n = len(ex)
    assert ex.inputs.hist_items.shape == (n, TT.history_len)
    assert ex.inputs.dense.shape == (n, N_USER_DENSE)
    assert table.dense.shape == (table.n_items, N_ITEM_DENSE)
    x, pos = next(iter(make_loader(ex, TT.batch_size, seed=0)))
    assert x.hist_items.shape == (TT.batch_size, TT.history_len)
    assert pos.shape == (TT.batch_size,)
    assert all(len(b[1]) == TT.batch_size for b in make_loader(ex, TT.batch_size))  # drop_last


def test_tower_outputs_are_unit_norm(trained_inputs) -> None:
    ex, table, _ = trained_inputs
    model = TwoTower(table, TT)
    x, pos = next(iter(make_loader(ex, TT.batch_size, seed=0)))
    u, v = model(x, pos)
    assert u.shape == v.shape == (TT.batch_size, TT.embed_dim)
    torch.testing.assert_close(u.norm(dim=-1), torch.ones(TT.batch_size))
    torch.testing.assert_close(v.norm(dim=-1), torch.ones(TT.batch_size))


def test_embed_helpers_shapes(trained_inputs) -> None:
    ex, table, _ = trained_inputs
    model = TwoTower(table, TT)
    items = embed_items(model)
    users = embed_users(model, ex.inputs.index(torch.arange(100)))
    assert items.shape == (table.n_items, TT.embed_dim) and items.dtype == np.float32
    assert users.shape == (100, TT.embed_dim)
    np.testing.assert_allclose(np.linalg.norm(items, axis=1), 1.0, atol=1e-5)


def test_eval_mode_is_deterministic_train_mode_uses_id_dropout(trained_inputs) -> None:
    _, table, _ = trained_inputs
    model = TwoTower(table, TwoTowerConfig(**{**TT.__dict__, "id_dropout": 0.5}))
    ids = torch.arange(table.n_items)
    model.eval()
    torch.testing.assert_close(model.item_tower(ids), model.item_tower(ids))
    model.train()
    assert not torch.allclose(model.item_tower(ids), model.item_tower(ids))


# ------------------------------------------------------------------------- loss
def test_loss_is_finite_scalar_and_matches_log_batch_for_uniform_scores() -> None:
    b = 8
    u = torch.nn.functional.normalize(torch.ones(b, 4), dim=-1)
    loss = info_nce_loss(u, u.clone(), temperature=0.1)
    assert loss.shape == () and torch.isfinite(loss)
    assert loss.item() == pytest.approx(np.log(b), rel=1e-5)  # все логиты равны


def test_loss_lower_for_aligned_pairs_and_temperature_sharpens() -> None:
    eye = torch.eye(6)
    aligned = info_nce_loss(eye, eye, 0.1)
    shuffled = info_nce_loss(eye, eye.roll(1, 0), 0.1)
    assert aligned < shuffled
    assert info_nce_loss(eye, eye, 0.05) < info_nce_loss(eye, eye, 0.5)


def test_loss_masks_duplicate_items_as_false_negatives() -> None:
    u = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    v[1] = v[0]  # строки 0 и 1 содержат один и тот же товар
    items = torch.tensor([7, 7, 2, 3])
    masked = info_nce_loss(u, v, 0.1, pos_items=items)
    unmasked = info_nce_loss(u, v, 0.1)
    assert masked < unmasked  # удаление (ложного) негатива может только снизить loss


def test_logq_correction_changes_loss_and_rejects_bad_temperature() -> None:
    u = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    v = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    log_q = torch.log(torch.tensor([0.5, 0.2, 0.1, 0.1, 0.1]))
    assert info_nce_loss(u, v, 0.1, log_q=log_q) != info_nce_loss(u, v, 0.1)
    with pytest.raises(ValueError):
        info_nce_loss(u, v, 0.0)


def test_training_reduces_loss_and_gradients_flow(trained_inputs) -> None:
    ex, table, _ = trained_inputs
    torch.manual_seed(0)
    model = TwoTower(table, TT)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x, pos = next(iter(make_loader(ex, TT.batch_size, seed=0)))  # переобучаемся на одном батче
    first = None
    for _ in range(60):
        u, v = model(x, pos)
        loss = info_nce_loss(u, v, 0.1, pos)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < 0.5 * first
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_checkpoint_roundtrip(trained_inputs, tmp_path) -> None:
    _, table, _ = trained_inputs
    model = TwoTower(table, TT).eval()
    save_checkpoint(model, tmp_path / "tt.pt")
    clone = load_checkpoint(tmp_path / "tt.pt")
    np.testing.assert_allclose(embed_items(model), embed_items(clone), atol=1e-6)
