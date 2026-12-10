import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.nba_dataset import CTX_FEATURES, SEQ_FEATURES, NBAMatchupDataset
from src.models.nba_transformer import NBAMatchupNet


def _make_synthetic_nba_data(
    n_train_games: int = 12,
    val_outlier_val: float = 1e5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a 2-team synthetic league across two seasons:
      - '2023-24' (train): 12 games where Team 100 has REL_OFF_RTG = 0..11
        and Team 200 has REL_OFF_RTG = 100..111 so prior windows can be verified exactly.
      - '2024-25' (val): 3 games with an extreme outlier in REL_OFF_RTG to test scaler isolation.
    """
    team_rows = []
    matchup_rows = []

    def add_season(season: str, n_games: int, start_date: str, offset: float = 0.0):
        dates = pd.date_range(start_date, periods=n_games, freq="2D")
        for i, dt in enumerate(dates):
            gid = f"{season[:4]}{i:06d}"
            home_win = float(i % 2)
            margin = 8.0 if home_win == 1.0 else -6.0

            for team_id, is_home, rel_off in [
                (100, 1, offset + float(i)),
                (200, 0, offset + 100.0 + float(i)),
            ]:
                row = {
                    "GAME_ID": gid,
                    "GAME_DATE": dt,
                    "SEASON_STR": season,
                    "TEAM_ID": team_id,
                    "REL_OFF_RTG": rel_off,
                    "REL_DEF_RTG": -rel_off * 0.1,
                    "NET_RTG": rel_off * 0.5,
                    "REL_POSS": 1.0,
                    "REL_EFG_PCT": 0.02,
                    "REL_TOV_RATE": -0.01,
                    "REL_FT_RATE": 0.01,
                    "WIN": home_win if is_home else 1.0 - home_win,
                    "IS_HOME": is_home,
                    "REST_DAYS": 2.0,
                    "IS_B2B": 0.0,
                }
                team_rows.append(row)

            matchup_rows.append(
                {
                    "GAME_ID": gid,
                    "GAME_DATE": dt,
                    "SEASON_STR": season,
                    "TEAM_ID": 100,
                    "OPP_TEAM_ID": 200,
                    "HOME_WIN": home_win,
                    "MARGIN": margin,
                    "IS_NEUTRAL": 0.0,
                    "HOME_REST_DAYS": 2.0,
                    "HOME_IS_B2B": 0.0,
                    "AWAY_REST_DAYS": 2.0,
                    "AWAY_IS_B2B": 0.0,
                    "DIFF_REST_DAYS": 0.0,
                }
            )

    add_season("2023-24", n_train_games, "2023-10-25", offset=0.0)
    add_season("2024-25", 3, "2024-10-25", offset=val_outlier_val)

    return pd.DataFrame(matchup_rows), pd.DataFrame(team_rows)


@pytest.fixture
def synthetic_splits():
    matchups, all_teams = _make_synthetic_nba_data()
    train_matchups = matchups[matchups["SEASON_STR"] == "2023-24"].reset_index(drop=True)
    val_matchups = matchups[matchups["SEASON_STR"] == "2024-25"].reset_index(drop=True)
    return train_matchups, val_matchups, all_teams


def test_zero_temporal_leakage_and_right_alignment(synthetic_splits):
    train_matchups, _, all_teams = synthetic_splits
    seq_len = 10
    ds = NBAMatchupDataset(train_matchups, all_teams, seq_len=seq_len, fit_scalers=True)

    rel_off_idx = SEQ_FEATURES.index("REL_OFF_RTG")

    # 1. Season opener (pos = 0): zero prior games -> all masked, all zeros
    opener = ds[0]
    assert opener["home_mask"].all().item() is True
    assert opener["away_mask"].all().item() is True
    assert torch.all(opener["home_seq"] == 0.0).item() is True
    assert torch.all(opener["away_seq"] == 0.0).item() is True

    # 2. Early-season game (pos = 3): exactly 3 prior games (0, 1, 2), right-aligned
    g3 = ds[3]
    expected_mask = torch.tensor([True] * 7 + [False] * 3)
    assert torch.equal(g3["home_mask"], expected_mask)
    assert torch.equal(g3["away_mask"], expected_mask)

    home_unscaled = ds.seq_scaler.inverse_transform(g3["home_seq"][~g3["home_mask"]].numpy())
    away_unscaled = ds.seq_scaler.inverse_transform(g3["away_seq"][~g3["away_mask"]].numpy())
    np.testing.assert_allclose(home_unscaled[:, rel_off_idx], [0.0, 1.0, 2.0], atol=1e-4)
    np.testing.assert_allclose(away_unscaled[:, rel_off_idx], [100.0, 101.0, 102.0], atol=1e-4)

    # 3. Full window game (pos = 11): strictly games 1..10, never current game 11
    g11 = ds[11]
    assert (~g11["home_mask"]).all().item() is True
    home_11 = ds.seq_scaler.inverse_transform(g11["home_seq"].numpy())
    np.testing.assert_allclose(
        home_11[:, rel_off_idx], np.arange(1.0, 11.0), atol=1e-4
    )
    assert not np.isclose(home_11[-1, rel_off_idx], 11.0)


def test_scaler_isolation_prevents_val_leakage(synthetic_splits):
    train_matchups, val_matchups, all_teams = synthetic_splits

    # Passing full all_teams (containing 1e5 val outliers) must NOT pollute train scaler
    train_ds = NBAMatchupDataset(train_matchups, all_teams, seq_len=10, fit_scalers=True)
    rel_off_idx = SEQ_FEATURES.index("REL_OFF_RTG")
    assert train_ds.seq_scaler.mean_[rel_off_idx] < 100.0

    # Val dataset must reject missing scalers
    with pytest.raises(ValueError, match="fitted seq_scaler and ctx_scaler"):
        NBAMatchupDataset(val_matchups, all_teams, seq_len=10, fit_scalers=False)

    # Val dataset with train scalers succeeds and preserves season boundary (opener is all masked)
    val_ds = NBAMatchupDataset(
        val_matchups,
        all_teams,
        seq_len=10,
        seq_scaler=train_ds.seq_scaler,
        ctx_scaler=train_ds.ctx_scaler,
        fit_scalers=False,
    )
    assert val_ds[0]["home_mask"].all().item() is True


def test_season_opener_all_masked_no_nans():
    torch.manual_seed(42)
    B, T = 4, 10
    model = NBAMatchupNet(
        f_seq=len(SEQ_FEATURES),
        f_ctx=len(CTX_FEATURES),
        seq_len=T,
        d_model=32,
        nhead=4,
        num_layers=2,
        dropout=0.1,
    )

    home_seq = torch.zeros(B, T, len(SEQ_FEATURES))
    away_seq = torch.zeros(B, T, len(SEQ_FEATURES))
    all_masked = torch.ones(B, T, dtype=torch.bool)
    ctx = torch.randn(B, len(CTX_FEATURES))

    for mode in ["eval", "train"]:
        model.train(mode == "train")
        win_logit, margin_pred = model(home_seq, all_masked, away_seq, all_masked, ctx)
        assert win_logit.shape == (B,)
        assert margin_pred.shape == (B,)
        assert torch.isfinite(win_logit).all(), f"Non-finite win_logit in {mode} mode"
        assert torch.isfinite(margin_pred).all(), f"Non-finite margin_pred in {mode} mode"

    # Verify backward pass on all-masked batch produces finite gradients
    loss = win_logit.pow(2).mean() + margin_pred.pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name} for all-masked batch"


def test_forward_backward_shapes_and_gradient_flow(synthetic_splits):
    torch.manual_seed(42)
    train_matchups, _, all_teams = synthetic_splits
    ds = NBAMatchupDataset(train_matchups, all_teams, seq_len=10, fit_scalers=True)
    batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))

    model = NBAMatchupNet(
        f_seq=len(SEQ_FEATURES),
        f_ctx=len(CTX_FEATURES),
        seq_len=10,
        d_model=32,
        nhead=4,
        num_layers=2,
        dropout=0.1,
    )

    h_nba = model.encode_matchup(
        batch["home_seq"], batch["home_mask"],
        batch["away_seq"], batch["away_mask"],
        batch["ctx"],
    )
    assert h_nba.shape == (4, 32)

    win_logit, margin_pred = model(
        batch["home_seq"], batch["home_mask"],
        batch["away_seq"], batch["away_mask"],
        batch["ctx"],
    )
    assert win_logit.shape == (4,)
    assert margin_pred.shape == (4,)

    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss()
    loss = bce(win_logit, batch["y_win"]) + 0.02 * huber(margin_pred, batch["y_margin"])
    assert torch.isfinite(loss)

    loss.backward()

    # Every trainable parameter must receive a finite gradient; core modules must be non-zero
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    for key_param in [
        model.team_encoder.cls_token,
        model.team_encoder.pos_emb,
        model.win_head.weight,
        model.margin_head.weight,
    ]:
        assert key_param.grad.abs().sum().item() > 0.0


def test_overfit_single_batch_sanity(synthetic_splits):
    """Verify the model can memorize one small batch (catches wiring/loss-sign bugs)."""
    torch.manual_seed(42)
    train_matchups, _, all_teams = synthetic_splits
    ds = NBAMatchupDataset(train_matchups, all_teams, seq_len=10, fit_scalers=True)
    # Grab games 4..7 so sequences are populated
    batch = next(iter(DataLoader(torch.utils.data.Subset(ds, [4, 5, 6, 7]), batch_size=4)))

    model = NBAMatchupNet(
        f_seq=len(SEQ_FEATURES),
        f_ctx=len(CTX_FEATURES),
        seq_len=10,
        d_model=32,
        nhead=4,
        num_layers=1,
        dropout=0.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss()

    losses = []
    for _ in range(40):
        optimizer.zero_grad()
        win_logit, margin_pred = model(
            batch["home_seq"], batch["home_mask"],
            batch["away_seq"], batch["away_mask"],
            batch["ctx"],
        )
        loss = bce(win_logit, batch["y_win"]) + 0.02 * huber(margin_pred, batch["y_margin"])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.4, f"Loss failed to drop: {losses[0]:.4f} -> {losses[-1]:.4f}"