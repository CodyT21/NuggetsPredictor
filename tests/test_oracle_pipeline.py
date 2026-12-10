# tests/test_oracle_pipeline.py
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

import src.models.oracle_dataset as oracle_ds_mod
from src.models.gated_oracle import (
    CELESTIAL_NUM_FEATURES,
    TAROT_COUNT_COLS,
    TAROT_STATE_COLS,
)
from src.models.oracle_dataset import (
    OracleNuggetsDataset,
    load_nuggets_multimodal_table,
)
from src.models.train_oracle import (
    evaluate_nuggets,
    move_batch,
    to_nuggets_perspective,
)


def _make_synthetic_silver_tables(tmp_path: Path) -> tuple[Path, Path, Path]:
    matchups = pd.DataFrame(
        {
            "GAME_ID": ["001", "002", "003"],
            "GAME_DATE": ["2025-11-01", "2025-11-03", "2025-11-05"],
            "SEASON_STR": ["2025-26", "2025-26", "2025-26"],
            "HOME_ABBREVIATION": ["DEN", "LAL", "BOS"],
            "AWAY_ABBREVIATION": ["LAL", "DEN", "MIA"],  # Game 003 is non-Nuggets
            "HOME_WIN": [1.0, 0.0, 1.0],
            "MARGIN": [10.0, -6.0, 8.0],
        }
    )

    rng = np.random.default_rng(42)
    cel_data = {
        "GAME_ID": ["001", "002"],
        "moon_zodiac_id": [0, 5],
        "sun_zodiac_id": [7, 8],
    }
    for col in CELESTIAL_NUM_FEATURES:
        cel_data[col] = rng.normal(size=2).astype(np.float32)
    celestial = pd.DataFrame(cel_data)

    tarot = pd.DataFrame(
        {
            "GAME_ID": ["001", "002"],
            "tarot_past_state_id": [0, 12],
            "tarot_present_state_id": [45, 99],
            "tarot_outcome_state_id": [155, 78],
            "tarot_major_count": [1, 2],
            "tarot_reversed_count": [0, 3],
        }
    )

    m_path = tmp_path / "matchups.parquet"
    c_path = tmp_path / "celestial.parquet"
    t_path = tmp_path / "tarot.parquet"
    matchups.to_parquet(m_path, index=False)
    celestial.to_parquet(c_path, index=False)
    tarot.to_parquet(t_path, index=False)
    return m_path, c_path, t_path


def test_load_nuggets_multimodal_table_filters_and_joins(tmp_path: Path):
    m_path, c_path, t_path = _make_synthetic_silver_tables(tmp_path)
    df = load_nuggets_multimodal_table(m_path, c_path, t_path)

    assert len(df) == 2
    assert list(df["GAME_ID"]) == ["001", "002"]
    assert ((df["HOME_ABBREVIATION"] == "DEN") | (df["AWAY_ABBREVIATION"] == "DEN")).all()
    assert set(CELESTIAL_NUM_FEATURES).issubset(df.columns)
    assert set(TAROT_STATE_COLS + TAROT_COUNT_COLS).issubset(df.columns)


def test_oracle_nuggets_dataset_fit_and_transform(tmp_path: Path, monkeypatch):
    m_path, c_path, t_path = _make_synthetic_silver_tables(tmp_path)
    df = load_nuggets_multimodal_table(m_path, c_path, t_path)

    class DummyNBADataset:
        def __init__(self, matchups_df, **kwargs):
            self._n = len(matchups_df)

        def __getitem__(self, idx):
            return {
                "home_seq": torch.zeros(10, 4),
                "home_mask": torch.zeros(10, dtype=torch.bool),
                "away_seq": torch.zeros(10, 4),
                "away_mask": torch.zeros(10, dtype=torch.bool),
                "ctx": torch.zeros(6),
                "y_win": torch.tensor(1.0),
                "y_margin": torch.tensor(5.0),
            }

    monkeypatch.setattr(oracle_ds_mod, "NBAMatchupDataset", DummyNBADataset)

    # Validation split without fitted scalers must fail loudly
    with pytest.raises(ValueError, match="Pass fitted celestial_scaler"):
        OracleNuggetsDataset(
            nuggets_df=df,
            all_teams_df=pd.DataFrame(),
            seq_scaler=StandardScaler(),
            ctx_scaler=StandardScaler(),
            fit_witchy_scalers=False,
        )

    # Train split fits scalers and returns expected tensor shapes & dtypes
    train_ds = OracleNuggetsDataset(
        nuggets_df=df,
        all_teams_df=pd.DataFrame(),
        seq_scaler=StandardScaler(),
        ctx_scaler=StandardScaler(),
        fit_witchy_scalers=True,
    )
    assert len(train_ds) == 2
    sample = train_ds[0]
    assert sample["celestial_num"].shape == (len(CELESTIAL_NUM_FEATURES),)
    assert sample["celestial_num"].dtype == torch.float32
    assert sample["moon_zodiac_id"].dtype == torch.long
    assert sample["sun_zodiac_id"].dtype == torch.long
    assert sample["tarot_state_ids"].shape == (3,)
    assert sample["tarot_state_ids"].dtype == torch.long
    assert sample["tarot_counts"].shape == (len(TAROT_COUNT_COLS),)
    assert sample["tarot_counts"].dtype == torch.float32

    # Val split reuses train scalers cleanly
    val_ds = OracleNuggetsDataset(
        nuggets_df=df,
        all_teams_df=pd.DataFrame(),
        seq_scaler=StandardScaler(),
        ctx_scaler=StandardScaler(),
        celestial_scaler=train_ds.celestial_scaler,
        tarot_count_scaler=train_ds.tarot_count_scaler,
        fit_witchy_scalers=False,
    )
    assert torch.allclose(val_ds[0]["celestial_num"], train_ds[0]["celestial_num"])


def test_to_nuggets_perspective_flips_away_games():
    split_df = pd.DataFrame(
        {
            "HOME_ABBREVIATION": ["DEN", "LAL", "DEN", "BOS"],
            "HOME_WIN": [1.0, 0.0, 0.0, 1.0],
            "MARGIN": [8.0, -5.0, -4.0, 12.0],
        }
    )
    home_probs = np.array([0.70, 0.30, 0.60, 0.80])
    home_margins = np.array([6.0, -4.0, 3.0, 9.0])

    y_win, p_win, y_margin, pred_margin = to_nuggets_perspective(
        split_df, home_probs, home_margins
    )

    np.testing.assert_allclose(y_win, [1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(p_win, [0.70, 0.70, 0.60, 0.20])
    np.testing.assert_allclose(y_margin, [8.0, 5.0, -4.0, -12.0])
    np.testing.assert_allclose(pred_margin, [6.0, 4.0, 3.0, -9.0])

    metrics = evaluate_nuggets(split_df, home_probs, home_margins, np.array([0.1, 0.2, 0.1, 0.2]))
    assert metrics["n_games"] == 4
    assert metrics["accuracy"] == 0.75
    assert metrics["mean_vibe_gate"] == 0.15
    assert 0.0 <= metrics["brier"] <= 1.0


def test_move_batch_enforces_expected_dtypes():
    raw = {
        "home_seq": torch.zeros(2, 10, 4, dtype=torch.float64),
        "home_mask": torch.zeros(2, 10, dtype=torch.int32),
        "away_seq": torch.zeros(2, 10, 4, dtype=torch.float64),
        "away_mask": torch.zeros(2, 10, dtype=torch.int32),
        "ctx": torch.zeros(2, 6, dtype=torch.float64),
        "celestial_num": torch.zeros(2, 23, dtype=torch.float64),
        "moon_zodiac_id": torch.zeros(2, dtype=torch.int32),
        "sun_zodiac_id": torch.zeros(2, dtype=torch.int32),
        "tarot_state_ids": torch.zeros(2, 3, dtype=torch.int32),
        "tarot_counts": torch.zeros(2, 2, dtype=torch.float64),
        "y_win": torch.ones(2, dtype=torch.float64),
        "y_margin": torch.ones(2, dtype=torch.float64),
    }
    moved = move_batch(raw, torch.device("cpu"))
    assert moved["home_seq"].dtype == torch.float32
    assert moved["home_mask"].dtype == torch.bool
    assert moved["moon_zodiac_id"].dtype == torch.long
    assert moved["tarot_state_ids"].dtype == torch.long