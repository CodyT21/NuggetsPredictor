from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from src.models.gated_oracle import (
    CELESTIAL_NUM_FEATURES,
    TAROT_COUNT_COLS,
    TAROT_STATE_COLS,
)
from src.models.nba_dataset import NBAMatchupDataset


def load_nuggets_multimodal_table(
    matchups_path: Path | str = "data/silver/nba/all_nba_matchups.parquet",
    celestial_path: Path | str = "data/silver/witchy/celestial_features.parquet",
    tarot_path: Path | str = "data/silver/witchy/tarot_spreads.parquet",
) -> pd.DataFrame:
    """Filter all_nba_matchups to Denver Nuggets games and join Celestial + Tarot Silver tables."""
    matchups = pd.read_parquet(matchups_path)
    den_mask = (
        (matchups["HOME_ABBREVIATION"] == "DEN") | (matchups["AWAY_ABBREVIATION"] == "DEN")
    )
    den = matchups.loc[den_mask].copy()
    den["GAME_ID"] = den["GAME_ID"].astype(str)

    celestial = pd.read_parquet(celestial_path)
    celestial["GAME_ID"] = celestial["GAME_ID"].astype(str)

    tarot = pd.read_parquet(tarot_path)
    tarot["GAME_ID"] = tarot["GAME_ID"].astype(str)

    merged = (
        den.merge(celestial, on="GAME_ID", how="inner", validate="one_to_one")
        .merge(tarot, on="GAME_ID", how="inner", validate="one_to_one")
        .sort_values(["GAME_DATE", "GAME_ID"])
        .reset_index(drop=True)
    )

    if len(merged) != len(den):
        missing = len(den) - len(merged)
        print(f"Warning: {missing} Nuggets games missing celestial or tarot rows (kept {len(merged):,}).")

    return merged


class OracleNuggetsDataset(Dataset):
    """
    Multimodal dataset combining:
      - Branch A inputs via NBAMatchupDataset (using pre-trained Branch A scalers)
      - Branch B inputs (Celestial continuous + Zodiac IDs + Tarot 3-card state IDs & counts)
    """

    def __init__(
        self,
        nuggets_df: pd.DataFrame,
        all_teams_df: pd.DataFrame,
        seq_scaler: StandardScaler,
        ctx_scaler: StandardScaler,
        seq_len: int = 10,
        celestial_scaler: StandardScaler | None = None,
        tarot_count_scaler: StandardScaler | None = None,
        fit_witchy_scalers: bool = False,
    ):
        self.df = nuggets_df.reset_index(drop=True)

        # Reuse Branch A dataset & scalers so pre-trained Transformer inputs stay aligned
        self.nba_ds = NBAMatchupDataset(
            matchups_df=self.df,
            all_teams_df=all_teams_df,
            seq_len=seq_len,
            seq_scaler=seq_scaler,
            ctx_scaler=ctx_scaler,
            fit_scalers=False,
        )

        cel_raw = self.df[CELESTIAL_NUM_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)
        cnt_raw = self.df[TAROT_COUNT_COLS].fillna(0.0).to_numpy(dtype=np.float32)

        if fit_witchy_scalers:
            self.celestial_scaler = StandardScaler().fit(cel_raw)
            self.tarot_count_scaler = StandardScaler().fit(cnt_raw)
        else:
            if celestial_scaler is None or tarot_count_scaler is None:
                raise ValueError("Pass fitted celestial_scaler and tarot_count_scaler for val/test splits.")
            self.celestial_scaler = celestial_scaler
            self.tarot_count_scaler = tarot_count_scaler

        self.cel_scaled = self.celestial_scaler.transform(cel_raw).astype(np.float32)
        self.cnt_scaled = self.tarot_count_scaler.transform(cnt_raw).astype(np.float32)

        self.moon_zodiac = self.df["moon_zodiac_id"].to_numpy(dtype=np.int64)
        self.sun_zodiac = self.df["sun_zodiac_id"].to_numpy(dtype=np.int64)
        self.tarot_states = self.df[TAROT_STATE_COLS].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.nba_ds[idx]
        item.update(
            {
                "celestial_num": torch.from_numpy(self.cel_scaled[idx]),      # (F_cel,)
                "moon_zodiac_id": torch.tensor(self.moon_zodiac[idx], dtype=torch.long),
                "sun_zodiac_id": torch.tensor(self.sun_zodiac[idx], dtype=torch.long),
                "tarot_state_ids": torch.from_numpy(self.tarot_states[idx]),  # (3,)
                "tarot_counts": torch.from_numpy(self.cnt_scaled[idx]),       # (2,)
            }
        )
        return item