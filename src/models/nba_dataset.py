from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

# Per-game stats from each team's PREVIOUS 10 games (era-adjusted)
SEQ_FEATURES = [
    "REL_OFF_RTG",
    "REL_DEF_RTG",
    "NET_RTG",
    "REL_POSS",
    "REL_EFG_PCT",
    "REL_TOV_RATE",
    "REL_FT_RATE",
    "WIN",
    "IS_HOME",
    "REST_DAYS",
    "IS_B2B",
]

# Pre-tipoff context for the target game
CTX_FEATURES = [
    "IS_NEUTRAL",
    "HOME_REST_DAYS",
    "HOME_IS_B2B",
    "AWAY_REST_DAYS",
    "AWAY_IS_B2B",
    "DIFF_REST_DAYS",
]


class NBAMatchupDataset(Dataset):
    def __init__(
        self,
        matchups_df: pd.DataFrame,
        all_teams_df: pd.DataFrame,
        seq_len: int = 10,
        seq_scaler: StandardScaler | None = None,
        ctx_scaler: StandardScaler | None = None,
        fit_scalers: bool = False,
    ):
        self.seq_len = seq_len
        self.matchups = matchups_df.reset_index(drop=True)

        # Clean & sort team logs strictly chronologically
        teams = all_teams_df.sort_values(["TEAM_ID", "SEASON_STR", "GAME_DATE", "GAME_ID"]).copy()
        seq_raw = teams[SEQ_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)
        ctx_raw = self.matchups[CTX_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)

        # Fit scalers ONLY on training split, then reuse for val/test
        if fit_scalers:
            train_seasons = set(self.matchups["SEASON_STR"].unique())
            train_team_mask = teams["SEASON_STR"].isin(train_seasons).to_numpy()
            self.seq_scaler = StandardScaler().fit(seq_raw[train_team_mask])
            self.ctx_scaler = StandardScaler().fit(ctx_raw)
        else:
            if seq_scaler is None or ctx_scaler is None:
                raise ValueError("Pass fitted seq_scaler and ctx_scaler for val/test splits.")
            self.seq_scaler = seq_scaler
            self.ctx_scaler = ctx_scaler

        seq_scaled = self.seq_scaler.transform(seq_raw).astype(np.float32)
        self.ctx_scaled = self.ctx_scaler.transform(ctx_raw).astype(np.float32)

        # Pre-index per-(TEAM_ID, SEASON_STR) arrays + game_id -> position map for fast O(1) slicing
        self.team_arrays: dict[tuple[int, str], np.ndarray] = {}
        self.game_pos: dict[tuple[int, str, str], int] = {}

        teams["__row_idx"] = np.arange(len(teams))
        for (team_id, season), grp in teams.groupby(["TEAM_ID", "SEASON_STR"], sort=False):
            idxs = grp["__row_idx"].to_numpy()
            self.team_arrays[(int(team_id), str(season))] = seq_scaled[idxs]
            for pos, gid in enumerate(grp["GAME_ID"].to_numpy()):
                self.game_pos[(int(team_id), str(season), str(gid))] = pos

        self.home_ids = self.matchups["TEAM_ID"].to_numpy(dtype=np.int64)
        self.away_ids = self.matchups["OPP_TEAM_ID"].to_numpy(dtype=np.int64)
        self.seasons = self.matchups["SEASON_STR"].astype(str).to_numpy()
        self.game_ids = self.matchups["GAME_ID"].astype(str).to_numpy()
        self.y_win = self.matchups["HOME_WIN"].to_numpy(dtype=np.float32)
        self.y_margin = self.matchups["MARGIN"].to_numpy(dtype=np.float32)

    def _get_prior_window(self, team_id: int, season: str, game_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (seq_len, F_seq) window strictly BEFORE game_id, plus boolean padding mask (True = pad)."""
        arr = self.team_arrays[(team_id, season)]
        pos = self.game_pos[(team_id, season, game_id)]  # Current game index -> slice [:pos] only

        start = max(0, pos - self.seq_len)
        window = arr[start:pos]  # Strictly prior games: zero leakage
        n_valid = len(window)

        padded = np.zeros((self.seq_len, arr.shape[1]), dtype=np.float32)
        mask = np.ones(self.seq_len, dtype=bool)  # True = masked out in PyTorch Transformer

        if n_valid > 0:
            # Right-align so index -1 is always the most recent game (t - 1)
            padded[-n_valid:] = window
            mask[-n_valid:] = False

        return padded, mask

    def __len__(self) -> int:
        return len(self.matchups)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        gid = self.game_ids[idx]
        season = self.seasons[idx]

        home_seq, home_mask = self._get_prior_window(int(self.home_ids[idx]), season, gid)
        away_seq, away_mask = self._get_prior_window(int(self.away_ids[idx]), season, gid)

        return {
            "home_seq": torch.from_numpy(home_seq),       # (T, F_seq)
            "home_mask": torch.from_numpy(home_mask),     # (T,) bool
            "away_seq": torch.from_numpy(away_seq),       # (T, F_seq)
            "away_mask": torch.from_numpy(away_mask),     # (T,) bool
            "ctx": torch.from_numpy(self.ctx_scaled[idx]),# (F_ctx,)
            "y_win": torch.tensor(self.y_win[idx]),       # ()
            "y_margin": torch.tensor(self.y_margin[idx]), # ()
        }