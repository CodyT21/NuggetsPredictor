from pathlib import Path
import numpy as np
import pandas as pd

BRONZE_DIR = Path("data/bronze/nba")
SILVER_DIR = Path("data/silver/nba")
SILVER_DIR.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 10
ERA_DRIFT_COLS = ["OFF_RTG", "DEF_RTG", "POSS", "EFG_PCT", "TOV_RATE", "FT_RATE"]
ROLL_COLS = [
    "ROLL10_REL_OFF_RTG",
    "ROLL10_REL_DEF_RTG",
    "ROLL10_NET_RTG",
    "ROLL10_REL_POSS",
    "ROLL10_REL_EFG_PCT",
    "ROLL10_REL_TOV_RATE",
    "ROLL10_REL_FT_RATE",
    "ROLL10_WIN",
]

def load_bronze_logs() -> pd.DataFrame:
    files = sorted(BRONZE_DIR.glob("team_gamelogs_*.parquet"))
    if not files:
        raise FileNotFoundError("No bronze NBA gamelog parquet files found. Run src/ingest/nba.py first.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    return df.drop_duplicates(subset=["GAME_ID", "TEAM_ID"]).reset_index(drop=True)


def load_bronze_times() -> pd.DataFrame:
    files = sorted(BRONZE_DIR.glob("team_gametimes_*.parquet"))
    if not files:
        raise FileNotFoundError("No bronze NBA game times parquet files found. Run src/ingest/nba.py first.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.drop_duplicates(subset=["gameId"]).reset_index(drop=True)


def add_efficiency_and_context(df: pd.DataFrame) -> pd.DataFrame:
    # Self-join on GAME_ID to get opponent points & team abbreviation for every row
    opp = df[["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS", "FGA", "FTA", "OREB", "TOV"]].rename(
        columns={
            "TEAM_ID": "OPP_TEAM_ID",
            "TEAM_ABBREVIATION": "OPP_ABBREVIATION",
            "PTS": "OPP_PTS",
            "FGA": "OPP_FGA",
            "FTA": "OPP_FTA",
            "OREB": "OPP_OREB",
            "TOV": "OPP_TOV",
        }
    )
    merged = df.merge(opp, on="GAME_ID", how="inner")
    merged = merged[merged["TEAM_ID"] != merged["OPP_TEAM_ID"]].copy()

    # Standard NBA possession & Four Factors estimates
    merged["POSS"] = (
        merged["FGA"] + 0.44 * merged["FTA"] - merged["OREB"] + merged["TOV"]
    ).clip(lower=1.0)
    merged["OPP_POSS"] = (
        merged["OPP_FGA"] + 0.44 * merged["OPP_FTA"] - merged["OPP_OREB"] + merged["OPP_TOV"]
    ).clip(lower=1.0)

    merged["OFF_RTG"] = 100.0 * merged["PTS"] / merged["POSS"]
    merged["DEF_RTG"] = 100.0 * merged["OPP_PTS"] / merged["OPP_POSS"]
    merged["NET_RTG"] = merged["OFF_RTG"] - merged["DEF_RTG"]
    merged["EFG_PCT"] = (merged["FGM"] + 0.5 * merged["FG3M"]) / merged["FGA"].clip(lower=1.0)
    merged["TOV_RATE"] = merged["TOV"] / merged["POSS"]
    merged["FT_RATE"] = merged["FTA"] / merged["FGA"].clip(lower=1.0)

    # Game-level context known BEFORE tip-off
    merged["IS_HOME"] = merged["MATCHUP"].str.contains("vs.").astype(int)
    merged["WIN"] = (merged["WL"] == "W").astype(int)
    merged["MARGIN"] = merged["PTS"] - merged["OPP_PTS"]

    # Detect neutral-site games where both teams were marked away (sum == 0) or home (sum == 2)
    home_counts = merged.groupby("GAME_ID")["IS_HOME"].transform("sum")
    neutral_matchup = home_counts != 1
    bubble_dates = (merged["GAME_DATE"] >= "2020-07-30") & (merged["GAME_DATE"] <= "2020-10-11")
    merged["IS_NEUTRAL"] = (neutral_matchup | bubble_dates).astype(int)

    # Assign a deterministic nominal home team (lowest TEAM_ID) so 1-row-per-game merges stay 1:1
    if neutral_matchup.any():
        min_team_id = merged.groupby("GAME_ID")["TEAM_ID"].transform("min")
        merged.loc[neutral_matchup, "IS_HOME"] = (
            merged.loc[neutral_matchup, "TEAM_ID"] == min_team_id.loc[neutral_matchup]
        ).astype(int)

    # Sort strictly chronologically per team before computing rest & rolling stats
    merged = merged.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    # Rest days (capped at 7 to avoid offseason spikes skewing scalers)
    merged["REST_DAYS"] = (
        merged.groupby(["TEAM_ID", "SEASON_STR"])["GAME_DATE"]
        .diff()
        .dt.days
        .fillna(7)
        .clip(upper=7)
    )
    merged["IS_B2B"] = (merged["REST_DAYS"] == 1).astype(int)
    return merged

ERA_DRIFT_COLS = ["OFF_RTG", "DEF_RTG", "POSS", "EFG_PCT", "TOV_RATE", "FT_RATE"]


def add_era_adjusted_features(
    df: pd.DataFrame,
    prior_weight: float = 100.0,
) -> pd.DataFrame:
    """
    Create leak-free league-relative stats (REL_*) to remove 2006-2026 era drift.
    For each game date d, the league baseline uses only games played strictly
    before date d in the current season, shrunk toward the prior season's mean.
    """
    df = df.copy()

    # 1. Final league mean per season, shifted by 1 season (no current-season leakage)
    season_means = (
        df.groupby("SEASON_STR", as_index=True)[ERA_DRIFT_COLS]
        .mean()
        .sort_index()
        .shift(1)
    )

    # 2. Daily league sums & game counts per (SEASON_STR, GAME_DATE)
    daily = (
        df.groupby(["SEASON_STR", "GAME_DATE"], as_index=False)
        .agg(
            DAY_COUNT=("GAME_ID", "size"),
            **{f"{c}_SUM": (c, "sum") for c in ERA_DRIFT_COLS},
        )
        .sort_values(["SEASON_STR", "GAME_DATE"])
    )

    # 3. Cumulative sums strictly BEFORE GAME_DATE within each season
    daily["PRIOR_COUNT"] = (
        daily.groupby("SEASON_STR")["DAY_COUNT"]
        .transform(lambda s: s.cumsum().shift(1).fillna(0.0))
    )

    for col in ERA_DRIFT_COLS:
        prior_sum = (
            daily.groupby("SEASON_STR")[f"{col}_SUM"]
            .transform(lambda s: s.cumsum().shift(1).fillna(0.0))
        )
        prev_season_avg = daily["SEASON_STR"].map(season_means[col])

        # Empirical Bayes shrinkage: smoothly transitions from prior season to current season
        # For the very first season (2006-07) where prev_season_avg is NaN, use pure expanding mean
        has_prior = prev_season_avg.notna()
        shrunk_mean = (prior_sum + prior_weight * prev_season_avg) / (
            daily["PRIOR_COUNT"] + prior_weight
        )
        expanding_mean = prior_sum / daily["PRIOR_COUNT"].replace(0.0, np.nan)

        daily[f"LG_{col}"] = np.where(has_prior, shrunk_mean, expanding_mean)

    lg_cols = [f"LG_{c}" for c in ERA_DRIFT_COLS]
    df = df.merge(
        daily[["SEASON_STR", "GAME_DATE"] + lg_cols],
        on=["SEASON_STR", "GAME_DATE"],
        how="left",
        validate="many_to_one",
    )

    # 4. Compute per-game era-adjusted (relative) stats
    for col in ERA_DRIFT_COLS:
        df[f"REL_{col}"] = df[col] - df[f"LG_{col}"]

    # 5. Flag 2020 Orlando Bubble neutral-site games (no home court / altitude advantage)
    df["IS_NEUTRAL"] = (
        (df["GAME_DATE"] >= "2020-07-30") & (df["GAME_DATE"] <= "2020-10-11")
    ).astype(int)

    return df


def add_shifted_rolling_features(df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    stat_cols = [
        "OFF_RTG", "DEF_RTG", "NET_RTG", "POSS", "EFG_PCT", "TOV_RATE", "FT_RATE", "WIN",
        "REL_OFF_RTG", "REL_DEF_RTG", "REL_POSS", "REL_EFG_PCT", "REL_TOV_RATE", "REL_FT_RATE",
    ]

    grouped = df.groupby(["TEAM_ID", "SEASON_STR"], group_keys=False)
    for col in stat_cols:
        df[f"ROLL{window}_{col}"] = grouped[col].transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
        )

    df["GAMES_PLAYED_SEASON"] = grouped.cumcount()
    return df

def add_gametimes(gamelogs_df: pd.DataFrame, gametimes_df: pd.DataFrame) -> pd.DataFrame:
    # Ensure matching dtypes first (zero-padded strings for NBA game IDs)
    gamelogs_df["GAME_ID"] = gamelogs_df["GAME_ID"].astype(str).str.zfill(10)
    gametimes_df["gameId"] = gametimes_df["gameId"].astype(str).str.zfill(10)
    
    merged = (
        gamelogs_df.merge(gametimes_df,
                          left_on="GAME_ID",
                          right_on="gameId",
                          how="left",
                          )
        .drop(columns=["gameId"])
    )
    return merged

def build_nuggets_silver() -> None:
    raw_logs = load_bronze_logs()
    raw_times = load_bronze_times()
    enriched = add_efficiency_and_context(raw_logs)
    enriched = add_era_adjusted_features(enriched, prior_weight=100.0)
    enriched = add_shifted_rolling_features(enriched, window=ROLLING_WINDOW)
    enriched = add_gametimes(enriched, raw_times)

    # Save full 30-team table (needed later to extract 10-game PyTorch sequence tensors)
    enriched.to_parquet(SILVER_DIR / "all_teams_enriched.parquet", index=False)

    # Build the 1-row-per-game Nuggets canonical spine with opponent pre-game rolling stats
    roll_cols = [c for c in enriched.columns if c.startswith(f"ROLL{ROLLING_WINDOW}_")]
    opp_pregame = enriched[
        ["GAME_ID", "TEAM_ID", "REST_DAYS", "IS_B2B", "GAMES_PLAYED_SEASON"] + roll_cols
    ].rename(
        columns={
            "TEAM_ID": "OPP_TEAM_ID",
            "REST_DAYS": "OPP_REST_DAYS",
            "IS_B2B": "OPP_IS_B2B",
            "GAMES_PLAYED_SEASON": "OPP_GAMES_PLAYED_SEASON",
            **{c: f"OPP_{c}" for c in roll_cols},
        }
    )

    den = enriched[enriched["TEAM_ABBREVIATION"] == "DEN"].copy()
    nuggets_spine = den.merge(opp_pregame, on=["GAME_ID", "OPP_TEAM_ID"], how="inner")
    nuggets_spine = nuggets_spine.sort_values("GAME_DATE").reset_index(drop=True)

    out_path = SILVER_DIR / "nuggets_game_spine.parquet"
    nuggets_spine.to_parquet(out_path, index=False)
    print(f"Saved {len(nuggets_spine):,} Nuggets games -> {out_path}")


def build_all_nba_matchups(path: Path = SILVER_DIR / "all_teams_enriched.parquet") -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(path)

    home = df[df["IS_HOME"] == 1].copy()
    away = df[df["IS_HOME"] == 0][
        ["GAME_ID", "TEAM_ABBREVIATION", "REST_DAYS", "IS_B2B", "GAMES_PLAYED_SEASON"] + ROLL_COLS
    ].rename(
        columns={
            "TEAM_ABBREVIATION": "AWAY_ABBREVIATION",
            "REST_DAYS": "AWAY_REST_DAYS",
            "IS_B2B": "AWAY_IS_B2B",
            "GAMES_PLAYED_SEASON": "AWAY_GAMES_PLAYED_SEASON",
            **{c: f"AWAY_{c}" for c in ROLL_COLS},
        }
    )

    games = home.merge(away, on="GAME_ID", how="inner", validate="one_to_one")
    games = games.rename(
        columns={
            "TEAM_ABBREVIATION": "HOME_ABBREVIATION",
            "REST_DAYS": "HOME_REST_DAYS",
            "IS_B2B": "HOME_IS_B2B",
            "GAMES_PLAYED_SEASON": "HOME_GAMES_PLAYED_SEASON",
            "WIN": "HOME_WIN",
            **{c: f"HOME_{c}" for c in ROLL_COLS},
        }
    )

    # Explicit Home - Away matchup differentials
    games["DIFF_NET_RTG"] = games["HOME_ROLL10_NET_RTG"] - games["AWAY_ROLL10_NET_RTG"]
    games["DIFF_HOME_OFF_VS_AWAY_DEF"] = (
        games["HOME_ROLL10_REL_OFF_RTG"] - games["AWAY_ROLL10_REL_DEF_RTG"]
    )
    games["DIFF_AWAY_OFF_VS_HOME_DEF"] = (
        games["AWAY_ROLL10_REL_OFF_RTG"] - games["HOME_ROLL10_REL_DEF_RTG"]
    )
    games["DIFF_REL_EFG_PCT"] = (
        games["HOME_ROLL10_REL_EFG_PCT"] - games["AWAY_ROLL10_REL_EFG_PCT"]
    )
    games["DIFF_WIN_RATE"] = games["HOME_ROLL10_WIN"] - games["AWAY_ROLL10_WIN"]
    games["DIFF_REST_DAYS"] = games["HOME_REST_DAYS"] - games["AWAY_REST_DAYS"]

    feature_cols = (
        ["IS_NEUTRAL", "HOME_REST_DAYS", "HOME_IS_B2B", "AWAY_REST_DAYS", "AWAY_IS_B2B"]
        + [f"HOME_{c}" for c in ROLL_COLS]
        + [f"AWAY_{c}" for c in ROLL_COLS]
        + [
            "DIFF_NET_RTG",
            "DIFF_HOME_OFF_VS_AWAY_DEF",
            "DIFF_AWAY_OFF_VS_HOME_DEF",
            "DIFF_REL_EFG_PCT",
            "DIFF_WIN_RATE",
            "DIFF_REST_DAYS",
        ]
    )

    games = games.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    out_path = SILVER_DIR / "all_nba_matchups.parquet"
    games.to_parquet(out_path, index=False)
    print(f"Saved {len(games):,} Games -> {out_path}")


if __name__ == "__main__":
    build_nuggets_silver()
    build_all_nba_matchups()