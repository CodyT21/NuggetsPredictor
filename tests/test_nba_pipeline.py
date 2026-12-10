import pandas as pd

def test_era_drift_removed():
    df = pd.read_parquet("data/silver/nba/all_teams_enriched.parquet")
    rel_cols = [c for c in df.columns if c.startswith("REL_")]
    
    # Mean REL_OFF_RTG should hover near 0 across very different eras
    for col in rel_cols:
        early_mean = df.loc[df["SEASON_STR"] == "2007-08", f"{col}"].mean()
        modern_mean = df.loc[df["SEASON_STR"] == "2024-25", f"{col}"].mean()

        assert abs(early_mean) < 1.5, f"2007-08 {col} not centered: {early_mean:.2f}"
        assert abs(modern_mean) < 1.5, f"2024-25 {col} not centered: {modern_mean:.2f}"

    # 2020 Bubble flag check
    bubble = df[(df["GAME_DATE"] >= "2020-07-30") & (df["GAME_DATE"] <= "2020-10-11")]
    if not bubble.empty:
        assert (bubble["IS_NEUTRAL"] == 1).all()

def test_all_nba_matchups_integrity():
    teams = pd.read_parquet("data/silver/nba/all_teams_enriched.parquet")
    games = pd.read_parquet("data/silver/nba/all_nba_matchups.parquet")

    assert games["GAME_ID"].is_unique
    assert len(games) * 2 == len(teams)
    assert (games["HOME_ABBREVIATION"] != games["AWAY_ABBREVIATION"]).all()

def test_every_game_has_one_home_and_one_away():
    teams = pd.read_parquet("data/silver/nba/all_teams_enriched.parquet")
    per_game = teams.groupby("GAME_ID")["IS_HOME"].agg(["count", "sum"])

    assert (per_game["count"] == 2).all(), "Found game without exactly 2 team rows"
    assert (per_game["sum"] == 1).all(), "Found game without exactly 1 home and 1 away row"