import time
from pathlib import Path
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog
from nba_api.stats.endpoints import scheduleleaguev2

BRONZE_DIR = Path("data/bronze/nba")
BRONZE_DIR.mkdir(parents=True, exist_ok=True)

SEASONS = [
    "1991-92", "1992-93", "1993-94", "1994-95", "1995-96",
    "1996-97", "1997-98", "1998-99", "1999-00", "2000-01",
    "2001-02", "2002-03", "2003-04", "2004-05", "2005-06",
    "2006-07", "2007-08", "2008-09", "2009-10", "2010-11",
    "2011-12", "2012-13", "2013-14", "2014-15", "2015-16",
    "2016-17", "2017-18", "2018-19", "2019-20", "2020-21", 
    "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", 
    "2026-27"
]
CURRENT_SEASON = "2026-27"

# Custom headers reduce silent timeouts from stats.nba.com
CUSTOM_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nba.com/",
    "Connection": "keep-alive",
}


def fetch_season_logs(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Fetch all team game logs for a single NBA season with retry logic."""
    retries = 3
    for attempt in range(retries):
        try:
            endpoint = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation="T",
                headers=CUSTOM_HEADERS,
                timeout=30,
            )
            df = endpoint.get_data_frames()[0]
            df["SEASON_STR"] = season
            df["SEASON_TYPE"] = season_type
            return df
        except Exception as exc:
            wait = 2 * (attempt + 1)
            print(f"[{season} - {season_type}] Attempt {attempt + 1} failed: {exc}. Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {season} ({season_type}) after {retries} attempts.")

def fetch_game_times(season: str) -> pd.DataFrame:
    """Fetch all Nuggets game start and end times for a single NBA season with retry logic."""
    retries = 3
    for attempt in range(retries):
        try:
            df = scheduleleaguev2.ScheduleLeagueV2(season=season).season_games.get_data_frame()
            cols = [
                    "gameId", "gameDateTimeUTC", "gameStatusText",
                    "arenaName", "homeTeam_teamId", "awayTeam_teamId",
                ]
            return df[cols]
        except Exception as exc:
            wait = 2 * (attempt + 1)
            print(f"[{season}] Attempt {attempt + 1} failed: {exc}. Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {season} game times after {retries} attempts.")

def refresh_gamedata(data_src: str = "gamelogs", force_refresh_all: bool=False) -> None:
    # def run_nba_bronze(force_refresh_all: bool = False) -> None:
    for season in SEASONS:
        out_path = BRONZE_DIR / f"team_{data_src}_{season}.parquet"
        if out_path.exists() and not force_refresh_all and season != CURRENT_SEASON:
            print(f"Skipping cached season: {season}")
            continue

        frames = []
        if data_src == "gamelogs":
            for s_type in ["Regular Season", "Playoffs"]:
                season_logs_df = fetch_season_logs(season, season_type=s_type)
                if not season_logs_df.empty:
                    frames.append(season_logs_df)
                time.sleep(1.2)  # Stay well below rate limits
        if data_src == "gametimes":
            season_times_df = fetch_game_times(season)
            if not season_times_df.empty:
                frames.append(season_times_df)
            time.sleep(1.2)

        if frames:
            df = pd.concat(frames, ignore_index=True)
            df.to_parquet(out_path, index=False)
            print(f"Saved {len(df):,} rows -> {out_path}")

def run_nba_bronze(force_refresh_all: bool=False) -> None:
    refresh_gamedata("gamelogs")
    refresh_gamedata("gametimes")
    print('Data refresh completed.')


if __name__ == "__main__":
    run_nba_bronze()