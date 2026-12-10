import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from nba_api.stats.endpoints import scheduleleaguev2
from nba_api.stats.static import teams as nba_teams

from src.features.celestial_silver import compute_celestial_features
from src.features.tarot_silver import draw_deterministic_spread, load_tarot_deck
from src.models.gated_oracle import (
    CELESTIAL_NUM_FEATURES,
    TAROT_COUNT_COLS,
    TAROT_STATE_COLS,
    GatedOracleNet,
)
from src.models.nba_dataset import CTX_FEATURES, SEQ_FEATURES
from src.models.train_nba import get_device

ALL_TEAMS_PATH = Path("data/silver/nba/all_teams_enriched.parquet")
NBA_CKPT_PATH = Path("checkpoints/nba_branch_a_best.pt")
NBA_SCALERS_PATH = Path("checkpoints/nba_branch_a_scalers.joblib")
ORACLE_CKPT_PATH = Path("checkpoints/oracle_gated_best.pt")
WITCHY_SCALERS_PATH = Path("checkpoints/oracle_witchy_scalers.joblib")
TAROT_EMB_PATH = Path("data/gold/tarot_card_embeddings.pt")

DEN_TEAM_ID = 1610612743
SEQ_LEN = 10


def infer_nba_season(dt_utc: datetime) -> str:
    """Map a UTC date to NBA season string (e.g., Dec 2026 -> '2026-27')."""
    start_year = dt_utc.year if dt_utc.month >= 10 else dt_utc.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def fetch_next_nuggets_game(season_str: str) -> dict:
    """Fetch the next unplayed or live Denver Nuggets matchup from NBA ScheduleLeagueV2."""
    sched = scheduleleaguev2.ScheduleLeagueV2(season=season_str).get_data_frames()[0]

    den_games = sched[
        (sched["homeTeam_teamId"] == DEN_TEAM_ID)
        | (sched["awayTeam_teamId"] == DEN_TEAM_ID)
    ].copy()

    den_games["tipoff_utc"] = pd.to_datetime(den_games["gameDateTimeUTC"], utc=True, errors="coerce")
    # gameStatus: 1 = Scheduled, 2 = In Progress, 3 = Final
    upcoming = den_games[den_games["gameStatus"].isin([1, 2])].sort_values("tipoff_utc")

    if upcoming.empty:
        raise RuntimeError(
            f"No upcoming Denver Nuggets games found in {season_str}. "
            "Use --opp and --tipoff-utc for a manual matchup."
        )

    row = upcoming.iloc[0]
    home_id = int(row["homeTeam_teamId"])
    away_id = int(row["awayTeam_teamId"])
    home_abbr = str(row["homeTeam_teamTricode"])
    away_abbr = str(row["awayTeam_teamTricode"])
    tipoff_utc = row["tipoff_utc"]
    # Local Mountain Time date aligns with NBA schedule date for Tarot seeding
    game_date_mt = tipoff_utc.tz_convert("America/Denver").strftime("%Y-%m-%d")

    return {
        "game_id": str(row["gameId"]),
        "season_str": season_str,
        "tipoff_utc": tipoff_utc,
        "game_date_str": game_date_mt,
        "home_id": home_id,
        "away_id": away_id,
        "home_abbr": home_abbr,
        "away_abbr": away_abbr,
        "is_den_home": home_id == DEN_TEAM_ID,
        "opp_abbr": away_abbr if home_id == DEN_TEAM_ID else home_abbr,
        "is_neutral": float(row.get("isNeutral", 0) or 0),
    }


def build_manual_matchup(
    opp_abbr: str,
    is_den_home: bool,
    tipoff_utc_str: str | None,
    is_neutral: bool = False,
) -> dict:
    """Construct a matchup dictionary from CLI flags (offline / hypothetical testing)."""
    opp_abbr = opp_abbr.upper()
    team_lookup = {t["abbreviation"]: int(t["id"]) for t in nba_teams.get_teams()}
    if opp_abbr not in team_lookup:
        raise ValueError(f"Unknown NBA team abbreviation: {opp_abbr}")

    if tipoff_utc_str:
        tipoff_utc = pd.to_datetime(tipoff_utc_str, utc=True)
    else:
        # Default to 7:00 PM Mountain Time today
        now_mt = pd.Timestamp.now(tz="America/Denver").normalize() + pd.Timedelta(hours=19)
        tipoff_utc = now_mt.tz_convert("UTC")

    season_str = infer_nba_season(tipoff_utc.to_pydatetime())
    game_date_mt = tipoff_utc.tz_convert("America/Denver").strftime("%Y-%m-%d")

    home_id = DEN_TEAM_ID if is_den_home else team_lookup[opp_abbr]
    away_id = team_lookup[opp_abbr] if is_den_home else DEN_TEAM_ID
    home_abbr = "DEN" if is_den_home else opp_abbr
    away_abbr = opp_abbr if is_den_home else "DEN"

    return {
        "game_id": f"LIVE_{game_date_mt.replace('-', '')}_{home_abbr}_{away_abbr}",
        "season_str": season_str,
        "tipoff_utc": tipoff_utc,
        "game_date_str": game_date_mt,
        "home_id": home_id,
        "away_id": away_id,
        "home_abbr": home_abbr,
        "away_abbr": away_abbr,
        "is_den_home": is_den_home,
        "opp_abbr": opp_abbr,
        "is_neutral": float(is_neutral),
    }


def build_team_sequence(
    all_teams_df: pd.DataFrame,
    team_id: int,
    season_str: str,
    target_date_str: str,
    seq_scaler,
    seq_len: int = SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, float, str | None]:
    """
    Slice a team's last `seq_len` games strictly prior to `target_date_str` in `season_str`.
    Returns (padded_seq, pad_mask, rest_days, last_game_date_str).
    """
    target_dt = pd.Timestamp(target_date_str)
    team_df = all_teams_df[
        (all_teams_df["TEAM_ID"] == team_id)
        & (all_teams_df["SEASON_STR"].astype(str) == season_str)
        & (pd.to_datetime(all_teams_df["GAME_DATE"]) < target_dt)
    ].sort_values(["GAME_DATE", "GAME_ID"])

    padded = np.zeros((seq_len, len(SEQ_FEATURES)), dtype=np.float32)
    mask = np.ones(seq_len, dtype=bool)

    if team_df.empty:
        return padded, mask, 3.0, None

    window_df = team_df.tail(seq_len)
    raw = window_df[SEQ_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)
    scaled = seq_scaler.transform(raw).astype(np.float32)

    n_valid = len(scaled)
    padded[-n_valid:] = scaled
    mask[-n_valid:] = False

    last_game_dt = pd.to_datetime(team_df["GAME_DATE"].iloc[-1])
    rest_days = float(max(1, (target_dt - last_game_dt).days))
    return padded, mask, rest_days, last_game_dt.strftime("%Y-%m-%d")


@torch.no_grad()
def predict_matchup(matchup: dict) -> dict:
    device = get_device()
    all_teams_df = pd.read_parquet(ALL_TEAMS_PATH)
    nba_scalers = joblib.load(NBA_SCALERS_PATH)
    witchy_scalers = joblib.load(WITCHY_SCALERS_PATH)

    # 1. Branch A inputs (prior 10-game sequences + rest context)
    home_seq, home_mask, home_rest, home_last = build_team_sequence(
        all_teams_df,
        matchup["home_id"],
        matchup["season_str"],
        matchup["game_date_str"],
        nba_scalers["seq_scaler"],
    )
    away_seq, away_mask, away_rest, away_last = build_team_sequence(
        all_teams_df,
        matchup["away_id"],
        matchup["season_str"],
        matchup["game_date_str"],
        nba_scalers["seq_scaler"],
    )

    # Warn if Silver team logs appear stale relative to game date
    for abbr, rest, last_dt in [
        (matchup["home_abbr"], home_rest, home_last),
        (matchup["away_abbr"], away_rest, away_last),
    ]:
        if last_dt is None:
            print(f"Warning: No {matchup['season_str']} games found for {abbr} (using season-opener mask).")
        elif rest > 7:
            print(
                f"Warning: Latest Silver log for {abbr} is {last_dt} ({int(rest)} days prior). "
                "Refresh nba_silver.py if recent games are missing."
            )

    ctx_map = {
        "IS_NEUTRAL": matchup["is_neutral"],
        "HOME_REST_DAYS": home_rest,
        "HOME_IS_B2B": float(home_rest <= 1.0),
        "AWAY_REST_DAYS": away_rest,
        "AWAY_IS_B2B": float(away_rest <= 1.0),
        "DIFF_REST_DAYS": home_rest - away_rest,
    }
    ctx_raw = np.array([[ctx_map[c] for c in CTX_FEATURES]], dtype=np.float32)
    ctx_scaled = nba_scalers["ctx_scaler"].transform(ctx_raw).astype(np.float32)

    # 2. Branch B inputs (Celestial + deterministic 3-card Tarot)
    cel_df = compute_celestial_features(
        pd.Series([matchup["game_id"]]),
        pd.Series([matchup["tipoff_utc"]]),
    )
    cel_row = cel_df.iloc[0]
    cel_raw = cel_df[CELESTIAL_NUM_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)
    cel_scaled = witchy_scalers["celestial_scaler"].transform(cel_raw).astype(np.float32)

    deck = load_tarot_deck()
    tarot = draw_deterministic_spread(matchup["game_date_str"], matchup["opp_abbr"], deck)
    tarot_states = np.array([[tarot[c] for c in TAROT_STATE_COLS]], dtype=np.int64)
    tarot_cnt_raw = np.array([[tarot[c] for c in TAROT_COUNT_COLS]], dtype=np.float32)
    tarot_cnt_scaled = witchy_scalers["tarot_count_scaler"].transform(tarot_cnt_raw).astype(np.float32)

    # 3. Load trained Gated Oracle checkpoint
    model = GatedOracleNet.from_pretrained(
        nba_ckpt_path=NBA_CKPT_PATH,
        tarot_emb_path=TAROT_EMB_PATH,
        map_location=device,
        freeze_branch_a=True,
        mode="gated",
    ).to(device)
    oracle_ckpt = torch.load(ORACLE_CKPT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(oracle_ckpt["model_state_dict"])
    model.eval()

    # 4. Build batch-size-1 tensors
    t_home_seq = torch.from_numpy(home_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
    t_home_mask = torch.from_numpy(home_mask).unsqueeze(0).to(device=device, dtype=torch.bool)
    t_away_seq = torch.from_numpy(away_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
    t_away_mask = torch.from_numpy(away_mask).unsqueeze(0).to(device=device, dtype=torch.bool)
    t_ctx = torch.from_numpy(ctx_scaled).to(device=device, dtype=torch.float32)

    t_cel = torch.from_numpy(cel_scaled).to(device=device, dtype=torch.float32)
    t_moon_z = torch.tensor([int(cel_row["moon_zodiac_id"])], dtype=torch.long, device=device)
    t_sun_z = torch.tensor([int(cel_row["sun_zodiac_id"])], dtype=torch.long, device=device)
    t_tarot_ids = torch.from_numpy(tarot_states).to(device=device, dtype=torch.long)
    t_tarot_cnt = torch.from_numpy(tarot_cnt_scaled).to(device=device, dtype=torch.float32)

    # Forward pass: Gated Oracle + Pure Branch A comparison
    out = model(
        home_seq=t_home_seq,
        home_mask=t_home_mask,
        away_seq=t_away_seq,
        away_mask=t_away_mask,
        ctx=t_ctx,
        celestial_num=t_cel,
        moon_zodiac_id=t_moon_z,
        sun_zodiac_id=t_sun_z,
        tarot_state_ids=t_tarot_ids,
        tarot_counts=t_tarot_cnt,
    )
    rat_logit, rat_margin = model.nba_net(t_home_seq, t_home_mask, t_away_seq, t_away_mask, t_ctx)

    home_prob_gated = float(torch.sigmoid(out["win_logit"]).item())
    home_margin_gated = float(out["margin_pred"].item())
    vibe_gate = float(out["vibe_gate"].item())

    home_prob_rat = float(torch.sigmoid(rat_logit).item())
    home_margin_rat = float(rat_margin.item())

    # Convert Home/Away outputs into Denver Nuggets perspective
    is_den_home = matchup["is_den_home"]
    den_prob_gated = home_prob_gated if is_den_home else 1.0 - home_prob_gated
    den_margin_gated = home_margin_gated if is_den_home else -home_margin_gated

    den_prob_rat = home_prob_rat if is_den_home else 1.0 - home_prob_rat
    den_margin_rat = home_margin_rat if is_den_home else -home_margin_rat

    return {
        "matchup": {
            "game_id": matchup["game_id"],
            "season": matchup["season_str"],
            "game_date_mt": matchup["game_date_str"],
            "tipoff_utc": matchup["tipoff_utc"].isoformat(),
            "matchup_label": f"{matchup['away_abbr']} @ {matchup['home_abbr']}",
            "den_is_home": is_den_home,
            "opp_abbr": matchup["opp_abbr"],
            "home_games_in_window": int((~home_mask).sum()),
            "away_games_in_window": int((~away_mask).sum()),
            "home_rest_days": home_rest,
            "away_rest_days": away_rest,
        },
        "prediction": {
            "den_win_prob_gated": round(den_prob_gated, 4),
            "den_margin_gated": round(den_margin_gated, 2),
            "den_win_prob_rationalist": round(den_prob_rat, 4),
            "den_margin_rationalist": round(den_margin_rat, 2),
            "vibe_prob_shift": round(den_prob_gated - den_prob_rat, 4),
            "vibe_gate_weight": round(vibe_gate, 4),
            "pick": "DEN WIN" if den_prob_gated >= 0.5 else f"{matchup['opp_abbr']} WIN",
        },
        "celestial": {
            "moon_zodiac": str(cel_row["moon_zodiac_name"]),
            "sun_zodiac": str(cel_row["sun_zodiac_name"]),
            "moon_illumination": round(float(cel_row["moon_illumination"]), 3),
            "moon_is_waxing": bool(cel_row["moon_is_waxing"]),
            "mercury_retrograde": bool(cel_row["mercury_is_retrograde"]),
            "mars_retrograde": bool(cel_row["mars_is_retrograde"]),
            "sun_moon_aspect": str(cel_row["sun_moon_aspect"]),
            "mars_saturn_aspect": str(cel_row["mars_saturn_aspect"]),
        },
        "tarot": {
            "past": tarot["tarot_past_name"],
            "present": tarot["tarot_present_name"],
            "outcome": tarot["tarot_outcome_name"],
            "major_arcana_count": int(tarot["tarot_major_count"]),
            "reversed_count": int(tarot["tarot_reversed_count"]),
            "summary": tarot["tarot_spread_summary"],
        },
    }


def print_report(res: dict) -> None:
    m = res["matchup"]
    p = res["prediction"]
    c = res["celestial"]
    t = res["tarot"]

    shift_sign = "+" if p["vibe_prob_shift"] >= 0 else ""
    margin_sign = "+" if p["den_margin_gated"] >= 0 else ""

    print("\n" + "=" * 62)
    print(f"  NUGGETS GATED ORACLE  |  {m['matchup_label']}  ({m['game_date_mt']})")
    print("=" * 62)
    print(f"  Pick:                 {p['pick']}")
    print(f"  Nuggets Win Prob:     {p['den_win_prob_gated'] * 100:5.1f}%  (Projected Margin: {margin_sign}{p['den_margin_gated']:.1f})")
    print(f"  Pure NBA Baseline:    {p['den_win_prob_rationalist'] * 100:5.1f}%  (Vibe Shift: {shift_sign}{p['vibe_prob_shift'] * 100:.1f} pp)")
    print(f"  Vibe Gate Trust (g):  {p['vibe_gate_weight'] * 100:5.1f}%  (0% = Pure NBA, 100% = Full Witchy)")
    print("-" * 62)
    print(
        f"  Celestial:  Moon in {c['moon_zodiac']} ({c['moon_illumination']*100:.0f}% "
        f"{'Waxing' if c['moon_is_waxing'] else 'Waning'}) | Sun in {c['sun_zodiac']}"
    )
    print(
        f"              Mercury Rx: {'YES' if c['mercury_retrograde'] else 'No'} | "
        f"Mars Rx: {'YES' if c['mars_retrograde'] else 'No'} | "
        f"Sun-Moon: {c['sun_moon_aspect']} | Mars-Saturn: {c['mars_saturn_aspect']}"
    )
    print(f"  Tarot:      Past:    {t['past']}")
    print(f"              Present: {t['present']}")
    print(f"              Outcome: {t['outcome']}")
    print("=" * 62 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Denver Nuggets Gated Oracle Predictor")
    parser.add_argument("--opp", type=str, default=None, help="Manual opponent tricode (e.g., LAL, BOS).")
    parser.add_argument("--away", action="store_true", help="Set Nuggets as away team (used with --opp).")
    parser.add_argument("--neutral", action="store_true", help="Mark game as neutral site (used with --opp).")
    parser.add_argument("--tipoff-utc", type=str, default=None, help="ISO UTC tip-off (e.g., 2026-12-11T02:00:00Z).")
    parser.add_argument("--season", type=str, default=None, help="NBA season override (e.g., 2026-27).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save structured JSON payload.")
    args = parser.parse_args()

    if args.opp:
        matchup = build_manual_matchup(
            opp_abbr=args.opp,
            is_den_home=not args.away,
            tipoff_utc_str=args.tipoff_utc,
            is_neutral=args.neutral,
        )
    else:
        season_str = args.season or infer_nba_season(datetime.now(timezone.utc))
        matchup = fetch_next_nuggets_game(season_str)

    result = predict_matchup(matchup)
    print_report(result)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Saved prediction payload -> {args.json_out}")


if __name__ == "__main__":
    main()