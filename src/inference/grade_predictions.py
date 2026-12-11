import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

PREDICTIONS_DIR = Path("reports/predictions")
LATEST_PRED_PATH = Path("reports/next_game_prediction.json")
LEDGER_PATH = Path("reports/accuracy_ledger.csv")
DEN_TEAM_ID = 1610612743

LEDGER_COLUMNS = [
    "game_id",
    "season",
    "game_date_mt",
    "matchup_label",
    "opp_abbr",
    "den_is_home",
    "den_win_prob_gated",
    "den_win_prob_rationalist",
    "vibe_prob_shift",
    "vibe_gate_weight",
    "den_margin_gated",
    "den_margin_rationalist",
    "den_actual_win",
    "den_actual_margin",
    "den_score",
    "opp_score",
    "gated_correct",
    "rationalist_correct",
    "gated_log_loss",
    "rationalist_log_loss",
    "gated_brier",
    "rationalist_brier",
    "gated_margin_err",
    "rationalist_margin_err",
    "graded_at_utc",
]


def snapshot_prediction(
    latest_path: Path = LATEST_PRED_PATH,
    predictions_dir: Path = PREDICTIONS_DIR,
) -> Path | None:
    """Copy latest prediction JSON into reports/predictions/<game_id>.json if new."""
    if not latest_path.exists():
        return None
    with open(latest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    game_id = str(payload["matchup"]["game_id"])
    predictions_dir.mkdir(parents=True, exist_ok=True)
    snap_path = predictions_dir / f"{game_id}.json"
    if not snap_path.exists():
        shutil.copyfile(latest_path, snap_path)
    return snap_path


def fetch_completed_nuggets_results(season_str: str) -> dict[str, dict]:
    """Return {game_id: final Nuggets outcome dict} for completed games in season_str."""
    logs = leaguegamelog.LeagueGameLog(
        season=season_str,
        season_type_all_star="Regular Season",
        player_or_team_abbreviation="T",
    ).get_data_frames()[0]

    if logs.empty:
        return {}
    logs = logs[logs["TEAM_ID"] == DEN_TEAM_ID]
    
    results: dict[str, dict] = {}
    for _, row in logs.iterrows():
        pts = row.get("PTS")
        plus_minus = row.get("PLUS_MINUS")
        wl = str(row.get("WL") or "").strip().upper()
        if pd.isna(pts) or pd.isna(plus_minus) or wl not in ("W", "L"):
            continue

        gid = str(row["GAME_ID"])
        den_pts = int(round(float(pts)))
        den_margin = float(plus_minus)
        opp_pts = int(round(den_pts - den_margin))
        actual_win = 1.0 if wl == "W" else 0.0

        results[gid] = {
            "den_actual_win": actual_win,
            "den_actual_margin": round(den_margin, 1),
            "den_score": den_pts,
            "opp_score": opp_pts,
        }
    return results


def score_prediction_row(payload: dict, actual: dict, graded_at_utc: str) -> dict:
    """Compute per-game accuracy, log-loss, Brier score, and margin error."""
    m = payload["matchup"]
    p = payload["prediction"]

    p_gated = float(np.clip(p["den_win_prob_gated"], 1e-6, 1.0 - 1e-6))
    p_rat = float(np.clip(p["den_win_prob_rationalist"], 1e-6, 1.0 - 1e-6))
    y = float(actual["den_actual_win"])

    pred_gated_win = 1.0 if p_gated >= 0.5 else 0.0
    pred_rat_win = 1.0 if p_rat >= 0.5 else 0.0

    ll_gated = -(y * math.log(p_gated) + (1.0 - y) * math.log(1.0 - p_gated))
    ll_rat = -(y * math.log(p_rat) + (1.0 - y) * math.log(1.0 - p_rat))

    brier_gated = (p_gated - y) ** 2
    brier_rat = (p_rat - y) ** 2

    margin_err_gated = abs(float(p["den_margin_gated"]) - float(actual["den_actual_margin"]))
    margin_err_rat = abs(float(p["den_margin_rationalist"]) - float(actual["den_actual_margin"]))

    return {
        "game_id": str(m["game_id"]),
        "season": str(m["season"]),
        "game_date_mt": str(m["game_date_mt"]),
        "matchup_label": str(m["matchup_label"]),
        "opp_abbr": str(m["opp_abbr"]),
        "den_is_home": bool(m["den_is_home"]),
        "den_win_prob_gated": round(p_gated, 4),
        "den_win_prob_rationalist": round(p_rat, 4),
        "vibe_prob_shift": round(float(p["vibe_prob_shift"]), 4),
        "vibe_gate_weight": round(float(p["vibe_gate_weight"]), 4),
        "den_margin_gated": round(float(p["den_margin_gated"]), 2),
        "den_margin_rationalist": round(float(p["den_margin_rationalist"]), 2),
        "den_actual_win": y,
        "den_actual_margin": actual["den_actual_margin"],
        "den_score": actual["den_score"],
        "opp_score": actual["opp_score"],
        "gated_correct": int(pred_gated_win == y),
        "rationalist_correct": int(pred_rat_win == y),
        "gated_log_loss": round(ll_gated, 4),
        "rationalist_log_loss": round(ll_rat, 4),
        "gated_brier": round(brier_gated, 4),
        "rationalist_brier": round(brier_rat, 4),
        "gated_margin_err": round(margin_err_gated, 2),
        "rationalist_margin_err": round(margin_err_rat, 2),
        "graded_at_utc": graded_at_utc,
    }


def grade_predictions(
    predictions_dir: Path = PREDICTIONS_DIR,
    ledger_path: Path = LEDGER_PATH,
    results_by_season: dict[str, dict[str, dict]] | None = None,
) -> pd.DataFrame:
    """Grade all ungraded snapshots in predictions_dir and ensure ledger_path exists."""
    if ledger_path.exists():
        existing_df = pd.read_csv(ledger_path, dtype={"game_id": str})
    else:
        existing_df = pd.DataFrame(columns=LEDGER_COLUMNS)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        existing_df.to_csv(ledger_path, index=False)

    graded_ids = set(existing_df["game_id"].astype(str)) if not existing_df.empty else set()

    snapshots = sorted(predictions_dir.glob("*.json")) if predictions_dir.exists() else []
    pending: list[tuple[Path, dict]] = []

    for snap in snapshots:
        with open(snap, "r", encoding="utf-8") as f:
            payload = json.load(f)
        gid = str(payload["matchup"]["game_id"])
        if gid in graded_ids:
            continue
        pending.append((snap, payload))

    fetched_cache: dict[str, dict[str, dict]] = {}
    new_rows: list[dict] = []
    now_utc = datetime.now(timezone.utc).isoformat()

    for _, payload in pending:
        gid = str(payload["matchup"]["game_id"])
        season = str(payload["matchup"]["season"])

        if results_by_season is not None and season in results_by_season:
            season_results = results_by_season[season]
        else:
            if season not in fetched_cache:
                fetched_cache[season] = fetch_completed_nuggets_results(season)
            season_results = fetched_cache[season]

        if gid in season_results:
            new_rows.append(score_prediction_row(payload, season_results[gid], now_utc))

    if new_rows:
        new_df = pd.DataFrame(new_rows, columns=LEDGER_COLUMNS)
        combined = (
            pd.concat([existing_df, new_df], ignore_index=True)
            if not existing_df.empty
            else new_df
        )
        combined = combined.sort_values(["game_date_mt", "game_id"]).reset_index(drop=True)
        combined.to_csv(ledger_path, index=False)
        return combined

    return existing_df


def print_ledger_summary(df: pd.DataFrame) -> None:
    if df.empty:
        print("Accuracy ledger initialized with 0 graded games so far.")
        return

    n = len(df)
    g_acc = df["gated_correct"].mean() * 100
    r_acc = df["rationalist_correct"].mean() * 100
    g_ll = df["gated_log_loss"].mean()
    r_ll = df["rationalist_log_loss"].mean()
    g_brier = df["gated_brier"].mean()
    r_brier = df["rationalist_brier"].mean()
    mean_gate = df["vibe_gate_weight"].mean() * 100

    print(f"\nLive Accuracy Ledger ({n} graded Nuggets game(s)):")
    print(f"  Gated Oracle: Acc {g_acc:.1f}% | Log-Loss {g_ll:.4f} | Brier {g_brier:.4f} | Mean Gate {mean_gate:.1f}%")
    print(f"  Rationalist:  Acc {r_acc:.1f}% | Log-Loss {r_ll:.4f} | Brier {r_brier:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Snapshot & grade Nuggets Gated Oracle predictions")
    parser.add_argument("--latest-json", type=Path, default=LATEST_PRED_PATH)
    parser.add_argument("--predictions-dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    args = parser.parse_args()

    snap = snapshot_prediction(args.latest_json, args.predictions_dir)
    if snap is not None:
        print(f"Snapshotted prediction -> {snap}")

    df = grade_predictions(args.predictions_dir, args.ledger)
    print_ledger_summary(df)


if __name__ == "__main__":
    main()