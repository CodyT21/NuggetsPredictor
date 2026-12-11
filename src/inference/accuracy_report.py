import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LEDGER = Path("reports/accuracy_ledger.csv")
DEFAULT_SUMMARY = Path("reports/live_accuracy_summary.json")


def _metrics_block(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n_games": 0}
    return {
        "n_games": int(len(df)),
        "gated_accuracy": round(float(df["gated_correct"].mean()), 4),
        "rationalist_accuracy": round(float(df["rationalist_correct"].mean()), 4),
        "gated_log_loss": round(float(df["gated_log_loss"].mean()), 4),
        "rationalist_log_loss": round(float(df["rationalist_log_loss"].mean()), 4),
        "log_loss_delta_gated_minus_rat": round(
            float(df["gated_log_loss"].mean() - df["rationalist_log_loss"].mean()), 4
        ),
        "gated_brier": round(float(df["gated_brier"].mean()), 4),
        "rationalist_brier": round(float(df["rationalist_brier"].mean()), 4),
        "gated_margin_mae": round(float(df["gated_margin_err"].mean()), 2),
        "rationalist_margin_mae": round(float(df["rationalist_margin_err"].mean()), 2),
        "mean_vibe_gate": round(float(df["vibe_gate_weight"].mean()), 4),
    }


def build_accuracy_summary(ledger_path: Path = DEFAULT_LEDGER) -> dict:
    generated_at = datetime.now(timezone.utc).isoformat()
    if not ledger_path.exists():
        return {"generated_at_utc": generated_at, "overall": {"n_games": 0}, "last_10": {"n_games": 0}, "by_gate_regime": {}}

    df = pd.read_csv(ledger_path, dtype={"game_id": str})
    if df.empty:
        return {"generated_at_utc": generated_at, "overall": {"n_games": 0}, "last_10": {"n_games": 0}, "by_gate_regime": {}}

    df = df.sort_values(["game_date_mt", "game_id"]).reset_index(drop=True)

    regimes = {
        "skeptical_under_10pct": df[df["vibe_gate_weight"] < 0.10],
        "curious_10_to_25pct": df[(df["vibe_gate_weight"] >= 0.10) & (df["vibe_gate_weight"] <= 0.25)],
        "wide_open_over_25pct": df[df["vibe_gate_weight"] > 0.25],
    }

    # Current Gated Oracle win/loss pick streak
    streak_len = 0
    streak_type = None
    for val in reversed(df["gated_correct"].tolist()):
        if streak_type is None:
            streak_type = "W" if val == 1 else "L"
            streak_len = 1
        elif (val == 1 and streak_type == "W") or (val == 0 and streak_type == "L"):
            streak_len += 1
        else:
            break

    return {
        "generated_at_utc": generated_at,
        "date_range": {
            "first_game": str(df["game_date_mt"].iloc[0]),
            "latest_game": str(df["game_date_mt"].iloc[-1]),
        },
        "current_streak": f"{streak_type}{streak_len}" if streak_type else "None",
        "overall": _metrics_block(df),
        "last_10": _metrics_block(df.tail(10)),
        "by_gate_regime": {k: _metrics_block(v) for k, v in regimes.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build live accuracy summary JSON from accuracy_ledger.csv")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--output", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    summary = build_accuracy_summary(args.ledger)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved live accuracy summary -> {args.output} ({summary['overall']['n_games']} games)")


if __name__ == "__main__":
    main()