import json
from pathlib import Path

import pandas as pd

import src.inference.grade_predictions as gp
from src.inference.grade_predictions import (
    DEN_TEAM_ID,
    LEDGER_COLUMNS,
    fetch_completed_nuggets_results,
    grade_predictions,
    score_prediction_row,
    snapshot_prediction,
)


def _sample_payload(
    game_id: str = "0022600340",
    prob_gated: float = 0.70,
    prob_rat: float = 0.65,
) -> dict:
    return {
        "matchup": {
            "game_id": game_id,
            "season": "2026-27",
            "game_date_mt": "2026-12-10",
            "matchup_label": "DEN @ GSW",
            "den_is_home": False,
            "opp_abbr": "GSW",
        },
        "prediction": {
            "den_win_prob_gated": prob_gated,
            "den_win_prob_rationalist": prob_rat,
            "vibe_prob_shift": round(prob_gated - prob_rat, 4),
            "vibe_gate_weight": 0.14,
            "den_margin_gated": 5.5,
            "den_margin_rationalist": 4.0,
        },
    }


def test_snapshot_prediction_is_idempotent(tmp_path: Path):
    latest = tmp_path / "next_game_prediction.json"
    pred_dir = tmp_path / "predictions"
    latest.write_text(json.dumps(_sample_payload("0022600340", prob_gated=0.70)), encoding="utf-8")

    first_snap = snapshot_prediction(latest, pred_dir)
    assert first_snap == pred_dir / "0022600340.json"
    assert first_snap.exists()

    # Overwriting latest should not clobber an existing pre-game snapshot
    latest.write_text(json.dumps(_sample_payload("0022600340", prob_gated=0.52)), encoding="utf-8")
    snapshot_prediction(latest, pred_dir)

    saved = json.loads(first_snap.read_text(encoding="utf-8"))
    assert saved["prediction"]["den_win_prob_gated"] == 0.70


def test_grade_predictions_initializes_empty_ledger_csv(tmp_path: Path):
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    ledger_path = tmp_path / "accuracy_ledger.csv"

    df = grade_predictions(pred_dir, ledger_path, results_by_season={})

    assert ledger_path.exists()
    assert df.empty
    loaded = pd.read_csv(ledger_path)
    assert list(loaded.columns) == LEDGER_COLUMNS


def test_grade_predictions_appends_once_and_computes_metrics(tmp_path: Path):
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir()
    ledger_path = tmp_path / "accuracy_ledger.csv"

    (pred_dir / "0022600340.json").write_text(
        json.dumps(_sample_payload("0022600340", prob_gated=0.70, prob_rat=0.65)),
        encoding="utf-8",
    )

    mock_results = {
        "2026-27": {
            "0022600340": {
                "den_actual_win": 1.0,
                "den_actual_margin": 6.0,
                "den_score": 118,
                "opp_score": 112,
            }
        }
    }

    df1 = grade_predictions(pred_dir, ledger_path, results_by_season=mock_results)
    assert len(df1) == 1
    row = df1.iloc[0]
    assert row["gated_correct"] == 1
    assert row["rationalist_correct"] == 1
    assert row["gated_margin_err"] == 0.5
    assert row["gated_log_loss"] < row["rationalist_log_loss"]
    assert row["gated_brier"] < row["rationalist_brier"]

    # Re-running must not duplicate already-graded games
    df2 = grade_predictions(pred_dir, ledger_path, results_by_season=mock_results)
    assert len(df2) == 1


def test_score_prediction_row_handles_loss():
    row = score_prediction_row(
        _sample_payload("0022600341", prob_gated=0.80, prob_rat=0.60),
        {"den_actual_win": 0.0, "den_actual_margin": -8.0, "den_score": 104, "opp_score": 112},
        "2026-12-11T06:00:00+00:00",
    )
    assert row["gated_correct"] == 0
    assert row["rationalist_correct"] == 0
    assert row["gated_margin_err"] == 13.5


def test_fetch_completed_nuggets_results_filters_team_and_incomplete_games(monkeypatch):
    raw_df = pd.DataFrame(
        [
            # Completed Nuggets win
            {"TEAM_ID": DEN_TEAM_ID, "GAME_ID": "0022600101", "PTS": 120, "PLUS_MINUS": 8.0, "WL": "W"},
            # Completed Nuggets loss
            {"TEAM_ID": DEN_TEAM_ID, "GAME_ID": "0022600102", "PTS": 105, "PLUS_MINUS": -5.0, "WL": "L"},
            # In-progress / ungraded Nuggets game (missing WL)
            {"TEAM_ID": DEN_TEAM_ID, "GAME_ID": "0022600103", "PTS": 54, "PLUS_MINUS": 2.0, "WL": None},
            # Other team's game — must be filtered out
            {"TEAM_ID": 1610612747, "GAME_ID": "0022600104", "PTS": 115, "PLUS_MINUS": 10.0, "WL": "W"},
        ]
    )

    class DummyLeagueGameLog:
        def __init__(self, **kwargs):
            assert "team_id_nullable" not in kwargs
            assert kwargs["season"] == "2026-27"

        def get_data_frames(self):
            return [raw_df]

    monkeypatch.setattr(gp.leaguegamelog, "LeagueGameLog", DummyLeagueGameLog)
    results = fetch_completed_nuggets_results("2026-27")

    assert set(results.keys()) == {"0022600101", "0022600102"}
    assert results["0022600101"] == {
        "den_actual_win": 1.0,
        "den_actual_margin": 8.0,
        "den_score": 120,
        "opp_score": 112,
    }
    assert results["0022600102"] == {
        "den_actual_win": 0.0,
        "den_actual_margin": -5.0,
        "den_score": 105,
        "opp_score": 110,
    }