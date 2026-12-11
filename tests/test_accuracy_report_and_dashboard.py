import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.inference.accuracy_report import build_accuracy_summary

POST_GAME_SCRIPT = Path("scripts/run_post_game.sh")
APP_FILE = Path("app.py")


def _make_sample_ledger(path: Path, n_games: int = 12) -> Path:
    rows = []
    # Mix of gate regimes: < 0.10, 0.10-0.25, > 0.25
    gates = [0.05, 0.08, 0.12, 0.18, 0.22, 0.30, 0.35, 0.09, 0.15, 0.28, 0.14, 0.20]
    # Last 3 games are Gated Oracle correct picks -> streak should be "W3"
    gated_hits = [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1]
    rat_hits = [1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1]

    for i in range(n_games):
        rows.append(
            {
                "game_id": f"0022600{i:03d}",
                "season": "2026-27",
                "game_date_mt": f"2026-11-{i + 1:02d}",
                "matchup_label": "LAL @ DEN" if i % 2 == 0 else "DEN @ GSW",
                "opp_abbr": "LAL" if i % 2 == 0 else "GSW",
                "den_is_home": i % 2 == 0,
                "den_win_prob_gated": 0.65,
                "den_win_prob_rationalist": 0.60,
                "vibe_prob_shift": 0.05,
                "vibe_gate_weight": gates[i],
                "den_margin_gated": 4.0,
                "den_margin_rationalist": 3.0,
                "den_actual_win": float(gated_hits[i]),
                "den_actual_margin": 6.0 if gated_hits[i] else -4.0,
                "den_score": 114,
                "opp_score": 108,
                "gated_correct": gated_hits[i],
                "rationalist_correct": rat_hits[i],
                "gated_log_loss": 0.43 if gated_hits[i] else 1.05,
                "rationalist_log_loss": 0.51 if rat_hits[i] else 0.92,
                "gated_brier": 0.12 if gated_hits[i] else 0.42,
                "rationalist_brier": 0.16 if rat_hits[i] else 0.36,
                "gated_margin_err": 2.0 if gated_hits[i] else 8.0,
                "rationalist_margin_err": 3.0 if rat_hits[i] else 7.0,
                "graded_at_utc": "2026-12-10T06:00:00+00:00",
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_build_accuracy_summary_handles_missing_and_empty_ledger(tmp_path: Path):
    missing = tmp_path / "does_not_exist.csv"
    res_missing = build_accuracy_summary(missing)
    assert res_missing["overall"]["n_games"] == 0
    assert res_missing["last_10"]["n_games"] == 0
    assert res_missing["by_gate_regime"] == {}

    empty = tmp_path / "empty.csv"
    pd.DataFrame(columns=["game_id", "game_date_mt"]).to_csv(empty, index=False)
    res_empty = build_accuracy_summary(empty)
    assert res_empty["overall"]["n_games"] == 0


def test_build_accuracy_summary_metrics_streak_and_regimes(tmp_path: Path):
    ledger_path = _make_sample_ledger(tmp_path / "accuracy_ledger.csv", n_games=12)
    summary = build_accuracy_summary(ledger_path)

    assert summary["overall"]["n_games"] == 12
    assert summary["last_10"]["n_games"] == 10
    assert summary["current_streak"] == "W3"
    assert summary["date_range"] == {
        "first_game": "2026-11-01",
        "latest_game": "2026-11-12",
    }

    regimes = summary["by_gate_regime"]
    assert regimes["skeptical_under_10pct"]["n_games"] == 3
    assert regimes["curious_10_to_25pct"]["n_games"] == 6
    assert regimes["wide_open_over_25pct"]["n_games"] == 3
    assert (
        regimes["skeptical_under_10pct"]["n_games"]
        + regimes["curious_10_to_25pct"]["n_games"]
        + regimes["wide_open_over_25pct"]["n_games"]
        == 12
    )


@pytest.mark.skipif(not POST_GAME_SCRIPT.exists(), reason="scripts/run_post_game.sh not present")
def test_post_game_script_bash_syntax():
    res = subprocess.run(["bash", "-n", str(POST_GAME_SCRIPT)], capture_output=True, text=True)
    assert res.returncode == 0, f"Bash syntax error: {res.stderr}"


@pytest.mark.skipif(not APP_FILE.exists(), reason="app.py not present")
def test_streamlit_dashboard_renders_without_exception():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_FILE), default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 3
    assert any("Denver Nuggets Gated Oracle" in t.value for t in at.title)