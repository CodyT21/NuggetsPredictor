import io
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import src.inference.oracle_narrator as narrator
from src.inference.predict_next_game import (
    DEN_TEAM_ID,
    build_manual_matchup,
    build_team_sequence,
    infer_nba_season,
    print_report,
)
from src.models.nba_dataset import SEQ_FEATURES

DAILY_SCRIPT = Path("scripts/run_daily_oracle.sh")


@pytest.fixture
def sample_prediction_payload() -> dict:
    return {
        "matchup": {
            "game_id": "0022600350",
            "season": "2026-27",
            "game_date_mt": "2026-12-11",
            "tipoff_utc": "2026-12-12T02:00:00+00:00",
            "matchup_label": "LAL @ DEN",
            "den_is_home": True,
            "opp_abbr": "LAL",
            "home_games_in_window": 10,
            "away_games_in_window": 10,
            "home_rest_days": 2.0,
            "away_rest_days": 1.0,
        },
        "prediction": {
            "den_win_prob_gated": 0.642,
            "den_margin_gated": 4.8,
            "den_win_prob_rationalist": 0.615,
            "den_margin_rationalist": 4.1,
            "vibe_prob_shift": 0.027,
            "vibe_gate_weight": 0.142,
            "pick": "DEN WIN",
        },
        "celestial": {
            "moon_zodiac": "Sagittarius",
            "sun_zodiac": "Sagittarius",
            "moon_illumination": 0.12,
            "moon_is_waxing": True,
            "mercury_retrograde": False,
            "mars_retrograde": False,
            "sun_moon_aspect": "Conjunction",
            "mars_saturn_aspect": "None",
        },
        "tarot": {
            "past": "The Chariot (Upright)",
            "present": "Strength (Upright)",
            "outcome": "The Sun (Reversed)",
            "major_arcana_count": 3,
            "reversed_count": 1,
            "summary": "The Chariot (Upright) | Strength (Upright) | The Sun (Reversed)",
        },
    }


# ---------- predict_next_game.py ----------


@pytest.mark.parametrize(
    "dt_utc, expected",
    [
        (datetime(2026, 10, 22, tzinfo=timezone.utc), "2026-27"),
        (datetime(2026, 12, 10, tzinfo=timezone.utc), "2026-27"),
        (datetime(2027, 4, 15, tzinfo=timezone.utc), "2026-27"),
        (datetime(2025, 1, 5, tzinfo=timezone.utc), "2024-25"),
    ],
)
def test_infer_nba_season(dt_utc, expected):
    assert infer_nba_season(dt_utc) == expected


def test_build_manual_matchup_home_away_and_validation():
    home_m = build_manual_matchup("lal", is_den_home=True, tipoff_utc_str="2026-12-12T02:00:00Z")
    assert home_m["home_id"] == DEN_TEAM_ID
    assert home_m["home_abbr"] == "DEN"
    assert home_m["away_abbr"] == "LAL"
    assert home_m["game_date_str"] == "2026-12-11"  # 02:00 UTC == 19:00 MST previous day
    assert home_m["season_str"] == "2026-27"

    away_m = build_manual_matchup("BOS", is_den_home=False, tipoff_utc_str="2026-12-12T00:30:00Z")
    assert away_m["away_id"] == DEN_TEAM_ID
    assert away_m["home_abbr"] == "BOS"
    assert away_m["is_den_home"] is False

    with pytest.raises(ValueError, match="Unknown NBA team abbreviation"):
        build_manual_matchup("XYZ", is_den_home=True, tipoff_utc_str="2026-12-12T02:00:00Z")


def test_build_team_sequence_prevents_future_leakage_and_handles_opener():
    rows = []
    for i, gdate in enumerate(["2026-12-01", "2026-12-04", "2026-12-08", "2026-12-11"]):
        row = {
            "TEAM_ID": DEN_TEAM_ID,
            "SEASON_STR": "2026-27",
            "GAME_DATE": gdate,
            "GAME_ID": f"002260000{i}",
        }
        for col in SEQ_FEATURES:
            row[col] = float(i + 1)
        rows.append(row)
    all_teams = pd.DataFrame(rows)

    scaler = StandardScaler().fit(all_teams[SEQ_FEATURES].to_numpy(dtype=np.float32))

    # Target date 2026-12-11 must strictly exclude the 2026-12-11 row (keeps 3 prior games)
    seq, mask, rest, last_dt = build_team_sequence(
        all_teams, DEN_TEAM_ID, "2026-27", "2026-12-11", scaler, seq_len=10
    )
    assert seq.shape == (10, len(SEQ_FEATURES))
    assert mask.shape == (10,)
    assert int((~mask).sum()) == 3
    assert mask[:7].all() and (~mask[7:]).all()
    assert rest == 3.0  # Dec 11 - Dec 8
    assert last_dt == "2026-12-08"

    # Season opener (no prior games) returns all-masked sequence with 3.0 default rest
    seq_op, mask_op, rest_op, last_op = build_team_sequence(
        all_teams, DEN_TEAM_ID, "2026-27", "2026-10-20", scaler, seq_len=10
    )
    assert mask_op.all()
    assert np.all(seq_op == 0.0)
    assert rest_op == 3.0
    assert last_op is None


def test_print_report_outputs_core_fields(sample_prediction_payload, capsys):
    print_report(sample_prediction_payload)
    out = capsys.readouterr().out
    assert "LAL @ DEN" in out
    assert "64.2%" in out
    assert "14.2%" in out
    assert "The Chariot (Upright)" in out


# ---------- oracle_narrator.py ----------


@pytest.mark.parametrize(
    "gate, expected_substr",
    [
        (0.05, "skeptical"),
        (0.15, "cautiously curious"),
        (0.40, "wide open"),
    ],
)
def test_interpret_vibe_gate_tiers(gate, expected_substr):
    assert expected_substr in narrator.interpret_vibe_gate(gate)


def test_load_card_meanings_and_prompt_builder(tmp_path: Path, sample_prediction_payload):
    deck_path = tmp_path / "tarot_deck.json"
    deck_path.write_text(
        json.dumps(
            [
                {
                    "name": "The Chariot",
                    "meaning_upright": "Control and momentum.",
                    "meaning_reversed": "Loss of direction.",
                },
                {
                    "name": "Strength",
                    "meaning_upright": "Composure under pressure.",
                    "meaning_reversed": "Self-doubt.",
                },
                {
                    "name": "The Sun",
                    "meaning_upright": "Clear triumph.",
                    "meaning_reversed": "Temporary cloud over confidence.",
                },
            ]
        ),
        encoding="utf-8",
    )

    meanings = narrator.load_card_meanings(deck_path)
    assert meanings["The Sun (Reversed)"] == "Temporary cloud over confidence."

    prompt = narrator.build_user_prompt(sample_prediction_payload, meanings)
    assert "64.2%" in prompt
    assert "14.2%" in prompt
    assert "+2.7 pp" in prompt
    assert "Temporary cloud over confidence." in prompt


def test_generate_with_template_passes_grounding(sample_prediction_payload):
    meanings = {
        "The Chariot (Upright)": "Forward drive.",
        "Strength (Upright)": "Steady composure.",
        "The Sun (Reversed)": "Guarded optimism.",
    }
    reading = narrator.generate_with_template(sample_prediction_payload, meanings)

    for heading in (
        "## The Verdict",
        "## Basketball vs. Vibes",
        "## Celestial Weather",
        "## The 3-Card Spread",
        "## Oracle's Final Word",
    ):
        assert heading in reading

    assert narrator.verify_grounding(reading, sample_prediction_payload) == []


def test_verify_grounding_flags_missing_tokens(sample_prediction_payload):
    bad_reading = "The Nuggets might win tonight under The Chariot."
    missing = narrator.verify_grounding(bad_reading, sample_prediction_payload)
    assert "64.2%" in missing
    assert "14.2%" in missing
    assert "Strength" in missing
    assert "The Sun" in missing


def test_generate_with_ollama_mocked(monkeypatch):
    class MockResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(req, timeout=120):
        assert req.full_url == "http://localhost:11434/api/chat"
        body = json.loads(req.data.decode("utf-8"))
        assert body["model"] == "llama3.2"
        assert body["stream"] is False
        payload = {"message": {"content": "## The Verdict\nMocked Oracle reading."}}
        return MockResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(narrator.urllib.request, "urlopen", fake_urlopen)
    out = narrator.generate_with_ollama("prompt text", model_name="llama3.2", temperature=0.4)
    assert out == "## The Verdict\nMocked Oracle reading."


# ---------- scripts/run_daily_oracle.sh ----------


@pytest.mark.skipif(not DAILY_SCRIPT.exists(), reason="scripts/run_daily_oracle.sh not present")
def test_daily_automation_script_syntax_and_flag_validation():
    syntax_check = subprocess.run(
        ["bash", "-n", str(DAILY_SCRIPT)], capture_output=True, text=True
    )
    assert syntax_check.returncode == 0, f"Bash syntax error: {syntax_check.stderr}"

    bad_flag = subprocess.run(
        ["bash", str(DAILY_SCRIPT), "--not-a-real-flag"], capture_output=True, text=True
    )
    assert bad_flag.returncode != 0
    assert "Unknown flag" in (bad_flag.stdout + bad_flag.stderr)