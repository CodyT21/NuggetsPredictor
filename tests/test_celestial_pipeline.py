import numpy as np
import pandas as pd

from src.features.celestial_silver import compute_celestial_features


def test_known_retrogrades_and_aspects():
    # 2024-08-15: Mercury retrograde (Aug 5-28, 2024), Mars direct
    # 2024-10-17 11:26 UTC: Full Moon (Sun-Moon Opposition ~180 deg)
    # 2025-01-15: Mars retrograde (Dec 6, 2024 - Feb 23, 2025), Mercury direct
    df = compute_celestial_features(
        pd.Series(["MERC_RETRO", "FULL_MOON", "MARS_RETRO"]),
        pd.Series([
            "2024-08-15T12:00:00Z",
            "2024-10-17T11:26:00Z",
            "2025-01-15T12:00:00Z",
        ]),
    ).set_index("GAME_ID")

    # Retrograde checks
    assert df.loc["MERC_RETRO", "mercury_is_retrograde"] == 1
    assert df.loc["MERC_RETRO", "mercury_speed_deg_day"] < 0
    assert df.loc["MERC_RETRO", "mars_is_retrograde"] == 0

    assert df.loc["MARS_RETRO", "mars_is_retrograde"] == 1
    assert df.loc["MARS_RETRO", "mars_speed_deg_day"] < 0
    assert df.loc["MARS_RETRO", "mercury_is_retrograde"] == 0

    # Full Moon = Sun-Moon Opposition (hard aspect)
    assert df.loc["FULL_MOON", "sun_moon_sep_deg"] > 178.0
    assert df.loc["FULL_MOON", "sun_moon_aspect"] == "Opposition"
    assert df.loc["FULL_MOON", "sun_moon_is_hard_aspect"] == 1
    assert df.loc["FULL_MOON", "sun_moon_is_soft_aspect"] == 0

    # Unit-circle trig identity checks
    for prefix in ["sun_moon_diff", "mars_saturn_diff"]:
        norms = df[f"{prefix}_sin"] ** 2 + df[f"{prefix}_cos"] ** 2
        np.testing.assert_allclose(norms.to_numpy(), 1.0, atol=1e-5)


def test_celestial_silver_integrity():
    spine = pd.read_parquet("data/silver/nba/nuggets_game_spine.parquet")
    cel = pd.read_parquet("data/silver/witchy/celestial_features.parquet")

    assert len(cel) == len(spine)
    assert cel["GAME_ID"].is_unique
    assert set(cel["GAME_ID"]) == set(spine["GAME_ID"].astype(str))
    assert cel.isna().sum().sum() == 0

    # Mercury is retrograde roughly 18-20% of the time over 20 seasons
    merc_rate = cel["mercury_is_retrograde"].mean()
    assert 0.12 < merc_rate < 0.28, f"Unexpected Mercury retrograde rate: {merc_rate:.2%}"