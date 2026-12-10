from pathlib import Path

import numpy as np
import pandas as pd
from skyfield import almanac
from skyfield.api import Loader

SPINE_PATH = Path("data/silver/nba/nuggets_game_spine.parquet")
STATIC_DIR = Path("data/static")
OUT_PATH = Path("data/silver/witchy/celestial_features.parquet")

ZODIAC_SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer",
    "Leo", "Virgo", "Libra", "Scorpio",
    "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]

# Major Ptolemaic aspects: (name, exact_angle_deg, is_hard)
MAJOR_ASPECTS = [
    ("Conjunction", 0.0, True),
    ("Sextile", 60.0, False),
    ("Square", 90.0, True),
    ("Trine", 120.0, False),
    ("Opposition", 180.0, True),
]
ASPECT_ORB_DEG = 6.0


def resolve_tipoff_utc(df: pd.DataFrame) -> pd.Series:
    """Use exact gameDateTimeUTC when available; fall back to 02:00 UTC next day (~7 PM MT)."""
    fallback = pd.to_datetime(df["GAME_DATE"], utc=True) + pd.Timedelta(hours=26)
    if "gameDateTimeUTC" in df.columns:
        exact = pd.to_datetime(df["gameDateTimeUTC"], utc=True, errors="coerce")
        return exact.fillna(fallback)
    return fallback


def _geocentric_ecliptic_lon(earth, body, t) -> tuple[np.ndarray, np.ndarray]:
    """Return apparent geocentric ecliptic longitude in [0, 360) deg and distance in km."""
    _, lon, dist = earth.at(t).observe(body).apparent().ecliptic_latlon()
    return lon.degrees % 360.0, dist.km


def _retrograde_and_speed(earth, body, ts, t) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute apparent daily ecliptic speed (deg/day) and binary retrograde flag
    using a 1-hour forward finite difference with 360-degree wrap-around handling.
    """
    lon_now, _ = _geocentric_ecliptic_lon(earth, body, t)
    t_next = ts.tt_jd(t.tt + (1.0 / 24.0))
    lon_next, _ = _geocentric_ecliptic_lon(earth, body, t_next)

    delta_deg = ((lon_next - lon_now + 180.0) % 360.0) - 180.0
    speed_deg_day = (delta_deg * 24.0).astype(np.float32)
    is_retrograde = (delta_deg < 0.0).astype(np.int64)
    return is_retrograde, speed_deg_day


def _compute_aspect_features(
    lon_a: np.ndarray,
    lon_b: np.ndarray,
    prefix: str,
    orb_deg: float = ASPECT_ORB_DEG,
) -> dict[str, np.ndarray | list[str]]:
    """Compute cyclical signed angle, unsigned separation, and hard/soft aspect flags."""
    signed_diff = ((lon_a - lon_b + 180.0) % 360.0) - 180.0
    diff_rad = np.deg2rad(signed_diff)
    sep_deg = np.abs(signed_diff)

    is_hard = np.zeros(len(sep_deg), dtype=np.int64)
    is_soft = np.zeros(len(sep_deg), dtype=np.int64)
    aspect_names = np.full(len(sep_deg), "None", dtype=object)

    for name, target_angle, hard in MAJOR_ASPECTS:
        within_orb = np.abs(sep_deg - target_angle) <= orb_deg
        if hard:
            is_hard = np.where(within_orb, 1, is_hard)
        else:
            is_soft = np.where(within_orb, 1, is_soft)
        aspect_names = np.where(within_orb, name, aspect_names)

    return {
        f"{prefix}_sep_deg": sep_deg.astype(np.float32),
        f"{prefix}_diff_sin": np.sin(diff_rad).astype(np.float32),
        f"{prefix}_diff_cos": np.cos(diff_rad).astype(np.float32),
        f"{prefix}_is_hard_aspect": is_hard,
        f"{prefix}_is_soft_aspect": is_soft,
        f"{prefix}_aspect": aspect_names.tolist(),
    }


def compute_celestial_features(game_ids: pd.Series, tipoff_utc: pd.Series) -> pd.DataFrame:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    load = Loader(str(STATIC_DIR))
    ts = load.timescale()
    eph = load("de421.bsp")

    earth = eph["earth"]
    sun = eph["sun"]
    moon = eph["moon"]
    mercury = eph["mercury"]
    mars = eph["mars barycenter"]
    saturn = eph["saturn barycenter"]

    py_dts = pd.to_datetime(tipoff_utc, utc=True).dt.to_pydatetime().tolist()
    t = ts.from_datetimes(py_dts)

    # --- 1. Lunar features ---
    phase_deg = almanac.moon_phase(eph, t).degrees
    phase_rad = np.deg2rad(phase_deg)
    illumination = almanac.fraction_illuminated(eph, "moon", t)

    moon_lon_deg, moon_dist_km = _geocentric_ecliptic_lon(earth, moon, t)
    moon_lon_rad = np.deg2rad(moon_lon_deg)
    moon_zodiac_id = (moon_lon_deg // 30.0).astype(int) % 12

    dist_to_full = np.abs(((phase_deg - 180.0 + 180.0) % 360.0) - 180.0)
    dist_to_new = np.abs(((phase_deg + 180.0) % 360.0) - 180.0)

    # --- 2. Solar & planetary longitudes ---
    sun_lon_deg, _ = _geocentric_ecliptic_lon(earth, sun, t)
    sun_zodiac_id = (sun_lon_deg // 30.0).astype(int) % 12
    mars_lon_deg, _ = _geocentric_ecliptic_lon(earth, mars, t)
    saturn_lon_deg, _ = _geocentric_ecliptic_lon(earth, saturn, t)

    # --- 3. Mercury & Mars retrograde + apparent speed ---
    merc_retro, merc_speed = _retrograde_and_speed(earth, mercury, ts, t)
    mars_retro, mars_speed = _retrograde_and_speed(earth, mars, ts, t)

    # --- 4. Angular aspects ---
    sun_moon_aspects = _compute_aspect_features(moon_lon_deg, sun_lon_deg, prefix="sun_moon")
    mars_saturn_aspects = _compute_aspect_features(
        mars_lon_deg, saturn_lon_deg, prefix="mars_saturn"
    )

    data = {
        "GAME_ID": game_ids.astype(str).to_numpy(),
        "tipoff_utc": pd.to_datetime(tipoff_utc, utc=True).to_numpy(),
        # Lunar
        "moon_phase_deg": phase_deg.astype(np.float32),
        "moon_phase_sin": np.sin(phase_rad).astype(np.float32),
        "moon_phase_cos": np.cos(phase_rad).astype(np.float32),
        "moon_illumination": illumination.astype(np.float32),
        "moon_is_waxing": (phase_deg < 180.0).astype(np.int64),
        "moon_is_full_window": (dist_to_full <= 18.0).astype(np.int64),
        "moon_is_new_window": (dist_to_new <= 18.0).astype(np.int64),
        "moon_distance_km": moon_dist_km.astype(np.float32),
        "moon_lon_deg": moon_lon_deg.astype(np.float32),
        "moon_lon_sin": np.sin(moon_lon_rad).astype(np.float32),
        "moon_lon_cos": np.cos(moon_lon_rad).astype(np.float32),
        "moon_zodiac_id": moon_zodiac_id.astype(np.int64),
        "moon_zodiac_name": [ZODIAC_SIGNS[i] for i in moon_zodiac_id],
        # Solar sign
        "sun_zodiac_id": sun_zodiac_id.astype(np.int64),
        "sun_zodiac_name": [ZODIAC_SIGNS[i] for i in sun_zodiac_id],
        # Retrogrades
        "mercury_is_retrograde": merc_retro,
        "mercury_speed_deg_day": merc_speed,
        "mars_is_retrograde": mars_retro,
        "mars_speed_deg_day": mars_speed,
        # Aspects
        **sun_moon_aspects,
        **mars_saturn_aspects,
    }
    return pd.DataFrame(data)


def build_celestial_silver() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    spine = pd.read_parquet(SPINE_PATH)

    tipoff_utc = resolve_tipoff_utc(spine)
    celestial_df = compute_celestial_features(spine["GAME_ID"], tipoff_utc)

    celestial_df.to_parquet(OUT_PATH, index=False)
    print(f"Saved {len(celestial_df):,} celestial records -> {OUT_PATH}")
    preview_cols = [
        "GAME_ID",
        "moon_zodiac_name",
        "mercury_is_retrograde",
        "mars_is_retrograde",
        "sun_moon_aspect",
        "mars_saturn_aspect",
    ]
    print(celestial_df[preview_cols].tail(5).to_string(index=False))


if __name__ == "__main__":
    build_celestial_silver()