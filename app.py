import hmac
import json
import os
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference.accuracy_report import build_accuracy_summary

REPORTS_DIR = Path("reports")
PRED_JSON = REPORTS_DIR / "next_game_prediction.json"
READING_MD = REPORTS_DIR / "next_game_reading.md"
LEDGER_CSV = REPORTS_DIR / "accuracy_ledger.csv"
SUMMARY_JSON = REPORTS_DIR / "live_accuracy_summary.json"
ABLATION_JSON = REPORTS_DIR / "ablation_metrics.json"
GATE_HIST_PNG = REPORTS_DIR / "vibe_gate_distribution.png"

GRADE_COOLDOWN_SECONDS = 60

st.set_page_config(
    page_title="Denver Nuggets Gated Oracle",
    page_icon="🔮",
    layout="wide",
)


def _get_admin_secret() -> str | None:
    """Read optional ADMIN_PASSWORD from Streamlit secrets without crashing locally."""
    try:
        secret = st.secrets.get("ADMIN_PASSWORD")
        return str(secret) if secret else None
    except Exception:
        return None


def is_admin_authorized() -> bool:
    """Fail-closed authorization for mutating/outbound sidebar controls."""
    if os.getenv("ORACLE_ADMIN_MODE", "").lower() in {"1", "true", "yes"}:
        return True

    expected = _get_admin_secret()
    if not expected:
        return False

    if st.session_state.get("admin_authenticated", False):
        return True

    with st.expander("Admin Controls"):
        entered = st.text_input("Admin password", type="password", key="admin_pw_input")
        if st.button("Unlock", width="stretch"):
            if entered and hmac.compare_digest(entered, expected):
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid credentials.")
    return False


@st.cache_data(ttl=60)
def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(ttl=60)
def load_text(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


@st.cache_data(ttl=60)
def load_ledger(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, dtype={"game_id": str})
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    if not df.empty and {"game_date_mt", "game_id"}.issubset(df.columns):
        df = df.sort_values(["game_date_mt", "game_id"]).reset_index(drop=True)
    return df


def make_vibe_gate_gauge(gate_weight: float) -> go.Figure:
    gate_pct = gate_weight * 100.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=gate_pct,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Vibe Gate Weight"},
            gauge={
                "axis": {"range": [0, 50]},
                "bar": {"color": "#FEC524"},
                "steps": [
                    {"range": [0, 10], "color": "#1D428A"},
                    {"range": [10, 25], "color": "#4A6FA5"},
                    {"range": [25, 50], "color": "#8B2635"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 3},
                    "thickness": 0.75,
                    "value": gate_pct,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def make_cumulative_chart(
    df: pd.DataFrame,
    gated_col: str,
    rat_col: str,
    title: str,
    y_title: str,
    as_pct: bool = False,
) -> go.Figure:
    plot_df = df.copy()
    plot_df["game_num"] = range(1, len(plot_df) + 1)
    scale = 100.0 if as_pct else 1.0
    plot_df["gated_cum"] = plot_df[gated_col].expanding().mean() * scale
    plot_df["rat_cum"] = plot_df[rat_col].expanding().mean() * scale

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["game_date_mt"],
            y=plot_df["gated_cum"],
            mode="lines+markers",
            name="Gated Oracle",
            line=dict(color="#FEC524", width=3),
            hovertemplate="%{x}<br>Gated Oracle: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["game_date_mt"],
            y=plot_df["rat_cum"],
            mode="lines+markers",
            name="Rationalist (Branch A)",
            line=dict(color="#1D428A", width=2, dash="dash"),
            hovertemplate="%{x}<br>Rationalist: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Game Date (MT)",
        yaxis_title=y_title,
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# --- Sidebar Controls ---
with st.sidebar:
    st.title("Nuggets Oracle")
    st.caption("Multimodal NBA + Celestial + Tarot Predictor")

    admin_enabled = is_admin_authorized()
    if admin_enabled:
        if st.button("Grade Completed Games Now", type="primary", width="stretch"):
            now = time.monotonic()
            last_run = st.session_state.get("last_grade_ts", 0.0)
            remaining = int(GRADE_COOLDOWN_SECONDS - (now - last_run))
            if remaining > 0:
                st.warning(f"Please wait {remaining}s before grading again.")
            else:
                try:
                    from src.inference.grade_predictions import grade_predictions, snapshot_prediction

                    with st.spinner("Snapshotting latest prediction and querying NBA box scores..."):
                        snapshot_prediction()
                        grade_predictions()
                        summary = build_accuracy_summary(LEDGER_CSV)
                        SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
                        SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    st.session_state["last_grade_ts"] = time.monotonic()
                    st.cache_data.clear()
                    st.success("Accuracy ledger updated.")
                except Exception:
                    st.error("Failed to update accuracy ledger. Check server logs.")

        if st.button("Reload Files", width="stretch"):
            st.cache_data.clear()
            st.rerun()
    else:
        st.caption("Public read-only view. Data refreshes automatically on schedule.")

    st.divider()
    st.caption("Data status:")
    for label, path in [
        ("Prediction", PRED_JSON),
        ("Oracle Reading", READING_MD),
        ("Accuracy Ledger", LEDGER_CSV),
        ("Ablation Metrics", ABLATION_JSON),
    ]:
        status = "Ready" if path.exists() else "Pending"
        st.write(f"**{label}:** {status}")


# --- Main Header ---
st.title("Denver Nuggets Gated Oracle")
tab_next, tab_live, tab_ablation = st.tabs(
    ["Next Game Oracle", "Live Accuracy Tracker", "4-Way Ablation Study"]
)

# ==================== TAB 1: NEXT GAME ORACLE ====================
with tab_next:
    pred = load_json(PRED_JSON)
    reading = load_text(READING_MD)

    if pred is None or not {"matchup", "prediction", "celestial", "tarot"}.issubset(pred.keys()):
        st.info("No upcoming Nuggets prediction is published yet. Check back before tip-off.")
    else:
        m = pred["matchup"]
        p = pred["prediction"]
        c = pred["celestial"]
        t = pred["tarot"]

        st.subheader(f"{m['matchup_label']} — {m['game_date_mt']}")
        st.caption(
            f"Game ID: `{m['game_id']}` | Home Rest: {int(m['home_rest_days'])}d | "
            f"Away Rest: {int(m['away_rest_days'])}d"
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Oracle Pick", p["pick"], border=True)
        col2.metric(
            "Gated Win Prob",
            f"{p['den_win_prob_gated'] * 100:.1f}%",
            delta=f"{p['vibe_prob_shift'] * 100:+.1f} pp vs. NBA",
            border=True,
        )
        col3.metric(
            "Pure NBA Baseline",
            f"{p['den_win_prob_rationalist'] * 100:.1f}%",
            delta=f"Margin {p['den_margin_rationalist']:+.1f}",
            delta_color="off",
            border=True,
        )
        col4.metric(
            "Projected Margin",
            f"{p['den_margin_gated']:+.1f}",
            delta=f"Gate {p['vibe_gate_weight'] * 100:.1f}%",
            delta_color="off",
            border=True,
        )

        left, right = st.columns([1, 1.4])
        with left:
            st.plotly_chart(
                make_vibe_gate_gauge(p["vibe_gate_weight"]),
                theme="streamlit",
                width="stretch",
            )
            with st.container(border=True):
                st.markdown("**Celestial Weather**")
                phase = "Waxing" if c["moon_is_waxing"] else "Waning"
                st.write(
                    f"- **Moon:** {c['moon_zodiac']} ({c['moon_illumination'] * 100:.0f}% {phase})\n"
                    f"- **Sun:** {c['sun_zodiac']}\n"
                    f"- **Retrogrades:** Mercury={'Yes' if c['mercury_retrograde'] else 'No'}, "
                    f"Mars={'Yes' if c['mars_retrograde'] else 'No'}\n"
                    f"- **Aspects:** Sun-Moon `{c['sun_moon_aspect']}` | Mars-Saturn `{c['mars_saturn_aspect']}`"
                )
            with st.container(border=True):
                st.markdown("**3-Card Tarot Spread**")
                st.write(
                    f"- **Past:** {t['past']}\n"
                    f"- **Present:** {t['present']}\n"
                    f"- **Outcome:** {t['outcome']}"
                )

        with right:
            with st.container(border=True):
                if reading:
                    st.markdown(reading, unsafe_allow_html=False)
                else:
                    st.info("No Oracle reading is published for the next game yet.")

# ==================== TAB 2: LIVE ACCURACY TRACKER ====================
with tab_live:
    ledger = load_ledger(LEDGER_CSV)
    summary = load_json(SUMMARY_JSON) or build_accuracy_summary(LEDGER_CSV)

    if ledger.empty or "overall" not in summary:
        st.info("No graded games are recorded yet. Results appear automatically after completed Nuggets games.")
    else:
        ov = summary["overall"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Graded Games",
            ov["n_games"],
            delta=f"Streak: {summary.get('current_streak', '-')}",
            delta_color="off",
            border=True,
        )
        k2.metric(
            "Gated Accuracy",
            f"{ov['gated_accuracy'] * 100:.1f}%",
            delta=f"{(ov['gated_accuracy'] - ov['rationalist_accuracy']) * 100:+.1f} pp vs. NBA",
            border=True,
        )
        k3.metric(
            "Gated Log-Loss",
            f"{ov['gated_log_loss']:.4f}",
            delta=f"{ov['log_loss_delta_gated_minus_rat']:+.4f} vs. NBA",
            delta_color="inverse",
            border=True,
        )
        k4.metric(
            "Gated Brier",
            f"{ov['gated_brier']:.4f}",
            delta=f"{ov['gated_brier'] - ov['rationalist_brier']:+.4f} vs. NBA",
            delta_color="inverse",
            border=True,
        )
        k5.metric(
            "Margin MAE",
            f"{ov['gated_margin_mae']:.2f}",
            delta=f"{ov['gated_margin_mae'] - ov['rationalist_margin_mae']:+.2f} pts",
            delta_color="inverse",
            border=True,
        )

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(
                make_cumulative_chart(
                    ledger,
                    "gated_correct",
                    "rationalist_correct",
                    "Cumulative Win-Pick Accuracy (%)",
                    "Accuracy (%)",
                    as_pct=True,
                ),
                theme="streamlit",
                width="stretch",
            )
        with c_right:
            st.plotly_chart(
                make_cumulative_chart(
                    ledger,
                    "gated_log_loss",
                    "rationalist_log_loss",
                    "Cumulative Log-Loss (Lower Is Better)",
                    "Log-Loss",
                    as_pct=False,
                ),
                theme="streamlit",
                width="stretch",
            )

        # Vibe Gate Regime Breakdown
        st.subheader("Performance by Vibe Gate Regime")
        regime_rows = []
        for label, key in [
            ("Skeptical (< 10%)", "skeptical_under_10pct"),
            ("Cautiously Curious (10% - 25%)", "curious_10_to_25pct"),
            ("Wide Open (> 25%)", "wide_open_over_25pct"),
        ]:
            blk = summary.get("by_gate_regime", {}).get(key, {"n_games": 0})
            if blk.get("n_games", 0) > 0:
                regime_rows.append(
                    {
                        "Gate Regime": label,
                        "Games": blk["n_games"],
                        "Gated Acc": f"{blk['gated_accuracy'] * 100:.1f}%",
                        "NBA Acc": f"{blk['rationalist_accuracy'] * 100:.1f}%",
                        "Gated Log-Loss": blk["gated_log_loss"],
                        "NBA Log-Loss": blk["rationalist_log_loss"],
                    }
                )
        if regime_rows:
            st.dataframe(pd.DataFrame(regime_rows), hide_index=True, width="stretch")

        # Filterable Game-by-Game Ledger
        st.subheader("Game-by-Game Ledger")
        home_filter = st.segmented_control(
            "Location filter",
            options=["All", "Home", "Away"],
            default="All",
        )
        filtered = ledger.copy()
        if home_filter == "Home" and "den_is_home" in filtered.columns:
            filtered = filtered[filtered["den_is_home"] == True]
        elif home_filter == "Away" and "den_is_home" in filtered.columns:
            filtered = filtered[filtered["den_is_home"] == False]

        display_cols = [
            "game_date_mt",
            "matchup_label",
            "den_win_prob_gated",
            "den_win_prob_rationalist",
            "vibe_gate_weight",
            "den_score",
            "opp_score",
            "gated_correct",
            "rationalist_correct",
            "gated_log_loss",
            "rationalist_log_loss",
            "gated_margin_err",
        ]
        available_cols = [c for c in display_cols if c in filtered.columns]
        st.dataframe(
            filtered[available_cols].sort_values("game_date_mt", ascending=False),
            hide_index=True,
            width="stretch",
        )

# ==================== TAB 3: 4-WAY ABLATION STUDY ====================
with tab_ablation:
    ablation = load_json(ABLATION_JSON)
    if ablation is None:
        st.info("Ablation metrics are not published yet.")
    else:
        for split_key, heading in [("val", "Validation Split"), ("test", "Held-Out Test Split")]:
            rows = []
            for mode, data in ablation.items():
                if isinstance(data, dict) and split_key in data:
                    m = data[split_key]
                    rows.append({"Mode": mode, **m})
            if rows:
                st.subheader(heading)
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if GATE_HIST_PNG.exists():
        st.subheader("Validation Vibe Gate Distribution")
        st.image(str(GATE_HIST_PNG), width="content")