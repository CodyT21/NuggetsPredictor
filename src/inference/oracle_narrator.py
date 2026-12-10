import argparse
import json
import os
import urllib.request
from pathlib import Path

DEFAULT_INPUT_PATH = Path("reports/next_game_prediction.json")
DEFAULT_OUTPUT_PATH = Path("reports/next_game_reading.md")
DECK_PATH = Path("data/static/tarot_deck.json")

SYSTEM_PROMPT = """You are the Denver Nuggets Gated Oracle: a sharp, witty NBA analytics writer who also reads the cosmos and Tarot with a knowing wink.

STRICT GROUNDING RULES:
1. Use ONLY the numbers, matchup facts, celestial states, and Tarot cards provided in the JSON payload.
2. NEVER invent player names, injury reports, betting spreads, or box-score stats not present in the payload.
3. Preserve the exact formatted percentages and margin numbers provided in the prompt.
4. Reflect the Vibe Gate weight honestly:
   - Below 10%: The model is deeply skeptical of the cosmos tonight—relying almost entirely on basketball fundamentals.
   - 10% to 25%: The model is listening with a raised eyebrow—letting the vibes nudge the forecast slightly.
   - Above 25%: The Vibe Gate is wide open—celestial and Tarot signals are actively steering the forecast.

OUTPUT FORMAT (Markdown):
## The Verdict
1-2 punchy sentences stating the matchup, pick, Nuggets win probability, projected margin, and Vibe Gate posture.

## Basketball vs. Vibes
2-3 sentences comparing the Pure NBA Baseline against the Gated Oracle probability, citing the exact Vibe Shift (in percentage points) and rest context.

## Celestial Weather
2-3 sentences interpreting the Moon sign/phase, Sun sign, Mercury/Mars retrograde status, and active Sun-Moon / Mars-Saturn aspects.

## The 3-Card Spread
Three concise bullet points—one each for **Past**, **Present**, and **Outcome**—weaving each card's exact upright/reversed meaning into the game's narrative arc.

## Oracle's Final Word
One memorable closing line tying the statistical edge and cosmic tone together."""


def load_card_meanings(deck_path: Path = DECK_PATH) -> dict[str, str]:
    """Map 'Card Name (Upright|Reversed)' -> canonical meaning from tarot_deck.json."""
    if not deck_path.exists():
        return {}
    with open(deck_path, "r", encoding="utf-8") as f:
        deck = json.load(f)

    lookup: dict[str, str] = {}
    for card in deck:
        name = card["name"]
        lookup[f"{name} (Upright)"] = card.get("meaning_upright", "").strip()
        lookup[f"{name} (Reversed)"] = card.get("meaning_reversed", "").strip()
    return lookup


def interpret_vibe_gate(gate: float) -> str:
    if gate < 0.10:
        return "skeptical (pure basketball fundamentals dominating)"
    if gate < 0.25:
        return "cautiously curious (minor cosmic nudge)"
    return "wide open (strong celestial/tarot influence)"


def build_user_prompt(payload: dict, card_meanings: dict[str, str]) -> str:
    m = payload["matchup"]
    p = payload["prediction"]
    c = payload["celestial"]
    t = payload["tarot"]

    gated_pct = f"{p['den_win_prob_gated'] * 100:.1f}%"
    rat_pct = f"{p['den_win_prob_rationalist'] * 100:.1f}%"
    shift_pp = f"{p['vibe_prob_shift'] * 100:+.1f} pp"
    gate_pct = f"{p['vibe_gate_weight'] * 100:.1f}%"
    margin_str = f"{p['den_margin_gated']:+.1f}"
    rat_margin_str = f"{p['den_margin_rationalist']:+.1f}"

    tarot_context = {
        slot: {
            "card": t[slot],
            "meaning": card_meanings.get(t[slot], "Traditional Rider-Waite-Smith symbolism."),
        }
        for slot in ("past", "present", "outcome")
    }

    grounded_brief = {
        "matchup_label": m["matchup_label"],
        "game_date_mt": m["game_date_mt"],
        "den_is_home": m["den_is_home"],
        "home_rest_days": m["home_rest_days"],
        "away_rest_days": m["away_rest_days"],
        "pick": p["pick"],
        "nuggets_win_prob_gated": gated_pct,
        "nuggets_margin_gated": margin_str,
        "nuggets_win_prob_rationalist": rat_pct,
        "nuggets_margin_rationalist": rat_margin_str,
        "vibe_prob_shift": shift_pp,
        "vibe_gate_weight": gate_pct,
        "vibe_gate_posture": interpret_vibe_gate(p["vibe_gate_weight"]),
        "celestial": {
            "moon_zodiac": c["moon_zodiac"],
            "sun_zodiac": c["sun_zodiac"],
            "moon_illumination_pct": f"{c['moon_illumination'] * 100:.0f}%",
            "moon_phase_direction": "Waxing" if c["moon_is_waxing"] else "Waning",
            "mercury_retrograde": c["mercury_retrograde"],
            "mars_retrograde": c["mars_retrograde"],
            "sun_moon_aspect": c["sun_moon_aspect"],
            "mars_saturn_aspect": c["mars_saturn_aspect"],
        },
        "tarot": tarot_context,
    }

    return (
        "Generate a grounded pre-game Oracle reading from this exact prediction payload:\n\n"
        f"```json\n{json.dumps(grounded_brief, indent=2)}\n```"
    )


def generate_with_gemini(user_prompt: str, model_name: str, temperature: float) -> str:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Export it or run with --backend ollama / --backend template."
        )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=temperature,
            max_output_tokens=700,
        ),
    )
    return (response.text or "").strip()


def generate_with_ollama(
    user_prompt: str,
    model_name: str,
    temperature: float,
    host: str = "http://localhost:11434",
) -> str:
    body = json.dumps(
        {
            "model": model_name,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{host}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["message"]["content"].strip()


def generate_with_template(payload: dict, card_meanings: dict[str, str]) -> str:
    """Zero-dependency deterministic fallback for offline runs and unit testing."""
    m = payload["matchup"]
    p = payload["prediction"]
    c = payload["celestial"]
    t = payload["tarot"]

    gated_pct = f"{p['den_win_prob_gated'] * 100:.1f}%"
    rat_pct = f"{p['den_win_prob_rationalist'] * 100:.1f}%"
    shift_pp = f"{p['vibe_prob_shift'] * 100:+.1f} pp"
    gate_pct = f"{p['vibe_gate_weight'] * 100:.1f}%"
    margin_str = f"{p['den_margin_gated']:+.1f}"
    posture = interpret_vibe_gate(p["vibe_gate_weight"])
    phase_dir = "Waxing" if c["moon_is_waxing"] else "Waning"

    retro_notes = []
    if c["mercury_retrograde"]:
        retro_notes.append("Mercury is in retrograde")
    if c["mars_retrograde"]:
        retro_notes.append("Mars is in retrograde")
    retro_str = " and ".join(retro_notes) if retro_notes else "neither Mercury nor Mars is in retrograde"

    return (
        f"# Denver Nuggets Gated Oracle: {m['matchup_label']} ({m['game_date_mt']})\n\n"
        f"## The Verdict\n"
        f"The Oracle leans **{p['pick']}**, giving Denver a **{gated_pct}** win probability "
        f"(projected margin **{margin_str}**). With the Vibe Gate at **{gate_pct}**, the model is {posture}.\n\n"
        f"## Basketball vs. Vibes\n"
        f"Branch A's Pure NBA Baseline prices Denver at **{rat_pct}** with home rest at "
        f"{int(m['home_rest_days'])} day(s) and away rest at {int(m['away_rest_days'])} day(s). "
        f"Layering in Branch B produces a **{shift_pp}** Vibe Shift.\n\n"
        f"## Celestial Weather\n"
        f"Tip-off arrives under a **{c['moon_illumination'] * 100:.0f}% {phase_dir} Moon in {c['moon_zodiac']}** "
        f"with the Sun in **{c['sun_zodiac']}**, while {retro_str}. "
        f"Active aspects read **Sun-Moon: {c['sun_moon_aspect']}** and **Mars-Saturn: {c['mars_saturn_aspect']}**.\n\n"
        f"## The 3-Card Spread\n"
        f"- **Past — {t['past']}:** {card_meanings.get(t['past'], 'Sets the momentum entering tip-off.')}\n"
        f"- **Present — {t['present']}:** {card_meanings.get(t['present'], 'Frames the energy on the floor tonight.')}\n"
        f"- **Outcome — {t['outcome']}:** {card_meanings.get(t['outcome'], 'Points to how the fourth quarter settles.')}\n\n"
        f"## Oracle's Final Word\n"
        f"Trust the {rat_pct} basketball spine first, keep one eye on {t['outcome']}, and let the {gate_pct} Vibe Gate do the talking."
    )


def verify_grounding(reading: str, payload: dict) -> list[str]:
    """Return a list of any critical facts missing from the generated reading."""
    p = payload["prediction"]
    t = payload["tarot"]

    expected_tokens = [
        f"{p['den_win_prob_gated'] * 100:.1f}%",
        f"{p['vibe_gate_weight'] * 100:.1f}%",
        t["past"].split(" (")[0],
        t["present"].split(" (")[0],
        t["outcome"].split(" (")[0],
    ]
    return [tok for tok in expected_tokens if tok not in reading]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 LLM Oracle Narrator")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Prediction JSON path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output Markdown path.")
    parser.add_argument(
        "--backend",
        choices=["gemini", "ollama", "template"],
        default="ollama",
        help="LLM backend (or offline template).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model ID (defaults: gemini-3.8-flash for gemini, llama3.2 for ollama).",
    )
    parser.add_argument("--temperature", type=float, default=0.4, help="Sampling temperature.")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Missing {args.input}. Run:\n"
            "python -m src.inference.predict_next_game --json-out reports/next_game_prediction.json"
        )

    with open(args.input, "r", encoding="utf-8") as f:
        payload = json.load(f)

    card_meanings = load_card_meanings()
    user_prompt = build_user_prompt(payload, card_meanings)

    if args.backend == "gemini":
        model_name = args.model or "gemini-2.5-flash"
        reading = generate_with_gemini(user_prompt, model_name=model_name, temperature=args.temperature)
    elif args.backend == "ollama":
        model_name = args.model or "llama3.2"
        reading = generate_with_ollama(user_prompt, model_name=model_name, temperature=args.temperature)
    else:
        reading = generate_with_template(payload, card_meanings)

    missing = verify_grounding(reading, payload)
    if missing:
        print(f"Grounding warning — missing expected tokens in output: {missing}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(reading + "\n", encoding="utf-8")

    print("\n" + reading + "\n")
    print(f"Saved Oracle reading -> {args.output}")


if __name__ == "__main__":
    main()