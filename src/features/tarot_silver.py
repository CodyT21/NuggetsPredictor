import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

SPINE_PATH = Path("data/silver/nba/nuggets_game_spine.parquet")
DECK_PATH = Path("data/static/tarot_deck.json")
SILVER_OUT_PATH = Path("data/silver/witchy/tarot_spreads.parquet")
EMB_OUT_PATH = Path("data/gold/tarot_card_embeddings.pt")

HF_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SPREAD_SLOTS = ("past", "present", "outcome")


def load_tarot_deck(path: Path = DECK_PATH) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Download it with:\n"
            "curl -L -o data/static/tarot_deck.json "
            "https://raw.githubusercontent.com/Tarotoo-com/tarotoo-tarot-dataset/main/data/cards.json"
        )
    with open(path, "r", encoding="utf-8") as f:
        deck = json.load(f)

    # Sort by stable card id (0..77) so card_state_id mapping never shifts
    deck = sorted(deck, key=lambda c: int(c["id"]))
    if len(deck) != 78:
        raise ValueError(f"Expected 78 tarot cards, found {len(deck)}")
    return deck


def draw_deterministic_spread(
    game_date_str: str,
    opp_abbr: str,
    deck: list[dict],
    reversed_prob: float = 0.5,
) -> dict:
    """
    Deterministically draw 3 unique cards (Past, Present, Outcome) with upright/reversed
    orientations from sha256(f"{game_date_str}_{opp_abbr}").
    """
    seed_bytes = hashlib.sha256(f"{game_date_str}_{opp_abbr}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))

    drawn_ids = rng.sample(range(len(deck)), k=3)
    record: dict = {}
    major_count = 0
    reversed_count = 0
    spread_labels = []

    for slot, card_id in zip(SPREAD_SLOTS, drawn_ids):
        card = deck[card_id]
        is_rev = int(rng.random() < reversed_prob)
        orientation = "Reversed" if is_rev else "Upright"
        state_id = card_id * 2 + is_rev  # Maps cleanly to [0, 155]

        major_count += int(card.get("arcana") == "major")
        reversed_count += is_rev
        spread_labels.append(f"{card['name']} ({orientation})")

        record[f"tarot_{slot}_card_id"] = card_id
        record[f"tarot_{slot}_is_reversed"] = is_rev
        record[f"tarot_{slot}_state_id"] = state_id
        record[f"tarot_{slot}_name"] = f"{card['name']} ({orientation})"

    record["tarot_major_count"] = major_count
    record["tarot_reversed_count"] = reversed_count
    record["tarot_spread_summary"] = " | ".join(spread_labels)
    return record


def build_card_state_texts(deck: list[dict]) -> list[str]:
    """
    Build 156 concise descriptions ordered by state_id = card_id * 2 + is_reversed.
    Kept well under all-MiniLM-L6-v2's 256-word-piece limit.
    """
    texts: list[str] = []
    for card in deck:
        name = card["name"]
        arcana = card.get("arcana", "")
        element = card.get("element", "")
        meta = f"{arcana} arcana, {element} element".strip(", ")

        upright_meaning = card.get("meaning_upright", "")
        reversed_meaning = card.get("meaning_reversed", "")

        texts.append(f"{name} (Upright, {meta}): {upright_meaning}")
        texts.append(f"{name} (Reversed, {meta}): {reversed_meaning}")
    return texts


def precompute_tarot_embeddings(
    deck: list[dict],
    out_path: Path = EMB_OUT_PATH,
    model_name: str = HF_MODEL_NAME,
) -> torch.Tensor:
    """Encode all 156 card-orientation states into a normalized (156, 384) float32 tensor."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    texts = build_card_state_texts(deck)

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    encoder = SentenceTransformer(model_name, device=device)

    embs = encoder.encode(
        texts,
        batch_size=64,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embs_cpu = embs.detach().to(device="cpu", dtype=torch.float32)

    torch.save(
        {
            "model_name": model_name,
            "embeddings": embs_cpu,  # shape: (156, 384)
            "texts": texts,
        },
        out_path,
    )
    print(f"Saved Tarot lookup table {tuple(embs_cpu.shape)} -> {out_path}")
    return embs_cpu


def build_tarot_silver(force_recompute_embs: bool = False) -> None:
    SILVER_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    deck = load_tarot_deck()
    spine = pd.read_parquet(SPINE_PATH)

    rows = []
    game_dates = pd.to_datetime(spine["GAME_DATE"]).dt.strftime("%Y-%m-%d")
    for gid, dt_str, opp in zip(
        spine["GAME_ID"].astype(str),
        game_dates,
        spine["OPP_ABBREVIATION"].astype(str),
    ):
        spread = draw_deterministic_spread(dt_str, opp, deck)
        spread["GAME_ID"] = gid
        rows.append(spread)

    tarot_df = pd.DataFrame(rows)
    # Put GAME_ID first
    cols = ["GAME_ID"] + [c for c in tarot_df.columns if c != "GAME_ID"]
    tarot_df = tarot_df[cols]

    tarot_df.to_parquet(SILVER_OUT_PATH, index=False)
    print(f"Saved {len(tarot_df):,} Tarot spreads -> {SILVER_OUT_PATH}")
    print(tarot_df[["GAME_ID", "tarot_spread_summary"]].tail(5).to_string(index=False))

    if force_recompute_embs or not EMB_OUT_PATH.exists():
        precompute_tarot_embeddings(deck)
    else:
        print(f"Using cached Tarot embeddings -> {EMB_OUT_PATH}")


if __name__ == "__main__":
    build_tarot_silver()