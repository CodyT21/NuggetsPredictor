import pandas as pd
import torch

from src.features.tarot_silver import (
    EMB_OUT_PATH,
    SILVER_OUT_PATH,
    SPINE_PATH,
    draw_deterministic_spread,
    load_tarot_deck,
)


def test_spread_determinism_and_uniqueness():
    deck = load_tarot_deck()
    a = draw_deterministic_spread("2026-12-10", "LAL", deck)
    b = draw_deterministic_spread("2026-12-10", "LAL", deck)
    c = draw_deterministic_spread("2026-12-10", "BOS", deck)

    assert a == b, "Same date + opponent must produce identical spreads"
    assert a != c, "Different opponents on the same date should diverge"

    card_ids = [a["tarot_past_card_id"], a["tarot_present_card_id"], a["tarot_outcome_card_id"]]
    assert len(set(card_ids)) == 3, "Spread drew duplicate cards"


def test_tarot_silver_and_embeddings_integrity():
    spine = pd.read_parquet(SPINE_PATH)
    tarot = pd.read_parquet(SILVER_OUT_PATH)

    assert len(tarot) == len(spine)
    assert tarot["GAME_ID"].is_unique
    assert set(tarot["GAME_ID"]) == set(spine["GAME_ID"].astype(str))
    assert tarot.isna().sum().sum() == 0

    for col in ["tarot_past_state_id", "tarot_present_state_id", "tarot_outcome_state_id"]:
        assert tarot[col].between(0, 155).all()

    ckpt = torch.load(EMB_OUT_PATH, map_location="cpu", weights_only=True)
    embs = ckpt["embeddings"]
    assert embs.shape == (156, 384)
    assert embs.dtype == torch.float32
    assert torch.isfinite(embs).all()

    # Check L2 normalization
    norms = embs.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)