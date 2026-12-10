from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.models.gated_oracle import (
    CELESTIAL_NUM_FEATURES,
    TAROT_COUNT_COLS,
    GatedOracleNet,
)
from src.models.nba_dataset import CTX_FEATURES, SEQ_FEATURES
from src.models.nba_transformer import NBAMatchupNet

REAL_NBA_CKPT = Path("checkpoints/nba_branch_a_best.pt")
REAL_TAROT_EMB = Path("data/gold/tarot_card_embeddings.pt")


@pytest.fixture
def mock_checkpoints(tmp_path: Path) -> tuple[Path, Path, dict, torch.Tensor]:
    """Create temporary Branch A checkpoint and normalized (156, 384) Tarot embeddings."""
    torch.manual_seed(42)
    model_kwargs = {
        "f_seq": len(SEQ_FEATURES),
        "f_ctx": len(CTX_FEATURES),
        "seq_len": 10,
        "d_model": 32,
        "nhead": 4,
        "num_layers": 2,
        "dropout": 0.1,
    }
    nba_net = NBAMatchupNet(**model_kwargs)
    nba_state = {k: v.clone() for k, v in nba_net.state_dict().items()}

    nba_ckpt_path = tmp_path / "nba_branch_a_best.pt"
    torch.save(
        {"model_kwargs": model_kwargs, "model_state_dict": nba_state},
        nba_ckpt_path,
    )

    embs = torch.randn(156, 384, dtype=torch.float32)
    embs = embs / embs.norm(dim=-1, keepdim=True)
    tarot_emb_path = tmp_path / "tarot_card_embeddings.pt"
    torch.save({"model_name": "mock-minilm", "embeddings": embs}, tarot_emb_path)

    return nba_ckpt_path, tarot_emb_path, nba_state, embs


@pytest.fixture
def dummy_batch() -> dict[str, torch.Tensor]:
    """Synthetic multimodal batch including one all-masked season-opener row."""
    torch.manual_seed(7)
    B, T = 4, 10
    home_mask = torch.zeros(B, T, dtype=torch.bool)
    away_mask = torch.zeros(B, T, dtype=torch.bool)
    home_mask[0, :] = True  # Season opener edge case
    away_mask[0, :] = True

    return {
        "home_seq": torch.randn(B, T, len(SEQ_FEATURES)),
        "home_mask": home_mask,
        "away_seq": torch.randn(B, T, len(SEQ_FEATURES)),
        "away_mask": away_mask,
        "ctx": torch.randn(B, len(CTX_FEATURES)),
        "celestial_num": torch.randn(B, len(CELESTIAL_NUM_FEATURES)),
        "moon_zodiac_id": torch.randint(0, 12, (B,), dtype=torch.long),
        "sun_zodiac_id": torch.randint(0, 12, (B,), dtype=torch.long),
        "tarot_state_ids": torch.randint(0, 156, (B, 3), dtype=torch.long),
        "tarot_counts": torch.randint(0, 4, (B, len(TAROT_COUNT_COLS))).float(),
        "y_win": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "y_margin": torch.tensor([9.0, -5.0, 4.0, -12.0]),
    }


def _forward_batch(oracle: GatedOracleNet, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return oracle(
        home_seq=batch["home_seq"],
        home_mask=batch["home_mask"],
        away_seq=batch["away_seq"],
        away_mask=batch["away_mask"],
        ctx=batch["ctx"],
        celestial_num=batch["celestial_num"],
        moon_zodiac_id=batch["moon_zodiac_id"],
        sun_zodiac_id=batch["sun_zodiac_id"],
        tarot_state_ids=batch["tarot_state_ids"],
        tarot_counts=batch["tarot_counts"],
    )


def test_from_pretrained_loads_checkpoints_and_freezes_tarot_table(mock_checkpoints):
    nba_ckpt_path, tarot_emb_path, nba_state, embs = mock_checkpoints

    oracle = GatedOracleNet.from_pretrained(
        nba_ckpt_path=nba_ckpt_path,
        tarot_emb_path=tarot_emb_path,
        freeze_branch_a=True,
        mode="gated",
    )

    #