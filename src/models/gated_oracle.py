from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn

from src.models.nba_transformer import NBAMatchupNet

AblationMode = Literal["gated", "rationalist", "mystic", "unchecked"]

# Canonical continuous/binary columns from data/silver/witchy/celestial_features.parquet
CELESTIAL_NUM_FEATURES = [
    "moon_phase_sin",
    "moon_phase_cos",
    "moon_illumination",
    "moon_is_waxing",
    "moon_is_full_window",
    "moon_is_new_window",
    "moon_distance_km",
    "moon_lon_sin",
    "moon_lon_cos",
    "mercury_is_retrograde",
    "mercury_speed_deg_day",
    "mars_is_retrograde",
    "mars_speed_deg_day",
    "sun_moon_sep_deg",
    "sun_moon_diff_sin",
    "sun_moon_diff_cos",
    "sun_moon_is_hard_aspect",
    "sun_moon_is_soft_aspect",
    "mars_saturn_sep_deg",
    "mars_saturn_diff_sin",
    "mars_saturn_diff_cos",
    "mars_saturn_is_hard_aspect",
    "mars_saturn_is_soft_aspect",
]

TAROT_STATE_COLS = [
    "tarot_past_state_id",
    "tarot_present_state_id",
    "tarot_outcome_state_id",
]

TAROT_COUNT_COLS = [
    "tarot_major_count",
    "tarot_reversed_count",
]


class TarotSpreadEncoder(nn.Module):
    """Encodes a 3-card deterministic Tarot spread using frozen Hugging Face card embeddings."""

    def __init__(
        self,
        card_embeddings: torch.Tensor,
        d_out: int = 32,
        dropout: float = 0.25,
    ):
        super().__init__()
        # card_embeddings: (156, 384) normalized float32 tensor
        emb_dim = card_embeddings.size(1)
        self.card_emb = nn.Embedding.from_pretrained(card_embeddings.float(), freeze=True)
        # Learnable position embedding for Past (0), Present (1), Outcome (2)
        self.slot_pos = nn.Parameter(torch.randn(1, 3, emb_dim) * 0.02)

        self.proj = nn.Sequential(
            nn.Linear(emb_dim * 3 + len(TAROT_COUNT_COLS), 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
        )

    def forward(self, state_ids: torch.Tensor, tarot_counts: torch.Tensor) -> torch.Tensor:
        # state_ids: (B, 3) int64 in [0, 155], tarot_counts: (B, 2) float32
        x = self.card_emb(state_ids) + self.slot_pos  # (B, 3, 384)
        flat = torch.cat([x.flatten(start_dim=1), tarot_counts], dim=-1)
        return self.proj(flat)  # (B, d_out)


class WitchyBranchEncoder(nn.Module):
    """Branch B: Fuses celestial astronomy, zodiac embeddings, and 3-card Tarot spreads."""

    def __init__(
        self,
        f_celestial: int,
        card_embeddings: torch.Tensor,
        d_zodiac: int = 8,
        d_tarot: int = 32,
        d_witch: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.moon_zodiac_emb = nn.Embedding(12, d_zodiac)
        self.sun_zodiac_emb = nn.Embedding(12, d_zodiac)
        self.tarot_encoder = TarotSpreadEncoder(
            card_embeddings=card_embeddings,
            d_out=d_tarot,
            dropout=dropout,
        )

        in_dim = f_celestial + 2 * d_zodiac + d_tarot
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_witch),
            nn.LayerNorm(d_witch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_witch, d_witch),
            nn.LayerNorm(d_witch),
            nn.GELU(),
        )

    def forward(
        self,
        celestial_num: torch.Tensor,
        moon_zodiac_id: torch.Tensor,
        sun_zodiac_id: torch.Tensor,
        tarot_state_ids: torch.Tensor,
        tarot_counts: torch.Tensor,
    ) -> torch.Tensor:
        z_moon = self.moon_zodiac_emb(moon_zodiac_id)  # (B, d_zodiac)
        z_sun = self.sun_zodiac_emb(sun_zodiac_id)    # (B, d_zodiac)
        h_tarot = self.tarot_encoder(tarot_state_ids, tarot_counts)  # (B, d_tarot)

        x = torch.cat([celestial_num, z_moon, z_sun, h_tarot], dim=-1)
        return self.mlp(x)  # (B, d_witch)


class GatedOracleNet(nn.Module):
    """
    Multimodal Gated Oracle combining:
      - Branch A: Pre-trained NBAMatchupNet (basketball sequences + context)
      - Branch B: WitchyBranchEncoder (celestial + Tarot)
      - Fusion:   Learnable scalar Vibe Gate g in (0, 1)
    """

    def __init__(
        self,
        nba_net: NBAMatchupNet,
        card_embeddings: torch.Tensor,
        f_celestial: int = len(CELESTIAL_NUM_FEATURES),
        d_witch: int = 64,
        dropout: float = 0.25,
        gate_bias_init: float = -2.5,
        freeze_branch_a: bool = True,
        mode: AblationMode = "gated",
    ):
        super().__init__()
        self.nba_net = nba_net
        self.mode = mode
        self.freeze_branch_a = freeze_branch_a

        d_nba = self.nba_net.win_head.in_features

        self.witch_encoder = WitchyBranchEncoder(
            f_celestial=f_celestial,
            card_embeddings=card_embeddings,
            d_witch=d_witch,
            dropout=dropout,
        )

        # Project Branch B into Branch A's latent space as a residual correction
        self.witch_to_nba = nn.Sequential(
            nn.Linear(d_witch, d_nba),
            nn.LayerNorm(d_nba),
        )
        nn.init.normal_(self.witch_to_nba[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.witch_to_nba[0].bias)

        # Learnable scalar Vibe Gate: g = sigmoid(MLP([h_nba, h_witch]))
        gate_hidden = max(16, d_nba // 2)
        self.vibe_gate_net = nn.Sequential(
            nn.Linear(d_nba + d_witch, gate_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, 1),
        )
        nn.init.zeros_(self.vibe_gate_net[-1].weight)
        nn.init.constant_(self.vibe_gate_net[-1].bias, gate_bias_init)

        # Dedicated heads initialized from Branch A (or fresh for Pure Mystic ablation)
        self.win_head = nn.Linear(d_nba, 1)
        self.margin_head = nn.Linear(d_nba, 1)
        if mode != "mystic":
            self.win_head.load_state_dict(self.nba_net.win_head.state_dict())
            self.margin_head.load_state_dict(self.nba_net.margin_head.state_dict())

        self.set_branch_a_trainable(not freeze_branch_a)

    def set_branch_a_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze Branch A (e.g., for Stage 2 low-LR joint fine-tuning)."""
        self.freeze_branch_a = not trainable
        for p in self.nba_net.parameters():
            p.requires_grad = trainable
        if not trainable:
            self.nba_net.eval()

    def train(self, mode: bool = True):
        """Keep frozen Branch A in eval() so its dropout stays deterministic."""
        super().train(mode)
        if self.freeze_branch_a:
            self.nba_net.eval()
        return self

    @classmethod
    def from_pretrained(
        cls,
        nba_ckpt_path: Path | str = "checkpoints/nba_branch_a_best.pt",
        tarot_emb_path: Path | str = "data/gold/tarot_card_embeddings.pt",
        map_location: str | torch.device = "cpu",
        **kwargs,
    ) -> "GatedOracleNet":
        """Load pre-trained Branch A weights and frozen Tarot card embeddings."""
        nba_ckpt = torch.load(nba_ckpt_path, map_location=map_location, weights_only=True)
        nba_net = NBAMatchupNet(**nba_ckpt["model_kwargs"])
        nba_net.load_state_dict(nba_ckpt["model_state_dict"])

        tarot_ckpt = torch.load(tarot_emb_path, map_location=map_location, weights_only=True)
        card_embeddings = tarot_ckpt["embeddings"]

        return cls(nba_net=nba_net, card_embeddings=card_embeddings, **kwargs)

    def forward(
        self,
        home_seq: torch.Tensor,
        home_mask: torch.Tensor,
        away_seq: torch.Tensor,
        away_mask: torch.Tensor,
        ctx: torch.Tensor,
        celestial_num: torch.Tensor,
        moon_zodiac_id: torch.Tensor,
        sun_zodiac_id: torch.Tensor,
        tarot_state_ids: torch.Tensor,
        tarot_counts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B = ctx.size(0)
        device = ctx.device

        # --- Branch A: Basketball Sequence Encoder ---
        if self.mode == "mystic":
            h_nba = None
        elif self.freeze_branch_a:
            with torch.no_grad():
                h_nba = self.nba_net.encode_matchup(
                    home_seq, home_mask, away_seq, away_mask, ctx
                )
        else:
            h_nba = self.nba_net.encode_matchup(
                home_seq, home_mask, away_seq, away_mask, ctx
            )

        # --- Branch B: Celestial + Tarot Encoder ---
        if self.mode == "rationalist":
            h_fused = h_nba
            vibe_gate = torch.zeros((B, 1), dtype=ctx.dtype, device=device)
        else:
            h_witch = self.witch_encoder(
                celestial_num=celestial_num,
                moon_zodiac_id=moon_zodiac_id,
                sun_zodiac_id=sun_zodiac_id,
                tarot_state_ids=tarot_state_ids,
                tarot_counts=tarot_counts,
            )
            delta_h = self.witch_to_nba(h_witch)

            if self.mode == "mystic":
                h_fused = delta_h
                vibe_gate = torch.ones((B, 1), dtype=ctx.dtype, device=device)
            elif self.mode == "unchecked":
                h_fused = h_nba + delta_h
                vibe_gate = torch.ones((B, 1), dtype=ctx.dtype, device=device)
            else:  # "gated"
                gate_in = torch.cat([h_nba, h_witch], dim=-1)
                vibe_gate = torch.sigmoid(self.vibe_gate_net(gate_in))  # (B, 1)
                h_fused = h_nba + vibe_gate * delta_h

        win_logit = self.win_head(h_fused).squeeze(-1)        # (B,)
        margin_pred = self.margin_head(h_fused).squeeze(-1)   # (B,)

        return {
            "win_logit": win_logit,
            "margin_pred": margin_pred,
            "vibe_gate": vibe_gate.squeeze(-1),  # (B,) in [0, 1]
        }