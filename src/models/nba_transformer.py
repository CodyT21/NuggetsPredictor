import torch
import torch.nn as nn


class TeamSequenceEncoder(nn.Module):
    """Encodes a team's last T games into a single d_model vector using Pre-Norm Transformer."""

    def __init__(
        self,
        f_seq: int,
        seq_len: int = 10,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(f_seq, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len + 1, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-Norm stabilizes small-batch training
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, seq: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, F_seq), pad_mask: (B, T) where True = padded
        B = seq.size(0)
        x = self.input_proj(seq)                                # (B, T, d_model)

        cls = self.cls_token.expand(B, -1, -1)                  # (B, 1, d_model)
        x = torch.cat([cls, x], dim=1) + self.pos_emb           # (B, T+1, d_model)
        x = self.emb_drop(x)

        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=pad_mask.device)
        full_mask = torch.cat([cls_mask, pad_mask], dim=1)      # (B, T+1)

        out = self.encoder(x, src_key_padding_mask=full_mask)
        return self.final_norm(out[:, 0])                       # Return [CLS] embedding (B, d_model)


class NBAMatchupNet(nn.Module):
    """Branch A: Siamese Team Sequence Encoder + Matchup Fusion + Multi-Task Head."""

    def __init__(
        self,
        f_seq: int,
        f_ctx: int,
        seq_len: int = 10,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.team_encoder = TeamSequenceEncoder(
            f_seq=f_seq,
            seq_len=seq_len,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        fusion_in = d_model * 3 + f_ctx  # [h_home, h_away, h_home - h_away, ctx]
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.win_head = nn.Linear(d_model, 1)
        self.margin_head = nn.Linear(d_model, 1)

    def encode_matchup(
        self,
        home_seq: torch.Tensor,
        home_mask: torch.Tensor,
        away_seq: torch.Tensor,
        away_mask: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        h_home = self.team_encoder(home_seq, home_mask)
        h_away = self.team_encoder(away_seq, away_mask)
        fused = torch.cat([h_home, h_away, h_home - h_away, ctx], dim=-1)
        return self.fusion(fused)  # (B, d_model) -> reusable by Phase 2B Vibe Gate

    def forward(
        self,
        home_seq: torch.Tensor,
        home_mask: torch.Tensor,
        away_seq: torch.Tensor,
        away_mask: torch.Tensor,
        ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_nba = self.encode_matchup(home_seq, home_mask, away_seq, away_mask, ctx)
        win_logit = self.win_head(h_nba).squeeze(-1)      # (B,)
        margin_pred = self.margin_head(h_nba).squeeze(-1) # (B,)
        return win_logit, margin_pred