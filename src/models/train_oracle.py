import argparse
import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.models.gated_oracle import AblationMode, GatedOracleNet
from src.models.oracle_dataset import (
    OracleNuggetsDataset,
    load_nuggets_multimodal_table,
)

ALL_TEAMS_PATH = Path("data/silver/nba/all_teams_enriched.parquet")
NBA_CKPT_PATH = Path("checkpoints/nba_branch_a_best.pt")
NBA_SCALERS_PATH = Path("checkpoints/nba_branch_a_scalers.joblib")
TAROT_EMB_PATH = Path("data/gold/tarot_card_embeddings.pt")

CKPT_DIR = Path("checkpoints")
REPORTS_DIR = Path("reports")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

VAL_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26", "2026-27"]

CONFIG = {
    "seed": 42,
    "seq_len": 10,
    "batch_size": 64,
    "stage1_epochs": 25,
    "stage1_lr": 1e-3,
    "stage2_epochs": 10,
    "stage2_nba_lr": 1e-4,
    "stage2_witch_lr": 5e-4,
    "weight_decay": 1e-2,
    "margin_loss_weight": 0.02,
    "gate_l1_weight": 0.01,
    "grad_clip": 1.0,
    "patience": 7,
    "dropout": 0.25,
    "gate_bias_init": -2.5,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    float_keys = {"home_seq", "away_seq", "ctx", "celestial_num", "tarot_counts", "y_win", "y_margin"}
    bool_keys = {"home_mask", "away_mask"}
    long_keys = {"moon_zodiac_id", "sun_zodiac_id", "tarot_state_ids"}

    out = {}
    for k, v in batch.items():
        if k in float_keys:
            out[k] = v.to(device=device, dtype=torch.float32)
        elif k in bool_keys:
            out[k] = v.to(device=device, dtype=torch.bool)
        elif k in long_keys:
            out[k] = v.to(device=device, dtype=torch.long)
        else:
            out[k] = v.to(device=device)
    return out


def to_nuggets_perspective(
    split_df: pd.DataFrame,
    home_probs: np.ndarray,
    home_margins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    is_den_home = (split_df["HOME_ABBREVIATION"] == "DEN").to_numpy()
    y_den_win = np.where(
        is_den_home, split_df["HOME_WIN"].to_numpy(), 1.0 - split_df["HOME_WIN"].to_numpy()
    )
    p_den_win = np.where(is_den_home, home_probs, 1.0 - home_probs)
    y_den_margin = np.where(
        is_den_home, split_df["MARGIN"].to_numpy(), -split_df["MARGIN"].to_numpy()
    )
    pred_den_margin = np.where(is_den_home, home_margins, -home_margins)
    return y_den_win, p_den_win, y_den_margin, pred_den_margin


def evaluate_nuggets(
    split_df: pd.DataFrame,
    home_probs: np.ndarray,
    home_margins: np.ndarray,
    gates: np.ndarray,
) -> dict[str, float]:
    y_win, p_win, y_margin, pred_margin = to_nuggets_perspective(
        split_df, home_probs, home_margins
    )
    p = np.clip(p_win, 1e-6, 1.0 - 1e-6)
    y_pred = (p >= 0.5).astype(int)
    return {
        "n_games": int(len(y_win)),
        "accuracy": round(float(accuracy_score(y_win, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_win, p)), 4),
        "log_loss": round(float(log_loss(y_win, p)), 4),
        "brier": round(float(brier_score_loss(y_win, p)), 4),
        "margin_mae": round(float(mean_absolute_error(y_margin, pred_margin)), 3),
        "mean_vibe_gate": round(float(np.mean(gates)), 4),
    }


@torch.no_grad()
def predict_loader(
    model: GatedOracleNet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, margins, gates = [], [], []
    for raw_batch in loader:
        b = move_batch(raw_batch, device)
        out = model(
            home_seq=b["home_seq"],
            home_mask=b["home_mask"],
            away_seq=b["away_seq"],
            away_mask=b["away_mask"],
            ctx=b["ctx"],
            celestial_num=b["celestial_num"],
            moon_zodiac_id=b["moon_zodiac_id"],
            sun_zodiac_id=b["sun_zodiac_id"],
            tarot_state_ids=b["tarot_state_ids"],
            tarot_counts=b["tarot_counts"],
        )
        probs.append(torch.sigmoid(out["win_logit"]).cpu().numpy())
        margins.append(out["margin_pred"].cpu().numpy())
        gates.append(out["vibe_gate"].cpu().numpy())

    return np.concatenate(probs), np.concatenate(margins), np.concatenate(gates)


def run_epoch(
    model: GatedOracleNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    mode: AblationMode,
    bce_fn: nn.Module,
    huber_fn: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    n_seen = 0

    for raw_batch in loader:
        b = move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)

        out = model(
            home_seq=b["home_seq"],
            home_mask=b["home_mask"],
            away_seq=b["away_seq"],
            away_mask=b["away_mask"],
            ctx=b["ctx"],
            celestial_num=b["celestial_num"],
            moon_zodiac_id=b["moon_zodiac_id"],
            sun_zodiac_id=b["sun_zodiac_id"],
            tarot_state_ids=b["tarot_state_ids"],
            tarot_counts=b["tarot_counts"],
        )
        loss = bce_fn(out["win_logit"], b["y_win"]) + CONFIG["margin_loss_weight"] * huber_fn(
            out["margin_pred"], b["y_margin"]
        )
        if mode == "gated":
            loss = loss + CONFIG["gate_l1_weight"] * out["vibe_gate"].mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=CONFIG["grad_clip"]
        )
        optimizer.step()

        bs = b["y_win"].size(0)
        total_loss += loss.item() * bs
        n_seen += bs

    return total_loss / max(n_seen, 1)


def train_single_mode(
    mode: AblationMode,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader | None,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: torch.device,
    unfreeze_stage2: bool = False,
) -> tuple[dict, np.ndarray]:
    set_seed(CONFIG["seed"])
    print(f"\n================ Training Mode: {mode.upper()} ================")

    model = GatedOracleNet.from_pretrained(
        nba_ckpt_path=NBA_CKPT_PATH,
        tarot_emb_path=TAROT_EMB_PATH,
        map_location="cpu",
        dropout=CONFIG["dropout"],
        gate_bias_init=CONFIG["gate_bias_init"],
        freeze_branch_a=True,
        mode=mode,
    ).to(device)

    bce_fn = nn.BCEWithLogitsLoss()
    huber_fn = nn.SmoothL1Loss()

    ckpt_path = CKPT_DIR / f"oracle_{mode}_best.pt"

    # Evaluate Epoch 0 baseline before any gradient steps (important for warm-started modes)
    p0, m0, g0 = predict_loader(model, val_loader, device)
    e0_metrics = evaluate_nuggets(val_df, p0, m0, g0)
    best_val_ll = e0_metrics["log_loss"]
    best_epoch = 0
    print(
        f"Epoch 00 (init) | val_ll={e0_metrics['log_loss']:.4f} "
        f"val_brier={e0_metrics['brier']:.4f} val_acc={e0_metrics['accuracy']:.4f} "
        f"gate={e0_metrics['mean_vibe_gate']:.3f}"
    )

    torch.save(
        {"mode": mode, "epoch": 0, "val_log_loss": best_val_ll, "model_state_dict": model.state_dict()},
        ckpt_path,
    )

    # --- Stage 1: Frozen Branch A ---
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=CONFIG["stage1_lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["stage1_epochs"], eta_min=1e-5
    )

    no_improve = 0
    for epoch in range(1, CONFIG["stage1_epochs"] + 1):
        tr_loss = run_epoch(model, train_loader, optimizer, device, mode, bce_fn, huber_fn)
        scheduler.step()

        p_val, m_val, g_val = predict_loader(model, val_loader, device)
        val_m = evaluate_nuggets(val_df, p_val, m_val, g_val)

        improved = val_m["log_loss"] < best_val_ll
        marker = " *" if improved else ""
        print(
            f"S1 Epoch {epoch:02d}/{CONFIG['stage1_epochs']} | train_loss={tr_loss:.4f} | "
            f"val_ll={val_m['log_loss']:.4f} val_brier={val_m['brier']:.4f} "
            f"val_acc={val_m['accuracy']:.4f} gate={val_m['mean_vibe_gate']:.3f}{marker}"
        )

        if improved:
            best_val_ll = val_m["log_loss"]
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "mode": mode,
                    "epoch": epoch,
                    "val_log_loss": best_val_ll,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= CONFIG["patience"]:
                print(f"Stage 1 early stop at epoch {epoch} (best epoch {best_epoch})")
                break

    # --- Optional Stage 2: Low-LR Joint Fine-Tuning ---
    if unfreeze_stage2 and mode in ("gated", "unchecked", "rationalist"):
        print(f"--- Stage 2: Unfreezing Branch A for {mode.upper()} ---")
        best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["model_state_dict"])
        model.set_branch_a_trainable(True)

        nba_params = [p for p in model.nba_net.parameters() if p.requires_grad]
        nba_ids = {id(p) for p in nba_params}
        other_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in nba_ids
        ]

        opt2 = torch.optim.AdamW(
            [
                {"params": nba_params, "lr": CONFIG["stage2_nba_lr"]},
                {"params": other_params, "lr": CONFIG["stage2_witch_lr"]},
            ],
            weight_decay=CONFIG["weight_decay"],
        )
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt2, T_max=CONFIG["stage2_epochs"], eta_min=1e-5
        )

        no_improve = 0
        for s2_ep in range(1, CONFIG["stage2_epochs"] + 1):
            tr_loss = run_epoch(model, train_loader, opt2, device, mode, bce_fn, huber_fn)
            sched2.step()

            p_val, m_val, g_val = predict_loader(model, val_loader, device)
            val_m = evaluate_nuggets(val_df, p_val, m_val, g_val)

            improved = val_m["log_loss"] < best_val_ll
            marker = " *" if improved else ""
            print(
                f"S2 Epoch {s2_ep:02d}/{CONFIG['stage2_epochs']} | train_loss={tr_loss:.4f} | "
                f"val_ll={val_m['log_loss']:.4f} val_brier={val_m['brier']:.4f} "
                f"val_acc={val_m['accuracy']:.4f} gate={val_m['mean_vibe_gate']:.3f}{marker}"
            )
            if improved:
                best_val_ll = val_m["log_loss"]
                best_epoch = CONFIG["stage1_epochs"] + s2_ep
                no_improve = 0
                torch.save(
                    {
                        "mode": mode,
                        "epoch": best_epoch,
                        "val_log_loss": best_val_ll,
                        "model_state_dict": model.state_dict(),
                    },
                    ckpt_path,
                )
            else:
                no_improve += 1
                if no_improve >= 5:
                    break

    # Final evaluation on best checkpoint
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    p_val, m_val, g_val = predict_loader(model, val_loader, device)
    result = {
        "best_epoch": int(best_ckpt["epoch"]),
        "checkpoint": str(ckpt_path),
        "val_nuggets": evaluate_nuggets(val_df, p_val, m_val, g_val),
    }

    if test_loader is not None and len(test_df) > 0:
        p_test, m_test, g_test = predict_loader(model, test_loader, device)
        result["test_nuggets"] = evaluate_nuggets(test_df, p_test, m_test, g_test)

    return result, g_val


def plot_vibe_gate_distribution(gates: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(gates, bins=20, color="#0E2240", edgecolor="#FEC524", alpha=0.9)
    ax.axvline(np.mean(gates), color="#FEC524", linestyle="--", linewidth=2, label=f"Mean = {np.mean(gates):.3f}")
    ax.set_title("Gated Oracle: Validation Vibe Gate Distribution (2024-25)")
    ax.set_xlabel("Vibe Gate Weight g (0 = Pure NBA, 1 = Full Witchy Residual)")
    ax.set_ylabel("Nuggets Games")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "vibe_gate_distribution.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gated Oracle & 4-Way Ablation Study")
    parser.add_argument(
        "--mode",
        choices=["all", "gated", "rationalist", "mystic", "unchecked"],
        default="all",
        help="Run a single ablation arm or all 4 arms.",
    )
    parser.add_argument(
        "--unfreeze-stage2",
        action="store_true",
        help="Run optional Stage 2 low-LR joint fine-tuning after Stage 1.",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    nuggets_df = load_nuggets_multimodal_table()
    all_teams_df = pd.read_parquet(ALL_TEAMS_PATH)
    nba_scalers = joblib.load(NBA_SCALERS_PATH)

    train_df = nuggets_df[~nuggets_df["SEASON_STR"].isin(VAL_SEASONS + TEST_SEASONS)].reset_index(drop=True)
    val_df = nuggets_df[nuggets_df["SEASON_STR"].isin(VAL_SEASONS)].reset_index(drop=True)
    test_df = nuggets_df[nuggets_df["SEASON_STR"].isin(TEST_SEASONS)].reset_index(drop=True)

    print(
        f"Nuggets Multimodal Splits -> Train: {len(train_df):,} "
        f"({train_df['SEASON_STR'].min()} to {train_df['SEASON_STR'].max()}) | "
        f"Val: {len(val_df):,} | Test: {len(test_df):,}"
    )

    train_ds = OracleNuggetsDataset(
        nuggets_df=train_df,
        all_teams_df=all_teams_df,
        seq_scaler=nba_scalers["seq_scaler"],
        ctx_scaler=nba_scalers["ctx_scaler"],
        seq_len=CONFIG["seq_len"],
        fit_witchy_scalers=True,
    )
    val_ds = OracleNuggetsDataset(
        nuggets_df=val_df,
        all_teams_df=all_teams_df,
        seq_scaler=nba_scalers["seq_scaler"],
        ctx_scaler=nba_scalers["ctx_scaler"],
        seq_len=CONFIG["seq_len"],
        celestial_scaler=train_ds.celestial_scaler,
        tarot_count_scaler=train_ds.tarot_count_scaler,
        fit_witchy_scalers=False,
    )
    test_ds = (
        OracleNuggetsDataset(
            nuggets_df=test_df,
            all_teams_df=all_teams_df,
            seq_scaler=nba_scalers["seq_scaler"],
            ctx_scaler=nba_scalers["ctx_scaler"],
            seq_len=CONFIG["seq_len"],
            celestial_scaler=train_ds.celestial_scaler,
            tarot_count_scaler=train_ds.tarot_count_scaler,
            fit_witchy_scalers=False,
        )
        if len(test_df) > 0
        else None
    )

    # Persist witchy scalers for live game-day inference
    witchy_scalers_path = CKPT_DIR / "oracle_witchy_scalers.joblib"
    joblib.dump(
        {
            "celestial_scaler": train_ds.celestial_scaler,
            "tarot_count_scaler": train_ds.tarot_count_scaler,
        },
        witchy_scalers_path,
    )

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
    test_loader = (
        DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
        if test_ds is not None
        else None
    )

    modes: list[AblationMode] = (
        ["rationalist", "mystic", "unchecked", "gated"] if args.mode == "all" else [args.mode]
    )

    ablation_results: dict[str, dict] = {}
    for m in modes:
        res, val_gates = train_single_mode(
            mode=m,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            val_df=val_df,
            test_df=test_df,
            device=device,
            unfreeze_stage2=args.unfreeze_stage2,
        )
        ablation_results[m] = res
        if m == "gated":
            plot_vibe_gate_distribution(val_gates)

    print("\n=== Validation Ablation Summary (2024-25 Nuggets) ===")
    val_tbl = pd.DataFrame({k: v["val_nuggets"] for k, v in ablation_results.items()}).T
    print(val_tbl.to_string())

    if "test_nuggets" in next(iter(ablation_results.values())):
        print("\n=== Test Ablation Summary (2025-26 & 2026-27 Nuggets) ===")
        test_tbl = pd.DataFrame({k: v["test_nuggets"] for k, v in ablation_results.items()}).T
        print(test_tbl.to_string())

    with open(REPORTS_DIR / "ablation_metrics.json", "w") as f:
        json.dump(ablation_results, f, indent=2)

    print(f"\nSaved witchy scalers -> {witchy_scalers_path}")
    print(f"Saved ablation log   -> {REPORTS_DIR / 'ablation_metrics.json'}")


if __name__ == "__main__":
    main()