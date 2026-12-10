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

from src.models.nba_dataset import CTX_FEATURES, SEQ_FEATURES, NBAMatchupDataset
from src.models.nba_transformer import NBAMatchupNet

MATCHUPS_PATH = Path("data/silver/nba/all_nba_matchups.parquet")
ALL_TEAMS_PATH = Path("data/silver/nba/all_teams_enriched.parquet")
CKPT_DIR = Path("checkpoints")
REPORTS_DIR = Path("reports")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

VAL_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26", "2026-27"]

CONFIG = {
    "seed": 42,
    "seq_len": 10,
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dropout": 0.2,
    "batch_size": 128,
    "epochs": 40,
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "margin_loss_weight": 0.02,
    "grad_clip": 1.0,
    "patience": 8,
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


def evaluate_predictions(
    y_win: np.ndarray,
    y_prob: np.ndarray,
    y_margin: np.ndarray,
    margin_pred: np.ndarray,
) -> dict[str, float]:
    # Clip probabilities slightly for numerical safety in log_loss
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    y_pred = (p >= 0.5).astype(int)
    return {
        "n_games": int(len(y_win)),
        "accuracy": round(float(accuracy_score(y_win, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_win, p)), 4),
        "log_loss": round(float(log_loss(y_win, p)), 4),
        "brier": round(float(brier_score_loss(y_win, p)), 4),
        "margin_mae": round(float(mean_absolute_error(y_margin, margin_pred)), 3),
    }


def extract_nuggets_slice(
    split_df: pd.DataFrame,
    home_probs: np.ndarray,
    home_margins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert All-NBA home-team predictions into Denver Nuggets win probabilities & margins."""
    den_mask = (
        (split_df["HOME_ABBREVIATION"] == "DEN") | (split_df["AWAY_ABBREVIATION"] == "DEN")
    ).to_numpy()
    den_df = split_df.loc[den_mask]
    den_home_probs = home_probs[den_mask]
    den_home_margins = home_margins[den_mask]

    is_den_home = (den_df["HOME_ABBREVIATION"] == "DEN").to_numpy()
    y_den_win = np.where(
        is_den_home, den_df["HOME_WIN"].to_numpy(), 1.0 - den_df["HOME_WIN"].to_numpy()
    )
    p_den_win = np.where(is_den_home, den_home_probs, 1.0 - den_home_probs)
    y_den_margin = np.where(
        is_den_home, den_df["MARGIN"].to_numpy(), -den_df["MARGIN"].to_numpy()
    )
    pred_den_margin = np.where(is_den_home, den_home_margins, -den_home_margins)
    return y_den_win, p_den_win, y_den_margin, pred_den_margin


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    bce_fn: nn.Module,
    huber_fn: nn.Module,
    margin_weight: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_n = 0

    all_probs, all_margins = [], []
    all_y_win, all_y_margin = [], []

    for batch in loader:
        home_seq = batch["home_seq"].to(device=device, dtype=torch.float32)
        home_mask = batch["home_mask"].to(device=device, dtype=torch.bool)
        away_seq = batch["away_seq"].to(device=device, dtype=torch.float32)
        away_mask = batch["away_mask"].to(device=device, dtype=torch.bool)
        ctx = batch["ctx"].to(device=device, dtype=torch.float32)
        y_win = batch["y_win"].to(device=device, dtype=torch.float32)
        y_margin = batch["y_margin"].to(device=device, dtype=torch.float32)

        win_logit, margin_pred = model(home_seq, home_mask, away_seq, away_mask, ctx)
        loss = bce_fn(win_logit, y_win) + margin_weight * huber_fn(margin_pred, y_margin)

        bs = y_win.size(0)
        total_loss += loss.item() * bs
        total_n += bs

        all_probs.append(torch.sigmoid(win_logit).cpu().numpy())
        all_margins.append(margin_pred.cpu().numpy())
        all_y_win.append(y_win.cpu().numpy())
        all_y_margin.append(y_margin.cpu().numpy())

    return (
        total_loss / max(total_n, 1),
        np.concatenate(all_y_win),
        np.concatenate(all_probs),
        np.concatenate(all_y_margin),
        np.concatenate(all_margins),
    )


def plot_training_curves(history: list[dict]) -> None:
    hist_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Multi-Task Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Multi-Task Loss")
    axes[0].set_title("Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_df["epoch"], hist_df["val_log_loss"], label="Val All-NBA Log-Loss")
    axes[1].plot(hist_df["epoch"], hist_df["val_den_log_loss"], label="Val Nuggets Log-Loss")
    axes[1].set_title("Validation Log-Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Log-Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "pytorch_nba_training_curves.png", dpi=150)
    plt.close(fig)


def train() -> None:
    set_seed(CONFIG["seed"])
    device = get_device()
    print(f"Using device: {device}")

    matchups = pd.read_parquet(MATCHUPS_PATH)
    all_teams = pd.read_parquet(ALL_TEAMS_PATH)

    train_df = matchups[~matchups["SEASON_STR"].isin(VAL_SEASONS + TEST_SEASONS)].reset_index(drop=True)
    val_df = matchups[matchups["SEASON_STR"].isin(VAL_SEASONS)].reset_index(drop=True)
    test_df = matchups[matchups["SEASON_STR"].isin(TEST_SEASONS)].reset_index(drop=True)

    print(
        f"Splits -> Train: {len(train_df):,} "
        f"({train_df['SEASON_STR'].min()} to {train_df['SEASON_STR'].max()}) | "
        f"Val: {len(val_df):,} | Test: {len(test_df):,}"
    )

    train_ds = NBAMatchupDataset(
        train_df, all_teams, seq_len=CONFIG["seq_len"], fit_scalers=True
    )
    val_ds = NBAMatchupDataset(
        val_df,
        all_teams,
        seq_len=CONFIG["seq_len"],
        seq_scaler=train_ds.seq_scaler,
        ctx_scaler=train_ds.ctx_scaler,
        fit_scalers=False,
    )
    test_ds = (
        NBAMatchupDataset(
            test_df,
            all_teams,
            seq_len=CONFIG["seq_len"],
            seq_scaler=train_ds.seq_scaler,
            ctx_scaler=train_ds.ctx_scaler,
            fit_scalers=False,
        )
        if len(test_df) > 0
        else None
    )

    # num_workers=0 avoids macOS/MPS fork overhead on ~24k in-memory rows
    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
    test_loader = (
        DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
        if test_ds is not None
        else None
    )

    model_kwargs = {
        "f_seq": len(SEQ_FEATURES),
        "f_ctx": len(CTX_FEATURES),
        "seq_len": CONFIG["seq_len"],
        "d_model": CONFIG["d_model"],
        "nhead": CONFIG["nhead"],
        "num_layers": CONFIG["num_layers"],
        "dropout": CONFIG["dropout"],
    }
    model = NBAMatchupNet(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"NBAMatchupNet trainable parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"], eta_min=1e-5
    )
    bce_fn = nn.BCEWithLogitsLoss()
    huber_fn = nn.SmoothL1Loss()

    best_val_ll = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict] = []

    ckpt_path = CKPT_DIR / "nba_branch_a_best.pt"
    scalers_path = CKPT_DIR / "nba_branch_a_scalers.joblib"

    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for batch in train_loader:
            home_seq = batch["home_seq"].to(device=device, dtype=torch.float32)
            home_mask = batch["home_mask"].to(device=device, dtype=torch.bool)
            away_seq = batch["away_seq"].to(device=device, dtype=torch.float32)
            away_mask = batch["away_mask"].to(device=device, dtype=torch.bool)
            ctx = batch["ctx"].to(device=device, dtype=torch.float32)
            y_win = batch["y_win"].to(device=device, dtype=torch.float32)
            y_margin = batch["y_margin"].to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            win_logit, margin_pred = model(home_seq, home_mask, away_seq, away_mask, ctx)
            loss = bce_fn(win_logit, y_win) + CONFIG["margin_loss_weight"] * huber_fn(
                margin_pred, y_margin
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CONFIG["grad_clip"])
            optimizer.step()

            bs = y_win.size(0)
            running_loss += loss.item() * bs
            n_seen += bs

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        val_loss, y_val, p_val, y_val_m, pred_val_m = predict_loader(
            model, val_loader, device, bce_fn, huber_fn, CONFIG["margin_loss_weight"]
        )
        val_all_metrics = evaluate_predictions(y_val, p_val, y_val_m, pred_val_m)

        y_den_w, p_den_w, y_den_m, pred_den_m = extract_nuggets_slice(val_df, p_val, pred_val_m)
        val_den_metrics = evaluate_predictions(y_den_w, p_den_w, y_den_m, pred_den_m)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_log_loss": val_all_metrics["log_loss"],
                "val_brier": val_all_metrics["brier"],
                "val_den_log_loss": val_den_metrics["log_loss"],
            }
        )

        cur_ll = val_all_metrics["log_loss"]
        improved = cur_ll < best_val_ll
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"all_ll={cur_ll:.4f} all_brier={val_all_metrics['brier']:.4f} "
            f"all_acc={val_all_metrics['accuracy']:.4f} | "
            f"den_ll={val_den_metrics['log_loss']:.4f} den_acc={val_den_metrics['accuracy']:.4f}{marker}"
        )

        if improved:
            best_val_ll = cur_ll
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "val_log_loss": best_val_ll,
                    "model_kwargs": model_kwargs,
                    "model_state_dict": model.state_dict(),
                    "config": CONFIG,
                },
                ckpt_path,
            )
            joblib.dump(
                {"seq_scaler": train_ds.seq_scaler, "ctx_scaler": train_ds.ctx_scaler},
                scalers_path,
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= CONFIG["patience"]:
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(best epoch {best_epoch}, val_log_loss={best_val_ll:.4f})"
                )
                break

    # Reload best checkpoint for final reporting
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    _, y_val, p_val, y_val_m, pred_val_m = predict_loader(
        model, val_loader, device, bce_fn, huber_fn, CONFIG["margin_loss_weight"]
    )
    y_den_val, p_den_val, y_den_val_m, pred_den_val_m = extract_nuggets_slice(
        val_df, p_val, pred_val_m
    )

    final_metrics = {
        "best_epoch": best_epoch,
        "val_all_nba": evaluate_predictions(y_val, p_val, y_val_m, pred_val_m),
        "val_nuggets": evaluate_predictions(y_den_val, p_den_val, y_den_val_m, pred_den_val_m),
    }

    if test_loader is not None:
        _, y_test, p_test, y_test_m, pred_test_m = predict_loader(
            model, test_loader, device, bce_fn, huber_fn, CONFIG["margin_loss_weight"]
        )
        y_den_test, p_den_test, y_den_test_m, pred_den_test_m = extract_nuggets_slice(
            test_df, p_test, pred_test_m
        )
        final_metrics["test_all_nba"] = evaluate_predictions(y_test, p_test, y_test_m, pred_test_m)
        final_metrics["test_nuggets"] = evaluate_predictions(
            y_den_test, p_den_test, y_den_test_m, pred_den_test_m
        )

    print("\n=== Final Best-Checkpoint Results ===")
    summary_df = pd.DataFrame(
        {k: v for k, v in final_metrics.items() if isinstance(v, dict)}
    ).T
    print(summary_df.to_string())

    plot_training_curves(history)
    with open(REPORTS_DIR / "pytorch_nba_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\nSaved checkpoint -> {ckpt_path}")
    print(f"Saved scalers    -> {scalers_path}")
    print(f"Saved metrics    -> {REPORTS_DIR / 'pytorch_nba_metrics.json'}")
    print(f"Saved curves     -> {REPORTS_DIR / 'pytorch_nba_training_curves.png'}")


if __name__ == "__main__":
    train()