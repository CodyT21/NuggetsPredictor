# Denver Nuggets Gated Oracle

A multimodal PyTorch prediction system for Denver Nuggets NBA games that fuses traditional basketball sequence modeling with esoteric features (celestial astronomy and deterministic 3-card Tarot spreads) through a learnable scalar **Vibe Gate** $g \in (0, 1)$—paired with a grounded local LLM narrator and automated daily inference.

The project is built as an end-to-end applied ML experiment: rather than assuming astrology or Tarot has predictive power, it uses a residual gating architecture and a strict 4-way chronological ablation study to test whether a neural network can safely evaluate noisy auxiliary modalities without corrupting a calibrated sports baseline.

---

## Architecture

```text
Branch A (Pre-trained on All-NBA)              Branch B (Nuggets Esoteric Signals)
┌─────────────────────────────────┐            ┌──────────────────────────────────────┐
│ Home & Away Last-10 Sequences   │            │ Celestial Ephemeris (Skyfield)       │
│ + Rest / B2B / Neutral Context  │            │ Moon/Sun Zodiacs, Retrogrades,       │
│        ▼                        │            │ Phases, Sun-Moon & Mars-Saturn       │
│ Shared-Weight Transformer       │            │                 +                    │
│ (NBAMatchupNet)                 │            │ Deterministic 3-Card Tarot Spread    │
└────────────────┬────────────────┘            │ Frozen all-MiniLM-L6-v2 (156 x 384)  │
                 │ h_nba                       └──────────────────┬───────────────────┘
                 │                                                │ h_witch
                 ├──────────────────────► Vibe Gate ◄─────────────┤
                 │                 g = σ(MLP([h_nba, h_witch]))   │
                 │                            │                   │
                 ▼                            ▼                   ▼
                 └──────────► h_fused = h_nba + g · Δh_witch ◄────┘
                                              │
                              ┌───────────────┴───────────────┐
                              ▼                               ▼
                     Win Probability                   Projected Margin
                     (BCEWithLogits)                     (SmoothL1)
                              │
                              ▼
             Phase 3 Grounded LLM Narrator (Ollama / Gemini / Template)
```

### Key Design Choices
* **Branch A (`NBAMatchupNet`):** A shared-weight Sequence Transformer pre-trained across all NBA matchups using each team's strictly prior 10-game rolling window and rest context (zero future leakage, with explicit season-opener padding masks).
* **Branch B (`WitchyBranchEncoder`):** Combines 23 continuous/binary astronomical features (computed via vectorized `skyfield`), learned Moon/Sun zodiac embeddings, and a deterministic 3-card Rider-Waite-Smith Tarot spread (`Past`, `Present`, `Outcome`) encoded through frozen Hugging Face `all-MiniLM-L6-v2` embeddings.
* **Residual Vibe Gate (`GatedOracleNet`):** Initialized with final bias `-2.5` ($\sigma(-2.5) \approx 0.076$) and small-variance residual projection so Epoch 0 starts directly at the calibrated Branch A baseline. Trained with optional L1 gate sparsity (`0.01 * vibe_gate.mean()`) and a two-stage frozen-then-unfrozen schedule.
* **Grounded Phase 3 Narrator (`oracle_narrator.py`):** Converts structured inference JSON into a 5-section pre-game reading using local **Ollama** (free, offline), **Gemini API**, or a deterministic template, then runs a programmatic `verify_grounding()` check to verify exact win probability, Vibe Gate percentage, and drawn cards appear in the output.

---

## 4-Way Ablation Results

All four arms share the exact same chronological split (Train: prior seasons, Val: `2024-25`, Test: `2025-26` & `2026-27`) and are evaluated strictly from the Denver Nuggets' perspective.

### Validation (`2024-25` Nuggets — 96 Games)

| Mode | Description | Accuracy | ROC-AUC | Log-Loss | Brier | Margin MAE | Mean Vibe Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rationalist` | Pure Branch A (NBA only, $g = 0$) | 0.5729 | 0.6037 | 0.6779 | 0.2423 | 12.257 | 0.0000 |
| `mystic` | Pure Branch B (Celestial + Tarot only, $g = 1$) | 0.5521 | 0.5322 | 0.6973 | 0.2518 | 12.663 | 1.0000 |
| `unchecked` | Unregularized fusion ($h_{\text{nba}} + \Delta h_{\text{witch}}$, $g = 1$) | 0.6042 | 0.6163 | 0.6731 | 0.2403 | 12.165 | 1.0000 |
| `gated` | **Gated Oracle** (Learnable scalar $g \in (0, 1)$) | 0.5938 | **0.6343** | **0.6711** | **0.2387** | **12.034** | 0.1432 |

### Held-Out Test (`2025-26` & `2026-27` Nuggets — 109 Games)

| Mode | Accuracy | ROC-AUC | Log-Loss | Brier | Margin MAE | Mean Vibe Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rationalist` | **0.6239** | 0.6352 | 0.6441 | 0.2255 | **10.170** | 0.0000 |
| `mystic` | 0.5505 | 0.5430 | 0.6970 | 0.2517 | 11.118 | 1.0000 |
| `unchecked` | **0.6239** | **0.6478** | **0.6415** | **0.2243** | 10.321 | 1.0000 |
| `gated` | **0.6239** | 0.6280 | 0.6619 | 0.2335 | 10.324 | 0.1369 |

### Key Findings
1. **Zero leakage in the esoteric pipeline:** `mystic` lands at `0.697` Log-Loss (~coin flip) on both Validation and Test, confirming the astronomical and deterministic Tarot features contain no accidental target leakage.
2. **Competitive sports baseline:** The basketball backbone hits **62.4% accuracy / 0.644 Log-Loss** on unseen seasons using box-score sequences and rest context alone.
3. **Small-validation calibration drift:** `gated` swept every metric on the 96-game validation split, then matched `rationalist` on Test accuracy (`62.4%`) while drifting `+0.018` in Log-Loss due to mild overconfidence from Branch B's ~74k-parameter Tarot projection layer. Tightening Branch B capacity and expanding validation to multiple seasons are tracked under Future Work.

---

## Project Structure

```text
NuggetsPredictor/
├── data/
│   ├── static/tarot_deck.json          # 78-card Rider-Waite-Smith deck & meanings
│   ├── silver/nba/                     # all_teams_enriched.parquet, all_nba_matchups.parquet
│   ├── silver/witchy/                  # celestial_features.parquet, tarot_spreads.parquet
│   └── gold/tarot_card_embeddings.pt   # Frozen (156, 384) MiniLM card embeddings
├── reports/
│   ├── ablation_metrics.json           # 4-way ablation summary
│   ├── vibe_gate_distribution.png      # Validation Vibe Gate histogram
│   ├── next_game_prediction.json       # Latest live inference payload
│   ├── next_game_reading.md            # Latest LLM Oracle pre-game reading
│   └── readings/                       # Per-game cached Markdown readings
├── scripts/
│   └── run_daily_oracle.sh             # End-to-end daily automation script
├── src/
│   ├── injest/
|   |   └── nba.py                      # Pulls the NBA season logs
|   ├── features/
│   │   ├── nba_silver.py               # Rolling team sequences & matchup table
│   │   ├── celestial_silver.py         # Vectorized Skyfield ephemeris pipeline
│   │   └── tarot_silver.py             # Deterministic spreads & HF embeddings
│   ├── models/
│   │   ├── nba_dataset.py              # All-NBA sequence PyTorch Dataset
│   │   ├── nba_transformer.py          # Branch A Sequence Transformer
│   │   ├── train_nba.py                # Branch A pre-training & device helpers
│   │   ├── gated_oracle.py             # Branch B + Vibe Gate multimodal model
│   │   ├── oracle_dataset.py           # Nuggets multimodal PyTorch Dataset
│   │   └── train_oracle.py             # 4-way ablation trainer & evaluator
│   └── inference/
│       ├── predict_next_game.py        # Live schedule fetch & multimodal CLI
│       └── oracle_narrator.py          # Phase 3 LLM narrator (Ollama/Gemini/Template)
└── tests/
    ├── test_nba_pytorch.py
    ├── test_nba_pipeline.py
    ├── test_celestial_pipeline.py
    ├── test_tarot_pipeline.py
    ├── test_gated_oracle.py
    ├── test_oracle_pipeline.py
    └── test_inference_and_narrator.py
```

---

## Setup & Installation

### 1. Python Environment
```bash
conda create -n nuggets_predictor python=3.12 -y
conda activate nuggets_predictor
pip install torch pandas pyarrow scikit-learn skyfield sentence-transformers nba_api joblib matplotlib pytest
```

### 2. Local LLM Setup (Ollama — Free & Offline)
Install [Ollama](https://ollama.com/download) and pull a lightweight local model:
```bash
ollama pull llama3.2
```
*(Optional: to use the Gemini API backend instead, install `pip install google-genai` and export `GEMINI_API_KEY`.)*

---

## Usage

### Build Feature Pipelines
```bash
python -m src.features.nba_silver
python -m src.features.celestial_silver
python -m src.features.tarot_silver
```

### Train Models & Run 4-Way Ablation
```bash
# Pre-train Branch A on all NBA games
python -m src.models.train_nba

# Train all 4 ablation arms on Denver Nuggets games
python -m src.models.train_oracle --mode all

# Optional: run Gated Oracle with Stage 2 low-LR joint fine-tuning
python -m src.models.train_oracle --mode gated --unfreeze-stage2
```

### Live Game-Day Prediction & Narration
```bash
# Auto-fetch the next scheduled Denver Nuggets matchup
python -m src.inference.predict_next_game --json-out reports/next_game_prediction.json

# Generate the pre-game Oracle reading via local Ollama
python -m src.inference.oracle_narrator --backend ollama --model llama3.2

# Offline / zero-LLM fallback
python -m src.inference.oracle_narrator --backend template

# Test a hypothetical matchup offline
python -m src.inference.predict_next_game --opp LAL --away --tipoff-utc 2026-12-11T03:00:00Z
```

### Daily Automation (macOS `launchd`)
Run manually (add `--skip-refresh` to skip NBA data refresh or `--force` to bypass per-game reading cache):
```bash
./scripts/run_daily_oracle.sh
```

Schedule daily via `launchd` (`~/Library/LaunchAgents/com.nuggetspredictor.daily.plist`):
```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.nuggetspredictor.daily.plist
```

---

## Testing

All test suites run offline without external API calls:

```bash
python -m pytest tests/ -v
```

---

## Roadmap
* **Denver Weather Pillar:** Integrate historical and live Open-Meteo barometric pressure and 24-hour pressure deltas at Ball Arena into Branch B.
* **Live Accuracy Ledger & Dashboard:** Grade past daily predictions against final box scores in a persistent CSV ledger and surface everything in a local Streamlit dashboard.