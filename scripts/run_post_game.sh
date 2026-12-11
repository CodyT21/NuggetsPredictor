#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${ORACLE_PYTHON:-$HOME/miniconda3/envs/nuggets_predictor/bin/python}"

if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

cd "$PROJECT_DIR"

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Running post-game accuracy grading..."
"$PYTHON_BIN" -m src.inference.grade_predictions
"$PYTHON_BIN" -m src.inference.accuracy_report
echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Post-game accuracy update complete."