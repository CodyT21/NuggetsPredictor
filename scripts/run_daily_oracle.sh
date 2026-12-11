#!/usr/bin/env bash
set -euo pipefail

# --- Configuration ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
OLLAMA_BIN="/Applications/Ollama.app/Contents/Resources/ollama"
OLLAMA_HOST="http://localhost:11434"
OLLAMA_MODEL="llama3.2"

# Update this array to match your NBA data refresh module(s)
NBA_REFRESH_MODULES=(
  "src.features.nba_silver"
)

SKIP_REFRESH=false
FORCE_NARRATE=false
for arg in "$@"; do
  case "$arg" in
    --skip-refresh) SKIP_REFRESH=true ;;
    --force)        FORCE_NARRATE=true ;;
    *)
      echo "Unknown flag: $arg (supported: --skip-refresh, --force)"
      exit 1
      ;;
  esac
done

cd "$PROJECT_DIR"

RUN_DATE="$(date +%Y-%m-%d)"
LOG_DIR="$PROJECT_DIR/logs"
READINGS_DIR="$PROJECT_DIR/reports/readings"
PRED_JSON="$PROJECT_DIR/reports/next_game_prediction.json"
LATEST_MD="$PROJECT_DIR/reports/next_game_reading.md"
LOG_FILE="$LOG_DIR/daily_oracle_${RUN_DATE}.log"

mkdir -p "$LOG_DIR" "$READINGS_DIR"

# Mirror stdout/stderr to the daily log file
exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Starting Nuggets Gated Oracle Daily Run"
echo "============================================================"

# 1. Ensure Ollama server is running
if ! curl -sf "$OLLAMA_HOST" >/dev/null 2>&1; then
  echo "[1/4] Ollama not running. Launching Ollama.app..."
  open -g /Applications/Ollama.app || ("$OLLAMA_BIN" serve >/dev/null 2>&1 &)
  for i in $(seq 1 15); do
    if curl -sf "$OLLAMA_HOST" >/dev/null 2>&1; then
      echo "      Ollama is up after ${i}s."
      break
    fi
    sleep 1
  done
  if ! curl -sf "$OLLAMA_HOST" >/dev/null 2>&1; then
    echo "ERROR: Ollama failed to start on $OLLAMA_HOST."
    exit 1
  fi
else
  echo "[1/4] Ollama already running on $OLLAMA_HOST."
fi

# Ensure requested model is available locally
if ! "$OLLAMA_BIN" list | awk '{print $1}' | grep -q "^${OLLAMA_MODEL}"; then
  echo "      Pulling missing Ollama model: $OLLAMA_MODEL..."
  "$OLLAMA_BIN" pull "$OLLAMA_MODEL"
fi

# 2. Refresh NBA Silver data
if [ "$SKIP_REFRESH" = false ]; then
  echo "[2/4] Refreshing NBA data..."
  for mod in "${NBA_REFRESH_MODULES[@]}"; do
    echo "      Running: $PYTHON_BIN -m $mod"
    "$PYTHON_BIN" -m "$mod"
  done
else
  echo "[2/4] Skipping NBA data refresh (--skip-refresh)."
fi

# 3. Run Gated Oracle live prediction
echo "[3/4] Generating next-game prediction -> $PRED_JSON"
"$PYTHON_BIN" -m src.inference.predict_next_game --json-out "$PRED_JSON"

# Extract game metadata for per-game caching & notification
META="$("$PYTHON_BIN" -c "
import json
with open('$PRED_JSON') as f:
    d = json.load(f)
m, p = d['matchup'], d['prediction']
print(f\"{m['game_id']}|{m['game_date_mt']}|{m['matchup_label']}|{p['pick']}|{p['den_win_prob_gated']*100:.1f}%|{p['vibe_gate_weight']*100:.1f}%\")
")"
IFS='|' read -r GAME_ID GAME_DATE MATCHUP_LABEL PICK WIN_PROB VIBE_GATE <<< "$META"

CACHED_MD="$READINGS_DIR/${GAME_DATE}_${GAME_ID}.md"

# 4. Generate (or reuse cached) LLM Oracle reading
if [ -f "$CACHED_MD" ] && [ "$FORCE_NARRATE" = false ]; then
  echo "[4/4] Cached reading already exists for $GAME_ID ($CACHED_MD). Skipping Ollama."
  cp "$CACHED_MD" "$LATEST_MD"
else
  echo "[4/4] Generating Oracle reading with Ollama ($OLLAMA_MODEL)..."
  "$PYTHON_BIN" -m src.inference.oracle_narrator \
    --backend ollama \
    --model "$OLLAMA_MODEL" \
    --input "$PRED_JSON" \
    --output "$CACHED_MD"
  cp "$CACHED_MD" "$LATEST_MD"
fi

# Optional macOS desktop notification
if command -v osascript >/dev/null 2>&1; then
  osascript -e "display notification \"Pick: ${PICK} (${WIN_PROB}) | Vibe Gate: ${VIBE_GATE}\" with title \"Nuggets Oracle: ${MATCHUP_LABEL}\"" || true
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Daily run complete -> $LATEST_MD"

# Archive pre-game prediction locally (never overwrites an existing snapshot)
PRED_ARCHIVE_DIR="$PROJECT_DIR/reports/predictions"
mkdir -p "$PRED_ARCHIVE_DIR"
if [ ! -f "$PRED_ARCHIVE_DIR/${GAME_ID}.json" ]; then
  cp "$PRED_JSON" "$PRED_ARCHIVE_DIR/${GAME_ID}.json"
  echo "      Archived pre-game snapshot -> $PRED_ARCHIVE_DIR/${GAME_ID}.json"
fi