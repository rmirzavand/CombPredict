# kill $(lsof -ti:8080)
# PORT=8080 bash run1.sh

#!/usr/bin/env bash
# ============================================================
# MTLSynergy GUI - Launch Script
# ============================================================
#
# This folder MUST live inside MTLSynergy-main/ so that its
# parent directory contains Models.py, config.yaml, etc.
#
# Usage (from anywhere):
#   bash /full/path/to/MTLSynergy-main/MTLSynergy_GUI/run.sh
#   bash run.sh --setup      # install flask dependencies
#   bash run.sh --dev        # debug mode
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MTLSYNERGY_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BACKEND="$SCRIPT_DIR/backend/app.py"
PORT="${PORT:-5000}"

R='\033[0;31m'; G='\033[0;32m'; C='\033[0;36m'; Y='\033[1;33m'; N='\033[0m'

echo ""
echo -e "${C}╔══════════════════════════════════════════════╗${N}"
echo -e "${C}║       MTLSynergy GUI Application              ║${N}"
echo -e "${C}║   Drug Combination Synergy Prediction         ║${N}"
echo -e "${C}╚══════════════════════════════════════════════╝${N}"
echo ""
echo -e "${C}GUI folder :  ${N}$SCRIPT_DIR"
echo -e "${C}Project root: ${N}$MTLSYNERGY_ROOT"
echo ""

# --- Python ---
# On Windows the "python3" command may be a Microsoft Store stub that hangs.
# Use a 3-second timeout when probing each candidate.
PYTHON=""
# Use gtimeout (Homebrew coreutils) or timeout if available; fall back to no timeout on macOS.
_timeout_cmd=""
if command -v timeout &>/dev/null; then
    _timeout_cmd="timeout 3"
elif command -v gtimeout &>/dev/null; then
    _timeout_cmd="gtimeout 3"
fi
for _candidate in python3 python; do
    if command -v "$_candidate" &>/dev/null; then
        _ver=$($_timeout_cmd "$_candidate" --version 2>&1) || continue
        if echo "$_ver" | grep -qE "^Python [0-9]"; then
            PYTHON="$_candidate"
            break
        fi
    fi
done
if [ -z "$PYTHON" ]; then
    echo -e "${R}Python not found or not working. Make sure Python 3 is installed and on PATH.${N}"
    exit 1
fi
echo -e "${G}Python: $($PYTHON --version)${N}"

# --- Validate placement ---
if [ ! -f "$MTLSYNERGY_ROOT/Models.py" ]; then
    echo ""
    echo -e "${R}ERROR: Models.py not found in ${MTLSYNERGY_ROOT}${N}"
    echo -e "${R}This folder must be INSIDE MTLSynergy-main/:${N}"
    echo -e "${R}  MTLSynergy-main/              <-- project root${N}"
    echo -e "${R}    Models.py${N}"
    echo -e "${R}    config.yaml${N}"
    echo -e "${R}    MTLSynergy_GUI/   (or _GUI_0)${N}"
    echo -e "${R}      run.sh          <-- you are here${N}"
    echo ""
    exit 1
fi
echo -e "${G}Found Models.py OK${N}"

if [ -f "$MTLSYNERGY_ROOT/config.yaml" ]; then
    echo -e "${G}Found config.yaml OK${N}"
else
    echo -e "${Y}Warning: config.yaml not found (predictions need model weights)${N}"
fi

[ -f "$BACKEND" ] || { echo -e "${R}backend/app.py missing${N}"; exit 1; }
[ -f "$SCRIPT_DIR/frontend/index.html" ] || { echo -e "${R}frontend/index.html missing${N}"; exit 1; }
echo -e "${G}Found backend and frontend OK${N}"
echo ""

# --- Commands ---
case "${1:-}" in
    --setup)
        echo -e "${Y}Installing dependencies...${N}"
        $PYTHON -m pip install flask flask-cors pyyaml
        echo -e "${G}Done. Now run: bash $0${N}"
        ;;
    --dev|--debug)
        echo -e "${Y}DEBUG mode${N}"
        echo -e "${C}Open: http://localhost:${PORT}${N}"
        echo ""
        cd "$MTLSYNERGY_ROOT"
        PYTHONPATH="$MTLSYNERGY_ROOT:$PYTHONPATH" \
            $PYTHON "$BACKEND" --port "$PORT" --host 0.0.0.0 --debug
        ;;
    *)
        echo -e "${G}Starting server...${N}"
        echo -e "${C}Open: http://localhost:${PORT}${N}"
        echo ""
        cd "$MTLSYNERGY_ROOT"
        PYTHONPATH="$MTLSYNERGY_ROOT:$PYTHONPATH" \
            $PYTHON "$BACKEND" --port "$PORT" --host 0.0.0.0
        ;;
esac
