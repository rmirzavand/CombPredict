#!/usr/bin/env bash
# ============================================================
# CombPredict GUI - Network Server Launcher
# Usage:  bash start_server.sh          (local only)
#         bash start_server.sh --tunnel  (public URL via ngrok)
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT=8080
USE_TUNNEL=false
[[ "${1:-}" == "--tunnel" ]] && USE_TUNNEL=true

# Set your free static ngrok domain here (from https://dashboard.ngrok.com/domains)
# Leave empty to use a random URL each time
NGROK_DOMAIN="tattoo-residual-feminism.ngrok-free.dev"

echo ""
echo " ================================================"
echo "  CombPredict GUI - Network Server Launcher"
echo " ================================================"
echo ""

# Kill any process already on port 8080 (works on Windows via netstat)
PIDS=$(netstat -aon 2>/dev/null | awk '/:'"$PORT"' /{print $NF}' | sort -u)
if [ -n "$PIDS" ]; then
    echo "[*] Killing existing process(es) on port $PORT..."
    for pid in $PIDS; do
        powershell -Command "Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue" 2>/dev/null || true
    done
    sleep 1
fi

# Start Flask server in the background
echo "[*] Starting Flask server on port $PORT..."
PORT=$PORT bash "$SCRIPT_DIR/MTLSynergy_GUI/run1.sh" &
FLASK_PID=$!

# Wait for Flask to be ready (up to 20s)
echo "[*] Waiting for server to be ready..."
for i in $(seq 1 20); do
    if netstat -aon 2>/dev/null | grep -q ":$PORT "; then
        break
    fi
    sleep 1
done

echo ""
echo " ------------------------------------------------"
echo "  Local access:  http://localhost:$PORT"
echo " ------------------------------------------------"

# Optionally start ngrok tunnel
if $USE_TUNNEL; then
    CF_BIN="/c/Program Files (x86)/cloudflared/cloudflared.exe"
    if [ -f "$CF_BIN" ]; then
        echo ""
        echo "[*] Starting Cloudflare tunnel (no warning page, no account needed)..."
        echo ""
        "$CF_BIN" tunnel --url http://localhost:$PORT --no-autoupdate 2>&1 | \
            tee /tmp/cf_tunnel.log | \
            grep --line-buffered -E "trycloudflare\.com|ERR|error" | \
            awk '/trycloudflare\.com/{print "\n PUBLIC URL: " $NF "\n"} !/trycloudflare\.com/{print}'
    else
        echo ""
        echo "[!] cloudflared not found. Run: winget install Cloudflare.cloudflared"
    fi
else
    echo ""
    echo "[*] To share with people outside your network, run:"
    echo "      bash start_server.sh --tunnel"
    echo ""
    echo "[*] Server running (Flask PID $FLASK_PID). Press Ctrl+C to stop."
    wait $FLASK_PID
fi
