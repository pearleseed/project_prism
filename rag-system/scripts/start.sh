#!/usr/bin/env bash
# scripts/start.sh — Start all RAG System services
# Usage:
#   bash scripts/start.sh        # production mode (4 workers)
#   bash scripts/start.sh --dev  # dev mode (1 worker + hot reload)

set -euo pipefail

MODE="${1:-}"
PRISM_HOME="${PRISM_HOME:-$(pwd)}"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# ── Load environment ──────────────────────────────────────────────────────────
if [ -f "$PRISM_HOME/.env" ]; then
    set -o allexport
    # shellcheck disable=SC1090
    source "$PRISM_HOME/.env"
    set +o allexport
else
    echo "ERROR: .env file not found." >&2
    echo "  Copy .env.example to .env and configure it:" >&2
    echo "  cp $PRISM_HOME/.env.example $PRISM_HOME/.env" >&2
    exit 1
fi

# ── Ensure directories exist ──────────────────────────────────────────────────
mkdir -p "$PRISM_HOME/logs" "$PRISM_HOME/run" "$PRISM_HOME/data/qdrant"

# ── Activate venv ─────────────────────────────────────────────────────────────
VENV="$PRISM_HOME/.venv"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "ERROR: Virtual environment not found at $VENV" >&2
    echo "  Run: bash scripts/install.sh" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$VENV/bin/activate"
export PYTHONPATH="$PRISM_HOME"
export SENTENCE_TRANSFORMERS_HOME="$PRISM_HOME/models"

# ── Start Qdrant ──────────────────────────────────────────────────────────────
if pgrep -x qdrant > /dev/null 2>&1; then
    log "Qdrant already running (PID: $(pgrep -x qdrant))"
else
    log "Starting Qdrant..."
    if [[ ! -f "$PRISM_HOME/config/qdrant.yaml" ]]; then
        echo "ERROR: config/qdrant.yaml not found." >&2
        exit 1
    fi
    qdrant --config-path "$PRISM_HOME/config/qdrant.yaml" \
           >> "$PRISM_HOME/logs/qdrant.log" 2>&1 &
    echo $! > "$PRISM_HOME/run/qdrant.pid"
    log "Qdrant started (PID: $(cat "$PRISM_HOME/run/qdrant.pid"))"
fi

# ── Wait for Qdrant health ────────────────────────────────────────────────────
log "Waiting for Qdrant to be healthy..."
QDRANT_READY=0
for i in $(seq 1 20); do
    if curl -sf http://127.0.0.1:6333/healthz > /dev/null 2>&1; then
        log "Qdrant is healthy ✓"
        QDRANT_READY=1
        break
    fi
    printf "."
    sleep 1
done
if [[ "$QDRANT_READY" -eq 0 ]]; then
    echo ""
    log "⚠ Qdrant health check timed out — continuing anyway"
fi

# ── Run Alembic migrations ────────────────────────────────────────────────────
if [[ -f "$PRISM_HOME/alembic.ini" ]]; then
    log "Running database migrations..."
    cd "$PRISM_HOME"
    alembic upgrade head 2>/dev/null && log "Migrations complete ✓" || \
        log "⚠ Migrations failed — check POSTGRES__DSN in .env"
fi

# ── Start Prism API ────────────────────────────────────────────────────────────
if pgrep -f "uvicorn app.main:app" > /dev/null 2>&1; then
    log "Prism API already running"
else
    log "Starting Prism API (mode: ${MODE:-production})..."
    cd "$PRISM_HOME"

    if [ "$MODE" = "--dev" ]; then
        # Dev mode: single worker + hot reload
        uvicorn app.main:app \
            --host 127.0.0.1 --port 8000 \
            --reload --reload-dir app \
            --log-level debug \
            >> "$PRISM_HOME/logs/prism-api.log" 2>&1 &
    else
        uvicorn app.main:app \
            --host 127.0.0.1 --port 8000 \
            --workers "${WORKERS:-4}" \
            --loop uvloop --http httptools \
            --no-access-log \
            >> "$PRISM_HOME/logs/prism-api.log" 2>&1 &
    fi
    echo $! > "$PRISM_HOME/run/prism-api.pid"
    log "Prism API started (PID: $(cat "$PRISM_HOME/run/prism-api.pid"))"
fi

# ── Wait for Prism API health ─────────────────────────────────────────────────
log "Waiting for Prism API to be healthy..."
API_READY=0
for i in $(seq 1 30); do
    if curl -sf http://127.0.0.1:8000/api/v1/health > /dev/null 2>&1; then
        log "Prism API is healthy ✓"
        API_READY=1
        break
    fi
    printf "."
    sleep 1
done
if [[ "$API_READY" -eq 0 ]]; then
    echo ""
    log "⚠ Prism API health check timed out — check logs: bash scripts/logs.sh api"
fi

# ── Start OpenWebUI ───────────────────────────────────────────────────────────
if pgrep -f "open-webui serve" > /dev/null 2>&1; then
    log "OpenWebUI already running"
else
    log "Starting OpenWebUI..."
    OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1" \
    OPENAI_API_KEY="${RAG_SERVICE_KEY:-}" \
    open-webui serve --host 127.0.0.1 --port 3000 \
        >> "$PRISM_HOME/logs/openwebui.log" 2>&1 &
    echo $! > "$PRISM_HOME/run/openwebui.pid"
    log "OpenWebUI started (PID: $(cat "$PRISM_HOME/run/openwebui.pid"))"
fi

echo ""
echo "═══════════════════════════════════════════════"
echo "  ✅  RAG System is running"
echo ""
echo "  Chat UI:     http://localhost"
echo "  API docs:    http://localhost/api/docs"
echo "  API direct:  http://localhost:8000"
echo "  Qdrant UI:   http://localhost:6333/dashboard"
echo ""
echo "  Logs:  bash scripts/logs.sh all"
echo "  Stop:  bash scripts/stop.sh"
echo "  Check: bash scripts/status.sh"
echo "═══════════════════════════════════════════════"
