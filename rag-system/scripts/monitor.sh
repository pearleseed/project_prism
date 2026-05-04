#!/usr/bin/env bash
# scripts/monitor.sh
# Simple health monitor — restarts failed services automatically
# Designed to run as a cron job every 2 minutes.
#
# Setup (crontab -e):
#   */2 * * * * /opt/prism/scripts/monitor.sh >> /opt/prism/logs/monitor.log 2>&1
#
# Or using PRISM_HOME:
#   */2 * * * * PRISM_HOME=/path/to/prism /path/to/prism/scripts/monitor.sh >> /path/to/prism/logs/monitor.log 2>&1

PRISM_HOME="${PRISM_HOME:-/opt/prism}"
# shellcheck disable=SC1090
source "$PRISM_HOME/.env" 2>/dev/null || true

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

restart_if_down() {
    local name="$1"
    local check_url="$2"
    local start_cmd="$3"

    if ! curl -sf "$check_url" > /dev/null 2>&1; then
        log "WARNING: $name is DOWN — restarting..."
        eval "$start_cmd"
        sleep 5
        if curl -sf "$check_url" > /dev/null 2>&1; then
            log "OK: $name restarted successfully"
        else
            log "ERROR: $name failed to restart — manual intervention needed"
            log "  Health URL: $check_url"
        fi
    fi
}

# ── Check and restart Qdrant ──────────────────────────────────────────────────
restart_if_down "Qdrant" \
    "http://127.0.0.1:6333/healthz" \
    "mkdir -p $PRISM_HOME/data/qdrant && \
     qdrant --config-path $PRISM_HOME/config/qdrant.yaml \
     >> $PRISM_HOME/logs/qdrant.log 2>&1 &"

# ── Check and restart Prism API ───────────────────────────────────────────────
restart_if_down "Prism API" \
    "http://127.0.0.1:8000/api/v1/health" \
    "cd $PRISM_HOME && \
     source $PRISM_HOME/.venv/bin/activate && \
     PYTHONPATH=$PRISM_HOME \
     SENTENCE_TRANSFORMERS_HOME=$PRISM_HOME/models \
     uvicorn app.main:app \
         --host 127.0.0.1 --port 8000 \
         --workers 4 --loop uvloop \
     >> $PRISM_HOME/logs/prism-api.log 2>&1 &"

# ── Check and restart OpenWebUI ───────────────────────────────────────────────
restart_if_down "OpenWebUI" \
    "http://127.0.0.1:3000/health" \
    "OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
     open-webui serve --host 127.0.0.1 --port 3000 \
     >> $PRISM_HOME/logs/openwebui.log 2>&1 &"
