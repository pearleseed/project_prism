#!/usr/bin/env bash
# scripts/stop.sh — Gracefully stop all RAG System services

PRISM_HOME="${PRISM_HOME:-$(pwd)}"

stop_pid() {
    local name="$1" pidfile="$PRISM_HOME/run/$2.pid" pattern="$3"
    if [ -f "$pidfile" ]; then
        local pid
        pid=$(cat "$pidfile")
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null && echo "  ✓ Stopped $name (PID: $pid)"
        else
            echo "  ─ $name PID file exists but process not running"
        fi
        rm -f "$pidfile"
    else
        # Fallback: find and kill by pattern
        if pkill -f "$pattern" 2>/dev/null; then
            echo "  ✓ Stopped $name (matched pattern)"
        else
            echo "  ─ $name not running"
        fi
    fi
}

echo "Stopping RAG System services..."
stop_pid "OpenWebUI"   "openwebui"  "open-webui serve"
stop_pid "Prism API"   "prism-api"  "uvicorn app.main:app"
stop_pid "Qdrant"      "qdrant"     "qdrant --config-path"
echo "Done."
