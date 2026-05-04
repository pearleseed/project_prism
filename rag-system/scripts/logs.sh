#!/usr/bin/env bash
# scripts/logs.sh — Tail logs for a specific service or all services
# Usage:
#   bash scripts/logs.sh api          # Prism API logs
#   bash scripts/logs.sh qdrant       # Qdrant logs
#   bash scripts/logs.sh openwebui    # OpenWebUI logs
#   bash scripts/logs.sh all          # All logs interleaved
#   bash scripts/logs.sh monitor      # Monitor/cron logs

PRISM_HOME="${PRISM_HOME:-$(pwd)}"
LOGS="$PRISM_HOME/logs"
SERVICE="${1:-all}"

# Ensure logs directory exists
mkdir -p "$LOGS"

# Create empty log files if they don't exist (avoids tail errors)
touch "$LOGS/prism-api.log" "$LOGS/qdrant.log" "$LOGS/openwebui.log" \
      "$LOGS/monitor.log" 2>/dev/null || true

case "$SERVICE" in
    api)       tail -f "$LOGS/prism-api.log" ;;
    qdrant)    tail -f "$LOGS/qdrant.log" ;;
    openwebui) tail -f "$LOGS/openwebui.log" ;;
    monitor)   tail -f "$LOGS/monitor.log" ;;
    all)
        tail -f \
            "$LOGS/prism-api.log" \
            "$LOGS/qdrant.log" \
            "$LOGS/openwebui.log"
        ;;
    *)
        echo "Usage: $0 [api|qdrant|openwebui|monitor|all]"
        exit 1
        ;;
esac
