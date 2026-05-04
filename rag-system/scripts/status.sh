#!/usr/bin/env bash
# scripts/status.sh — Show health status of all RAG System services

check() {
    local name="$1" url="$2"
    if curl -sf "$url" > /dev/null 2>&1; then
        echo "  ✅  $name  UP"
    else
        echo "  ❌  $name  DOWN"
    fi
}

echo ""
echo "RAG System — Service Status"
echo "───────────────────────────────────────"
check "Qdrant        " "http://127.0.0.1:6333/healthz"
check "Prism API     " "http://127.0.0.1:8000/api/v1/health"
check "OpenWebUI     " "http://127.0.0.1:3000/health"
check "Nginx         " "http://127.0.0.1/api/v1/health"
echo ""

# Show process list
echo "Running processes:"
pgrep -af "qdrant|uvicorn|open-webui|nginx|postgres|redis" 2>/dev/null | \
    grep -v grep | \
    awk '{printf "  PID %-8s  %s\n", $1, substr($0, index($0,$2), 80)}' || \
    echo "  (none found)"
echo ""
