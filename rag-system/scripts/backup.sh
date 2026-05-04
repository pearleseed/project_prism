#!/usr/bin/env bash
# Create matched PostgreSQL and Qdrant backups for Prism RAG.

set -euo pipefail

MODE="docker"
BACKUP_ROOT="${BACKUP_DIR:-backups}"
TIMESTAMP="$(date -u '+%Y%m%dT%H%M%SZ')"
DEST="$BACKUP_ROOT/$TIMESTAMP"

POSTGRES_CONTAINER="${POSTGRES_CONTAINER:-postgres}"
POSTGRES_DB="${POSTGRES_DB:-ragdb}"
POSTGRES_USER="${POSTGRES_USER:-raguser}"
POSTGRES_DSN="${POSTGRES__DSN:-}"

QDRANT_URL="${QDRANT_URL:-http://localhost:6333}"
QDRANT_COLLECTION="${QDRANT__COLLECTION_NAME:-rag_chunks}"

usage() {
    cat <<'EOF'
Usage: bash scripts/backup.sh [--mode docker|bare-metal]

Environment:
  BACKUP_DIR                 Destination root directory (default: backups)
  POSTGRES_CONTAINER         Docker Compose PostgreSQL service (default: postgres)
  POSTGRES_DB                PostgreSQL database name (default: ragdb)
  POSTGRES_USER              PostgreSQL user (default: raguser)
  POSTGRES__DSN              Bare-metal PostgreSQL DSN
  QDRANT_URL                 Qdrant HTTP URL (default: http://localhost:6333)
  QDRANT__COLLECTION_NAME    Qdrant collection (default: rag_chunks)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 2
            ;;
    esac
done

if [[ "$MODE" != "docker" && "$MODE" != "bare-metal" ]]; then
    echo "Invalid mode: $MODE" >&2
    usage
    exit 2
fi

mkdir -p "$DEST"

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

write_manifest() {
    {
        echo "created_at=$TIMESTAMP"
        echo "mode=$MODE"
        echo "postgres_db=$POSTGRES_DB"
        echo "qdrant_url=$QDRANT_URL"
        echo "qdrant_collection=$QDRANT_COLLECTION"
    } > "$DEST/manifest.txt"
}

backup_postgres() {
    log "Backing up PostgreSQL..."
    if [[ "$MODE" == "docker" ]]; then
        docker compose exec -T "$POSTGRES_CONTAINER" \
            pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc > "$DEST/postgres.sql"
    else
        if [[ -z "$POSTGRES_DSN" ]]; then
            echo "POSTGRES__DSN is required for bare-metal backups." >&2
            exit 1
        fi
        pg_dump "$POSTGRES_DSN" -Fc -f "$DEST/postgres.sql"
    fi
}

latest_snapshot_name() {
    python - "$1" <<'PY'
import json
import sys

payload = json.loads(sys.argv[1])
name = payload.get("result", {}).get("name")
if not name:
    raise SystemExit(1)
print(name)
PY
}

backup_qdrant() {
    log "Creating Qdrant snapshot..."
    local response snapshot_name snapshot_url

    if ! response="$(curl -fsS -X POST \
        "$QDRANT_URL/collections/$QDRANT_COLLECTION/snapshots")"; then
        log "Qdrant snapshot creation failed; continuing with PostgreSQL backup only."
        return
    fi

    if ! snapshot_name="$(latest_snapshot_name "$response")"; then
        log "Could not read Qdrant snapshot name from response; continuing."
        return
    fi

    snapshot_url="$QDRANT_URL/collections/$QDRANT_COLLECTION/snapshots/$snapshot_name"
    curl -fsS "$snapshot_url" -o "$DEST/qdrant_snapshot.snapshot"
}

write_manifest
backup_postgres
backup_qdrant

log "Backup complete: $DEST"
