#!/usr/bin/env bash
# Restore PostgreSQL and Qdrant from a backup directory.

set -euo pipefail

MODE="docker"
BACKUP=""
CONFIRM="false"

POSTGRES_CONTAINER="${POSTGRES_CONTAINER:-postgres}"
POSTGRES_DB="${POSTGRES_DB:-ragdb}"
POSTGRES_USER="${POSTGRES_USER:-raguser}"
POSTGRES_DSN="${POSTGRES__DSN:-}"

QDRANT_URL="${QDRANT_URL:-http://localhost:6333}"
QDRANT_COLLECTION="${QDRANT__COLLECTION_NAME:-rag_chunks}"

usage() {
    cat <<'EOF'
Usage: bash scripts/restore.sh --backup <backup-dir> [--mode docker|bare-metal] --yes

Restores are destructive. Stop API workers and ingestion jobs first.

Environment:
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
        --backup)
            BACKUP="${2:-}"
            shift 2
            ;;
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        --yes)
            CONFIRM="true"
            shift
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

if [[ -z "$BACKUP" || ! -d "$BACKUP" ]]; then
    echo "--backup must point to an existing backup directory." >&2
    usage
    exit 2
fi

if [[ "$CONFIRM" != "true" ]]; then
    echo "Refusing to restore without --yes because this operation is destructive." >&2
    exit 2
fi

if [[ ! -f "$BACKUP/postgres.sql" ]]; then
    echo "Missing PostgreSQL backup: $BACKUP/postgres.sql" >&2
    exit 1
fi

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

restore_postgres() {
    log "Restoring PostgreSQL..."
    if [[ "$MODE" == "docker" ]]; then
        docker compose exec -T "$POSTGRES_CONTAINER" \
            pg_restore --clean --if-exists --no-owner \
                -U "$POSTGRES_USER" -d "$POSTGRES_DB" < "$BACKUP/postgres.sql"
    else
        if [[ -z "$POSTGRES_DSN" ]]; then
            echo "POSTGRES__DSN is required for bare-metal restores." >&2
            exit 1
        fi
        pg_restore --clean --if-exists --no-owner -d "$POSTGRES_DSN" "$BACKUP/postgres.sql"
    fi
}

restore_qdrant() {
    local snapshot="$BACKUP/qdrant_snapshot.snapshot"
    if [[ ! -f "$snapshot" ]]; then
        log "No Qdrant snapshot found; skipping Qdrant restore."
        return
    fi

    log "Uploading Qdrant snapshot..."
    curl -fsS -X POST \
        "$QDRANT_URL/collections/$QDRANT_COLLECTION/snapshots/upload?priority=snapshot" \
        -F "snapshot=@$snapshot" > /dev/null
}

restore_postgres
restore_qdrant

log "Restore complete."
log "Validate: curl http://localhost:8000/api/v1/health"
log "Validate: curl $QDRANT_URL/collections/$QDRANT_COLLECTION"
