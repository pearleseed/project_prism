#!/usr/bin/env bash
# scripts/setup_postgres.sh
# Creates PostgreSQL users and databases for the RAG system
# Run as: sudo -u postgres bash scripts/setup_postgres.sh
# Or with env vars: POSTGRES_USER=prism POSTGRES_PASSWORD=secret bash scripts/setup_postgres.sh

set -euo pipefail

DB_USER="${POSTGRES_USER:-prism}"
DB_PASS="${POSTGRES_PASSWORD:-changeme}"
DB_NAME="${POSTGRES_DB:-prismdb}"
OW_DB_NAME="openwebui_db"

echo "Setting up PostgreSQL databases..."
echo "  User:      $DB_USER"
echo "  RAG DB:    $DB_NAME"
echo "  WebUI DB:  $OW_DB_NAME"
echo ""

psql -v ON_ERROR_STOP=1 <<-EOSQL
    -- Create user if not exists
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '$DB_USER') THEN
            CREATE USER $DB_USER WITH PASSWORD '$DB_PASS';
            RAISE NOTICE 'Created user: $DB_USER';
        ELSE
            RAISE NOTICE 'User already exists: $DB_USER';
        END IF;
    END
    \$\$;

    -- Create RAG database if not exists
    SELECT 'CREATE DATABASE $DB_NAME OWNER $DB_USER'
    WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '$DB_NAME')\gexec

    -- Create OpenWebUI database if not exists
    SELECT 'CREATE DATABASE $OW_DB_NAME OWNER $DB_USER'
    WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = '$OW_DB_NAME')\gexec

    -- Grant privileges
    GRANT ALL PRIVILEGES ON DATABASE $DB_NAME TO $DB_USER;
    GRANT ALL PRIVILEGES ON DATABASE $OW_DB_NAME TO $DB_USER;
EOSQL

echo "✓ PostgreSQL setup complete"
echo "  Databases ready: $DB_NAME, $OW_DB_NAME"
echo ""
echo "  Next: run Alembic migrations:"
echo "  source .venv/bin/activate && alembic upgrade head"
