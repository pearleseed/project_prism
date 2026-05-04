#!/usr/bin/env bash
# scripts/install.sh
# Installs ALL dependencies for the RAG system on Ubuntu 22.04/24.04
# Usage: bash scripts/install.sh
# Idempotent: safe to run multiple times

set -euo pipefail

PRISM_HOME="${PRISM_HOME:-$(pwd)}"
PRISM_USER="${PRISM_USER:-$(whoami)}"
PYTHON_VERSION="3.11.9"
QDRANT_VERSION="1.17.1"
NODE_VERSION="20"

log()  { echo "[$(date '+%H:%M:%S')] $*"; }
ok()   { echo "  ✓ $*"; }
skip() { echo "  ─ $* (already installed, skipping)"; }
fail() { echo "  ✗ $*" >&2; exit 1; }

# ── Step 1: Detect OS ─────────────────────────────────────────────────────────
log "Step 1: Detecting OS..."
OS=""
if [[ -f /etc/os-release ]]; then
    . /etc/os-release
    case "$ID-$VERSION_ID" in
        ubuntu-22.04) OS="ubuntu-22.04" ;;
        ubuntu-24.04) OS="ubuntu-24.04" ;;
        *) fail "Unsupported OS: $ID $VERSION_ID. See docs/prism_prompt_phase6_no_docker.md for supported platforms." ;;
    esac
elif [[ "$(uname)" == "Darwin" ]]; then
    OS="macos"
    fail "macOS detected. Please run: bash scripts/install-macos.sh instead."
else
    fail "Unsupported OS. Supported: Ubuntu 22.04, Ubuntu 24.04, macOS 13+. See docs for details."
fi
ok "OS: $OS"

# ── Step 2: Install system packages ──────────────────────────────────────────
log "Step 2: Installing system packages..."
sudo apt-get update -qq

install_if_missing() {
    local pkg="$1"
    if dpkg -s "$pkg" &>/dev/null; then
        skip "$pkg"
    else
        sudo apt-get install -y "$pkg"
        ok "$pkg"
    fi
}

for pkg in build-essential curl git libssl-dev libffi-dev \
            postgresql-16 postgresql-client-16 \
            redis-server nginx; do
    install_if_missing "$pkg"
done

# ── Step 3: Install pyenv + Python 3.11.9 ────────────────────────────────────
log "Step 3: Installing pyenv + Python ${PYTHON_VERSION}..."
if command -v pyenv &>/dev/null; then
    skip "pyenv"
else
    curl -fsSL https://pyenv.run | bash
    export PYENV_ROOT="$HOME/.pyenv"
    export PATH="$PYENV_ROOT/bin:$PATH"
    eval "$(pyenv init -)"
    ok "pyenv installed"
fi

# Ensure pyenv is in PATH for this session
export PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)" 2>/dev/null || true

if pyenv versions | grep -q "$PYTHON_VERSION"; then
    skip "Python $PYTHON_VERSION"
else
    pyenv install "$PYTHON_VERSION"
    ok "Python $PYTHON_VERSION installed"
fi

# ── Step 4: Install uv ────────────────────────────────────────────────────────
log "Step 4: Installing uv..."
if command -v uv &>/dev/null; then
    skip "uv ($(uv --version))"
else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
    ok "uv installed"
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

# ── Step 5: Create Python venv ────────────────────────────────────────────────
log "Step 5: Creating Python virtual environment..."
if [[ -d "$PRISM_HOME/.venv" ]]; then
    skip ".venv (already exists)"
else
    uv venv "$PRISM_HOME/.venv" --python "$PYTHON_VERSION"
    ok ".venv created at $PRISM_HOME/.venv"
fi

log "  Installing Python dependencies..."
cd "$PRISM_HOME"
uv pip install --python "$PRISM_HOME/.venv/bin/python" \
    -r pyproject.toml --all-extras 2>/dev/null || \
uv pip install --python "$PRISM_HOME/.venv/bin/python" \
    -e ".[dev]" 2>/dev/null || \
uv pip install --python "$PRISM_HOME/.venv/bin/python" .
ok "Python dependencies installed"

# ── Step 6: Download Qdrant binary ────────────────────────────────────────────
log "Step 6: Downloading Qdrant v${QDRANT_VERSION}..."
QDRANT_BIN="/usr/local/bin/qdrant"
if [[ -f "$QDRANT_BIN" ]] && "$QDRANT_BIN" --version 2>/dev/null | grep -q "$QDRANT_VERSION"; then
    skip "Qdrant $QDRANT_VERSION"
else
    ARCH="$(uname -m)"
    case "$ARCH" in
        x86_64)  QDRANT_ARCH="x86_64-unknown-linux-musl" ;;
        aarch64) QDRANT_ARCH="aarch64-unknown-linux-musl" ;;
        *) fail "Unsupported architecture: $ARCH" ;;
    esac
    QDRANT_URL="https://github.com/qdrant/qdrant/releases/download/v${QDRANT_VERSION}/qdrant-${QDRANT_ARCH}.tar.gz"
    TMP_DIR=$(mktemp -d)
    curl -fsSL "$QDRANT_URL" -o "$TMP_DIR/qdrant.tar.gz"
    tar -xzf "$TMP_DIR/qdrant.tar.gz" -C "$TMP_DIR"
    sudo mv "$TMP_DIR/qdrant" "$QDRANT_BIN"
    sudo chmod +x "$QDRANT_BIN"
    rm -rf "$TMP_DIR"
    ok "Qdrant $QDRANT_VERSION installed at $QDRANT_BIN"
fi

# ── Step 7: Download ML models ────────────────────────────────────────────────
log "Step 7: Pre-downloading ML models..."
SENTINEL="$PRISM_HOME/models/.models_downloaded"
if [[ -f "$SENTINEL" ]]; then
    skip "ML models (already downloaded — delete $SENTINEL to re-download)"
else
    mkdir -p "$PRISM_HOME/models"
    PRISM_HOME="$PRISM_HOME" "$PRISM_HOME/.venv/bin/python" "$PRISM_HOME/scripts/download_models.py"
    ok "ML models downloaded"
fi

# ── Step 8: Install OpenWebUI ─────────────────────────────────────────────────
log "Step 8: Installing OpenWebUI..."
if "$PRISM_HOME/.venv/bin/python" -c "import open_webui" &>/dev/null 2>&1; then
    skip "open-webui (already installed)"
else
    "$PRISM_HOME/.venv/bin/pip" install open-webui --quiet
    ok "OpenWebUI installed"
fi

# ── Step 9: Setup PostgreSQL ──────────────────────────────────────────────────
log "Step 9: Setting up PostgreSQL..."
sudo systemctl start postgresql 2>/dev/null || sudo service postgresql start 2>/dev/null || true
sleep 2

if sudo -u postgres psql -tc "SELECT 1 FROM pg_roles WHERE rolname='prism'" | grep -q 1 2>/dev/null; then
    skip "PostgreSQL database (already configured)"
else
    log "  Running PostgreSQL setup..."
    sudo -u postgres bash "$PRISM_HOME/scripts/setup_postgres.sh"
    ok "PostgreSQL databases created"
fi

log "  Running Alembic migrations..."
source "$PRISM_HOME/.venv/bin/activate"
cd "$PRISM_HOME"
if [[ -f "alembic.ini" ]]; then
    PYTHONPATH="$PRISM_HOME" alembic upgrade head 2>/dev/null && ok "Alembic migrations applied" || \
        log "  ⚠ Alembic migration skipped (check .env POSTGRES__DSN)"
fi

# ── Step 10: Setup Redis ──────────────────────────────────────────────────────
log "Step 10: Checking Redis..."
sudo systemctl enable redis-server 2>/dev/null || true
sudo systemctl start redis-server 2>/dev/null || sudo service redis-server start 2>/dev/null || true
if redis-cli ping &>/dev/null; then
    ok "Redis is running"
else
    log "  ⚠ Redis may not be running — start manually: sudo service redis-server start"
fi

# ── Step 11: Setup Nginx ──────────────────────────────────────────────────────
log "Step 11: Configuring Nginx..."
NGINX_CONF_SRC="$PRISM_HOME/nginx/nginx-baremetal.conf"
NGINX_SITES_AVAIL="/etc/nginx/sites-available/prism"
NGINX_SITES_ENABLED="/etc/nginx/sites-enabled/prism"

if [[ -f "$NGINX_CONF_SRC" ]]; then
    sudo cp "$NGINX_CONF_SRC" "$NGINX_SITES_AVAIL"
    sudo ln -sf "$NGINX_SITES_AVAIL" "$NGINX_SITES_ENABLED" 2>/dev/null || true
    # Remove default site if it exists
    sudo rm -f /etc/nginx/sites-enabled/default 2>/dev/null || true
    sudo nginx -t && sudo systemctl reload nginx 2>/dev/null && ok "Nginx configured" || \
        log "  ⚠ Nginx config test failed — check $NGINX_CONF_SRC"
else
    log "  ⚠ Nginx config not found at $NGINX_CONF_SRC — skipping"
fi

# ── Step 12: Install systemd services ─────────────────────────────────────────
log "Step 12: Installing systemd service units..."
SYSTEMD_SRC="$PRISM_HOME/systemd"
if [[ -d "$SYSTEMD_SRC" ]]; then
    for svc_file in "$SYSTEMD_SRC"/*.service; do
        svc_name=$(basename "$svc_file")
        # Replace %i placeholder with actual user
        sudo sed "s|%i|$PRISM_USER|g; s|/opt/prism|$PRISM_HOME|g" \
            "$svc_file" > "/tmp/$svc_name"
        sudo mv "/tmp/$svc_name" "/etc/systemd/system/$svc_name"
        ok "Installed systemd unit: $svc_name"
    done
    sudo systemctl daemon-reload
    sudo systemctl enable prism-api qdrant prism-openwebui 2>/dev/null || true
    ok "Systemd units enabled (not yet started)"
else
    log "  ⚠ systemd/ directory not found — skipping service installation"
fi

# ── Step 13: Create .env from .env.example ────────────────────────────────────
log "Step 13: Environment configuration..."
if [[ -f "$PRISM_HOME/.env" ]]; then
    skip ".env (already exists)"
else
    if [[ -f "$PRISM_HOME/.env.example" ]]; then
        cp "$PRISM_HOME/.env.example" "$PRISM_HOME/.env"
        # Auto-generate secrets
        JWT_SECRET=$(openssl rand -hex 32)
        SERVICE_KEY=$(openssl rand -hex 32)
        sed -i "s|JWT__SECRET_KEY=.*|JWT__SECRET_KEY=$JWT_SECRET|" "$PRISM_HOME/.env"
        sed -i "s|RAG_SERVICE_KEY=.*|RAG_SERVICE_KEY=$SERVICE_KEY|" "$PRISM_HOME/.env"
        ok ".env created with auto-generated secrets"
        log "  ⚠ IMPORTANT: Edit .env and set LLM__API_KEY, POSTGRES__DSN, and other required values"
    else
        log "  ⚠ No .env.example found — create .env manually"
    fi
fi

# ── Step 14: Print success summary ────────────────────────────────────────────
log ""
log "══════════════════════════════════════════════════════"
log "  ✅  Installation complete!"
log ""
log "  Installed versions:"
ok "Python:     $("$PRISM_HOME/.venv/bin/python" --version)"
ok "uv:         $(uv --version 2>/dev/null || echo 'n/a')"
ok "Qdrant:     $("$QDRANT_BIN" --version 2>/dev/null || echo 'check manually')"
ok "PostgreSQL: $(psql --version 2>/dev/null || echo 'check manually')"
ok "Redis:      $(redis-cli --version 2>/dev/null || echo 'check manually')"
ok "Nginx:      $(nginx -v 2>&1 | head -1 || echo 'check manually')"
log ""
log "  Next steps:"
log "  1. Edit .env: nano $PRISM_HOME/.env"
log "  2. Start all services: bash $PRISM_HOME/scripts/start.sh"
log "  3. Open:  http://localhost"
log "══════════════════════════════════════════════════════"
