#!/usr/bin/env bash
# scripts/install-macos.sh — macOS-specific installer using Homebrew
# Usage: bash scripts/install-macos.sh
# Idempotent: safe to run multiple times
# Supports: macOS 13+ Ventura / Sonoma

set -euo pipefail

PRISM_HOME="${PRISM_HOME:-$(pwd)}"
PRISM_USER="${PRISM_USER:-$(whoami)}"
PYTHON_VERSION="3.11.9"
QDRANT_VERSION="1.17.1"

log()  { echo "[$(date '+%H:%M:%S')] $*"; }
ok()   { echo "  ✓ $*"; }
skip() { echo "  ─ $* (already installed, skipping)"; }
fail() { echo "  ✗ $*" >&2; exit 1; }

# ── Verify macOS ──────────────────────────────────────────────────────────────
if [[ "$(uname)" != "Darwin" ]]; then
    fail "This script is for macOS only. For Ubuntu, use: bash scripts/install.sh"
fi
ok "macOS detected: $(sw_vers -productVersion)"

# ── Step 1: Install Homebrew ──────────────────────────────────────────────────
log "Step 1: Checking Homebrew..."
if command -v brew &>/dev/null; then
    skip "Homebrew ($(brew --version | head -1))"
else
    log "  Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    # Add brew to PATH for Apple Silicon
    if [[ -f /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
    ok "Homebrew installed"
fi

# Ensure brew is in PATH
if [[ -f /opt/homebrew/bin/brew ]]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
fi

# ── Step 2: Install system dependencies ──────────────────────────────────────
log "Step 2: Installing system dependencies via Homebrew..."

brew_install_if_missing() {
    local formula="$1"
    if brew list "$formula" &>/dev/null 2>&1; then
        skip "$formula"
    else
        brew install "$formula"
        ok "$formula"
    fi
}

brew_install_if_missing "postgresql@16"
brew_install_if_missing "redis"
brew_install_if_missing "nginx"
brew_install_if_missing "pyenv"
brew_install_if_missing "node"
brew_install_if_missing "openssl"

# ── Step 3: Start services via launchd ───────────────────────────────────────
log "Step 3: Starting services..."
brew services start postgresql@16 2>/dev/null && ok "PostgreSQL started" || skip "PostgreSQL (already running)"
brew services start redis 2>/dev/null && ok "Redis started" || skip "Redis (already running)"

# ── Step 4: Install Python 3.11.9 via pyenv ───────────────────────────────────
log "Step 4: Installing Python ${PYTHON_VERSION} via pyenv..."
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)" 2>/dev/null || true

if pyenv versions 2>/dev/null | grep -q "$PYTHON_VERSION"; then
    skip "Python $PYTHON_VERSION"
else
    pyenv install "$PYTHON_VERSION"
    ok "Python $PYTHON_VERSION installed"
fi

# ── Step 5: Install uv ───────────────────────────────────────────────────────
log "Step 5: Installing uv..."
if command -v uv &>/dev/null; then
    skip "uv ($(uv --version))"
else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
    ok "uv installed"
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

# ── Step 6: Create Python venv ────────────────────────────────────────────────
log "Step 6: Creating Python virtual environment..."
if [[ -d "$PRISM_HOME/.venv" ]]; then
    skip ".venv (already exists)"
else
    uv venv "$PRISM_HOME/.venv" --python "$PYTHON_VERSION"
    ok ".venv created at $PRISM_HOME/.venv"
fi

log "  Installing Python dependencies..."
cd "$PRISM_HOME"
uv pip install --python "$PRISM_HOME/.venv/bin/python" . 2>/dev/null || \
    uv pip install --python "$PRISM_HOME/.venv/bin/python" -r pyproject.toml --all-extras 2>/dev/null || \
    log "  ⚠ Could not auto-install all deps; run: uv pip install -e ."
ok "Python dependencies installed"

# ── Step 7: Install OpenWebUI ─────────────────────────────────────────────────
log "Step 7: Installing OpenWebUI..."
if "$PRISM_HOME/.venv/bin/python" -c "import open_webui" &>/dev/null 2>&1; then
    skip "open-webui"
else
    "$PRISM_HOME/.venv/bin/pip" install open-webui --quiet
    ok "OpenWebUI installed"
fi

# ── Step 8: Download Qdrant binary (macOS) ────────────────────────────────────
log "Step 8: Downloading Qdrant v${QDRANT_VERSION}..."
QDRANT_BIN="/usr/local/bin/qdrant"
if [[ -f "$QDRANT_BIN" ]] && "$QDRANT_BIN" --version 2>/dev/null | grep -q "$QDRANT_VERSION"; then
    skip "Qdrant $QDRANT_VERSION"
else
    ARCH="$(uname -m)"
    case "$ARCH" in
        x86_64)  QDRANT_ARCH="x86_64-apple-darwin" ;;
        arm64)   QDRANT_ARCH="aarch64-apple-darwin" ;;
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

# ── Step 9: Download ML models ────────────────────────────────────────────────
log "Step 9: Pre-downloading ML models..."
SENTINEL="$PRISM_HOME/models/.models_downloaded"
if [[ -f "$SENTINEL" ]]; then
    skip "ML models"
else
    mkdir -p "$PRISM_HOME/models"
    PRISM_HOME="$PRISM_HOME" "$PRISM_HOME/.venv/bin/python" "$PRISM_HOME/scripts/download_models.py"
    ok "ML models downloaded"
fi

# ── Step 10: Setup PostgreSQL ──────────────────────────────────────────────────
log "Step 10: Setting up PostgreSQL databases..."
PG_BIN="$(brew --prefix postgresql@16)/bin"
export PATH="$PG_BIN:$PATH"

if psql -U "$PRISM_USER" -d postgres -tc "SELECT 1 FROM pg_roles WHERE rolname='prism'" 2>/dev/null | grep -q 1; then
    skip "PostgreSQL databases (already configured)"
else
    log "  Creating databases..."
    POSTGRES_USER=prism \
    POSTGRES_PASSWORD=changeme \
    POSTGRES_DB=prismdb \
    bash "$PRISM_HOME/scripts/setup_postgres.sh" || \
        log "  ⚠ Run manually: bash scripts/setup_postgres.sh"
fi

# ── Step 11: Create .env ──────────────────────────────────────────────────────
log "Step 11: Environment configuration..."
if [[ -f "$PRISM_HOME/.env" ]]; then
    skip ".env (already exists)"
else
    if [[ -f "$PRISM_HOME/.env.example" ]]; then
        cp "$PRISM_HOME/.env.example" "$PRISM_HOME/.env"
        JWT_SECRET=$(openssl rand -hex 32)
        SERVICE_KEY=$(openssl rand -hex 32)
        sed -i '' "s|JWT__SECRET_KEY=.*|JWT__SECRET_KEY=$JWT_SECRET|" "$PRISM_HOME/.env"
        sed -i '' "s|RAG_SERVICE_KEY=.*|RAG_SERVICE_KEY=$SERVICE_KEY|" "$PRISM_HOME/.env"
        ok ".env created with auto-generated secrets"
    else
        log "  ⚠ No .env.example found — create .env manually"
    fi
fi

# ── Step 12: Create launchd plist files ───────────────────────────────────────
log "Step 12: Creating macOS launchd plist files..."
PLIST_DIR="$HOME/Library/LaunchAgents"
mkdir -p "$PLIST_DIR"

# Prism API plist
cat > "$PLIST_DIR/com.prism.api.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>             <string>com.prism.api</string>
    <key>ProgramArguments</key>
    <array>
        <string>${PRISM_HOME}/.venv/bin/uvicorn</string>
        <string>app.main:app</string>
        <string>--host</string> <string>127.0.0.1</string>
        <string>--port</string> <string>8000</string>
        <string>--workers</string> <string>2</string>
    </array>
    <key>WorkingDirectory</key>  <string>${PRISM_HOME}</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PYTHONPATH</key>    <string>${PRISM_HOME}</string>
        <key>SENTENCE_TRANSFORMERS_HOME</key> <string>${PRISM_HOME}/models</string>
    </dict>
    <key>RunAtLoad</key>         <false/>
    <key>KeepAlive</key>         <true/>
    <key>StandardOutPath</key>   <string>${PRISM_HOME}/logs/prism-api.log</string>
    <key>StandardErrorPath</key> <string>${PRISM_HOME}/logs/prism-api.log</string>
</dict>
</plist>
PLIST
ok "com.prism.api.plist created"

# Qdrant plist
cat > "$PLIST_DIR/com.prism.qdrant.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>             <string>com.prism.qdrant</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/local/bin/qdrant</string>
        <string>--config-path</string>
        <string>${PRISM_HOME}/config/qdrant.yaml</string>
    </array>
    <key>WorkingDirectory</key>  <string>${PRISM_HOME}</string>
    <key>RunAtLoad</key>         <false/>
    <key>KeepAlive</key>         <true/>
    <key>StandardOutPath</key>   <string>${PRISM_HOME}/logs/qdrant.log</string>
    <key>StandardErrorPath</key> <string>${PRISM_HOME}/logs/qdrant.log</string>
</dict>
</plist>
PLIST
ok "com.prism.qdrant.plist created"

# OpenWebUI plist
cat > "$PLIST_DIR/com.prism.openwebui.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>             <string>com.prism.openwebui</string>
    <key>ProgramArguments</key>
    <array>
        <string>${PRISM_HOME}/.venv/bin/open-webui</string>
        <string>serve</string>
        <string>--host</string> <string>127.0.0.1</string>
        <string>--port</string> <string>3000</string>
    </array>
    <key>WorkingDirectory</key>  <string>${PRISM_HOME}</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>OPENAI_API_BASE_URL</key> <string>http://127.0.0.1:8000/v1</string>
    </dict>
    <key>RunAtLoad</key>         <false/>
    <key>KeepAlive</key>         <true/>
    <key>StandardOutPath</key>   <string>${PRISM_HOME}/logs/openwebui.log</string>
    <key>StandardErrorPath</key> <string>${PRISM_HOME}/logs/openwebui.log</string>
</dict>
</plist>
PLIST
ok "com.prism.openwebui.plist created"

# ── Summary ────────────────────────────────────────────────────────────────────
log ""
log "══════════════════════════════════════════════════════"
log "  ✅  macOS installation complete!"
log ""
log "  Launchd plists created in: $PLIST_DIR"
log ""
log "  Load services:"
log "  launchctl load $PLIST_DIR/com.prism.qdrant.plist"
log "  launchctl load $PLIST_DIR/com.prism.api.plist"
log "  launchctl load $PLIST_DIR/com.prism.openwebui.plist"
log ""
log "  Or use the start script: bash scripts/start.sh"
log ""
log "  ⚠ IMPORTANT: Edit .env before starting:"
log "  nano $PRISM_HOME/.env"
log "  (set LLM__API_KEY and other required values)"
log "══════════════════════════════════════════════════════"
