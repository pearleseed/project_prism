# 🌟 RAG System (Retrieval-Augmented Generation)

![Python](https://img.shields.io/badge/python-3.11-blue?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/api-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/status-production--ready-brightgreen?style=for-the-badge)

> **Production-ready Retrieval-Augmented Generation backend with FastAPI, Qdrant, PostgreSQL, Redis, and OpenWebUI integration.**

The system provides a multi-tenant RAG API, a document ingestion pipeline, hybrid retrieval, reranking, OpenAI-compatible chat completions, and deployment paths for both Docker Compose and bare-metal hosts.

---

## 📑 Table Of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture & Workflows](#-architecture--workflows)
  - [System Workflows](#system-workflows)
- [Repository Layout](#-repository-layout)
- [Detailed Deployment Guide](#-detailed-deployment-guide)
  - [Prerequisites](#1-prerequisites)
  - [Method A: Docker Compose (Recommended)](#method-a-docker-compose-recommended)
  - [Method B: Bare-Metal Deployment](#method-b-bare-metal-deployment)
  - [Post-Deployment: Tenant & User Setup](#post-deployment-tenant--user-setup)
- [Authentication](#-authentication)
- [Usage Examples](#-usage-examples)
- [OpenAI-Compatible Adapter](#-openai-compatible-adapter)
- [OpenWebUI Integration](#-openwebui-integration)
- [API Reference](#-api-reference)
- [Configuration](#-configuration)
- [Development & Testing](#-development--testing)
  - [Database Migrations](#database-migrations)
- [Operations & Maintenance](#-operations--maintenance)
- [Security](#-security)
- [Troubleshooting](#-troubleshooting)
- [Project Info](#-project-info)

---

## 🚀 Overview

RAG System is an application backend for private knowledge retrieval and LLM grounding. It accepts documents, chunks and embeds them, stores vectors and metadata, retrieves relevant context at query time, reranks candidates, and sends grounded prompts to an OpenAI-compatible LLM provider.

**Typical use cases include:**
- Internal documentation assistants.
- Multi-tenant knowledge bases.
- OpenWebUI-backed chat over private documents.
- Service-key access for OpenAI SDK-compatible clients.
- API-first RAG backends for product integrations.

---

## ✨ Features

- 🏢 **Multi-tenant Architecture**: Strict isolation for query, ingestion, retrieval filtering, and metadata access.
- 🔐 **Role-Based Access Control (RBAC)**: Supports `admin`, `editor`, and `viewer` roles for ingestion and deletion control.
- 🔑 **Authentication**: JWT authentication for native API routes and Service-key authentication for OpenWebUI and OpenAI-compatible clients.
- 🔍 **Advanced Retrieval**:
  - Dense vector retrieval with Qdrant.
  - Sparse retrieval support.
  - Hybrid retrieval modes with Reciprocal Rank Fusion (RRF).
- 🧠 **Reranking**: Cross-encoder models for high-accuracy candidate re-ordering.
- 📄 **Flexible Document Processing**: Multiple chunking strategies including `docling_native`, `semantic`, and `fixed_token`.
- ⚡ **High Performance & Caching**: Redis-backed query and embedding cache.
- 🗄️ **Relational Storage**: PostgreSQL for metadata, auth records, query logs, and conversations.
- 🔌 **Standardized API**: OpenAI-compatible `/v1/models` and `/v1/chat/completions` endpoints.
- 🌐 **UI Integration**: Out-of-the-box OpenWebUI deployment and provider wiring.
- 📊 **Observability**: Prometheus `/metrics` endpoint for HTTP and application metrics.
- 🚦 **Traffic Management**: Redis-backed per-tenant rate limiting for production traffic.
- 🛠️ **Deployment Paths**:
  - Docker Compose production and development stacks.
  - Bare-metal scripts for Ubuntu, macOS, and WSL2 Ubuntu workflows.
  - PostgreSQL and Qdrant backup/restore scripts and runbook.
- 💻 **Developer Experience**:
  - Generated OpenAPI and API reference artifacts in `docs/`.
  - CI workflows for tests, linting, type checks, OpenAPI drift, and container builds.
  - Alembic database migrations.
  - Unit and integration test coverage.

---

## 🏗 Architecture & Workflows

### System Architecture

```text
Client (JWT or Service Key)
        |
        v
+------------------------------+
| FastAPI API                  |
| /api/v1/* and /v1/*          |
+---------------+--------------+
                |
                v
+------------------------------+
| RAGPipeline                  |
| embed -> retrieve -> rerank  |
| -> LLM generate              |
+---+-----------+----------+---+
    |           |          |
    v           v          v
  Redis       Qdrant    PostgreSQL
 (cache)      (vectors)  (metadata, auth,
                          query logs,
                          conversations)
```

**Component responsibilities:**

| Component | Responsibility |
|---|---|
| **FastAPI** | Native REST API, OpenAI-compatible API, auth, middleware, metrics, exception handling |
| **RAG pipeline** | Query orchestration, retrieval, reranking, prompt assembly, LLM generation |
| **Qdrant** | Vector collection and semantic search |
| **PostgreSQL** | Tenants, users, documents, chunks, query logs, and conversations |
| **Redis** | Query cache, embedding cache, rate-limit counters, and dependency health checks |
| **OpenWebUI** | Browser chat UI connected through the OpenAI-compatible adapter |
| **Nginx** | Optional unified entrypoint for OpenWebUI and API routes |

---

### System Workflows

#### 1. Ingestion & Data Processing Flow

```mermaid
graph TD
    Client[Client Uploads Document] -->|POST /api/v1/ingest| API(FastAPI Layer)
    API -->|Validate| RBAC{Is Admin/Editor?}
    RBAC -->|No| Reject[403 Forbidden]
    RBAC -->|Yes| Extract[Text & Metadata Extraction]
    Extract --> Chunk[Chunking<br/>docling_native / semantic / fixed_token]
    Chunk --> Embed[Embedding Service]
    Embed <-->|Cache| Redis[(Redis)]
    Embed --> Qdrant[(Qdrant<br/>Vectors)]
    Embed --> Postgres[(PostgreSQL<br/>Metadata)]
```

The system processes documents into searchable vectors through a defined pipeline:
1. **Upload & Validation**: Documents (up to 50MB) are uploaded via the `/api/v1/ingest` endpoint. The API checks if the user has `admin` or `editor` roles and verifies tenant boundaries. Duplicate files are detected using SHA-256 hashes per tenant.
2. **Parsing & Extraction**: Text and metadata are extracted using robust document parsers.
3. **Chunking**: The document is split into smaller pieces based on the `chunking_strategy`.
4. **Embedding**: The `EmbeddingService` generates dense vector representations (and optionally sparse vectors). Embeddings can be cached in Redis for performance.
5. **Storage**: Vectors are inserted into Qdrant. Chunk metadata and document lifecycle status (`PENDING` -> `PROCESSING` -> `INDEXED`) are tracked in PostgreSQL.

#### 2. Query & Retrieval Flow

```mermaid
graph TD
    Client[Client Sends Query] -->|POST /api/v1/query| API(FastAPI Layer)
    API --> Embed[Query Embedding]
    Embed <-->|Cache| Redis[(Redis)]
    Embed --> Mode{Retrieval Mode}
    Mode -->|dense| Dense[Vector Search]
    Mode -->|sparse| Sparse[Keyword Search]
    Mode -->|hybrid| Hybrid[Dense + Sparse<br/>RRF Fusion]
    Dense --> Rerank
    Sparse --> Rerank
    Hybrid --> Rerank[Rerank Service<br/>Cross-Encoder]
    Rerank --> Context[Top-K Context Assembly]
    Context --> LLM[LLM Provider<br/>OpenAI / vLLM / Ollama]
    LLM -->|Stream / Sync| Client
```

When a query is received via `/api/v1/query`, it goes through the RAG orchestration pipeline:
1. **Query Embedding**: The user's query is converted into dense/sparse embeddings. Cached query vectors from Redis are used if available.
2. **Retrieval**: Candidates are fetched from Qdrant based on the `retrieval_mode` (`dense`, `sparse`, or `hybrid`).
3. **Reranking**: The `RerankService` uses a cross-encoder model to rescore and re-order the retrieved candidates against the original query to ensure high relevance.
4. **Context Assembly**: The top-K reranked chunks are formatted into a context payload.
5. **LLM Generation**: A prompt is assembled with the system instructions, the retrieved context, and the user's query. It's sent to the configured `LLMProvider` (`openai`, `vllm`, `ollama`, `litellm`, or `lmstudio`). The result is returned synchronously or streamed via SSE.

#### 3. Role-Based Access Control (RBAC)

The system enforces strict multi-tenancy. Within a tenant, users have specific roles:
- `admin`: Can ingest documents, query, delete documents, and manage tenant settings.
- `editor`: Can ingest and query documents.
- `viewer`: Can only execute queries against indexed documents.

---

## 📁 Repository Layout

```text
rag-system/
  app/                     FastAPI application, services, clients, models
  app/api/v1/              Native API routes and OpenAI-compatible adapter
  app/services/            Embedding, retrieval, reranking, LLM, metadata services
  docs/                    Generated API artifacts and operational runbooks
  docker/                  API container build files
  .github/workflows/       CI and container build workflows
  migrations/              Alembic database migrations
  nginx/                   Docker and bare-metal reverse proxy configs
  openwebui/               OpenWebUI function and pipeline integration files
  scripts/                 Install, service, backup, restore, model, and API artifact scripts
  systemd/                 Linux service units for bare-metal deployment
  tests/                   Unit and integration tests
  docker-compose.yml       Main Docker Compose stack
  docker-compose.dev.yml   Development override stack
  pyproject.toml           Python project metadata, dependencies, and tool config
```

---

## 🚀 Detailed Deployment Guide

### Deployment Options Overview

| Mode | Best For | Entrypoint |
|---|---|---|
| **Docker Compose** | Fast local evaluation and containerized deployments | `docker compose up -d --build` |
| **Docker Compose dev** | Hot reload API and pgAdmin | `docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build` |
| **Bare-metal Ubuntu** | Host-native Linux deployment | `bash scripts/install.sh` then `bash scripts/start.sh` |
| **Bare-metal macOS** | Host-native local or workstation deployment | `bash scripts/install-macos.sh` then `bash scripts/start.sh` |
| **Windows 11 WSL2** | Linux-compatible bare-metal path inside Ubuntu WSL2 | Use the Ubuntu path |

**Nginx routes:**
- `/` routes to OpenWebUI.
- `/v1/*` routes to the RAG OpenAI-compatible adapter.
- `/rag-api/*` routes to the native `/api/*` API.

---

### 1. Prerequisites

<details open>
<summary><b>For Docker Path</b></summary>

- Docker Engine.
- Docker Compose v2.
- A valid `LLM__API_KEY`, or a compatible local LLM backend configured through `LLM__BASE_URL` and `LLM__API_KEY`.
- Enough disk space for database volumes, Qdrant storage, and model caches.
</details>

<details>
<summary><b>For Bare-Metal Path</b></summary>

**Supported platforms:**
| Platform | Status |
|---|---|
| Ubuntu 22.04 or 24.04 LTS | Primary |
| macOS 13+ | Secondary |
| Windows 11 with WSL2 Ubuntu | Same as Ubuntu path |

**Hardware requirements:**
| Resource | Minimum | Recommended |
|---|---:|---:|
| CPU | 4 cores | 8 cores |
| RAM | 8 GB | 16 GB |
| Disk | 20 GB | 40 GB |

Core software dependencies are installed by the bare-metal scripts where possible: Python 3.11, PostgreSQL 16, Qdrant, Redis 7, Nginx, Node.js, and `uv`.
</details>

---

### Method A: Docker Compose (Recommended)

Run from `rag-system/`.

**Step 1: Configure Environment Variables**
```bash
cp .env.example .env
```

**Step 2: Set production-safe values in `.env`:**
```text
LLM__API_KEY=...
JWT__SECRET_KEY=...
RAG_SERVICE_KEY=...
OPENWEBUI_SECRET_KEY=...
POSTGRES_PASSWORD=...
```
Also review:
```text
OPENWEBUI__DEFAULT_TENANT_ID=default
RAG_DEFAULT_TENANT=default
OPENAI_API_BASE_URL=http://rag-api:8000/v1
OPENAI_API_KEY=use-same-value-as-RAG_SERVICE_KEY
```
> [!NOTE]
> The default tenant placeholder will not work until a matching tenant exists in PostgreSQL.

**Step 3: Start the full stack**
```bash
docker compose up -d --build
```

**Step 4: Check API health**
```bash
curl http://localhost:8000/api/v1/health
```
*(Expected result: `status` is `healthy` or `degraded` with a dependency breakdown.)*

**Step 5: Open the UI**
```bash
open http://localhost:3000
```
On Linux, use `xdg-open http://localhost:3000` or open the URL manually.

---

### Method B: Bare-Metal Deployment

Bare-metal mode runs services directly on the host OS with no Docker, containers, or virtualization layer.

**Step 1: Clone or unzip the project**
```bash
git clone <repo-url> && cd rag-system
```

**Step 2: Run the installer**
```bash
# On Ubuntu:
bash scripts/install.sh

# On macOS instead:
# bash scripts/install-macos.sh
```

**Step 3: Configure environment**
```bash
cp .env.example .env
nano .env
```
*(Set at minimum `LLM__API_KEY`, `POSTGRES__DSN`, `JWT__SECRET_KEY`, `RAG_SERVICE_KEY`)*

**Step 4: Manual Database Setup**
```bash
# Ubuntu: run as postgres superuser
sudo -u postgres bash scripts/setup_postgres.sh

# macOS: run as your user with Homebrew PostgreSQL
bash scripts/setup_postgres.sh

# Apply Alembic migrations
source .venv/bin/activate
alembic upgrade head
```

**Step 5: ML Model Pre-Download (Optional but Recommended)**
Models are downloaded once and cached locally for offline operation:
```bash
python scripts/download_models.py
```
*(Models are saved to `./models/`. The sentinel file is `./models/.models_downloaded`.)*

**Step 6: Start all services**
```bash
# Start production services
bash scripts/start.sh

# Stop all services
# bash scripts/stop.sh
```

> [!TIP]
> **Linux systemd**: After running `scripts/install.sh`, services are registered but not started automatically. You can manage them via systemd:
> ```bash
> sudo systemctl start qdrant prism-api prism-openwebui
> sudo systemctl enable qdrant prism-api prism-openwebui
> ```
> 
> **macOS launchd**: The macOS installer creates launchd plists under `~/Library/LaunchAgents`.
> ```bash
> launchctl load ~/Library/LaunchAgents/com.prism.api.plist
> ```

**Step 7: Bootstrap OpenWebUI**
```bash
python scripts/setup_openwebui.py
open http://localhost
```

---

### Post-Deployment: Tenant & User Setup

> [!WARNING]
> Query and ingestion flows validate tenant existence in PostgreSQL. Create at least one tenant and one user before calling protected endpoints.

**1. Generate a bcrypt password hash inside the API container:**
```bash
APP_PASSWORD='change-me-now'
HASHED_PASSWORD=$(docker compose exec -T rag-api python -c "from app.core.security import hash_password; print(hash_password('${APP_PASSWORD}'))")
```

**2. Create a tenant:**
```bash
docker compose exec -T postgres psql -U raguser -d ragdb -c "
INSERT INTO tenants (id, name, is_active)
VALUES ('tenant-acme', 'Acme', true)
ON CONFLICT (id) DO NOTHING;
"
```

**3. Create an admin user:**
```bash
docker compose exec -T postgres psql -U raguser -d ragdb -c "
INSERT INTO users (id, tenant_id, email, hashed_password, role, is_active)
VALUES ('user-admin-1', 'tenant-acme', 'admin@example.com', '${HASHED_PASSWORD}', 'admin', true)
ON CONFLICT (tenant_id, email) DO NOTHING;
"
```
Use strong unique values for real environments.

---

## 🔑 Authentication

The system supports two authentication paths.

| API Surface | Auth Method | Intended Use |
|---|---|---|
| `/api/v1/*` | JWT bearer token | Native API clients, tenant-aware workflows |
| `/v1/*` | `RAG_SERVICE_KEY` bearer token or JWT fallback | OpenWebUI and OpenAI-compatible clients |

**Get a JWT token:**
```bash
curl -X POST http://localhost:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{
    "email": "admin@example.com",
    "password": "change-me-now",
    "tenant_id": "tenant-acme"
  }'
```

**Use the returned `access_token`:**
```bash
TOKEN='<paste-jwt>'
```

---

## 💻 Usage Examples

### Query

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the max safe temperature?",
    "tenant_id": "tenant-acme",
    "top_k": 7,
    "retrieval_mode": "hybrid",
    "filters": {},
    "stream": false
  }'
```

### Streaming Query

```bash
curl -N -X POST http://localhost:8000/api/v1/query/stream \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Summarize the maintenance section",
    "tenant_id": "tenant-acme",
    "top_k": 7,
    "retrieval_mode": "hybrid",
    "filters": {},
    "stream": true
  }'
```

### Ingest A Document

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Authorization: Bearer ${TOKEN}" \
  -F tenant_id=tenant-acme \
  -F document_type=manual \
  -F chunking_strategy=docling_native \
  -F file=@./manual.pdf
```
*Only `admin` and `editor` roles can ingest documents.*

### List, Get, Delete Documents

```bash
# List Documents
curl -H "Authorization: Bearer ${TOKEN}" \
  "http://localhost:8000/api/v1/documents?page=1&page_size=20"

# Get A Document
curl -H "Authorization: Bearer ${TOKEN}" \
  "http://localhost:8000/api/v1/documents/<document_id>"

# Delete A Document
curl -X DELETE \
  -H "Authorization: Bearer ${TOKEN}" \
  "http://localhost:8000/api/v1/documents/<document_id>"
```
*Delete removes vectors from Qdrant and marks metadata as failed/soft-deleted in PostgreSQL.*

### Call External LLM API Directly (Helper)

If you need to query an external LLM using pure Python standard libraries without depending on the RAG pipeline or `httpx`/`requests`, you can use the `call_external_llm_api` helper located in `app.services.llm`:

```python
from app.services.llm import call_external_llm_api

response = call_external_llm_api(
    system_prompt="You are a helpful assistant.",
    user_input="Hello world!",
    url="http://localhost:11434/v1/chat/completions",
    username="user",
    password="password",
    timeout=10.0,
    target_field="content" # Adjust to the JSON response structure
)
```

---

## 🔌 OpenAI-Compatible Adapter

The root-level `/v1/*` endpoints expose a minimal OpenAI-compatible surface for OpenWebUI and SDK-style clients.

### List Models

```bash
curl http://localhost:8000/v1/models
```
Available adapter models: `rag-hybrid`, `rag-dense`, `rag-sparse`.

### Chat Completions

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer ${RAG_SERVICE_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "rag-hybrid",
    "messages": [
      {"role": "user", "content": "What is the max safe temperature?"}
    ],
    "stream": false,
    "metadata": {
      "tenant_id": "tenant-acme",
      "conversation_id": "conv-001"
    }
  }'
```

**Notes:**
- `metadata.tenant_id` is the preferred tenant routing mechanism.
- If `metadata.tenant_id` is missing, the adapter uses service-key, JWT, or configured default-tenant fallback logic.
- Set `"stream": true` for streaming responses.
- Conversation persistence is enabled when `conversation_id` is provided.

---

## 🌐 OpenWebUI Integration

The Docker stack wires OpenWebUI to the RAG adapter through environment variables:
```text
OPENAI_API_BASE_URL=http://rag-api:8000/v1
OPENAI_API_KEY=<same value as RAG_SERVICE_KEY>
```

Use the internal Docker URL from OpenWebUI containers: `http://rag-api:8000/v1`
Use the host URL from local SDK clients or tools running outside Docker: `http://localhost:8000/v1`

Optional OpenWebUI bootstrap helper:
```bash
python scripts/setup_openwebui.py
```
The helper creates or signs in an OpenWebUI admin account and verifies that `/api/models` is reachable.

For manual provider setup in OpenWebUI Admin > Connections:
- Base URL: `http://rag-api:8000/v1` inside Docker.
- API key: same value as `RAG_SERVICE_KEY`.

### Document Ingestion & Status Tracking

To seamlessly integrate the custom RAG ingestion pipeline into the OpenWebUI chat interface, you can deploy the provided integration scripts:

1. **Ingestion Filter Pipe (`rag_ingest_filter.py`)**:
   - Go to **Workspace -> Functions** in OpenWebUI.
   - Click the `+` icon to add a new function.
   - Paste the contents of `openwebui/functions/rag_ingest_filter.py`.
   - Set the necessary Valves (`RAG_BASE_URL` and `RAG_API_KEY`) to point to your backend.
   - Enable the filter. When users attach files in the chat, the filter will automatically upload them to the custom `/api/v1/ingest` endpoint.

2. **Document Status Tool (`rag_document_tool.py`)**:
   - Go to **Workspace -> Tools** in OpenWebUI.
   - Click the `+` icon to add a new tool.
   - Paste the contents of `openwebui/tools/rag_document_tool.py`.
   - Ensure Valves are configured properly.
   - Enable the tool for your LLM models. Now, the LLM agent can answer questions like "Show me my documents" or "What is the status of my uploaded file?" by querying the backend's database directly.

---

## 📖 API Reference

Native routes are mounted under `/api/v1`.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Deep dependency health check |
| `POST` | `/api/v1/auth/login` | Login and return JWT token |
| `POST` | `/api/v1/query` | Execute a non-streaming RAG query |
| `POST` | `/api/v1/query/stream` | Execute a streaming RAG query |
| `POST` | `/api/v1/ingest` | Ingest a document |
| `GET` | `/api/v1/documents` | List documents |
| `GET` | `/api/v1/documents/{document_id}` | Get document metadata |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete document vectors and soft-delete metadata |

OpenAI-compatible routes are mounted at the root-level `/v1`.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/v1/models` | List adapter models |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completion |

Generated artifacts are committed under `docs/`:
- `docs/openapi.json`: generated OpenAPI schema.
- `docs/api-reference.md`: compact route reference generated from the schema.

Regenerate and check them with:
```bash
python scripts/generate_openapi.py
python scripts/generate_openapi.py --check
```

Interactive FastAPI docs are available at `http://localhost:8000/docs` when `ENVIRONMENT` is not `production`. The OpenAPI schema is available at `http://localhost:8000/openapi.json`.

Prometheus metrics are exposed at:
```bash
curl http://localhost:8000/metrics
```

---

## ⚙️ Configuration

The full environment reference is in `.env.example`. Start by copying it.

### Required Secrets

| Variable | Purpose |
|---|---|
| `LLM__API_KEY` | API key for the configured OpenAI-compatible LLM provider |
| `JWT__SECRET_KEY` | JWT signing secret |
| `RAG_SERVICE_KEY` | Shared service key for OpenWebUI and `/v1/*` clients |
| `OPENWEBUI_SECRET_KEY` | OpenWebUI application secret |
| `POSTGRES_PASSWORD` | PostgreSQL password used by Docker Compose |

Generate strong secrets with: `openssl rand -hex 32`

### Core Runtime Variables

| Group | Variables |
|---|---|
| Application | `APP_NAME`, `APP_VERSION`, `ENVIRONMENT`, `LOG_LEVEL` |
| PostgreSQL | `POSTGRES__DSN`, `POSTGRES__POOL_SIZE`, `POSTGRES__MAX_OVERFLOW` |
| Qdrant | `QDRANT__HOST`, `QDRANT__PORT`, `QDRANT__COLLECTION_NAME`, `QDRANT__API_KEY` |
| Redis | `REDIS__URL`, `REDIS__QUERY_CACHE_TTL`, `REDIS__EMBEDDING_CACHE_TTL` |
| Embeddings | `EMBEDDING__MODEL_NAME`, `EMBEDDING__DENSE_DIMENSION`, `EMBEDDING__DEVICE` |
| Reranking | `RERANK__MODEL_NAME`, `RERANK__BATCH_SIZE`, `RERANK__DEVICE` |
| LLM | `LLM__PROVIDER`, `LLM__BASE_URL`, `LLM__API_KEY`, `LLM__MODEL_NAME` |
| Retrieval | `RETRIEVAL__DEFAULT_TOP_K_RETRIEVAL`, `RETRIEVAL__FUSION_STRATEGY` |
| Rate limiting | `RATE_LIMIT__ENABLED`, `RATE_LIMIT__REQUESTS_PER_MINUTE`, `RATE_LIMIT__BURST_SIZE` |
| OpenWebUI | `OPENWEBUI__DEFAULT_TENANT_ID`, `OPENWEBUI__SERVICE_KEY`, `OPENAI_API_BASE_URL` |

### LLM Provider Examples

**OpenAI-compatible remote provider:**
```text
LLM__PROVIDER=openai
LLM__BASE_URL=https://api.openai.com/v1
LLM__API_KEY=sk-...
LLM__MODEL_NAME=gpt-4o-mini
```

**Ollama-compatible local provider:**
```text
LLM__PROVIDER=ollama
LLM__BASE_URL=http://localhost:11434/v1
LLM__API_KEY=ollama
LLM__MODEL_NAME=llama3.1:8b
```

**LM Studio-compatible local provider:**
```text
LLM__PROVIDER=lmstudio
LLM__BASE_URL=http://localhost:1234/v1
LLM__API_KEY=lmstudio
LLM__MODEL_NAME=local-model
```

### Important Runtime Constraints

- `tenant_id=default` in `.env.example` only works after a matching tenant row is created in PostgreSQL.
- `top_k` accepts values from `1` to `20`.
- `POST /api/v1/ingest` accepts files up to 50 MB.
- Duplicate document detection uses SHA-256 per tenant.
- Startup migrations run automatically only when `ENVIRONMENT=development`.
- Rate limiting is disabled by default for local development. Set `RATE_LIMIT__ENABLED=true` in production to enforce the Redis-backed per-tenant sliding window.
- Prometheus metrics are mounted at `/metrics` and intentionally excluded from the generated OpenAPI schema.

---

## 👨‍💻 Development & Testing

### Development Stack

Start the hot-reload API and pgAdmin on top of the base stack:
```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build
```
Development extras: API runs through `uvicorn --reload`, `ENVIRONMENT=development`, pgAdmin at `http://localhost:5050`, Qdrant dashboard at `http://localhost:6333/dashboard`.

### Local Python Environment

If you are developing outside Docker:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run the API locally after PostgreSQL, Qdrant, and Redis are available:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Testing And Quality

Run tests from a local development environment with dev dependencies installed:
```bash
pytest
pytest tests/unit
pytest tests/integration
```
If your API container image includes development dependencies, you can also run: `docker compose exec rag-api pytest`

Run linting and formatting checks:
```bash
ruff check app tests
ruff format --check app tests
mypy app
```

Check generated API artifacts and operational shell scripts:
```bash
python scripts/generate_openapi.py --check
bash -n scripts/backup.sh scripts/restore.sh
```

### Database Migrations

Alembic migrations live in `migrations/`.
Apply migrations manually:
```bash
alembic upgrade head
```
Create a new migration after model changes:
```bash
alembic revision --autogenerate -m "describe_change"
```

---

## 🛠️ Operations & Maintenance

### Bare-Metal Specific Ops
- **Auto-Restart Monitor**: Install with cron `*/2 * * * * PRISM_HOME=/path/to/rag-system /path/to/rag-system/scripts/monitor.sh >> /path/to/rag-system/logs/monitor.log 2>&1`
- **Log Rotation On Ubuntu**: Add config in `/etc/logrotate.d/prism`
- **Production TLS**: `sudo certbot --nginx -d yourdomain.com`

### Health Checks

- API health: `curl http://localhost:8000/api/v1/health`
- Prometheus metrics: `curl http://localhost:8000/metrics`
- Docker service status: `docker compose ps`
- Bare-metal service status: `bash scripts/status.sh`

### Logs

- Docker logs: `docker compose logs -f rag-api` (or `qdrant`, `postgres`, `redis`, `openwebui`)
- Bare-metal logs: `bash scripts/logs.sh all`

### Backups

Use the backup/restore runbook in `docs/backup-restore.md`.
```bash
# Docker Compose backup
bash scripts/backup.sh --mode docker

# Bare-metal backup
bash scripts/backup.sh --mode bare-metal

# Restore
bash scripts/restore.sh --mode docker --backup backups/<timestamp> --yes
```

### Deployment Checklist

- [ ] Set `ENVIRONMENT=production`.
- [ ] Use strong unique values for every secret.
- [ ] Run `alembic upgrade head` before starting a production deployment.
- [ ] Create required tenants and users.
- [ ] Confirm the Qdrant collection exists and matches `EMBEDDING__DENSE_DIMENSION`.
- [ ] Confirm OpenWebUI uses the correct internal or external `/v1` base URL.
- [ ] Validate `/api/v1/health` and `/metrics`.
- [ ] Set `RATE_LIMIT__ENABLED=true` and tune request and burst limits.
- [ ] Configure TLS, firewall rules, and reverse proxy headers.
- [ ] Configure backups and restore drills.

---

## 🛡️ Security

**Security-sensitive behavior:**
- Native API routes require JWT except health checks.
- OpenAI-compatible routes use a shared service key or JWT fallback.
- Tenant isolation is enforced in query, ingestion, retrieval filtering, and metadata access.
- Only `admin` and `editor` roles can ingest or delete documents.
- Passwords are stored as bcrypt hashes.
- Redis-backed rate limiting can be enabled.
- CORS is permissive in the current FastAPI setup; restrict it before exposing in production.

**Production hardening recommendations:**
- Rotate secrets and database passwords regularly.
- Never commit `.env`, keys, private documents, or dumps.
- Use TLS at Nginx or load balancer layer.
- Bind internal services (PostgreSQL, Redis, Qdrant) to private interfaces.
- Replace default tenant/user examples before deployment.

### Vulnerability Reporting
See `SECURITY.md` for supported versions, private reporting guidance, and vulnerability handling expectations. Do not open public issues with exploit details, credentials, private tenant data, or database dumps.

---

## 🚨 Troubleshooting

- **Auth Issues**: `401 Unauthorized` (invalid JWT/service key), `403 Forbidden` (role/tenant mismatch). Verify tenant ID, email, password, and active user status.
- **Tenant Issues**: `TenantNotFoundError` (create the tenant row in PostgreSQL).
- **OpenWebUI Issues**: If no models show, verify `RAG_SERVICE_KEY`, `OPENAI_API_KEY`, provider base URL, and `GET /v1/models`. In Docker, use `http://rag-api:8000/v1`.
- **Infrastructure Issues**: If health is `degraded`, inspect dependency details in `/api/v1/health`. For Qdrant/PostgreSQL/Redis errors, verify hosts, credentials, and network reachability.
- **Diagnostics Tools**: Use `docker compose ps` / `docker compose logs -f` or `bash scripts/status.sh` / `bash scripts/logs.sh all`.

---

## ℹ️ Project Info

### Project Status
Implemented scope includes: project architecture, configuration, embedding/retrieval/reranking/metadata services, pipeline orchestration, auth/RBAC, Docker setup, OpenWebUI integration, bare-metal deployment scripts, monitoring, log rotation, and TLS guidance.

### Roadmap
- Root governance files are present (`LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, etc.).
- Prometheus `/metrics` and Redis rate-limiting implemented.
- GitHub Actions cover tests, linting, type checks, OpenAPI drift.
- Generated OpenAPI artifacts in `docs/`.

### Contributing
See `CONTRIBUTING.md` for local setup, quality checks, pull request guidance.

### Code Of Conduct
See `CODE_OF_CONDUCT.md` for conduct expectations.

### License
This project is MIT licensed. See `LICENSE`.

### Acknowledgements
This project builds on: FastAPI, Qdrant, PostgreSQL, Redis, Sentence Transformers, Docling, LlamaIndex, and OpenWebUI.
