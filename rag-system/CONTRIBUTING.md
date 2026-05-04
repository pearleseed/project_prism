# Contributing

Thank you for helping improve the RAG System.

## Development Setup

1. Create a focused branch for your change.
2. Install Python development dependencies:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

3. Copy `.env.example` to `.env` and configure local services.
4. Run PostgreSQL, Qdrant, and Redis with Docker Compose or the bare-metal scripts.

## Quality Checks

Run the relevant checks before opening a pull request:

```bash
ruff check app tests scripts
ruff format --check app tests scripts
mypy app
pytest tests/unit tests/integration -m "not integration_real"
python scripts/generate_openapi.py --check
```

Docker-backed integration tests are marked `integration_real` and require local
Docker services.

## Pull Requests

Keep pull requests scoped to one feature, fix, or documentation update. Include:

- A concise summary of the behavior change.
- Tests or verification commands run locally.
- Migration, deployment, or operational notes when relevant.
- README or API documentation updates for user-facing behavior.

Do not commit `.env`, secrets, database dumps, private documents, model caches,
or generated runtime data.
