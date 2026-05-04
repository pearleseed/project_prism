# Security Policy

## Supported Versions

Security fixes are applied to the current mainline version unless a maintainer
documents an additional supported release branch.

## Reporting A Vulnerability

Please report suspected vulnerabilities privately to the project maintainers.
Do not open a public issue that contains exploit details, sensitive logs, API
keys, tenant data, private documents, or database dumps.

Include the following when possible:

- Affected version or commit.
- Deployment mode: Docker Compose or bare metal.
- Impacted component: API, OpenWebUI adapter, PostgreSQL, Qdrant, Redis, or
  deployment scripts.
- Reproduction steps with sanitized inputs.
- Relevant logs with secrets and tenant data removed.

Maintainers should acknowledge valid reports within five business days, assess
severity, coordinate a fix, and publish remediation guidance before public
disclosure.

## Security Expectations

- Rotate `JWT__SECRET_KEY`, `RAG_SERVICE_KEY`, `OPENWEBUI_SECRET_KEY`, database
  passwords, and provider keys regularly.
- Restrict network access to PostgreSQL, Redis, and Qdrant.
- Enable TLS before exposing the application outside a trusted network.
- Enable rate limiting in production.
- Keep `.env`, backups, and private source documents out of version control.
