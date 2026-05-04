from __future__ import annotations

import httpx

from app.main import create_app


async def test_metrics_endpoint_is_exposed_without_auth() -> None:
    app = create_app()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "python_info" in response.text
    assert "rag_cache_hit_ratio" in response.text
