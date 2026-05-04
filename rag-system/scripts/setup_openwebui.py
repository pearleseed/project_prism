#!/usr/bin/env python3
"""Bootstrap OpenWebUI admin user and validate model connectivity."""

from __future__ import annotations

import asyncio
import os

import httpx


OPENWEBUI_URL = os.getenv("OPENWEBUI_URL", "http://localhost:3000")
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@rag.local")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "changeme")


async def setup() -> None:
    async with httpx.AsyncClient(base_url=OPENWEBUI_URL, timeout=30.0) as client:
        signup = await client.post(
            "/api/v1/auths/signup",
            json={"name": "Admin", "email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
        )
        if signup.status_code not in (200, 400):
            signup.raise_for_status()

        signin = await client.post(
            "/api/v1/auths/signin",
            json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD},
        )
        signin.raise_for_status()
        token = signin.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        models = await client.get("/api/models", headers=headers)
        models.raise_for_status()
        model_count = len(models.json().get("data", []))

    print("OpenWebUI admin ready")
    print(f"/api/models reachable, discovered models: {model_count}")
    print(f"Login: {ADMIN_EMAIL} / {ADMIN_PASSWORD}")


if __name__ == "__main__":
    asyncio.run(setup())
