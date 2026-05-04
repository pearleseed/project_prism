"""
JWT validation middleware.

Validates the ``Authorization: Bearer <token>`` header on every protected
request. Injects the decoded ``TokenPayload`` into ``request.state`` so that
route handlers can access user context without re-decoding the token.

Note: Most auth logic lives in ``app/dependencies.py`` via ``Depends()``.
This middleware is an optional complementary layer for global enforcement.
"""

from __future__ import annotations

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.config import get_settings
from app.core.exceptions import AuthError
from app.core.security import decode_access_token


# Paths that do NOT require a JWT
_PUBLIC_PATHS = {
    "/api/v1/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/metrics",
}


class JWTMiddleware(BaseHTTPMiddleware):
    """Starlette middleware that validates JWT tokens on protected routes."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path in _PUBLIC_PATHS:
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"detail": "Authorization header missing or malformed."},
                headers={"WWW-Authenticate": "Bearer"},
            )

        token = auth_header.removeprefix("Bearer ").strip()
        settings = get_settings()
        try:
            token_payload = decode_access_token(token=token, settings=settings)
            request.state.user = token_payload
        except AuthError as exc:
            return JSONResponse(
                status_code=401,
                content={"detail": str(exc)},
                headers={"WWW-Authenticate": "Bearer"},
            )

        return await call_next(request)
