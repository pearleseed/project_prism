"""Authentication and authorization helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
from jose import JWTError, jwt

from app.core.config import Settings
from app.core.exceptions import AuthError, PermissionError
from app.models.enums import UserRole


_BCRYPT_ROUNDS = 12


def hash_password(plain: str) -> str:
    """Hash a plaintext password using bcrypt cost factor 12."""
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt(rounds=_BCRYPT_ROUNDS)).decode(
        "utf-8"
    )


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plaintext password against a bcrypt hash."""
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(
    user_id: str,
    tenant_id: str,
    role: UserRole,
    settings: Settings,
) -> str:
    """Create a signed JWT access token."""
    now = datetime.now(UTC)
    expires_at = now + timedelta(minutes=settings.jwt.access_token_expire_minutes)
    payload: dict[str, Any] = {
        "sub": user_id,
        "tenant_id": tenant_id,
        "role": role.value,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    return jwt.encode(
        payload,
        settings.jwt.secret_key.get_secret_value(),
        algorithm=settings.jwt.algorithm,
    )


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and verify a JWT access token."""
    try:
        jwt_settings = settings.jwt
        options = {"verify_exp": True, "verify_iss": bool(jwt_settings.issuer)}
        decoded = jwt.decode(
            token,
            jwt_settings.secret_key.get_secret_value(),
            algorithms=[jwt_settings.algorithm],
            issuer=jwt_settings.issuer,
            options=options,
        )
        exp = decoded.get("exp")
        if not isinstance(exp, (int, float)):
            raise AuthError("Invalid token payload: missing exp")
        return dict(decoded)
    except JWTError as exc:
        raise AuthError(f"Invalid or expired token: {exc}") from exc


def ensure_role(current_role: str, allowed_roles: tuple[UserRole, ...]) -> None:
    """Raise if the current role is not in the provided allowed roles."""
    if current_role not in {role.value for role in allowed_roles}:
        expected = ", ".join(role.value for role in allowed_roles)
        raise PermissionError(f"Insufficient role. Required one of: {expected}")


def verify_service_key(authorization: str, settings: Settings) -> str | None:
    """Validate OpenWebUI service key and return mapped tenant_id when matched."""
    service_key = settings.openwebui.service_key.get_secret_value().strip()
    if not service_key:
        return None

    header = authorization.strip()
    if not header.startswith("Bearer "):
        return None

    token = header.removeprefix("Bearer ").strip()
    if token != service_key:
        return None

    return settings.openwebui.default_tenant_id
