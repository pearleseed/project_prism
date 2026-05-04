"""Unit tests for auth and authorization helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

from fastapi import Request
from pydantic import SecretStr
import pytest

from app.core.config import Settings
from app.core.exceptions import AuthError, PermissionError
from app.core.security import (
    create_access_token,
    decode_access_token,
    ensure_role,
    hash_password,
    verify_password,
    verify_service_key,
)
from app.dependencies import get_current_user
from app.models.enums import UserRole


def _request_stub() -> Request:
    return cast(Request, SimpleNamespace(state=SimpleNamespace()))


def test_access_token_round_trip() -> None:
    settings = Settings()

    token = create_access_token("user-1", "tenant-acme", UserRole.ADMIN, settings)
    payload = decode_access_token(token, settings)

    assert payload["sub"] == "user-1"
    assert payload["tenant_id"] == "tenant-acme"
    assert payload["role"] == UserRole.ADMIN.value


def test_expired_token_raises_auth_error() -> None:
    settings = Settings()
    settings.jwt.access_token_expire_minutes = -1
    token = create_access_token("user-1", "tenant-acme", UserRole.ADMIN, settings)

    with pytest.raises(AuthError, match="Invalid or expired token"):
        decode_access_token(token, settings)


def test_password_hash_verification() -> None:
    hashed = hash_password("correct horse battery staple")

    assert verify_password("correct horse battery staple", hashed)
    assert not verify_password("wrong", hashed)


def test_service_key_returns_default_tenant() -> None:
    settings = Settings()
    settings.openwebui.service_key = SecretStr("svc-key")
    settings.openwebui.default_tenant_id = "tenant-openwebui"

    assert verify_service_key("Bearer svc-key", settings) == "tenant-openwebui"
    assert verify_service_key("Bearer wrong", settings) is None
    assert verify_service_key("", settings) is None


def test_ensure_role_rejects_unlisted_role() -> None:
    with pytest.raises(PermissionError, match="Insufficient role"):
        ensure_role(UserRole.VIEWER.value, (UserRole.ADMIN, UserRole.EDITOR))


async def test_get_current_user_loads_active_user(fake_metadata_service, fake_user) -> None:
    settings = Settings()
    token = create_access_token(fake_user.id, fake_user.tenant_id, UserRole.ADMIN, settings)
    fake_metadata_service.users[(fake_user.id, fake_user.tenant_id)] = fake_user
    request = _request_stub()

    user = await get_current_user(
        request=request,
        token=token,
        settings=settings,
        metadata_service=fake_metadata_service,
    )

    assert user is fake_user
    assert request.state.user is fake_user


async def test_get_current_user_rejects_missing_user(fake_metadata_service) -> None:
    settings = Settings()
    token = create_access_token("user-1", "tenant-acme", UserRole.ADMIN, settings)

    with pytest.raises(AuthError, match="User not found or inactive"):
        await get_current_user(
            request=_request_stub(),
            token=token,
            settings=settings,
            metadata_service=fake_metadata_service,
        )


async def test_get_current_user_rejects_inactive_user(fake_metadata_service, fake_user) -> None:
    settings = Settings()
    token = create_access_token(fake_user.id, fake_user.tenant_id, UserRole.ADMIN, settings)
    fake_user.is_active = False
    fake_metadata_service.users[(fake_user.id, fake_user.tenant_id)] = fake_user

    with pytest.raises(AuthError, match="User not found or inactive"):
        await get_current_user(
            request=_request_stub(),
            token=token,
            settings=settings,
            metadata_service=fake_metadata_service,
        )


async def test_get_current_user_rejects_malformed_payload(fake_metadata_service) -> None:
    settings = Settings()
    token = create_access_token("user-1", "tenant-acme", UserRole.ADMIN, settings)
    payload = decode_access_token(token, settings)
    payload.pop("tenant_id")

    from jose import jwt

    malformed = jwt.encode(
        payload,
        settings.jwt.secret_key.get_secret_value(),
        algorithm=settings.jwt.algorithm,
    )

    with pytest.raises(AuthError, match="Malformed token payload"):
        await get_current_user(
            request=_request_stub(),
            token=malformed,
            settings=settings,
            metadata_service=fake_metadata_service,
        )
