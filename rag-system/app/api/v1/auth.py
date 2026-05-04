"""Authentication endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.exceptions import AuthError
from app.core.security import create_access_token, verify_password
from app.dependencies import get_metadata_service, get_settings
from app.models.api_schemas import LoginRequestSchema, LoginResponseSchema
from app.models.enums import UserRole
from app.services.metadata import MetadataService


router = APIRouter(prefix="/auth", tags=["Auth"])


@router.post("/login", response_model=LoginResponseSchema, summary="Login and get access token")
async def login(
    request: LoginRequestSchema,
    metadata_service: MetadataService = Depends(get_metadata_service),
    settings=Depends(get_settings),
) -> LoginResponseSchema:
    """Authenticate a user and return a signed JWT access token."""
    user = await metadata_service.get_user_by_email(request.email, request.tenant_id)
    if user is None:
        raise AuthError("Invalid email, password, or tenant")

    if not verify_password(request.password, user.hashed_password):
        raise AuthError("Invalid email, password, or tenant")

    token = create_access_token(
        user_id=user.id,
        tenant_id=user.tenant_id,
        role=UserRole(user.role),
        settings=settings,
    )
    return LoginResponseSchema(
        access_token=token,
        token_type="bearer",
        expires_in=settings.jwt.access_token_expire_minutes * 60,
    )
