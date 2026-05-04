"""API router aggregation."""

from fastapi import APIRouter

from app.api.v1 import auth, documents, health, ingest, openai_compat, query


api_router = APIRouter()
root_router = APIRouter()

api_router.include_router(health.router, prefix="/v1")
api_router.include_router(auth.router, prefix="/v1")
api_router.include_router(query.router, prefix="/v1")
api_router.include_router(ingest.router, prefix="/v1")
api_router.include_router(documents.router, prefix="/v1")

# Root-level OpenAI-compatible endpoints for OpenWebUI.
root_router.include_router(openai_compat.router)
