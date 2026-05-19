"""API key authentication helpers."""

from __future__ import annotations

from fastapi import HTTPException, status

from rag.api.settings import ApiSettings


class ApiKeyAuthenticator:
    """Validate API keys supplied by HTTP clients."""

    def __init__(self, settings: ApiSettings) -> None:
        self._keys = {key for key in settings.global_api_keys if key}

    def authorize(self, api_key: str | None) -> None:
        if not self._keys:
            return
        if api_key in self._keys:
            return
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
