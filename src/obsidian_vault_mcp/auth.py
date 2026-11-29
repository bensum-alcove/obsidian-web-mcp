"""Bearer token authentication middleware for the vault MCP server.

Supported main-vault credentials:
  1. Legacy: Authorization: Bearer <VAULT_MCP_TOKEN>
  2. OAuth:  Authorization: Bearer <oauth-issued token from /token>

  3. Scoped API keys in the configured token database.
"""

import hmac
import logging
import os

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from . import config
from .access_context import LEGACY_BEARER, LEGACY_OAUTH, AccessContext, access_context
from .config import VAULT_AUTH_PASSWORD, VAULT_BASE_URL, VAULT_MCP_TOKEN
from .tool_profiles import principal_map

logger = logging.getLogger(__name__)

TEAMBOT_MCP_TOKEN = os.environ.get("TEAMBOT_MCP_TOKEN", "")
_TEAMBOT_PREFIX = "/mcp/teambot"

# Paths that never require auth
_AUTH_EXEMPT = {
    "/health",
    "/authorize",
    "/token",
    "/.well-known/oauth-protected-resource",
    "/.well-known/oauth-protected-resource/mcp",
    "/.well-known/oauth-authorization-server",
}


def _get_base_url(request: Request) -> str:
    if VAULT_BASE_URL:
        return VAULT_BASE_URL.rstrip("/")
    return str(request.base_url).rstrip("/")


class BearerAuthMiddleware(BaseHTTPMiddleware):
    @staticmethod
    async def _dispatch_authenticated(request, call_next, identity: AccessContext):
        marker = access_context.set(identity)
        try:
            logger.info("Vault request authorized for principal %r", identity.principal_id)
            return await call_next(request)
        finally:
            access_context.reset(marker)

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path in _AUTH_EXEMPT or path.startswith("/.well-known/"):
            return await call_next(request)

        # Teambot scoped route — separate token, rewrite path to /mcp before passing on
        if path.startswith(_TEAMBOT_PREFIX):
            auth_header = request.headers.get("Authorization", "")
            token = auth_header[7:] if auth_header.startswith("Bearer ") else ""
            if TEAMBOT_MCP_TOKEN and token and hmac.compare_digest(token, TEAMBOT_MCP_TOKEN):
                request.scope["path"] = "/mcp" + path[len(_TEAMBOT_PREFIX):]
                return await call_next(request)
            return JSONResponse({"error": "Missing or invalid Authorization header"}, status_code=401)

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]

            # Path 1: legacy VAULT_MCP_TOKEN
            if VAULT_MCP_TOKEN and hmac.compare_digest(token, VAULT_MCP_TOKEN):
                return await self._dispatch_authenticated(request, call_next, LEGACY_BEARER)

            if token and (VAULT_AUTH_PASSWORD or config.VAULT_TOKEN_DB):
                from .oauth import lookup_bearer_token

                credential = lookup_bearer_token(token, allow_oauth=bool(VAULT_AUTH_PASSWORD))
                if credential is not None:
                    kind, principal = credential
                    if kind == "access" and principal is None:
                        identity = LEGACY_OAUTH
                    else:
                        profile = principal_map.profile_for(principal) if principal else None
                        source = "oauth" if kind == "access" else kind
                        identity = AccessContext(principal, profile, source) if profile else None
                    if identity is not None:
                        return await self._dispatch_authenticated(request, call_next, identity)
                    return JSONResponse({"error": "Principal is not enabled"}, status_code=403)

        # Unauthorized — return appropriate 401
        if VAULT_AUTH_PASSWORD:
            base = _get_base_url(request)
            return Response(
                status_code=401,
                headers={
                    "WWW-Authenticate": (
                        f'Bearer resource_metadata="{base}/.well-known/oauth-protected-resource/mcp"'
                    )
                },
            )

        # No password gate — return simple JSON 401 (unchanged behaviour)
        if not VAULT_MCP_TOKEN:
            return JSONResponse(
                {"error": "Server misconfigured: no auth token set"},
                status_code=500,
            )
        return JSONResponse(
            {"error": "Missing or invalid Authorization header"},
            status_code=401,
        )
