"""Identity carried from authentication to MCP handlers and mutation logging."""

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class AccessContext:
    principal_id: str
    profile: str
    source: str


LEGACY_BEARER = AccessContext("legacy_bearer", "full", "bearer")
LEGACY_OAUTH = AccessContext("legacy_oauth", "full", "oauth")
access_context: ContextVar[AccessContext | None] = ContextVar("access_context", default=None)
