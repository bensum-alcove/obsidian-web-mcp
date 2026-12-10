"""Tool classifications, principal mapping, and the main MCP profile gate."""

import json
import logging
from datetime import datetime, timezone
from enum import Enum
from logging.handlers import RotatingFileHandler
from os import fstat
from pathlib import Path
from threading import Lock

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import Tool

from . import config
from .access_context import AccessContext, LEGACY_BEARER, LEGACY_OAUTH, access_context

logger = logging.getLogger(__name__)


class ToolClass(str, Enum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    BO_AUTHORING = "bo_authoring"


TOOL_CLASSES = {
    ToolClass.READ: frozenset({
        "vault_read", "vault_batch_read", "vault_read_section", "vault_read_smart",
        "vault_search", "vault_search_frontmatter", "vault_semantic_search",
        "vault_query", "vault_answer_context", "vault_entity", "vault_client_context",
        "vault_list", "vault_recent_changes", "vault_stats", "vault_session_start",
        "policy_legacy_diff", "policy_lookup", "policy_packet_check",
    }),
    ToolClass.WRITE: frozenset({
        "vault_write", "vault_append", "vault_patch_section", "vault_str_replace",
        "vault_batch_write", "vault_batch_str_replace", "vault_batch_frontmatter_update",
        "policy_capture", "policy_base_update_meta", "policy_annotation_write",
    }),
    ToolClass.DESTRUCTIVE: frozenset({"vault_move", "vault_delete", "vault_batch_delete"}),
    ToolClass.BO_AUTHORING: frozenset({
        "bo_validate_build_graph", "bo_authoring_context", "bo_authoring_job",
        "bo_create_build", "bo_create_chain", "bo_author_feature", "bo_activate_existing_spec",
    }),
}
PROFILES = {
    "full": frozenset().union(*TOOL_CLASSES.values()),
    "writer": TOOL_CLASSES[ToolClass.READ] | TOOL_CLASSES[ToolClass.WRITE],
    "read-only": TOOL_CLASSES[ToolClass.READ],
    "core": frozenset({
        "vault_answer_context", "vault_query", "vault_read", "vault_read_section",
        "vault_batch_read", "vault_search", "vault_list", "vault_entity",
        "vault_client_context", "vault_write", "vault_append", "vault_patch_section",
        "vault_str_replace", "policy_annotation_write",
    }),
}


def _state_dir() -> Path:
    if config.VAULT_SERVICE_STATE_DIR:
        return Path(config.VAULT_SERVICE_STATE_DIR).expanduser()
    if config.VAULT_TOKEN_DB:
        return Path(config.VAULT_TOKEN_DB).expanduser().parent
    return Path.home() / ".local" / "state" / "vault-mcp"


def _unique_map(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate principal")
    return result


class PrincipalMap:
    """Use the last valid map on read/parse failures, and clear it on removal."""

    def __init__(self):
        self._lock = Lock()
        self._path: Path | None = None
        self._revision: tuple[int, int, int, int] | None = None
        self._profiles: dict[str, str] = {}

    def profile_for(self, principal_id: str) -> str | None:
        if principal_id in (LEGACY_BEARER.principal_id, LEGACY_OAUTH.principal_id):
            return None  # only the built-in credential paths can create these identities
        path = (
            Path(config.VAULT_TOOL_PROFILE_MAP).expanduser()
            if config.VAULT_TOOL_PROFILE_MAP else _state_dir() / "tool-profiles.json"
        )
        with self._lock:
            if path != self._path:
                self._path, self._revision, self._profiles = path, None, {}
            try:
                with path.open(encoding="utf-8") as stream:
                    stat = fstat(stream.fileno())
                    revision = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                    if revision != self._revision:
                        # Cache the attempted revision so a malformed file only logs once.
                        self._revision = revision
                        profiles = json.load(stream, object_pairs_hook=_unique_map)
                        if not isinstance(profiles, dict) or any(
                            not name or not isinstance(profile, str) for name, profile in profiles.items()
                        ):
                            raise ValueError("Expected principal IDs mapped to profile names")
                        self._profiles = profiles
            except FileNotFoundError:
                self._revision, self._profiles = None, {}
            except (OSError, ValueError, RecursionError):
                logger.warning("Could not load vault tool profile map")
            profile = self._profiles.get(principal_id)
        return profile if profile in PROFILES else None


principal_map = PrincipalMap()


class _RefusalHandler(RotatingFileHandler):
    def handleError(self, record):
        logger.warning("Could not write vault tool refusal log")


_refusal_lock = Lock()
_refusal_handler: _RefusalHandler | None = None


def log_refusal(
    identity: AccessContext | None, name: str, *, rule: str | None = None, shadow: bool = False,
    signed_as: str | None = None,
) -> None:
    global _refusal_handler
    try:
        path = (
            Path(config.VAULT_TOOL_REFUSAL_LOG).expanduser()
            if config.VAULT_TOOL_REFUSAL_LOG else _state_dir() / "tool-refusals.jsonl"
        ).absolute()
        line = json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "principal": identity.principal_id if identity else None,
            "profile": identity.profile if identity else None,
            # An arbitrary request name can contain paths or content.
            "tool": name if name in PROFILES["full"] else "<unknown>",
            "outcome": "would-refuse" if shadow else "refused",
            **({"rule": rule} if rule is not None else {}),
            **({"signed_as": signed_as[:200]} if signed_as is not None else {}),
        })
        with _refusal_lock:
            if _refusal_handler is None or _refusal_handler.baseFilename != str(path):
                path.parent.mkdir(parents=True, exist_ok=True)
                handler = _RefusalHandler(path, maxBytes=5_000_000, backupCount=5, encoding="utf-8")
                if _refusal_handler is not None:
                    _refusal_handler.close()
                _refusal_handler = handler
            _refusal_handler.handle(logger.makeRecord(
                logger.name, logging.INFO, "", 0, line, (), None,
            ))
    except Exception:
        logger.warning("Could not write vault tool refusal log")


class ProfiledFastMCP(FastMCP):
    def _allows(self, name: str, identity: AccessContext | None) -> bool:
        return (
            identity is not None
            and name in PROFILES.get(identity.profile, ())
            and self._tool_manager.get_tool(name) is not None
        )

    async def list_tools(self) -> list[Tool]:
        identity = access_context.get()
        return [tool for tool in await super().list_tools() if self._allows(tool.name, identity)]

    async def call_tool(self, name: str, arguments: dict):
        identity = access_context.get()
        if not self._allows(name, identity):
            log_refusal(identity, name)
            raise ToolError("Tool not available to this client")
        return await super().call_tool(name, arguments)
