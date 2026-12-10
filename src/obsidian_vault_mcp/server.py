"""Obsidian Vault MCP Server.

Exposes read/write access to an Obsidian vault over Streamable HTTP.
Designed to run behind Cloudflare Tunnel for secure remote access.
"""

import asyncio
import atexit
import contextlib
import json
import logging
import os
import sys
from typing import Literal
import traceback
from contextlib import asynccontextmanager

from mcp.server.transport_security import TransportSecuritySettings

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from urllib.parse import urlparse

from .access_control import should_register
from . import config
from .config import VAULT_ACCESS_MODE, VAULT_BASE_URL, VAULT_MCP_PORT, VAULT_MCP_TOKEN, VAULT_PATH
from .frontmatter_index import FrontmatterIndex
from .tool_profiles import ProfiledFastMCP

# Static fallback list, kept only for instances that don't set VAULT_BASE_URL.
# Security-review fix (2026-08-30, cb-brain-marketing-readonly-mcp-v1 Codex
# xhigh review, LOW-9): every deployed instance sets a distinct VAULT_BASE_URL,
# so its own hostname is derived from that instead of appending to one shared
# list -- adding a new instance's hostname here used to make every OTHER
# shared-code instance (bs/cb/alcove-brain-vault) accept that Host header too.
# Per-instance bearer/OAuth credentials already prevented cross-instance
# access even with the shared list (this was defense-in-depth, not a live
# bypass), but there's no reason for BS Brain to accept
# `Host: vault-cb-marketing.bensum.org` at all.
_STATIC_ALLOWED_HOSTS_FALLBACK = [
    "vault.bensum.org",
    "vault-cb.bensum.org",
    "vault-alcove.bensum.org",
    "vault-cb-marketing.bensum.org",
]


def _allowed_hosts() -> list[str]:
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    hostname = urlparse(VAULT_BASE_URL).hostname if VAULT_BASE_URL else None
    hosts.append(hostname if hostname else None)
    hosts = [h for h in hosts if h]
    if hostname:
        return hosts
    # No VAULT_BASE_URL configured -- preserve old behaviour rather than
    # leaving this instance unreachable by any public hostname.
    return hosts + _STATIC_ALLOWED_HOSTS_FALLBACK


class SecretPathMiddleware(BaseHTTPMiddleware):
    """Block /mcp requests unless they include the MCP_SECRET_PATH segment.
    If MCP_SECRET_PATH is not set, all requests are allowed (backward compatible).
    OAuth endpoints are always allowed.
    """
    async def dispatch(self, request, call_next):
        secret = os.environ.get("MCP_SECRET_PATH", "")
        if secret:
            path = request.url.path
            if path.startswith("/mcp") and not path.startswith(f"/mcp/{secret}"):
                return Response("Forbidden", status_code=403)
            if path.startswith(f"/mcp/{secret}"):
                new_path = "/mcp" + path[len(f"/mcp/{secret}"):]
                request.scope["path"] = new_path
        return await call_next(request)


logger = logging.getLogger(__name__)

# Global frontmatter index instance
frontmatter_index = FrontmatterIndex()
_semantic_started = False

atexit.register(frontmatter_index.stop)


@asynccontextmanager
async def lifespan(server):
    global _semantic_started
    frontmatter_index.start()
    if SEMANTIC_AVAILABLE and not _semantic_started:
        _semantic_started = True
        asyncio.create_task(startup_then_periodic())
    yield {"frontmatter_index": frontmatter_index}
    # Observer lives for process lifetime; atexit handles cleanup


def _authoring_committed(paths):
    if frontmatter_index._observer is not None:
        frontmatter_index.stop()
        frontmatter_index.start()
    if _semantic_started:
        for path in paths:
            if path.endswith(".md"):
                _schedule_reindex(path)


from .authoring_transaction import register_commit_hook
register_commit_hook(_authoring_committed)


# Create the MCP server
mcp = ProfiledFastMCP(
    "obsidian_web_mcp",
    stateless_http=True,
    json_response=True,
    lifespan=lifespan,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=_allowed_hosts(),
    ),
)


def tool_gate(*, name: str, description: str, annotations: dict):
    """Wraps mcp.tool(): registers `name` on the live MCP tool surface only when
    access_control.should_register() allows it for the current VAULT_ACCESS_MODE.

    Fails closed at import time (server startup) if `name` has no explicit
    access classification in access_control.TOOL_ACCESS_CLASS -- this applies
    in EVERY access mode, not just read_only, so a newly added tool cannot
    reach production unclassified.

    In read_only mode, a gated-out tool's Python function is still defined
    (the decorator returns it unchanged) but is never passed to mcp.tool(), so
    it does not appear in tools/list and cannot be dispatched by name.
    """
    if should_register(name, VAULT_ACCESS_MODE):
        return mcp.tool(name=name, description=description, annotations=annotations)

    def _not_registered(fn):
        return fn

    return _not_registered


# --- Register all tools ---

from .utils import SafeJSONEncoder
from .lender_policy.capture import policy_capture as _policy_capture
from .lender_policy import edits as _policy_edits
from .lender_policy.extract import SectionHint
from .lender_policy.legacy import policy_legacy_diff as _policy_legacy_diff
from .lender_policy.lookup import policy_lookup as _policy_lookup
from .lender_policy.packet import policy_packet_check as _policy_packet_check
from .tools.read import vault_read as _vault_read, vault_batch_read as _vault_batch_read, vault_read_section as _vault_read_section
from .tools.write import vault_write as _vault_write, vault_batch_frontmatter_update as _vault_batch_frontmatter_update, vault_patch_section as _vault_patch_section, vault_append as _vault_append, vault_batch_write as _vault_batch_write, vault_str_replace as _vault_str_replace, vault_batch_str_replace as _vault_batch_str_replace
from .tools.search import vault_search as _vault_search, vault_search_frontmatter as _vault_search_frontmatter
from .tools.manage import vault_list as _vault_list, vault_move as _vault_move, vault_delete as _vault_delete, vault_batch_delete as _vault_batch_delete, vault_recent_changes as _vault_recent_changes, vault_stats as _vault_stats, vault_session_start as _vault_session_start
from .tools.semantic_search import SEMANTIC_AVAILABLE, startup_then_periodic, vault_semantic_search as _vault_semantic_search, schedule_reindex as _schedule_reindex, vault_read_smart as _vault_read_smart
from .tools.context import vault_client_context as _vault_client_context
from .tools.entity import vault_entity as _vault_entity
from .tools.query import vault_query as _vault_query, vault_answer_context as _vault_answer_context
from .tools.build_orchestrator import (
    bo_validate_build_graph as _bo_validate_build_graph,
    bo_create_build as _bo_create_build,
    bo_create_chain as _bo_create_chain,
    bo_author_feature as _bo_author_feature,
    bo_authoring_context as _bo_authoring_context,
    bo_authoring_job as _bo_authoring_job,
    bo_activate_existing_spec as _bo_activate_existing_spec,
)
from .models import (
    VaultReadInput,
    VaultWriteInput,
    VaultBatchReadInput,
    VaultBatchFrontmatterUpdateInput,
    VaultSearchInput,
    VaultSearchFrontmatterInput,
    VaultListInput,
    VaultMoveInput,
    VaultDeleteInput,
    VaultPatchSectionInput,
    VaultAppendInput,
    VaultBatchWriteInput,
    VaultStrReplaceInput,
    VaultReadSectionInput,
    VaultBatchDeleteInput,
    VaultBatchStrReplaceInput,
    VaultRecentChangesInput,
    VaultStatsInput,
    VaultSessionStartInput,
    VaultReadSmartInput,
    VaultClientContextInput,
    VaultEntityInput,
    VaultQueryInput,
    VaultAnswerContextInput,
    BOValidateBuildGraphInput,
    BOCreateBuildInput,
    BOCreateChainInput,
    BOAuthorFeatureInput,
    BOActivateExistingSpecInput,
)


@tool_gate(
    name="vault_read",
    description=(
        "Read a file from the Obsidian vault, returning content, metadata, and parsed YAML frontmatter. "
        "metadata.revision identifies the file's current on-disk state — pass it back as expected_revision "
        "to a write tool to reject the write with a conflict if the file changed since this read. "
        "If the file has read_policy: section-only in its frontmatter, returns a preview and warning instead of full content — "
        "use vault_read_section for targeted reading, or pass force=True to read the full file regardless. "
        "Use max_chars to truncate large files."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_read(path: str, force: bool = False, max_chars: int | None = None) -> str:
    """Read a file from the vault."""
    inp = VaultReadInput(path=path, force=force, max_chars=max_chars)
    return _vault_read(inp.path, inp.force, inp.max_chars)


@tool_gate(
    name="vault_batch_read",
    description=(
        "Read multiple files from the vault in one call. Handles missing files gracefully. "
        "Files with read_policy: section-only return a preview and warning per-file unless force=True is set."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_batch_read(paths: list[str], include_content: bool = True, force: bool = False) -> str:
    """Read multiple files at once."""
    inp = VaultBatchReadInput(paths=paths, include_content=include_content, force=force)
    return _vault_batch_read(inp.paths, inp.include_content, inp.force)


@tool_gate(
    name="vault_write",
    description=(
        "Write a file to the Obsidian vault. Supports frontmatter merging with existing files. "
        "Creates parent directories by default. Pass expected_revision (from a prior read's "
        "metadata.revision) to reject the write with a conflict if the file has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
)
def vault_write(
    path: str,
    content: str,
    create_dirs: bool = True,
    merge_frontmatter: bool = False,
    expected_revision: str | None = None,
) -> str:
    """Write a file to the vault."""
    inp = VaultWriteInput(
        path=path,
        content=content,
        create_dirs=create_dirs,
        merge_frontmatter=merge_frontmatter,
        expected_revision=expected_revision,
    )
    result = _vault_write(inp.path, inp.content, inp.create_dirs, inp.merge_frontmatter, inp.expected_revision)
    try:
        _schedule_reindex(inp.path)
    except Exception:
        pass
    return result


@tool_gate(
    name="vault_batch_frontmatter_update",
    description=(
        "Update YAML frontmatter fields on multiple files without changing body content. Each update merges "
        "new fields into existing frontmatter. Each update dict may include 'expected_revision' (from a "
        "prior read's metadata.revision) to reject that update with a conflict if the file has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_batch_frontmatter_update(updates: list[dict]) -> str:
    """Batch update frontmatter fields."""
    inp = VaultBatchFrontmatterUpdateInput(updates=updates)
    result = _vault_batch_frontmatter_update(inp.updates)
    try:
        for item in inp.updates:
            _schedule_reindex(item.get("path", ""))
    except Exception:
        pass
    return result


@tool_gate(
    name="vault_search",
    description="Search for text across vault files. Uses ripgrep if available, falls back to Python. Returns matching lines with context and frontmatter excerpts.",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_search(
    query: str,
    path_prefix: str | None = None,
    file_pattern: str = "*.md",
    max_results: int = 20,
    context_lines: int = 2,
) -> str:
    """Search vault file contents."""
    inp = VaultSearchInput(query=query, path_prefix=path_prefix, file_pattern=file_pattern, max_results=max_results, context_lines=context_lines)
    return _vault_search(inp.query, inp.path_prefix, inp.file_pattern, inp.max_results, inp.context_lines)


@tool_gate(
    name="vault_search_frontmatter",
    description="Search vault files by YAML frontmatter field values. Queries an in-memory index for fast results. Supports exact match, contains, and field-exists queries.",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_search_frontmatter(
    field: str,
    value: str = "",
    match_type: str = "exact",
    path_prefix: str | None = None,
    max_results: int = 20,
) -> str:
    """Search by frontmatter fields."""
    inp = VaultSearchFrontmatterInput(field=field, value=value, match_type=match_type, path_prefix=path_prefix, max_results=max_results)
    return _vault_search_frontmatter(inp.field, inp.value, inp.match_type, inp.path_prefix, inp.max_results)


@tool_gate(
    name="vault_list",
    description=(
        "List directory contents in the vault. Supports recursion depth, file/dir filtering, and glob patterns. "
        "Excludes .obsidian, .trash, .git directories. "
        "Pass frontmatter_fields to include specific YAML frontmatter values from each .md file in the listing."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_list(
    path: str = "",
    depth: int = 1,
    include_files: bool = True,
    include_dirs: bool = True,
    pattern: str | None = None,
    frontmatter_fields: list[str] | None = None,
) -> str:
    """List vault directory contents."""
    inp = VaultListInput(path=path, depth=depth, include_files=include_files, include_dirs=include_dirs, pattern=pattern, frontmatter_fields=frontmatter_fields)
    return _vault_list(inp.path, inp.depth, inp.include_files, inp.include_dirs, inp.pattern, inp.frontmatter_fields)


@tool_gate(
    name="vault_move",
    description=(
        "Move a file or directory within the vault. Validates both source and destination paths. "
        "Like Obsidian's own rename, rewrites wikilinks, embeds and frontmatter wikilinks that point at "
        "the moved note(s) in every other vault file (update_links, default true); bare-basename links "
        "are rewritten only when unambiguous. The response lists links_updated, links_ambiguous, "
        "links_failed and links_not_rewritten (.canvas/.base files that mention the old path). "
        "dry_run=true returns the planned move and every planned link edit and writes nothing. "
        "Pass expected_revision (from a prior read's metadata.revision; files only) to reject the "
        "move with a conflict if the source has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
)
def vault_move(
    source: str,
    destination: str,
    create_dirs: bool = True,
    expected_revision: str | None = None,
    update_links: bool = True,
    dry_run: bool = False,
) -> str:
    """Move a file or directory."""
    inp = VaultMoveInput(
        source=source,
        destination=destination,
        create_dirs=create_dirs,
        expected_revision=expected_revision,
        update_links=update_links,
        dry_run=dry_run,
    )
    result = _vault_move(
        inp.source, inp.destination, inp.create_dirs, inp.expected_revision, inp.update_links, inp.dry_run
    )
    if not inp.dry_run:
        try:
            _schedule_reindex(inp.source)
            _schedule_reindex(inp.destination)
            for edited in (json.loads(result).get("links_updated") or {}).get("edited_files", []):
                _schedule_reindex(edited)
        except Exception:
            pass
    return result


@tool_gate(
    name="vault_delete",
    description=(
        "Delete a file by moving it to .trash/ in the vault root. Requires confirm=true as a safety gate. "
        "Does NOT hard delete. Pass expected_revision (from a prior read's metadata.revision) to reject "
        "the delete with a conflict if the file has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
)
def vault_delete(path: str, confirm: bool = False, expected_revision: str | None = None) -> str:
    """Delete a file (move to .trash/)."""
    inp = VaultDeleteInput(path=path, confirm=confirm, expected_revision=expected_revision)
    result = _vault_delete(inp.path, inp.confirm, inp.expected_revision)
    try:
        _schedule_reindex(inp.path)
    except Exception:
        pass
    return result



@tool_gate(
    name="vault_patch_section",
    description=(
        "Replace the content of a single markdown section without rewriting the entire file. Targets a "
        "heading and replaces everything between it and the next heading of the same or higher level. "
        "Pass expected_revision (from a prior read's metadata.revision) to reject the patch with a "
        "conflict if the file has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def vault_patch_section(path: str, section: str, content: str, expected_revision: str | None = None) -> str:
    """Patch a single markdown section in a vault file."""
    inp = VaultPatchSectionInput(path=path, section=section, content=content, expected_revision=expected_revision)
    result = _vault_patch_section(inp.path, inp.section, inp.content, inp.expected_revision)
    try:
        _schedule_reindex(inp.path)
    except Exception:
        pass
    return result


@tool_gate(
    name="vault_append",
    description=(
        "Append content to an existing vault file without reading or rewriting the whole file. Creates the "
        "file if it does not exist. Optionally inserts a blank-line separator before the new content. Pass "
        "expected_revision (from a prior read's metadata.revision) to reject the append with a conflict if "
        "the file has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def vault_append(
    path: str, content: str, ensure_newline: bool = True, expected_revision: str | None = None
) -> str:
    """Append content to a vault file."""
    inp = VaultAppendInput(
        path=path, content=content, ensure_newline=ensure_newline, expected_revision=expected_revision
    )
    result = _vault_append(inp.path, inp.content, inp.ensure_newline, inp.expected_revision)
    try:
        _schedule_reindex(inp.path)
    except Exception:
        pass
    return result


@tool_gate(
    name="policy_capture",
    description=(
        "Capture a staged lender PDF or HTML page as a write-once policy chapter. "
        "Pass its staging path, SHA-256, kind, retrieval timestamp and retriever. "
        "Use date_basis=retrieved with no amendment date for undated sources. "
        "For PDFs, pass ordered {number, title} entries in sections_hint from the document’s own contents or headings. "
        "Use an empty number for an unnumbered heading. "
        "PDFs without a matching section list are cited by page. "
        "PDF tables are kept as laid out with a visible marker. HTML tables keep their source cell order. "
        "Pass supersedes for a section change report, or dry_run to preview without writes."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def policy_capture(
    lender_folder: str,
    lender_code: str,
    policy_id: str,
    title: str,
    published_date: str | None,
    effective_from: str | None,
    brands: list[str],
    channel: str,
    doc_class: str,
    source_system: str,
    source_url: str,
    source_entry_id: str,
    source_file: str,
    topics: list[str],
    signed_as: str,
    source_path: str,
    source_sha256: str,
    source_kind: Literal["pdf", "html"],
    retrieved_at: str,
    retrieved_by: str,
    amendment_date: str | None = None,
    date_basis: Literal["lender", "retrieved"] = "lender",
    supersedes: str | None = None,
    replaces_capture: str | None = None,
    dry_run: bool = False,
    sections_hint: list[SectionHint] | None = None,
) -> str:
    result = _policy_capture(
        lender_folder=lender_folder, lender_code=lender_code, policy_id=policy_id, title=title,
        amendment_date=amendment_date, published_date=published_date, effective_from=effective_from,
        brands=brands, channel=channel, doc_class=doc_class, source_system=source_system,
        source_url=source_url, source_entry_id=source_entry_id, source_file=source_file,
        topics=topics, signed_as=signed_as, replaces_capture=replaces_capture,
        source_path=source_path, source_sha256=source_sha256, source_kind=source_kind,
        retrieved_at=retrieved_at, retrieved_by=retrieved_by, date_basis=date_basis,
        supersedes=supersedes, dry_run=dry_run, sections_hint=sections_hint,
    )
    if result.get("created"):
        try:
            _schedule_reindex(result["path"])
            _schedule_reindex(f"{config.LENDER_POLICY_ROOT}/_log.md")
        except Exception:
            pass
    return json.dumps(result, ensure_ascii=False)


def _policy_edit_result(result: dict) -> str:
    if result.get("created") or result.get("updated"):
        try:
            _schedule_reindex(result["path"])
            _schedule_reindex(f"{config.LENDER_POLICY_ROOT}/_log.md")
        except Exception:
            logger.warning("Lender policy file committed but index refresh could not be scheduled")
    return json.dumps(result, ensure_ascii=False)


@tool_gate(
    name="policy_base_update_meta",
    description="Update permitted metadata on an existing Base chapter or notice. Requires the current revision and an edit reason.",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def policy_base_update_meta(path: str, updates: dict, signed_as: str, reason: str, expected_revision: str) -> str:
    return _policy_edit_result(_policy_edits.call(
        _policy_edits.META_TOOL, path, signed_as, updates=updates, reason=reason, expected_revision=expected_revision,
    ))


@tool_gate(
    name="policy_annotation_write",
    description=(
        "Alcove Policy Bot only. Other agents must not call this tool unless Ben has said so for that task. "
        "Write a validated Alcove note anchored to a Base section. Use expected_revision='absent' for a new note "
        "or the current revision and a new History entry for an update."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def policy_annotation_write(path: str, content: str, signed_as: str, expected_revision: str) -> str:
    return _policy_edit_result(_policy_edits.call(
        _policy_edits.ANNOTATION_TOOL, path, signed_as, content=content, expected_revision=expected_revision,
    ))


@tool_gate(
    name="policy_lookup",
    description="Look up lender policy as of a date, with Base sections, notices, Alcove notes and freshness.",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def policy_lookup(
    lender: str, brand: str, topic: str, question: str, channel: str = "broker",
    sids: list[str] | None = None, as_at: str | None = None, max_sections: int = 6,
    include_alcove: bool = True, root: str | None = None,
) -> str:
    result = _policy_lookup(lender, brand, topic, question, channel, sids, as_at, max_sections, include_alcove, root)
    return json.dumps(result, ensure_ascii=False, cls=SafeJSONEncoder)


@tool_gate(
    name="policy_packet_check",
    description="Resolve a lender-policy evidence packet against the vault and compute whether it is advice-ready.",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def policy_packet_check(packet: dict, root: str | None = None) -> str:
    return json.dumps(_policy_packet_check(packet, root), ensure_ascii=False, cls=SafeJSONEncoder)


@tool_gate(
    name="policy_legacy_diff",
    description=(
        "Compare a legacy chapter at legacy_path with a canonical PDF or HTML capture "
        "at capture_path and report unmatched line spans."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def policy_legacy_diff(legacy_path: str, capture_path: str) -> str:
    return json.dumps(_policy_legacy_diff(legacy_path, capture_path), ensure_ascii=False)


@tool_gate(
    name="vault_batch_write",
    description=(
        "Write up to 20 files in a single call. Each file is written atomically. Failures are reported "
        "per-file — the batch does not abort on a single error. Each file dict may include "
        "'expected_revision' (from a prior read's metadata.revision) to reject that write with a conflict "
        "if the file has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
)
def vault_batch_write(files: list[dict]) -> str:
    """Write multiple vault files in one call."""
    inp = VaultBatchWriteInput(files=files)
    result = _vault_batch_write(inp.files)
    try:
        for item in inp.files:
            _schedule_reindex(item.get("path", ""))
    except Exception:
        pass
    return result

@tool_gate(
    name="vault_str_replace",
    description=(
        "Replace a unique string in a vault file with another string. old_str must appear exactly once in the file. "
        "Safer and cheaper than vault_write for inline edits. "
        "Pass regex=True to treat old_str as a Python regex pattern (must match exactly once). "
        "Pass expected_revision (from a prior read's metadata.revision) to reject the replace with a "
        "conflict if the file has changed since."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def vault_str_replace(
    path: str, old_str: str, new_str: str, regex: bool = False, expected_revision: str | None = None
) -> str:
    """Replace a unique string in a vault file."""
    inp = VaultStrReplaceInput(
        path=path, old_str=old_str, new_str=new_str, regex=regex, expected_revision=expected_revision
    )
    result = _vault_str_replace(inp.path, inp.old_str, inp.new_str, inp.regex, inp.expected_revision)
    try:
        _schedule_reindex(inp.path)
    except Exception:
        pass
    return result


@tool_gate(
    name="vault_read_section",
    description=(
        "Read a single markdown section by heading name. Returns only the content between the specified heading "
        "and the next heading of equal or higher level. Much cheaper than vault_read for large files — "
        "use this when you only need one section. "
        "If the section is not found, returns the list of available sections so you can retry."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_read_section(path: str, section: str) -> str:
    """Read a single markdown section by heading name."""
    inp = VaultReadSectionInput(path=path, section=section)
    return _vault_read_section(inp.path, inp.section)


@tool_gate(
    name="vault_batch_delete",
    description=(
        "Delete multiple files in one call by moving them to .trash/. "
        "Requires confirm=true as a safety gate. "
        "Results reported per-file — the batch does not abort on individual failures. "
        "Pass expected_revisions as a {path: revision} map (from prior reads' metadata.revision) to "
        "reject specific paths' deletes with a conflict if they've changed since; paths omitted from "
        "the map are deleted unprotected."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False, "openWorldHint": False},
)
def vault_batch_delete(
    paths: list[str], confirm: bool = False, expected_revisions: dict[str, str] | None = None
) -> str:
    """Delete multiple files (move to .trash/)."""
    inp = VaultBatchDeleteInput(paths=paths, confirm=confirm, expected_revisions=expected_revisions)
    return _vault_batch_delete(inp.paths, inp.confirm, inp.expected_revisions)


@tool_gate(
    name="vault_batch_str_replace",
    description=(
        "Replace unique strings in multiple files in one call. "
        "Each replacement specifies path, old_str, new_str, and an optional regex flag, plus optionally "
        "expected_revision (from a prior read's metadata.revision) to reject that replacement with a "
        "conflict if the file has changed since. "
        "Results reported per-file — the batch does not abort on individual failures. "
        "Safer and cheaper than multiple individual vault_str_replace calls."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def vault_batch_str_replace(replacements: list[dict]) -> str:
    """Replace unique strings in multiple vault files."""
    inp = VaultBatchStrReplaceInput(replacements=replacements)
    result = _vault_batch_str_replace(inp.replacements)
    try:
        for item in inp.replacements:
            _schedule_reindex(item.get("path", ""))
    except Exception:
        pass
    return result


@tool_gate(
    name="vault_recent_changes",
    description=(
        "Return vault .md files modified after a given ISO datetime, sorted by most recent first. "
        "Useful for session-start: 'what changed since my last session?' "
        "Walks the full vault respecting excluded directories."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_recent_changes(since: str, limit: int = 20) -> str:
    """Return vault files modified after a given datetime."""
    inp = VaultRecentChangesInput(since=since, limit=limit)
    return _vault_recent_changes(inp.since, inp.limit)


@tool_gate(
    name="vault_stats",
    description=(
        "Return vault-wide aggregate statistics: total .md files, total size in KB, "
        "10 largest files, 10 most recently modified files. "
        "Quick health overview without listing everything."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_stats() -> str:
    """Return vault-wide aggregate statistics."""
    VaultStatsInput()
    return _vault_stats()


@tool_gate(
    name="vault_session_start",
    description=(
        "Bundle tool for session start. Returns vault stats, files modified since `since` (default 7 days), "
        "manifest summary (if present), and a pointer to _SCHEMA.md with the current write-rule count. "
        "One call replaces vault_stats + vault_recent_changes at session start."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_session_start(since: str | None = None) -> str:
    """Return bundled session-start data."""
    inp = VaultSessionStartInput(since=since)
    return _vault_session_start(inp.since)


@tool_gate(
    name="vault_client_context",
    description=(
        "Scoped session-start for a single client. One call returns: the matched client note (full content + frontmatter), "
        "hot.md (Skills/hot.md), sp_folder_id from the client note frontmatter, and related file paths. "
        "Replaces vault_session_start + hot.md read + client search + client note read (4 calls → 1) for single-client tasks. "
        "If the client query matches multiple notes, returns candidates for disambiguation without reading content. "
        "If no match, returns client_note: null + template_path. "
        "Use vault_session_start for vault-wide or multi-client sessions."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_client_context(
    client: str,
    include_hot: bool = True,
    include_instructions: bool = False,
) -> str:
    """Return scoped session context for a single client."""
    inp = VaultClientContextInput(client=client, include_hot=include_hot, include_instructions=include_instructions)
    return _vault_client_context(inp.client, inp.include_hot, inp.include_instructions)


@tool_gate(
    name="vault_entity",
    description=(
        "Look up a vault entity (client, team member, referral partner) by name or alias. "
        "Zero-LLM: reads the nightly-built _entities.json index. Single match returns the "
        "entity's file content plus its backlinks (path + line, capped at max_backlinks). "
        "Multiple matches return candidates for disambiguation, e.g. vault_entity(\"McGrath\") "
        "with several McGrath client files. No match returns the nearest names found."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_entity(name: str, max_backlinks: int = 15) -> str:
    """Look up a vault entity by name or alias."""
    inp = VaultEntityInput(name=name, max_backlinks=max_backlinks)
    return _vault_entity(inp.name, inp.max_backlinks)


@tool_gate(
    name="vault_query",
    description=(
        "Fused hybrid search across the vault: merges the ripgrep keyword leg and the semantic "
        "embedding leg with Reciprocal Rank Fusion, then applies temporal decay (recent files rank "
        "higher; half-life varies by folder — Claude-Code-Prompts/ decays fastest, Clients/ slowest). "
        "Excludes _Archive/ and .trash/ by default. Each result includes the fused score, nearest "
        "heading, a chunk snippet, the file's updated date, a stale flag (unmodified >45 days), and "
        "an expand handle usable with vault_read_section. Use this instead of choosing between "
        "vault_search and vault_semantic_search."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_query(
    query: str,
    top_k: int = 8,
    path_prefix: str | None = None,
    include_archive: bool = False,
    decay: bool = True,
) -> str:
    """Fused hybrid search (RRF + temporal decay) across the vault."""
    inp = VaultQueryInput(query=query, top_k=top_k, path_prefix=path_prefix, include_archive=include_archive, decay=decay)
    return _vault_query(inp.query, inp.top_k, inp.path_prefix, inp.include_archive, inp.decay)


@tool_gate(
    name="vault_answer_context",
    description=(
        "One-call brain-first pre-flight bundle: runs vault_query(question) and adds up to 3 relevant "
        "hot.md files (preferring ones whose frontmatter `covers:` path prefixes match the top results, then ones "
        "sharing a top-level folder; each hot entry reports `selected_by`) plus a warnings "
        "list flagging stale or superseded results. Replaces a manual vault_query + hot.md read + "
        "staleness check sequence with a single call."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def vault_answer_context(question: str, top_k: int = 6) -> str:
    """Brain-first pre-flight bundle: vault_query + hot.md + warnings."""
    inp = VaultAnswerContextInput(question=question, top_k=top_k)
    return _vault_answer_context(inp.question, inp.top_k)


@tool_gate(
    name="bo_validate_build_graph",
    description=(
        "Read-only Build Orchestrator preflight: validate a proposed build graph (one or more typed build "
        "specs plus the existing schedule they would be appended to) against the authoritative BO authoring "
        "contract. Accepts current schema-v15/16/17 fields (goal lineage, work_role, Codex model/effort, "
        "review_policy) and fails closed on unknown or invalid combinations. Unchanged terminal siblings "
        "in the target schedule are graph context, not new-ID reuse. Never writes anything. Returns "
        "ok/errors/warnings plus a canonicalized graph (resolved spec paths, execution project, "
        "dependency edges) so a caller can see exactly what would be created before committing to "
        "bo_create_build/bo_create_chain."
    ),
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def bo_validate_build_graph(builds: list[dict], schedule_path: str, mode: str = "strict_new") -> str:
    """Validate a proposed Build Orchestrator build graph without writing anything."""
    inp = BOValidateBuildGraphInput(builds=builds, schedule_path=schedule_path, mode=mode)
    return _bo_validate_build_graph(
        [b.model_dump(exclude_none=True) for b in inp.builds], inp.schedule_path, inp.mode
    )


@tool_gate(
    name="bo_create_build",
    description=(
        "Create one new Build Orchestrator build: validates the full proposed graph (including every "
        "pre-existing entry already in schedule_path) against the authoritative BO authoring contract, "
        "atomically publishes the new spec and complete schedule document to schedule_path "
        "(an EXISTING schedule file -- this tool never creates a new schedule file) as the activation "
        "boundary. Empty `builds: []` schedules are rewritten as a block sequence; non-empty schedules "
        "keep existing bytes and append the new entry. Writes nothing if validation fails. Always "
        "validates strict_new (compat_existing is a read-only audit mode, not selectable here). "
        "Delegates all BO schema/project/risk/dependency rules to the authoring-contract adapter; "
        "fails closed (no writes) if that adapter is unavailable or reports a mismatched schema or "
        "contract version. Current goal/routing fields are projected through the adapter rather than "
        "a local field allowlist; unknown names and invalid engine/model/effort combinations fail closed. "
        "An unchanged closed sibling in the target schedule does not count as terminal-ID reuse."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def bo_create_build(build: dict, schedule_path: str, request_id: str | None = None,
                    wait: bool = True, dry_run: bool = False) -> str:
    """Create one new Build Orchestrator build (spec file + schedule entry)."""
    inp = BOCreateBuildInput(build=build, schedule_path=schedule_path, request_id=request_id, wait=wait, dry_run=dry_run)
    return _bo_create_build(inp.build.model_dump(exclude_none=True), inp.schedule_path,
                            request_id=inp.request_id, wait=inp.wait, dry_run=inp.dry_run)


@tool_gate(
    name="bo_create_chain",
    description=(
        "Create a same-project multi-build chain in Build Orchestrator: validates the WHOLE proposed graph "
        "at once (forward references -- a later build's depends_on may name an earlier build in this same "
        "request -- are allowed, and every pre-existing entry already in schedule_path is included too) "
        "against the authoring contract, atomically publishes every spec and a valid YAML "
        "schedule document to schedule_path (an EXISTING schedule file) in one transaction as the "
        "activation boundary, using the same schedule-document builder as bo_create_build. Writes "
        "nothing if validation fails for any build in the chain. Always validates strict_new (compat_existing "
        "is a read-only audit mode, not selectable here)."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def bo_create_chain(builds: list[dict], schedule_path: str, request_id: str | None = None,
                    wait: bool = True, dry_run: bool = False) -> str:
    """Create a multi-build chain (specs + schedule entries) in one activation."""
    inp = BOCreateChainInput(builds=builds, schedule_path=schedule_path, request_id=request_id, wait=wait, dry_run=dry_run)
    return _bo_create_chain([b.model_dump(exclude_none=True) for b in inp.builds], inp.schedule_path,
                            request_id=inp.request_id, wait=inp.wait, dry_run=inp.dry_run)


@tool_gate(
    name="bo_authoring_job",
    description="Read a background authoring job result. Queued/running is not activation; restart-interrupted jobs are unknown.",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def bo_authoring_job(job_id: str) -> str:
    return _bo_authoring_job(job_id)


@tool_gate(
    name="bo_authoring_context",
    description="Generated authoring context under 8 KB: template versions, live registry models/reviewer classes, sections and checklist lines.",
    annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def bo_authoring_context(project: str) -> str:
    return _bo_authoring_context(project)


@tool_gate(
    name="bo_author_feature",
    description="Render strict versioned build/review/deploy formulas and atomically author a feature. Optional dry_run, request_id, wait=false. No model names in templates.",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
)
def bo_author_feature(feature_id: str, title: str, project: str, what_this_means: str,
                      probes: str, scope: str, proof: str, out_of_scope: str,
                      risk_domain: str, blast_radius: str, reversible: bool, shadowable: bool,
                      commit_prefix: str, model_preferences: dict | None = None,
                      schedule_path: str | None = None, request_id: str | None = None,
                      wait: bool = True, dry_run: bool = False,
                      deploy_canaries: list[str] | None = None) -> str:
    inp = BOAuthorFeatureInput(**locals())
    return _bo_author_feature(**inp.model_dump())


@tool_gate(
    name="bo_activate_existing_spec",
    description=(
        "Activate one already-written inert Build Orchestrator spec onto an EXISTING schedule file: "
        "derives the schedule entry from the spec, validates the full proposed graph (including every "
        "pre-existing entry already in schedule_path) against the authoritative BO authoring contract "
        "in strict_new mode, and performs only the final schedule write as the activation boundary. "
        "Never creates or rewrites a spec, never creates a new schedule file, never accepts raw YAML "
        "or a caller-supplied schedule-entry dict. Refuses a missing or ambiguous spec, an already-bound "
        "build id, and any adapter validation failure. Reuses the same schedule-document builder as "
        "bo_create_build / bo_create_chain."
    ),
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
def bo_activate_existing_spec(build_id: str, schedule_path: str, spec_path: str | None = None) -> str:
    """Activate one already-written inert spec onto an existing schedule."""
    inp = BOActivateExistingSpecInput(build_id=build_id, schedule_path=schedule_path, spec_path=spec_path)
    return _bo_activate_existing_spec(inp.build_id, inp.schedule_path, inp.spec_path)


if SEMANTIC_AVAILABLE:
    @tool_gate(
        name="vault_semantic_search",
        description=(
            "Search vault files by semantic similarity rather than exact keywords. "
            "Returns ranked results with path, relevance score, snippet, and section heading. "
            "Best for conceptual or natural-language queries. "
            "Index refreshes on every write (debounced ~5s) and on a 30-minute floor. "
            "Current-session content is searchable within seconds. Use vault_search only for content written in the last few seconds."
        ),
        annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    )
    async def vault_semantic_search(
        query: str,
        max_results: int = 5,
        path_prefix: str | None = None,
    ) -> str:
        """Search vault by semantic similarity."""
        return await asyncio.to_thread(_vault_semantic_search, query, max_results, path_prefix)

    @tool_gate(
        name="vault_read_smart",
        description=(
            "Read only the relevant sections of a large file using semantic similarity. "
            "Chunks the file by headings, embeds each chunk, and returns the top max_sections "
            "sections most relevant to your query. "
            "Best for large files (>8KB) like changelogs or master notes where you only need one topic. "
            "Falls back to full content if the file is small, or a section list if embedding fails."
        ),
        annotations={"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
    )
    async def vault_read_smart(path: str, query: str, max_sections: int = 3) -> str:
        """Read the most relevant sections of a file for a given query."""
        inp = VaultReadSmartInput(path=path, query=query, max_sections=max_sections)
        return await asyncio.to_thread(_vault_read_smart, inp.path, inp.query, inp.max_sections)


class TeamBotSiblingDispatcher:
    """Routes /mcp/teambot* to the teambot sub-app; all other requests to main app.

    The main app's middleware stack is completely untouched — a bug in the
    teambot route cannot affect the main vault-serving path.
    """

    def __init__(self, main_app, teambot_app):
        self._main = main_app
        self._teambot = teambot_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "lifespan":
            await self._lifespan(scope, receive, send)
            return

        if scope.get("type") == "http":
            path = scope.get("path", "")
            if path == "/mcp/teambot" or path.startswith("/mcp/teambot/"):
                suffix = path[len("/mcp/teambot"):]
                new_scope = dict(scope)
                new_scope["path"] = "/mcp" + suffix
                new_scope["raw_path"] = ("/mcp" + suffix).encode()
                await self._teambot(new_scope, receive, send)
                return

        await self._main(scope, receive, send)

    async def _lifespan(self, scope, receive, send):
        """Drive both sub-apps' lifespans through a single ASGI lifespan handshake.

        The ASGI lifespan protocol for one `receive`/`send` pair is exactly:
        receive `lifespan.startup` once, do startup, send `lifespan.startup.complete`,
        then receive again and block until `lifespan.shutdown` arrives. A prior version
        of this method skipped the initial `receive()`, so the *next* receive (intended
        to block for shutdown) was fed the unconsumed `lifespan.startup` message instead
        — read as a shutdown signal, it tore down both sub-apps' session managers
        (clearing their task groups) immediately after starting them, before the first
        real request ever arrived. Both session managers must stay open for the
        lifetime of the process, so the missing initial `receive()` is restored here.
        """
        started = False
        try:
            await receive()  # consume lifespan.startup before starting sub-apps
            async with contextlib.AsyncExitStack() as stack:
                await stack.enter_async_context(
                    self._main.router.lifespan_context(self._main)
                )
                await stack.enter_async_context(
                    self._teambot.router.lifespan_context(self._teambot)
                )
                await send({"type": "lifespan.startup.complete"})
                started = True
                await receive()  # blocks until the real lifespan.shutdown arrives
            await send({"type": "lifespan.shutdown.complete"})
        except Exception as exc:
            if not started:
                msg = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                await send({"type": "lifespan.startup.failed", "message": msg})
            else:
                raise


def _audit_registered_tools(access_mode: str) -> None:
    """Runtime backstop, independent of the `tool_gate()` decorator convention.

    Security-review fix (2026-08-30, cb-brain-marketing-readonly-mcp-v1 Codex
    xhigh review, MEDIUM-5): `tool_gate()`'s fail-closed classification check
    only runs for tools registered *through* it. A future `@mcp.tool(...)`
    call written directly (bypassing `tool_gate()`) would register
    unconditionally in every mode, uncaught by anything at decoration time.
    This walks the actual FastMCP tool registry -- not the source code -- so
    it catches that regardless of how a tool got registered: every live tool
    name must be classified (classify() itself fails closed for an unknown
    name), and in read_only mode none of them may be mutation-classified.
    """
    from .access_control import AccessClass, classify

    registered = set(mcp._tool_manager._tools.keys())
    for name in registered:
        access_class = classify(name)  # raises RuntimeError if unclassified
        if access_mode == "read_only" and access_class is AccessClass.MUTATION:
            raise RuntimeError(
                f"Tool {name!r} is classified mutation but is registered on the "
                f"live MCP tool surface while VAULT_ACCESS_MODE=read_only. This "
                "means it was registered via a path that bypassed tool_gate() -- "
                "refusing to start rather than serve a mutation tool from a "
                "read-only deployment."
            )


def build_app(access_mode: str = VAULT_ACCESS_MODE):
    """Build the combined Starlette/ASGI app (auth middleware + OAuth routes +
    teambot sibling dispatcher). Split out from main() so tests can inspect the
    result (e.g. assert teambot is not built for access_mode="read_only")
    without invoking uvicorn.run().

    Security-review fix (2026-08-30, cb-brain-marketing-readonly-mcp-v1 Codex
    xhigh review, LOW-7): `access_mode` only ever controlled whether teambot
    gets built here -- the actual tool *registry* (which tools exist on `mcp`
    at all) was already fixed at import time by the module-level
    VAULT_ACCESS_MODE every `@tool_gate(...)` call read. Calling
    `build_app("read_only")` after importing under `full` mode would build an
    app with no teambot but whose main registry still held every mutation
    tool -- a caller could reasonably assume the argument governs the whole
    app. Assert instead of silently diverging.
    """
    if access_mode != VAULT_ACCESS_MODE:
        raise ValueError(
            f"build_app(access_mode={access_mode!r}) does not match the "
            f"import-time VAULT_ACCESS_MODE={VAULT_ACCESS_MODE!r} that already "
            "determined which tools are registered on `mcp` -- these cannot "
            "diverge. Restart the process with VAULT_ACCESS_MODE set correctly "
            "instead of passing a different mode here."
        )
    _audit_registered_tools(access_mode)
    from .auth import BearerAuthMiddleware
    import os as _os

    app = mcp.streamable_http_app()

    # /health is auth-exempt (see auth.py _AUTH_EXEMPT) but had no handler --
    # canary-restart verification needs a real 200 here.
    async def _health(request):
        return JSONResponse({"status": "ok"})

    app.routes.insert(0, Route("/health", _health, methods=["GET"]))

    # Mount OAuth 2.1 routes only when password gate is configured
    if _os.environ.get("VAULT_AUTH_PASSWORD"):
        from .oauth import oauth_routes
        for route in oauth_routes:
            app.routes.insert(0, route)
        logger.info("OAuth 2.1 password gate active")

    app.add_middleware(BearerAuthMiddleware)
    app.add_middleware(SecretPathMiddleware)  # outermost — runs first, blocks wrong paths before auth

    # teambot is a second, separately-tokened MCP app that always registers
    # write tools (vault_write, vault_append, ...) regardless of
    # VAULT_ACCESS_MODE. It's unreachable without TEAMBOT_MCP_TOKEN (a secret
    # a read_only deployment is never given), but a read_only instance skips
    # building it entirely rather than relying on that alone -- no write-tool
    # object should exist in this process's memory at all.
    if access_mode == "read_only":
        logger.info(f"Starting server on port {VAULT_MCP_PORT} with bearer auth + OAuth, VAULT_ACCESS_MODE=read_only (teambot not built)")
        return app

    from .teambot import build_teambot_app
    teambot_app = build_teambot_app()
    logger.info(f"Starting server on port {VAULT_MCP_PORT} with bearer auth + OAuth + teambot route")
    return TeamBotSiblingDispatcher(app, teambot_app)


def main():
    """Entry point. Run with streamable HTTP transport."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if not VAULT_PATH.is_dir():
        logger.error(f"Vault path does not exist: {VAULT_PATH}")
        sys.exit(1)

    if not VAULT_MCP_TOKEN:
        logger.warning("VAULT_MCP_TOKEN is not set -- auth will reject all requests")

    # Security-review fix (2026-08-30, cb-brain-marketing-readonly-mcp-v1 Codex
    # xhigh review, HIGH-4): this used to catch any exception from build_app()
    # or uvicorn.run() and fall back to bare `mcp.run()`, which serves every
    # registered tool -- vault contents included -- with NO auth middleware at
    # all. That's tolerable for nothing this server does; it becomes critical
    # the moment an instance is externally reachable (e.g. a transient
    # build_app() error during a race, or any uvicorn startup hiccup, would
    # have silently exposed an unauthenticated read surface to the public
    # internet). Auth construction must fail closed: exit nonzero and let
    # supervisord's autorestart recover the process instead.
    combined = build_app(VAULT_ACCESS_MODE)
    import uvicorn
    uvicorn.run(
        combined,
        host="0.0.0.0",
        port=VAULT_MCP_PORT,
        log_level="info",
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    main()
