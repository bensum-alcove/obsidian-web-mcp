"""Pydantic input models for obsidian-vault-mcp tool endpoints."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import (
    CONTEXT_LINES,
    DEFAULT_SEARCH_RESULTS,
    MAX_BATCH_SIZE,
    MAX_CONTENT_SIZE,
    MAX_LIST_DEPTH,
    MAX_SEARCH_RESULTS,
)


class VaultReadInput(BaseModel):
    """Read a single file from the vault."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path from vault root (e.g. 'projects/acme/notes.md')",
        min_length=1,
        max_length=500,
    )
    force: bool = Field(
        default=False,
        description="If true, bypass read_policy: section-only check and return full content regardless",
    )
    max_chars: int | None = Field(
        default=None,
        description="Truncate content to this many characters; None returns full content",
        ge=1,
    )


class VaultWriteInput(BaseModel):
    """Write or overwrite a file in the vault."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path from vault root",
        min_length=1,
        max_length=500,
    )
    content: str = Field(
        ...,
        description="Full file content to write",
        max_length=MAX_CONTENT_SIZE,
    )
    create_dirs: bool = Field(
        default=True,
        description="Create parent directories if they don't exist",
    )
    merge_frontmatter: bool = Field(
        default=False,
        description="If true, merge YAML frontmatter with existing file's frontmatter instead of replacing",
    )
    expected_revision: str | None = Field(
        default=None,
        description=(
            "Optional revision token from a prior read (metadata.revision). If given and the file's "
            "current revision doesn't match, the write is rejected with a conflict instead of "
            "silently overwriting newer content. Omit for legacy unprotected behavior."
        ),
        max_length=100,
    )


class VaultListInput(BaseModel):
    """List files and directories under a vault path."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        default="",
        description="Relative directory path from vault root; empty string for root",
        max_length=500,
    )
    depth: int = Field(
        default=1,
        ge=1,
        le=MAX_LIST_DEPTH,
        description="How many levels deep to recurse",
    )
    include_files: bool = Field(
        default=True,
        description="Include files in the listing",
    )
    include_dirs: bool = Field(
        default=True,
        description="Include directories in the listing",
    )
    pattern: str | None = Field(
        default=None,
        description="Optional glob pattern to filter results (e.g. '*.md')",
        max_length=100,
    )
    frontmatter_fields: list[str] | None = Field(
        default=None,
        description="If set, read these frontmatter field names from each .md file and include them in results",
    )


class VaultMoveInput(BaseModel):
    """Move or rename a file/directory within the vault."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    source: str = Field(
        ...,
        description="Current relative path of the file or directory",
        min_length=1,
        max_length=500,
    )
    destination: str = Field(
        ...,
        description="New relative path for the file or directory",
        min_length=1,
        max_length=500,
    )
    create_dirs: bool = Field(
        default=True,
        description="Create destination parent directories if they don't exist",
    )
    expected_revision: str | None = Field(
        default=None,
        description=(
            "Optional revision token from a prior read (metadata.revision). Only valid for files, not "
            "directories. If given and the source's current revision doesn't match, the move is rejected "
            "with a conflict."
        ),
        max_length=100,
    )
    update_links: bool = Field(
        default=True,
        description=(
            "Rewrite wikilinks, embeds and frontmatter wikilinks that point at the moved note(s) in every "
            "other vault file (like Obsidian's own rename). Set false to move without touching any link."
        ),
    )
    dry_run: bool = Field(
        default=False,
        description=(
            "Return the planned move and every planned link edit without writing anything."
        ),
    )


class VaultDeleteInput(BaseModel):
    """Delete a file from the vault."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path of the file to delete",
        min_length=1,
        max_length=500,
    )
    confirm: bool = Field(
        ...,
        description="Must be true to execute deletion -- safety gate to prevent accidental deletes",
    )
    expected_revision: str | None = Field(
        default=None,
        description=(
            "Optional revision token from a prior read (metadata.revision). If given and the file's "
            "current revision doesn't match, the delete is rejected with a conflict."
        ),
        max_length=100,
    )


class VaultSearchInput(BaseModel):
    """Full-text search across vault files."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(
        ...,
        description="Search string to find in file contents",
        min_length=1,
        max_length=200,
    )
    path_prefix: str | None = Field(
        default=None,
        description="Limit search to files under this directory prefix",
        max_length=500,
    )
    file_pattern: str = Field(
        default="*.md",
        description="Glob pattern for files to search (e.g. '*.md', '*.canvas')",
        max_length=50,
    )
    max_results: int = Field(
        default=DEFAULT_SEARCH_RESULTS,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        description="Maximum number of matching files to return",
    )
    context_lines: int = Field(
        default=CONTEXT_LINES,
        ge=0,
        le=10,
        description="Number of lines of context to show around each match",
    )


class VaultSearchFrontmatterInput(BaseModel):
    """Search vault files by YAML frontmatter field values."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    field: str = Field(
        ...,
        description="Frontmatter field name to search (e.g. 'status', 'tags', 'publish-date')",
        min_length=1,
        max_length=100,
    )
    value: str = Field(
        default="",
        description="Value to match against; ignored when match_type is 'exists'",
        max_length=200,
    )
    match_type: Literal["exact", "contains", "exists"] = Field(
        default="exact",
        description="How to match: 'exact' for equality, 'contains' for substring, 'exists' to check field presence",
    )
    path_prefix: str | None = Field(
        default=None,
        description="Limit search to files under this directory prefix",
        max_length=500,
    )
    max_results: int = Field(
        default=DEFAULT_SEARCH_RESULTS,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        description="Maximum number of matching files to return",
    )


class VaultBatchReadInput(BaseModel):
    """Read multiple vault files in a single request."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    paths: list[str] = Field(
        ...,
        description="List of relative paths to read",
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )
    include_content: bool = Field(
        default=True,
        description="If false, return metadata only (frontmatter, size) without file body",
    )
    force: bool = Field(
        default=False,
        description="If true, bypass read_policy: section-only check for all files in the batch",
    )


class VaultBatchFrontmatterUpdateInput(BaseModel):
    """Update YAML frontmatter on multiple files in one request."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    updates: list[dict] = Field(
        ...,
        description=(
            "List of updates, each a dict with 'path' (str), 'fields' (dict of key-value pairs to set), "
            "and optionally 'expected_revision' (str, from a prior read's metadata.revision) to reject "
            "the update as a conflict if the file has changed since"
        ),
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )

    @field_validator("updates")
    @classmethod
    def validate_updates(cls, v: list[dict]) -> list[dict]:
        for i, item in enumerate(v):
            if "path" not in item or not isinstance(item["path"], str):
                raise ValueError(f"updates[{i}] must contain a 'path' key with a string value")
            if "fields" not in item or not isinstance(item["fields"], dict):
                raise ValueError(f"updates[{i}] must contain a 'fields' key with a dict value")
        return v


class VaultPatchSectionInput(BaseModel):
    """Replace the content of a single markdown section without rewriting the entire file."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path from vault root",
        min_length=1,
        max_length=500,
    )
    section: str = Field(
        ...,
        description="Exact heading text to target, e.g. '## Live Matters'",
        min_length=1,
        max_length=200,
    )
    content: str = Field(
        ...,
        description="Replacement content for that section (not including the heading line itself)",
        max_length=MAX_CONTENT_SIZE,
    )
    expected_revision: str | None = Field(
        default=None,
        description=(
            "Optional revision token from a prior read (metadata.revision). If given and the file's "
            "current revision doesn't match, the patch is rejected with a conflict."
        ),
        max_length=100,
    )


class VaultAppendInput(BaseModel):
    """Append content to a vault file without rewriting the whole file."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path from vault root",
        min_length=1,
        max_length=500,
    )
    content: str = Field(
        ...,
        description="Content to append to the file",
        max_length=MAX_CONTENT_SIZE,
    )
    ensure_newline: bool = Field(
        default=True,
        description="If true, ensure a blank line separator before the appended content",
    )
    expected_revision: str | None = Field(
        default=None,
        description=(
            "Optional revision token from a prior read (metadata.revision). If given and the file's "
            "current revision doesn't match, the append is rejected with a conflict."
        ),
        max_length=100,
    )


class VaultStrReplaceInput(BaseModel):
    """Replace a unique string in a vault file with another string."""

    model_config = ConfigDict(str_strip_whitespace=False, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path from vault root",
        min_length=1,
        max_length=500,
    )
    old_str: str = Field(
        ...,
        description="Exact string to find — must appear exactly once in the file",
        min_length=1,
        max_length=MAX_CONTENT_SIZE,
    )
    new_str: str = Field(
        ...,
        description="Replacement string (empty string to delete)",
        max_length=MAX_CONTENT_SIZE,
    )
    regex: bool = Field(
        default=False,
        description="If true, treat old_str as a Python regex pattern (must match exactly once)",
    )
    expected_revision: str | None = Field(
        default=None,
        description=(
            "Optional revision token from a prior read (metadata.revision). If given and the file's "
            "current revision doesn't match, the replace is rejected with a conflict."
        ),
        max_length=100,
    )


class VaultBatchWriteInput(BaseModel):
    """Write multiple files in a single call."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    files: list[dict] = Field(
        ...,
        description=(
            "List of files to write. Each item must have 'path' (str) and 'content' (str); "
            "optionally 'create_dirs' (bool, default true) and 'expected_revision' (str, from a prior "
            "read's metadata.revision) to reject the write as a conflict if the file has changed since."
        ),
        min_length=1,
        max_length=20,
    )

    @field_validator("files")
    @classmethod
    def validate_files(cls, v: list[dict]) -> list[dict]:
        for i, item in enumerate(v):
            if "path" not in item or not isinstance(item["path"], str):
                raise ValueError(f"files[{i}] must contain a 'path' key with a string value")
            if "content" not in item or not isinstance(item["content"], str):
                raise ValueError(f"files[{i}] must contain a 'content' key with a string value")
        return v


class VaultReadSectionInput(BaseModel):
    """Read a single markdown section by heading name."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path from vault root",
        min_length=1,
        max_length=500,
    )
    section: str = Field(
        ...,
        description="Heading text to match (case-insensitive, without '#' prefix)",
        min_length=1,
        max_length=200,
    )


class VaultBatchDeleteInput(BaseModel):
    """Delete multiple files in one call."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    paths: list[str] = Field(
        ...,
        description="File paths to delete (moved to .trash/)",
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )
    confirm: bool = Field(
        default=False,
        description="Must be true to execute deletions -- safety gate to prevent accidental deletes",
    )
    expected_revisions: dict[str, str] | None = Field(
        default=None,
        description=(
            "Optional map of path -> revision token (from a prior read's metadata.revision). Paths "
            "present in this map are rejected as a conflict if their current revision doesn't match; "
            "paths omitted from the map are deleted unprotected, as before this parameter existed."
        ),
    )


class VaultBatchStrReplaceInput(BaseModel):
    """Replace unique strings in multiple files in one call."""

    model_config = ConfigDict(str_strip_whitespace=False, extra="forbid")

    replacements: list[dict] = Field(
        ...,
        description=(
            "List of replacements. Each item must have 'path' (str), 'old_str' (str), 'new_str' (str); "
            "optionally 'regex' (bool, default false) and 'expected_revision' (str, from a prior read's "
            "metadata.revision) to reject the replacement as a conflict if the file has changed since."
        ),
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )

    @field_validator("replacements")
    @classmethod
    def validate_replacements(cls, v: list[dict]) -> list[dict]:
        for i, item in enumerate(v):
            if "path" not in item or not isinstance(item["path"], str):
                raise ValueError(f"replacements[{i}] must contain a 'path' key with a string value")
            if "old_str" not in item or not isinstance(item["old_str"], str):
                raise ValueError(f"replacements[{i}] must contain an 'old_str' key with a string value")
            if "new_str" not in item or not isinstance(item["new_str"], str):
                raise ValueError(f"replacements[{i}] must contain a 'new_str' key with a string value")
        return v


class VaultRecentChangesInput(BaseModel):
    """Return vault .md files modified after a given ISO datetime."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    since: str = Field(
        ...,
        description="ISO 8601 datetime (e.g. '2026-05-29T00:00:00Z') — return files modified after this",
        min_length=1,
        max_length=50,
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Maximum number of files to return",
    )


class VaultStatsInput(BaseModel):
    """Return vault-wide aggregate statistics."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")


class VaultSessionStartInput(BaseModel):
    """Bundle session-start data in one call."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    since: str | None = Field(
        default=None,
        description="ISO 8601 datetime — return recent changes after this. Defaults to 7 days ago.",
        max_length=50,
    )


class VaultClientContextInput(BaseModel):
    """Return scoped session context for a single client."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    client: str = Field(
        ...,
        description="Client surname or partial name — matched against Clients/ filenames (case-insensitive substring; fuzzy fallback)",
        min_length=1,
        max_length=200,
    )
    include_hot: bool = Field(
        default=True,
        description="If true, include the full content of Skills/hot.md in the response",
    )
    include_instructions: bool = Field(
        default=False,
        description="If true, also return Lending-Analyst-Project-Instructions.md",
    )


class VaultEntityInput(BaseModel):
    """Look up a vault entity (client/team/partner) by name or alias."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str = Field(
        ...,
        description="Entity name, alias, or partial name to look up (case-insensitive, fuzzy)",
        min_length=1,
        max_length=200,
    )
    max_backlinks: int = Field(
        default=15,
        ge=1,
        le=50,
        description="Maximum number of backlink mentions to return for a matched entity",
    )


class VaultQueryInput(BaseModel):
    """Fused hybrid search: ripgrep leg + semantic leg, merged with RRF + temporal decay."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(
        ...,
        description="Search query — natural language or keywords",
        min_length=1,
        max_length=500,
    )
    top_k: int = Field(
        default=8,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        description="Maximum number of fused results to return",
    )
    path_prefix: str | None = Field(
        default=None,
        description="Limit results to files under this directory prefix",
        max_length=500,
    )
    include_archive: bool = Field(
        default=False,
        description="If true, include files under _Archive/ and .trash/ (excluded by default)",
    )
    decay: bool = Field(
        default=True,
        description="If true, apply temporal decay to the fused score based on file age",
    )


class VaultAnswerContextInput(BaseModel):
    """One-call pre-flight bundle: vault_query + hot.md files + staleness warnings."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(
        ...,
        description="The question to answer from the vault",
        min_length=1,
        max_length=500,
    )
    top_k: int = Field(
        default=6,
        ge=1,
        le=MAX_SEARCH_RESULTS,
        description="Maximum number of fused vault_query results to include",
    )


class BOBuildSpecInput(BaseModel):
    """One typed Build Orchestrator build spec -- never raw schedule YAML.

    extra="allow" is the lag-proof intake: a later additive BO schema field
    must reach the authoring-contract adapter instead of being rejected here
    before validation. Declared fields below advertise the current contract
    surface in the MCP schema. Unknown names still fail closed at projection
    unless the live adapter source itself names them. extra="forbid" remains
    on the outer create/chain/activate models so caller-selected `mode` and
    raw YAML cannot sneak onto mutation paths.
    """

    model_config = ConfigDict(str_strip_whitespace=True, extra="allow")

    build_id: str = Field(
        ...,
        description="Lowercase-hyphenated build id; must match the generated spec filename stem",
        min_length=1,
        max_length=200,
    )
    title: str = Field(..., description="Human-readable build title", min_length=1, max_length=300)
    body_markdown: str = Field(
        ...,
        description=(
            "Spec body markdown. The mandatory /tmp/cc-summary-{build_id}.txt completion instruction is "
            "auto-appended if not already present."
        ),
        min_length=1,
        max_length=MAX_CONTENT_SIZE,
    )
    description: str | None = Field(default=None, description="Schedule entry description", max_length=1000)
    run_when: str | None = Field(
        default=None, description="Schedule entry run_when, e.g. 'no deps — dispatch immediately'", max_length=300
    )
    tier: str = Field(..., description="One of: simple, lean, dev, critical", max_length=50)
    project: str = Field(
        ...,
        description=(
            "Execution project name -- must have a config.yaml projects: entry with a resolvable repo_dir. "
            "Kept distinct from any 'program' label; never guessed."
        ),
        max_length=200,
    )
    program: str | None = Field(
        default=None,
        description="Optional program metadata (e.g. a multi-repo initiative name); never used as the execution project",
        max_length=200,
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="Build ids this build depends on -- may reference another build in the same request (forward reference) or an existing live build",
    )
    risk_domain: str | None = Field(default=None, max_length=100)
    blast_radius: str | None = Field(default=None, max_length=100)
    reversible: bool | None = Field(default=None)
    shadowable: bool | None = Field(default=None)
    capital_path: bool | None = Field(
        default=None,
        description="Deprecated pre-v5 risk-classification alias -- compatibility-only, never sufficient alone for a new spec",
    )
    engine: str | None = Field(
        default=None, description="One of: auto, cc, codex, cursor — vocabulary owned by the BO authoring contract",
        max_length=20,
    )
    work_role: str | None = Field(
        default=None,
        description="Optional schema-v14 work role (mechanical|executor|adviser|reviewer) — validated by the BO contract",
        max_length=50,
    )
    review_policy: str | None = Field(
        default=None,
        description="Optional schema-v17 review policy; 'auto' freezes a risk-weighted assurance floor — validated by the BO contract",
        max_length=50,
    )
    goal_id: str | None = Field(
        default=None,
        description="Schema-v15 durable goal id; must be declared together with goal_root_build_id and goal_completion",
        max_length=200,
    )
    goal_root_build_id: str | None = Field(
        default=None,
        description="Schema-v15 exact goal-root build id; must be declared together with goal_id and goal_completion",
        max_length=200,
    )
    goal_completion: bool | None = Field(
        default=None,
        description="Schema-v15 goal-completion authority flag; must be declared together with goal_id and goal_root_build_id",
    )
    claude_model: str | None = Field(
        default=None,
        description="Optional explicit Claude model pin; valid only with engine=cc — validated by the BO contract",
        max_length=100,
    )
    codex_model: str | None = Field(
        default=None,
        description="Optional explicit Codex model pin (gpt-5.6-sol|gpt-6-astra); valid only with engine=codex — validated by the BO contract",
        max_length=100,
    )
    codex_reasoning_effort: str | None = Field(
        default=None,
        description="Optional Codex reasoning effort (medium|high|xhigh); valid only with engine=codex — validated by the BO contract",
        max_length=20,
    )
    windows_gui_backend: str | None = Field(
        default=None,
        description="Optional Codex Windows GUI backend (edge_browser|computer_use) — validated by the BO contract",
        max_length=50,
    )
    execution_context: dict | None = Field(
        default=None,
        description="Optional schema-v8 execution context ({type: project}|{type: scratch}) — validated by the BO contract",
    )
    adviser_authority: dict | None = Field(
        default=None,
        description="Optional schema-v16 exact adviser permit; omission is default-zero — validated by the BO contract",
    )
    tags: list[str] | None = Field(default=None)
    status: str = Field(default="ready", description="'ready' (dispatch-eligible) or 'proposed'", max_length=20)
    completion_contract: dict | None = Field(default=None)
    deployment_intent: str | None = Field(
        default=None,
        description="One of: deferred, not_applicable, required -- exact vocabulary owned by the BO authoring contract, never validated here",
        max_length=50,
    )
    resources: list[dict] | None = Field(
        default=None,
        description="BO resource claims (e.g. [{'id': 'repo:name', 'mode': 'exclusive'}]) -- shape/semantics owned by the BO authoring contract, never validated here",
    )
    review_gate: dict | None = Field(
        default=None,
        description="BO review-gate block (artifact_path, required_verdict, required_status, etc.) -- shape/semantics owned by the BO authoring contract, never validated here",
    )
    notes: str | None = Field(default=None, max_length=2000)
    created: str | None = Field(default=None, max_length=50)


class BOValidateBuildGraphInput(BaseModel):
    """Read-only preflight: validate a proposed BO build graph, no writes ever."""

    model_config = ConfigDict(extra="forbid")

    builds: list[BOBuildSpecInput] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)
    schedule_path: str = Field(
        ..., description="Vault-relative path to the schedule this graph would be appended to", min_length=1, max_length=500
    )
    mode: Literal["strict_new", "compat_existing"] = Field(default="strict_new")


class BOCreateBuildInput(BaseModel):
    """Structured single-build create. Always validated strict_new -- compat_existing
    is a read-only audit mode and is deliberately not selectable on a create/mutation path
    (codex-review-bo-authoring-contract-v1, B3)."""

    model_config = ConfigDict(extra="forbid")

    build: BOBuildSpecInput
    schedule_path: str = Field(
        ..., description="Vault-relative path to an EXISTING schedule file to append to", min_length=1, max_length=500
    )

    request_id: str | None = Field(default=None, min_length=1, max_length=200)
    wait: bool = Field(default=True, strict=True)
    dry_run: bool = Field(default=False, strict=True)


class BOCreateChainInput(BaseModel):
    """Structured same-project multi-build chain create, including forward references.
    Always validated strict_new -- see BOCreateBuildInput."""

    model_config = ConfigDict(extra="forbid")

    builds: list[BOBuildSpecInput] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)
    schedule_path: str = Field(
        ..., description="Vault-relative path to an EXISTING schedule file to append to", min_length=1, max_length=500
    )

    request_id: str | None = Field(default=None, min_length=1, max_length=200)
    wait: bool = Field(default=True, strict=True)
    dry_run: bool = Field(default=False, strict=True)


class BOAuthorFeatureInput(BaseModel):
    """Model-neutral feature formula; routing preferences use BO validation."""
    model_config = ConfigDict(extra="forbid")
    feature_id: str = Field(..., min_length=1, max_length=180, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: str = Field(..., min_length=1, max_length=300)
    project: str = Field(..., min_length=1, max_length=200)
    what_this_means: str = Field(..., min_length=1, max_length=MAX_CONTENT_SIZE)
    probes: str = Field(..., min_length=1, max_length=MAX_CONTENT_SIZE)
    scope: str = Field(..., min_length=1, max_length=MAX_CONTENT_SIZE)
    proof: str = Field(..., min_length=1, max_length=MAX_CONTENT_SIZE)
    out_of_scope: str = Field(..., min_length=1, max_length=MAX_CONTENT_SIZE)
    risk_domain: str = Field(..., min_length=1, max_length=100)
    blast_radius: str = Field(..., min_length=1, max_length=100)
    reversible: bool = Field(..., strict=True)
    shadowable: bool = Field(..., strict=True)
    commit_prefix: str = Field(..., min_length=1, max_length=100)
    deploy_canaries: list[Annotated[str, Field(strict=True, min_length=1, max_length=4000)]] | None = Field(
        default=None, max_length=50, description="Optional extra deployment checks, rendered as numbered canaries before publication",
    )
    model_preferences: dict | None = None
    schedule_path: str | None = Field(default=None, min_length=1, max_length=500)
    request_id: str | None = Field(default=None, min_length=1, max_length=200)
    wait: bool = Field(default=True, strict=True)
    dry_run: bool = Field(default=False, strict=True)


class BOActivateExistingSpecInput(BaseModel):
    """Activate one already-written inert spec onto an existing schedule.

    Identity-only: no raw YAML, no schedule-entry dict, no DB mutation. If
    spec_path is supplied it must equal the canonical specs/{build_id}.md path.
    Always validated strict_new -- see BOCreateBuildInput.
    """

    model_config = ConfigDict(extra="forbid")

    build_id: str = Field(
        ...,
        description="Build id of an already-written spec to activate; canonical spec path is derived from this id",
        min_length=1,
        max_length=200,
    )
    schedule_path: str = Field(
        ..., description="Vault-relative path to an EXISTING schedule file to append to", min_length=1, max_length=500
    )
    spec_path: str | None = Field(
        default=None,
        description="Optional vault-relative spec path; if given, must match Personal/Build Orchestrator/specs/{build_id}.md",
        min_length=1,
        max_length=500,
    )


class VaultReadSmartInput(BaseModel):
    """Read only the relevant sections of a large file by semantic similarity."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    path: str = Field(
        ...,
        description="Relative path from vault root",
        min_length=1,
        max_length=500,
    )
    query: str = Field(
        ...,
        description="Natural language question to answer from this file",
        min_length=1,
        max_length=500,
    )
    max_sections: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Maximum number of sections to return",
    )
