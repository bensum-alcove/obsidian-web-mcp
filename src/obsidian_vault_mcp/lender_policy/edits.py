"""Validate and publish lender policy metadata and Alcove notes."""

import os
import re
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ruamel.yaml.scalarstring import DoubleQuotedScalarString, SingleQuotedScalarString

from . import format, writer
from .. import config, vault
from ..access_context import access_context
from ..frontmatter_safe import parse_frontmatter, update_frontmatter_fields
from ..tool_profiles import PROFILES, log_refusal

META_TOOL = "policy_base_update_meta"
ANNOTATION_TOOL = "policy_annotation_write"
META_FIELDS = {
    "status", "effective_to", "superseded_by", "replaced_by", "amended_by",
    "last_verified", "verified_how", "client_applications", "read_policy",
}
BASE_STATUSES = {
    "Chapters": {"current", "quarantined", "superseded", "withdrawn", "replaced-by-recapture"},
    "Notices": {"pending", "active", "absorbed", "expired", "rejected"},
}
NOTE_STATUSES = {
    "draft", "active", "needs-revalidation", "expired", "withdrawn", "contradicted", "absorbed", "orphaned",
}
STALE_STATUSES = {"needs-revalidation", "orphaned", "absorbed", "withdrawn"}
REQUIRED = ("kind", "authority", "lender", "lender_code", "brands", "base_ref", "stance", "summary", "review_by", "status")
TIER_FIELDS = {
    "A1": ("confirmed_by", "confirmed_role", "confirmed_date", "confirmation_method", "evidence", "evidence_quote"),
    "A2": ("deal_refs", "deal_outcome", "evidence"),
    "A3": ("approved_by_alcove", "approved_date"),
    "A4": (),
}
FOLDERS = {
    "interpretation": "Interpretations",
    "exception-pathway": "Exceptions",
    "exception-outcome": "Outcomes",
    "credit-override": "Outcomes",
    "exception-declined": "Outcomes",
    "bdm-answer": "BDM-Log",
}
DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
WIKILINK = r"\[\[([^\[\]#|]+)(?:\|[^\[\]\n]+)?\]\]"
NO_EXCEPTIONS = re.compile(r"\b(?:(?:credit )?exceptions are not permitted|no exceptions are permitted)\b", re.I)
QUOTED = (DoubleQuotedScalarString, SingleQuotedScalarString)
BRISBANE = ZoneInfo("Australia/Brisbane")


def _string(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value


def _choice(value, choices, field: str) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"Invalid {field}")
    return value


def _date(value, field: str, *, quoted: bool = False) -> None:
    if not isinstance(value, QUOTED if quoted else str) or not re.fullmatch(DATE, value):
        raise ValueError(f"{field} must be {'a quoted' if quoted else 'a'} YYYY-MM-DD date")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} is not a calendar date") from exc


def _strings(value, field: str, *, required: bool = False) -> None:
    if not isinstance(value, list) or (required and not value):
        raise ValueError(f"{field} must be {'a non-empty' if required else 'a'} list")
    for item in value:
        _string(item, field)


def _document(content: str):
    document = parse_frontmatter(content)
    if document is None:
        raise ValueError("Lender policy files require YAML frontmatter")
    return document


def _target(value, field: str, *, search: tuple[Path, ...] = (), wikilink: bool = False) -> Path:
    text = _string(value, field)
    link = re.fullmatch(WIKILINK, text)
    if wikilink and not link:
        raise ValueError(f"{field} must be a wikilink to an existing note")
    target = link[1] if link else text
    for component in target.split("/"):
        writer.path_component(component)
    if not target.endswith(".md"):
        target += ".md"
    vault_root = config.VAULT_PATH.resolve()
    if "/" in target:
        paths = [vault_root / target]
    elif search:
        paths = [folder / target for folder in search]
    else:
        exact = vault_root / target
        paths = [exact] if exact.is_file() else [
            item for item in vault_root.rglob("*.md")
            if item.name == target and not any(part.startswith(".") for part in item.relative_to(vault_root).parts)
        ]
    paths = [writer.exact_vault_path(item.relative_to(vault_root).as_posix()) for item in paths if item.is_file()]
    if len(paths) != 1:
        raise ValueError(f"{field} must resolve to one existing note")
    return paths[0]


def _policy_path(path: str) -> tuple[Path, tuple[str, ...]]:
    file = writer.exact_vault_path(path)
    root = writer.exact_vault_path(config.LENDER_POLICY_ROOT)
    if file.suffix != ".md" or not file.is_relative_to(root):
        raise ValueError("Expected a Markdown file inside the lender policy root")
    parts = file.relative_to(root).parts
    if len(parts) != 4 or not (root / parts[0]).is_dir():
        raise ValueError("Expected a note in an existing lender folder")
    return file, parts


def _principal(tool: str):
    identity = access_context.get()
    if identity is None or tool not in PROFILES.get(identity.profile, ()):
        raise ValueError("Tool not available to this client")
    if tool == ANNOTATION_TOOL and (configured := os.environ.get("LENDER_POLICY_ALCOVE_WRITERS")) is not None:
        if identity.principal_id not in {part.strip() for part in configured.split(",") if part.strip()}:
            raise ValueError("Principal is outside LENDER_POLICY_ALCOVE_WRITERS")
    return identity


def _single_line(value, field: str) -> str:
    value = _string(value, field)
    if len(value.splitlines()) != 1 or value.splitlines()[0] != value:
        raise ValueError(f"{field} must be a single line")
    return value.strip()


def _snapshot(path: str, expected_revision: str) -> tuple[str | None, str]:
    try:
        content, metadata = vault.read_file(path)
        revision = metadata["revision"]
    except FileNotFoundError:
        content, revision = None, vault.REVISION_ABSENT
    if revision != expected_revision:
        raise vault.RevisionConflictError(path, expected_revision, revision)
    return content, revision


def _write(path: str, content: str, *, tool: str, signed_as: str, principal: str,
           revision: str, action: str, detail: str = "", root: str | None = None) -> dict:
    log_path = f"{root if root is not None else config.LENDER_POLICY_ROOT}/_log.md"
    created, size = vault.write_file_atomic(
        path, content, tool=tool, actor=principal, expected_revision=revision, strict_revision=True,
    )
    stamp = datetime.now(BRISBANE).strftime("%Y-%m-%d %H:%M AEST")
    cells = [stamp, signed_as, principal, action, path]
    if detail:
        cells.append(detail)
    line = " | ".join(re.sub(r"[|\r\n]", " ", cell) for cell in cells)
    result = {"path": path, "created": created, "updated": not created, "size": size}
    try:
        vault.write_file_atomic(log_path, line + "\n", tool="vault_append", actor=principal, append_line=True)
    except (ValueError, OSError, TimeoutError) as exc:
        result["warning"] = f"File committed. Lender policy log append failed: {exc}"
    return result


def _validate_meta(updates: dict, folder: str) -> None:
    if not updates or updates.keys() - META_FIELDS:
        raise ValueError("Expected updates to allowed Base metadata fields only")
    for field, value in updates.items():
        if field == "status":
            _choice(value, BASE_STATUSES[folder], field)
        elif field in {"effective_to", "last_verified"} and value is not None:
            _date(value, field)
        elif field in {"superseded_by", "replaced_by"} and value is not None:
            _target(value, field)
        elif field == "client_applications":
            _strings(value, field)
            for entry in value:
                match = re.fullmatch(rf"({WIKILINK}) \(({DATE})\)", entry)
                if not match:
                    raise ValueError("client_applications entries must be [[note]] (YYYY-MM-DD)")
                _target(match[1], field, wikilink=True)
                _date(match[3], field)
        elif field == "amended_by":
            _strings(value, field)
        elif field == "verified_how" and value is not None:
            _single_line(value, field)
        elif field == "read_policy" and value is not None:
            _choice(value, {"section-only"}, field)


def update_base_meta(path: str, updates: dict, signed_as: str, reason: str, expected_revision: str) -> dict:
    _, parts = _policy_path(path)
    if parts[1] != "Base" or parts[2] not in BASE_STATUSES:
        raise ValueError("Expected a Base chapter or notice")
    principal = _principal(META_TOOL).principal_id
    signed_as, reason = _single_line(signed_as, "signed_as"), _string(reason, "reason")
    audit = {
        "updated": datetime.now(BRISBANE).date().isoformat(),
        "last_edited_by": f"{signed_as} ({principal})", "last_edit_note": reason,
    }
    return _update_base_meta(path, parts[2], updates, signed_as, principal, reason, expected_revision, audit)


def _update_base_meta(
    path: str, folder: str, updates: dict, signed_as: str, principal: str, reason: str,
    expected_revision: str, audit: dict, *, root: str | None = None,
) -> dict:
    _validate_meta(updates, folder)
    original, revision = _snapshot(path, expected_revision)
    if original is None:
        raise ValueError("Expected an existing Base chapter or notice")
    document = _document(original)
    edited = update_frontmatter_fields(document, {**updates, **audit})
    if _document(edited).body.encode("utf-8") != document.body.encode("utf-8"):
        raise ValueError("Base body bytes would change")
    return _write(path, edited, tool=META_TOOL, signed_as=signed_as, principal=principal,
                  revision=revision, action="base metadata update", detail=reason, root=root)


def _require_fields(data, fields, label: str = "") -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{label or 'Frontmatter'} must be a mapping")
    for key in fields:
        if key not in data or data[key] in (None, "", []):
            raise ValueError(f"Missing required field {label}{key}")


def _validate_note_meta(meta) -> None:
    _require_fields(meta, REQUIRED)
    _choice(meta["kind"], FOLDERS, "kind")
    tier = _choice(meta["authority"], TIER_FIELDS, "authority")
    _choice(meta["status"], NOTE_STATUSES, "status")
    _choice(meta["stance"], {"clarifies", "fills-gap", "departs-from-base"}, "stance")
    for field in ("summary", "lender", "lender_code"):
        _single_line(meta[field], field)
    if not re.fullmatch(r"[A-Z0-9]+", meta["lender_code"]):
        raise ValueError("Invalid lender_code")
    _strings(meta["brands"], "brands", required=True)
    _require_fields(meta, TIER_FIELDS[tier])
    for field in ("review_by", "confirmed_date", "approved_date", "expires", "created", "updated"):
        if meta.get(field) is not None:
            _date(meta[field], field, quoted=True)
    if meta.get("validity") is not None:
        if not isinstance(meta["validity"], dict):
            raise ValueError("validity must be a mapping")
        if meta["validity"].get("last_checked") is not None:
            _date(meta["validity"]["last_checked"], "validity.last_checked", quoted=True)
    if tier == "A1":
        _string(meta["confirmed_by"], "confirmed_by")
        _choice(meta["confirmed_role"], {"BDM", "credit assessor", "credit manager", "BDM manager"}, "confirmed_role")
        _choice(meta["confirmation_method"], {"email", "approval-doc"}, "confirmation_method")
        _strings(meta["evidence"], "evidence", required=True)
        _string(meta["evidence_quote"], "evidence_quote")
    elif tier == "A2":
        _strings(meta["deal_refs"], "deal_refs", required=True)
        _choice(meta["deal_outcome"], {"approved-with-exception", "approved-by-credit-override", "declined"}, "deal_outcome")
        _strings(meta["evidence"], "evidence", required=True)
    elif tier == "A3":
        _choice(meta["approved_by_alcove"], {"Ben"}, "approved_by_alcove")


def _anchor(meta, lender: Path) -> dict:
    reference = meta["base_ref"]
    _require_fields(reference, ("file", "section", "section_hash", "quote"), "base_ref.")
    folders = (lender / "Base" / "Chapters", lender / "Base" / "Notices")
    base = _target(reference["file"], "base_ref.file", search=folders)
    if base.parent not in folders:
        raise ValueError("base_ref.file must be a Base chapter or notice for this lender")
    section_id = _string(reference["section"], "base_ref.section")
    if not (section := format.find_section(base.read_text(encoding="utf-8"), section_id)):
        raise ValueError("base_ref.section does not exist")
    digest = _string(reference["section_hash"], "base_ref.section_hash")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Invalid base_ref.section_hash")
    if meta["status"] not in STALE_STATUSES and (
        digest != section["hash"] or digest != format.section_hash(section["text"])
    ):
        raise ValueError("base_ref.section_hash does not match the Base section")
    text, quote = (
        format.normalise("\n".join(line for line in value.splitlines() if not format.TABLE_MARKER_PATTERN.fullmatch(line)))
        for value in (section["text"], _string(reference["quote"], "base_ref.quote"))
    )
    if not quote or quote not in text:
        raise ValueError("base_ref.quote does not appear in the Base section")
    if (
        meta["authority"] == "A1" and meta["stance"] == "departs-from-base"
        and NO_EXCEPTIONS.search(text) and meta.get("confirmed_role") not in {"credit assessor", "credit manager"}
    ):
        raise ValueError("A credit assessor or credit manager must confirm departures from a no-exceptions clause")
    return section


def _filename(meta, name: str, section: dict) -> None:
    prefix = re.escape(meta["lender_code"])
    folder = FOLDERS[meta["kind"]]
    slug = r"[^\W_]+(?:-[^\W_]+)*"
    if folder in {"Interpretations", "Exceptions"}:
        mark = "INT" if folder == "Interpretations" else "EXC"
        match = re.fullmatch(rf"{re.escape(section['sid'])}-{mark}-{slug}\.md", name)
    else:
        mark = "OUT" if folder == "Outcomes" else "BDM"
        match = re.fullmatch(rf"{prefix}-{mark}-({DATE})-{slug}\.md", name)
        if match:
            _date(match[1], "filename date")
    if not match:
        raise ValueError("Annotation filename does not match its kind and Base reference")


def _history_span(body: str) -> tuple[int, int]:
    lines = body.splitlines()
    if not lines or not lines[0].startswith("# ") or not lines[0][2:].strip():
        raise ValueError("Annotation must begin with a top-level heading")
    banner = next((line for line in lines[1:] if line.strip()), "")
    if not banner.startswith("> ALCOVE NOTE — NOT LENDER POLICY."):
        raise ValueError("Annotation must include the Alcove note banner after its heading")
    history = None
    end = len(lines)
    fence = ""
    in_comment = False
    for index, line in enumerate(lines):
        if not in_comment:
            previous = fence
            fence = format.fence_at(line, fence)
            if previous or fence:
                continue
        if in_comment:
            _, closing, line = line.partition("-->")
            if not closing:
                continue
            in_comment = False
        line = format.COMMENTS.sub("", line)
        line, opening, _ = line.partition("<!--")
        in_comment = bool(opening)
        if line.rstrip() == "## History":
            if history is not None:
                raise ValueError("Annotation must have one History section")
            history = index + 1
        elif history is not None and end == len(lines) and line.startswith(("# ", "## ")):
            end = index
    if history is None:
        raise ValueError("Annotation must contain ## History")
    return history, end


def _history(body: str) -> list[str]:
    start, end = _history_span(body)
    return body.splitlines()[start:end]


def write_annotation(path: str, content: str, signed_as: str, expected_revision: str) -> dict:
    principal = _principal(ANNOTATION_TOOL).principal_id
    signed_as = _single_line(signed_as, "signed_as")
    _, parts = _policy_path(path)
    lender, layer, folder, name = parts
    if layer != "Alcove" or folder not in FOLDERS.values():
        raise ValueError("Expected a Markdown note in a lender's Alcove annotation folder")
    if len(content.encode("utf-8")) > config.MAX_CONTENT_SIZE:
        raise ValueError("Annotation content exceeds MAX_CONTENT_SIZE")
    document = _document(content)
    meta = document.metadata
    _validate_note_meta(meta)
    if folder != FOLDERS[meta["kind"]] or lender != meta["lender"]:
        raise ValueError("Annotation lender and kind must match the target folder")
    section = _anchor(meta, config.VAULT_PATH.resolve() / config.LENDER_POLICY_ROOT / lender)
    if not section["sid"].startswith(meta["lender_code"] + "-"):
        raise ValueError("Annotation lender_code must match its Base reference")
    _filename(meta, name, section)
    history = _history(document.body)
    previous, revision = _snapshot(path, expected_revision)
    if previous is not None:
        old = _history(_document(previous).body)
        if history[:len(old)] != old or not any(line.strip() for line in history[len(old):]):
            raise ValueError("History is append-only and needs a new entry")
    return _write(path, content, tool=ANNOTATION_TOOL, signed_as=signed_as, principal=principal,
                  revision=revision, action="annotation write", detail=meta["kind"])


VALIDATOR_NAME = "Lender Policy Validator"
VALIDATOR_PRINCIPAL = "lender-policy-validator"
VALIDATOR_NOTE_FIELDS = {
    "status", "validity.last_checked", "validity.result", "base_ref.file", "base_ref.base_version",
}
VALIDITY_RESULTS = {"section-unchanged", "section-changed", "quote-removed", "section-missing"}


def apply_validation(path: str, root: str | None, updates: dict, reason: str, expected_revision: str) -> dict:
    """Publish a validator-only patch through the same guard and revision checks."""
    # The validator is a local CLI. Nothing on the MCP surface can select this
    # actor or this restricted edit operation.
    from . import read_data

    policy_root = read_data.policy_root(root)
    root_name = read_data.relative(policy_root)
    file = writer.exact_vault_path(path)
    parts = file.relative_to(policy_root).parts if file.is_relative_to(policy_root) else ()
    if len(parts) != 4 or file.suffix != ".md":
        raise ValueError("Validator target is outside the lender policy folders")
    reason = _single_line(reason, "reason")
    if parts[1:3] == ("Base", "Notices") and updates == {"status": "expired"}:
        return _update_base_meta(
            path, "Notices", updates, VALIDATOR_NAME, VALIDATOR_PRINCIPAL, reason, expected_revision, {}, root=root_name,
        )
    if parts[1] != "Alcove" or parts[2] not in FOLDERS.values() or not updates or updates.keys() - VALIDATOR_NOTE_FIELDS:
        raise ValueError("Unexpected validator annotation patch")
    if "status" in updates:
        _choice(updates["status"], NOTE_STATUSES, "status")
    _date(updates["validity.last_checked"], "validity.last_checked")
    _choice(updates["validity.result"], VALIDITY_RESULTS, "validity.result")
    if "base_ref.file" in updates or "base_ref.base_version" in updates:
        read_data.reference_path(policy_root, updates.get("base_ref.file"),
                                 layer="Base", folders={"Chapters", "_Archive"}, lender=parts[0])
        _string(updates.get("base_ref.base_version"), "base_ref.base_version")

    original, revision = _snapshot(path, expected_revision)
    if original is None:
        raise ValueError("Expected an existing Alcove note")
    document = _document(original)
    if document.metadata.get("type") != "policy-annotation" or document.metadata.get("layer") != "alcove":
        raise ValueError("Expected an Alcove policy annotation")
    fields = {}
    for key, value in updates.items():
        parent, _, field = key.partition(".")
        if field:
            if parent not in fields:
                fields[parent] = deepcopy(document.metadata.get(parent) or {})
                if not isinstance(fields[parent], dict):
                    raise ValueError(f"Invalid annotation {parent}")
            fields[parent][field] = value
        else:
            fields[parent] = value

    # The anchor may have been changed or removed by a lender. The normal
    # annotation tool still requires a valid anchor on every caller edit.
    updated = update_frontmatter_fields(document, fields)
    header = updated[:len(updated) - len(document.body)]
    _, index = _history_span(document.body)
    lines = document.body.splitlines(keepends=True)
    before = "".join(lines[:index])
    after = "".join(lines[index:])
    separator = "" if before.endswith(("\n", "\r")) else document.newline
    timestamp = datetime.now(BRISBANE).strftime("%Y-%m-%d %H:%M AEST")
    history = f"- {timestamp} | {VALIDATOR_NAME} | {reason}"
    content = header + before + separator + history + document.newline + after
    if len(content.encode("utf-8")) > config.MAX_CONTENT_SIZE:
        raise ValueError("Annotation content exceeds MAX_CONTENT_SIZE")
    return _write(path, content, tool=ANNOTATION_TOOL, signed_as=VALIDATOR_NAME, principal=VALIDATOR_PRINCIPAL,
                  revision=revision, action="annotation validation", detail=reason, root=root_name)


def call(tool: str, path: str, signed_as: str, **kwargs) -> dict:
    """Report tool errors and audit refused writes through the existing log."""
    try:
        edit = update_base_meta if tool == META_TOOL else write_annotation
        return edit(path, signed_as=signed_as, **kwargs)
    except vault.RevisionConflictError as exc:
        log_refusal(access_context.get(), tool, rule="revision-conflict", signed_as=signed_as)
        return {"path": path, "error": str(exc), **vault.conflict_payload(exc)}
    except (ValueError, OSError, TimeoutError) as exc:
        log_refusal(access_context.get(), tool, rule="lender_policy_validation", signed_as=signed_as)
        return {"path": path, "error": str(exc)}
