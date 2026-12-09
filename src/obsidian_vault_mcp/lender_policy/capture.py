"""Validate, extract and publish a canonical chapter and its staged original."""

from datetime import date, datetime, timedelta, timezone
import json
import re
import unicodedata
from typing import Literal

import frontmatter
from pdfminer.psexceptions import PSException
from pdfplumber.utils.exceptions import PdfminerException
import yaml

from .. import config, vault
from ..access_context import access_context
from ..tools.write import vault_append
from .extract import SectionHint, extract_pdf
from .extract_html import extract_html
from .format import parse_chapter, render_chapter, section_hash
from .qa import second_reader_qa
from .source_store import read_staged, store_original
from .writer import create_base_file, exact_vault_path, path_component

_AEST = timezone(timedelta(hours=10), "AEST")
_CODE = re.compile(r"[A-Z0-9]+")
_POLICY_ID = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _date(value: str, field: str) -> str:
    try:
        if not _DATE.fullmatch(value):
            raise ValueError
        date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"invalid_date: {field} must be YYYY-MM-DD") from None
    return value


def _retrieval_time(value: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.utcoffset() is not None:
            return timestamp
    except ValueError:
        pass
    raise ValueError("invalid_retrieved_at: ISO 8601 timestamp with offset required")


def _change_report(previous: str, new_markdown: str, meta: dict, lender: str) -> dict:
    path = exact_vault_path(previous)
    allowed = {exact_vault_path(f"{lender}/Base/{folder}") for folder in ("Chapters", "_Archive")}
    if path.parent not in allowed or path.suffix != ".md":
        raise ValueError("invalid_supersedes_chapter")
    if not path.is_file():
        raise ValueError("supersedes_chapter_missing")
    old_markdown, _ = vault.read_file(previous)
    try:
        previous_meta = frontmatter.loads(old_markdown)
    except yaml.YAMLError:
        raise ValueError("invalid_supersedes_chapter") from None
    if any(previous_meta.get(field) != meta[field] for field in
           ("type", "layer", "lender_code", "policy_id")):
        raise ValueError("invalid_supersedes_chapter")
    old_sections = parse_chapter(old_markdown)
    if (not old_sections or len(old_sections) != previous_meta.get("sections", len(old_sections))
            or any(section_hash(section["text"]) != section["hash"] for section in old_sections)):
        raise ValueError("invalid_supersedes_chapter")
    old = {section["sid"]: section["hash"] for section in old_sections}
    new = {section["sid"]: section["hash"] for section in parse_chapter(new_markdown)}
    shared = new.keys() & old.keys()
    changed = [
        {"sid": sid, "old_hash": old[sid], "new_hash": new[sid]}
        for sid in sorted(shared) if old[sid] != new[sid]
    ]
    return {
        "changed": changed,
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "unchanged_count": len(shared) - len(changed),
    }


def _brand_patterns(manifest: str, lender_code: str) -> list[tuple[re.Pattern, str]]:
    path = exact_vault_path(manifest)
    if not path.exists():
        return []
    content, _ = vault.read_file(manifest)
    try:
        patterns = frontmatter.loads(content).get("brand_only_patterns", [])
        return [
            (re.compile(item["pattern"]), item["brand"] if _CODE.fullmatch(item["brand"]) else lender_code)
            for item in patterns
        ]
    except (TypeError, KeyError, re.error, yaml.YAMLError) as exc:
        raise ValueError("invalid_manifest_brand_only_patterns") from exc


def _append_capture_log(
    log: str, chapter: str, markdown: str, meta: dict, principal: str,
    *, report: dict | None = None, recovering: bool = False,
) -> str | None:
    # The path is the write-once capture's identity. Check it under the same
    # mutation lock as the append, even when optimistic concurrency is off.
    entry = re.compile(rb"(?m)^[^|\r\n]+ \| [^|\r\n]+ \| capture \| "
                       + re.escape(chapter.encode("utf-8")) + rb" \| ")
    try:
        if recovering and meta.get("supersedes"):
            # An already logged capture can be retried after its predecessor
            # has moved or changed. Recompute counts only to fill a missing entry.
            try:
                log_text, _ = vault.read_file(log)
            except FileNotFoundError:
                log_text = ""
            if entry.search(log_text.encode("utf-8")):
                return None
            root = log.rsplit("/", 1)[0]
            report = _change_report(meta["supersedes"], markdown, meta, f"{root}/{meta['lender']}")
        now = datetime.now(_AEST)
        actor = " ".join(meta["captured_by"].replace("|", " ").split())
        line = f"{now:%Y-%m-%d %H:%M} AEST | {actor} | capture | {chapter} | {meta['status']}"
        if report is not None:
            line += (f" | changed: {len(report['changed'])}, added: {len(report['added'])}, "
                     f"removed: {len(report['removed'])}, unchanged: {report['unchanged_count']}")
        for _ in range(3):
            result = json.loads(vault_append(
                log, line + "\n", atomic_line=True, actor=principal, append_unless=entry,
            ))
            if not result.get("conflict"):
                break
        return result.get("error")
    except (ValueError, OSError) as exc:
        return str(exc)


def _existing_capture(
    chapter: str, digest: str, log: str, principal: str, *, dry_run: bool,
) -> dict | None:
    path = exact_vault_path(chapter)
    if not path.exists():
        return None
    try:
        text, _ = vault.read_file(chapter)
        meta = frontmatter.loads(text).metadata
    except (OSError, UnicodeError, yaml.YAMLError):
        return {"error": "path_exists", "path": chapter}
    if meta.get("source_sha256") != digest:
        return {"error": "path_exists", "path": chapter}
    if (not dry_run and meta.get("type") == "lender-policy" and meta.get("layer") == "base"
            and meta.get("status") in ("current", "quarantined")
            and isinstance(meta.get("captured_by"), str)):
        problem = _append_capture_log(log, chapter, text, meta, principal, recovering=True)
        if problem:
            return {"error": f"log_append_failed: {problem}", "path": chapter}
    return {"error": "already_captured", "path": chapter}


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
) -> dict:
    """Capture verbatim policy text and QA results from a staged lender original.

    For PDFs, pass ordered {number, title} entries in sections_hint from the
    document's own contents or headings. Use an empty number for an unnumbered
    heading. PDFs without a matching section list are cited by page.
    PDF tables are kept as laid out, with a visible marker. HTML tables keep
    their source cell order.
    """
    try:
        root = config.LENDER_POLICY_ROOT
        if not exact_vault_path(root).is_dir():
            raise ValueError("lender_policy_root_missing")
        lender = f"{root}/{path_component(lender_folder)}"
        if not exact_vault_path(lender).is_dir():
            raise ValueError("lender_folder_missing")
        if not _CODE.fullmatch(lender_code) or not _POLICY_ID.fullmatch(policy_id):
            raise ValueError("invalid lender_code or policy_id")
        if doc_class not in {"credit-policy", "product-guide"}:
            raise ValueError("invalid_doc_class")
        if source_kind not in {"pdf", "html"}:
            raise ValueError("invalid_source_kind")
        if source_kind == "html" and sections_hint is not None:
            raise ValueError("sections_hint_requires_pdf")
        if (source_kind == "pdf" and not source_file.endswith(".pdf")) or any(char in source_file for char in "[]"):
            raise ValueError("invalid_source_file")
        path_component(source_file)
        if (not title.strip() or title.splitlines() != [title]
                or not signed_as.strip() or signed_as.splitlines() != [signed_as] or "|" in signed_as):
            raise ValueError("title and signed_as must be non-empty single lines")
        slug = re.sub(r"[\W_]+", "-", unicodedata.normalize("NFKC", title)).strip("-")
        if not slug:
            raise ValueError("title must contain a letter or number")

        retrieved = _retrieval_time(retrieved_at)
        if not retrieved_by.strip() or retrieved_by.splitlines() != [retrieved_by]:
            raise ValueError("invalid_retrieved_by")
        if date_basis == "lender":
            if amendment_date is None:
                raise ValueError("amendment_date_required")
            version_date = _date(amendment_date, "amendment_date")
            version_kind = "amended"
        elif date_basis == "retrieved":
            if amendment_date is not None:
                raise ValueError("amendment_date_must_be_null")
            version_date = retrieved.astimezone(_AEST).date().isoformat()
            version_kind = "retrieved"
        else:
            raise ValueError("invalid_date_basis")
        for field, value in (("published_date", published_date), ("effective_from", effective_from)):
            if value is not None:
                _date(value, field)
            elif date_basis == "lender":
                raise ValueError(f"invalid_date: {field} must be YYYY-MM-DD")
        if replaces_capture is not None:
            exact_vault_path(replaces_capture)

        identity = access_context.get()
        if identity is None:
            raise ValueError("caller_principal_missing")
        principal = identity.principal_id
        captured_by = f"{signed_as} ({principal})"

        data = read_staged(source_path, source_sha256)
        chapter = f"{lender}/Base/Chapters/{lender_code}-{policy_id}-{slug}-{version_kind}-{version_date}.md"
        log = f"{root}/_log.md"
        log_path = exact_vault_path(log)
        if existing := _existing_capture(chapter, source_sha256, log, principal, dry_run=dry_run):
            return existing
        source = f"{lender_code}/{source_sha256[7:]}.{source_kind}"
        if log_path.exists() and not log_path.is_file():
            raise ValueError("capture_log_is_not_a_file")

        patterns = _brand_patterns(f"{lender}/_manifest.md", lender_code)
        clutter = frozenset((config.LENDER_POLICY_CLUTTER_LINES or "").splitlines())
        if source_kind == "pdf":
            extracted = extract_pdf(data, title=title, brands=patterns, sections_hint=sections_hint)
        else:
            extracted = extract_html(data, brands=patterns, clutter=clutter)
        now = datetime.now(_AEST)
        meta = {
            "type": "lender-policy",
            "layer": "base",
            "doc_class": doc_class,
            "authority": "T1",
            "lender": lender_folder,
            "lender_code": lender_code,
            "brands": brands,
            "channel": channel,
            "policy_id": policy_id,
            "title": title,
            "version_label": f"{version_kind} {version_date}",
            "published_date": published_date,
            "amendment_date": amendment_date,
            "effective_from": effective_from,
            "effective_to": None,
            "captured_date": now.date().isoformat(),
            "captured_by": captured_by,
            "source_system": source_system,
            "source_kind": source_kind,
            "date_basis": date_basis,
            "source_url": source_url,
            "source_entry_id": source_entry_id,
            "source_file": source_file,
            "source_sha256": source_sha256,
            "source_pages": extracted.pages,
            "source_store": source,
            "extractor_version": "lpc-2",
            "extraction": {},
            "sections": len(extracted.sections),
            "status": "current",
            "supersedes": supersedes,
            "superseded_by": None,
            "replaces_capture": replaces_capture,
            "amended_by": [],
            "last_verified": None,
            "verified_how": None,
            "topics": topics,
            "client_applications": [],
            "read_policy": "section-only",
        }
        check, mismatch = second_reader_qa(
            data, render_chapter(meta, extracted.sections), section_kind=extracted.contents_source,
            page_count=extracted.pages, heading_pages=extracted.heading_pages, clutter=clutter,
        )
        notes = [
            f"p.{page}: page has content but yielded no text"
            for page in extracted.pages_without_text
        ]
        if mismatch:
            notes.append(mismatch)
        if extracted.sections_hint_misses:
            notes.extend(("sections_hint_mismatch", *extracted.sections_hint_misses))
        elif extracted.contents_source == "page":
            notes.append("no_contents_source: cited by page")
        meta["extraction"] = {
            "method": "pdfplumber" if source_kind == "pdf" else "html5lib",
            "tables_marked": extracted.tables_marked,
            "contents_source": extracted.contents_source,
            **check,
            "qa_notes": "\n".join(notes),
        }
        if mismatch or extracted.pages_without_text:
            meta["status"] = "quarantined"
        markdown = render_chapter(meta, extracted.sections)
        result = {"path": chapter, "source_path": source, "status": meta["status"],
                  "extraction": meta["extraction"], "dry_run": dry_run}
        report = None
        if supersedes is not None:
            report = _change_report(supersedes, markdown, meta, lender)
            result["change_report"] = report
        if dry_run:
            return {**result, "markdown": markdown}

        if len(markdown.encode("utf-8")) > config.MAX_CONTENT_SIZE:
            raise ValueError("chapter_over_size_cap")
        try:
            store_original(source, data, {
                "sha256": source_sha256,
                "lender_code": lender_code,
                "source_kind": source_kind,
                "source_system": source_system,
                "source_url": source_url,
                "source_entry_id": source_entry_id,
                "source_file": source_file,
                "bytes": len(data),
                "retrieved_at": retrieved_at,
                "retrieved_by": retrieved_by,
                "lender_date": amendment_date,
                "date_basis": date_basis,
                "first_chapter": chapter,
            })
        except (ValueError, OSError) as exc:
            return {**result, "status": "quarantined", "error": str(exc)}
        try:
            create_base_file(chapter, markdown, actor=principal)
        except (ValueError, OSError) as exc:
            reason = str(exc)
            if isinstance(exc, FileExistsError):
                existing = _existing_capture(chapter, source_sha256, log, principal, dry_run=False)
                reason = existing["error"] if existing else "path_exists"
            return {**result, "error": reason, "message": "Original retained in the source store."}
        # An append failure is reported alongside the durable chapter path.
        if problem := _append_capture_log(log, chapter, markdown, meta, principal, report=report):
            return {**result, "created": True, "error": f"log_append_failed: {problem}"}
        return {**result, "created": True}
    except (PSException, PdfminerException):
        return {"error": "invalid_or_unsupported_pdf"}
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}
