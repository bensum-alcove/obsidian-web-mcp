"""Validate, extract and publish a canonical chapter and its source PDF."""

import base64
import binascii
from datetime import date, datetime, timedelta, timezone
import json
import re
import unicodedata

import frontmatter
from pdfminer.psexceptions import PSException
from pdfplumber.utils.exceptions import PdfminerException
import yaml

from .. import config, vault
from ..access_context import access_context
from ..tools.write import vault_append
from .extract import DEFAULT_CLUTTER, extract_pdf
from .format import render_body, render_chapter
from .qa import numeric_qa
from .writer import create_base_file, exact_vault_path, path_component, read_pdf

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


def _pdf_bytes(pdf_base64: str | None, pdf_vault_path: str | None) -> bytes:
    if (pdf_base64 is None) == (pdf_vault_path is None):
        raise ValueError("provide exactly one of pdf_base64 or pdf_vault_path")
    if pdf_vault_path is not None:
        path = exact_vault_path(pdf_vault_path)
        if path.suffix != ".pdf":
            raise ValueError("pdf_vault_path must end in .pdf")
        return read_pdf(path)

    cap = config.LENDER_POLICY_MAX_PDF_BYTES
    if len(pdf_base64) > 4 * ((cap + 2) // 3):
        raise ValueError("pdf_over_size_cap")
    try:
        pdf = base64.b64decode(pdf_base64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("invalid_pdf_base64") from None
    if len(pdf) > cap:
        raise ValueError("pdf_over_size_cap")
    return pdf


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


def _existing_capture(chapter: str, digest: str) -> str | None:
    path = exact_vault_path(chapter)
    if not path.exists():
        return None
    try:
        text, _ = vault.read_file(chapter)
        if frontmatter.loads(text).get("source_sha256") == digest:
            return "already_captured"
    except (OSError, UnicodeError, yaml.YAMLError):
        pass
    return "path_exists"


def policy_capture(
    lender_folder: str,
    lender_code: str,
    policy_id: str,
    title: str,
    amendment_date: str | None,
    published_date: str,
    effective_from: str,
    brands: list[str],
    channel: str,
    doc_class: str,
    source_system: str,
    source_url: str,
    source_entry_id: str,
    source_file: str,
    topics: list[str],
    signed_as: str,
    replaces_capture: str | None = None,
    pdf_base64: str | None = None,
    pdf_vault_path: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Capture verbatim policy text and QA results from a lender PDF."""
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
        if not source_file.endswith(".pdf") or any(char in source_file for char in "[]"):
            raise ValueError("source_file must be a .pdf filename")
        path_component(source_file)
        if (not title.strip() or title.splitlines() != [title]
                or not signed_as.strip() or signed_as.splitlines() != [signed_as] or "|" in signed_as):
            raise ValueError("title and signed_as must be non-empty single lines")
        slug = re.sub(r"[\W_]+", "-", unicodedata.normalize("NFKC", title)).strip("-")
        if not slug:
            raise ValueError("title must contain a letter or number")

        _date(published_date, "published_date")
        _date(effective_from, "effective_from")
        version_date = _date(amendment_date, "amendment_date") if amendment_date is not None else published_date
        if replaces_capture is not None:
            exact_vault_path(replaces_capture)

        identity = access_context.get()
        if identity is None:
            raise ValueError("caller_principal_missing")
        principal = identity.principal_id
        captured_by = f"{signed_as} ({principal})"

        pdf = _pdf_bytes(pdf_base64, pdf_vault_path)
        digest = vault.compute_revision(pdf)
        chapter = f"{lender}/Base/Chapters/{lender_code}-{policy_id}-{slug}-amended-{version_date}.md"
        if reason := _existing_capture(chapter, digest):
            return {"error": reason, "path": chapter}
        source = f"{lender}/Base/_Sources/{digest[7:19]}-{source_file}"
        source_path = exact_vault_path(source)
        log = f"{root}/_log.md"
        log_path = exact_vault_path(log)
        if log_path.exists() and not log_path.is_file():
            raise ValueError("capture_log_is_not_a_file")

        clutter = config.LENDER_POLICY_CLUTTER_LINES
        extracted = extract_pdf(
            pdf, clutter=DEFAULT_CLUTTER if clutter is None else frozenset(clutter.splitlines()),
            brands=_brand_patterns(f"{lender}/_manifest.md", lender_code),
        )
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
            "version_label": f"amended {version_date}",
            "published_date": published_date,
            "amendment_date": amendment_date,
            "effective_from": effective_from,
            "effective_to": None,
            "captured_date": now.date().isoformat(),
            "captured_by": captured_by,
            "source_system": source_system,
            "source_url": source_url,
            "source_entry_id": source_entry_id,
            "source_file": source_file,
            "source_sha256": digest,
            "source_pages": extracted.pages,
            "source_store": f"[[{source}]]",
            "extractor_version": "lpc-1",
            "extraction": {},
            "sections": len(extracted.sections),
            "status": "current",
            "supersedes": None,
            "superseded_by": None,
            "replaces_capture": replaces_capture,
            "amended_by": [],
            "last_verified": None,
            "verified_how": None,
            "topics": topics,
            "client_applications": [],
            "read_policy": "section-only",
        }
        numeric_check, qa_notes = numeric_qa(extracted.pdf_text, render_body(meta, extracted.sections))
        meta["extraction"] = {
            "method": "pdfplumber",
            "tables_rebuilt": extracted.tables_rebuilt,
            "tables_unverified": extracted.tables_unverified,
            "numeric_check": numeric_check,
            "qa_notes": qa_notes,
        }
        if numeric_check == "failed" or extracted.tables_unverified:
            meta["status"] = "quarantined"
        markdown = render_chapter(meta, extracted.sections)
        result = {"path": chapter, "source_path": source, "status": meta["status"],
                  "extraction": meta["extraction"], "dry_run": dry_run}
        if dry_run:
            return {**result, "markdown": markdown}

        if len(markdown.encode("utf-8")) > config.MAX_CONTENT_SIZE:
            raise ValueError("chapter_over_size_cap")
        if not source_path.exists():
            try:
                create_base_file(source, pdf, actor=principal)
            except FileExistsError:
                pass  # A concurrent capture may have stored this source.
            else:
                source_path = None
        if source_path is not None and vault.compute_revision(read_pdf(exact_vault_path(source))) != digest:
            raise ValueError("source_path_exists")
        try:
            create_base_file(chapter, markdown, actor=principal)
        except FileExistsError:
            return {"error": _existing_capture(chapter, digest) or "path_exists", "path": chapter}
        # An activity line must stay a single line even with a configured principal label.
        log_actor = " ".join(captured_by.replace("|", " ").split())
        line = f"{now:%Y-%m-%d %H:%M} AEST | {log_actor} | capture | {chapter} | {meta['status']}\n"
        for _ in range(3):
            append_result = json.loads(vault_append(log, line, atomic_line=True, actor=principal))
            if not append_result.get("conflict"):
                break
        # An append failure is reported alongside the durable chapter path.
        if problem := append_result.get("error"):
            return {**result, "created": True, "error": f"log_append_failed: {problem}"}
        return {**result, "created": True}
    except (PSException, PdfminerException):
        return {"error": "invalid_or_unsupported_pdf"}
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}
