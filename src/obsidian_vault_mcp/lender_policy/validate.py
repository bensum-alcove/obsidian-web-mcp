"""Nightly lender-policy validation. Run with python -m obsidian_vault_mcp.lender_policy.validate."""

import argparse
from collections import Counter, defaultdict
from datetime import timedelta
import json
import sys

from .. import vault
from . import edits, format, read_data as data, writer

TERMINAL = {"withdrawn", "expired", "rejected"}
ANCHOR_FOLDERS = {"Chapters", "_Archive"}


def _anchor_chapter(root, lender: str, reference):
    path = data.reference_path(root, reference, layer="Base", folders=ANCHOR_FOLDERS, lender=lender)
    if not path.exists() and path.parent.name == "Chapters":
        # An anchored chapter can have moved to the archive under the same name.
        archived = path.parent.parent / "_Archive" / path.name
        path = data.reference_path(root, data.relative(archived), layer="Base", folders=ANCHOR_FOLDERS, lender=lender)
    if not path.is_file():
        return None
    item = data.read(path, chapter=True)
    if item.meta.get("type") != "lender-policy" or item.meta.get("layer") != "base":
        return None
    return item


def _anchor_result(root, lender: str, anchor: dict) -> tuple[str, data.PolicyFile | None]:
    if not anchor.get("file"):
        return "section-missing", None
    item = _anchor_chapter(root, lender, anchor["file"])
    repoint = None
    visited = set()
    while item is not None:
        if item.path in visited:
            raise ValueError("Cycle in chapter supersession metadata")
        visited.add(item.path)
        if item.meta.get("status") == "superseded":
            replacement = item.meta.get("superseded_by")
            if not replacement:
                return "section-missing", None
            next_item = _anchor_chapter(root, lender, replacement)
            if next_item is None or next_item.meta.get("policy_id") != item.meta.get("policy_id") or (
                next_item.meta.get("lender_code") != item.meta.get("lender_code")
            ):
                return "section-missing", None
            repoint = item = next_item
        section = item.section(anchor.get("section"))
        if section is None:
            return "section-missing", None
        if not data.hash_matches(section, anchor.get("section_hash")):
            quote = format.normalise(anchor.get("quote") or "")
            if quote and quote in format.normalise(section["text"]):
                return "section-changed", None
            return "quote-removed", None
        status = item.meta.get("status")
        if status != "superseded":
            return "section-unchanged", repoint
    return "section-missing", None


def _note_change(root, lender, item: data.PolicyFile, day) -> tuple[dict, str]:
    meta = item.meta
    original = meta.get("status")
    if original in TERMINAL:
        return {}, ""
    anchor = meta.get("base_ref")
    if not isinstance(anchor, dict):
        raise ValueError("Annotation is missing base_ref")
    result, repoint = _anchor_result(root, lender, anchor)
    status = {"section-missing": "orphaned", "section-changed": "needs-revalidation",
              "quote-removed": "needs-revalidation"}.get(result, original)
    reasons = [result]
    review = data.date_value(meta.get("review_by"))
    expires = data.date_value(meta.get("expires"))
    created = data.date_value(meta.get("created"))
    if status == "active" and review and day > review:
        status = "needs-revalidation"
        reasons.append("review_by passed")
    if expires and day > expires:
        status = "expired"
        reasons.append("expires passed")
    elif original == "active" and meta.get("authority") == "A4" and created and day - created > timedelta(days=30):
        status = "expired"
        reasons.append("A4 older than 30 days")
    existing = meta.get("validity") or {}
    if not isinstance(existing, dict):
        raise ValueError("Invalid annotation validity")
    if (status == original and repoint is None and existing.get("result") == result
            and data.date_value(existing.get("last_checked")) == day):
        return {}, ""
    updates = {"validity.last_checked": day.isoformat(), "validity.result": result}
    if status != original:
        updates["status"] = status
        reasons.append(f"{original} to {status}")
    if repoint is not None:
        updates.update({"base_ref.file": f"[[{repoint.path.removesuffix('.md')}]]",
                        "base_ref.base_version": repoint.meta.get("version_label")})
        reasons.append(f"anchor repointed to {repoint.path}")
    return updates, ", ".join(reasons)


def _base_sanity(root, day) -> tuple[list[str], dict]:
    current = defaultdict(list)
    issues = []
    freshness = defaultdict(Counter)
    for lender in data.lenders(root):
        for item in data.chapters(lender):
            meta = item.meta
            status = meta.get("status")
            code = meta.get("lender_code") or lender.name
            if status == "current":
                if meta.get("superseded_by"):
                    issues.append(f"Current chapter has superseded_by: {item.path}")
                current[code, meta.get("policy_id")].append(item.path)
            elif status == "quarantined":
                issues.append(f"Quarantined chapter: {item.path}")
            if status in data.LIVE_CHAPTER_STATUSES:
                band = data.freshness(meta, day)["band"]
                freshness[code][band] += 1
                if band == "red":
                    issues.append(f"Red freshness ({code}): {item.path}")
    for (code, policy), paths in current.items():
        if len(paths) > 1:
            issues.append(f"Multiple current chapters for {code} {policy}: {', '.join(paths)}")
    return issues, {code: {band: counts[band] for band in ("green", "amber", "red")}
                    for code, counts in sorted(freshness.items())}


def _report(day, changes, errors, issues, freshness) -> str:
    def cell(value):
        return value.replace("|", "\\|").replace("\n", " ")

    counts = Counter(change["kind"] for change in changes)
    lines = [
        f"# Lender Policy validator — {day}", "",
        f"Alcove changes: {counts['Alcove note']}. Notice changes: {counts['Notice']}. Errors: {len(errors)}.", "",
        "## Changes", "", "| Kind | File | Change |", "|---|---|---|",
    ]
    for change in changes:
        lines.append(f"| {change['kind']} | {cell(change['file'])} | {cell(change['reason'])} |")
    if not changes:
        lines.append("| — | — | None |")
    lines.extend(["", "## Base sanity", "", *([f"- {issue}" for issue in issues] or ["None"]),
                  "", "## Freshness by lender", "", "| Lender | Green | Amber | Red |", "|---|---:|---:|---:|"])
    lines.extend(f"| {cell(code)} | {counts['green']} | {counts['amber']} | {counts['red']} |"
                 for code, counts in freshness.items())
    if errors:
        lines.extend(["", "## Errors", "", *(f"- {error}" for error in errors)])
    return "\n".join(lines) + "\n"


def _report_snapshot(path: str) -> tuple[str | None, str]:
    writer.exact_vault_path(path)
    try:
        old, info = vault.read_file(path)
        return old, info["revision"]
    except FileNotFoundError:
        return None, vault.REVISION_ABSENT


def _write_reports(root, day, report: str, *, changed: bool) -> None:
    daily = f"{data.relative(root)}/_validator/{day}.md"
    latest = f"{data.relative(root)}/_validator/latest.md"
    prior, daily_revision = _report_snapshot(daily)
    previous_latest, latest_revision = _report_snapshot(latest)
    if prior is not None and not changed:
        report = prior
    for path, old, revision in ((daily, prior, daily_revision), (latest, previous_latest, latest_revision)):
        if old != report:
            vault.write_file_atomic(path, report, tool="vault_write", actor=edits.VALIDATOR_PRINCIPAL,
                                    expected_revision=revision, strict_revision=True)


def run(root: str | None = None, *, dry_run: bool = False) -> dict:
    policy_root = data.policy_root(root)
    if not policy_root.is_dir():
        raise ValueError("Lender policy root does not exist")
    day = data.today()
    changes = []
    errors = []

    def apply(item, kind, fields, reason):
        if not fields:
            return
        if not dry_run:
            result = edits.apply_validation(item.path, root, fields, reason, item.revision)
            if result.get("warning"):
                errors.append(f"{item.path}: {result['warning']}")
        changes.append({"kind": kind, "file": item.path, "reason": reason, "fields": fields})

    for lender in data.lenders(policy_root):
        for item in data.notes(lender):
            try:
                fields, reason = _note_change(policy_root, lender.name, item, day)
                apply(item, "Alcove note", fields, reason)
            except (ValueError, OSError, TimeoutError) as exc:
                errors.append(f"{item.path}: {exc}")
        for item in data.notices(lender):
            try:
                end = data.date_value(item.meta.get("effective_to"))
                if item.meta.get("status") == "active" and end and day > end:
                    apply(item, "Notice", {"status": "expired"}, "effective_to passed")
            except (ValueError, OSError, TimeoutError) as exc:
                errors.append(f"{item.path}: {exc}")
    issues, freshness = _base_sanity(policy_root, day)
    report = _report(day, changes, errors, issues, freshness)
    if not dry_run:
        _write_reports(policy_root, day, report, changed=bool(changes or errors))
    return {"as_at": day.isoformat(), "dry_run": dry_run, "changes": changes, "errors": errors,
            "base_sanity": issues, "freshness": freshness, "report": report}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Use a vault-relative root under _scratch/canary/")
    parser.add_argument("--dry-run", action="store_true", help="Report proposed changes without writing")
    args = parser.parse_args()
    try:
        result = run(args.root, dry_run=args.dry_run)
    except (ValueError, OSError, TimeoutError) as exc:
        print(f"Lender Policy validator failed: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(result["report"], end="")
    else:
        print(json.dumps({key: result[key] for key in ("as_at", "changes", "errors")}, ensure_ascii=False))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
