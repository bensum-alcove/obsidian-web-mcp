"""Deterministic lender policy retrieval with separate evidence layers."""

from collections import Counter
from datetime import date
from pathlib import Path
import re

from ..tools.query import scoped_hybrid_hits
from . import format, read_data as data

EXCEPTION_TITLE = re.compile(r"\b(?:exception|exclusion|unacceptable|not acceptable|ineligible|not eligible)s?\b", re.I)
HIDDEN_NOTE_STATUSES = {"withdrawn", "expired", "rejected"}
FLAGGED_NOTE_STATUSES = {"needs-revalidation", "contradicted", "orphaned"}


def _catalog(root: Path, lender: str, historical: bool):
    """Resolve a folder name first, then a code from lender metadata."""
    folders = list(data.lenders(root))
    for folder in folders:
        if data.matches(folder.name, lender):
            return folder, list(data.chapters(folder, archive=historical))
    matched = []
    for folder in folders:
        manifest = folder / "_manifest.md"
        if manifest.is_file() and not manifest.is_symlink():
            if data.matches(data.read(manifest).meta.get("lender_code"), lender):
                matched.append((folder, list(data.chapters(folder, archive=historical))))
            continue
        items = list(data.chapters(folder, archive=historical))
        if any(data.matches(item.meta.get("lender_code"), lender) for item in items):
            matched.append((folder, items))
    if len(matched) > 1:
        raise ValueError(f"Ambiguous lender code {lender}")
    if matched:
        return matched[0]
    raise ValueError(f"Unknown lender {lender}")


def _in_force(items: list[data.PolicyFile], as_at: date, historical: bool, channel: str, brand: str, trace: dict):
    selected = {}
    for item in items:
        meta = item.meta
        if not data.chapter_in_force(item, as_at, historical=historical):
            continue
        if not data.matches(meta.get("channel"), channel):
            trace["excluded_chapters"].append({"file": item.path, "reason": "channel"})
            continue
        if not data.includes_brand(meta, brand):
            trace["excluded_chapters"].append({"file": item.path, "reason": "brand"})
            continue
        key = meta.get("policy_id")
        if not key:
            continue
        previous = selected.get(key)
        if previous is not None:
            winner = max((previous, item), key=lambda chapter: (data.date_value(chapter.meta["effective_from"]),
                                                                chapter.path))
            loser = item if winner is previous else previous
            trace["excluded_chapters"].append({"file": loser.path, "reason": "overlapping version"})
            selected[key] = winner
        else:
            selected[key] = item
    return list(selected.values())


def _parent_sections(chapter: data.PolicyFile) -> dict[str, str | None]:
    parents = {}
    stack = []
    for section in chapter.sections:
        while stack and stack[-1]["level"] >= section["level"]:
            stack.pop()
        parents[section["sid"]] = stack[-1]["sid"] if stack else None
        stack.append(section)
    return parents


def _refer_to(section: format.Section, chapter: data.PolicyFile):
    text = format.normalise(section["text"])
    targets = {}
    for candidate in chapter.sections:
        title = format.normalise(candidate["title"])
        pattern = rf"\brefer to\s+[\"'*\[]*{re.escape(title)}(?![\w-])"
        for match in re.finditer(pattern, text, re.I):
            if match.end() > targets.get(match.start(), (0, None))[0]:
                targets[match.start()] = (match.end(), candidate)
    return [candidate for _, candidate in targets.values()]


def _hit_section(item: data.PolicyFile, hit: dict) -> format.Section | None:
    line = hit.get("line_number")
    if line is None:
        chunk = hit.get("chunk", "").strip()
        # A semantic chunk can be a paragraph or a table fragment. Prefer its
        # text when it maps unambiguously to a line in the current chapter.
        matching = [section for section in item.sections if chunk and chunk in section["text"]]
        if len(matching) == 1:
            section = matching[0]
            offset = section["text"].index(chunk)
            line = section["start_line"] + 2 + section["text"][:offset].count("\n")
        else:
            heading = format.HEADING.fullmatch("## " + (hit.get("heading") or ""))
            if heading:
                sid = f"{heading['code']}-{heading['policy_id']}-{heading['number']}"
                section = item.section(sid)
                if section and heading["title"] == section["title"]:
                    line = section["start_line"]
    if line is None:
        return None
    return next((section for section in item.sections if section["start_line"] <= line <= section["end_line"]), None)


def _select_sections(root, chapters, topic, lender_code, question, sids, maximum, trace):
    by_path = {chapter.path: chapter for chapter in chapters}
    by_sid = {section["sid"].casefold(): (chapter, section)
              for chapter in chapters for section in chapter.sections}
    requested = sids
    method = "explicit sid"
    if requested is None:
        topic_map = root / "Topics" / "_topic-map.md"
        requested = format.topic_section_ids(data.read(topic_map).document.body, topic, lender_code) if (
            topic_map.is_file() and not topic_map.is_symlink()
        ) else []
        method = "topic map"
        if not requested:
            method = "hybrid search"
    trace["selection"] = method
    selected = {}
    cap = 2 * maximum

    def add(chapter, section, reason):
        key = chapter.path, section["sid"]
        if key in selected:
            if reason not in selected[key][2]:
                selected[key][2].append(reason)
        elif len(selected) < cap:
            selected[key] = (chapter, section, [reason])

    if method == "hybrid search":
        for hit in scoped_hybrid_hits(question or topic, tuple(by_path), maximum):
            chapter = by_path[hit["path"]]
            if section := _hit_section(chapter, hit):
                add(chapter, section, method)
            if len(selected) >= maximum:
                break
    else:
        missing = []
        for sid in requested:
            if pair := by_sid.get(sid.casefold()):
                if len(selected) < maximum:
                    add(*pair, method)
            else:
                missing.append(sid)
        if missing:
            trace["unavailable_sids"] = missing

    parents = {chapter.path: _parent_sections(chapter) for chapter in chapters}
    for chapter, section, _ in list(selected.values()):
        parent_map = parents[chapter.path]
        sid = section["sid"]
        parent = parent_map[sid]
        if parent:
            add(chapter, chapter.section(parent), f"parent of {sid}")
        for sibling in chapter.sections:
            if sibling["sid"] != sid and parent_map[sibling["sid"]] == parent and EXCEPTION_TITLE.search(sibling["title"]):
                add(chapter, sibling, f"exception sibling of {sid}")
        for reference in _refer_to(section, chapter):
            if reference["sid"] != sid:
                add(chapter, reference, f"referenced by {sid}")
    return list(selected.values())


def _precedent_counts(notes: list[data.PolicyFile], as_at: date, sections: set[str]) -> dict:
    counts = {sid: Counter(approved=0, declined=0) for sid in sorted(sections)}
    for item in notes:
        meta = item.meta
        sid = meta["base_ref"]["section"]
        if not data.recent_precedent(item, as_at):
            continue
        if meta.get("deal_outcome") == "declined":
            counts[sid]["declined"] += 1
        elif meta.get("deal_outcome") in {"approved-with-exception", "approved-by-credit-override"}:
            counts[sid]["approved"] += 1
    return {sid: dict(count) for sid, count in counts.items()}


def _note_selected(item, sids, brand, channel):
    meta = item.meta
    anchor = meta.get("base_ref")
    return (isinstance(anchor, dict) and anchor.get("section") in sids
            and data.includes_brand(meta, brand) and data.matches(meta.get("channel"), channel)
            and meta.get("status") not in HIDDEN_NOTE_STATUSES)


def _section_result(chapter, section, brand, reasons):
    text, clauses = data.brand_clauses(section, chapter.meta, brand)
    return {
        "sid": section["sid"], "file": chapter.path, "version_label": chapter.meta.get("version_label"),
        "title": section["title"], "pages": section["pages"], "hash": section["hash"],
        "text": text[:8000], "truncated": len(text) > 8000, "brand_only": clauses,
        "table_unverified": data.table_unverified(section), "chapter_status": chapter.meta["status"],
        "selected_by": reasons,
    }


def policy_lookup(
    lender: str, brand: str, topic: str, question: str, channel: str = "broker",
    sids: list[str] | None = None, as_at: str | None = None, max_sections: int = 6,
    include_alcove: bool = True, root: str | None = None,
) -> dict:
    try:
        if not lender.strip() or not brand.strip() or not channel.strip() or max_sections < 1:
            raise ValueError("lender, brand and channel must be non-empty and max_sections must be positive")
        root_path = data.policy_root(root)
        day = data.request_date(as_at)
        historical = day < data.today()
        folder, items = _catalog(root_path, lender, historical)
        if not items:
            raise ValueError(f"Lender {folder.name} has no Base chapters")
        trace = {"excluded_chapters": [], "historical": historical}
        chapters = _in_force(items, day, historical, channel, brand, trace)
        lender_code = str(items[0].meta.get("lender_code", ""))
        selected = _select_sections(root_path, chapters, topic, lender_code, question, sids, max_sections, trace)
        ids = {section["sid"] for _, section, _ in selected}
        notices = [
            {"file": item.path, "metadata": dict(item.meta), "text": item.document.body}
            for item in data.notices(folder)
            if item.meta.get("status") == "active" and data.in_force(item.meta, day)
            and ids.intersection(item.meta.get("affects") or []) and data.includes_brand(item.meta, brand)
        ] if ids else []
        notes = [item for item in data.notes(folder) if _note_selected(item, ids, brand, channel)] if ids else []
        return {
            "lender": folder.name, "lender_code": lender_code, "brand": brand, "channel": channel, "as_at": day.isoformat(),
            "sections": [_section_result(chapter, section, brand, reasons) for chapter, section, reasons in selected],
            "notices": notices,
            "alcove_layer": [
                {"file": item.path, "label": "ALCOVE NOTE — NOT LENDER POLICY", "metadata": dict(item.meta),
                 "text": item.document.body, "flagged": item.meta.get("status") in FLAGGED_NOTE_STATUSES}
                for item in notes
            ] if include_alcove else [],
            "precedent_counts": _precedent_counts(notes, day, ids),
            "freshness": {item.path: data.freshness(item.meta, day) for item in chapters},
            "retrieval_trace": trace,
        }
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}
