"""Shared vault paths, dates and canonical policy documents."""

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from .. import config, vault
from ..frontmatter_safe import FrontmatterDocument, parse_frontmatter
from . import format, writer
from .edits import FOLDERS, WIKILINK

BRISBANE = ZoneInfo("Australia/Brisbane")
LIVE_CHAPTER_STATUSES = {"current", "quarantined"}
NOTE_FOLDERS = set(FOLDERS.values())


def today() -> date:
    return datetime.now(BRISBANE).date()


def date_value(value) -> date | None:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    return None


def request_date(value) -> date:
    if value is None:
        return today()
    if result := date_value(value):
        return result
    raise ValueError("as_at must be a YYYY-MM-DD date")


def policy_root(root: str | None) -> Path:
    if root is None or root == config.LENDER_POLICY_ROOT:
        return writer.exact_vault_path(config.LENDER_POLICY_ROOT)
    if not isinstance(root, str) or root.split("/")[:2] != ["_scratch", "canary"] or len(root.split("/")) < 3:
        raise ValueError("root override must be under _scratch/canary/")
    return writer.exact_vault_path(root)


@dataclass(frozen=True)
class PolicyFile:
    path: str
    document: FrontmatterDocument
    revision: str
    sections: list[format.Section]

    @property
    def meta(self) -> dict:
        return self.document.metadata

    def section(self, sid: str) -> format.Section | None:
        return next((section for section in self.sections if section["sid"] == sid), None)


def relative(path: Path) -> str:
    return path.relative_to(config.VAULT_PATH.resolve()).as_posix()


def read(path: Path, *, chapter: bool = False) -> PolicyFile:
    name = relative(path)
    writer.exact_vault_path(name)
    content, info = vault.read_file(name)
    document = parse_frontmatter(content)
    if document is None:
        raise ValueError(f"Missing policy frontmatter in {name}")
    sections = format.parse_chapter(content) if chapter else []
    return PolicyFile(name, document, info["revision"], sections)


def files(folder: Path):
    if folder.is_symlink() or not folder.is_dir():
        return
    writer.exact_vault_path(relative(folder))
    for path in sorted(folder.glob("*.md")):
        if path.is_file() and not path.is_symlink() and not path.name.startswith("."):
            yield path


def lenders(root: Path):
    if not root.is_dir():
        return
    for path in sorted(root.iterdir()):
        if path.is_dir() and not path.is_symlink() and not path.name.startswith((".", "_")):
            if path.name != "Topics":
                yield path


def chapters(lender: Path, *, archive: bool = False):
    for folder in ["Chapters", "_Archive"] if archive else ["Chapters"]:
        for path in files(lender / "Base" / folder):
            item = read(path, chapter=True)
            if item.meta.get("type") == "lender-policy" and item.meta.get("layer") == "base":
                yield item


def notices(lender: Path):
    for path in files(lender / "Base" / "Notices"):
        item = read(path)
        if item.meta.get("type") == "policy-notice" and item.meta.get("layer") == "base":
            yield item


def notes(lender: Path):
    for folder in sorted(NOTE_FOLDERS):
        for path in files(lender / "Alcove" / folder):
            item = read(path)
            if item.meta.get("type") == "policy-annotation" and item.meta.get("layer") == "alcove":
                yield item


def reference_path(root: Path, value, *, layer: str, folders: set[str], lender: str | None = None) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("Missing policy file reference")
    link = re.fullmatch(WIKILINK, value)
    name = link[1] if link else value
    for component in name.split("/"):
        writer.path_component(component)
    if not name.endswith(".md"):
        name += ".md"
    # Guard metadata may contain a same-lender bare wiki target.
    if "/" not in name and lender is not None:
        candidates = [root / lender / layer / folder / name for folder in folders]
        matches = [path for path in candidates if path.is_file()]
        if len(matches) != 1:
            raise ValueError("Policy file reference must resolve uniquely")
        name = relative(matches[0])
    path = writer.exact_vault_path(name)
    parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
    if len(parts) != 4 or parts[1] != layer or parts[2] not in folders or (lender and parts[0] != lender):
        raise ValueError("Policy file reference is outside the permitted lender folders")
    return path


def recent_precedent(item: PolicyFile, as_at: date) -> bool:
    if item.meta.get("authority") != "A2":
        return False
    match = re.search(r"-OUT-(\d{4}-\d{2}-\d{2})-", Path(item.path).name)
    outcome = date_value(match[1] if match else item.meta.get("confirmed_date"))
    try:
        since = as_at.replace(year=as_at.year - 1)
    except ValueError:  # 29 February
        since = as_at.replace(year=as_at.year - 1, day=28)
    return bool(outcome and since <= outcome <= as_at)


def in_force(meta: dict, as_at: date, *, end_required: bool = False, allow_undated: bool = False) -> bool:
    start = date_value(meta.get("effective_from"))
    end = date_value(meta.get("effective_to"))
    started = start <= as_at if start else allow_undated and meta.get("effective_from") is None
    return bool(started and (
        (end and as_at < end) or (not end_required and meta.get("effective_to") is None)
    ))


def chapter_in_force(item: PolicyFile, as_at: date, *, historical: bool) -> bool:
    folder = Path(item.path).parent.name
    status = item.meta.get("status")
    if folder == "Chapters" and status in LIVE_CHAPTER_STATUSES:
        return in_force(item.meta, as_at, allow_undated=not historical)
    return bool(historical and folder == "_Archive" and status == "superseded"
                and in_force(item.meta, as_at, end_required=True))


def freshness(meta: dict, as_at: date) -> dict:
    verified = date_value(meta.get("last_verified") or meta.get("captured_date"))
    days = (as_at - verified).days if verified else None
    band = "red" if days is None or days > 30 else "amber" if days > 7 else "green"
    return {"band": band, "days": days, "verified_on": verified.isoformat() if verified else None}


def matches(value, expected: str) -> bool:
    return isinstance(value, str) and isinstance(expected, str) and value.casefold() == expected.casefold()


def includes_brand(meta: dict, brand: str) -> bool:
    brands = meta.get("brands")
    return isinstance(brands, list) and any(matches(value, brand) for value in brands)


def table_unverified(section: format.Section) -> bool:
    return any(line.lstrip().startswith("<!-- table-unverified:") or format.TABLE_MARKER_PATTERN.fullmatch(line)
               for line in section["text"].splitlines())


def brand_clauses(section: format.Section, meta: dict, brand: str) -> tuple[str, list[dict]]:
    """Keep the section's own text, flagging each separately identified brand clause."""
    aliases = {brand.casefold()}
    if matches(meta.get("lender"), brand):
        aliases.add(str(meta.get("lender_code", "")).casefold())
    markers = []
    lines = section["text"].splitlines()
    heading_brands = section.get("heading_brands", [])
    if heading_brands:
        markers.append({"brands": heading_brands, "text": section["title"],
                        "excluded_for_brand": not any(code.casefold() in aliases for code in heading_brands),
                        "heading": True})
    excluded_heading = bool(markers and markers[0]["excluded_for_brand"])
    brands = []
    visible = []
    for line in lines:
        if marker := format.BRAND_MARKER.fullmatch(line):
            brands.append(marker[1])
            continue
        excluded = excluded_heading
        if brands:
            excluded = excluded or not any(code.casefold() in aliases for code in brands)
            markers.append({"brands": brands, "text": line[:8000], "excluded_for_brand": excluded})
            brands = []
        if not excluded:
            visible.append(line)
    return "\n".join(visible), markers


def applicable_section_text(section: format.Section, meta: dict, brand: str) -> list[str]:
    """Partition at excluded brand lines, preventing a quote across a removed clause."""
    _, clauses = brand_clauses(section, meta, brand)
    if any(clause.get("heading") and clause["excluded_for_brand"] for clause in clauses):
        return []
    inline = iter(clause for clause in clauses if not clause.get("heading"))
    entries = [[]]
    marked = False
    for line in section["text"].splitlines():
        if format.BRAND_MARKER.fullmatch(line):
            marked = True
            continue
        if marked and next(inline)["excluded_for_brand"]:
            entries.append([])
        else:
            entries[-1].append(line)
        marked = False
    return [format.normalise("\n".join(entry)) for entry in entries]


def hash_matches(section: format.Section, expected) -> bool:
    return expected == section["hash"] == format.section_hash(section["text"])
