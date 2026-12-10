"""Canonical chapter Markdown and section hashes (Lender Policy schema §4.1)."""

import hashlib
import re
import unicodedata
from typing import NotRequired, TypedDict

import yaml

COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)
NUMBER = r"(?:[0-9]+(?:\.[0-9]+)*[.)]?|[^\W\d_][^\W_]*(?:-[^\W_]+)*)"
HEADING = re.compile(
    rf"(?P<level>#{{2,6}}) (?P<code>[A-Z0-9]+) (?P<policy_id>[\w.-]+) "
    rf"§(?P<number>{NUMBER}) (?P<title>.+)"
)
SECTION_COMMENT = re.compile(
    r"<!-- sid: (?P<sid>\S+) \| hash: (?P<hash>sha256:[a-f0-9]{64})"
    r"(?: \| pages: (?P<first>[0-9]+)-(?P<last>[0-9]+))? -->"
)
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
TABLE_MARKER = "> Table as laid out on page {}, check the original before relying on its layout."
TABLE_MARKER_PATTERN = re.compile(re.escape(TABLE_MARKER).replace(r"\{\}", r"[0-9]+"))
BRAND_MARKER = re.compile(r"<!-- brand-only: ([A-Z0-9]+) -->")
_CHARACTERS = str.maketrans({
    "‘": "'", "’": "'", "‛": "'", "′": "'", "“": '"', "”": '"', "″": '"',
    "–": "-", "—": "-", "−": "-", "\xa0": " ", "√": "✓", "✔": "✓",
})
_DATE_FIELDS = {
    "published_date", "amendment_date", "effective_from", "effective_to",
    "captured_date", "last_verified",
}


class SectionInput(TypedDict):
    number: str
    title: str
    pages: tuple[int, int] | None
    level: NotRequired[int]
    heading_brands: NotRequired[list[str]]
    text: str


class Section(SectionInput):
    sid: str
    hash: str
    start_line: int
    end_line: int


def normalise(text: str) -> str:
    text = COMMENTS.sub("", text)
    text = unicodedata.normalize("NFKC", text).translate(_CHARACTERS)
    return " ".join(text.split())


def section_hash(text: str) -> str:
    # Horizontal spaces in PDF table evidence carry the column positions.
    if TABLE_MARKER.split("{}")[0] in text:
        lines = []
        inside = False
        marked = False
        fence = ""
        for line in text.splitlines():
            if inside:
                closing = fence_at(line, fence)
                if closing:
                    line = line.replace(" ", "\ue000")
                inside = bool(closing)
            elif marked and (fence := fence_at(line)):
                inside = True
            marked = bool(TABLE_MARKER_PATTERN.fullmatch(line))
            lines.append(line)
        text = "\n".join(lines)
    return "sha256:" + hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()


def brand_marker(code: str) -> str:
    return f"<!-- brand-only: {code} -->"


def split_frontmatter(markdown: str) -> tuple[int, list[str]]:
    """Return the first body line's one-based position and the body lines."""
    lines = markdown.splitlines()
    if lines and lines[0] == "---":
        for index, line in enumerate(lines[1:], start=1):
            if line in ("---", "..."):
                return index + 2, lines[index + 1:]
    return 1, lines


def fence_at(line: str, open_fence: str = "") -> str:
    match = FENCE.fullmatch(line)
    if match is None:
        return open_fence
    marker, info = match.groups()
    if not open_fence:
        if marker[0] == "`" and "`" in info:
            return ""
        return marker
    if marker[0] == open_fence[0] and len(marker) >= len(open_fence) and not info.strip():
        return ""
    return open_fence


def parse_chapter(markdown: str) -> list[Section]:
    """Read canonical sections, with inclusive, one-based file line ranges."""
    first_line, lines = split_frontmatter(markdown)
    sections: list[Section] = []
    starts: list[int] = []
    boundaries: list[int] = []
    fence = ""
    for index, line in enumerate(lines[:-1]):
        fence = fence_at(line, fence)
        if fence:
            continue
        heading = HEADING.fullmatch(line)
        comment = SECTION_COMMENT.fullmatch(lines[index + 1]) if heading else None
        if not heading or not comment:
            continue
        level, code, policy_id, number, title = heading.groups()
        sid, digest, first, last = comment.groups()
        if sid != f"{code}-{policy_id}-{number}":
            continue
        boundary = index
        codes = []
        while boundary > (starts[-1] + 2 if starts else 0):
            marker = BRAND_MARKER.fullmatch(lines[boundary - 1])
            if not marker:
                break
            codes.append(marker[1])
            boundary -= 1
        boundaries.append(boundary)
        starts.append(index)
        sections.append(Section(
            sid=sid, number=number, title=title, level=len(level), hash=digest,
            pages=(int(first), int(last)) if first is not None else None, text="", start_line=index + first_line, end_line=0,
        ))
        if codes:
            sections[-1]["heading_brands"] = list(reversed(codes))
    for section, start, end in zip(sections, starts, boundaries[1:] + [len(lines)]):
        section["text"] = "\n".join(lines[start + 2:end])
        section["end_line"] = end + first_line - 1
    return sections


def find_section(markdown: str, sid: str) -> Section | None:
    return next((section for section in parse_chapter(markdown) if section["sid"] == sid), None)


class _QuotedDate(str):
    pass


class _ChapterDumper(yaml.SafeDumper):
    pass


_ChapterDumper.add_representer(
    _QuotedDate, lambda dumper, value: dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"')
)


def render_body(meta: dict, sections: list[SectionInput]) -> str:
    code, policy_id = meta["lender_code"], meta["policy_id"]
    lines = [
        f"# {code} {policy_id} {meta['title']} — {meta['version_label']}",
        "",
        "> Lender text only (T1). Nothing in this file is Alcove interpretation. "
        f"Write-protected. Alcove notes: {meta['lender']}/Alcove/.",
        "",
    ]
    for section in sections:
        number, title, text = section["number"], section["title"], section["text"]
        pages = section["pages"]
        page_range = f" | pages: {pages[0]}-{pages[1]}" if pages else ""
        level = "#" * section.get("level", min(number.rstrip(".").count(".") + 2, 6))
        lines.extend([
            *map(brand_marker, section.get("heading_brands", [])),
            f"{level} {code} {policy_id} §{number} {title}",
            f"<!-- sid: {code}-{policy_id}-{number} | hash: {section_hash(text)}{page_range} -->",
            text,
        ])
    return "\n".join(lines) + "\n"


def render_chapter(meta: dict, sections: list[SectionInput]) -> str:
    dates_quoted = {
        key: _QuotedDate(value) if key in _DATE_FIELDS and value is not None else value
        for key, value in meta.items()
    }
    header = yaml.dump(dates_quoted, Dumper=_ChapterDumper, allow_unicode=True, sort_keys=False)
    return f"---\n{header}---\n\n{render_body(meta, sections)}"


def topic_section_ids(body: str, topic: str, lender_code: str) -> list[str]:
    """Read the controlled topic map's Topic, Lender code and Section IDs cells."""
    result = []
    for line in body.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if len(cells) != 4 or cells[0].casefold() != topic.casefold() or cells[1].casefold() != lender_code.casefold():
            continue
        result.extend(re.findall(rf"(?<![\w.-]){re.escape(lender_code)}-[\w.-]+", cells[2], flags=re.I))
    return list(dict.fromkeys(result))
