"""Line-level comparison for separating verbatim and legacy annotations."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from ..vault import read_file
from .format import HEADING, SECTION_COMMENT, TABLE_MARKER_PATTERN, fence_at, normalise, split_frontmatter

_MARKDOWN_HEADING = re.compile(r"^ {0,3}#{1,6}\s+.+$")
_PAGE_OR_BRAND = re.compile(r"<!-- (?:p\.[0-9]+|brand-only: [A-Z0-9]+|table-unverified: .+) -->")


@dataclass(frozen=True)
class _Line:
    number: int
    text: str
    key: str
    heading: str | None
    inside_code_block: bool


def _lines(markdown: str, *, canonical: bool = False) -> list[_Line]:
    start, lines = split_frontmatter(markdown)
    result: list[_Line] = []
    fence = ""
    heading = None
    title_seen = False
    for index, line in enumerate(lines):
        next_fence = fence_at(line, fence)
        if next_fence != fence:
            fence = next_fence
            continue
        preceding_heading = heading
        if not fence and _MARKDOWN_HEADING.fullmatch(line):
            heading = line
        plain = line
        if canonical and not fence:
            if not title_seen and line.startswith("# "):
                title_seen = True
                continue
            if (line.startswith("> Lender text only (T1).") or _PAGE_OR_BRAND.fullmatch(line)
                    or TABLE_MARKER_PATTERN.fullmatch(line)):
                continue
            if SECTION_COMMENT.fullmatch(line):
                continue
            if section := HEADING.fullmatch(line):
                number, title = section["number"], section["title"]
                if number == "preamble":
                    continue
                comment = SECTION_COMMENT.fullmatch(lines[index + 1]) if index + 1 < len(lines) else None
                if comment and (page := comment["first"]) is not None and (
                    comment["last"] == page and number == f"p{page}" and title.endswith(f" p.{page}")
                ):
                    continue
                plain = f"{number} {title}" if number[0].isdigit() else title
        if key := normalise(plain):
            result.append(_Line(start + index, line, key, preceding_heading, bool(fence)))
    return result


def _spans(lines: list[_Line]) -> list[dict]:
    result: list[dict] = []
    for line in lines:
        if (
            result
            and result[-1]["end_line"] + 1 == line.number
            and result[-1]["heading"] == line.heading
            and result[-1]["inside_code_block"] == line.inside_code_block
        ):
            span = result[-1]
            span["end_line"] = line.number
            span["text"] += "\n" + line.text
        else:
            result.append({
                "start_line": line.number,
                "end_line": line.number,
                "text": line.text,
                "heading": line.heading,
                "inside_code_block": line.inside_code_block,
            })
    return result


def policy_legacy_diff(legacy_path: str, capture_path: str) -> dict:
    """Compare legacy and canonical capture body lines, preserving legacy locations."""
    try:
        legacy = _lines(read_file(legacy_path)[0])
        capture = _lines(read_file(capture_path)[0], canonical=True)
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}
    alignment = SequenceMatcher(None, [line.key for line in legacy], [line.key for line in capture], autojunk=False)
    legacy_only, capture_only = [], []
    for operation, a, b, c, d in alignment.get_opcodes():
        if operation != "equal":
            legacy_only.extend(_spans(legacy[a:b]))
            capture_only.extend(_spans(capture[c:d]))
    return {
        "legacy_only": legacy_only,
        "capture_only": capture_only,
        "match_ratio": alignment.ratio(),
        "verdict": ("All comparable lines match."
                    if not legacy_only and not capture_only else "Review unmatched lines before splitting the legacy capture."),
    }
