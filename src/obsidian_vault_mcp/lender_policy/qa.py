"""Compare the lender words and numbers in a rendered chapter to its source."""

from html import unescape
import re
from itertools import zip_longest

from .extract import Extraction
from .extract_html import TABLE_TAGS
from .format import BRAND_MARKER, TABLE_MARKER_PATTERN, fence_at, parse_chapter

# Keep numeric signs, currency and punctuation, as well as apostrophes in words.
_TOKEN = re.compile(
    r"(?P<number>(?:[$€£][^\S\n]*)?(?:[+−-][^\S\n]*)?\d+(?:[.,]\d+)*(?:[^\S\n]*%)?)"
    r"|\w+(?:['’]\w+)*",
)
_PAGE_MARKER = re.compile(r"<!-- p\.[0-9]+ -->")
_HTML_TABLE_TAG = re.compile(r"</?(?:" + "|".join(sorted(TABLE_TAGS | {"br"})) + r")\b[^>]*>")


def tokens(text: str) -> list[str]:
    return ["".join(match[0].split()) for match in _TOKEN.finditer(text)]


def _body_text(text: str, *, html: bool) -> str:
    parts = []
    fence = ""
    for line in text.splitlines():
        next_fence = fence_at(line, fence)
        if bool(next_fence) != bool(fence):
            fence = next_fence
            continue
        if not fence and (
            BRAND_MARKER.fullmatch(line) or _PAGE_MARKER.fullmatch(line)
            or TABLE_MARKER_PATTERN.fullmatch(line)
        ):
            continue
        parts.append(line)
    text = "\n".join(parts)
    return unescape(_HTML_TABLE_TAG.sub("\n", text)) if html else text


def verbatim_qa(extracted: Extraction, markdown: str, *, source_kind: str) -> tuple[dict, str]:
    parts = []
    html = source_kind == "html"
    for section in parse_chapter(markdown):
        if extracted.contents_source != "page" and section["number"] != "preamble":
            # A matched lender heading lives in the canonical section title.
            number, title = section["number"], section["title"]
            if number[0].isdigit():
                parts.append(number)
            parts.append(unescape(title) if html else title)
        parts.append(_body_text(section["text"], html=html))
    expected = tokens(extracted.source_text)
    actual = tokens("\n".join(parts))
    report = {
        "verbatim_check": "passed" if expected == actual else "failed",
        "source_tokens": len(expected),
        "capture_tokens": len(actual),
    }
    if expected == actual:
        return report, ""

    first = next(i for i, (left, right) in enumerate(zip_longest(expected, actual)) if left != right)
    location = "HTML"
    if extracted.source_pages:
        boundary = 0
        for page, text in enumerate(extracted.source_pages, start=1):
            location = f"p.{page}"
            boundary += len(tokens(text))
            if first < boundary:
                break
    return report, (
        f"{location}: verbatim text mismatch at token {first + 1} "
        f"(source {len(expected)}, capture {len(actual)})"
    )
