"""Check the rendered capture against readers independent of its extractors."""

from collections import defaultdict
from html import unescape
from itertools import zip_longest
import re
import subprocess

from .extract import pdf_digits
from .extract_html import TABLE_TAGS
from .format import BRAND_MARKER, TABLE_MARKER_PATTERN, fence_at, parse_chapter
from .second_reader_html import visible_html

# Keep numeric signs, currency and punctuation, as well as apostrophes in words.
_TOKEN = re.compile(
    r"(?P<number>(?:[$€£][^\S\n]*)?(?:[+−-][^\S\n]*)?\d+(?:[.,]\d+)*(?:[^\S\n]*%)?)"
    r"|\w+(?:['’]\w+)*",
)
_PAGE_MARKER = re.compile(r"<!-- p\.([0-9]+) -->")
_HTML_TABLE_TAG = re.compile(r"</?(?:" + "|".join(sorted(TABLE_TAGS | {"br"})) + r")\b[^>]*>")


def tokens(text: str) -> list[str]:
    return ["".join(match[0].split()) for match in _TOKEN.finditer(text)]


def _captured_pages(
    markdown: str, *, section_kind: str, heading_pages: dict[str, int],
) -> dict[int, list[str]]:
    parts = defaultdict(list)
    page = 1
    html = section_kind == "html"
    for section in parse_chapter(markdown):
        if section["pages"]:
            page = section["pages"][0]
        lines = section["text"].splitlines()
        if section_kind != "page" and section["number"] != "preamble":
            number, title = section["number"], section["title"]
            heading = f"{number} {title}" if number[0].isdigit() else title
            parts[heading_pages.get(number, page)].append(unescape(heading) if html else heading)
        fence = ""
        for line in lines:
            next_fence = fence_at(line, fence)
            if bool(next_fence) != bool(fence):
                fence = next_fence
                continue
            if not fence and (
                BRAND_MARKER.fullmatch(line) or TABLE_MARKER_PATTERN.fullmatch(line)
            ):
                continue
            if not html and not fence and (marker := _PAGE_MARKER.fullmatch(line)):
                page = int(marker[1])
                continue
            parts[page].append(unescape(_HTML_TABLE_TAG.sub("\n", line)) if html else line)
    return {number: tokens("\n".join(lines)) for number, lines in parts.items()}


def _pdf_pages(source: bytes) -> list[str]:
    # Poppler's default media-box extent excludes wholly off-page text.
    output = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"],
        input=source, capture_output=True, timeout=120, check=True,
    ).stdout.decode("utf-8")
    return pdf_digits(output).removesuffix("\f").split("\f")


def second_reader_qa(
    source: bytes, markdown: str, *, section_kind: str, page_count: int | None,
    heading_pages: tuple[tuple[str, int], ...] = (), clutter: frozenset[str] = frozenset(),
) -> tuple[dict, str]:
    actual = _captured_pages(markdown, section_kind=section_kind, heading_pages=dict(heading_pages))
    capture_count = sum(map(len, actual.values()))
    try:
        reference = [visible_html(source, clutter)] if section_kind == "html" else _pdf_pages(source)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pages = list(range(1, (page_count or 0) + 1))
        return {
            "second_reader_check": "failed", "source_tokens": None, "capture_tokens": capture_count,
            "second_reader_mismatch_pages": pages,
        }, f"second_reader_mismatch: Poppler could not read the PDF (pages {pages})"

    source_count = 0
    mismatches = []
    held_pages = []
    for page in range(1, max(len(reference), page_count or 0, max(actual, default=0)) + 1):
        expected = tokens(reference[page - 1]) if page <= len(reference) else []
        source_count += len(expected)
        captured = actual.get(page, [])
        location = "HTML" if section_kind == "html" else f"p.{page}"
        if page_count is not None and (page > page_count or page > len(reference)):
            mismatches.append(f"{location}: page missing from one reader")
        elif expected != captured:
            first, (left, right) = next(
                (index, pair) for index, pair in enumerate(zip_longest(expected, captured), 1)
                if pair[0] != pair[1]
            )
            mismatches.append(f"{location}: token {first}, reader {left!r}, capture {right!r}")
        else:
            continue
        if page_count is not None:
            held_pages.append(page)
    return {
        "second_reader_check": "failed" if mismatches else "passed",
        "source_tokens": source_count, "capture_tokens": capture_count,
        "second_reader_mismatch_pages": held_pages,
    }, "\n".join(f"second_reader_mismatch: {detail}" for detail in mismatches)
