"""Extract ordered, verbatim sections and tables from the PDF text layer."""

from dataclasses import dataclass
from io import BytesIO
from itertools import chain, pairwise
import re
from typing import Literal, TypedDict

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.utils.text import TextMap

from .format import FENCE, NUMBER, TABLE_MARKER, SectionInput, brand_marker

LAYOUT_X_DENSITY = 4
_NUMBERED = re.compile(r"^([0-9]+(?:\.[0-9]+)*)\s+(.+)$")
_TOC_LABEL = re.compile(r"(?:table of )?contents:?", re.IGNORECASE)
_CHANGE_LABEL = re.compile(
    r"(?:(?:document |version |revision )?history|change (?:history|log)|changelog):?",
    re.IGNORECASE,
)
_LEADERS = re.compile(r"\s*(?:\.{2,}|…+)\s*[0-9]+\s*$")


@dataclass(frozen=True)
class Block:
    page: int
    text: str
    table: bool = False
    navigation: bool = False


class SectionHint(TypedDict):
    number: str
    title: str


@dataclass(frozen=True)
class Extraction:
    sections: list[SectionInput]
    source_text: str
    pages: int | None
    tables_marked: int = 0
    contents_source: Literal["hint", "page", "html"] = "html"
    sections_hint_misses: tuple[str, ...] = ()
    source_pages: tuple[str, ...] = ()
    pages_without_text: tuple[int, ...] = ()


def _inside(char: dict, bounds: tuple) -> bool:
    left, top, right, bottom = bounds
    x = (char["x0"] + char["x1"]) / 2
    y = (char["top"] + char["bottom"]) / 2
    return left <= x < right and top <= y < bottom


def matching_brands(text: str, brands: list[tuple[re.Pattern, str]]) -> list[str]:
    return list(dict.fromkeys(code for pattern, code in brands if pattern.search(text)))


def brand_lines(text: str, brands: list[tuple[re.Pattern, str]]) -> list[str]:
    lines = []
    for line in text.split("\n"):
        lines.extend(map(brand_marker, matching_brands(line, brands)))
        lines.append(line)
    return lines


@dataclass(frozen=True)
class Fragment:
    left: float
    right: float
    size: float


def _column_fragments(line: dict, *, gap_em: float = 0.5) -> list[Fragment]:
    chars = line["chars"]
    splits = [
        index for index, (left, right) in enumerate(pairwise(chars), start=1)
        if right["x0"] - left["x1"] >= gap_em * max(left["size"], right["size"])
    ]
    fragments = []
    for start, end in pairwise([0, *splits, len(chars)]):
        part = chars[start:end]
        fragments.append(Fragment(part[0]["x0"], max(c["x1"] for c in part),
                                  max(c["size"] for c in part)))
    return fragments


def _prose_boundary(text: str, fragments: list[Fragment]) -> bool:
    return bool(
        _CHANGE_LABEL.fullmatch(text) or _TOC_LABEL.fullmatch(text)
        or (_NUMBERED.fullmatch(text) and (len(fragments) == 1 or _LEADERS.search(text)))
    )


def _continues_borderless_table(row: list[Fragment], headers: list[Fragment]) -> bool:
    left = headers[0]
    # Retain displaced values as evidence even when they do not align closely
    # enough to count as cells of the grid.
    return (row[0].left >= left.left + left.size
            or (len(row) > 1 and abs(row[0].left - left.left) <= 1))


def _matches_column(cell: Fragment, headers: list[Fragment]) -> bool:
    return any(abs(cell.left - header.left) <= 1 for header in headers)


def _borderless_rows(lines: list[dict]) -> set[int]:
    """Use the existing column heuristics only to identify rows to mark."""
    fragments = [_column_fragments(line) for line in lines]
    # Near a normal word gap, demand a repeated column start and keep the
    # result positioned. The tighter split can also occur within prose.
    dense = [_column_fragments(line, gap_em=0.3) for line in lines]
    marked = set()
    index = 0
    while index < len(lines):
        first = lines[index]
        headers = fragments[index]
        boundary = first["ruled"] or _prose_boundary(first["text"], headers)
        end = index + 1
        compact = False
        if not boundary and end < len(lines) and len(dense[index]) >= max(3, len(headers) + 1):
            row = dense[end]
            compact = (
                lines[end]["top"] - first["top"] <= 3 * max(cell.size for cell in headers)
                and _matches_column(row[0], dense[index][:1])
                and any(_matches_column(cell, dense[index][1:]) for cell in row[1:])
            )
            if compact:
                headers = dense[index]
        table_rows = dense if compact else fragments
        if len(headers) > 1 and not boundary:
            font_size = max(cell.size for cell in headers)
            row_gap = 3 * font_size
            while end < len(lines):
                if lines[end]["ruled"]:
                    break
                row = table_rows[end]
                gap = lines[end]["top"] - lines[end - 1]["top"]
                if gap > row_gap:
                    # An isolated value can sit on the same taller row rhythm
                    # as the next aligned row. Keep both with their headers.
                    if (len(row) == 1 and row[0].left >= headers[1].left - font_size
                            and end + 1 < len(lines)):
                        next_row = table_rows[end + 1]
                        next_gap = lines[end + 1]["top"] - lines[end]["top"]
                        if (gap <= 2 * row_gap and abs(next_gap - gap) <= font_size
                                and not _prose_boundary(lines[end + 1]["text"], next_row)
                                and _matches_column(next_row[0], headers[:1])
                                and any(_matches_column(cell, headers[1:]) for cell in next_row[1:])):
                            end += 2
                            continue
                    break
                if _matches_column(row[0], headers[:1]) and _prose_boundary(lines[end]["text"], row):
                    break
                if not _continues_borderless_table(row, headers):
                    # A first-column-only row between other table rows still
                    # belongs to the table. A prose paragraph can end it.
                    if (end + 1 == len(lines) or row[-1].right > headers[1].left
                        or not _continues_borderless_table(table_rows[end + 1], headers)):
                        break
                end += 1

        wide_gap = any(right.left - left.right >= 2 * max(left.size, right.size)
                       for left, right in pairwise(headers))
        if end > index + 1 or (wide_gap and not boundary):
            marked.update(range(index, end))
        index = end
    return marked


def _table_layout(text: str, page: int) -> str:
    fence = "`" * max(3, 1 + max((len(m[0]) for m in re.finditer(r"`+", text)), default=0))
    return f"\n{TABLE_MARKER.format(page)}\n{fence}text\n{text}\n{fence}\n"


def _page_blocks(page: Page, layout: TextMap, *, verify_headings: bool) -> list[Block]:
    # Use the same character map as extract_text(layout=True). Table detection
    # labels rows in this stream, so even text alongside a table stays in order.
    bounds = [table.bbox for table in page.find_tables()]
    glyphs: list[dict] = []
    row = 0
    rows = layout.as_string.split("\n")
    lines = []
    for text, char in chain(layout.tuples, (("\n", None),)):
        if text == "\n":
            if glyphs:
                lines.append({
                    "row": row, "chars": glyphs, "text": rows[row].strip(),
                    "top": min(c["top"] for c in glyphs),
                    "ruled": any(_inside(c, box) for box in bounds for c in glyphs),
                })
            row += 1
            glyphs = []
        elif char is not None and text.strip() and (not glyphs or glyphs[-1] is not char):
            glyphs.append(char)

    destinations = []
    if verify_headings:
        for annotation in page.annots:
            data = annotation["data"]
            if (getattr(data.get("Subtype"), "name", None) == "Link"
                    and ("Dest" in data or getattr(data.get("A", {}).get("S"), "name", None) == "GoTo")):
                destinations.append(tuple(annotation[key] for key in ("x0", "top", "x1", "bottom")))
    borderless = _borderless_rows(lines)
    blocks = []
    start = end = None
    for index, line in enumerate(lines):
        if index in borderless or line["ruled"]:
            if start is None:
                start = line["row"]
            end = line["row"]
            continue
        if start is not None:
            text = "\n".join(row.rstrip() for row in rows[start:end + 1])
            blocks.append(Block(page.page_number, _table_layout(text, page.page_number), table=True))
            start = end = None
        navigation = any(all(_inside(char, box) for char in line["chars"]) for box in destinations)
        blocks.append(Block(page.page_number, " ".join(line["text"].split()), navigation=navigation))
    if start is not None:
        text = "\n".join(row.rstrip() for row in rows[start:end + 1])
        blocks.append(Block(page.page_number, _table_layout(text, page.page_number), table=True))
    return blocks


def _match_headings(
    blocks: list[Block], hints: list[SectionHint],
) -> tuple[dict[int, tuple[int, str, str]], tuple[str, ...]]:
    """Locate the hinted lines using whitespace-only equality.

    A line explicitly marked as a jump to another position stays in the text.
    """
    headings = {}
    misses = []
    seen: set[tuple[str, str]] = set()
    numbered = {hint["number"] for hint in hints if hint["number"]}
    section_ids: set[str] = {"preamble"}
    cursor = 0
    for hint in hints:
        number, title = hint["number"], " ".join(hint["title"].split())
        expected = f"{number} {title}" if number else title
        if ((number, title) in seen or number in section_ids
                or (number and not re.fullmatch(NUMBER, number)) or not title):
            misses.append(f"Invalid or duplicate heading: {expected}")
            continue
        seen.add((number, title))
        if not number:
            # Unnumbered headings still need a stable citation ID in Markdown.
            slug = re.sub(r"[^\w]+|_", "-", title.casefold()).strip("-")
            number = base = f"heading-{slug}" if slug else "heading"
            suffix = 2
            while number in section_ids or number in numbered:
                number = f"{base}-{suffix}"
                suffix += 1
        section_ids.add(number)
        matches = []
        for start in range(cursor, len(blocks)):
            block = blocks[start]
            if not block.text or block.table or block.navigation:
                continue
            text = " ".join(block.text.split())
            end = start + 1
            while expected.startswith(text + " ") and end < len(blocks):
                continuation = blocks[end]
                if (not continuation.text or continuation.table or continuation.navigation
                        or continuation.page != block.page):
                    break
                text += " " + " ".join(continuation.text.split())
                end += 1
            if expected == text:
                matches.append((start, end))
        if not matches:
            misses.append(f"Missing or out of order in body: {expected}")
            continue
        if len(matches) > 1:
            misses.append(f"Ambiguous heading in body: {expected}")
        start, cursor = matches[0]
        headings[start] = (cursor, number, title)
    return ({} if misses else headings), tuple(misses)


def _sections(
    blocks: list[Block], brands: list[tuple[re.Pattern, str]],
    headings: dict[int, tuple[int, str, str]],
) -> list[SectionInput]:
    sections: list[SectionInput] = []
    lines: list[str] = []
    pending_pages: list[int] = []
    heading_end = 0

    def start_section(number: str, title: str, page: int) -> None:
        if sections:
            sections[-1]["text"] = "\n".join(lines)
            lines.clear()
        sections.append(SectionInput(number=number, title=title, pages=(page, page), text=""))

    for index, block in enumerate(blocks):
        if index < heading_end:
            continue
        if not block.text:
            pending_pages.append(block.page)
            continue
        first = pending_pages[0] if pending_pages else block.page
        heading = headings.get(index)
        if heading:
            heading_end, number, title = heading
            start_section(number, title, first)
        if not sections:
            start_section("preamble", "Preamble", first)
        for page in pending_pages:
            lines.append(f"<!-- p.{page} -->")
        pending_pages.clear()
        sections[-1]["pages"] = (sections[-1]["pages"][0], block.page)
        if heading:
            if codes := matching_brands(
                " ".join(item.text for item in blocks[index:heading_end]), brands,
            ):
                sections[-1]["heading_brands"] = codes
        else:
            lines.extend(_block_lines(block, brands))

    if not sections:
        # A document can contain only the configured clutter.
        start_section("preamble", "Preamble", pending_pages[0])
    for page in pending_pages:
        lines.append(f"<!-- p.{page} -->")
        sections[-1]["pages"] = (sections[-1]["pages"][0], page)
    sections[-1]["text"] = "\n".join(lines)
    return sections


def _block_lines(block: Block, brands: list[tuple[re.Pattern, str]]) -> list[str]:
    if block.table:
        return [*map(brand_marker, matching_brands(block.text, brands)), block.text]
    text = block.text.replace("<!--", r"\<!--")
    if text.startswith(">"):
        text = "\\" + text
    if fence := FENCE.fullmatch(text):
        offset = fence.start(1)
        text = text[:offset] + "\\" + text[offset:]
    return brand_lines(text, brands)


def extract_pdf(
    pdf: bytes, *, title: str,
    brands: list[tuple[re.Pattern, str]] | None = None,
    sections_hint: list[SectionHint] | None = None,
) -> Extraction:
    blocks: list[Block] = []
    original: list[str] = []
    missing_pages = []
    page_sections = []
    brands = brands or []
    with pdfplumber.open(BytesIO(pdf)) as document:
        for page in document.pages:
            number = page.page_number
            # Use a finer horizontal grid so closely spaced columns
            # keep their relative positions in the extractor's layout.
            layout = page.get_textmap(layout=True, x_density=LAYOUT_X_DENSITY)
            original.append(layout.as_string)
            if not layout.as_string.strip() and (
                any(char["text"].strip() for char in page.chars)
                or any(page.objects.get(kind) for kind in ("image", "line", "rect", "curve", "figure"))
            ):
                missing_pages.append(number)
            page_blocks = _page_blocks(page, layout, verify_headings=bool(sections_hint))
            blocks.extend([Block(number, ""), *page_blocks])
            lines = [line for block in page_blocks for line in _block_lines(block, brands)]
            page_sections.append(SectionInput(
                number=f"p{number}", title=f"{title} p.{number}", pages=(number, number),
                text="\n".join(lines),
            ))
            page.close()
    if not original:
        raise ValueError("no_pdf_pages")
    headings, misses = _match_headings(blocks, sections_hint or [])
    sections = _sections(blocks, brands, headings) if headings else page_sections
    return Extraction(
        sections, "\n".join(original), len(original),
        tables_marked=sum(block.table for block in blocks),
        contents_source="hint" if headings else "page", sections_hint_misses=misses,
        source_pages=tuple(original), pages_without_text=tuple(missing_pages),
    )
