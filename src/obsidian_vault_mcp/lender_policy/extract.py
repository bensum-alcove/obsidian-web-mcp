"""Extract ordered, verbatim sections and tables from the PDF text layer."""

from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
import re
from typing import Literal, TypedDict

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.table import Table
from pdfplumber.utils import extract_text

from .format import FENCE, NUMBER, SectionInput, brand_marker

DEFAULT_CLUTTER = frozenset({"Logout", "Contact Us", "Comment on this policy", "Rate this policy"})
_NUMBERED = re.compile(r"^([0-9]+(?:\.[0-9]+)*)\s+(.+)$")
_TOC_LABEL = re.compile(r"(?:table of )?contents:?", re.IGNORECASE)
_CHANGE_LABEL = re.compile(
    r"(?:(?:document |version |revision )?history|change (?:history|log)|changelog):?",
    re.IGNORECASE,
)
_LEADERS = re.compile(r"\s*(?:\.{2,}|…+)\s*[0-9]+\s*$")
_TICKS = str.maketrans("√✔", "✓✓")


@dataclass(frozen=True)
class Block:
    page: int
    text: str
    table: str = ""
    navigation: bool = False


class SectionHint(TypedDict):
    number: str
    title: str


@dataclass(frozen=True)
class Extraction:
    sections: list[SectionInput]
    source_text: str
    pages: int | None
    tables_rebuilt: int
    tables_unverified: int
    repeated_cells: tuple[str, ...] = ()
    contents_source: Literal["hint", "none"] = "none"
    sections_hint_misses: tuple[str, ...] = ()


def _inside(char: dict, bounds: tuple) -> bool:
    left, top, right, bottom = bounds
    x = (char["x0"] + char["x1"]) / 2
    y = (char["top"] + char["bottom"]) / 2
    return left <= x < right and top <= y < bottom


def _table_grid(table: Table, chars: list[dict]) -> list[list[str]] | None:
    cells = {
        cell: value
        for row, values in zip(table.rows, table.extract(), strict=True)
        for cell, value in zip(row.cells, values, strict=True)
        if cell is not None
    }
    xs = sorted({x for left, _, right, _ in cells for x in (left, right)})
    ys = sorted({y for _, top, _, bottom in cells for y in (top, bottom)})
    x_indices = {x: i for i, x in enumerate(xs)}
    y_indices = {y: i for i, y in enumerate(ys)}
    grid = [[None] * (len(xs) - 1) for _ in range(len(ys) - 1)]
    for (left, top, right, bottom), value in cells.items():
        for y in range(y_indices[top], y_indices[bottom]):
            for x in range(x_indices[left], x_indices[right]):
                if grid[y][x] is not None:
                    return None
                grid[y][x] = value
    if not grid or any(value is None for row in grid for value in row):
        return None
    if any(sum(_inside(char, bbox) for bbox in cells) != 1 for char in chars):
        return None
    # Preserve the lender's line breaks inside cells, escaping only pipe syntax.
    return [[value.replace("|", r"\|").replace("\n", "<br>").translate(_TICKS)
             for value in row] for row in grid]


def _table_block(page: Page, table: Table, chars: list[dict]) -> Block:
    grid = _table_grid(table, chars)
    if grid is None:
        return Block(page.page_number, unverified_table(extract_text(chars, layout=True)), "unverified")
    return Block(page.page_number, render_table(grid), "rebuilt")


def unverified_table(text: str) -> str:
    text = text.strip("\n")
    fence = "`" * max(3, 1 + max((len(m[0]) for m in re.finditer(r"`+", text)), default=0))
    return (f"\n<!-- table-unverified: cells do not form a complete, unambiguous grid -->\n"
            f"{fence}text\n{text}\n{fence}\n")


def render_table(grid: list[list[str]]) -> str:
    def row(values: list[str]) -> str:
        return "| " + " | ".join(values) + " |"

    text = "\n".join([row(grid[0]), row(["---"] * len(grid[0])), *(row(v) for v in grid[1:])])
    return f"\n{text}\n"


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
    text: str


def _column_fragments(line: dict, *, gap_em: float = 0.5) -> list[Fragment]:
    chars = line["chars"]
    # Nearby rows must corroborate the candidate splits before rebuilding.
    splits = [
        index for index, (left, right) in enumerate(pairwise(chars), start=1)
        if right["x0"] - left["x1"] >= gap_em * max(left["size"], right["size"])
    ]
    if not splits:
        return [Fragment(line["x0"], max(c["x1"] for c in chars),
                         max(c["size"] for c in chars), line["text"])]
    # The line's text map adds spaces without backing glyphs. Keep those
    # spaces within a fragment, including the lender's multiword cell text.
    text = line["text"]
    offsets = [match.start() for match in re.finditer(r"[^ ]", text)] + [len(text)]
    fragments = []
    for start, end in pairwise([0, *splits, len(chars)]):
        part = chars[start:end]
        fragments.append(Fragment(part[0]["x0"], max(c["x1"] for c in part),
                                  max(c["size"] for c in part), text[offsets[start]:offsets[end]].rstrip()))
    return fragments


def _column_layout(rows: list[list[Fragment]]) -> str:
    origin = min(row[0].left for row in rows)
    # Use a common horizontal scale and visible padding. Collapsing whitespace
    # for the section hash must preserve both the offsets and the empty cells.
    points_per_char = min(7.25, min(
        ((right.left - left.left) / (len(left.text) + 2)
         for row in rows for left, right in pairwise(row)), default=7.25
    ))
    lines = []
    for row in rows:
        line = ""
        for cell in row:
            offset = round((cell.left - origin) / points_per_char)
            line = line.ljust(offset, "·") + cell.text
        lines.append(line)
    return "\n".join(lines)


def _borderless_grid(rows: list[list[Fragment]]) -> list[list[str]] | None:
    headers = rows[0]
    if len(rows) < 2 or any(not cell.text.strip() for cell in headers):
        return None
    if any(len(row) != len(headers) for row in rows):
        return None
    for row in rows:
        for i, (cell, header) in enumerate(zip(row, headers, strict=True)):
            if abs(cell.left - header.left) > 1:
                return None
            if i + 1 < len(headers):
                boundary = headers[i + 1].left
                if boundary - header.left < 2 * max(header.size, cell.size) or cell.right > boundary:
                    return None
    return [[cell.text.replace("|", r"\|").translate(_TICKS) for cell in row] for row in rows]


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


def _borderless_blocks(
    page: Page, lines: list[dict], destinations: list[tuple],
) -> list[tuple[tuple[float, float], Block]]:
    fragments = [_column_fragments(line) for line in lines]
    # Near a normal word gap, demand a repeated column start and keep the
    # result positioned. The tighter split can also occur within prose.
    dense = [_column_fragments(line, gap_em=0.3) for line in lines]
    positioned = []
    index = 0
    while index < len(lines):
        first = lines[index]
        headers = fragments[index]
        boundary = _prose_boundary(first["text"], headers)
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
            rows = table_rows[index:end]
            grid = None if compact else _borderless_grid(rows)
            block = (Block(page.page_number, render_table(grid), "rebuilt") if grid is not None
                     else Block(page.page_number, unverified_table(_column_layout(rows)), "unverified"))
        else:
            navigation = any(
                all(_inside(char, bounds) for char in first["chars"] if char["text"].strip())
                for bounds in destinations
            )
            block = Block(page.page_number, first["text"], navigation=navigation)
        positioned.append(((first["top"], first["x0"]), block))
        index = end
    return positioned


def _page_blocks(page: Page, clutter: frozenset[str], *, verify_headings: bool) -> list[Block]:
    tables = page.find_tables()
    positioned = [
        ((table.bbox[1], table.bbox[0]),
         _table_block(page, table, [char for char in page.chars if _inside(char, table.bbox)]))
        for table in tables
    ]
    prose = page.filter(
        lambda obj: obj["object_type"] == "char" and not any(_inside(obj, t.bbox) for t in tables)
    )
    lines = [line for line in prose.extract_text_lines()
             if line["text"] not in clutter and not line["text"].startswith("Home View")]
    destinations = []
    if verify_headings:
        for annotation in page.annots:
            data = annotation["data"]
            if (getattr(data.get("Subtype"), "name", None) == "Link"
                    and ("Dest" in data or getattr(data.get("A", {}).get("S"), "name", None) == "GoTo")):
                destinations.append(tuple(annotation[key] for key in ("x0", "top", "x1", "bottom")))
    positioned.extend(_borderless_blocks(page, lines, destinations))
    return [block for _, block in sorted(positioned, key=lambda pair: pair[0])]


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
            text = block.text
            if not block.table and (fence := FENCE.fullmatch(text)):
                offset = fence.start(1)
                text = text[:offset] + "\\" + text[offset:]
            lines.extend(brand_lines(text, brands))

    if not sections:
        # A document can contain only the configured clutter.
        start_section("preamble", "Preamble", pending_pages[0])
    for page in pending_pages:
        lines.append(f"<!-- p.{page} -->")
        sections[-1]["pages"] = (sections[-1]["pages"][0], page)
    sections[-1]["text"] = "\n".join(lines)
    return sections


def extract_pdf(
    pdf: bytes, *, clutter: frozenset[str] = DEFAULT_CLUTTER,
    brands: list[tuple[re.Pattern, str]] | None = None,
    sections_hint: list[SectionHint] | None = None,
) -> Extraction:
    blocks: list[Block] = []
    original: list[str] = []
    with pdfplumber.open(BytesIO(pdf)) as document:
        for page in document.pages:
            original.append(page.extract_text())
            blocks.append(Block(page.page_number, ""))
            blocks.extend(_page_blocks(page, clutter, verify_headings=bool(sections_hint)))
            page.close()
    if not any(text.strip() for text in original):
        raise ValueError("no_text_layer")
    headings, misses = _match_headings(blocks, sections_hint or [])
    sections = _sections(blocks, brands or [], headings)
    return Extraction(
        sections, "\n".join(original), len(original),
        sum(block.table == "rebuilt" for block in blocks),
        sum(block.table == "unverified" for block in blocks),
        contents_source="hint" if sections_hint else "none", sections_hint_misses=misses,
    )
