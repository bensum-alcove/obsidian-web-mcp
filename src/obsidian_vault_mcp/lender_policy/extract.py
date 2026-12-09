"""Extract ordered, verbatim sections and tables from the PDF text layer."""

from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise, zip_longest
import re
from typing import Literal, TypedDict

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.table import Table
from pdfplumber.utils import extract_text

from .format import FENCE, SectionInput, brand_marker, normalise

DEFAULT_CLUTTER = frozenset({"Logout", "Contact Us", "Comment on this policy", "Rate this policy"})
_NUMBERED = re.compile(r"^([0-9]+(?:\.[0-9]+)*)\s+(.+)$")
_TOC_LABEL = re.compile(r"(?:table of )?contents:?", re.IGNORECASE)
_CHANGE_LABEL = re.compile(
    r"(?:(?:document |version |revision )?history|change (?:history|log)|changelog):?",
    re.IGNORECASE,
)
_LEADERS = re.compile(r"\s*(?:\.{2,}|…+)\s*[0-9]+\s*$")
_PAGE_TRAILER = re.compile(r"\s+[0-9]+\s*$")
_TICKS = str.maketrans("√✔", "✓✓")


@dataclass(frozen=True)
class Block:
    page: int
    text: str
    table: str = ""


class SectionHint(TypedDict):
    number: str
    title: str


@dataclass(frozen=True)
class ContentsRow:
    line: str
    keys: set[tuple[str, str]]


@dataclass(frozen=True)
class Extraction:
    sections: list[SectionInput]
    source_text: str
    pages: int | None
    tables_rebuilt: int
    tables_unverified: int
    repeated_cells: tuple[str, ...] = ()
    contents_source: Literal["pdf", "hint", "none"] = "none"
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


def _borderless_blocks(page: Page, lines: list[dict]) -> list[tuple[tuple[float, float], Block]]:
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
            block = Block(page.page_number, first["text"])
        positioned.append(((first["top"], first["x0"]), block))
        index = end
    return positioned


def _page_blocks(page: Page, clutter: frozenset[str]) -> list[Block]:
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
    positioned.extend(_borderless_blocks(page, lines))
    return [block for _, block in sorted(positioned, key=lambda pair: pair[0])]


def _toc_entries(
    blocks: list[Block], start: int,
) -> tuple[int, set[tuple[str, str]], list[ContentsRow]]:
    """Find the first body heading matching the preceding contents catalogue."""
    entries: set[tuple[str, str]] = set()
    rows: list[tuple[int, ContentsRow]] = []
    history_start = None
    for index in range(start + 1, len(blocks)):
        block = blocks[index]
        if history_start is None and not block.table and _CHANGE_LABEL.fullmatch(block.text):
            history_start = index
        match = _NUMBERED.fullmatch(block.text) if not block.table else None
        if not match:
            continue
        number, title = match.groups()
        leaderless = _LEADERS.sub("", title)
        key = number, normalise(title)
        if key in entries and title == leaderless:
            return index, entries, [row for _, row in rows]
        if history_start is not None:
            continue
        keys = {(number, normalise(leaderless))}
        # Single spaces between a title and page number are common in PDFs.
        if without_page := _PAGE_TRAILER.sub("", leaderless):
            keys.add((number, normalise(without_page)))
        entries.update(keys)
        rows.append((index, ContentsRow(block.text, keys)))
    if history_start is not None and entries:
        # The history label delimits the catalogue even if the PDF contains
        # no matching body headings. History cannot supply those headings.
        return history_start, entries, [row for _, row in rows]
    # A dedicated contents page can end with a plain list even when none of
    # its headings recur in the body. A label followed by ordinary prose is
    # insufficient evidence of a catalogue.
    next_page = next((i for i in range(start + 1, len(blocks))
                      if blocks[i].page > blocks[start].page), len(blocks))
    page_rows = [row for index, row in rows if index < next_page]
    if (next_page < len(blocks) and page_rows
            and len(page_rows) == next_page - start - 1):
        return next_page, {key for row in page_rows for key in row.keys}, page_rows
    # An unmatchable heading could be a partial or differently formatted TOC.
    # Keep every entry verbatim and resume numbering after its last leader row.
    leader_rows = [
        index for index in range(start + 1, len(blocks)) if _LEADERS.search(blocks[index].text)
    ]
    end = leader_rows[-1] + 1 if leader_rows else start + 1
    return end, set(), [row for index, row in rows if index < end]


def _hint_key(hint: SectionHint) -> tuple[str, str]:
    return hint["number"], normalise(hint["title"])


def _hint_misses(
    hints: list[SectionHint], catalogue: list[ContentsRow] | None,
    body_headings: dict[tuple[str, str], int],
) -> tuple[str, ...]:
    lines = [f"{hint['number']} {hint['title']}" for hint in hints]
    keys = [_hint_key(hint) for hint in hints]
    misses = []
    if catalogue is not None:
        for item, row in zip_longest(zip(keys, lines, strict=True), catalogue):
            if item is None:
                misses.append(f"Missing from hint (PDF contents): {row.line}")
            elif row is None:
                misses.append(f"Missing from PDF contents: {item[1]}")
            elif item[0] not in row.keys:
                misses.append(f"Hint: {item[1]} (PDF contents: {row.line})")
    previous = -1
    for key, line in zip(keys, lines, strict=True):
        index = body_headings.get(key, -1)
        if index <= previous:
            misses.append(f"Missing or out of order in body: {line}")
        else:
            previous = index
    return tuple(misses)


def _sections(
    blocks: list[Block], brands: list[tuple[re.Pattern, str]],
    sections_hint: list[SectionHint] | None,
) -> tuple[list[SectionInput], Literal["pdf", "hint", "none"], tuple[str, ...]]:
    sections: list[SectionInput] = []
    lines: list[str] = []
    seen: set[str] = set()
    pending_pages: list[int] = []
    toc_start = next((i for i, block in enumerate(blocks)
                      if not block.table and _TOC_LABEL.fullmatch(block.text)), -1)
    toc_end, entries, catalogue = _toc_entries(blocks, toc_start) if toc_start >= 0 else (-1, set(), [])
    contents_source: Literal["pdf", "hint", "none"] = "none"
    if catalogue:
        contents_source = "pdf"
        if sections_hint is not None:
            entries = {key for row in catalogue for key in row.keys}
    elif sections_hint:
        contents_source = "hint"
        entries = {_hint_key(hint) for hint in sections_hint}
    closing_history = False
    body_headings: dict[tuple[str, str], int] = {}

    def start_section(number: str, title: str, page: int) -> None:
        if sections:
            sections[-1]["text"] = "\n".join(lines)
            lines.clear()
        seen.add(number)
        sections.append(SectionInput(number=number, title=title, pages=(page, page), text=""))

    for index, block in enumerate(blocks):
        if not block.text:
            pending_pages.append(block.page)
            continue
        first = pending_pages[0] if pending_pages else block.page
        if index == toc_start:
            start_section("toc", block.text, first)
            heading = True
        elif (not block.table and "change-history" not in seen and _CHANGE_LABEL.fullmatch(block.text)
              and (not toc_start < index < toc_end
                   or any(item.text for item in blocks[index + 1:toc_end]))):
            closing_history = any(number[0].isdigit() for number in seen)
            start_section("change-history", block.text, first)
            heading = True
        else:
            match = _NUMBERED.fullmatch(block.text) if not block.table else None
            in_history = bool(sections and sections[-1]["number"] == "change-history")
            history_entry = (contents_source != "hint" and in_history
                             and (closing_history or index < toc_start))
            heading = bool(
                match and match[1] not in seen and not toc_start < index < toc_end
                and not history_entry
                and (not entries or (contents_source == "pdf" and index < toc_start)
                     or (match[1], normalise(match[2])) in entries)
            )
            if heading:
                start_section(*match.groups(), first)
                if sections_hint is not None and index >= toc_end:
                    body_headings[match[1], normalise(match[2])] = index
        if not sections:
            start_section("preamble", "Preamble", first)
        for page in pending_pages:
            lines.append(f"<!-- p.{page} -->")
        pending_pages.clear()
        sections[-1]["pages"] = (sections[-1]["pages"][0], block.page)
        if heading:
            if codes := matching_brands(block.text, brands):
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
    misses = _hint_misses(
        sections_hint, catalogue if contents_source == "pdf" else None, body_headings,
    ) if sections_hint is not None else ()
    return sections, contents_source, misses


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
            blocks.extend(_page_blocks(page, clutter))
            page.close()
    if not any(text.strip() for text in original):
        raise ValueError("no_text_layer")
    sections, contents_source, misses = _sections(blocks, brands or [], sections_hint)
    return Extraction(
        sections, "\n".join(original), len(original),
        sum(block.table == "rebuilt" for block in blocks),
        sum(block.table == "unverified" for block in blocks),
        contents_source=contents_source, sections_hint_misses=misses,
    )
