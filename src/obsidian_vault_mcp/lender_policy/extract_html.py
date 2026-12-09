"""Extract visible lender text and tables from a saved HTML document."""

from collections.abc import Iterator
import re
import unicodedata
from xml.etree.ElementTree import Element

import html5lib

from .extract import (
    DEFAULT_CLUTTER, Extraction, brand_lines, matching_brands, render_table, unverified_table,
)
from .format import SectionInput

_HEADINGS = {f"h{level}": level for level in range(1, 7)}
_HIDDEN_TAGS = {"script", "style", "nav", "header", "footer", "template"}
_BLOCKS = {
    "address", "article", "aside", "blockquote", "br", "caption", "dd", "div", "dl", "dt",
    "fieldset", "figcaption", "figure", "form", "hr", "li", "main", "ol", "p", "pre",
    "section", "summary", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul", *_HEADINGS,
}
_DISPLAY_NONE = re.compile(r"(?:^|;)\s*display\s*:\s*none\s*(?:!\s*important\s*)?(?:;|$)", re.I)
_CSS_COMMENTS = re.compile(r"/\*.*?\*/", re.S)
_NUMBERED_HEADING = re.compile(r"([0-9]+(?:\.[0-9]+)*)(?:[.)])?\s+(.+)")
_MAX_TABLE_CELLS = 100_000
_TICKS = str.maketrans("√✔", "✓✓")


def _visible(node: Element) -> bool:
    return (
        isinstance(node.tag, str) and node.tag not in _HIDDEN_TAGS
        and "hidden" not in node.attrib
        and node.get("aria-hidden", "").strip().casefold() != "true"
        and not _DISPLAY_NONE.search(_CSS_COMMENTS.sub("", node.get("style", "")))
    )


def _blocks(root: Element, *, structured: bool) -> Iterator[tuple[str, str | Element]]:
    """Join inline text and emit separate blocks at visible HTML boundaries."""
    buffer: list[str] = []

    def flush():
        text = " ".join("".join(buffer).split())
        buffer.clear()
        if text:
            yield "", text

    def visit(node: Element):
        if not _visible(node):
            return
        if structured and (node.tag in _HEADINGS or node.tag == "table"):
            yield from flush()
            yield node.tag, node
            return
        boundary = node.tag in _BLOCKS
        if boundary:
            yield from flush()
        if node.text:
            buffer.append(node.text)
        for child in node:
            yield from visit(child)
            if child.tail:
                buffer.append(child.tail)
        if boundary:
            yield from flush()

    yield from visit(root)
    yield from flush()


def _visible_text(node: Element) -> str:
    return "\n".join(text for _, text in _blocks(node, structured=False))


def _escape_markup(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;")


def _escape_line(text: str) -> str:
    # Keep lender prose literal when it resembles a Markdown block.
    text = re.sub(r"^([0-9]+)([.)])(?= )", lambda m: m[1] + "\\" + m[2], _escape_markup(text))
    return re.sub(r"^(?=[#`~>]|[-+*] )", lambda m: "\\", text)


def _has_nested_table(node: Element) -> bool:
    return any(child.tag == "table" or _has_nested_table(child) for child in node if _visible(child))


def _table_grid(table: Element) -> tuple[list[list[str]], list[str]] | None:
    if _has_nested_table(table):
        return None

    cells: dict[tuple[int, int], str] = {}
    repeated: list[str] = []
    height = 0
    width = 0
    for group in table:
        if group.tag not in {"thead", "tbody", "tfoot"}:
            continue
        rows = [row for row in group if row.tag == "tr"]
        # Hidden rows can change the meaning of row spans. Keep their visible
        # neighbours in an unverified block when the rows cannot be mapped.
        if not _visible(group) or any(not _visible(row) for row in rows):
            return None
        for offset, row in enumerate(rows):
            y = height + offset
            x = 0
            for cell in row:
                if cell.tag not in {"td", "th"}:
                    continue
                while (y, x) in cells:
                    x += 1
                try:
                    rowspan = int(cell.get("rowspan", "1")) or len(rows) - offset
                    colspan = int(cell.get("colspan", "1"))
                except ValueError:
                    return None
                if not 1 <= rowspan <= len(rows) - offset or not 1 <= colspan <= 1000:
                    return None
                if len(cells) + rowspan * colspan > _MAX_TABLE_CELLS:
                    return None
                text = _visible_text(cell)
                value = _escape_markup(text).replace("|", r"\|").replace("\n", "<br>").translate(_TICKS)
                for dy in range(rowspan):
                    for dx in range(colspan):
                        key = (y + dy, x + dx)
                        if key in cells:
                            return None
                        cells[key] = value
                repeated.extend([text] * (rowspan * colspan - 1))
                x += colspan
            width = max(width, x)
        height += len(rows)

    if not cells or len(cells) != height * width:
        return None
    return [[cells[y, x] for x in range(width)] for y in range(height)], repeated


def extract_html(
    source: bytes, *, clutter: frozenset[str] = DEFAULT_CLUTTER,
    brands: list[tuple[re.Pattern, str]] | None = None,
) -> Extraction:
    # Saved bytes may lack the HTTP charset header. Keep declared HTML encodings
    # authoritative and use a deterministic fallback when no charset is present.
    try:
        source.decode("utf-8")
    except UnicodeDecodeError:
        fallback = "windows-1252"
    else:
        fallback = "utf-8"
    document = html5lib.parse(
        source, namespaceHTMLElements=False, default_encoding=fallback, useChardet=False,
    )
    body = document.find("body")
    source_text = _visible_text(body)
    sections: list[SectionInput] = []
    numbers = {"preamble"}
    lines: list[str] = []
    rebuilt = unverified = 0
    repeated_cells: list[str] = []

    def start(number: str, title: str, level: int) -> None:
        if sections:
            sections[-1]["text"] = "\n".join(lines)
            lines.clear()
        sections.append(SectionInput(number=number, title=title, pages=None, level=level, text=""))

    for tag, block in _blocks(body, structured=True):
        if tag == "table":
            grid = _table_grid(block)
            if grid is None:
                unverified += 1
                text = unverified_table(_visible_text(block))
            else:
                rebuilt += 1
                rows, repeated = grid
                repeated_cells.extend(repeated)
                captions = [_escape_line(_visible_text(child)) for child in block if child.tag == "caption"]
                text = "\n".join([*captions, render_table(rows)])
        else:
            text = " ".join(_visible_text(block).split()) if tag else block
            if not text or text in clutter or text.startswith("Home View"):
                continue
            if tag in _HEADINGS:
                match = _NUMBERED_HEADING.fullmatch(text)
                if match and match[1] not in numbers:
                    number, title = match.groups()
                    level = min(number.count(".") + 2, 6)
                else:
                    slug = re.sub(r"[\W_]+", "-", unicodedata.normalize("NFKC", text).casefold()).strip("-")
                    if not slug or not slug[0].isalpha():
                        slug = "section" + ("-" + slug if slug else "")
                    number, title, level = slug, text, max(2, _HEADINGS[tag])
                    suffix = 2
                    while number in numbers:
                        number = f"{slug}-{suffix}"
                        suffix += 1
                numbers.add(number)
                start(number, _escape_markup(title), level)
                if codes := matching_brands(text, brands or []):
                    sections[-1]["heading_brands"] = codes
                continue
            text = _escape_line(text)

        if not sections:
            start("preamble", "Preamble", 2)
        lines.extend(brand_lines(text, brands or []))

    if not sections:
        start("preamble", "Preamble", 2)
    sections[-1]["text"] = "\n".join(lines)
    return Extraction(sections, source_text, None, rebuilt, unverified, tuple(repeated_cells))
