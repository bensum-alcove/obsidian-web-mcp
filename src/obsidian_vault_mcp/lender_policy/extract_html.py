"""Extract visible lender text and tables from a saved HTML document."""

from collections.abc import Callable, Iterator
import re
import unicodedata
from xml.etree.ElementTree import Element

import html5lib

from .extract import (
    Extraction, brand_lines, matching_brands,
)
from .format import SectionInput

_HEADINGS = {f"h{level}": level for level in range(1, 7)}
_HIDDEN_TAGS = {"script", "style", "nav", "header", "footer", "template", "head"}
_UI_CLASSES = {"cookie-banner", "cookie-consent", "cookie-notice", "nav-menu", "global-navigation"}
_BLOCKS = {
    "address", "article", "aside", "blockquote", "br", "caption", "dd", "div", "dl", "dt",
    "details", "fieldset", "figcaption", "figure", "form", "hr", "li", "main", "ol", "p", "pre",
    "section", "summary", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul", *_HEADINGS,
}
_DISPLAY_NONE = re.compile(r"(?:^|;)\s*display\s*:\s*none\s*(?:!\s*important\s*)?(?:;|$)", re.I)
_CSS_COMMENTS = re.compile(r"/\*.*?\*/", re.S)
_NUMBERED_HEADING = re.compile(r"([0-9]+(?:\.[0-9]+)*)(?:[.)])?\s+(.+)")
TABLE_TAGS = {"table", "caption", "thead", "tbody", "tfoot", "tr", "th", "td", "col", "colgroup"}


def _structural_ui(tag: str, attrs: dict) -> bool:
    classes = attrs.get("class", "").split()
    return (tag in _HIDDEN_TAGS or attrs.get("role") in {"menu", "menubar", "navigation"}
            or bool(_UI_CLASSES.intersection([attrs.get("id"), *classes])))


def _hidden(attrs: dict, *, disclosure: bool) -> bool:
    return bool(
        _DISPLAY_NONE.search(_CSS_COMMENTS.sub("", attrs.get("style", "")))
        or (not disclosure and ("hidden" in attrs or attrs.get("aria-hidden", "").strip().lower() == "true"))
    )


def _toggle_targets(tag: str, attrs: dict) -> list[str]:
    if tag in {"button", "a", "summary"} or attrs.get("role") == "button":
        return attrs.get("aria-controls", "").split()
    return []


def _nab_toggle(tag: str, attrs: dict) -> bool:
    return tag == "button" and "aria-expanded" in attrs


def _nab_panel(tag: str, attrs: dict) -> bool:
    return tag == "div" and "accordion__content" in attrs.get("class", "").split()


def _visibility(body: Element) -> Callable[[Element], bool]:
    targets = set()
    panels = set()

    def scan(node: Element) -> None:
        if not isinstance(node.tag, str) or _structural_ui(node.tag, node.attrib):
            return
        targets.update(_toggle_targets(node.tag, node.attrib))
        if node.tag == "broker-accordion" and any(_nab_toggle(e.tag, e.attrib) for e in node.iter()):
            panels.update(e for e in node.iter() if _nab_panel(e.tag, e.attrib))
        for child in node:
            scan(child)

    scan(body)

    def visible(node: Element) -> bool:
        return (isinstance(node.tag, str) and not _structural_ui(node.tag, node.attrib)
                and not _hidden(node.attrib, disclosure=node in panels or node.get("id") in targets))

    return visible


def _blocks(
    root: Element, visible: Callable[[Element], bool], *, structured: bool,
) -> Iterator[tuple[str, str | Element]]:
    """Join inline text and emit separate blocks at visible HTML boundaries."""
    buffer: list[str] = []

    def flush():
        text = " ".join("".join(buffer).split())
        buffer.clear()
        if text:
            yield "", text

    def visit(node: Element):
        if not visible(node):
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


def _visible_text(node: Element, visible: Callable[[Element], bool]) -> str:
    return "\n".join(text for _, text in _blocks(node, visible, structured=False))


def _escape_markup(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;")


def _escape_line(text: str) -> str:
    # Keep lender prose literal when it resembles a Markdown block.
    text = re.sub(r"^([0-9]+)([.)])(?= )", lambda m: m[1] + "\\" + m[2], _escape_markup(text))
    return re.sub(r"^(?=[#`~>]|[-+*] )", lambda m: "\\", text)


def _render_table(node: Element, visible: Callable[[Element], bool]) -> str:
    """Render table structure without copying markup that can execute or fetch."""
    if not visible(node):
        return ""
    tag = node.tag
    if tag == "br":
        return "<br>"
    content = _escape_markup(node.text or "")
    content += "".join(_render_table(child, visible) + _escape_markup(child.tail or "") for child in node)
    if tag not in TABLE_TAGS:
        return f"<br>{content}<br>" if tag in _BLOCKS else content
    spans = ("colspan", "rowspan") if tag in {"td", "th"} else ("span",) if tag in {"col", "colgroup"} else ()
    attributes = "".join(
        f' {name}="{value}"' for name in spans
        if re.fullmatch(r"[0-9]+", value := node.get(name, "").strip())
    )
    opening = f"<{tag}{attributes}>"
    return opening if tag == "col" else f"{opening}{content}</{tag}>"


def extract_html(
    source: bytes, *,
    brands: list[tuple[re.Pattern, str]] | None = None,
    clutter: frozenset[str] = frozenset(),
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
    visible = _visibility(body)
    sections: list[SectionInput] = []
    numbers = {"preamble"}
    lines: list[str] = []

    def start(number: str, title: str, level: int) -> None:
        if sections:
            sections[-1]["text"] = "\n".join(lines)
            lines.clear()
        sections.append(SectionInput(number=number, title=title, pages=None, level=level, text=""))

    for tag, block in _blocks(body, visible, structured=True):
        if tag == "table":
            # The parser's DOM order matches the visible-text traversal.
            text = "\n" + re.sub(r"\s+", " ", _render_table(block, visible)) + "\n"
        else:
            text = " ".join(_visible_text(block, visible).split()) if tag else block
            if not text or text in clutter:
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
    return Extraction(sections, None)
