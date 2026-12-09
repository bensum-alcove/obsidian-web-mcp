"""Read saved HTML with the standard library for the capture check."""

from html.parser import HTMLParser

from html5lib._inputstream import HTMLBinaryInputStream

from .extract_html import (
    _BLOCKS, _hidden, _nab_panel, _nab_toggle, _structural_ui, _toggle_targets,
)

_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())


class _VisibleText(HTMLParser):
    def __init__(self, text: str, clutter: frozenset[str]):
        super().__init__(convert_charrefs=True)
        self.clutter = clutter
        self.events = []
        self.stack = []
        self.targets = set()
        self.accordions = set()
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = {name: value or "" for name, value in attrs}
        # These tags can end an earlier sibling without an explicit close.
        if tag in {"td", "th", "tr", "li", "p"}:
            siblings = {"th", "td"} if tag in {"th", "td"} else {tag}
            if self.stack and self.stack[-1][0] in siblings:
                self.handle_endtag(self.stack[-1][0])
        if tag != "p" and tag in _BLOCKS and self.stack and self.stack[-1][0] == "p":
            self.handle_endtag("p")
        accordion = next((key for name, key, _ in reversed(self.stack)
                          if name == "broker-accordion"), None)
        chrome = _structural_ui(tag, attrs) or bool(self.stack and self.stack[-1][2])
        key = len(self.events)
        if not chrome:
            self.targets.update(_toggle_targets(tag, attrs))
            if accordion is not None and _nab_toggle(tag, attrs):
                self.accordions.add(accordion)
        self.events.append(("start", tag, key, attrs, accordion, chrome))
        if tag not in _VOID:
            self.stack.append((tag, key, chrome))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                for name, key, _ in reversed(self.stack[index:]):
                    self.events.append(("end", name, key))
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.events.append(("data", data))

    def visible_text(self) -> str:
        blocks = []
        buffer = []
        hidden_until = None
        table_depth = 0

        def boundary():
            block = " ".join("".join(buffer).split())
            if block and (table_depth or block not in self.clutter):
                blocks.append(block)
            buffer.clear()

        for kind, value, *rest in self.events:
            if hidden_until is not None:
                if kind == "end" and rest[0] == hidden_until:
                    hidden_until = None
                continue
            if kind == "data":
                buffer.append(value)
                continue
            if kind == "start":
                key, attrs, accordion, chrome = rest
                disclosure = (attrs.get("id") in self.targets
                              or (accordion in self.accordions and _nab_panel(value, attrs)))
                if chrome or _hidden(attrs, disclosure=disclosure):
                    if value not in _VOID:
                        hidden_until = key
                    continue
            if value in _BLOCKS:
                boundary()
            if value == "table":
                table_depth += 1 if kind == "start" else -1
        boundary()
        return "\n".join(blocks)


def visible_html(source: bytes, clutter: frozenset[str]) -> str:
    try:
        source.decode("utf-8")
    except UnicodeDecodeError:
        fallback = "windows-1252"
    else:
        fallback = "utf-8"
    # Use the same HTML encoding rules for the bytes. Parse markup independently.
    stream = HTMLBinaryInputStream(source, default_encoding=fallback, useChardet=False)
    text = stream.dataStream.read().replace("\r\n", "\n").replace("\r", "\n")
    return _VisibleText(text, clutter).visible_text()
