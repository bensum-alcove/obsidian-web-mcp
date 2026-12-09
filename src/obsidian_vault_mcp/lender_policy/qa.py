"""Compare the multiplicity of numeric tokens in the source and canonical body."""

from collections import Counter
import re
import unicodedata

from .format import COMMENTS, parse_chapter

_AMOUNT = r"(?:\$[ \t]*)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)*(?:[ \t]*%)?"
_TOKEN = re.compile(rf"{_AMOUNT}(?:[ \t]*[-–—−][ \t]*{_AMOUNT})?")


def _number_counts(text: str) -> Counter[str]:
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans("–—−", "---"))
    return Counter(
        re.sub(r"[ \t,]", "", match[0])
        for match in _TOKEN.finditer(text)
    )


def numeric_qa(
    source_text: str, rendered_body: str, *, source_kind: str = "pdf",
    repeated_cells: tuple[str, ...] = (),
) -> tuple[str, str]:
    # Remove generated document chrome and section identifiers. The original
    # section number and title are lender text and count toward the check.
    parts = []
    for section in parse_chapter(rendered_body):
        number = section["number"]
        if number[0].isdigit():
            parts.append(f"{number} {section['title']}")
        elif number != "preamble":
            parts.append(section["title"])
        parts.append(COMMENTS.sub("", section["text"]))
    body = "\n".join(parts)
    expected = _number_counts(source_text)
    # Merged HTML cells are visible once in the source and repeated by design in Markdown.
    expected.update(_number_counts("\n".join(repeated_cells)))
    actual = _number_counts(body)
    mismatches = [
        f"{token}: {source_kind.upper()} {expected[token]}, capture {actual[token]}"
        for token in sorted(expected.keys() | actual.keys())
        if expected[token] != actual[token]
    ]
    return ("failed", "; ".join(mismatches)) if mismatches else ("passed", "")
