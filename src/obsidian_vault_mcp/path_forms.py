"""Path spellings examined by the vault's mutation guards."""

import unicodedata
from urllib.parse import unquote


def segment_forms(path: str):
    """Yield raw and lexically collapsed segments for each decoded spelling."""
    for _ in range(5):
        raw = unicodedata.normalize("NFKC", path).replace("\\", "/").split("/")
        collapsed = []
        for segment in raw:
            if segment == "..":
                if collapsed:
                    collapsed.pop()
            elif segment not in ("", "."):
                collapsed.append(segment)
        yield raw, collapsed
        decoded = unquote(path)
        if decoded == path:
            break
        path = decoded


def folded_segments(segments) -> tuple[str, ...]:
    return tuple(segment.rstrip(" .").casefold() for segment in segments)
