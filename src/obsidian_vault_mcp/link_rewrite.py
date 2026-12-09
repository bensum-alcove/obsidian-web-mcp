"""Link-safe moves: keep wikilinks working when a note or folder is moved.

Obsidian rewrites links that point at a note when the note is renamed or
moved; ``vault_move`` used to leave every such link broken. ``execute_move``
is the one entry point: it plans every link edit against the pre-move vault,
performs the move through ``vault.move_path`` (unchanged: same locks, guards,
revision check and ledger event), then writes each edited file through
``vault.write_file_atomic`` -- the server's one atomic write path, with the
same revision/conflict handling, write contract, BO guard, mutation ledger
and (via the server wrapper) index refresh. There is no second write
mechanism here.

What is rewritten (``.md`` notes only; folder moves apply the same rules to
every note under the folder):

* ``[[old]]`` / ``[[old.md]]`` with an optional ``|alias``, ``#heading`` or
  ``#^block`` suffix, embeds ``![[old]]``, and quoted wikilinks in YAML
  frontmatter. Matching is on the full vault-relative path, with or without
  ``.md``; the suffix and the original extension style are kept.
* Bare-basename links (``[[Smith, John]]``) only when the basename changes
  AND exactly one note in the vault had that basename before the move
  (Obsidian's resolution rule); otherwise the link is left alone and
  reported in ``links_ambiguous``. A partial-path link (``[[Sub/Note]]``)
  that resolved to a moved note is also left alone and reported there.

What is never touched: fenced code blocks and inline code spans (so
documentation examples stay literal), and anything under a dot-directory
(``.trash/``, ``.git/``, ``.obsidian/``, ...). ``.canvas`` and ``.base``
files that mention the old path are reported in ``links_not_rewritten``, not
edited. Markdown-style links (``[text](old.md)``) are out of scope.

Matching is case-sensitive on the path (Obsidian itself is case-insensitive;
a missed rewrite is reported by nothing, a wrong rewrite would be silent
corruption, so this errs towards leaving links alone).
"""

from __future__ import annotations

import bisect
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .lender_policy.guard import Mutation
from . import bo_guard, config, vault
from .write_contract import PathMutationContext

MD_SUFFIX = ".md"
REPORT_ONLY_SUFFIXES = (".canvas", ".base")

# [[target]] -- target may carry |alias, #heading, #^block. No newline inside.
_WIKILINK = re.compile(r"\[\[([^\[\]\n]*?)\]\]")
# First alias/heading separator inside a link body. `\|` is the table-safe
# escaped pipe; its backslash belongs to the suffix, not the target.
_SUFFIX_START = re.compile(r"\\?\||#")
_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)((?:(?!\n[ \t]*\n).)*?)(?<!`)\1(?!`)", re.S)
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")


# ---------------------------------------------------------------------------
# Text scanning
# ---------------------------------------------------------------------------

def _frontmatter_end(text: str) -> int:
    """Offset just past a leading YAML frontmatter block, else 0."""
    if not (text.startswith("---\n") or text.startswith("---\r\n")):
        return 0
    offset = text.index("\n") + 1
    for line in text[offset:].split("\n"):
        stripped = line.rstrip("\r")
        offset += len(line) + 1
        if stripped in ("---", "..."):
            return min(offset, len(text))
    return 0


def _code_spans(text: str, start: int) -> list[tuple[int, int]]:
    """Sorted, non-overlapping [start, end) spans of fenced code blocks and
    inline code spans in ``text[start:]``."""
    spans: list[tuple[int, int]] = []
    free: list[tuple[int, int]] = []  # regions outside fences, for inline code
    free_start = start
    fence: tuple[str, int] | None = None
    fence_begin = 0
    pos = start
    for line in text[start:].split("\n"):
        line_end = pos + len(line) + 1
        bare = line.rstrip("\r")
        if fence is None:
            opened = _FENCE_OPEN.match(bare)
            if opened:
                run = opened.group(1)
                # A backtick fence's info string may not contain backticks.
                if not (run[0] == "`" and "`" in bare[opened.end():]):
                    fence = (run[0], len(run))
                    fence_begin = pos
                    free.append((free_start, pos))
        else:
            char, length = fence
            if re.fullmatch(rf" {{0,3}}{re.escape(char)}{{{length},}}[ \t]*", bare):
                spans.append((fence_begin, min(line_end, len(text))))
                fence = None
                free_start = min(line_end, len(text))
        pos = line_end
    if fence is not None:  # an unclosed fence runs to the end of the document
        spans.append((fence_begin, len(text)))
    else:
        free.append((free_start, len(text)))
    for begin, end in free:
        for m in _INLINE_CODE.finditer(text, begin, end):
            spans.append((m.start(), m.end()))
    spans.sort()
    return spans


def _in_spans(spans: list[tuple[int, int]], starts: list[int], offset: int) -> bool:
    i = bisect.bisect_right(starts, offset) - 1
    return i >= 0 and spans[i][0] <= offset < spans[i][1]


@dataclass
class LinkOutcome:
    """Decision for one link target (a vault-relative path without ``.md``)."""

    new_target: str | None = None
    ambiguous_reason: str | None = None


@dataclass
class MovePlanIndex:
    """Pre-move facts needed to decide each link."""

    mapping: dict[str, str]  # old note path (no .md) -> new note path (no .md)
    basename_counts: Counter  # note basename (no .md) -> notes sharing it, pre-move
    suffix_index: dict[str, list[str]] = field(default_factory=dict)
    renamed_base: dict[str, str] = field(default_factory=dict)  # old basename -> new basename

    def __post_init__(self) -> None:
        for old, new in self.mapping.items():
            old_base, new_base = old.rsplit("/", 1)[-1], new.rsplit("/", 1)[-1]
            if old_base != new_base:
                self.renamed_base[old_base] = new_base
        for old in self.mapping:
            parts = old.split("/")
            for i in range(1, len(parts)):
                self.suffix_index.setdefault("/".join(parts[i:]), []).append(old)

    def decide(self, target: str) -> LinkOutcome:
        if target in self.mapping:
            return LinkOutcome(new_target=self.mapping[target])
        if "/" not in target:
            # Bare basename. Only a basename that is being renamed can break.
            new_base = self.renamed_base.get(target)
            if new_base is None:
                return LinkOutcome()
            if self.basename_counts[target] == 1:
                return LinkOutcome(new_target=new_base)
            return LinkOutcome(
                ambiguous_reason=(
                    f"basename {target!r} is shared by {self.basename_counts[target]} notes, "
                    "so the link may not point at the moved note"
                )
            )
        if target in self.suffix_index:
            # Partial path (Obsidian shortest-path link) that resolved to a moved note.
            return LinkOutcome(ambiguous_reason="partial-path link to a moved note; not rewritten")
        return LinkOutcome()


def rewrite_text(text: str, index: MovePlanIndex) -> tuple[str, list[dict], list[dict]]:
    """Return (new_text, edits, ambiguous) for one note's text.

    ``edits``/``ambiguous`` entries carry the 1-based ``line`` and the
    ``old`` link text (edits also carry ``new``).
    """
    spans = _code_spans(text, _frontmatter_end(text))
    span_starts = [s for s, _ in spans]

    def line_of(offset: int) -> int:
        return text.count("\n", 0, offset) + 1

    pieces: list[str] = []
    edits: list[dict] = []
    ambiguous: list[dict] = []
    cursor = 0
    for m in _WIKILINK.finditer(text):
        if _in_spans(spans, span_starts, m.start()):
            continue
        body = m.group(1)
        split = _SUFFIX_START.search(body)
        target_raw, suffix = (body[: split.start()], body[split.start():]) if split else (body, "")
        core = target_raw.strip()
        if not core:
            continue
        lead = target_raw[: len(target_raw) - len(target_raw.lstrip())]
        trail = target_raw[len(target_raw.rstrip()):]
        had_ext = core.endswith(MD_SUFFIX)
        outcome = index.decide(core[: -len(MD_SUFFIX)] if had_ext else core)
        if outcome.ambiguous_reason:
            ambiguous.append(
                {"line": line_of(m.start()), "link": m.group(0), "reason": outcome.ambiguous_reason}
            )
        if outcome.new_target is None:
            continue
        new_core = outcome.new_target + (MD_SUFFIX if had_ext else "")
        replacement = f"[[{lead}{new_core}{trail}{suffix}]]"
        if replacement == m.group(0):
            continue
        edits.append({"line": line_of(m.start()), "old": m.group(0), "new": replacement})
        pieces.append(text[cursor: m.start()])
        pieces.append(replacement)
        cursor = m.end()
    if not edits:
        return text, [], ambiguous
    pieces.append(text[cursor:])
    return "".join(pieces), edits, ambiguous


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

@dataclass
class FilePlan:
    path: str  # where the file lives AFTER the move (the path to write)
    revision: str  # revision of the bytes the plan was computed from
    new_text: str
    edits: list[dict]


@dataclass
class LinkPlan:
    files: list[FilePlan] = field(default_factory=list)
    ambiguous: list[dict] = field(default_factory=list)
    not_rewritten: list[dict] = field(default_factory=list)
    failed: list[dict] = field(default_factory=list)
    moved_notes: int = 0


def _walk_vault(vault_root: Path):
    """Yield (rel_path, abs_path) for every regular file outside dot-directories."""
    for dirpath, dirnames, filenames in os.walk(vault_root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        base = Path(dirpath)
        for name in sorted(filenames):
            abs_path = base / name
            if abs_path.is_symlink():
                continue  # the link's target is scanned on its own path
            yield abs_path.relative_to(vault_root).as_posix(), abs_path


def plan_link_updates(vault_root: Path, source: str, destination: str, *, source_is_dir: bool) -> LinkPlan:
    """Plan every link edit for moving ``source`` to ``destination`` (canonical
    vault-relative paths). Reads only; writes nothing."""
    plan = LinkPlan()
    all_notes: list[tuple[str, Path]] = []
    other: list[tuple[str, Path]] = []
    for rel, abs_path in _walk_vault(vault_root):
        if rel.endswith(MD_SUFFIX):
            all_notes.append((rel, abs_path))
        elif rel.endswith(REPORT_ONLY_SUFFIXES):
            other.append((rel, abs_path))

    # old path -> new path, with .md, for every note the move relocates
    moved: dict[str, str] = {}
    if source_is_dir:
        prefix = source + "/"
        for rel, _ in all_notes:
            if rel.startswith(prefix):
                moved[rel] = destination + "/" + rel[len(prefix):]
    elif source.endswith(MD_SUFFIX):
        moved[source] = destination
    plan.moved_notes = len(moved)
    if not moved:
        return plan

    index = MovePlanIndex(
        mapping={old[: -len(MD_SUFFIX)]: new[: -len(MD_SUFFIX)] for old, new in moved.items()},
        basename_counts=Counter(rel.rsplit("/", 1)[-1][: -len(MD_SUFFIX)] for rel, _ in all_notes),
    )

    # Cheap byte-level prefilter: a note can only contain an affected link if
    # it mentions the moved basename (file move) or the folder name (folder move).
    if source_is_dir:
        needle = (source.rsplit("/", 1)[-1] + "/").encode()
    else:
        needle = source.rsplit("/", 1)[-1][: -len(MD_SUFFIX)].encode()

    for rel, abs_path in all_notes:
        try:
            raw = abs_path.read_bytes()
        except OSError as exc:
            plan.failed.append({"path": moved.get(rel, rel), "error": f"unreadable: {exc}"})
            continue
        if b"[[" not in raw or needle not in raw:
            continue
        final_path = moved.get(rel, rel)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            plan.failed.append({"path": final_path, "error": "not valid UTF-8; links not rewritten"})
            continue
        new_text, edits, ambiguous = rewrite_text(text, index)
        for item in ambiguous:
            plan.ambiguous.append({"path": final_path, **item})
        if edits:
            plan.files.append(FilePlan(final_path, vault.compute_revision(raw), new_text, edits))

    old_forms = [source + "/"] if source_is_dir else [source]
    pattern = re.compile(r"(?<![\w/\\.-])(?:" + "|".join(re.escape(f) for f in old_forms) + ")")
    for rel, abs_path in other:
        try:
            text = abs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        mentions = len(pattern.findall(text))
        if mentions:
            plan.not_rewritten.append(
                {"path": rel, "mentions": mentions, "reason": "canvas/base files are reported, not edited"}
            )
    plan.files.sort(key=lambda f: f.path)
    return plan


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _summary(files: list[FilePlan], paths: list[str] | None = None) -> dict:
    return {
        "files": len(files),
        "links": sum(len(f.edits) for f in files),
        "edited_files": paths if paths is not None else [f.path for f in files],
    }


def execute_move(
    source: str,
    destination: str,
    *,
    create_dirs: bool = True,
    expected_revision: str | None = None,
    update_links: bool = True,
    dry_run: bool = False,
) -> dict:
    """Move ``source`` to ``destination`` and repair links. Raises the same
    exceptions ``vault.move_path`` does; per-file link failures never raise,
    they are listed in ``links_failed`` and the move stands."""
    if not dry_run and not update_links:
        moved = vault.move_path(source, destination, create_dirs=create_dirs, expected_revision=expected_revision)
        return {"source": source, "destination": destination, "moved": moved}

    src = vault.resolve_vault_path(source)
    dst = vault.resolve_vault_path(destination)
    canonical_source = vault.canonical_vault_relative(src)
    canonical_destination = vault.canonical_vault_relative(dst)
    vault_root = config.VAULT_PATH.resolve()

    if dry_run:
        vault.resolve_vault_path(source, mutation=Mutation("vault_move", "move", destination=(destination, dst)))
        # Same preconditions move_path enforces; read-only evaluation of the
        # same path-mutation gates, so a dry run does not promise a move the
        # real call would refuse.
        if not src.exists():
            raise FileNotFoundError(f"Source does not exist: {source}")
        if dst.exists():
            raise FileExistsError(f"Destination already exists: {destination}")
        if expected_revision is not None and src.is_dir():
            raise ValueError("expected_revision is only supported for files, not directories")
        if expected_revision is not None:
            vault._check_revision(source, "move", expected_revision, src.read_bytes())
        move_ctx = PathMutationContext(path=canonical_source, operation="move", destination=canonical_destination)
        if vault._write_contract_mode() != "off":
            vault._enforce_path_mutation(move_ctx)
        if bo_guard.get_mode() != "off":
            bo_guard.enforce_path_mutation(move_ctx)

    plan = (
        plan_link_updates(vault_root, canonical_source, canonical_destination, source_is_dir=src.is_dir())
        if update_links
        else LinkPlan()
    )

    if dry_run:
        return {
            "source": source,
            "destination": destination,
            "moved": False,
            "dry_run": True,
            "planned_move": {
                "from": canonical_source,
                "to": canonical_destination,
                "type": "directory" if src.is_dir() else "file",
                "notes_moved": plan.moved_notes,
            },
            "planned_link_edits": [{"path": f.path, "edits": f.edits} for f in plan.files],
            "links_updated": _summary(plan.files),
            "links_ambiguous": plan.ambiguous,
            "links_failed": plan.failed,
            "links_not_rewritten": plan.not_rewritten,
        }

    moved = vault.move_path(source, destination, create_dirs=create_dirs, expected_revision=expected_revision)

    edited: list[FilePlan] = []
    failed = list(plan.failed)
    for file_plan in plan.files:
        try:
            vault.write_file_atomic(
                file_plan.path,
                file_plan.new_text,
                create_dirs=False,
                tool="vault_move",
                expected_revision=file_plan.revision,
            )
            edited.append(file_plan)
        except Exception as exc:  # the move stands; every failure is reported
            failed.append({"path": file_plan.path, "error": str(exc), "planned_links": len(file_plan.edits)})
    return {
        "source": source,
        "destination": destination,
        "moved": moved,
        "links_updated": _summary(edited),
        "links_ambiguous": plan.ambiguous,
        "links_failed": failed,
        "links_not_rewritten": plan.not_rewritten,
    }
