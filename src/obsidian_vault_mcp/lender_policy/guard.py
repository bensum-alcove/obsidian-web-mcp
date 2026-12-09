"""Lender policy rules for the central vault path validator."""

import os
from dataclasses import dataclass
from pathlib import Path

from .. import config
from ..access_context import access_context
from ..frontmatter_safe import parse_frontmatter
from ..path_forms import folded_segments, segment_forms
from ..tool_profiles import log_refusal

BASE = "lender_policy_base_write_once"
ALCOVE = "lender_policy_alcove_tool_only"
LOG = "lender_policy_log_append_only"
MARKDOWN = "lender_policy_markdown_only"


@dataclass(frozen=True)
class Mutation:
    tool: str
    operation: str
    create_only: bool = False
    creating: bool = False
    old_bytes: bytes | None = None
    new_bytes: bytes | None = None
    destination: tuple[str, Path] | None = None


def _path_forms(*paths: str):
    for path in paths:
        for _, collapsed in segment_forms(path):
            yield folded_segments(collapsed)


def _canonical_parts(path: Path) -> tuple[str, ...]:
    return path.relative_to(config.VAULT_PATH.resolve()).parts


def _scope(relative: str, path: Path) -> tuple[set[str], bool]:
    root = _root()
    rules = set()
    inside = False
    for parts in _path_forms(relative, "/".join(_canonical_parts(path))):
        if parts[:len(root)] != root or len(parts) <= len(root):
            continue
        inside = True
        tail = parts[len(root):]
        if tail[0] == "_log.md":
            rules.add(LOG)
        if len(tail) >= 2:
            if tail[1] == "base":
                rules.add(BASE)
            elif tail[1] == "alcove":
                rules.add(ALCOVE)
    return rules, inside


def _root() -> tuple[str, ...]:
    return next(_path_forms(config.LENDER_POLICY_ROOT))


def _exact_tail(relative: str, path: Path) -> tuple[str, ...]:
    parts = _canonical_parts(path)
    root = tuple(config.LENDER_POLICY_ROOT.split("/"))
    if relative == "/".join(parts) and parts[:len(root)] == root:
        return parts[len(root):]
    return ()


def _markdown(path: Path) -> bool:
    return path.suffix.casefold() == ".md"


def _markdown_move(source: Path, destination: Path) -> bool:
    if not _markdown(destination):
        return False
    try:
        return "\x00" not in source.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return False


def _allowed_base_move(source: tuple[str, Path], destination: tuple[str, Path], source_rules: set[str]) -> bool:
    src_relative, src = source
    if not src.is_file() or not _markdown(src):
        return False
    before = _exact_tail(src_relative, src)
    after = _exact_tail(*destination)
    if (
        len(before) == len(after) == 4
        and before[1:3] == ("Base", "Chapters")
        and after == (before[0], "Base", "_Archive", before[3])
    ):
        return True
    if source_rules or len(after) != 5 or after[1:] != ("Base", "_Archive", "legacy-captures", src.name):
        return False
    if src_relative != "/".join(_canonical_parts(src)):
        return False
    try:
        document = parse_frontmatter(src.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    return document is not None and document.metadata.get("type") == "lender-policy"


def _could_overlap_root(relative: str, path: Path) -> bool:
    root = _root()
    for parts in _path_forms(relative, "/".join(_canonical_parts(path))):
        shared = min(len(parts), len(root))
        if parts[:shared] == root[:shared]:
            return True
    return False


def _directory_move_rules(source: tuple[str, Path], destination: tuple[str, Path]) -> set[str]:
    if not any(_could_overlap_root(*endpoint) for endpoint in (source, destination)):
        return set()
    source_name, source_path = source
    dest_name, dest_path = destination
    rules = set()
    for parent, dirs, files in os.walk(source_path, followlinks=False):
        for name in dirs + files:
            suffix = (Path(parent) / name).relative_to(source_path)
            before, _ = _scope(f"{source_name}/{suffix.as_posix()}", source_path / suffix)
            after, inside = _scope(f"{dest_name}/{suffix.as_posix()}", dest_path / suffix)
            rules.update(before | after)
            if inside and name in files and not _markdown_move(source_path / suffix, suffix):
                rules.add(MARKDOWN)
    return rules


def _move_rules(relative: str, path: Path, destination: tuple[str, Path], source_rules: set[str]) -> set[str]:
    dest_rules, inside = _scope(*destination)
    rules = source_rules | dest_rules
    if path.is_dir():
        return rules or _directory_move_rules((relative, path), destination)
    if rules == {BASE} and _allowed_base_move((relative, path), destination, source_rules):
        return set()
    if inside and path.is_file() and not _markdown_move(path, destination[1]):
        rules.add(MARKDOWN)
    return rules


def _write_rules(relative: str, path: Path, mutation: Mutation, rules: set[str], inside: bool) -> set[str]:
    parts = _exact_tail(relative, path)
    if len(parts) == 4 and path.suffix == ".md":
        if parts[1:3] == ("Base", "Chapters") and mutation.tool == "policy_capture" and mutation.create_only:
            rules.discard(BASE)
        if parts[1] == "Base" and parts[2] in {"Chapters", "Notices"} and mutation.tool == "policy_base_update_meta":
            rules.discard(BASE)
        if parts[1] == "Alcove" and mutation.tool == "policy_annotation_write":
            rules.discard(ALCOVE)
    if (
        mutation.tool == "vault_append"
        and parts == ("_log.md",)
        and mutation.new_bytes is not None
        and mutation.new_bytes.startswith(mutation.old_bytes or b"")
    ):
        rules.discard(LOG)
    if inside and mutation.creating and not _markdown(path):
        rules.add(MARKDOWN)
    return rules


def enforce(relative: str, path: Path, mutation: Mutation) -> None:
    rules, inside = _scope(relative, path)
    if mutation.destination is not None:
        rules = _move_rules(relative, path, mutation.destination, rules)
    elif mutation.operation == "write":
        rules = _write_rules(relative, path, mutation, rules, inside)
    if rules:
        # Layer refusals take priority over the general file-type rule.
        rule = next(rule for rule in (ALCOVE, BASE, LOG, MARKDOWN) if rule in rules)
        shadow = os.environ.get("LENDER_POLICY_GUARD", "enforce").strip().lower() == "shadow"
        log_refusal(access_context.get(), mutation.tool, rule=rule, shadow=shadow)
        if not shadow:
            raise ValueError(f"Path {relative!r} refused by {rule}")
