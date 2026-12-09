"""Confine policy captures to write-once Base files in the lender policy root."""

from pathlib import Path
import re
import unicodedata

from .. import config, vault

_BAD_COMPONENT = re.compile(r'[\\<>:"|?*\x00-\x1f\x7f]|%[0-9a-fA-F]{2}')


def path_component(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name)
    if (not normalized or normalized.startswith(".") or normalized.endswith((" ", "."))
            or "/" in normalized or _BAD_COMPONENT.search(normalized)):
        raise ValueError("invalid_path")
    return name


def exact_vault_path(relative_path: str) -> Path:
    # Keep central path validation in force before rejecting lender-policy
    # aliases. Case-insensitive filesystems can resolve the wrong spelling.
    path = vault.resolve_vault_path(relative_path)
    for component in relative_path.split("/"):
        path_component(component)
    if vault.canonical_vault_relative(path) != relative_path:
        raise ValueError("invalid_path")

    parent = config.VAULT_PATH.resolve()
    for component in relative_path.split("/"):
        target = parent / component
        if not parent.is_dir():
            break
        existed = target.exists()
        folded = unicodedata.normalize("NFKC", component).casefold()
        names = {entry.name for entry in parent.iterdir()
                 if unicodedata.normalize("NFKC", entry.name).casefold() == folded}
        if names - {component} or target.is_symlink() or (existed and component not in names):
            raise ValueError("invalid_path")
        parent = target
    return path


def create_base_file(relative_path: str, content: str, *, actor: str) -> None:
    """Use the vault writer for new Base chapters."""
    path = exact_vault_path(relative_path)
    root = exact_vault_path(config.LENDER_POLICY_ROOT)
    parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
    if len(parts) != 4 or parts[1:3] != ("Base", "Chapters") or path.suffix != ".md":
        raise ValueError("invalid_base_path")
    if not root.is_dir() or not (root / parts[0]).is_dir():
        raise ValueError("lender_folder_missing")
    vault.write_file_atomic(
        relative_path, content, tool="policy_capture", expected_revision=vault.REVISION_ABSENT,
        actor=actor, create_only=True,
    )
