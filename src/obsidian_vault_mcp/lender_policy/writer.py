"""Confine policy captures to write-once Base files in the lender policy root."""

import os
from pathlib import Path
import re
import stat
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


def create_base_file(relative_path: str, content: str | bytes, *, actor: str) -> None:
    """Use the vault writer for either allowed class of Base capture artifact."""
    path = exact_vault_path(relative_path)
    root = exact_vault_path(config.LENDER_POLICY_ROOT)
    parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
    folder, suffix = ("_Sources", ".pdf") if isinstance(content, bytes) else ("Chapters", ".md")
    if len(parts) != 4 or parts[1:3] != ("Base", folder) or path.suffix != suffix:
        raise ValueError("invalid_base_path")
    if not root.is_dir() or not (root / parts[0]).is_dir():
        raise ValueError("lender_folder_missing")
    vault.write_file_atomic(
        relative_path, content, tool="policy_capture", expected_revision=vault.REVISION_ABSENT,
        actor=actor, create_only=True,
    )


def read_pdf(path: Path) -> bytes:
    cap = config.LENDER_POLICY_MAX_PDF_BYTES
    if not path.is_file():
        raise ValueError("pdf_not_found")
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("pdf_not_found")
        if info.st_size > cap:
            raise ValueError("pdf_over_size_cap")
        data = stream.read(cap + 1)
    if len(data) > cap:
        raise ValueError("pdf_over_size_cap")
    return data
