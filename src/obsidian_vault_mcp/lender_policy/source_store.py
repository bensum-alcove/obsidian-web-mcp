"""Read staged originals and publish them immutably to the Mini PC store."""

from contextlib import contextmanager
import ctypes
import errno
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from .. import config, vault

_SHA256 = re.compile(r"sha256:[a-f0-9]{64}")
_ENCODED_PATH = re.compile(r"%[0-9a-fA-F]{2}")
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_RENAME_NOREPLACE = 1


@contextmanager
def _directory(path: Path):
    """Open a resolved Linux directory without following replaced components."""
    fd = os.open(path.anchor, _DIRECTORY)
    try:
        for component in path.parts[1:]:
            child = os.open(component, _DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read_regular(folder: int, name: str, cap: int) -> bytes:
    # O_PATH lets us reject devices and FIFOs without opening them for I/O.
    fd = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=folder)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("source_not_regular_file")
        if info.st_size > cap:
            raise ValueError("source_over_cap")
        with open(f"/proc/self/fd/{fd}", "rb") as stream:
            data = stream.read(cap + 1)
    finally:
        os.close(fd)
    if len(data) > cap:
        raise ValueError("source_over_cap")
    return data


def read_staged(source_path: str, source_sha256: str) -> bytes:
    if not _SHA256.fullmatch(source_sha256):
        raise ValueError("invalid_source_sha256")
    path = Path(source_path)
    if ".." in path.parts or _ENCODED_PATH.search(source_path) or "\\" in source_path:
        raise ValueError("source_outside_staging")
    staging = config.LENDER_POLICY_STAGING.resolve()
    try:
        path = (staging / path).resolve()
    except (ValueError, RuntimeError):
        raise ValueError("source_outside_staging") from None
    if not path.is_relative_to(staging):
        raise ValueError("source_outside_staging")
    cap = config.LENDER_POLICY_SOURCE_MAX_MB * 1024 * 1024
    try:
        with _directory(path.parent) as folder:
            data = _read_regular(folder, path.name, cap)
    except (FileNotFoundError, NotADirectoryError):
        raise ValueError("source_not_regular_file") from None
    if vault.compute_revision(data) != source_sha256:
        raise ValueError("source_hash_mismatch")
    return data


def _publish_once(folder: int, name: str, data: bytes) -> bool:
    """Fsync a temporary file, then rename it with Linux RENAME_NOREPLACE."""
    directory = f"/proc/self/fd/{folder}"
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        temporary = Path(scratch) / "source"
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())

        rename = ctypes.CDLL(None, use_errno=True).renameat2
        rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
        scratch_fd = os.open(scratch, _DIRECTORY)
        try:
            if rename(scratch_fd, b"source", folder, os.fsencode(name), _RENAME_NOREPLACE):
                error = ctypes.get_errno()
                if error == errno.EEXIST:
                    return False
                raise OSError(error, os.strerror(error), name)
        finally:
            os.close(scratch_fd)
    return True


def store_original(source: str, data: bytes, metadata: dict) -> None:
    code, filename = source.split("/")
    store = config.LENDER_POLICY_STORE.resolve()
    vault_root = config.VAULT_PATH.resolve()
    if (store / code).is_relative_to(vault_root):
        raise ValueError("source_store_inside_vault")
    with _directory(store) as root:
        try:
            os.mkdir(code, dir_fd=root)
        except FileExistsError:
            pass
        folder = os.open(code, _DIRECTORY, dir_fd=root)
        try:
            if not _publish_once(folder, filename, data):
                try:
                    existing = _read_regular(folder, filename, len(data))
                except ValueError:
                    raise ValueError("source_store_collision") from None
                if vault.compute_revision(existing) != metadata["sha256"]:
                    raise ValueError("source_store_collision")
            sidecar = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
            _publish_once(folder, f"{Path(filename).stem}.source.json", sidecar)
            os.fsync(folder)
            os.fsync(root)
        finally:
            os.close(folder)
