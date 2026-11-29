"""Check the BO deployment verifier without live services or a network remote."""
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "verify-deploy.sh"


def test_exists_and_executable():
    assert SCRIPT.is_file()
    assert SCRIPT.stat().st_mode & 0o111, "verify-deploy.sh must be executable"


def test_bash_syntax_is_valid():
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr


def test_uses_strict_mode_and_names_every_vault_program():
    text = SCRIPT.read_text()
    assert "set -euo pipefail" in text
    for prog in ("bs-brain-vault", "cb-brain-vault", "alcove-brain-vault"):
        assert prog in text


def test_never_restarts_or_writes_outside_tmp():
    text = SCRIPT.read_text()
    forbidden = ("supervisorctl restart", "supervisorctl stop", "supervisorctl start", "rm -rf")
    for token in forbidden:
        assert token not in text, f"verify-deploy.sh must stay read-only ({token!r} found)"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, timeout=10).strip()


@pytest.fixture
def deployment(tmp_path):
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    checkout = tmp_path / "checkout"
    git(tmp_path, "init", "--bare", "--initial-branch=main", str(origin))
    git(tmp_path, "clone", str(origin), str(seed))
    git(seed, "config", "user.name", "Deploy test")
    git(seed, "config", "user.email", "deploy-test@example.invalid")
    git(seed, "commit", "--allow-empty", "-m", "Initial commit")
    git(seed, "push", "origin", "main")
    git(tmp_path, "clone", str(origin), str(checkout))
    git(checkout, "pack-refs", "--all")
    git(checkout, "branch", "loose-ref")

    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in {
        "supervisorctl": 'printf "%s %s\\n" "$2" "${TEST_STATE:-RUNNING}"',
        "curl": 'printf "%s" "${TEST_HEALTH:-200}"',
    }.items():
        stub = stubs / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)

    return origin, seed, checkout, stubs


def verify_without_git_writes(checkout, stubs, **overrides):
    git_dir = checkout / ".git"

    def refs():
        paths = [git_dir / "packed-refs", *(git_dir / "refs").rglob("*")]
        return {path.relative_to(git_dir): path.read_bytes() for path in paths if path.is_file()}

    assert not (git_dir / "FETCH_HEAD").exists()
    before = refs()
    result = subprocess.run(
        [str(SCRIPT)],
        env={
            **os.environ,
            "REPO": str(checkout),
            "SUPERVISORCTL": "supervisorctl",
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
            "TEST_STATE": "RUNNING",
            "TEST_HEALTH": "200",
            **overrides,
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert not (git_dir / "FETCH_HEAD").exists(), "verification wrote FETCH_HEAD"
    assert refs() == before, "verification changed Git refs"
    return result


def test_verification_leaves_git_metadata_unchanged(deployment):
    _, seed, checkout, stubs = deployment
    result = verify_without_git_writes(checkout, stubs)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("PASS:")

    result = verify_without_git_writes(checkout, stubs, TEST_STATE="STOPPED")
    assert result.returncode == 1
    assert "bs-brain-vault is not RUNNING" in result.stdout

    result = verify_without_git_writes(checkout, stubs, TEST_HEALTH="503")
    assert result.returncode == 1
    assert "/health on port 8420 returned 503" in result.stdout

    git(seed, "commit", "--allow-empty", "-m", "Advance remote main")
    git(seed, "push", "origin", "main")
    result = verify_without_git_writes(checkout, stubs)
    assert result.returncode == 1
    assert "the commit isn't present locally" in result.stdout


def test_verification_accepts_known_ancestor_and_rejects_head_ahead(deployment):
    origin, seed, checkout, stubs = deployment
    previous = git(seed, "rev-parse", "HEAD")
    git(seed, "commit", "--allow-empty", "-m", "Advance remote main")
    git(seed, "push", "origin", "main")
    git(checkout, "fetch", "--no-write-fetch-head", "origin")
    result = verify_without_git_writes(checkout, stubs)
    assert result.returncode == 0, result.stdout + result.stderr

    git(checkout, "checkout", "--detach", "origin/main")
    git(origin, "update-ref", "refs/heads/main", previous)
    result = verify_without_git_writes(checkout, stubs)
    assert result.returncode == 1
    assert "HEAD (" in result.stdout and "is not on it" in result.stdout


def test_verification_rejects_missing_or_unreachable_remote_main(deployment):
    origin, _, checkout, stubs = deployment
    git(origin, "update-ref", "-d", "refs/heads/main")
    result = verify_without_git_writes(checkout, stubs)
    assert result.returncode == 1
    assert "could not resolve origin/main" in result.stdout

    git(checkout, "remote", "set-url", "origin", str(origin / "missing"))
    result = verify_without_git_writes(checkout, stubs)
    assert result.returncode == 1
    assert "could not resolve origin/main" in result.stdout
