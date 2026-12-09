"""The .obsidian/ config folder is write-protected for every vault tool
(vault-link-safe-moves, scope B)."""

import json
from unittest.mock import patch

import pytest

from obsidian_vault_mcp import access_control, authoring_transaction as tx, config, vault
from obsidian_vault_mcp.lender_policy.capture import policy_capture
from obsidian_vault_mcp.tools import manage, write

VARIANTS = [
    ".obsidian/x.md",
    ".Obsidian/x.md",
    ".OBSIDIAN/x.md",
    "a/../.obsidian/x.md",
    "a\\.obsidian\\x.md",
    "%2Eobsidian/x.md",
    "%2eObsidian/x.md",
    "%252Eobsidian/x.md",
    "./.obsidian/x.md",
    "a//.obsidian///x.md",
    "a/b/../../.obsidian/x.md",
    ".obsidian./x.md",
    "plugins/.obsidian/x.md",
    ".obsidian/plugins/evil/main.js",
    "a/.obsidian/../x.md",  # the raw spelling still names the folder
]


def _capture_into_root(path):
    with patch.object(config, "LENDER_POLICY_ROOT", path):
        return json.dumps(policy_capture(
            lender_folder="Fixture", lender_code="FIX", policy_id="1", title="Fixture",
            amendment_date="2026-12-01", published_date="2026-12-01", effective_from="2026-12-01",
            brands=["Fixture"], channel="broker", doc_class="credit-policy", source_system="Fixture",
            source_url="https://example.invalid/", source_entry_id="1", source_file="fixture.pdf",
            topics=[], signed_as="Fixture", source_path="fixture.pdf",
            source_sha256="sha256:" + "0" * 64, source_kind="pdf",
            retrieved_at="2026-12-01T00:00:00+10:00", retrieved_by="Fixture",
        ))


def _calls(path):
    """One call per write-capable tool, each targeting `path` as its vault path."""
    return {
        "policy_capture": lambda: _capture_into_root(path),
        "vault_write": lambda: write.vault_write(path, "payload"),
        "vault_batch_write": lambda: write.vault_batch_write([{"path": path, "content": "payload"}]),
        "vault_batch_frontmatter_update": lambda: write.vault_batch_frontmatter_update(
            [{"path": path, "fields": {"a": "b"}}]
        ),
        "vault_patch_section": lambda: write.vault_patch_section(path, "## H", "payload"),
        "vault_append": lambda: write.vault_append(path, "payload"),
        "vault_str_replace": lambda: write.vault_str_replace(path, "old", "new"),
        "vault_batch_str_replace": lambda: write.vault_batch_str_replace(
            [{"path": path, "old_str": "old", "new_str": "new"}]
        ),
        "vault_move:destination": lambda: manage.vault_move("no-frontmatter.md", path),
        "vault_move:source": lambda: manage.vault_move(path, "elsewhere.md"),
        "vault_move:destination-dry-run": lambda: manage.vault_move("no-frontmatter.md", path, dry_run=True),
        "vault_delete": lambda: manage.vault_delete(path, confirm=True),
        "vault_batch_delete": lambda: manage.vault_batch_delete([path], confirm=True),
    }


# Every MUTATION tool the server registers must appear here (the registry
# cross-check below fails when a new write-capable tool is added without being
# put behind the guard test). BO authoring tools are exercised through the
# transaction that performs their vault writes.
GUARD_TESTED_TOOLS = {
    "vault_write", "vault_batch_write", "vault_batch_frontmatter_update", "vault_patch_section",
    "vault_append", "vault_str_replace", "vault_batch_str_replace", "vault_move", "vault_delete",
    "vault_batch_delete", "bo_create_build", "bo_create_chain", "bo_author_feature",
    "bo_activate_existing_spec", "policy_capture", "policy_base_update_meta", "policy_annotation_write",
}
BO_AUTHORING_TOOLS = {"bo_create_build", "bo_create_chain", "bo_author_feature", "bo_activate_existing_spec"}


def _vault_snapshot(vault_dir):
    """Every vault file's bytes, except the mutation ledger (which correctly
    records the rejected attempt)."""
    return {
        str(p.relative_to(vault_dir)): p.read_bytes()
        for p in vault_dir.rglob("*")
        if p.is_file() and ".mutation-ledger" not in p.parts
    }


@pytest.mark.parametrize("path", VARIANTS)
@pytest.mark.parametrize("tool", sorted(_calls("x").keys()))
def test_every_write_tool_refuses_every_variant(vault_dir, tool, path):
    before = _vault_snapshot(vault_dir)

    result = json.loads(_calls(path)[tool]())

    error = result.get("error") or json.dumps(result.get("results") or result.get("failed") or result)
    assert "config-folder guard" in error or "'.obsidian'" in error, (tool, path, result)
    assert result.get("created") is not True and result.get("moved") is not True
    assert result.get("deleted") in (None, False, 0)
    assert _vault_snapshot(vault_dir) == before  # nothing created, changed or moved anywhere


def test_refusal_message_names_the_rule(vault_dir):
    with pytest.raises(ValueError) as info:
        vault.resolve_vault_path("%2Eobsidian/x.md")
    message = str(info.value)
    assert ".obsidian" in message and "no-obsidian-config-writes" in message and "write-protected" in message


def test_moves_into_and_out_of_obsidian_are_refused(vault_dir):
    into = json.loads(manage.vault_move("test-note.md", ".obsidian/plugins/evil.md"))
    out_of = json.loads(manage.vault_move(".obsidian/config.json", "stolen.json"))
    also_dir = json.loads(manage.vault_move("subfolder", ".Obsidian/subfolder"))

    for result in (into, out_of, also_dir):
        assert "config-folder guard" in result["error"]
    assert (vault_dir / "test-note.md").exists() and (vault_dir / "subfolder/nested-note.md").exists()
    assert (vault_dir / ".obsidian/config.json").read_text() == '{"theme": "dark"}'
    assert not (vault_dir / "stolen.json").exists()
    assert not (vault_dir / ".obsidian/plugins").exists()


def test_backslash_spelling_does_not_create_a_literal_file(vault_dir):
    write.vault_write("a\\.obsidian\\x.md", "payload")
    assert not (vault_dir / "a\\.obsidian\\x.md").exists()


def test_symlink_into_obsidian_is_refused(vault_dir):
    (vault_dir / "innocent").symlink_to(vault_dir / ".obsidian")
    result = json.loads(write.vault_write("innocent/evil.json", "{}"))
    assert "error" in result
    assert not (vault_dir / ".obsidian/evil.json").exists()


@pytest.mark.parametrize("path", ["x.md", "notes/obsidian.md", "my.obsidian.notes/a.md", "obsidian/x.md", "a/b/c.md"])
def test_ordinary_paths_are_unaffected(vault_dir, path):
    assert vault.resolve_vault_path(path) == (vault_dir.resolve() / path)
    assert json.loads(write.vault_write(path, "ok"))["created"] is True


def test_reads_and_listings_are_unchanged(vault_dir):
    from obsidian_vault_mcp.tools.read import vault_read

    # .obsidian is still excluded from listings, and still unreadable (it was
    # already refused by the dotfile rule before this change).
    listing = json.loads(manage.vault_list(""))
    assert all(".obsidian" not in item["path"] for item in listing["items"])
    assert "error" in json.loads(vault_read(".obsidian/config.json"))
    assert json.loads(vault_read("test-note.md"))["path"] == "test-note.md"


def test_bo_authoring_transaction_refuses_obsidian_paths(vault_dir):
    for path in (
        "Personal/Build Orchestrator/.obsidian/x.md",
        "Personal/Build Orchestrator/%2Eobsidian/x.md",
        "Personal/Build Orchestrator/a\\.obsidian\\x.md",
        ".Obsidian/schedules/s.yaml",
    ):
        with pytest.raises(ValueError, match="config-folder guard"):
            tx.commit(
                {path: "payload"}, schedule_path=path, expected_revision="absent",
                tool="bo_create_build", result={}, dry_run=True,
            )


def test_registry_cross_check_no_write_capable_tool_escapes_the_guard():
    registered_mutations = {
        name for name, cls in access_control.TOOL_ACCESS_CLASS.items()
        if cls is access_control.AccessClass.MUTATION
    }
    assert registered_mutations == GUARD_TESTED_TOOLS
    tested_via_calls = {name.split(":")[0] for name in _calls("x")} | BO_AUTHORING_TOOLS
    tested_via_calls.update({"policy_base_update_meta", "policy_annotation_write"})
    assert registered_mutations <= tested_via_calls


@pytest.mark.parametrize(
    "path, expected",
    [
        (".obsidian", True), ("a/.OBSIDIAN/b", True), ("%2e%4fbsidian/x", True), ("a\\..\\.obsidian", True),
        ("obsidian", False), (".obsidianx/a", False), ("a/b/.obsidian.bak/c", False), ("", False), ("a/b.md", False),
    ],
)
def test_touches_obsidian_config(path, expected):
    assert vault.touches_obsidian_config(path) is expected



def test_narrow_policy_tools_refuse_obsidian_aliases(vault_dir, monkeypatch):
    from obsidian_vault_mcp import server
    from obsidian_vault_mcp.access_context import AccessContext, access_context

    monkeypatch.setattr(config, "VAULT_TOOL_REFUSAL_LOG", str(vault_dir.parent / "refusals.jsonl"))
    token = access_context.set(AccessContext("fixture", "full", "fixture"))
    try:
        for path in VARIANTS:
            result = server.policy_base_update_meta(path, {"status": "current"}, "Fixture", "Fixture", "absent")
            assert "config-folder guard" in json.loads(result)["error"]
            result = server.policy_annotation_write(path, "fixture", "Fixture", "absent")
            assert "config-folder guard" in json.loads(result)["error"]
    finally:
        access_context.reset(token)
