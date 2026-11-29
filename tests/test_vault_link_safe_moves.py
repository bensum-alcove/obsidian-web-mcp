"""vault_move keeps wikilinks working (vault-link-safe-moves, scope A)."""

import json
import os

import pytest

from obsidian_vault_mcp import link_rewrite, mutation_ledger as ml, vault
from obsidian_vault_mcp.tools.manage import vault_move


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _read(root, rel):
    return (root / rel).read_bytes().decode("utf-8")


def _move(source, destination, **kwargs):
    return json.loads(vault_move(source, destination, **kwargs))


# --- every link form ---------------------------------------------------------

@pytest.mark.parametrize(
    "before, after",
    [
        ("[[People/Smith]]", "[[Clients/Smith]]"),
        ("[[People/Smith.md]]", "[[Clients/Smith.md]]"),
        ("[[People/Smith|Mr Smith]]", "[[Clients/Smith|Mr Smith]]"),
        ("[[People/Smith.md|Mr Smith]]", "[[Clients/Smith.md|Mr Smith]]"),
        ("[[People/Smith#Contact]]", "[[Clients/Smith#Contact]]"),
        ("[[People/Smith#^abc123]]", "[[Clients/Smith#^abc123]]"),
        ("[[People/Smith#Contact|the contact]]", "[[Clients/Smith#Contact|the contact]]"),
        ("![[People/Smith]]", "![[Clients/Smith]]"),
        ("![[People/Smith.md#Contact]]", "![[Clients/Smith.md#Contact]]"),
        ("[[ People/Smith ]]", "[[ Clients/Smith ]]"),
        ("| [[People/Smith\\|Mr Smith]] |", "| [[Clients/Smith\\|Mr Smith]] |"),
    ],
)
def test_each_link_form_is_rewritten(vault_dir, before, after):
    _write(vault_dir, "People/Smith.md", "# Smith\n")
    _write(vault_dir, "Notes/ref.md", f"intro {before} outro\n")

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert result["moved"] is True
    assert _read(vault_dir, "Notes/ref.md") == f"intro {after} outro\n"
    assert result["links_updated"]["files"] == 1
    assert result["links_updated"]["links"] == 1
    assert result["links_updated"]["edited_files"] == ["Notes/ref.md"]
    assert result["links_failed"] == []
    assert result["links_ambiguous"] == []


def test_quoted_wikilinks_in_frontmatter_are_rewritten(vault_dir):
    _write(vault_dir, "People/Smith.md", "# Smith\n")
    _write(
        vault_dir,
        "Notes/ref.md",
        '---\nrelated: ["[[People/Smith]]", "[[People/Smith.md|alias]]"]\nclient: "[[People/Smith#Contact]]"\n---\n\nBody.\n',
    )

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Notes/ref.md") == (
        '---\nrelated: ["[[Clients/Smith]]", "[[Clients/Smith.md|alias]]"]\nclient: "[[Clients/Smith#Contact]]"\n---\n\nBody.\n'
    )
    assert result["links_updated"]["links"] == 3


def test_moved_file_own_links_are_rewritten(vault_dir):
    _write(vault_dir, "People/Smith.md", "# Smith\nSee [[People/Smith#Contact]] below.\n")

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Clients/Smith.md") == "# Smith\nSee [[Clients/Smith#Contact]] below.\n"
    assert result["links_updated"]["edited_files"] == ["Clients/Smith.md"]
    assert not (vault_dir / "People/Smith.md").exists()


def test_crlf_and_untouched_bytes_are_preserved(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "line one\r\n[[People/Smith]]\r\nüñï — end\r\n")

    _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Notes/ref.md") == "line one\r\n[[Clients/Smith]]\r\nüñï — end\r\n"


def test_unrelated_links_and_other_old_path_lookalikes_untouched(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    body = "[[People/Smithson]] [[Other/People/Smith]] [[People/Smith2]] [text](People/Smith.md)\n"
    _write(vault_dir, "Notes/ref.md", body)

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Notes/ref.md") == body
    assert result["links_updated"]["files"] == 0


# --- code exclusion ----------------------------------------------------------

def test_fenced_and_inline_code_are_never_rewritten(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    note = (
        "real [[People/Smith]]\n"
        "```md\n[[People/Smith]]\n```\n"
        "~~~\n[[People/Smith]]\n~~~\n"
        "````\n```\n[[People/Smith]]\n```\n````\n"
        "inline `[[People/Smith]]` and ``[[People/Smith]] with ` tick`` done\n"
        "after real ![[People/Smith]]\n"
    )
    _write(vault_dir, "Docs/skill.md", note)

    result = _move("People/Smith.md", "Clients/Smith.md")

    expected = note.replace("real [[People/Smith]]", "real [[Clients/Smith]]").replace(
        "after real ![[People/Smith]]", "after real ![[Clients/Smith]]"
    )
    assert _read(vault_dir, "Docs/skill.md") == expected
    assert result["links_updated"]["links"] == 2


def test_unclosed_fence_protects_rest_of_document(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    note = "[[People/Smith]]\n```\n[[People/Smith]]\nnever closed\n"
    _write(vault_dir, "Docs/a.md", note)

    _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Docs/a.md") == note.replace("[[People/Smith]]", "[[Clients/Smith]]", 1)


# --- bare basename ----------------------------------------------------------

def test_bare_basename_rewritten_when_renamed_and_unique(vault_dir):
    _write(vault_dir, "People/Smith, John.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[Smith, John]] [[Smith, John|JS]] [[Smith, John.md#H]]\n")

    result = _move("People/Smith, John.md", "People/Smith-Jones, John.md")

    assert _read(vault_dir, "Notes/ref.md") == (
        "[[Smith-Jones, John]] [[Smith-Jones, John|JS]] [[Smith-Jones, John.md#H]]\n"
    )
    assert result["links_updated"]["links"] == 3
    assert result["links_ambiguous"] == []


def test_bare_basename_left_alone_when_basename_unchanged(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[Smith]]\n")

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Notes/ref.md") == "[[Smith]]\n"
    assert result["links_updated"]["files"] == 0
    assert result["links_ambiguous"] == []


def test_bare_basename_ambiguous_is_reported_not_rewritten(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Other/Smith.md", "y\n")
    _write(vault_dir, "Notes/ref.md", "line1\n[[Smith]]\n")

    result = _move("People/Smith.md", "People/Smythe.md")

    assert _read(vault_dir, "Notes/ref.md") == "line1\n[[Smith]]\n"
    assert result["links_updated"]["files"] == 0
    assert len(result["links_ambiguous"]) == 1
    entry = result["links_ambiguous"][0]
    assert entry["path"] == "Notes/ref.md" and entry["link"] == "[[Smith]]" and entry["line"] == 2
    assert "shared by 2 notes" in entry["reason"]


def test_full_path_links_rewritten_even_when_basename_is_shared(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Other/Smith.md", "y\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]] [[Other/Smith]]\n")

    _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Notes/ref.md") == "[[Clients/Smith]] [[Other/Smith]]\n"


def test_partial_path_link_is_reported_ambiguous(vault_dir):
    _write(vault_dir, "Alcove/People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]]\n")

    result = _move("Alcove/People/Smith.md", "Alcove/Clients/Smith.md")

    assert _read(vault_dir, "Notes/ref.md") == "[[People/Smith]]\n"
    assert result["links_ambiguous"][0]["reason"].startswith("partial-path")


# --- folder moves ----------------------------------------------------------

def test_folder_move_rewrites_links_to_every_note_inside(vault_dir):
    _write(vault_dir, "Old/A.md", "see [[Old/B]] and [[Old/sub/C#H]]\n")
    _write(vault_dir, "Old/B.md", "back to [[Old/A.md]]\n")
    _write(vault_dir, "Old/sub/C.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[Old/A]] ![[Old/sub/C]] [[Older/A]] [[A]]\n")

    result = _move("Old", "New/Renamed")

    assert _read(vault_dir, "New/Renamed/A.md") == "see [[New/Renamed/B]] and [[New/Renamed/sub/C#H]]\n"
    assert _read(vault_dir, "New/Renamed/B.md") == "back to [[New/Renamed/A.md]]\n"
    assert _read(vault_dir, "Notes/ref.md") == "[[New/Renamed/A]] ![[New/Renamed/sub/C]] [[Older/A]] [[A]]\n"
    assert result["links_updated"]["links"] == 5
    assert sorted(result["links_updated"]["edited_files"]) == [
        "New/Renamed/A.md", "New/Renamed/B.md", "Notes/ref.md",
    ]
    assert result["links_ambiguous"] == []


# --- dry run ---------------------------------------------------------------

def test_dry_run_writes_nothing_and_reports_every_planned_edit(vault_dir):
    _write(vault_dir, "People/Smith.md", "See [[People/Smith#H]]\n")
    _write(vault_dir, "Notes/ref.md", "a\n[[People/Smith]]\n![[People/Smith|x]]\n")
    snapshot = {
        str(p.relative_to(vault_dir)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in vault_dir.rglob("*") if p.is_file()
    }

    result = _move("People/Smith.md", "Clients/Smith.md", dry_run=True)

    after = {
        str(p.relative_to(vault_dir)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in vault_dir.rglob("*") if p.is_file()
    }
    assert after == snapshot
    assert not (vault_dir / "Clients").exists()
    assert result["dry_run"] is True and result["moved"] is False
    assert result["planned_move"]["from"] == "People/Smith.md"
    assert result["planned_move"]["to"] == "Clients/Smith.md"
    planned = {item["path"]: item["edits"] for item in result["planned_link_edits"]}
    assert set(planned) == {"Notes/ref.md", "Clients/Smith.md"}
    assert [e["line"] for e in planned["Notes/ref.md"]] == [2, 3]
    assert planned["Notes/ref.md"][0] == {"line": 2, "old": "[[People/Smith]]", "new": "[[Clients/Smith]]"}
    assert result["links_updated"]["links"] == 3
    assert ml.query_events(ledger_dir=vault_dir / ".mutation-ledger", tool="vault_move") == []


def test_dry_run_refuses_what_the_real_move_would_refuse(vault_dir):
    _write(vault_dir, "A.md", "x\n")
    _write(vault_dir, "B.md", "y\n")
    assert "already exists" in _move("A.md", "B.md", dry_run=True)["error"]
    assert "does not exist" in _move("Nope.md", "C.md", dry_run=True)["error"]
    assert "config-folder guard" in _move("A.md", ".obsidian/A.md", dry_run=True)["error"]


# --- failure handling / reporting -------------------------------------------

def test_one_files_failed_rewrite_is_listed_and_the_move_stands(vault_dir, monkeypatch):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/good.md", "[[People/Smith]]\n")
    _write(vault_dir, "Notes/bad.md", "[[People/Smith]]\n")
    real = vault.write_file_atomic

    def flaky(path, *args, **kwargs):
        if path == "Notes/bad.md":
            raise ValueError("simulated write rejection")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(vault, "write_file_atomic", flaky)

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert result["moved"] is True
    assert (vault_dir / "Clients/Smith.md").exists() and not (vault_dir / "People/Smith.md").exists()
    assert _read(vault_dir, "Notes/good.md") == "[[Clients/Smith]]\n"
    assert _read(vault_dir, "Notes/bad.md") == "[[People/Smith]]\n"
    assert result["links_updated"]["edited_files"] == ["Notes/good.md"]
    assert result["links_failed"] == [
        {"path": "Notes/bad.md", "error": "simulated write rejection", "planned_links": 1}
    ]


def test_file_changed_after_planning_is_a_reported_conflict_not_an_overwrite(vault_dir, monkeypatch):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]]\n")
    real_move = vault.move_path

    def move_then_concurrent_edit(*args, **kwargs):
        moved = real_move(*args, **kwargs)
        _write(vault_dir, "Notes/ref.md", "[[People/Smith]] edited concurrently\n")
        return moved

    monkeypatch.setattr(vault, "move_path", move_then_concurrent_edit)

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Notes/ref.md") == "[[People/Smith]] edited concurrently\n"
    assert result["links_failed"][0]["path"] == "Notes/ref.md"
    assert "revision conflict" in result["links_failed"][0]["error"]


def test_non_utf8_note_that_may_hold_links_is_reported(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    (vault_dir / "Notes").mkdir()
    (vault_dir / "Notes/latin.md").write_bytes(b"[[People/Smith]] \xe9\n")

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert result["moved"] is True
    assert result["links_failed"][0]["path"] == "Notes/latin.md"
    assert "UTF-8" in result["links_failed"][0]["error"]
    assert (vault_dir / "Notes/latin.md").read_bytes() == b"[[People/Smith]] \xe9\n"


def test_canvas_and_base_mentions_are_reported_not_edited(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    canvas = '{"nodes":[{"type":"file","file":"People/Smith.md"}]}'
    base = "filters:\n  and:\n    - file.path == \"People/Smith.md\"\n"
    unrelated = '{"file":"People/Smithson.md"}'
    _write(vault_dir, "Boards/b.canvas", canvas)
    _write(vault_dir, "Boards/b.base", base)
    _write(vault_dir, "Boards/c.canvas", unrelated)

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert _read(vault_dir, "Boards/b.canvas") == canvas
    assert _read(vault_dir, "Boards/b.base") == base
    assert sorted((e["path"], e["mentions"]) for e in result["links_not_rewritten"]) == [
        ("Boards/b.base", 1), ("Boards/b.canvas", 1),
    ]


# --- scope / plumbing --------------------------------------------------------

def test_dot_directories_skipped_and_archive_updated(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    for rel in (".trash/old.md", ".git/note.md", ".obsidian/n.md"):
        _write(vault_dir, rel, "[[People/Smith]]\n")
    _write(vault_dir, "_Archive/2020/old.md", "[[People/Smith]]\n")

    result = _move("People/Smith.md", "Clients/Smith.md")

    for rel in (".trash/old.md", ".git/note.md", ".obsidian/n.md"):
        assert _read(vault_dir, rel) == "[[People/Smith]]\n"
    assert _read(vault_dir, "_Archive/2020/old.md") == "[[Clients/Smith]]\n"
    assert result["links_updated"]["edited_files"] == ["_Archive/2020/old.md"]


def test_update_links_false_moves_without_touching_links(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]]\n")

    result = _move("People/Smith.md", "Clients/Smith.md", update_links=False)

    assert result["moved"] is True
    assert _read(vault_dir, "Notes/ref.md") == "[[People/Smith]]\n"
    assert "links_updated" not in result


def test_moving_a_non_note_rewrites_nothing(vault_dir):
    _write(vault_dir, "Files/img.png", "png")
    _write(vault_dir, "Notes/ref.md", "![[Files/img.png]]\n")

    result = _move("Files/img.png", "Media/img.png")

    assert result["moved"] is True
    assert _read(vault_dir, "Notes/ref.md") == "![[Files/img.png]]\n"
    assert result["links_updated"]["files"] == 0


def test_rewrites_use_the_existing_atomic_write_path(vault_dir, monkeypatch):
    """Each rewrite is one write_file_atomic call carrying the revision it was
    planned against, and lands in the mutation ledger as a vault_move update."""
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]]\n")
    before = vault.compute_revision(b"[[People/Smith]]\n")
    real = vault.write_file_atomic
    calls = []

    def spy(path, content, **kwargs):
        calls.append((path, kwargs))
        return real(path, content, **kwargs)

    monkeypatch.setattr(vault, "write_file_atomic", spy)

    _move("People/Smith.md", "Clients/Smith.md")

    assert [(p, k["tool"], k["expected_revision"]) for p, k in calls] == [("Notes/ref.md", "vault_move", before)]
    events = ml.query_events(ledger_dir=vault_dir / ".mutation-ledger", tool="vault_move", result="success")
    assert {(e["path"], e["operation"]) for e in events} == {
        ("People/Smith.md", "move"), ("Notes/ref.md", "update"),
    }


def test_rewrites_are_subject_to_the_write_contract(vault_dir, monkeypatch):
    """A rewrite the write contract rejects is reported in links_failed (the
    contract gate is the existing one, not bypassed)."""
    from obsidian_vault_mcp import write_contract as wc

    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]]\n")

    def reject(ctx):
        if ctx.path == "Notes/ref.md":
            raise wc.WriteContractError("blocked by test rule")

    monkeypatch.setenv("VAULT_WRITE_CONTRACT_MODE", "enforce")
    monkeypatch.setattr(vault, "_enforce_write_contract", reject)

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert result["moved"] is True
    assert _read(vault_dir, "Notes/ref.md") == "[[People/Smith]]\n"
    assert "blocked by test rule" in result["links_failed"][0]["error"]


def test_symlinked_notes_are_not_scanned_separately(vault_dir):
    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]]\n")
    os.symlink(vault_dir / "Notes/ref.md", vault_dir / "Notes/alias.md")

    result = _move("People/Smith.md", "Clients/Smith.md")

    assert result["links_updated"]["edited_files"] == ["Notes/ref.md"]
    assert (vault_dir / "Notes/alias.md").is_symlink()


def test_server_tool_exposes_update_links_and_dry_run(vault_dir):
    from obsidian_vault_mcp import server

    _write(vault_dir, "People/Smith.md", "x\n")
    _write(vault_dir, "Notes/ref.md", "[[People/Smith]]\n")

    planned = json.loads(server.vault_move("People/Smith.md", "Clients/Smith.md", dry_run=True))
    assert planned["dry_run"] is True and (vault_dir / "People/Smith.md").exists()

    done = json.loads(server.vault_move("People/Smith.md", "Clients/Smith.md"))
    assert done["links_updated"]["edited_files"] == ["Notes/ref.md"]
    assert _read(vault_dir, "Notes/ref.md") == "[[Clients/Smith]]\n"


def test_rewrite_text_unit_leaves_text_without_links_identical():
    index = link_rewrite.MovePlanIndex(
        mapping={"A/x": "B/x"}, basename_counts=__import__("collections").Counter({"x": 1})
    )
    text = "no links here `[[A/x]]`\n"
    assert link_rewrite.rewrite_text(text, index) == (text, [], [])
