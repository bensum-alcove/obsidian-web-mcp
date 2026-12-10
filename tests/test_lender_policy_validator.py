"""Nightly validation uses the guarded write path and preserves policy content."""

from copy import deepcopy
from pathlib import Path

import pytest

from obsidian_vault_mcp import config
from obsidian_vault_mcp.frontmatter_safe import parse_frontmatter
from obsidian_vault_mcp.lender_policy import edits, read_data, validate
from tests.test_lender_policy_read import QUOTE, ROOT, chapter, day, note, notice, policy_vault, section


def snapshot(vault):
    return {path.relative_to(vault).as_posix(): path.read_bytes()
            for path in vault.rglob("*.md") if path.is_file()}


def parse(vault, path):
    return parse_frontmatter((vault / path).read_bytes().decode())


@pytest.mark.parametrize(("anchor_case", "decision", "status"), [
    ("superseded-same", "section-unchanged", "active"),
    ("superseded-changed", "section-changed", "needs-revalidation"),
    ("superseded-quote-removed", "quote-removed", "needs-revalidation"),
    ("superseded-missing", "section-missing", "orphaned"),
    ("current-changed", "section-changed", "needs-revalidation"),
    ("current-quote-removed", "quote-removed", "needs-revalidation"),
    ("current-missing", "section-missing", "orphaned"),
    ("current-same", "section-unchanged", "active"),
])
def test_validator_anchor_changes_only_allowed_fields(policy_vault, anchor_case, decision, status):
    path = chapter(policy_vault)
    old_text = parse(policy_vault, path).body
    annotation = note(policy_vault, path, validity={"last_checked": day(-2), "result": "section-unchanged",
                                                   "retained": "untouched"}, updated=day(-3))
    if anchor_case.startswith("superseded"):
        updated = chapter(policy_vault, name="replacement", effective_from=day(-5))
        archived = chapter(policy_vault, folder="_Archive", status="superseded", effective_to=day(-5),
                           superseded_by=f"[[{updated.removesuffix('.md')}|replacement]]")
        (policy_vault / path).unlink()  # Simulate the guard's archive move in disk scratch.
        assert parse(policy_vault, archived).body == old_text
    else:
        updated = path
    meta = parse(policy_vault, updated).metadata
    updates = {"name": meta["version_label"], "effective_from": meta["effective_from"]}
    if anchor_case.endswith("changed"):
        chapter(policy_vault, **updates, sections=[section(text=QUOTE + " Additional lender condition.")])
    elif anchor_case.endswith("removed"):
        chapter(policy_vault, **updates, sections=[section(text="The former rule is no longer applicable.")])
    elif anchor_case.endswith("missing"):
        chapter(policy_vault, **updates, sections=[section(number="2", text="Separate new section.")])
    before = parse(policy_vault, annotation)
    base_bytes = (policy_vault / updated).read_bytes()
    report = validate.run(ROOT)
    after = parse(policy_vault, annotation)
    assert report["errors"] == []
    assert [entry["file"] for entry in report["changes"]] == [annotation]

    expected = deepcopy(before.metadata)
    expected["validity"].update(last_checked=day(0), result=decision)
    expected["status"] = status
    if anchor_case == "superseded-same":
        expected["base_ref"]["file"] = f"[[{updated.removesuffix('.md')}]]"
        expected["base_ref"]["base_version"] = Path(updated).stem
    assert after.metadata == expected
    assert after.body.startswith(before.body)
    assert len(after.body.removeprefix(before.body).splitlines()) == 1
    assert (policy_vault / updated).read_bytes() == base_bytes
    assert len((policy_vault / ROOT / "_log.md").read_text().splitlines()) == 1


def test_validator_dates_dry_run_reports_and_idempotence(policy_vault):
    base = chapter(policy_vault, last_verified=day(-31), superseded_by="[[Unrelated]]")
    chapter(policy_vault, name="duplicate")
    chapter(policy_vault, name="quarantined", policy_id="2", status="quarantined")
    review = note(policy_vault, base, filename="review", review_by=day(-1))
    expires = note(policy_vault, base, filename="expires", expires=day(-1), status="needs-revalidation")
    old_draft = note(policy_vault, base, filename="old-draft", authority="A4", created=day(-31), review_by=day(-1))
    boundary = note(policy_vault, base, filename="boundary", authority="A4", created=day(-30), review_by=day(0))
    withdrawn = note(policy_vault, base, filename="withdrawn", expires=day(-1), status="withdrawn")
    ended = notice(policy_vault, "ended", effective_to=day(-1), updated=day(-7), last_edited_by="existing")
    ending = notice(policy_vault, "ending", effective_to=day(0))
    future = notice(policy_vault, "future", effective_to=day(1))
    original = snapshot(policy_vault)

    dry_run = validate.run(ROOT, dry_run=True)
    assert dry_run["errors"] == []
    assert {item["file"] for item in dry_run["changes"]} == {review, expires, old_draft, boundary, ended}
    assert snapshot(policy_vault) == original
    assert not (policy_vault / ROOT / "_validator").exists()
    assert not (policy_vault / ROOT / "_log.md").exists()

    before_notice = parse(policy_vault, ended)
    actual = validate.run(ROOT)
    assert actual["changes"] == dry_run["changes"]
    assert actual["errors"] == []
    assert parse(policy_vault, review).metadata["status"] == "needs-revalidation"
    assert parse(policy_vault, expires).metadata["status"] == "expired"
    assert parse(policy_vault, old_draft).metadata["status"] == "expired"
    assert parse(policy_vault, boundary).metadata["status"] == "active"
    assert parse(policy_vault, ended).metadata == {**before_notice.metadata, "status": "expired"}
    assert parse(policy_vault, ended).body == before_notice.body
    assert snapshot(policy_vault)[base] == original[base]
    for path in (withdrawn, ending, future):
        assert snapshot(policy_vault)[path] == original[path]
    folder = policy_vault / ROOT / "_validator"
    daily = (folder / f"{day(0)}.md").read_text()
    assert daily == (folder / "latest.md").read_text() == actual["report"]
    for text in ("Current chapter has superseded_by", "Multiple current chapters", "Quarantined chapter",
                 "Red freshness", "Alcove changes: 4. Notice changes: 1.", "| EXB | 2 | 0 | 1 |"):
        assert text in daily
    assert len((policy_vault / ROOT / "_log.md").read_text().splitlines()) == 5
    state = snapshot(policy_vault)
    last_modified = {name: (policy_vault / name).stat().st_mtime_ns for name in state}
    assert validate.run(ROOT)["changes"] == []
    assert snapshot(policy_vault) == state
    assert {name: (policy_vault / name).stat().st_mtime_ns for name in state} == last_modified


def test_history_inserted_before_later_section_and_notice_crlf_preserved(policy_vault):
    base = chapter(policy_vault)
    annotation = note(policy_vault, base, review_by=day(-1))
    with (policy_vault / annotation).open("ab") as stream:
        stream.write(b"\n## Subsequent section\nUnchanged content.\n")
    before = parse(policy_vault, annotation)
    ended = notice(policy_vault, "crlf", effective_to=day(-1))
    file = policy_vault / ended
    file.write_bytes(file.read_bytes().replace(b"\n", b"\r\n"))
    body = parse(policy_vault, ended).body

    assert not validate.run(ROOT)["errors"]
    after = parse(policy_vault, annotation)
    assert edits._history(after.body)[:-1] == edits._history(before.body)
    assert len(edits._history(after.body)) == len(edits._history(before.body)) + 1
    assert after.body.endswith("## Subsequent section\nUnchanged content.\n")
    assert parse(policy_vault, ended).body == body


def test_validator_cannot_edit_base_body_or_escape_fixture(policy_vault):
    path = chapter(policy_vault)
    original = snapshot(policy_vault)
    with pytest.raises(ValueError, match="must be under"):
        validate.run("Elsewhere", dry_run=True)
    item = read_data.read(policy_vault / path, chapter=True)
    with pytest.raises(ValueError, match="Unexpected"):
        edits.apply_validation(path, ROOT, {"status": "expired"}, "test", item.revision)
    assert snapshot(policy_vault) == original


def test_default_root_validator_uses_existing_guard(policy_vault, monkeypatch):
    monkeypatch.setattr(config, "LENDER_POLICY_ROOT", ROOT)
    base = chapter(policy_vault)
    annotation = note(policy_vault, base, expires=day(-2))
    ended = notice(policy_vault, "ended", effective_to=day(-2))
    assert {item["file"] for item in validate.run()["changes"]} == {annotation, ended}
    assert parse(policy_vault, annotation).metadata["status"] == "expired"
    assert parse(policy_vault, ended).metadata["status"] == "expired"
