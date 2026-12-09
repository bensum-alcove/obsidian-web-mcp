"""Lender policy write boundaries using synthetic vault files only."""

import json
from urllib.parse import quote

import pytest
import yaml

from obsidian_vault_mcp import authoring_transaction, config, server, vault
from obsidian_vault_mcp.access_context import AccessContext, access_context
from obsidian_vault_mcp.lender_policy import format, writer
from tests.test_obsidian_config_guard import BO_AUTHORING_TOOLS, _calls

ROOT = "Lender Policy"
LENDER = f"{ROOT}/Fixture"
BASE = f"{LENDER}/Base/Chapters/FIX-1.md"
LOG = f"{ROOT}/_log.md"
ALCOVE = f"{LENDER}/Alcove"
BODY = "# Example\n\n> ALCOVE NOTE — NOT LENDER POLICY.\n\n## History\n- Initial entry\n"
HISTORY_LINE = "- Another entry\n"
HASH = "sha256:" + "0" * 64
KINDS = {
    "interpretation": "Interpretations/FIX-1-1-INT-example.md",
    "exception-pathway": "Exceptions/FIX-1-1-EXC-example.md",
    "exception-outcome": "Outcomes/FIX-OUT-2026-12-10-example.md",
    "credit-override": "Outcomes/FIX-OUT-2026-12-10-example.md",
    "exception-declined": "Outcomes/FIX-OUT-2026-12-10-example.md",
    "bdm-answer": "BDM-Log/FIX-BDM-2026-12-10-example.md",
}
NOTE = f"{ALCOVE}/{KINDS['interpretation']}"


@pytest.fixture
def policy(vault_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LENDER_POLICY_ROOT", ROOT)
    monkeypatch.setattr(config, "VAULT_TOOL_REFUSAL_LOG", str(tmp_path / "refusals.jsonl"))
    monkeypatch.setattr(server, "_schedule_reindex", lambda path: None)
    monkeypatch.delenv("LENDER_POLICY_GUARD", raising=False)
    monkeypatch.delenv("LENDER_POLICY_ALCOVE_WRITERS", raising=False)
    token = access_context.set(AccessContext("fixture-principal", "writer", "fixture"))
    try:
        (vault_dir / LENDER).mkdir(parents=True)
        yield vault_dir
    finally:
        access_context.reset(token)


def put(policy, path, content):
    target = policy / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content.encode())
    return target


def chapter(policy, number="1", text="Synthetic lender text.", *, pages=None):
    content = format.render_chapter(
        dict(lender="Fixture", lender_code="FIX", policy_id="1", title="Synthetic",
             version_label="Example", status="current"),
        [dict(number=number, title="Heading", pages=pages, text=text)],
    )
    put(policy, BASE, content)
    return format.find_section(content, f"FIX-1-{number}")


def variant(path, spelling):
    if spelling == "case":
        return path.upper()
    if spelling == "traversal":
        return "extra/../" + path
    if spelling == "backslash":
        return path.replace("/", "\\")
    if spelling == "encoded":
        return quote(path, safe="").replace("%", "%25")
    return path


GENERIC = sorted(_calls("x").keys() - {"policy_capture"})


@pytest.mark.parametrize("tool", GENERIC)
@pytest.mark.parametrize("spelling", ["exact", "case", "traversal", "backslash", "encoded"])
@pytest.mark.parametrize("path", [BASE, NOTE])
def test_generic_mutation_refused(policy, path, spelling, tool):
    requested = variant(path, spelling)
    prior = "---\ntype: example\n---\n## H\nold\n"
    if not tool.startswith("vault_move:destination"):
        put(policy, requested, prior)
    before = {p: p.read_bytes() for p in policy.rglob("*") if p.is_file() and ".mutation-ledger" not in p.parts}
    result = json.loads(_calls(requested)[tool]())
    error = result.get("error") or json.dumps(result.get("results", result))
    expected = "lender_policy_base_write_once" if path == BASE else "lender_policy_alcove_tool_only"
    assert expected in error or (spelling == "traversal" and "dotfiles" in error), result
    after = {p: p.read_bytes() for p in policy.rglob("*") if p.is_file() and ".mutation-ledger" not in p.parts}
    assert before == after


@pytest.mark.parametrize("tool", sorted(BO_AUTHORING_TOOLS))
@pytest.mark.parametrize("layer", ["Base", "Alcove"])
@pytest.mark.parametrize("spelling", ["exact", "case", "traversal", "backslash", "encoded"])
def test_bo_authoring_commit_refused(policy, monkeypatch, tool, layer, spelling):
    root = "Personal/Build Orchestrator"
    monkeypatch.setattr(config, "LENDER_POLICY_ROOT", root)
    path = variant(f"{root}/Fixture/{layer}/x.md", spelling)
    with pytest.raises(ValueError, match="lender_policy_|dotfiles"):
        authoring_transaction.commit(
            {path: "fixture"}, schedule_path=path, expected_revision=vault.REVISION_ABSENT,
            tool=tool, result={}, dry_run=True,
        )
    assert not (policy / path).exists()


def test_capture_writer_creates_only_new_chapters(policy):
    writer.create_base_file(BASE, "chapter", actor="fixture")
    with pytest.raises(FileExistsError):
        writer.create_base_file(BASE, "changed", actor="fixture")
    assert (policy / BASE).read_text() == "chapter"
    for path in [BASE.replace("Chapters", "Notices"), NOTE, BASE.replace(".md", ".pdf")]:
        with pytest.raises(ValueError):
            writer.create_base_file(path, "fixture", actor="fixture")
        assert not (policy / path).exists()


def test_non_markdown_create_refused(policy):
    path = f"{ROOT}/_Inbox/file.pdf"
    assert "lender_policy_" in json.loads(server.vault_write(path, "fixture"))["error"]
    assert not (policy / path).parent.exists()
    binary = put(policy, "fixture.md", "fixture")
    binary.write_bytes(b"\0\xff")
    assert "lender_policy_markdown_only" in json.loads(server.vault_move(
        "fixture.md", f"{ROOT}/_Inbox/binary.md", update_links=False,
    ))["error"]
    assert json.loads(server.vault_write(f"{ROOT}/_Inbox/file.md", "fixture"))["created"]


def test_only_the_two_archive_moves_pass(policy):
    chapter(policy)
    old = put(policy, f"{LENDER}/legacy.md", "---\ntype: lender-policy\n---\nFixture\n")
    archived = f"{LENDER}/Base/_Archive/FIX-1.md"
    legacy = f"{LENDER}/Base/_Archive/legacy-captures/legacy.md"
    assert json.loads(server.vault_move(BASE, archived, update_links=False))["moved"]
    assert json.loads(server.vault_move(str(old.relative_to(policy)), legacy, update_links=False))["moved"]
    for source, dest in [
        (archived, BASE),
        (legacy, f"{LENDER}/Base/_Archive/legacy.md"),
        ("test-note.md", f"{LENDER}/Base/_Archive/legacy-captures/test-note.md"),
        (LENDER, f"{ROOT}/Renamed"),
    ]:
        assert "lender_policy_base_write_once" in json.loads(server.vault_move(source, dest))["error"]


def test_symlink_to_base_is_refused(policy):
    chapter(policy)
    (policy / "alias").symlink_to((policy / BASE).parent)
    assert "lender_policy_base_write_once" in json.loads(server.vault_write("alias/FIX-1.md", "fixture"))["error"]


def test_log_append_only_and_shadow(policy, monkeypatch, tmp_path):
    assert json.loads(server.vault_append(LOG, "first\n"))["created"]
    assert "lender_policy_log_append_only" in json.loads(server.vault_write(LOG, "overwrite"))["error"]
    assert "lender_policy_log_append_only" in json.loads(server.vault_delete(LOG, confirm=True))["error"]
    assert (policy / LOG).read_text() == "first"
    monkeypatch.setenv("LENDER_POLICY_GUARD", "shadow")
    assert json.loads(server.vault_write(BASE, "shadow"))["created"]
    events = [json.loads(line) for line in (tmp_path / "refusals.jsonl").read_text().splitlines()]
    assert any(e.get("rule") == "lender_policy_log_append_only" and e["outcome"] == "refused" for e in events)
    assert any(e.get("rule") == "lender_policy_base_write_once" and e["outcome"] == "would-refuse" for e in events)


def meta(path, fields, revision=None):
    return json.loads(server.policy_base_update_meta(
        path, fields, "Fixture Bot", "Fixture update", revision or vault.read_file(path)[1]["revision"],
    ))


def test_metadata_only_preserves_body_bytes(policy):
    chapter(policy)
    content = (policy / BASE).read_bytes().replace(b"\n", b"\r\n") + b" \t\r\n"
    (policy / BASE).write_bytes(content)
    before = content.split(b"\r\n---\r\n", 1)[1]
    put(policy, "deal.md", "Fixture")
    assert meta(BASE, {"status": "superseded", "last_verified": "2026-12-10",
                       "superseded_by": "[[test-note]]",
                       "client_applications": ["[[deal]] (2026-12-10)"]})["updated"]
    header, body = (policy / BASE).read_bytes().split(b"\r\n---\r\n", 1)
    assert body == before
    assert b"last_verified: '2026-12-10'" in header
    assert b"Fixture Bot" in header and b"fixture-principal" in header
    assert BASE in (policy / LOG).read_text()


@pytest.mark.parametrize("fields", [
    {"title": "changed"}, {"status": "active"}, {"effective_to": "2026-02-30"},
    {"last_verified": "2026-1-01"}, {"replaced_by": "[[absent]]"},
    {"client_applications": ["[[test-note]]"]},
    {"client_applications": ["[[absent]] (2026-12-10)"]},
    {"verified_how": "method\n---\n# Replaced body"},
])
def test_invalid_metadata_or_body_edits_refused(policy, fields):
    chapter(policy)
    before = (policy / BASE).read_bytes()
    assert "error" in meta(BASE, fields)
    assert (policy / BASE).read_bytes() == before


def annotation(section, *, kind="interpretation", authority="A4", **overrides):
    fields = dict(
        kind=kind, authority=authority, lender="Fixture", lender_code="FIX", brands=["Fixture"],
        base_ref=dict(file=f"[[{BASE[:-3]}]]", section=section["sid"], section_hash=section["hash"],
                      quote="Synthetic lender text."),
        stance="clarifies", summary="Example", review_by="2026-12-10", status="active",
    )
    fields.update(overrides)
    return fields


def annotate(fields, body=BODY, *, path=NOTE, revision=vault.REVISION_ABSENT, quote_dates=True):
    frontmatter = yaml.safe_dump(fields, sort_keys=False)
    if not quote_dates:
        frontmatter = frontmatter.replace("'2026-12-10'", "2026-12-10")
    return json.loads(server.policy_annotation_write(
        path, f"---\n{frontmatter}---\n{body}", "Fixture Bot", revision,
    ))


TIER_FIELDS = {
    "A1": dict(confirmed_by="Fixture Person", confirmed_role="credit manager", confirmed_date="2026-12-10",
               confirmation_method="email", evidence=["fixture email"], evidence_quote="Fixture evidence."),
    "A2": dict(deal_refs=["[[test-note]]"], deal_outcome="declined", evidence=["fixture email"]),
    "A3": dict(approved_by_alcove="Ben", approved_date="2026-12-10"),
    "A4": {},
}


@pytest.mark.parametrize("authority", list(TIER_FIELDS))
@pytest.mark.parametrize("kind", list(KINDS))
def test_each_kind_and_tier(policy, kind, authority):
    section = chapter(policy)
    fields = annotation(section, kind=kind, authority=authority, **TIER_FIELDS[authority])
    path = f"{ALCOVE}/{KINDS[kind]}"
    for key in [*annotation(section), *TIER_FIELDS[authority]]:
        assert "error" in annotate({k: v for k, v in fields.items() if k != key}, path=path), key
    for key in fields["base_ref"]:
        missing = fields | {"base_ref": {k: v for k, v in fields["base_ref"].items() if k != key}}
        assert "error" in annotate(missing, path=path), key
    assert annotate(fields, path=path)["created"]


@pytest.mark.parametrize("number,pages", [("p1", (1, 1)), ("2.4", (1, 2)), ("eligibility", None)])
def test_anchor_accepts_capture_section_kinds(policy, number, pages):
    marker = format.TABLE_MARKER.format(1)
    section = chapter(policy, number, f"Synthetic lender text.\n{marker}\nNext sentence.", pages=pages)
    fields = annotation(section)
    fields["base_ref"]["quote"] = "Synthetic lender text.  Next sentence."
    fields["base_ref"]["section_hash"] = HASH
    path = f"{ALCOVE}/Interpretations/{section['sid']}-INT-example.md"
    assert "section_hash" in annotate(fields, path=path)["error"]
    fields["base_ref"]["section_hash"] = section["hash"]
    assert annotate(fields, path=path)["created"]


@pytest.mark.parametrize("key,value", [
    ("file", "[[absent]]"), ("section", "FIX-1-absent"), ("quote", "text not in the chapter"),
])
def test_bad_anchor_refused(policy, key, value):
    fields = annotation(chapter(policy))
    fields["base_ref"][key] = value
    assert "error" in annotate(fields)


@pytest.mark.parametrize("overrides", [
    {"kind": "bdm-answer"}, {"authority": "A5"}, {"status": "current"},
    {"authority": "A1", **TIER_FIELDS["A1"], "confirmation_method": "phone"},
    {"authority": "A3", **TIER_FIELDS["A3"], "approved_by_alcove": "Fixture Bot"},
])
def test_invalid_annotation_metadata_refused(policy, overrides):
    assert "error" in annotate(annotation(chapter(policy), **overrides))


def test_annotation_dates_filename_and_credit_role(policy):
    fields = annotation(chapter(policy, text="No exceptions are permitted.\nSynthetic lender text."),
                        authority="A1", stance="departs-from-base", **TIER_FIELDS["A1"])
    assert "error" in annotate(fields, quote_dates=False)
    assert "error" in annotate(fields, path=f"{ALCOVE}/Interpretations/wrong.md")
    assert "error" in annotate(fields | {"confirmed_role": "BDM"})
    assert annotate(fields)["created"]


@pytest.mark.parametrize("bad_body", [
    BODY.replace("Initial entry", "Edited") + HISTORY_LINE,
    BODY.replace("- Initial entry\n", HISTORY_LINE),
    BODY,
    BODY + "\n",
])
def test_history_is_append_only(policy, bad_body):
    fields = annotation(chapter(policy))
    assert annotate(fields)["created"]
    before = (policy / NOTE).read_bytes()
    revision = vault.compute_revision(before)
    assert "History" in annotate(fields, bad_body, revision=revision)["error"]
    assert (policy / NOTE).read_bytes() == before
    assert annotate(fields, BODY + HISTORY_LINE, revision=revision)["updated"]


def test_annotation_allowlist_and_audit(policy, monkeypatch, tmp_path):
    fields = annotation(chapter(policy))
    monkeypatch.setenv("LENDER_POLICY_ALCOVE_WRITERS", "other")
    assert "error" in annotate(fields)
    event = json.loads((tmp_path / "refusals.jsonl").read_text().splitlines()[-1])
    assert event["tool"] == "policy_annotation_write" and event["principal"] == "fixture-principal"
    monkeypatch.setenv("LENDER_POLICY_ALCOVE_WRITERS", "other, fixture-principal")
    assert annotate(fields)["created"]
    log = (policy / LOG).read_text()
    assert "Fixture Bot" in log and "fixture-principal" in log



def test_crafted_metadata_render_that_changes_body_is_refused(policy, monkeypatch):
    from obsidian_vault_mcp.lender_policy import edits

    chapter(policy)
    before = (policy / BASE).read_bytes()
    render = edits.update_frontmatter_fields
    monkeypatch.setattr(edits, "update_frontmatter_fields", lambda document, updates: render(document, updates) + "Injected")
    assert "body bytes" in meta(BASE, {"status": "withdrawn"})["error"]
    assert (policy / BASE).read_bytes() == before


def test_existing_annotations_cannot_be_overwritten_with_stale_revision(policy, monkeypatch):
    fields = annotation(chapter(policy))
    assert annotate(fields)["created"]
    monkeypatch.setenv("VAULT_OPTIMISTIC_CONCURRENCY_MODE", "off")
    assert annotate(fields, BODY + HISTORY_LINE)["conflict"]
    assert HISTORY_LINE not in (policy / NOTE).read_text()



@pytest.mark.parametrize("status", ["needs-revalidation", "orphaned", "absorbed", "withdrawn"])
def test_known_stale_status_can_retain_an_old_hash(policy, status):
    fields = annotation(chapter(policy), status=status)
    fields["base_ref"]["section_hash"] = HASH
    assert annotate(fields)["created"]


def test_history_heading_inside_comment_is_not_a_section(policy):
    fields = annotation(chapter(policy))
    hidden = BODY.replace("## History\n- Initial entry", "<!--\n## History\n- Initial entry\n-->")
    assert "History" in annotate(fields, hidden)["error"]


def test_base_notice_accepts_only_notice_statuses(policy):
    notice = BASE.replace("Chapters", "Notices")
    put(policy, notice, "---\nstatus: pending\n---\n> Synthetic lender notice\n")
    assert "error" in meta(notice, {"status": "current"})
    assert meta(notice, {"status": "active"})["updated"]
    assert (policy / notice).read_text().endswith("> Synthetic lender notice\n")


def test_ancestors_and_protected_link_repairs_are_guarded(policy):
    chapter(policy, text="Synthetic lender text. See [[test-note]].")
    before = (policy / BASE).read_bytes()
    result = json.loads(server.vault_move("test-note.md", "renamed.md"))
    assert result["moved"]
    assert any(item["path"] == BASE and "lender_policy_base_write_once" in item["error"]
               for item in result["links_failed"])
    assert (policy / BASE).read_bytes() == before
    assert "lender_policy_base_write_once" in json.loads(server.vault_move(ROOT, "renamed-policy"))["error"]
