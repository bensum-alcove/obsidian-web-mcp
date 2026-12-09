"""Proof for policy capture using locally synthesized PDF text and geometry."""

import ast
from concurrent.futures import ThreadPoolExecutor
import json
import inspect
import os
from pathlib import Path
import stat
import tempfile
import re
from threading import Barrier
from time import perf_counter

import frontmatter
import pytest

from obsidian_vault_mcp import config, mutation_ledger, server, vault
from obsidian_vault_mcp.access_context import AccessContext, access_context
from obsidian_vault_mcp.lender_policy import capture, extract, format as chapter_format, source_store
from obsidian_vault_mcp.lender_policy.legacy import policy_legacy_diff
from obsidian_vault_mcp.lender_policy.qa import second_reader_qa

VECTORS = [
    ("LVR ≤80% - LMI and LMI waivers are not available\n",
     "sha256:05d344e027751248bcd8fd7b761213ba9fd9149b65bea2dfbd88815c78a03cf4"),
    ("<!-- p.14 -->\nNo exceptions are permitted for the 1 year\nassessment method.\n",
     "sha256:32df3b462aa41bb43edb2ebc7d442805c872953a053efa972f7dc0b0b3867149"),
    ("Customer’s “estimated” value – see table\n\n| Type | Long form |\n|---|---|\n| Bridging | √ |\n",
     "sha256:1bc685debe6cd7e25de02304200cf0ea7038fc5523c4a74b9ebbcf6ddf6a1318"),
]


def text_at(text, x, y):
    font = "F1"
    if "√" in text:
        font, text = "F2", text.replace("√", "~")
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /{font} 10 Tf 1 0 0 1 {x} {y} Tm ({escaped}) Tj ET\n"


def stream(body):
    return f"<< /Length {len(body)} >>\nstream\n".encode() + body + b"\nendstream"


def pdf(*pages, first_page_links="", glyph="221A"):
    """Create a PDF from text lines or explicit PDF drawing operators."""
    number = len(pages)
    kids = " ".join(f"{6 + i * 2} 0 R" for i in range(number))
    cmap = f"""begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Fixture def /CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
1 beginbfchar
<7E> <{glyph}>
endbfchar
endcmap""".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Count {number} /Kids [{kids}] >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding /ToUnicode 5 0 R >>",
        stream(cmap),
    ]
    for i, page in enumerate(pages):
        if isinstance(page, list):
            page = "".join(text_at(line, 40, 750 - 20 * j) for j, line in enumerate(page))
        objects.extend([
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] "
             f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {7 + i * 2} 0 R "
             f"{first_page_links if i == 0 else ''}>>").encode(),
            stream(page.encode("cp1252")),
        ])
    output = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    output += b"".join(f"{offset:010} 00000 n \n".encode() for offset in offsets)
    output += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return output


def table_pdf(*, incomplete=False):
    operators = text_at("1 Table evidence", 40, 750)
    if incomplete:
        operators += (
            "40 680 m 240 680 l S\n40 650 m 240 650 l S\n40 620 m 140 620 l S\n"
            "40 620 m 40 680 l S\n140 620 m 140 680 l S\n240 650 m 240 680 l S\n"
        )
        operators += text_at("Term", 50, 661) + text_at("Cap", 155, 661)
        operators += text_at("12 months", 50, 631) + text_at("$20,000", 155, 631)
    else:
        operators += (
            "40 680 m 240 680 l S\n40 650 m 240 650 l S\n40 620 m 240 620 l S\n"
            "40 620 m 40 680 l S\n140 620 m 140 650 l S\n240 620 m 240 680 l S\n"
        )
        operators += text_at("Eligible products", 50, 661)
        operators += text_at("Bridge", 50, 631) + text_at("√", 155, 631)
    return pdf(operators)


@pytest.fixture
def policy_vault(vault_dir, tmp_path, monkeypatch):
    root = vault_dir / "_scratch/canary/lpc-test/Lender Policy"
    lender = root / "Westpac"
    lender.mkdir(parents=True)
    monkeypatch.setattr(config, "LENDER_POLICY_ROOT", root.relative_to(vault_dir).as_posix())
    for setting, name in (("LENDER_POLICY_STAGING", "staging"), ("LENDER_POLICY_STORE", "store")):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.setattr(config, setting, directory)
    (vault_dir / ".obsidian/config.json").unlink()
    monkeypatch.setenv("VAULT_MUTATION_LEDGER_MODE", "on")
    monkeypatch.setenv("VAULT_MUTATION_LEDGER_DIR", str(tmp_path / "ledger"))
    monkeypatch.setattr(server, "_schedule_reindex", lambda path: None)
    identity = access_context.set(AccessContext("policy-test", "writer", "test"))
    try:
        yield vault_dir, root, lender
    finally:
        access_context.reset(identity)


def capture_source(source, *, kind, **changes):
    with tempfile.NamedTemporaryFile(dir=config.LENDER_POLICY_STAGING, suffix=f".{kind}", delete=False) as staged:
        staged.write(source)
    data = {
        "lender_folder": "Westpac", "lender_code": "WBC", "policy_id": "03.16",
        "title": "Policy Fixture", "amendment_date": "2026-08-26", "published_date": "2026-08-16",
        "effective_from": "2026-08-26", "brands": ["Westpac"], "channel": "broker",
        "doc_class": "credit-policy", "source_system": "Fixture", "source_url": "https://example.invalid/",
        "source_entry_id": "100001", "source_file": f"fixture.{kind}", "topics": ["lvr-lmi"],
        "signed_as": "Policy Test Bot", "source_path": Path(staged.name).name,
        "source_sha256": vault.compute_revision(source), "source_kind": kind,
        "retrieved_at": "2026-08-26T15:30:00-04:00", "retrieved_by": "Fixture Retriever",
    }
    data.update(changes)
    return json.loads(server.policy_capture(**data))


def capture_pdf(source, **changes):
    return capture_source(source, kind="pdf", **changes)


def capture_html(source, **changes):
    return capture_source(source, kind="html", **changes)


def test_public_registration():
    from obsidian_vault_mcp.access_control import AccessClass, classify, should_register

    assert classify("policy_capture") is AccessClass.MUTATION
    assert classify("policy_legacy_diff") is AccessClass.READ
    assert not should_register("policy_capture", "read_only")
    assert should_register("policy_legacy_diff", "read_only")
    server._audit_registered_tools(server.VAULT_ACCESS_MODE)


@pytest.mark.parametrize("text,digest", VECTORS)
def test_section_hash_vectors(text, digest):
    assert chapter_format.section_hash(text) == digest


def test_hash_normalisation_order():
    assert chapter_format.normalise(" ① <!-- hidden\n20 -->′ \n√\tＡ ") == "1 ' ✓ A"


@pytest.mark.parametrize("with_toc", [False, True])
def test_structure_and_visible_pdf_text(policy_vault, with_toc):
    titles = ["1 Scope", "1.2 Access", "1.2.3 Terms", "1.2.3.4 Borrowers"]
    clutter = ["Logout", "Contact Us", "Rate this policy", "Comment on this policy", "Home View Policy"]
    pages = [["Lender's introductory text", *clutter]]
    if with_toc:
        pages[0] += ["Table of Contents", *(f"{title} ....... 2" for title in titles), "Change history"]
    pages += [[titles[0], "Policy appllies.", titles[1], "85.5% required.",
               titles[2], "Terms apply.", titles[3], "Which customers qualify?"],
              ["Across pages.", "Change history", "Prior limit was $50,000."]]
    if with_toc:
        pages[1].append("2 supporting documents are required.")
    hint = [dict(zip(("number", "title"), heading.split(" ", 1), strict=True)) for heading in titles]
    result = capture_pdf(pdf(*pages), dry_run=True, sections_hint=hint)
    assert result["status"] == "current", result
    md = result["markdown"]
    sections = chapter_format.parse_chapter(md)
    numbers = ["preamble", "1", "1.2", "1.2.3", "1.2.3.4"]
    assert [section["number"] for section in sections] == numbers
    assert [s["level"] for s in sections if s["number"][0].isdigit()] == [2, 3, 4, 5]
    assert [p for p in re.findall(r"<!-- p\.(\d+) -->", md)] == ["1", "2", "3"]
    assert all(section["hash"] == chapter_format.section_hash(section["text"]) for section in sections)
    deepest = chapter_format.find_section(md, "WBC-03.16-1.2.3.4")
    assert deepest["pages"] == (2, 3)
    assert "Across pages." in deepest["text"]
    assert "appllies" in md
    if with_toc:
        assert "Table of Contents" in sections[0]["text"]
        assert "2 supporting documents are required." in deepest["text"]
    assert all(line in md for line in clutter)
    assert "Prior limit was $50,000." in sections[-1]["text"]


def test_renderer_parser_round_trip():
    meta = {"lender_code": "NAB", "policy_id": "1", "lender": "NAB", "title": "Rules",
            "version_label": "amended 2025-02-02", "captured_date": "2025-02-02"}
    inputs = [
        {"number": "preamble", "title": "Preamble", "pages": (1, 1),
         "text": "<!-- p.1 -->\n\n> Scope"},
        {"number": "1.2.3.4.5.6", "title": "Exceptions", "pages": (2, 3),
         "text": "<!-- p.2 -->\n<!-- table-unverified: unclear -->\n```text\n## Example\n```\n\n<!-- p.3 -->\n"},
        {"number": "change-history", "title": "Change history", "pages": (3, 3), "text": ""},
    ]
    markdown = chapter_format.render_chapter(meta, inputs)
    parsed = chapter_format.parse_chapter(markdown)
    assert len(parsed) == len(inputs)
    lines = markdown.splitlines()
    for section, original in zip(parsed, inputs, strict=True):
        assert all(section[key] == value for key, value in original.items())
        assert lines[section["start_line"] - 1].endswith(original["title"])
        assert "\n".join(lines[section["start_line"] + 1:section["end_line"]]) == original["text"]
    assert parsed[1]["level"] == 6
    assert chapter_format.render_chapter(meta, parsed) == markdown


def test_merged_cells_and_ticks(policy_vault):
    result = capture_pdf(table_pdf(), dry_run=True,
                         sections_hint=[{"number": "1", "title": "Table evidence"}])
    assert result["status"] == "current", result
    assert result["extraction"]["tables_marked"] == 1
    assert result["markdown"].count("Eligible products") == 1
    assert re.search(r"Bridge +√", result["markdown"])


def test_incomplete_table_keeps_text_and_is_current(policy_vault):
    result = capture_pdf(table_pdf(incomplete=True), dry_run=True,
                         sections_hint=[{"number": "1", "title": "Table evidence"}])
    assert result["status"] == "current", result
    assert result["extraction"]["tables_marked"] == 1
    assert result["extraction"]["second_reader_check"] == "passed"
    assert chapter_format.TABLE_MARKER.format(1) in result["markdown"]
    assert "```text" in result["markdown"]
    assert "$20,000" in result["markdown"]


def test_brand_only_patterns(policy_vault):
    _, _, lender = policy_vault
    source = pdf(["1 Rules", "Available to WBC Brand Only.", "Terms apply."])
    assert "brand-only:" not in capture_pdf(source, dry_run=True)["markdown"]
    (lender / "_manifest.md").write_text(
        "---\nbrand_only_patterns:\n  - pattern: 'WBC Brand Only'\n    brand: WBC\n---\n"
    )
    result = capture_pdf(source, dry_run=True)
    assert "<!-- brand-only: WBC -->\nAvailable to WBC Brand Only." in result["markdown"]


def test_determinism_dry_run_and_dates(policy_vault, monkeypatch):
    from datetime import datetime

    class NextDay(datetime):
        days = iter([10, 11])

        @classmethod
        def now(cls, tz):
            return datetime(2026, 12, next(cls.days), tzinfo=tz)

    monkeypatch.setattr(capture, "datetime", NextDay)
    vault_dir, root, lender = policy_vault
    source = pdf(["1 Rules", "Limit is $2,000."])
    first = capture_pdf(source, dry_run=True)["markdown"]
    second = capture_pdf(source, dry_run=True)["markdown"]
    assert first != second
    assert first.replace('captured_date: "2026-12-10"', 'captured_date: "2026-12-11"') == second
    for field in ("published_date", "amendment_date", "effective_from", "captured_date"):
        assert re.search(rf'^{field}: "[0-9-]+"$', first, re.MULTILINE)
    meta = frontmatter.loads(first).metadata
    assert meta["captured_by"] == "Policy Test Bot (policy-test)"
    assert meta["extractor_version"] == "lpc-2"
    assert not list(lender.iterdir())
    assert not (root / "_log.md").exists()
    assert not list(config.LENDER_POLICY_STORE.iterdir())
    assert not (vault_dir.parent / "ledger").exists()


def test_refuses_existing_chapter_and_avoids_orphan_on_known_duplicate(policy_vault, monkeypatch):
    monkeypatch.setenv("VAULT_OPTIMISTIC_CONCURRENCY_MODE", "off")
    vault_dir, root, lender = policy_vault
    original = pdf(["1 Rules", "Terms apply."])
    result = capture_pdf(original)
    chapter = vault_dir / result["path"]
    original_markdown = chapter.read_bytes()
    assert capture_pdf(original)["error"] == "already_captured"
    assert capture_pdf(pdf(["1 Rules", "Other terms apply."]))["error"] == "path_exists"
    assert chapter.read_bytes() == original_markdown
    assert len(list((config.LENDER_POLICY_STORE / "WBC").glob("*.pdf"))) == 1
    assert len((root / "_log.md").read_text().splitlines()) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"lender_folder": "../Westpac"},
        {"lender_folder": "westpac"},
        {"lender_folder": "Westpac."},
        {"lender_folder": "%57estpac"},
        {"lender_folder": "%2557estpac"},
        {"lender_folder": "Westpac/Base"},
        {"lender_folder": "Westpac\\Base"},
        {"lender_folder": "Westpac／Base"},
        {"source_file": "../other.pdf"},
        {"source_file": "%2E%2E%2Fother.pdf"},
        {"source_file": ".ObSiDiAn.pdf"},
        {"policy_id": "../../01"},
    ],
)
def test_refuses_path_spellings(policy_vault, changes):
    _, root, lender = policy_vault
    result = capture_pdf(pdf(["1 Rules"]), **changes)
    assert "error" in result
    assert not list(lender.iterdir())
    assert not (root / "_log.md").exists()


def test_refuses_symlink_redirects_and_wrong_destination_case(policy_vault):
    vault_dir, root, lender = policy_vault
    outside = vault_dir / "elsewhere"
    outside.mkdir()
    base = lender / "Base"
    base.symlink_to(outside, target_is_directory=True)
    assert "error" in capture_pdf(pdf(["1 Rules"]))
    base.unlink()
    (lender / "base").mkdir()
    assert "error" in capture_pdf(pdf(["1 Rules"]))
    assert not list(outside.iterdir())
    assert not (root / "_log.md").exists()


def test_pdf_and_date_refusals(policy_vault, monkeypatch):
    vault_dir, root, lender = policy_vault
    image_only = capture_pdf(pdf("40 40 50 50 re S"), dry_run=True)
    assert image_only["status"] == "quarantined"
    assert "p.1: page has content but yielded no text" in image_only["extraction"]["qa_notes"]
    assert capture_pdf(b"not a PDF")["error"] == "invalid_or_unsupported_pdf"
    assert "invalid_date" in capture_pdf(pdf(["1 Rules"]), published_date="2026-8-16")["error"]
    assert "invalid_date" in capture_pdf(pdf(["1 Rules"]), effective_from="2026-02-31")["error"]
    assert capture_pdf(pdf(["1 Rules"]), lender_folder="Absent")["error"] == "lender_folder_missing"
    synthetic = pdf(["1 Rules"])
    monkeypatch.setattr(config, "LENDER_POLICY_SOURCE_MAX_MB", 1)
    assert capture_pdf(synthetic + b" " * (1024 * 1024))["error"] == "source_over_cap"
    assert not list(lender.iterdir())
    assert not (root / "_log.md").exists()
    monkeypatch.setattr(config, "LENDER_POLICY_ROOT", "Missing root")
    assert capture_pdf(synthetic)["error"] == "lender_policy_root_missing"


def test_second_reader_detects_order_loss_and_numeric_changes():
    source = "1 Rate\n$1,000.25 and 8–10%, then $1,000.25."
    source_pdf = pdf(source.splitlines())
    body = """# H1

> 55 banner

## WBC 03.16 §1 Rate
<!-- sid: WBC-03.16-1 | hash: sha256:0000000000000000000000000000000000000000000000000000000000000000 | pages: 1-1 -->
<!-- p.1 -->
$1,000.25 and 8–10%, then $1,000.25.
"""
    check, note = second_reader_qa(source_pdf, body, section_kind="hint", page_count=1)
    assert check["second_reader_check"] == "passed"
    assert check["source_tokens"] == check["capture_tokens"]
    assert note == ""
    for altered in (
        body.replace("and 8–10%, then", "then 8–10%, and"),
        body.replace("then $1,000.25.", "then."),
        body.replace("1,000.25", "1000.25", 1),
        body.replace("$1,000.25", "$-1,000.25", 1),
    ):
        check, note = second_reader_qa(source_pdf, altered, section_kind="hint", page_count=1)
        assert check["second_reader_check"] == "failed"
        assert note.startswith("second_reader_mismatch: p.1: token")


def test_dropped_number_quarantines(policy_vault, monkeypatch):
    unmodified = extract.extract_pdf

    def extraction_with_dropped_number(*args, **kwargs):
        result = unmodified(*args, **kwargs)
        section = result.sections[0]
        section["text"] = section["text"].replace("$1,250", "")
        return result

    monkeypatch.setattr(capture, "extract_pdf", extraction_with_dropped_number)
    result = capture_pdf(pdf(["1 Rules", "Income at least $1,250."]),
                         sections_hint=[{"number": "1", "title": "Rules"}])
    assert result["status"] == "quarantined"
    assert result["extraction"]["second_reader_check"] == "failed"
    assert "second_reader_mismatch: p.1: token" in result["extraction"]["qa_notes"]


def test_pdf_stored_once_and_markdown_writes_ledgered(policy_vault, monkeypatch):
    vault_dir, root, lender = policy_vault
    events, reindexed = [], []
    monkeypatch.setattr(mutation_ledger, "record", events.append)
    monkeypatch.setattr(server, "_schedule_reindex", reindexed.append)
    source = pdf(["Contents", "1 Rules ....... 2"], ["1 Rules", "Limit is 80%."])
    (root / "_log.md").write_text("Existing activity")
    hint = [{"number": "1", "title": "Rules"}]
    first = capture_pdf(source, sections_hint=hint)
    assert first["created"]
    source_path = config.LENDER_POLICY_STORE / first["source_path"]
    sidecar = source_path.with_suffix(".source.json")
    stored_original = source_path.stat()
    stored_sidecar = sidecar.stat()
    second = capture_pdf(source, policy_id="02", retrieved_by="Second Retriever", sections_hint=hint)
    assert second["created"]
    assert first["source_path"] == second["source_path"]
    assert source_path.parent == config.LENDER_POLICY_STORE / "WBC"
    assert source_path.name == vault.compute_revision(source)[7:] + ".pdf"
    assert source_path.read_bytes() == source
    assert source_path.stat().st_ino == stored_original.st_ino
    assert source_path.stat().st_mtime_ns == stored_original.st_mtime_ns
    assert sidecar.stat().st_ino == stored_sidecar.st_ino
    assert sidecar.stat().st_mtime_ns == stored_sidecar.st_mtime_ns
    assert stat.S_IMODE(source_path.stat().st_mode) == stat.S_IMODE(sidecar.stat().st_mode) == 0o444
    assert json.loads(sidecar.read_text()) == {
        "sha256": vault.compute_revision(source), "lender_code": "WBC", "source_kind": "pdf",
        "source_system": "Fixture", "source_url": "https://example.invalid/", "source_entry_id": "100001",
        "source_file": "fixture.pdf", "bytes": len(source), "retrieved_at": "2026-08-26T15:30:00-04:00",
        "retrieved_by": "Fixture Retriever", "lender_date": "2026-08-26", "date_basis": "lender",
        "first_chapter": first["path"],
    }
    assert all(path.suffix == ".md" for path in vault_dir.rglob("*") if path.is_file())
    successes = [(event.tool, event.path) for event in events if event.result == "success"]
    log_path = f"{config.LENDER_POLICY_ROOT}/_log.md"
    assert successes == [
        ("policy_capture", first["path"]),
        ("vault_append", log_path), ("policy_capture", second["path"]), ("vault_append", log_path),
    ]
    assert len(events) == len(successes)
    assert all(event.actor == "policy-test" for event in events)
    assert reindexed == [first["path"], log_path, second["path"], log_path]
    lines = (root / "_log.md").read_text().splitlines()
    assert len(lines) == 3 and lines[0] == "Existing activity"
    assert lines[1].endswith(f"AEST | Policy Test Bot (policy-test) | capture | {first['path']} | current")


def test_atomic_create_does_not_overwrite_a_late_file(policy_vault, monkeypatch):
    _, _, lender = policy_vault
    original = vault.os.link

    def competing_create(src, dest, **kwargs):
        if str(dest).endswith(".md"):
            (lender / "Base/Chapters/WBC-03.16-Policy-Fixture-amended-2026-08-26.md").write_text("won the race")
        original(src, dest, **kwargs)

    monkeypatch.setenv("VAULT_OPTIMISTIC_CONCURRENCY_MODE", "shadow")
    monkeypatch.setattr(vault.os, "link", competing_create)
    result = capture_pdf(pdf(["1 Rules"]))
    assert result["error"] == "path_exists"
    assert result["message"] == "Original retained in the source store."
    assert (config.LENDER_POLICY_STORE / result["source_path"]).is_file()
    target = next((lender / "Base/Chapters").glob("*.md"))
    assert target.read_text() == "won the race"
    assert not list(target.parent.glob("*.tmp"))


def test_concurrent_capture_log_does_not_lose_lines(policy_vault):
    _, root, _ = policy_vault
    source = pdf(["1 Rules"])

    def run(policy_id):
        marker = access_context.set(AccessContext("concurrent-test", "writer", "test"))
        try:
            return capture_pdf(source, policy_id=policy_id)
        finally:
            access_context.reset(marker)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(run, ["01", "02", "03", "04"]))
    assert all(item.get("created") for item in outcomes), outcomes
    assert len((root / "_log.md").read_text().splitlines()) == 4


def test_binary_vault_writes_and_payload_arguments_are_unavailable(policy_vault):
    _, _, lender = policy_vault
    source = pdf(["1 Rules"])
    schema = server.mcp._tool_manager._tools["policy_capture"].parameters
    inputs = schema["properties"]
    assert {"source_sha256", "source_path", "source_kind", "retrieved_at", "retrieved_by"} <= set(schema["required"])
    assert not {"pdf_base64", "pdf_vault_path"} & inputs.keys()
    for relative in ("other.pdf", f"{config.LENDER_POLICY_ROOT}/Westpac/Base/_Sources/old.pdf"):
        with pytest.raises(ValueError, match="Vault writes require text"):
            vault.write_file_atomic(relative, source, tool="policy_capture", create_only=True)
    assert not (lender / "Base").exists()


def test_legacy_alignment_and_insertion_locations(policy_vault):
    vault_dir, _, _ = policy_vault
    result = capture_pdf(pdf(["Intro", "1 Terms", "Text one.", "Text two."]))
    clean = "---\ntype: legacy\n---\n```text\nIntro\n1 Terms\nText one.\nText two.\n```\n"
    (vault_dir / "legacy.md").write_text(clean)
    clean_result = policy_legacy_diff("legacy.md", result["path"])
    assert clean_result["match_ratio"] == 1
    assert not clean_result["legacy_only"] and not clean_result["capture_only"]

    legacy = clean.replace("```text", "# Header block\nAlcove summary.\n```text")
    legacy = legacy.replace("Text one.\n", "Text one.\nAlcove inserted mid-body paragraph.\n")
    legacy += "## Key rules relied on\nOur key rules.\n"
    (vault_dir / "legacy.md").write_text(legacy)
    diff = json.loads(server.policy_legacy_diff("legacy.md", result["path"]))
    assert diff["match_ratio"] < 1
    spans = diff["legacy_only"]
    assert spans[0]["text"] == "# Header block" and spans[0]["start_line"] == 4
    assert spans[1]["heading"] == "# Header block"
    mid = next(span for span in spans if "mid-body" in span["text"])
    assert mid["inside_code_block"] and mid["heading"] == "# Header block"
    assert any("## Key rules relied on" in span["text"] and not span["inside_code_block"] for span in spans)
    assert not diff["capture_only"]


def test_40_page_capture_time(policy_vault, record_property):
    synthetic = pdf(*([f"{i} Policy part", f"Loan {i} stays below 95%."] for i in range(1, 41)))
    hint = [{"number": str(i), "title": "Policy part"} for i in range(1, 41)]
    started = perf_counter()
    result = capture_pdf(synthetic, dry_run=True, sections_hint=hint)
    elapsed = perf_counter() - started
    assert result["status"] == "current"
    assert len(chapter_format.parse_chapter(result["markdown"])) == 40
    record_property("synthetic_40_page_capture_seconds", round(elapsed, 4))
    print(f"40-page synthetic capture: {elapsed:.4f}s")


@pytest.mark.parametrize("variant,expected", [
    ("../outside.html", "source_outside_staging"),
    ("$outside", "source_outside_staging"),
    ("$wrong_case_root", "source_outside_staging"),
    ("link.html", "source_outside_staging"),
    ("%2e%2E%2Foutside.html", "source_outside_staging"),
    ("%252e%252e/outside.html", "source_outside_staging"),
    ("FIXTURE.HTML", "source_not_regular_file"),
    ("directory", "source_not_regular_file"),
    ("fifo", "source_not_regular_file"),
])
def test_staging_rejects_path_variants(policy_vault, tmp_path, variant, expected):
    data = b"<h1>Limits</h1><p>One rule.</p>"
    outside = tmp_path / "outside.html"
    outside.write_bytes(data)
    staging = config.LENDER_POLICY_STAGING
    (staging / "fixture.html").write_bytes(data)
    (staging / "link.html").symlink_to(outside)
    (staging / "directory").mkdir()
    os.mkfifo(staging / "fifo")
    path = {
        "$outside": str(outside),
        "$wrong_case_root": str(staging.with_name("STAGING") / "fixture.html"),
    }.get(variant, variant)
    assert capture_html(data, source_path=path)["error"] == expected
    assert not list(config.LENDER_POLICY_STORE.iterdir())


def test_staging_accepts_absolute_and_inbound_symlink(policy_vault):
    data = b"<h1>Limits</h1><p>One rule.</p>"
    staged = config.LENDER_POLICY_STAGING / "source.html"
    staged.write_bytes(data)
    alias = staged.with_name("alias.html")
    alias.symlink_to(staged)
    first = capture_html(data, source_path=str(staged), dry_run=True)
    second = capture_html(data, source_path=alias.name, dry_run=True)
    assert first["status"] == "current"
    assert first == second


def test_staging_checks_hash_before_writes(policy_vault):
    data = b"<h1>Limits</h1><p>One rule.</p>"
    _, root, lender = policy_vault
    result = capture_html(data, source_sha256="sha256:" + "a" * 64)
    assert result["error"] == "source_hash_mismatch"
    assert not list(config.LENDER_POLICY_STORE.iterdir())
    assert not list(lender.iterdir())
    assert not (root / "_log.md").exists()


def test_store_refuses_existing_wrong_hash_without_overwriting(policy_vault):
    data = b"<h1>Limits</h1><p>One rule.</p>"
    target = config.LENDER_POLICY_STORE / "WBC" / (vault.compute_revision(data)[7:] + ".html")
    target.parent.mkdir()
    target.write_bytes(b"different bytes")
    target.chmod(0o444)
    assert capture_html(data)["error"] == "source_store_collision"
    assert target.read_bytes() == b"different bytes"
    assert list(target.parent.iterdir()) == [target]


def test_store_publication_has_no_delete_or_replacement_path():
    module = ast.parse(inspect.getsource(source_store))
    direct_calls = {node.func.attr for node in ast.walk(module)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert direct_calls.isdisjoint({"unlink", "remove", "replace", "rmtree", "rename", "write_bytes", "write_text"})
    rename_call = next(node for node in ast.walk(module)
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "rename")
    assert isinstance(rename_call.args[-1], ast.Name) and rename_call.args[-1].id == "_RENAME_NOREPLACE"
    assert source_store._RENAME_NOREPLACE == 1


def test_html_structure_and_visible_text(policy_vault):
    source = """<html><head><title>Invisible 100</title></head><body>
    <header>Header 101</header><nav>Navigation 102</nav><footer>Footer 103</footer>
    <script>let x = 104;</script><style>p { z-index: 105; }</style>
    <p hidden>Hidden 106</p><p aria-hidden='TRUE'>Hidden 107</p>
    <p style='color:red; DISPLAY: /* css */ none !important'>Hidden 108</p>
    <p>Portal menu</p><p>Rate this policy</p>
    <h1>1 Eligibility</h1><p>Limit is <b>80</b>%.</p>
    <h4>1.2 Other rules</h4><p>Policy appllies.</p>
    <table><caption>Evidence for 2026</caption>
    <tr><th colspan="2">12 months</th></tr><tr><td>Bridge</td><td>✔</td></tr></table>
    </body></html>""".encode("utf-8")
    result = capture_html(source, dry_run=True)
    assert result["status"] == "current", result
    assert result["extraction"]["second_reader_check"] == "passed"
    md = result["markdown"]
    sections = chapter_format.parse_chapter(md)
    assert [(entry["number"], entry["level"], entry["pages"]) for entry in sections] == [
        ("preamble", 2, None), ("1", 2, None), ("1.2", 3, None),
    ]
    assert '<th colspan="2">12 months</th>' in md
    assert md.count("12 months") == 1
    assert "<td>Bridge</td><td>✔</td>" in md
    for line in ("Limit is 80%.", "Policy appllies.", "Evidence for 2026", "Portal menu", "Rate this policy"):
        assert line in md
    for hidden in ("Invisible", "Header 10", "Navigation", "Footer 10", "Hidden"):
        assert hidden not in md
    assert " | pages:" not in md and "<!-- p." not in md
    assert frontmatter.loads(md)["source_pages"] is None


def test_html_ragged_table_keeps_source_cell_order(policy_vault):
    source = (
        b"<h1>Rates</h1><table><tr><th>A</th><th>B</th></tr>"
        b"<tr><td>80% -<br>7 years</td></tr></table>"
    )
    result = capture_html(source, dry_run=True)
    assert result["status"] == "current"
    assert result["extraction"]["second_reader_check"] == "passed"
    assert "<tr><th>A</th><th>B</th></tr><tr><td>80% -<br>7 years</td></tr>" in result["markdown"]


def test_unnumbered_html_sections_and_determinism(policy_vault, monkeypatch):
    from datetime import datetime

    class NextDay(datetime):
        days = iter([10, 11])

        @classmethod
        def now(cls, tz):
            return datetime(2026, 12, next(cls.days), tzinfo=tz)

    monkeypatch.setattr(capture, "datetime", NextDay)
    source = b"<h1>Rates and terms</h1><p>80%.</p><h3>Special Cases</h3><p>Loan 7.</p><h3>Special Cases</h3>"
    first = capture_html(source, dry_run=True)["markdown"]
    second = capture_html(source, dry_run=True)["markdown"]
    assert first.replace('captured_date: "2026-12-10"', 'captured_date: "2026-12-11"') == second
    sections = chapter_format.parse_chapter(first)
    assert [(section["number"], section["level"]) for section in sections] == [
        ("rates-and-terms", 2), ("special-cases", 3), ("special-cases-2", 3),
    ]
    meta = frontmatter.loads(first).metadata
    assert chapter_format.render_chapter(meta, sections) == first
    assert all(section["hash"] == chapter_format.section_hash(section["text"]) for section in sections)


def test_html_visible_number_dropped_from_capture_quarantines(policy_vault, monkeypatch):
    extract_html = capture.extract_html

    def extraction_with_dropped_number(*args, **kwargs):
        result = extract_html(*args, **kwargs)
        result.sections[0]["text"] = result.sections[0]["text"].replace("88%", "")
        return result

    monkeypatch.setattr(capture, "extract_html", extraction_with_dropped_number)
    result = capture_html(b"<h1>Rules</h1><p>Limit is 88%.</p>", dry_run=True)
    assert result["status"] == "quarantined"
    assert result["extraction"]["second_reader_check"] == "failed"
    assert "second_reader_mismatch: HTML: token" in result["extraction"]["qa_notes"]


def test_retrieved_date_filename_and_sidecar(policy_vault):
    vault_dir, _, _ = policy_vault
    original = b"<h1>Eligibility</h1><p>One rule.</p>"
    result = capture_html(original, date_basis="retrieved", amendment_date=None,
                          published_date=None, effective_from=None)
    assert result["created"], result
    chapter = vault_dir / result["path"]
    assert chapter.name == "WBC-03.16-Policy-Fixture-retrieved-2026-08-27.md"
    meta = frontmatter.loads(chapter.read_text()).metadata
    assert meta["amendment_date"] is None
    assert meta["version_label"] == "retrieved 2026-08-27"
    assert meta["date_basis"] == "retrieved"
    assert meta["source_kind"] == "html"
    assert meta["source_store"] == result["source_path"]
    stored = config.LENDER_POLICY_STORE / meta["source_store"]
    assert stored.read_bytes() == original
    assert json.loads(stored.with_suffix(".source.json").read_text())["lender_date"] is None
    assert capture_html(original, date_basis="retrieved")["error"] == "amendment_date_must_be_null"
    assert capture_html(original, amendment_date=None)["error"] == "amendment_date_required"
    assert capture_html(original, retrieved_at="2026-08-26T10:00:00")["error"].startswith("invalid_retrieved_at")


def test_changes_by_section_hash_in_dry_run_and_capture(policy_vault):
    vault_dir, root, _ = policy_vault
    old = b"<h2>1 Changed</h2><p>Limit 80%.</p><h2>2 Kept</h2><p>Same.</p><h2>3 Removed</h2><p>Obsolete.</p>"
    new = b"<h2>1 Changed</h2><p>Limit 90%.</p><h2>2 Kept</h2><p>Same.</p><h2>4 New</h2><p>Added.</p>"
    first = capture_html(old)
    previous = vault_dir / first["path"]
    before = previous.read_bytes()
    before_log = (root / "_log.md").read_bytes()
    store_files = set(config.LENDER_POLICY_STORE.rglob("*"))
    update = {"amendment_date": "2026-08-27", "supersedes": first["path"]}
    estimated = capture_html(new, dry_run=True, **update)
    expected = {
        "changed": [{"sid": "WBC-03.16-1", "old_hash": chapter_format.section_hash("Limit 80%."),
                     "new_hash": chapter_format.section_hash("Limit 90%.")}],
        "added": ["WBC-03.16-4"], "removed": ["WBC-03.16-3"], "unchanged_count": 1,
    }
    assert estimated["change_report"] == expected
    assert not (vault_dir / estimated["path"]).exists()
    assert (root / "_log.md").read_bytes() == before_log
    assert set(config.LENDER_POLICY_STORE.rglob("*")) == store_files
    second = capture_html(new, **update)
    assert second["created"] and second["change_report"] == expected
    assert previous.read_bytes() == before
    assert first["source_path"] != second["source_path"]
    assert (config.LENDER_POLICY_STORE / first["source_path"]).read_bytes() == old
    assert (config.LENDER_POLICY_STORE / second["source_path"]).read_bytes() == new
    assert frontmatter.loads((vault_dir / second["path"]).read_text())["supersedes"] == first["path"]
    assert (root / "_log.md").read_text().splitlines()[-1].endswith("changed: 1, added: 1, removed: 1, unchanged: 1")


def test_supersedes_refuses_a_path_outside_chapters_and_archive(policy_vault):
    vault_dir, _, _ = policy_vault
    data = b"<h1>Rules</h1><p>Limit 80%.</p>"
    first = capture_html(data)
    original = (vault_dir / first["path"]).read_bytes()
    (vault_dir / "other.md").write_bytes(original)
    result = capture_html(data, supersedes="other.md", amendment_date="2026-08-27", dry_run=True)
    assert result["error"] == "invalid_supersedes_chapter"


def test_borderless_pdf_preserves_ambiguous_column_layout(policy_vault):
    def matrix(column):
        return pdf("".join(text_at(*item) for item in [
            ("1 Eligibility", 40, 750),
            ("Product", 40, 710), ("Standard", 205, 710), ("Investor", 405, 710),
            ("Guarantor required", 40, 688), ("Yes", column, 688),
            ("Valuation", 40, 666), ("Desk", 205, 666), ("Full", 405, 666),
        ]))

    for column, product in ((205, "Standard"), (405, "Investor")):
        result = capture_pdf(matrix(column), dry_run=True)
        assert result["status"] == "current"
        assert result["extraction"]["tables_marked"] == 1
        section, = chapter_format.parse_chapter(result["markdown"])
        header = next(line for line in section["text"].splitlines() if "Investor" in line)
        row = next(line for line in section["text"].splitlines() if re.search(r"Guarantor +required", line))
        assert row.index("Yes") == header.index(product)


def test_html_hidden_table_cells_are_omitted(policy_vault):
    doc = (
        b"<h2>1 Eligibility</h2><table>"
        b"<tr><th aria-hidden='true' colspan='2'>Standard 123</th><th>Investor</th></tr>"
        b"<tr><td>Guarantor required</td><td hidden colspan='2'>No 456</td></tr></table>"
    )
    result = capture_html(doc, dry_run=True)
    assert result["status"] == "current"
    assert result["extraction"]["second_reader_check"] == "passed"
    assert "<tr><th>Investor</th></tr>" in result["markdown"]
    assert "<tr><td>Guarantor required</td></tr>" in result["markdown"]
    assert "Standard 123" not in result["markdown"]
    assert "No 456" not in result["markdown"]


def test_pdf_leading_change_history_preserves_later_citations(policy_vault):
    doc = pdf(["Change history", "Amended wording."],
              ["1 Eligibility", "Customers must qualify.", "2 Exceptions", "None allowed."])
    result = capture_pdf(doc, dry_run=True, sections_hint=[
        {"number": "1", "title": "Eligibility"}, {"number": "2", "title": "Exceptions"},
    ])
    assert result["status"] == "current"
    history, eligibility, exceptions = chapter_format.parse_chapter(result["markdown"])
    assert (history["number"], history["pages"]) == ("preamble", (1, 1))
    assert "Change history\nAmended wording." in history["text"]
    assert (eligibility["sid"], eligibility["pages"]) == ("WBC-03.16-1", (2, 2))
    assert (exceptions["sid"], exceptions["pages"]) == ("WBC-03.16-2", (2, 2))


@pytest.mark.parametrize("kind", ["pdf", "html"])
def test_brand_heading_keeps_marker_heading_and_sid_adjacent(policy_vault, kind):
    _, _, lender = policy_vault
    (lender / "_manifest.md").write_text(
        "---\nbrand_only_patterns:\n  - pattern: '^2 WBC Brand Only$'\n    brand: WBC\n---\n"
    )
    if kind == "pdf":
        result = capture_pdf(pdf(["1 Eligibility", "General rules.", "2 WBC Brand Only",
                                  "Loan restrictions apply."]), dry_run=True, sections_hint=[
            {"number": "1", "title": "Eligibility"}, {"number": "2", "title": "WBC Brand Only"},
        ])
    else:
        result = capture_html(b"<h2>1 Eligibility</h2><p>General rules.</p>"
                              b"<h2>2 WBC Brand Only</h2><p>Loan restrictions apply.</p>", dry_run=True)
    markdown = result["markdown"]
    assert result["status"] == "current"
    assert "<!-- brand-only: WBC -->\n## WBC 03.16 §2 WBC Brand Only\n<!-- sid:" in markdown
    first, second = chapter_format.parse_chapter(markdown)
    assert first["text"].endswith("General rules.")
    assert second["heading_brands"] == ["WBC"]
    assert all(chapter_format.section_hash(s["text"]) == s["hash"] for s in (first, second))
    assert chapter_format.render_chapter(frontmatter.loads(markdown).metadata, [first, second]) == markdown


@pytest.mark.parametrize("fence", ["```", "~~~~text"])
def test_literal_pdf_fence_preserves_hashes_and_change_report(policy_vault, fence):
    hint = [{"number": "1", "title": "Scope"}, {"number": "2", "title": "Exceptions"}]
    old = capture_pdf(pdf(["1 Scope", fence, "2 Exceptions", "None allowed."]), policy_id="CREDIT", sections_hint=hint)
    assert old["created"]
    original = (config.VAULT_PATH / old["path"]).read_text()
    first, second = chapter_format.parse_chapter(original)
    assert first["text"].endswith("\\" + fence)
    assert all(chapter_format.section_hash(s["text"]) == s["hash"] for s in (first, second))
    updated = capture_pdf(
        pdf(["1 Scope", fence, "2 Exceptions", "2 exceptions allowed."]),
        policy_id="CREDIT", amendment_date="2026-08-27", supersedes=old["path"], dry_run=True, sections_hint=hint,
    )
    assert updated["change_report"]["changed"] == [{
        "sid": "WBC-CREDIT-2", "old_hash": second["hash"],
        "new_hash": chapter_format.section_hash("2 exceptions allowed."),
    }]
    assert updated["change_report"]["unchanged_count"] == 1
    assert updated["extraction"]["second_reader_check"] == "passed"


def test_capture_recovers_missing_log_entry_once_on_concurrent_retry(policy_vault, monkeypatch):
    vault_dir, root, _ = policy_vault
    old = capture_html(b"<h2>1 Scope</h2><p>Old terms.</p>")
    doc = b"<h2>1 Scope</h2><p>New terms.</p>"
    update = {"amendment_date": "2026-08-27", "supersedes": old["path"]}
    limit = len(capture_html(doc, dry_run=True, **update)["markdown"].encode()) + 256
    monkeypatch.setattr(config, "MAX_CONTENT_SIZE", limit)
    monkeypatch.setenv("VAULT_OPTIMISTIC_CONCURRENCY_MODE", "off")
    log = root / "_log.md"
    history = log.read_text()
    log.write_text(history + "x" * limit)
    first = capture_html(doc, **update)
    assert first["created"] and first["error"].startswith("log_append_failed:")
    chapter = vault_dir / first["path"]
    stored = config.LENDER_POLICY_STORE / first["source_path"]
    inodes = chapter.stat().st_ino, stored.stat().st_ino
    log.write_text(history)
    assert capture_html(doc, dry_run=True, **update)["error"] == "already_captured"
    assert log.read_text() == history

    append = capture.vault_append
    ready_to_append = Barrier(4, timeout=10)

    def simultaneous_append(*args, **kwargs):
        ready_to_append.wait()
        return append(*args, **kwargs)

    monkeypatch.setattr(capture, "vault_append", simultaneous_append)

    def retry(_):
        marker = access_context.set(AccessContext("retry-test", "writer", "test"))
        try:
            return capture_html(doc, amendment_date=update["amendment_date"], signed_as="Retry Bot")
        finally:
            access_context.reset(marker)

    with ThreadPoolExecutor(max_workers=4) as pool:
        retries = list(pool.map(retry, range(4)))
    assert all(result["error"] == "already_captured" for result in retries)
    entry, = log.read_text().removeprefix(history).splitlines()
    assert f" | Policy Test Bot (policy-test) | capture | {first['path']} | current | " in entry
    assert entry.endswith("changed: 1, added: 0, removed: 0, unchanged: 0")
    assert (chapter.stat().st_ino, stored.stat().st_ino) == inodes


def test_captured_pdf_table_retains_layout_and_numbers(policy_vault):
    source = table_pdf(incomplete=True)
    result = capture_pdf(source, dry_run=True)
    assert result["status"] == "current"
    section, = chapter_format.parse_chapter(result["markdown"])
    assert "> Table as laid out on page 1, check the original before relying on its layout." in section["text"]
    assert len(re.findall(r"12 +months", section["text"])) == section["text"].count("$20,000") == 1
    assert result["extraction"]["second_reader_check"] == "passed"


def test_mismatched_pdf_hint_cites_each_page(policy_vault):
    result = capture_pdf(pdf(["1 Scope", "First page."], ["Second page."]), dry_run=True,
                         sections_hint=[{"number": "2", "title": "Missing"}])
    assert result["status"] == "current"
    sections = chapter_format.parse_chapter(result["markdown"])
    assert [(s["number"], s["title"], s["pages"]) for s in sections] == [
        ("p1", "Policy Fixture p.1", (1, 1)), ("p2", "Policy Fixture p.2", (2, 2)),
    ]
    assert "2 Missing" in result["extraction"]["qa_notes"]


def test_pdf_content_without_extracted_text_quarantines(policy_vault):
    result = capture_pdf(pdf(["1 Scope", "Extracted text."], "40 40 50 50 re f", ""),
                         sections_hint=[{"number": "1", "title": "Scope"}])
    assert result["created"]
    assert result["status"] == "quarantined"
    assert "p.2: page has content but yielded no text" in result["extraction"]["qa_notes"]
    assert "p.3: page has content" not in result["extraction"]["qa_notes"]


def test_collapsed_disclosures_keep_policy_text(policy_vault, monkeypatch):
    monkeypatch.setattr(config, "LENDER_POLICY_CLUTTER_LINES", "Portal feedback")
    result = capture_html(b"""
        <main><h1>Terms</h1>
        <button aria-expanded="false" aria-controls="limits limits2">Limits</button>
        <div id="limits" aria-hidden="true"><p>Threshold 69%.</p></div>
        <div id="limits2" hidden style="display: none"><p>Limit $4 million.</p></div>
        <broker-accordion><section>
            <button aria-expanded="false">Exceptions</button>
            <div class="accordion__content" aria-hidden="true"><p>Cap 94%.</p></div>
        </section></broker-accordion>
        <div hidden>Unrelated controls</div>
        <div id="cookie-banner">Cookies</div><p>Portal feedback</p>
        </main>
        """, dry_run=True)
    text = chapter_format.parse_chapter(result["markdown"])[0]["text"]
    assert "Threshold 69%" in text
    assert "Limit $4 million" in text
    assert "Cap 94%" in text
    assert "Unrelated controls" not in text
    assert "Cookies" not in text
    assert "Portal feedback" not in text
    assert result["status"] == "current"
