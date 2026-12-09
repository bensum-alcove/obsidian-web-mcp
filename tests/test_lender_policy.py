"""Proof for policy capture using locally synthesized PDF text and geometry."""

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import re
from time import perf_counter

import frontmatter
import pytest

from obsidian_vault_mcp import config, mutation_ledger, server, vault
from obsidian_vault_mcp.access_context import AccessContext, access_context
from obsidian_vault_mcp.lender_policy import capture, extract, format as chapter_format
from obsidian_vault_mcp.lender_policy.legacy import policy_legacy_diff
from obsidian_vault_mcp.lender_policy.qa import numeric_qa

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


def pdf(*pages):
    """Create a PDF from text lines or explicit PDF drawing operators."""
    number = len(pages)
    kids = " ".join(f"{6 + i * 2} 0 R" for i in range(number))
    cmap = b"""begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Fixture def /CMapType 2 def
1 begincodespacerange
<00> <FF>
endcodespacerange
1 beginbfchar
<7E> <221A>
endbfchar
endcmap"""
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
             f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {7 + i * 2} 0 R >>").encode(),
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
def policy_vault(vault_dir, monkeypatch):
    root = vault_dir / "_scratch/canary/lpc-test/Lender Policy"
    lender = root / "Westpac"
    lender.mkdir(parents=True)
    monkeypatch.setattr(config, "LENDER_POLICY_ROOT", root.relative_to(vault_dir).as_posix())
    monkeypatch.setattr(config, "LENDER_POLICY_CLUTTER_LINES", None)
    monkeypatch.setenv("VAULT_MUTATION_LEDGER_MODE", "on")
    monkeypatch.delenv("VAULT_MUTATION_LEDGER_DIR", raising=False)
    monkeypatch.setattr(server, "_schedule_reindex", lambda path: None)
    identity = access_context.set(AccessContext("policy-test", "writer", "test"))
    try:
        yield vault_dir, root, lender
    finally:
        access_context.reset(identity)


def capture_pdf(source, **changes):
    data = {
        "lender_folder": "Westpac", "lender_code": "WBC", "policy_id": "03.16",
        "title": "Policy Fixture", "amendment_date": "2026-08-26", "published_date": "2026-08-16",
        "effective_from": "2026-08-26", "brands": ["Westpac"], "channel": "broker",
        "doc_class": "credit-policy", "source_system": "Fixture", "source_url": "https://example.invalid/",
        "source_entry_id": "100001", "source_file": "fixture.pdf", "topics": ["lvr-lmi"],
        "signed_as": "Policy Test Bot", "pdf_base64": base64.b64encode(source).decode("ascii"),
    }
    data.update(changes)
    return json.loads(server.policy_capture(**data))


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
def test_structure_and_clutter(policy_vault, with_toc):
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
    result = capture_pdf(pdf(*pages), dry_run=True)
    assert result["status"] == "current", result
    md = result["markdown"]
    sections = chapter_format.parse_chapter(md)
    numbers = ["preamble", *(["toc"] if with_toc else []), "1", "1.2", "1.2.3", "1.2.3.4", "change-history"]
    assert [section["number"] for section in sections] == numbers
    assert [s["level"] for s in sections if s["number"][0].isdigit()] == [2, 3, 4, 5]
    assert [p for p in re.findall(r"<!-- p\.(\d+) -->", md)] == ["1", "2", "3"]
    assert all(section["hash"] == chapter_format.section_hash(section["text"]) for section in sections)
    deepest = chapter_format.find_section(md, "WBC-03.16-1.2.3.4")
    assert deepest["pages"] == (2, 3)
    assert "Across pages." in deepest["text"]
    assert "appllies" in md
    if with_toc:
        assert "2 supporting documents are required." in deepest["text"]
    assert all(line not in md for line in clutter)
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
    result = capture_pdf(table_pdf(), dry_run=True)
    assert result["status"] == "current", result
    assert result["extraction"]["tables_rebuilt"] == 1
    assert "| Eligible products | Eligible products |" in result["markdown"]
    assert "| Bridge | ✓ |" in result["markdown"]


def test_unmappable_table_keeps_text_and_quarantines(policy_vault):
    result = capture_pdf(table_pdf(incomplete=True), dry_run=True)
    assert result["status"] == "quarantined", result
    assert result["extraction"]["tables_unverified"] == 1
    assert result["extraction"]["numeric_check"] == "passed"
    assert "<!-- table-unverified:" in result["markdown"]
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

    class NextDay:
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
    assert meta["extractor_version"] == "lpc-1"
    assert not list(lender.iterdir())
    assert not (root / "_log.md").exists()
    assert not (vault_dir / ".mutation-ledger").exists()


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
    assert len(list((lender / "Base/_Sources").iterdir())) == 1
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
        {"pdf_vault_path": "%2e%2e/file.pdf", "pdf_base64": None},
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
    assert capture_pdf(pdf("40 40 50 50 re S"))["error"] == "no_text_layer"
    assert capture_pdf(b"not a PDF")["error"] == "invalid_or_unsupported_pdf"
    assert "invalid_date" in capture_pdf(pdf(["1 Rules"]), published_date="2026-8-16")["error"]
    assert "invalid_date" in capture_pdf(pdf(["1 Rules"]), effective_from="2026-02-31")["error"]
    assert capture_pdf(pdf(["1 Rules"]), lender_folder="Absent")["error"] == "lender_folder_missing"
    synthetic = pdf(["1 Rules"])
    (vault_dir / "oversize.pdf").write_bytes(synthetic)
    monkeypatch.setattr(config, "LENDER_POLICY_MAX_PDF_BYTES", len(synthetic) - 1)
    assert capture_pdf(synthetic)["error"] == "pdf_over_size_cap"
    assert capture_pdf(synthetic, pdf_base64=None, pdf_vault_path="oversize.pdf")["error"] == "pdf_over_size_cap"
    assert not list(lender.iterdir())
    assert not (root / "_log.md").exists()
    monkeypatch.setattr(config, "LENDER_POLICY_ROOT", "Missing root")
    assert capture_pdf(synthetic)["error"] == "lender_policy_root_missing"


def test_numeric_check_counts_formats_and_multiplicity():
    source = "1 Rate\n$ 1,000.25 and 8 – 10%, then $1,000.25."
    body = "# H1\n\n> 55 banner\n\n## WBC 03.16 §1 Rate\n<!-- sid: WBC-03.16-1 | hash: sha256:0000000000000000000000000000000000000000000000000000000000000000 | pages: 3-3 -->\n<!-- p.3 -->\n$1000.25 and 8-10%, then $1,000.25."
    assert numeric_qa(source, body) == ("passed", "")
    failed, notes = numeric_qa(source, body.replace("then $1,000.25.", "then."))
    assert failed == "failed"
    assert notes == "$1000.25: PDF 2, capture 1"


def test_dropped_number_quarantines(policy_vault, monkeypatch):
    unmodified = extract.extract_pdf

    def extraction_with_dropped_number(*args, **kwargs):
        result = unmodified(*args, **kwargs)
        section = result.sections[0]
        section["text"] = section["text"].replace("$1,250", "")
        return result

    monkeypatch.setattr(capture, "extract_pdf", extraction_with_dropped_number)
    result = capture_pdf(pdf(["1 Rules", "Income at least $1,250."]))
    assert result["status"] == "quarantined"
    assert result["extraction"]["numeric_check"] == "failed"
    assert "$1250: PDF 1, capture 0" in result["extraction"]["qa_notes"]


def test_pdf_stored_once_and_both_writes_ledgered(policy_vault, monkeypatch):
    vault_dir, root, lender = policy_vault
    events, reindexed = [], []
    monkeypatch.setattr(mutation_ledger, "record", events.append)
    monkeypatch.setattr(server, "_schedule_reindex", reindexed.append)
    source = pdf(["1 Rules", "Limit is 80%."])
    (vault_dir / "input.pdf").write_bytes(source)
    (root / "_log.md").write_text("Existing activity")
    first = capture_pdf(source, pdf_base64=None, pdf_vault_path="input.pdf")
    second = capture_pdf(source, policy_id="02")
    assert first["created"] and second["created"]
    assert first["source_path"] == second["source_path"]
    source_path = vault_dir / first["source_path"]
    assert source_path.parent == lender / "Base/_Sources"
    assert source_path.name == vault.compute_revision(source)[7:19] + "-fixture.pdf"
    assert source_path.read_bytes() == source
    successes = [(event.tool, event.path) for event in events if event.result == "success"]
    log_path = f"{config.LENDER_POLICY_ROOT}/_log.md"
    assert successes == [
        ("policy_capture", first["source_path"]), ("policy_capture", first["path"]),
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


def test_binary_write_branch_is_confined(policy_vault):
    _, _, lender = policy_vault
    source = pdf(["1 Rules"])
    for relative in ("other.pdf", f"{config.LENDER_POLICY_ROOT}/Westpac/Base/_Sources/wrong.md"):
        with pytest.raises(ValueError, match="Binary writes"):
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
    started = perf_counter()
    result = capture_pdf(synthetic, dry_run=True)
    elapsed = perf_counter() - started
    assert result["status"] == "current"
    assert len(chapter_format.parse_chapter(result["markdown"])) == 40
    record_property("synthetic_40_page_capture_seconds", round(elapsed, 4))
    print(f"40-page synthetic capture: {elapsed:.4f}s")
