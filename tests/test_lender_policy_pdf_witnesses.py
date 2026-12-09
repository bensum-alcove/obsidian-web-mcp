"""Regression witnesses for PDF column assignments and history text retention."""

import pytest

from obsidian_vault_mcp.lender_policy import capture, extract
from obsidian_vault_mcp.lender_policy.format import TABLE_MARKER, parse_chapter, section_hash
from tests.test_lender_policy import capture_pdf, pdf, policy_vault, text_at


def capture_layout(rows, *, leading=22):
    drawing = text_at("1 Eligibility", 40, 750)
    for y, row in enumerate(rows):
        drawing += "".join(text_at(text, x, 710 - y * leading) for text, x in row)
    result = capture_pdf(pdf(drawing), dry_run=True,
                         sections_hint=[{"number": "1", "title": "Eligibility"}])
    section, = parse_chapter(result["markdown"])
    assert section["hash"] == section_hash(section["text"])
    assert result["extraction"]["second_reader_check"] == "passed"
    return result, section


@pytest.mark.parametrize("headers,last_row,leading", [
    ([("Rule", 40), ("A", 67), ("B", 79)], [], 22),
    ([("Rule", 40), ("A", 64.5), ("B", 75.5)], [], 22),
    (
        [("Rule", 40), ("Standard", 205), ("Investor", 405)],
        [("Valuation", 40), ("Desk", 205), ("Full", 405)],
        22,
    ),
    (
        [("Rule", 40), ("Standard", 165), ("Investor", 300), ("Construction", 440)],
        [("Valuation", 40), ("Desk", 165), ("Full", 300), ("Site", 440)],
        32,
    ),
], ids=["compact", "dense-compact", "wide-sparse", "tall-wide-sparse"])
def test_moving_value_preserves_column_evidence(policy_vault, headers, last_row, leading):
    captures = []
    for _, x in headers[1:3]:
        row = ([] if last_row else [("Rule", 40)]) + [("Yes", x)]
        rows = [headers, row]
        if last_row:
            rows.append(last_row)
        captures.append(capture_layout(rows, leading=leading))

    (left, first), (right, second) = captures
    assert first["text"] != second["text"], (left["status"], right["status"], first["text"])
    assert first["hash"] != second["hash"]
    assert left["status"] == right["status"] == "current"
    assert all(TABLE_MARKER.format(1) in section["text"] for _, section in captures)
    if last_row:
        for (label, _), (_, section) in zip(headers[1:3], captures, strict=True):
            _, layout = section["text"].split("```text\n", 1)
            header, row, *_ = (line for line in layout.splitlines() if line.strip())
            assert row.index("Yes") == header.index(label)


def test_unambiguous_borderless_table_is_current(policy_vault):
    headers = [("Rule", 40), ("Standard", 205), ("Investor", 405)]
    results = []
    for a, b in [("Yes", "No"), ("No", "Yes")]:
        result, section = capture_layout([headers, [("Guarantor", 40), (a, 205), (b, 405)]])
        assert result["status"] == "current"
        assert result["extraction"]["tables_marked"] == 1
        row = next(line for line in section["text"].splitlines() if "Guarantor" in line)
        assert row.split() == ["Guarantor", a, b]
        results.append(section["hash"])
    assert results[0] != results[1]


@pytest.mark.parametrize("with_toc", [False, True])
def test_numbered_history_keeps_policy_anchors(policy_vault, with_toc):
    opening = ["Change history", "1 Amended wording."]
    if with_toc:
        opening = ["Contents", "1 Eligibility ....... 2", "2 Exceptions ....... 2", *opening]
    result = capture_pdf(pdf(opening, ["1 Eligibility", "2 Exceptions"]), dry_run=True, sections_hint=[
        {"number": "1", "title": "Eligibility"}, {"number": "2", "title": "Exceptions"},
    ])
    assert result["status"] == "current"
    sections = parse_chapter(result["markdown"])
    history, eligibility, exceptions = sections
    assert (history["number"], history["pages"]) == ("preamble", (1, 1))
    assert all(line in history["text"] for line in opening)
    assert (eligibility["sid"], eligibility["title"], eligibility["pages"]) == (
        "WBC-03.16-1", "Eligibility", (2, 2),
    )
    assert (exceptions["sid"], exceptions["title"], exceptions["pages"]) == (
        "WBC-03.16-2", "Exceptions", (2, 2),
    )


@pytest.mark.parametrize("history_entries,break_at", [
    (["1 Amended wording.", "2 Clarified exceptions.", "3 Updated dates."], 1),
    (["1 Amended wording.", "2 Clarified exceptions.", "3 Updated dates."], None),
    (["Amended wording."], None),
], ids=["continues", "same-page", "unnumbered"])
def test_history_boundary_without_contents(policy_vault, history_entries, break_at):
    headings = ["1 Eligibility", "2 Exceptions", "3 Valuation"]
    if break_at is None:
        pages = [["Change history", *history_entries, *headings]]
    else:
        pages = [["Change history", *history_entries[:break_at]],
                 [*history_entries[break_at:], *headings]]
    result = capture_pdf(pdf(*pages), dry_run=True)
    assert result["extraction"]["second_reader_check"] == "passed"
    assert result["status"] == "current"
    assert "no_contents_source" in result["extraction"]["qa_notes"]
    assert all(line in result["markdown"] for line in [*history_entries, *headings])
    sections = parse_chapter(result["markdown"])
    assert [(s["number"], s["pages"]) for s in sections] == [
        (f"p{n}", (n, n)) for n in range(1, len(pages) + 1)
    ]
    assert all(line in section["text"] for page, section in zip(pages, sections, strict=True) for line in page)


def test_staggered_prose_keeps_words(policy_vault):
    drawing = (
        text_at("Limit is 67% on this line", 40, 750)
        + text_at("x", 300, 747)
        + text_at("Amount is $350 on the next line", 41, 744)
    )
    result = capture_pdf(pdf(drawing), dry_run=True)
    text = parse_chapter(result["markdown"])[0]["text"]
    assert result["status"] == "current", result["extraction"]
    assert "Limit is 67% on this line" in " ".join(text.split())
    assert "Amount is $350 on the next line" in text


def test_gap_keeps_list_number_separate(policy_vault):
    drawing = text_at("2.", 40, 750) + text_at("135% threshold", 51, 750)
    result = capture_pdf(pdf(drawing), dry_run=True)
    assert "2. 135%" in parse_chapter(result["markdown"])[0]["text"]


def test_raised_note_keeps_postcode_separate(policy_vault):
    drawing = (
        text_at("Postcode", 40, 750) + text_at("4628", 205, 750)
        + text_at("3", 227.24, 753).replace("10 Tf", "5 Tf")
        + text_at("Next", 405, 750)
    )
    result = capture_pdf(pdf(drawing), dry_run=True)
    text = parse_chapter(result["markdown"])[0]["text"]
    assert "46283" not in text
    assert "4628" in text and "3" in text


def test_oldstyle_digits_and_off_page_notes(policy_vault):
    drawing = (
        text_at("~25% target", 40, 750).replace("/F1", "/F2")
        + text_at("Authoring notes", 610, 750)
    )
    result = capture_pdf(pdf(drawing, glyph="F731"), dry_run=True)
    text = parse_chapter(result["markdown"])[0]["text"]
    assert "125% target" in text
    assert "Authoring notes" not in text
    assert result["status"] == "current"


def test_independent_reader_names_each_page_with_changed_tokens(policy_vault, monkeypatch):
    def merged_and_dropped(*args, **kwargs):
        result = extract.extract_pdf(*args, **kwargs)
        result.sections[1]["text"] = result.sections[1]["text"].replace("3. 136%", "3.136%")
        result.sections[2]["text"] = result.sections[2]["text"].replace("19", "")
        return result

    monkeypatch.setattr(capture, "extract_pdf", merged_and_dropped)
    result = capture_pdf(pdf(["Overview"], ["3. 136% threshold"], ["19 days"]), dry_run=True)
    assert result["status"] == "quarantined"
    report = result["extraction"]
    assert report["second_reader_mismatch_pages"] == [2, 3]
    assert "p.2: token 1, reader '3', capture '3.136%'" in report["qa_notes"]
    assert "p.3: token 1, reader '19', capture 'days'" in report["qa_notes"]
