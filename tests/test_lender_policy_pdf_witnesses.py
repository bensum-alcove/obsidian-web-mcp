"""Regression witnesses for PDF column assignments and history citations."""

import pytest

from obsidian_vault_mcp.lender_policy.format import parse_chapter, section_hash
from tests.test_lender_policy import capture_pdf, pdf, policy_vault, text_at


def capture_layout(rows, *, leading=22):
    drawing = text_at("1 Eligibility", 40, 750)
    for y, row in enumerate(rows):
        drawing += "".join(text_at(text, x, 710 - y * leading) for text, x in row)
    result = capture_pdf(pdf(drawing), dry_run=True)
    section, = parse_chapter(result["markdown"])
    assert section["hash"] == section_hash(section["text"])
    assert result["extraction"]["numeric_check"] == "passed"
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
    assert left["status"] == right["status"] == "quarantined"
    assert all("table-unverified" in section["text"] for _, section in captures)
    if last_row:
        for (label, _), (_, section) in zip(headers[1:3], captures, strict=True):
            _, layout = section["text"].split("```text\n", 1)
            header, row, *_ = layout.splitlines()
            assert row.index("Yes") == header.index(label)


def test_unambiguous_borderless_table_is_current(policy_vault):
    headers = [("Rule", 40), ("Standard", 205), ("Investor", 405)]
    results = []
    for a, b in [("Yes", "No"), ("No", "Yes")]:
        result, section = capture_layout([headers, [("Guarantor", 40), (a, 205), (b, 405)]])
        assert result["status"] == "current"
        assert result["extraction"]["tables_rebuilt"] == 1
        assert f"| Guarantor | {a} | {b} |" in section["text"]
        results.append(section["hash"])
    assert results[0] != results[1]


@pytest.mark.parametrize("with_toc", [False, True])
def test_numbered_history_keeps_policy_anchors(policy_vault, with_toc):
    opening = ["Change history", "1 Amended wording."]
    if with_toc:
        opening = ["Contents", "1 Eligibility ....... 2", "2 Exceptions ....... 2", *opening]
    result = capture_pdf(pdf(opening, ["1 Eligibility", "2 Exceptions"]), dry_run=True)
    if not with_toc:
        assert result["status"] == "quarantined"
        assert "1 Amended wording." in result["extraction"]["qa_notes"]
        assert all(line in result["markdown"] for line in [*opening, "1 Eligibility", "2 Exceptions"])
        return
    assert result["status"] == "current"
    sections = parse_chapter(result["markdown"])
    history, eligibility, exceptions = sections[-3:]
    assert (history["number"], history["pages"]) == ("change-history", (1, 1))
    assert "1 Amended wording." in history["text"]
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
    assert result["extraction"]["numeric_check"] == "passed"
    if len(history_entries) > 1:
        assert result["status"] == "quarantined"
        notes = result["extraction"]["qa_notes"]
        assert "history_heading_boundary_uncertain" in notes
        assert all(entry in notes for entry in history_entries)
        assert all(line in result["markdown"] for line in [*history_entries, *headings])
        return
    assert result["status"] == "current"
    history, *policy = parse_chapter(result["markdown"])
    assert history["sid"] == "WBC-03.16-change-history"
    assert history["pages"] == (1, len(pages))
    assert all(entry in history["text"] for entry in history_entries)
    assert [(part["sid"], part["title"], part["pages"]) for part in policy] == [
        (f"WBC-03.16-{i}", heading.split(" ", 1)[1], (len(pages), len(pages)))
        for i, heading in enumerate(headings, start=1)
    ]
