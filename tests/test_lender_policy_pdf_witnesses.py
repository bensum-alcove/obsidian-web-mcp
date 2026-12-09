"""Regression witnesses for PDF column assignments and history citations."""

import pytest

from obsidian_vault_mcp.lender_policy.format import parse_chapter, section_hash
from tests.test_lender_policy import capture_pdf, pdf, policy_vault, text_at


def capture_layout(rows):
    drawing = text_at("1 Eligibility", 40, 750)
    for y, row in enumerate(rows):
        drawing += "".join(text_at(text, x, 710 - y * 22) for text, x in row)
    result = capture_pdf(pdf(drawing), dry_run=True)
    section, = parse_chapter(result["markdown"])
    assert section["hash"] == section_hash(section["text"])
    assert result["extraction"]["numeric_check"] == "passed"
    return result, section


@pytest.mark.parametrize("headers,sparse", [
    ([("Rule", 40), ("A", 67), ("B", 79)], False),
    ([("Rule", 40), ("Standard", 205), ("Investor", 405)], True),
], ids=["compact", "wide-sparse"])
def test_moving_value_preserves_column_evidence(policy_vault, headers, sparse):
    captures = []
    for _, x in headers[1:]:
        row = ([] if sparse else [("Rule", 40)]) + [("Yes", x)]
        rows = [headers, row]
        if sparse:
            rows.append([("Valuation", 40), ("Desk", 205), ("Full", 405)])
        captures.append(capture_layout(rows))

    (left, first), (right, second) = captures
    assert first["text"] != second["text"], (left["status"], right["status"], first["text"])
    assert first["hash"] != second["hash"]
    assert left["status"] == right["status"] == "quarantined"
    assert all("table-unverified" in section["text"] for _, section in captures)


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
