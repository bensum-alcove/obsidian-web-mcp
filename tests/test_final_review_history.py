import frontmatter
import pytest

from obsidian_vault_mcp import vault
from obsidian_vault_mcp.lender_policy.format import parse_chapter
from tests.test_lender_policy import capture_pdf, pdf, policy_vault


def test_numbered_opening_history_without_final_punctuation(policy_vault):
    source = pdf(
        ["Change history", "1 Amended wording", "2 Clarified exceptions"],
        ["3 Updated dates", "1 Eligibility", "2 Exceptions", "3 Valuation"],
    )
    result = capture_pdf(source)
    assert result["status"] == "quarantined"
    assert result["created"]
    markdown, _ = vault.read_file(result["path"])
    chapter = frontmatter.loads(markdown)
    assert chapter["status"] == "quarantined"
    assert chapter["extraction"] == result["extraction"]
    notes = chapter["extraction"]["qa_notes"]
    assert "history_heading_boundary_uncertain" in notes
    for line in ["1 Amended wording", "2 Clarified exceptions", "3 Updated dates"]:
        assert line in notes
        assert line in chapter.content
    for line in ["1 Eligibility", "2 Exceptions", "3 Valuation"]:
        assert line in chapter.content


@pytest.mark.parametrize("ending", ["?", ".", ""])
def test_numbered_policy_title_may_end_in_question_mark(policy_vault, ending):
    source = pdf(
        ["Change history", "An eligibility rule changed."],
        [f"1 Who is eligible{ending}", "Applicants must satisfy the criteria.", "2 Exceptions"],
    )
    result = capture_pdf(source, dry_run=True)
    assert result["status"] == "current"
    assert "history_heading_boundary_uncertain" not in result["extraction"]["qa_notes"]
    history, *policy = parse_chapter(result["markdown"])
    assert [(section["sid"], section["title"], section["pages"]) for section in policy] == [
        ("WBC-03.16-1", f"Who is eligible{ending}", (2, 2)),
        ("WBC-03.16-2", "Exceptions", (2, 2)),
    ]
    assert history["pages"] == (1, 1)


@pytest.mark.parametrize("contents_first", [True, False])
def test_contents_anchors_policy_after_numbered_opening_history(policy_vault, contents_first):
    contents = ["Contents", "1 Eligibility ....... 3", "2 Exceptions ....... 3", "3 Valuation ....... 3"]
    opening = ["Change history", "1 Amended wording", "2 Clarified exceptions"]
    if contents_first:
        pages = [contents, opening, ["3 Updated dates", "1 Eligibility", "2 Exceptions", "3 Valuation"]]
    else:
        pages = [opening, ["3 Updated dates", *contents], ["1 Eligibility", "2 Exceptions", "3 Valuation"]]
    source = pdf(*pages)
    result = capture_pdf(source, dry_run=True)
    assert result["status"] == "current"
    assert "history_heading_boundary_uncertain" not in result["extraction"]["qa_notes"]
    first, second, *policy = parse_chapter(result["markdown"])
    toc, history = (first, second) if contents_first else (second, first)
    assert toc["number"] == "toc"
    assert history["sid"] == "WBC-03.16-change-history"
    assert history["pages"] == ((2, 3) if contents_first else (1, 2))
    for line in ["1 Amended wording", "2 Clarified exceptions", "3 Updated dates"]:
        assert line in history["text"]
    assert [(section["sid"], section["title"], section["pages"]) for section in policy] == [
        ("WBC-03.16-1", "Eligibility", (3, 3)),
        ("WBC-03.16-2", "Exceptions", (3, 3)),
        ("WBC-03.16-3", "Valuation", (3, 3)),
    ]


def test_numbered_history_after_unnumbered_intro(policy_vault):
    result = capture_pdf(pdf(
        ["Change history", "Changes in this release", "1 Amended wording"],
        ["1 Eligibility", "Customers must qualify."],
    ), dry_run=True)
    assert result["status"] == "quarantined"
    notes = result["extraction"]["qa_notes"]
    assert "history_heading_boundary_uncertain" in notes
    assert "1 Amended wording" in notes


def test_contents_number_stays_reserved_if_policy_heading_is_missing(policy_vault):
    result = capture_pdf(pdf(
        ["Contents", "1 Eligibility ....... 3"],
        ["Change history", "1 Amended wording"],
    ), dry_run=True)
    assert result["status"] == "current"
    toc, history = parse_chapter(result["markdown"])
    assert toc["number"] == "toc"
    assert history["number"] == "change-history"
    assert "1 Amended wording" in history["text"]
