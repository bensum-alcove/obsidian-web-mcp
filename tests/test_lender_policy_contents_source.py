"""PDF capture requires section headings from a contents source."""

import frontmatter
import pytest

from obsidian_vault_mcp import vault
from obsidian_vault_mcp.lender_policy.format import parse_chapter
from tests.test_lender_policy import capture_pdf, pdf, policy_vault


def history_pages(numbers=("1.1", "1.2", "1.3"), heading="Change history"):
    return [
        [heading, "Changes in this release", f"{numbers[0]} Amended wording."],
        [f"{numbers[1]} Clarified exceptions."],
        [f"{numbers[2]} Updated dates."],
        ["4 Eligibility", "Customers must qualify."],
    ]


@pytest.mark.parametrize("pages", [
    history_pages(),
    history_pages(("1", "2", "3")),
    history_pages(heading="Summary of changes"),
    [["1 Eligibility", "Customers must qualify."]],
    [["Contents", "1 Eligibility", "Customers must qualify."]],
], ids=["decimal-history", "whole-number-history", "alternate-history-label", "clean-policy", "bare-label"])
def test_pdf_without_contents_source_is_quarantined(policy_vault, pages):
    result = capture_pdf(pdf(*pages))
    assert result["status"] == "quarantined"
    assert result["created"]
    markdown, _ = vault.read_file(result["path"])
    chapter = frontmatter.loads(markdown)
    assert chapter["status"] == "quarantined"
    assert chapter["extraction"]["contents_source"] == "none"
    assert "no_contents_source" in chapter["extraction"]["qa_notes"]
    assert all(line in chapter.content for page in pages for line in page)


def test_hint_anchors_policy_and_matches_contents_page_hashes(policy_vault):
    pages = history_pages()
    hint = [{"number": "4", "title": "Eligibility"}]
    catalogued = capture_pdf(pdf(["Contents", "4 Eligibility ....... 5"], *pages), dry_run=True)
    hinted = capture_pdf(pdf(*pages), sections_hint=hint)

    assert hinted["status"] == catalogued["status"] == "current"
    assert hinted["extraction"]["contents_source"] == "hint"
    assert catalogued["extraction"]["contents_source"] == "pdf"
    assert hinted["created"]
    markdown, _ = vault.read_file(hinted["path"])
    assert frontmatter.loads(markdown)["extraction"] == hinted["extraction"]
    supporting, eligibility = parse_chapter(markdown)
    assert supporting["number"] in ("change-history", "preamble")
    assert all(line in supporting["text"] for page in pages[:3] for line in page
               if line != supporting["title"])
    assert (eligibility["sid"], eligibility["title"], eligibility["pages"]) == (
        "WBC-03.16-4", "Eligibility", (4, 4),
    )
    assert [section["hash"] for section in (supporting, eligibility)] == [
        section["hash"] for section in parse_chapter(catalogued["markdown"]) if section["number"] != "toc"
    ]


def test_hint_keeps_other_numbered_lines_as_body_text(policy_vault):
    result = capture_pdf(pdf(
        ["Summary of changes", "1 Amended wording.", "2 Clarified exceptions."],
        ["1 Eligibility", "2 supporting documents are required."],
        ["Change history", "Prior terms.", "2 Exceptions", "Customers must qualify."],
    ), sections_hint=[
        {"number": "1", "title": "Eligibility"},
        {"number": "2", "title": "Exceptions"},
    ], dry_run=True)
    assert result["status"] == "current"
    preamble, eligibility, history, exceptions = parse_chapter(result["markdown"])
    assert (preamble["number"], eligibility["number"], history["number"], exceptions["number"]) == (
        "preamble", "1", "change-history", "2",
    )
    assert "1 Amended wording." in preamble["text"]
    assert "2 Clarified exceptions." in preamble["text"]
    assert "2 supporting documents are required." in eligibility["text"]


@pytest.mark.parametrize("headings, misses", [
    ([("1", "Eligibility"), ("3", "Missing"), ("4", "Valuation")], ["3 Missing"]),
    ([("2", "Exceptions"), ("1", "Eligibility")], ["1 Eligibility"]),
], ids=["missing", "out-of-order"])
def test_hint_requires_every_heading_in_body_order(policy_vault, headings, misses):
    result = capture_pdf(
        pdf(["1 Eligibility", "2 Exceptions", "4 Valuation"]),
        sections_hint=[{"number": number, "title": title} for number, title in headings],
        dry_run=True,
    )
    assert result["status"] == "quarantined"
    assert result["extraction"]["contents_source"] == "hint"
    notes = result["extraction"]["qa_notes"]
    assert "sections_hint_mismatch" in notes
    assert all(heading in notes for heading in misses)


@pytest.mark.parametrize("title", ["Eligibility", "Amended wording."], ids=["agrees", "disagrees"])
def test_contents_page_wins_over_hint(policy_vault, title):
    result = capture_pdf(
        pdf(["Contents", "1 Eligibility ....... 2"], ["1 Eligibility", "1 Amended wording."]),
        sections_hint=[{"number": "1", "title": title}],
        dry_run=True,
    )
    assert result["extraction"]["contents_source"] == "pdf"
    assert result["status"] == ("current" if title == "Eligibility" else "quarantined")
    sections = parse_chapter(result["markdown"])
    assert [(section["number"], section["title"]) for section in sections] == [
        ("toc", "Contents"), ("1", "Eligibility"),
    ]
    assert "1 Amended wording." in sections[-1]["text"]
    if title != "Eligibility":
        assert "sections_hint_mismatch" in result["extraction"]["qa_notes"]


def test_plain_contents_page_takes_precedence_without_matching_body_headings(policy_vault):
    result = capture_pdf(
        pdf(["Contents", "1 Eligibility"], ["2 Exceptions", "Customers must qualify."]),
        sections_hint=[{"number": "2", "title": "Exceptions"}],
        dry_run=True,
    )
    assert result["status"] == "quarantined"
    assert result["extraction"]["contents_source"] == "pdf"
    assert "sections_hint_mismatch" in result["extraction"]["qa_notes"]
    contents, = parse_chapter(result["markdown"])
    assert contents["number"] == "toc"
    assert all(line in contents["text"] for line in ["1 Eligibility", "2 Exceptions"])
