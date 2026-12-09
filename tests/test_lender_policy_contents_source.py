"""PDF capture uses matching headings or page citations."""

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
def test_pdf_without_contents_source_uses_page_citations(policy_vault, pages):
    result = capture_pdf(pdf(*pages))
    assert result["status"] == "current"
    assert result["created"]
    markdown, _ = vault.read_file(result["path"])
    chapter = frontmatter.loads(markdown)
    assert chapter["status"] == "current"
    assert chapter["extraction"]["contents_source"] == "page"
    assert "no_contents_source" in chapter["extraction"]["qa_notes"]
    assert all(line in chapter.content for page in pages for line in page)


def test_hint_anchors_policy_and_preserves_contents_page(policy_vault):
    pages = history_pages()
    hint = [{"number": "4", "title": "Eligibility"}]
    printed = ["Contents", "4 Eligibility ....... 5"]
    result = capture_pdf(pdf(printed, *pages), sections_hint=hint)

    assert result["status"] == "current"
    assert result["extraction"]["contents_source"] == "hint"
    assert result["created"]
    markdown, _ = vault.read_file(result["path"])
    assert frontmatter.loads(markdown)["extraction"] == result["extraction"]
    preamble, eligibility = parse_chapter(markdown)
    assert preamble["number"] == "preamble"
    assert all(line in preamble["text"] for page in [printed, *pages[:3]] for line in page)
    assert (eligibility["sid"], eligibility["title"], eligibility["pages"]) == (
        "WBC-03.16-4", "Eligibility", (5, 5),
    )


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
    preamble, eligibility, exceptions = parse_chapter(result["markdown"])
    assert [part["number"] for part in (preamble, eligibility, exceptions)] == ["preamble", "1", "2"]
    assert "Change history\nPrior terms." in eligibility["text"]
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
    assert result["status"] == "current"
    assert result["extraction"]["contents_source"] == "page"
    notes = result["extraction"]["qa_notes"]
    assert "sections_hint_mismatch" in notes
    assert all(heading in notes for heading in misses)


def test_printed_contents_with_page_reference_cannot_supply_missing_heading(policy_vault):
    printed = ["Contents", "1 Eligibility ....... 2"]
    result = capture_pdf(
        pdf(printed, ["Customers must qualify."]),
        sections_hint=[{"number": "1", "title": "Eligibility"}],
        dry_run=True,
    )
    assert result["status"] == "current"
    assert "sections_hint_mismatch" in result["extraction"]["qa_notes"]
    first, second = parse_chapter(result["markdown"])
    assert (first["number"], second["number"]) == ("p1", "p2")
    assert all(line in first["text"] for line in printed)


def test_repeated_heading_is_ambiguous_without_a_unique_match(policy_vault):
    result = capture_pdf(
        pdf(["Contents", "1 Eligibility"], ["1 Eligibility", "Terms apply."]),
        sections_hint=[{"number": "1", "title": "Eligibility"}],
        dry_run=True,
    )
    assert result["status"] == "current"
    assert "Ambiguous heading in body: 1 Eligibility" in result["extraction"]["qa_notes"]
    sections = parse_chapter(result["markdown"])
    assert [section["number"] for section in sections] == ["p1", "p2"]
    assert all("1 Eligibility" in section["text"] for section in sections)


@pytest.mark.parametrize("body", [True, False])
def test_internal_navigation_keeps_heading_text_in_preamble(policy_vault, body):
    pages = [["Contents", "1 Eligibility"], ["1 Eligibility"] if body else ["Terms apply."]]
    source = pdf(*pages, first_page_links=(
        "/Annots [<< /Subtype /Link /Rect [39 725 110 742] /Dest [8 0 R /Fit] >>]"
    ))
    result = capture_pdf(source, sections_hint=[{"number": "1", "title": "Eligibility"}], dry_run=True)
    preamble, *sections = parse_chapter(result["markdown"])
    assert "1 Eligibility" in preamble["text"]
    if body:
        assert preamble["number"] == "preamble"
        assert result["status"] == "current"
        assert [section["number"] for section in sections] == ["1"]
    else:
        assert result["status"] == "current"
        assert "sections_hint_mismatch" in result["extraction"]["qa_notes"]
        assert preamble["number"] == "p1"
        assert [section["number"] for section in sections] == ["p2"]


def test_wrapped_heading_preserves_words_and_order(policy_vault):
    result = capture_pdf(
        pdf(["1 Eligibility and", "rules for applicants", "Terms apply."]),
        sections_hint=[{"number": "1", "title": "Eligibility and rules for applicants"}],
        dry_run=True,
    )
    assert result["status"] == "current"
    section, = parse_chapter(result["markdown"])
    assert section["title"] == "Eligibility and rules for applicants"
    assert section["text"].endswith("Terms apply.")


def test_unlabelled_and_punctuated_headings_keep_their_printed_text(policy_vault):
    result = capture_pdf(
        pdf(["Key rules", "1. Eligibility", "Terms apply."]),
        sections_hint=[{"number": "", "title": "Key rules"}, {"number": "1.", "title": "Eligibility"}],
        dry_run=True,
    )
    assert result["status"] == "current"
    rules, eligibility = parse_chapter(result["markdown"])
    assert (rules["number"], rules["title"]) == ("heading-key-rules", "Key rules")
    assert (eligibility["number"], eligibility["title"], eligibility["level"]) == ("1.", "Eligibility", 2)


def test_contents_steps_without_hint_keep_all_text_on_the_page(policy_vault):
    lines = ["Contents", "1 Mix", "2 Wait"]
    result = capture_pdf(pdf(lines), dry_run=True)
    assert result["status"] == "current"
    assert "no_contents_source" in result["extraction"]["qa_notes"]
    preamble, = parse_chapter(result["markdown"])
    assert preamble["number"] == "p1"
    assert all(line in preamble["text"] for line in lines)


def test_hint_is_the_only_section_source_with_printed_contents(policy_vault):
    printed = ["Contents", "1 Eligibility ....... 2", "2 Exceptions ....... 2"]
    result = capture_pdf(
        pdf(printed, ["1 Eligibility", "2 Exceptions", "Terms apply."]),
        sections_hint=[{"number": "2", "title": "Exceptions"}],
        dry_run=True,
    )
    assert result["status"] == "current"
    assert result["extraction"]["contents_source"] == "hint"
    preamble, exceptions = parse_chapter(result["markdown"])
    assert [preamble["number"], exceptions["number"]] == ["preamble", "2"]
    assert all(line in preamble["text"] for line in [*printed, "1 Eligibility"])


@pytest.mark.parametrize("title,section_kind", [("Eligibility   rules", "hint"), ("Eligibility rules 2 terms", "page")])
def test_heading_match_normalises_only_whitespace(policy_vault, title, section_kind):
    result = capture_pdf(
        pdf(["1 Eligibility rules ² terms" if section_kind == "page" else "1 Eligibility rules"]),
        sections_hint=[{"number": "1", "title": title}],
        dry_run=True,
    )
    assert result["status"] == "current"
    assert result["extraction"]["contents_source"] == section_kind
    if section_kind == "page":
        assert "sections_hint_mismatch" in result["extraction"]["qa_notes"]


def test_duplicate_hint_reports_mismatch(policy_vault):
    hint = {"number": "1", "title": "Eligibility"}
    result = capture_pdf(pdf(["1 Eligibility", "Eligibility applies."]), sections_hint=[hint, hint], dry_run=True)
    assert result["status"] == "current"
    assert "sections_hint_mismatch" in result["extraction"]["qa_notes"]
