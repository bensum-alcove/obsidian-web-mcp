"""Synthetic policy evidence for lookup and packet verification."""

from datetime import date, timedelta
import json
import os
from pathlib import Path

import pytest
import yaml

from obsidian_vault_mcp import config
from obsidian_vault_mcp.lender_policy import format, read_data
from obsidian_vault_mcp.lender_policy.lookup import policy_lookup
from obsidian_vault_mcp.tools import query

ROOT = "_scratch/canary/lpr-test"
LENDER = "Example Bank"
CODE = "EXB"
TODAY = date(2026, 12, 10)
SID = "EXB-1-1.1"
QUOTE = "Loan balances must be below $500,000 and LVR must be at most 80%."
BAN = "No exceptions are permitted for this method."


def day(offset):
    return (TODAY + timedelta(days=offset)).isoformat()


def section(number="1.1", title="Income", text=QUOTE, **extra):
    return {"number": number, "title": title, "text": text, "pages": (2, 3), **extra}


@pytest.fixture
def policy_vault(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VAULT_PATH", tmp_path)
    monkeypatch.setattr(read_data, "today", lambda: TODAY)
    (tmp_path / ROOT / LENDER).mkdir(parents=True)
    return tmp_path


def write(vault, tail, content, *, root=ROOT):
    path = f"{root}/{tail}"
    target = vault / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return path


def document(meta, body="\nContent\n"):
    return "---\n" + yaml.safe_dump(meta, sort_keys=False, allow_unicode=True) + "---\n" + body


def chapter(vault, *, name="current", folder="Chapters", sections=None, **updates):
    meta = {
        "type": "lender-policy", "layer": "base", "lender": LENDER, "lender_code": CODE,
        "policy_id": "1", "title": "Lending rules", "brands": ["Example Bank", "Other Brand"],
        "channel": "broker", "status": "current", "effective_from": day(-90), "effective_to": None,
        "captured_date": day(-7), "last_verified": None, "version_label": name,
        **updates,
    }
    return write(vault, f"{LENDER}/Base/{folder}/{name}.md", format.render_chapter(meta, sections or [section()]))


def note(vault, path, *, filename="EXB-1-1.1-EXC-test", folder="Exceptions", **updates):
    base = format.find_section((vault / path).read_text(), SID)
    meta = {
        "type": "policy-annotation", "layer": "alcove", "authority": "A1",
        "kind": "exception-pathway", "lender": LENDER, "lender_code": CODE,
        "brands": ["Example Bank"], "channel": "broker", "status": "active",
        "review_by": day(30), "created": day(-3), "expires": None,
        "base_ref": {"file": f"[[{path.removesuffix('.md')}]]", "section": SID,
                     "section_hash": base["hash"], "quote": QUOTE, "base_version": Path(path).stem},
        **updates,
    }
    body = "# Note\n\n> ALCOVE NOTE — NOT LENDER POLICY.\n\nAlcove explanation.\n\n## History\n- original\n"
    return write(vault, f"{LENDER}/Alcove/{folder}/{filename}.md", document(meta, body))


def notice(vault, name, **updates):
    return write(vault, f"{LENDER}/Base/Notices/{name}.md", document({
        "type": "policy-notice", "layer": "base", "status": "active", "lender_code": CODE,
        "brands": ["Example Bank"], "effective_from": day(-1), "effective_to": None,
        "affects": [SID], **updates,
    }))


def lookup(**changes):
    return policy_lookup(**{
        "lender": CODE, "brand": LENDER, "topic": "income", "question": "lending rules",
        "root": ROOT, **changes,
    })


def test_topic_expansion_and_brand_flags(policy_vault):
    path = chapter(policy_vault, sections=[
        section("1", "Applications", "Parent rules."),
        section(text=f"{QUOTE}\nRefer to Documents.\n<!-- brand-only: EXB -->\nExample Bank only: 75%."),
        section("1.2", "Exceptions", "Check exceptions."),
        section("2", "Documents", "Refer to Further instructions."),
        section("3", "Further instructions", "One hop only."),
        section("4", "Exclusive", "Whole section for Example Bank only.", heading_brands=[CODE]),
    ])
    excluded = chapter(policy_vault, name="brand", policy_id="2", brands=["Third Brand"])
    write(policy_vault, "Topics/_topic-map.md", document({"topics": ["income"]},
          f"\n| Topic | Lender code | Section IDs | Note |\n| income | {CODE} | `{SID}` | note |\n"))
    result = lookup(brand="Other Brand")
    sections = {item["sid"]: item for item in result["sections"]}
    assert set(sections) == {"EXB-1-1", "EXB-1-1.1", "EXB-1-1.2", "EXB-1-2"}
    assert sections["EXB-1-1"]["selected_by"] == [f"parent of {SID}"]
    assert sections["EXB-1-1.2"]["selected_by"] == [f"exception sibling of {SID}"]
    assert sections["EXB-1-2"]["selected_by"] == [f"referenced by {SID}"]
    assert sections[SID]["brand_only"][0]["excluded_for_brand"] is True
    assert "75%" not in sections[SID]["text"]
    assert sections[SID]["file"] == path
    assert result["retrieval_trace"]["excluded_chapters"] == [{"file": excluded, "reason": "brand"}]

    explicit = lookup(sids=[SID], max_sections=1)
    assert explicit["retrieval_trace"]["selection"] == "explicit sid"
    assert len(explicit["sections"]) == 2
    assert explicit["sections"][0]["brand_only"][0]["excluded_for_brand"] is False
    assert "75%" in explicit["sections"][0]["text"]
    heading = lookup(sids=["EXB-1-4"], brand="Other Brand")["sections"][0]
    assert heading["brand_only"][0]["excluded_for_brand"] is True
    assert heading["text"] == ""


def test_search_scopes_hits_and_maps_actual_line(policy_vault):
    picked = chapter(policy_vault, sections=[
        section("1", "Intro", "Unrelated text."), section(text="The peculiarquokka requirement applies here."),
    ])
    chapter(policy_vault, name="other-brand", policy_id="2", brands=["Third Brand"],
            sections=[section(text="peculiarquokka\n" * 400)])
    write(policy_vault, "unrelated.md", "peculiarquokka\n" * 400)
    result = lookup(question="peculiarquokka", max_sections=1)
    assert result["retrieval_trace"]["selection"] == "hybrid search"
    assert result["sections"][0]["sid"] == SID
    assert all(item["file"] == picked for item in result["sections"])


def test_scoped_keyword_order_is_stable_across_candidate_sizes(policy_vault, monkeypatch):
    paths = [
        chapter(policy_vault, name=f"candidate-{i:02}", policy_id=str(i), sections=[
            section(text="Other text.\n" * (500 * (i % 4)) + "peculiarquokka."),
        ])
        for i in range(10)
    ]
    monkeypatch.setattr(query, "_semantic_leg", lambda *args, **kwargs: [])
    result = query.scoped_hybrid_hits("peculiarquokka", tuple(reversed(paths)), 10)
    assert [hit["path"] for hit in result] == paths


def test_archive_boundary_and_notice_dates(policy_vault):
    archived = chapter(policy_vault, name="past", folder="_Archive", status="superseded", effective_to=day(-2))
    current = chapter(policy_vault, effective_from=day(-2))
    effective = notice(policy_vault, "effective", effective_from=day(-5), effective_to=day(1))
    notice(policy_vault, "future", effective_from=day(1))
    notice(policy_vault, "ended", effective_to=day(0))
    notice(policy_vault, "pending", status="pending")
    notice(policy_vault, "other-sid", affects=["EXB-99-2"])
    result = lookup(as_at=day(-3), sids=[SID])
    assert [item["file"] for item in result["sections"]] == [archived]
    assert [item["file"] for item in lookup(as_at=day(-2), sids=[SID])["sections"]] == [current]
    assert [item["file"] for item in lookup(sids=[SID])["notices"]] == [effective]


def test_undated_current_chapter_is_usable_today_but_cannot_establish_historical_version(policy_vault):
    path = chapter(policy_vault, effective_from=None)
    assert lookup(sids=[SID])["sections"][0]["file"] == path
    assert check(packet(path))["packet"]["advice_ready"] is True
    assert lookup(as_at=day(-1), sids=[SID])["sections"] == []


def test_separate_notes_and_precedent_counts(policy_vault):
    base = chapter(policy_vault)
    statuses = {"active", "draft", "needs-revalidation", "contradicted", "absorbed", "orphaned",
                "withdrawn", "expired", "rejected"}
    for status in statuses:
        note(policy_vault, base, filename=status, status=status)
    note(policy_vault, base, filename="wrong-brand", brands=["Third Brand"])
    for index, (outcome, offset) in enumerate([
        ("approved-with-exception", -7), ("declined", -10), ("approved-by-credit-override", -370),
        ("declined", 2),
    ]):
        note(policy_vault, base, filename=f"EXB-OUT-{day(offset)}-deal-{index}", folder="Outcomes",
             authority="A2", deal_outcome=outcome)
    result = lookup(sids=[SID])
    notes = result["alcove_layer"]
    states = {item["metadata"]["status"]: item for item in notes}
    assert set(states) == statuses - {"withdrawn", "expired", "rejected"}
    assert {status for status, item in states.items() if item["flagged"]} == {
        "needs-revalidation", "contradicted", "orphaned",
    }
    assert all(item["label"] == "ALCOVE NOTE — NOT LENDER POLICY" for item in notes)
    assert "Alcove explanation" not in result["sections"][0]["text"]
    assert result["precedent_counts"][SID] == {"approved": 1, "declined": 1}
    assert lookup(sids=[SID], include_alcove=False)["alcove_layer"] == []


@pytest.mark.parametrize(("age", "band"), [(7, "green"), (8, "amber"), (30, "amber"), (31, "red")])
def test_freshness_band_and_truncation(policy_vault, age, band):
    path = chapter(policy_vault, last_verified=day(-age), sections=[section(text=QUOTE + "x" * 9000)])
    result = lookup(sids=[SID])
    assert result["freshness"][path] == {"band": band, "days": age, "verified_on": day(-age)}
    assert len(result["sections"][0]["text"]) == 8000
    assert result["sections"][0]["truncated"] is True


def test_root_and_unknown_lender_errors(policy_vault):
    for root in ("Elsewhere", "_scratch/canary-evil/test", "_scratch/canary/../private", "_scratch/canary"):
        assert "error" in lookup(root=root)
    target = policy_vault / "Elsewhere"
    target.mkdir()
    (policy_vault / "_scratch/canary/alias").symlink_to(target, target_is_directory=True)
    assert "error" in lookup(root="_scratch/canary/alias")
    assert lookup(lender="Missing")["error"] == "Unknown lender Missing"
    assert lookup(lender=LENDER)["error"] == f"Lender {LENDER} has no Base chapters"


def test_policy_search_is_unaged_but_neighbour_keeps_decay(policy_vault, monkeypatch):
    paths = [write(policy_vault, "policy.md", "# Policy\nneedle", root=config.LENDER_POLICY_ROOT),
             write(policy_vault, "other.md", "# Other\nneedle", root=config.LENDER_POLICY_ROOT + " Archive")]
    for path in paths:
        old = TODAY.toordinal()  # Any old Unix timestamp is sufficient here.
        os.utime(policy_vault / path, (old, old))
    monkeypatch.setattr(query, "_keyword_leg", lambda *_: [(path, 2) for path in paths])
    monkeypatch.setattr(query, "_semantic_leg", lambda *_: [])
    monkeypatch.setattr(config, "VAULT_QUERY_ENTITY_EXPANSION", False)
    aged = {hit["path"]: hit for hit in json.loads(query.vault_query("needle"))["results"]}
    plain = {hit["path"]: hit for hit in json.loads(query.vault_query("needle", decay=False))["results"]}
    assert aged[paths[0]]["score"] == plain[paths[0]]["score"]
    assert aged[paths[0]]["stale"] is False
    assert aged[paths[1]]["score"] < plain[paths[1]]["score"]
    assert aged[paths[1]]["stale"] is True
    warnings = json.loads(query.vault_answer_context("needle"))["warnings"]
    assert any(item["path"] == paths[1] and item["reason"] == "stale" for item in warnings)
    assert all(item["path"] != paths[0] for item in warnings)


def packet(path, **changes):
    return {
        "request": {"lender": CODE, "brand": LENDER, "scenario": {"loan": 321000, "terms": [{"years": 30}]}},
        "answer": {"policy_verdict": "eligible", "practical_verdict": "eligible",
                   "short": "LVR is at most 80% and the loan request is $321,000."},
        "checks": [{"condition": "Below $500,000 for a 30-year term", "status": "met", "cite": ["base"]}],
        "citations": [{"id": "base", "file": path, "sid": SID, "excerpt": QUOTE}],
        "alcove_refs": [], "derived_figures": [], "conflicts": [], "caveats": [],
        **changes,
    }


def check(value):
    from obsidian_vault_mcp.lender_policy.packet import policy_packet_check

    return policy_packet_check(value, ROOT)


def exception_packet(path, ref):
    result = packet(path, alcove_refs=[ref], deal_confirmation={
        "lender_person": "Example Person", "role": "BDM", "date": day(-1), "evidence": "deal evidence",
    })
    result["checks"][0]["cite"].append(ref)
    result["answer"].update(practical_verdict="eligible by exception", short="Eligible by exception at 80%.")
    return result


def test_clean_packet_and_safe_arithmetic(policy_vault):
    path = chapter(policy_vault, captured_date=day(-8))
    value = packet(path, advice_ready=False, advice_ready_blockers=["Injected"],
                   exception_reliant=True, requires_deal_confirmation=True,
                   derived_figures=[{"label": "test", "value": "26.67", "formula": "(80 − 0) × 1 / 3", "cite": "base"}])
    value["answer"]["short"] += " The figure is 26.67."
    result = check(value)
    assert result["errors"] == result["blockers"] == []
    assert result["packet"]["advice_ready"] is True
    assert result["packet"]["advice_ready_blockers"] == []
    assert result["packet"]["exception_reliant"] is False
    assert result["packet"]["requires_deal_confirmation"] is False
    assert "Amber freshness" in result["packet"]["caveats"][0]
    assert value["advice_ready"] is False


@pytest.mark.parametrize(("case", "reason"), [
    ("paraphrase", "not verbatim"),
    ("long", "at most 60 words"),
    ("number", "unsupported numbers"),
    ("check-number", "unsupported numbers"),
    ("formula", "does not match"),
    ("formula-call", "Unsupported formula"),
    ("formula-power", "Unsupported formula"),
    ("red", "red freshness"),
    ("quarantined", "quarantined chapter"),
    ("table", "unverified table"),
    ("conflict", "contains conflicts"),
    ("check", "neither met nor not applicable"),
])
def test_independent_base_blockers(policy_vault, case, reason):
    updates = {}
    excerpt = QUOTE
    if case == "long":
        excerpt += " " + "word " * 65
        updates["sections"] = [section(text=excerpt)]
    elif case == "red":
        updates["last_verified"] = day(-31)
    elif case == "quarantined":
        updates["status"] = "quarantined"
    elif case == "table":
        updates["sections"] = [section(text=QUOTE + "\n<!-- table-unverified: columns -->\n```text\nrow\n```")]
    value = packet(chapter(policy_vault, **updates), advice_ready=True, advice_ready_blockers=[])
    value["citations"][0]["excerpt"] = QUOTE if case != "long" else excerpt
    if case == "paraphrase":
        value["citations"][0]["excerpt"] = "LVR cannot be above 80%."
    if case == "number":
        value["answer"]["short"] += " Invented amount: 1700."
    if case == "check-number":
        value["checks"][0]["condition"] += " after 17 years"
    if case.startswith("formula"):
        formula = {"formula": "80 / 2", "formula-call": "round(80)", "formula-power": "8**2"}[case]
        value["derived_figures"] = [{"label": "figure", "value": "80", "formula": formula, "cite": "base"}]
    if case == "conflict":
        value["conflicts"] = ["Unresolved policy notice"]
    if case == "check":
        value["checks"][0]["status"] = "unknown"
    result = check(value)
    assert any(reason in item for item in result["blockers"])
    assert result["packet"]["advice_ready"] is False
    assert result["packet"]["advice_ready_blockers"] == result["blockers"]


def test_packet_rejects_quote_from_brand_only_line_and_outside_root(policy_vault):
    private = "Example Bank can extend this only up to 75%."
    path = chapter(policy_vault, sections=[section(text=f"{QUOTE}\n<!-- brand-only: EXB -->\n{private}")])
    value = packet(path)
    value["request"]["brand"] = "Other Brand"
    value["citations"][0]["excerpt"] = private
    assert any("not verbatim applicable" in blocker for blocker in check(value)["blockers"])
    value["citations"][0]["file"] = "Rules/secret.md"
    assert any("outside the permitted" in blocker for blocker in check(value)["blockers"])


@pytest.mark.parametrize(("case", "reason"), [
    ("expired", "not active"),
    ("review-by", "review or expiry"),
    ("hash", "anchor hash"),
    ("a4", "requires A1 or a Ben-approved A2"),
    ("a2-unsigned", "requires A1 or a Ben-approved A2"),
    ("wording", "missing exception wording"),
    ("confirmation", "lender confirmation is required"),
    ("credit", "credit confirmation is required"),
])
def test_independent_exception_blockers(policy_vault, case, reason):
    text = f"{QUOTE}\n{BAN}" if case == "credit" else QUOTE
    path = chapter(policy_vault, sections=[section(text=text)])
    updates = {"expired": {"status": "expired"}, "review-by": {"review_by": day(-1)},
               "a4": {"authority": "A4"}, "a2-unsigned": {"authority": "A2"}}.get(case, {})
    if case == "hash":
        updates["base_ref"] = {"file": path, "section": SID, "quote": QUOTE, "section_hash": "sha256:" + "0" * 64}
    ref = note(policy_vault, path, **updates)
    value = exception_packet(path, ref)
    if case == "wording":
        value["answer"]["short"] = "Eligible at 80%."
    if case == "confirmation":
        value.pop("deal_confirmation")
    result = check(value)
    assert any(reason in item for item in result["blockers"])
    assert result["packet"]["advice_ready"] is False
    assert result["packet"]["exception_reliant"] is True
    assert result["packet"]["requires_deal_confirmation"] is True


def test_credit_confirmation_approved_precedent_and_a3_context(policy_vault):
    path = chapter(policy_vault, sections=[section(text=f"{QUOTE}\n{BAN}")])
    ref = note(policy_vault, path, folder="Outcomes", filename=f"EXB-OUT-{day(-2)}-signed",
               authority="A2", approved_by_alcove="Ben", approved_date=day(-1))
    value = exception_packet(path, ref)
    value["deal_confirmation"]["role"] = "Credit Assessor"
    assert check(value)["packet"]["advice_ready"] is True
    ref = note(policy_vault, path, filename="a3", authority="A3")
    result = check(packet(path, alcove_refs=[ref]))
    assert result["packet"]["advice_ready"] is True
    assert result["packet"]["exception_reliant"] is False
    assert result["packet"]["caveats"] == [f"Alcove interpretation (A3): {ref}"]


def test_semantic_fallback_scopes_candidates_before_vector_ranking(policy_vault, monkeypatch):
    from obsidian_vault_mcp.tools import semantic_search as semantic

    class Model:
        def embed(self, _questions):
            yield [1.0, 0.0] + [0.0] * 382

    eligible = chapter(policy_vault, sections=[
        section("1", "Other", "Something else."),
        section(text="Evidence for a paraphrased query."),
    ])
    unrelated = chapter(policy_vault, name="other-brand", policy_id="2", brands=["Third Brand"])
    monkeypatch.setattr(config, "VAULT_SERVICE_STATE_DIR", str(policy_vault / "scratch-state"))
    monkeypatch.setattr(config, "VAULT_SEMANTIC_FETCH_MIN", 1)
    monkeypatch.setattr(semantic, "_index_ready", True)
    monkeypatch.setattr(semantic, "_get_model", Model)
    db = semantic._open_db()
    try:
        semantic._ensure_schema(db)
        rows = [
            (unrelated, QUOTE, [1.0, 0.0] + [0.0] * 382),
            (eligible, "Evidence for a paraphrased query.", [0.0, 1.0] + [0.0] * 382),
        ]
        for index, (path, contents, vector) in enumerate(rows, start=1):
            db.execute("INSERT INTO chunks VALUES (?, ?, 0, '', 0, null, ?)", (index, path, contents))
            db.execute("INSERT INTO vec_chunks VALUES (?, ?)", (index, semantic._serialize(vector)))
        db.commit()
        assert [row[0] for row in query._semantic_leg("unmatched", 1, candidate_paths=(eligible,))] == [eligible]
        result = lookup(question="zzznokeyword", max_sections=1)
        assert result["sections"][0]["file"] == eligible
        assert result["sections"][0]["sid"] == SID
    finally:
        db.close()
