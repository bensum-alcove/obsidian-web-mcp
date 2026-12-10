"""Check a bot-authored evidence packet against the vault."""

import ast
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import operator
import re

from . import format, read_data as data
from .edits import NO_EXCEPTIONS

NUMBER = re.compile(r"(?<![\d.])(?:[+-]?)(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?!\d)")
ARITHMETIC = re.compile(r"[0-9.()+*/ \t-]+")
DECIMAL_LITERAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
EXCEPTION_WORDING = re.compile(r"\b(?:by exception|subject to credit approval|our interpretation)\b", re.I)
EXCEPTION_BAN = re.compile(
    r"\b(?:no exceptions|exceptions (?:are not|will not be|cannot be) (?:allowed|accepted|considered))\b", re.I,
)
CREDIT_ROLES = {"credit manager", "credit assessor"}
LENDER_ROLES = CREDIT_ROLES | {"bdm", "bdm manager"}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
AMBER_CAVEAT = "Amber freshness: verify the cited lender policy before relying on it."


def _number_tokens(value: str) -> set[Decimal]:
    text = format.normalise(value)
    return {Decimal(match[0].replace(",", "")) for match in NUMBER.finditer(text)}


def _scenario_numbers(value) -> set[Decimal]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return {token for item in value for token in _scenario_numbers(item)}
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return _number_tokens(str(value))
    return set()


def _formula_fraction(formula: str) -> Fraction:
    if not isinstance(formula, str) or len(formula) > 512:
        raise ValueError("Formula must be arithmetic text")
    expression = format.normalise(formula).replace("×", "*").replace("÷", "/")
    if not ARITHMETIC.fullmatch(expression):
        raise ValueError("Unsupported formula")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Constant):
            literal = ast.get_source_segment(expression, node)
            if literal and DECIMAL_LITERAL.fullmatch(literal):
                return Fraction(Decimal(literal))
        elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("Unsupported formula")

    return evaluate(tree.body)


def _figure_value(value) -> Decimal:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise ValueError("Missing displayed value")
    text = format.normalise(str(value)).removeprefix("$").removesuffix("%")
    if len(text) > 120 or not NUMBER.fullmatch(text):
        raise ValueError("Invalid displayed value")
    return Decimal(text.replace(",", ""))


def _formula_matches(formula, displayed: Decimal) -> bool:
    result = _formula_fraction(formula)
    scale = 10 ** max(0, -displayed.as_tuple().exponent)
    rounded, remainder = divmod(abs(result.numerator) * scale, result.denominator)
    rounded += 2 * remainder >= result.denominator
    return Fraction(rounded if result >= 0 else -rounded, scale) == Fraction(displayed)


def _string(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _refs(value) -> list[str]:
    if value is None:
        return []
    if _string(value):
        return [value]
    if isinstance(value, list) and all(_string(item) for item in value):
        return value
    raise ValueError("References must be text or a list of text values")


def _same_lender(chapter, request: dict) -> bool:
    lender = request.get("lender")
    return lender is None or (_string(lender) and any(
        data.matches(chapter.meta.get(key), lender) for key in ("lender", "lender_code")
    ))


def _citation(root, citation: dict, request: dict, day, historical: bool):
    path = data.reference_path(root, citation.get("file"), layer="Base", folders={"Chapters", "_Archive"})
    chapter = data.read(path, chapter=True)
    if chapter.meta.get("type") != "lender-policy" or chapter.meta.get("layer") != "base":
        raise ValueError("Citation file must be a Base chapter")
    sid = citation.get("sid")
    if not _string(sid) or not (section := chapter.section(sid)):
        raise ValueError("Citation section does not exist in the specified file")

    excerpt = citation.get("excerpt")
    if not _string(excerpt):
        raise ValueError("Citation excerpt is required")
    excerpt = format.normalise(excerpt)
    if not excerpt or len(excerpt.split()) > 60:
        raise ValueError("Citation excerpt must contain at most 60 words")
    brand = request.get("brand", "")
    if not isinstance(brand, str) or (brand and not data.includes_brand(chapter.meta, brand)):
        raise ValueError("Citation chapter does not apply to the requested brand")
    if not any(excerpt in text for text in data.applicable_section_text(section, chapter.meta, brand)):
        raise ValueError("Citation excerpt is not verbatim applicable Base text")
    if not _same_lender(chapter, request) or not data.matches(chapter.meta.get("channel"), request.get("channel", "broker")):
        raise ValueError("Citation chapter does not match the requested lender or channel")

    band, blockers = _chapter_quality(chapter, section, day)
    if not data.chapter_in_force(chapter, day, historical=historical):
        blockers.append("chapter version was not in force")
    return excerpt, band, blockers


def _chapter_quality(chapter, section, day):
    blockers = []
    if chapter.meta.get("status") == "quarantined":
        blockers.append("quarantined chapter")
    if data.table_unverified(section) or not data.hash_matches(section, section["hash"]):
        blockers.append("unverified table or section extraction")
    extraction = chapter.meta.get("extraction")
    if isinstance(extraction, dict) and extraction.get("numeric_check") not in (None, "passed"):
        blockers.append("chapter failed extraction checks")
    band = data.freshness(chapter.meta, day)["band"]
    if band == "red":
        blockers.append("red freshness")
    return band, blockers


def _alcove_note(root, ref: str, request: dict, day):
    path = data.reference_path(root, ref, layer="Alcove", folders=data.NOTE_FOLDERS)
    item = data.read(path)
    meta = item.meta
    anchor = meta.get("base_ref")
    if meta.get("type") != "policy-annotation" or meta.get("layer") != "alcove" or not isinstance(anchor, dict):
        raise ValueError("Alcove reference must be an anchored policy note")
    brand = request.get("brand", "")
    if not isinstance(brand, str) or (brand and not data.includes_brand(meta, brand)):
        raise ValueError("Alcove note does not apply to the requested brand")
    if not _same_lender(item, request) or not data.matches(meta.get("channel"), request.get("channel", "broker")):
        raise ValueError("Alcove note does not match the requested lender or channel")

    lender = path.relative_to(root).parts[0]
    base = data.reference_path(root, anchor.get("file"), layer="Base", folders={"Chapters"}, lender=lender)
    chapter = data.read(base, chapter=True)
    if chapter.meta.get("type") != "lender-policy" or chapter.meta.get("layer") != "base":
        raise ValueError("Alcove note must anchor to a Base chapter")
    section = chapter.section(anchor.get("section"))
    if not section or not data.hash_matches(section, anchor.get("section_hash")):
        raise ValueError("Alcove note anchor hash does not match the current Base section")
    if chapter.meta.get("status") != "current" or not data.chapter_in_force(chapter, day, historical=False):
        raise ValueError("Alcove note must anchor to a current Base chapter")
    if brand and not data.includes_brand(chapter.meta, brand):
        raise ValueError("Alcove note anchor does not apply to the requested brand")
    quote = anchor.get("quote")
    anchor_text = data.applicable_section_text(section, chapter.meta, brand)
    if not _string(quote) or not any(format.normalise(quote) in text for text in anchor_text):
        raise ValueError("Alcove note anchor quote is not verbatim applicable Base text")

    review_by = data.date_value(meta.get("review_by"))
    expires = data.date_value(meta.get("expires"))
    if meta.get("status") != "active":
        raise ValueError(f"Alcove note is not active ({meta.get('status')})")
    if review_by is None or day > review_by or (meta.get("expires") is not None and (not expires or day > expires)):
        raise ValueError("Alcove note review or expiry date has passed or is invalid")
    bans_exceptions = any(NO_EXCEPTIONS.search(text) or EXCEPTION_BAN.search(text) for text in anchor_text)
    band, blockers = _chapter_quality(chapter, section, day)
    return item, bans_exceptions, band, blockers


def _lender_confirmation(confirmation, day, credit_only: bool) -> bool:
    if not isinstance(confirmation, dict):
        return False
    role = confirmation.get("role")
    dated = data.date_value(confirmation.get("date"))
    if not _string(role) or not dated or dated > day or not _string(confirmation.get("lender_person")):
        return False
    try:
        evidence = _refs(confirmation.get("evidence"))
    except ValueError:
        return False
    return bool(evidence and role.strip().casefold() in (CREDIT_ROLES if credit_only else LENDER_ROLES))


def policy_packet_check(packet: dict, root: str | None = None) -> dict:
    checked = deepcopy(packet)
    errors = []
    blockers = []
    amber = False

    def block(reason: str, *, error: bool = False):
        if reason not in blockers:
            blockers.append(reason)
        if error and reason not in errors:
            errors.append(reason)

    def mapping(field):
        value = checked.get(field)
        if isinstance(value, dict):
            return value
        block(f"{field} must be a mapping", error=True)
        return {}

    def entries(field):
        value = checked.get(field, [])
        if isinstance(value, list):
            return value
        block(f"{field} must be a list", error=True)
        return []

    request = mapping("request")
    answer = mapping("answer")
    short = answer.get("short")
    policy_verdict = answer.get("policy_verdict")
    practical_verdict = answer.get("practical_verdict")
    if not all(_string(value) for value in (short, policy_verdict, practical_verdict)):
        block("answer must include both verdicts and short text", error=True)
    scenario = request.get("scenario")
    if not isinstance(scenario, dict):
        block("request.scenario must be a mapping", error=True)
    if entries("conflicts"):
        block("packet contains conflicts")

    numbers = _scenario_numbers(scenario)
    citation_ids = set()
    seen_ids = set()
    note_refs = set()
    valid_notes = {}
    conditions = []
    reliant_refs = set()

    try:
        root_path = data.policy_root(root)
        day = data.today()
        as_at = data.request_date(request.get("as_at"))
    except (ValueError, OSError) as exc:
        block(str(exc), error=True)
        root_path = None

    for i, citation in enumerate(entries("citations"), start=1):
        identifier = citation.get("id") if isinstance(citation, dict) else None
        if not _string(identifier) or identifier in seen_ids:
            block(f"citation {i} requires a unique id", error=True)
            continue
        seen_ids.add(identifier)
        if root_path is None:
            continue
        try:
            excerpt, band, issues = _citation(root_path, citation, request, as_at, as_at < day)
        except (ValueError, OSError) as exc:
            block(f"citation {identifier}: {exc}", error=True)
            continue
        citation_ids.add(identifier)
        numbers.update(_number_tokens(excerpt))
        amber |= band == "amber"
        for issue in issues:
            block(f"citation {identifier}: {issue}")
    if not citation_ids:
        block("at least one verified Base citation is required")

    interpretations = []
    for ref in entries("alcove_refs"):
        if not _string(ref):
            block("Alcove references must be file paths", error=True)
            continue
        if ref in note_refs:
            continue
        note_refs.add(ref)
        if root_path is not None:
            try:
                item, bans_exceptions, band, issues = _alcove_note(root_path, ref, request, day)
                valid_notes[ref] = (item, bans_exceptions)
                if item.meta.get("authority") == "A3":
                    interpretations.append(f"Alcove interpretation (A3): {item.path}")
                for issue in issues:
                    block(f"Alcove reference {ref} anchor: {issue}")
                amber |= band == "amber"
            except (ValueError, OSError) as exc:
                block(f"Alcove reference {ref}: {exc}", error=True)

    for i, check in enumerate(entries("checks"), start=1):
        if not isinstance(check, dict):
            block(f"check {i} must be a mapping", error=True)
            continue
        statuses = [check[key] for key in ("status", "result") if key in check]
        if not statuses or not all(_string(status) and status.lower().replace("_", " ").replace("-", " ")
                                   in {"met", "not applicable"} for status in statuses):
            block(f"check {i} is neither met nor not applicable")
        condition = check.get("condition")
        if _string(condition):
            conditions.append((f"check {i} condition", condition))
        else:
            block(f"check {i} requires condition text", error=True)
        try:
            refs = {ref for key in ("cite", "citations", "alcove_ref", "alcove_refs") for ref in _refs(check.get(key))}
            reliant_refs.update(refs & note_refs)
            reliant_refs.update(_refs(check.get("alcove_ref")))
            reliant_refs.update(_refs(check.get("alcove_refs")))
            if refs - citation_ids - note_refs:
                block(f"check {i} includes an unresolved reference", error=True)
        except ValueError as exc:
            block(f"check {i}: {exc}", error=True)

    for i, figure in enumerate(entries("derived_figures"), start=1):
        try:
            if not isinstance(figure, dict) or not _string(figure.get("label")):
                raise ValueError("Figure requires a label")
            value = _figure_value(figure.get("value"))
            citations = _refs(figure.get("cite"))
            if not citations or any(ref not in citation_ids for ref in citations):
                raise ValueError("Figure requires verified Base citations")
            if not _formula_matches(figure.get("formula"), value):
                raise ValueError("Formula does not match the displayed value")
            numbers.add(value)
        except (ValueError, ArithmeticError, SyntaxError, RecursionError) as exc:
            block(f"derived figure {i}: {exc}", error=True)

    if _string(short):
        conditions.append(("answer.short", short))
    for field, condition in conditions:
        if invented := _number_tokens(condition) - numbers:
            block(f"{field} contains unsupported numbers: {', '.join(map(str, sorted(invented)))}", error=True)

    split_verdicts = _string(policy_verdict) and _string(practical_verdict) and (
        policy_verdict.strip().casefold() != practical_verdict.strip().casefold()
    )
    if split_verdicts and not reliant_refs:
        reliant_refs.update(note_refs)
    exception_reliant = bool(reliant_refs or split_verdicts)
    if exception_reliant:
        if not _string(short) or not EXCEPTION_WORDING.search(format.normalise(short)):
            block("exception-reliant answer is missing exception wording")
        if not reliant_refs or not reliant_refs.issubset(valid_notes):
            block("exception-reliant answer requires valid Alcove evidence")
        credit_only = False
        for ref in sorted(reliant_refs & valid_notes.keys()):
            item, clause_bans_exceptions = valid_notes[ref]
            meta = item.meta
            credit_only |= clause_bans_exceptions
            if meta.get("authority") != "A1" and not (
                meta.get("approved_by_alcove") == "Ben" and data.recent_precedent(item, day)
            ):
                block(f"Alcove reference {ref} requires A1 or a Ben-approved A2 precedent")
        if not _lender_confirmation(checked.get("deal_confirmation"), data.today(), credit_only):
            block("deal-specific credit confirmation is required" if credit_only
                  else "deal-specific lender confirmation is required")

    caveats = entries("caveats")
    additions = ([AMBER_CAVEAT] if amber else []) + interpretations
    if additions:
        checked["caveats"] = [*caveats, *(caveat for caveat in dict.fromkeys(additions) if caveat not in caveats)]
    checked.update(
        advice_ready=not blockers,
        advice_ready_blockers=blockers,
        exception_reliant=exception_reliant,
        requires_deal_confirmation=exception_reliant,
    )
    return {"packet": checked, "errors": errors, "blockers": blockers}
