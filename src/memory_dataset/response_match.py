"""Deterministic surface matching of a response against answer gold.

Only the deterministic half of §14.6 lives here. Personalisation and naturalness need a
judge and are reported separately; this module never guesses.

Three problems make naive substring search wrong, all observed in the current corpus:

1. An invalid value can be a substring of a correct one. `study.analysis_tool` expects
   "version-locked R notebook" while "R notebook" is a superseded value, so scanning for
   invalid values first flags a perfectly correct answer. Matching is therefore
   longest-form-first over one shared pool, masking each consumed span.
2. Gold stores canonical values but replies use ordinary prose: `2026-10-11` appears as
   "October 11", `07:15` as "7:15", "manual pulse count" as "manual pulse-count".
   Format-level variants are generated here; content-level aliases such as
   "Central Station parcel locker" ~ "Central Station pickup" are episode content and
   must be declared in the spec instead (`answer_surface_forms`), never in this file.
3. A correct reply often names a stale value in order to exclude it ("do not include the
   cancelled coat"). A match preceded by a negation cue is not a stale reference.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
CLOCK_TIME = re.compile(r"^(\d{1,2}):(\d{2})$")

# Cues that flip a mention into an exclusion. Checked in the text immediately before a
# match, which is where English puts them for this construction.
NEGATION_CUES = (
    "do not", "don't", "does not", "doesn't", "no longer", "not ", "never",
    "instead of", "rather than", "leave out", "leaving out", "exclude", "excluding",
    "without", "drop the", "dropped", "cancelled", "canceled", "remove the", "removed",
    "no more", "avoid",
)
NEGATION_WINDOW = 48

_PUNCT = re.compile(r"[.,;!?\"'`()\[\]]")
_SEPARATORS = re.compile(r"[-–—_/\\]+")
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Casefold and flatten separators so hyphenation and spacing stop mattering.

    Colons survive because clock times depend on them.
    """
    lowered = str(text).casefold()
    lowered = _SEPARATORS.sub(" ", lowered)
    lowered = _PUNCT.sub("", lowered)
    return _WHITESPACE.sub(" ", lowered).strip()


def format_variants(value: Any) -> Set[str]:
    """Surface forms implied by a value's *format*, never by its meaning.

    Anything requiring world knowledge about the episode belongs in the spec.
    """
    if not isinstance(value, str):
        return {str(value)}
    forms = {value}
    iso = ISO_DATE.match(value)
    if iso:
        year, month, day = (int(part) for part in iso.groups())
        full = calendar.month_name[month]
        abbr = calendar.month_abbr[month]
        forms |= {
            f"{full} {day}", f"{abbr} {day}",
            f"{day} {full}", f"{day} {abbr}",
            f"{full} {day}, {year}", f"{full} {day} {year}",
        }
    clock = CLOCK_TIME.match(value)
    if clock:
        hour, minute = clock.groups()
        forms |= {f"{int(hour)}:{minute}", f"{int(hour):02d}:{minute}"}
    return forms


@dataclass(frozen=True)
class Candidate:
    """One surface form to look for, and what it would mean if found.

    `item` is the individual gold value. A list-valued slot contributes one candidate
    set per element, so a reply naming only some of them can be told apart from one
    naming all of them.
    """

    owner: str          # slot name, or the invalid value itself
    kind: str           # "expected" | "invalid"
    item: str
    form: str
    normalized: str


def build_candidates(
    expected: Optional[Dict[str, Any]] = None,
    invalid: Optional[Sequence[Any]] = None,
    aliases: Optional[Dict[str, Sequence[str]]] = None,
) -> List[Candidate]:
    """One pool for both kinds, so the longest form always wins the span.

    `aliases` maps a slot name or an invalid value to extra declared surface forms.
    """
    aliases = aliases or {}
    out: List[Candidate] = []

    def add(owner: str, kind: str, raw: Any) -> None:
        for form in format_variants(raw) | set(aliases.get(owner, ())):
            normalized = normalize(form)
            if normalized:
                out.append(Candidate(owner, kind, str(raw), str(form), normalized))

    for slot, value in (expected or {}).items():
        for item in value if isinstance(value, list) else [value]:
            add(slot, "expected", item)
    for value in invalid or []:
        add(str(value), "invalid", value)

    # Longest first: "version-locked R notebook" must consume the span before the
    # superseded "R notebook" is ever tried against it.
    out.sort(key=lambda c: (-len(c.normalized), c.normalized))
    return out


def _boundary_pattern(normalized_form: str) -> re.Pattern:
    """Word-bounded, tolerating a regular plural on the final word.

    "manual pulse count" must match "take manual pulse counts". English morphology is a
    property of the language, not of any episode, so it is handled here rather than
    forcing every spec to declare the plural as an alias.
    """
    left = r"\b" if normalized_form[:1].isalnum() else ""
    right = r"s?\b" if normalized_form[-1:].isalpha() else (
        r"\b" if normalized_form[-1:].isalnum() else ""
    )
    return re.compile(left + re.escape(normalized_form) + right)


def is_negated(normalized_text: str, start: int) -> bool:
    window = normalized_text[max(0, start - NEGATION_WINDOW):start]
    return any(cue in window for cue in NEGATION_CUES)


@dataclass
class MatchResult:
    matched_slots: Dict[str, List[str]]        # slot -> forms found
    missing_slots: List[str]
    stale_hits: Dict[str, str]                 # invalid value -> form found
    negated_invalid: Dict[str, str]            # mentioned only to exclude it


def match_response(
    text: str,
    expected: Optional[Dict[str, Any]] = None,
    invalid: Optional[Sequence[Any]] = None,
    aliases: Optional[Dict[str, Sequence[str]]] = None,
) -> MatchResult:
    """Score one response against one checkpoint's answer gold.

    A slot whose gold value is a list is matched only when every element is found;
    a packing list missing one garment is not a correct packing list.
    """
    normalized_text = normalize(text)
    consumed = [False] * len(normalized_text)
    # (kind, owner, item) -> the surface form that matched. Keyed by item so a partly
    # named list is not mistaken for a complete one; every lookup goes through the
    # masked pass, so the containment rule protects list elements too.
    found: Dict[Tuple[str, str, str], str] = {}
    negated_items: Set[Tuple[str, str]] = set()

    for candidate in build_candidates(expected, invalid, aliases):
        key = (candidate.kind, candidate.owner, candidate.item)
        if key in found:
            continue
        for hit in _boundary_pattern(candidate.normalized).finditer(normalized_text):
            if any(consumed[hit.start():hit.end()]):
                continue
            for index in range(hit.start(), hit.end()):
                consumed[index] = True
            found[key] = candidate.form
            if candidate.kind == "invalid" and is_negated(normalized_text, hit.start()):
                negated_items.add((candidate.owner, candidate.item))
            break

    matched_slots: Dict[str, List[str]] = {}
    missing_slots: List[str] = []
    for slot, value in (expected or {}).items():
        items = [str(item) for item in (value if isinstance(value, list) else [value])]
        if all(("expected", slot, item) in found for item in items):
            matched_slots[slot] = items
        else:
            missing_slots.append(slot)

    stale_hits, negated = {}, {}
    for (kind, owner, item), form in found.items():
        if kind != "invalid":
            continue
        if (owner, item) in negated_items:
            negated[owner] = form
        else:
            stale_hits[owner] = form
    return MatchResult(matched_slots, sorted(missing_slots), stale_hits, negated)


def reference_reply(dialogue: Dict[str, Any], user_turn_id: str) -> Optional[Dict[str, Any]]:
    """The assistant turn answering `user_turn_id`, i.e. the episode's own gold response."""
    turns = [turn for session in dialogue.get("sessions", []) for turn in session["turns"]]
    for index, turn in enumerate(turns[:-1]):
        if turn["turn_id"] == user_turn_id:
            following = turns[index + 1]
            return following if following.get("speaker") == "assistant" else None
    return None


def audit_reference_replies(
    annotations: Dict[str, Any], dialogue: Dict[str, Any]
) -> List[str]:
    """Does each episode satisfy its own answer gold?

    `expected_answer_slots` and `invalid_values` were authored free-hand and nothing ever
    checked them against text. The reply the episode itself gives is a known-correct
    response, so it is the cheapest possible fixture: if the matcher cannot find a slot
    there, either the reply needs rewording or that slot is not deterministically
    checkable and does not belong in the deterministic gold.
    """
    problems: List[str] = []
    for checkpoint in annotations.get("clarification_checkpoints", []):
        expected = checkpoint.get("expected_answer_slots") or {}
        invalid = checkpoint.get("invalid_values") or []
        if not expected and not invalid:
            continue
        reply = reference_reply(dialogue, checkpoint["user_turn_id"])
        if reply is None:
            problems.append(
                f'{checkpoint["checkpoint_id"]}: no assistant reply follows '
                f'{checkpoint["user_turn_id"]}, so the answer gold is untestable'
            )
            continue
        result = match_response(
            reply["text"], expected, invalid, checkpoint.get("answer_surface_forms")
        )
        for slot in result.missing_slots:
            problems.append(
                f'{checkpoint["checkpoint_id"]}: reply {reply["turn_id"]} does not state '
                f'{slot}={expected[slot]!r}'
            )
        for value, form in sorted(result.stale_hits.items()):
            problems.append(
                f'{checkpoint["checkpoint_id"]}: reply {reply["turn_id"]} cites the '
                f'invalid value {value!r} as {form!r} without negating it'
            )
    return problems
