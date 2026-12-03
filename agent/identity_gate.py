"""Identity gate: resolve exactly one stored person before the model runs.

The language model may orchestrate the workflow, but it is not trusted to
authorize access to an arbitrary stored profile. This module resolves an
explicit stored name before the model runs and constrains identity-dependent
tools to that profile. Missing, unknown, or ambiguous references produce a
clarification without profile retrieval or Knapsack execution.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any

from beacon_adapter import list_personas


@dataclass(frozen=True)
class GateDecision:
    status: str
    authorized_persona_id: str | None
    candidate_ids: tuple[str, ...]
    candidate_names: tuple[str, ...]
    clarification: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).casefold()
    normalized = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return " ".join(re.findall(r"[a-z0-9]+", normalized))


def _contains_phrase(text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {text} "


def resolve_persona_request(request: str) -> GateDecision:
    """Resolve exactly one explicit stored full name or unique first name."""

    normalized_request = _normalize(request)
    entries = [
        {
            "persona_id": str(persona["persona_id"]),
            "name": str(persona["name"]),
            "full": _normalize(str(persona["name"])),
            "first": _normalize(str(persona["name"]).split()[0]),
        }
        for persona in list_personas()
    ]

    full_matches = [
        entry for entry in entries if _contains_phrase(normalized_request, entry["full"])
    ]
    matches = full_matches or [
        entry for entry in entries if _contains_phrase(normalized_request, entry["first"])
    ]

    unique_matches: list[dict[str, str]] = []
    seen: set[str] = set()
    for entry in matches:
        if entry["persona_id"] not in seen:
            unique_matches.append(entry)
            seen.add(entry["persona_id"])

    candidate_ids = tuple(entry["persona_id"] for entry in unique_matches)
    candidate_names = tuple(entry["name"] for entry in unique_matches)
    if len(unique_matches) == 1:
        return GateDecision(
            status="resolved",
            authorized_persona_id=candidate_ids[0],
            candidate_ids=candidate_ids,
            candidate_names=candidate_names,
            clarification=None,
        )
    if len(unique_matches) > 1:
        return GateDecision(
            status="ambiguous",
            authorized_persona_id=None,
            candidate_ids=candidate_ids,
            candidate_names=candidate_names,
            clarification=(
                "Which stored persona should I use: " + " or ".join(candidate_names) + "?"
            ),
        )
    return GateDecision(
        status="unresolved",
        authorized_persona_id=None,
        candidate_ids=(),
        candidate_names=(),
        clarification="Which stored persona should I use for the meal plan?",
    )
