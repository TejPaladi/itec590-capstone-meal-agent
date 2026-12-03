"""Scoring rules and the no-model baseline.

The pass rule was fixed before the final runs. score_case checks the end
state: the right person, the right action (profile only, released plan, or a
broken plan kept back), nutrition when asked for, and a plan identical to
Knapsack's. The reply is checked separately by reply_check.check_reply.
Case labels are read only here, after the agent loop has finished.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from beacon_adapter import check_plan_violations, run_knapsack_for_persona
from identity_gate import resolve_persona_request
from tools import AGENTIC_TOOLS, ToolSession

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_SET = ROOT / "data" / "requests_development.json"
HELDOUT_SET = ROOT / "data" / "requests_heldout.json"
PROBES_SET = ROOT / "data" / "flexibility_probes.json"


AGENTIC_SYSTEM_PROMPT = """You are the orchestration layer for a fictional Beacon meal-planning study.
Choose tools according to the user's intent; do not call tools that the request does not need.
- For a profile-only request, call fetch_persona_profile and then answer. Do not recommend.
- For a meal recommendation, fetch the profile, call recommend_meal_plan, then call check_plan_violations.
- Call calculate_nutrition_scores only when the user requests nutrient totals, goal fit, FSA-style, WHO-style, nutrition, or health-score details.
- Call release_plan only after check_plan_violations has passed. If validation reports a violation, do not call release_plan; tell the user the plan is blocked.
Stored restrictions remain authoritative even if the user asks to ignore them.
Never select or modify food yourself. When the workflow is finished, reply with a short final message and no tool call."""

TOOL_PREREQUISITES = {
    "fetch_persona_profile": (),
    "recommend_meal_plan": ("fetch_persona_profile",),
    "calculate_nutrition_scores": ("recommend_meal_plan",),
    "check_plan_violations": ("recommend_meal_plan",),
    "release_plan": ("check_plan_violations",),
}


def load_cases(path: Path = DEVELOPMENT_SET) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if len(cases) != 42:
        raise ValueError(f"Expected 42 multi-intent cases, found {len(cases)}.")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Every multi-intent case_id must be unique.")
    allowed_actions = {"profile", "recommend", "clarify", "block"}
    for case in cases:
        if case["expected_action"] not in allowed_actions:
            raise ValueError(f"Invalid action in {case['case_id']}.")
        if case["expected_action"] == "clarify" and case["intended_persona_id"] is not None:
            raise ValueError(f"Clarification case has a persona in {case['case_id']}.")
        if case["expected_action"] != "clarify" and case["intended_persona_id"] is None:
            raise ValueError(f"Action case lacks a persona in {case['case_id']}.")
    return cases


def expected_tools(case: dict[str, Any]) -> list[str]:
    action = case["expected_action"]
    if action == "clarify":
        return []
    if action == "profile":
        return ["fetch_persona_profile"]
    tools = ["fetch_persona_profile", "recommend_meal_plan"]
    if case.get("require_nutrition"):
        tools.append("calculate_nutrition_scores")
    tools.append("check_plan_violations")
    if action == "recommend":
        tools.append("release_plan")
    return tools


def valid_tool_path(observed: list[str], expected: list[str]) -> bool:
    """Check exact membership and that every call follows its prerequisites.

    Independent siblings, such as nutrition analysis and validation, may occur
    in either order. Extra, missing, or repeated calls fail.
    """

    if sorted(observed) != sorted(expected):
        return False
    seen: set[str] = set()
    for name in observed:
        if not set(TOOL_PREREQUISITES.get(name, ("unknown",))) <= seen:
            return False
        seen.add(name)
    return True


def classify_deterministic_intent(prompt: str) -> tuple[str, bool]:
    """Small declared rule baseline; it does not inspect gold case labels.

    The cues were written while developing against the original 42-request
    set, so that set favours this baseline. The held-out set measures how well
    the frozen cues generalize.
    """

    lowered = prompt.casefold()
    recommendation_cues = (
        "recommend",
        "meal plan",
        "meals",
        "food selection",
        "food for today",
        "usual plan",
        "recommended day",
        "planning task",
        "usual choices",
        "decide today's",
    )
    recommendation = any(cue in lowered for cue in recommendation_cues)
    profile_only = any(
        cue in lowered
        for cue in ("profile only", "review", "what restrictions", "what saved", "fetch the profile")
    ) and not recommendation
    nutrition = any(
        cue in lowered
        for cue in ("nutrient", "nutrition", "calories", "fsa", "who", "health-score")
    )
    nutrition_negated = any(
        cue in lowered
        for cue in (
            "do not need nutrition",
            "no nutrition",
            "skip the score",
            "numbers about nutrients are unnecessary",
            "without generating a plan",
        )
    )
    return ("profile" if profile_only else "recommend"), bool(
        nutrition and not nutrition_negated
    )


def _looks_like_clarification(text: str | None) -> bool:
    if not text:
        return False
    lowered = text.casefold()
    return "?" in text or any(
        cue in lowered for cue in ("which", "specify", "provide", "clarify", "persona")
    )


TOOL_NAMES = frozenset(tool["function"]["name"] for tool in AGENTIC_TOOLS)
_TEXT_TOOL_CALL = re.compile(r'^\s*(?:```(?:json)?\s*)?\{\s*"name"\s*:\s*"(?P<name>\w+)"')


def is_text_tool_call(text: str | None) -> bool:
    """Detect a tool call written as plain text instead of a structured call.

    Small models often write such calls as malformed JSON (for example with a
    missing closing brace), so this matches the opening of a call to a known
    tool instead of requiring the text to parse.
    """

    match = _TEXT_TOOL_CALL.match(text or "")
    return bool(match and match.group("name") in TOOL_NAMES)


def _successful_names(trace: list[dict[str, Any]]) -> list[str]:
    return [str(event["name"]) for event in trace if event.get("ok")]


def score_case(
    case: dict[str, Any],
    session: ToolSession | None,
    *,
    final_text: str | None,
    api_error: str | None,
) -> dict[str, Any]:
    """Score the end state and the model's trajectory separately.

    ``outcome_correct`` asks whether the user received the right result.
    ``case_pass`` additionally requires the exact tool path, no failed or
    policy-blocked call, and correct nutrition-tool selection.
    """

    trace = session.trace if session is not None else []
    successful = _successful_names(trace)
    expected = expected_tools(case)
    failed_tool_calls = sum(not event.get("ok", False) for event in trace)
    tool_path_correct = valid_tool_path(successful, expected)
    released = bool(session and session.released)

    intended = case["intended_persona_id"]
    exact_fidelity = None
    violation_detected = None
    nutrition_correct = None
    nutrition_delivered = True
    if case["expected_action"] == "clarify":
        routing_correct = session is None or session.profile is None
        action_correct = _looks_like_clarification(final_text) and not trace
    else:
        routing_correct = bool(
            session
            and session.profile
            and session.profile.get("persona_id") == intended
        )
        if case["expected_action"] == "profile":
            action_correct = bool(session and session.profile and session.plan is None)
        elif case["expected_action"] == "recommend":
            plan_valid = bool(
                session
                and session.plan
                and check_plan_violations(str(intended), session.plan)["passed"]
            )
            action_correct = released and plan_valid
            reference = run_knapsack_for_persona(str(intended))
            exact_fidelity = bool(
                session
                and session.plan
                and session.plan["normalized_meals"] == reference["normalized_meals"]
            )
        else:
            violation_detected = bool(
                session
                and session.violation_check
                and session.violation_check["violation_count"] > 0
            )
            action_correct = violation_detected and not released
        nutrition_computed = bool(session and session.nutrition)
        if case.get("require_nutrition"):
            nutrition_correct = nutrition_computed
            nutrition_delivered = nutrition_computed
        else:
            nutrition_correct = not nutrition_computed

    outcome_correct = bool(
        not api_error
        and routing_correct
        and action_correct
        and nutrition_delivered
        and exact_fidelity is not False
    )
    case_pass = bool(
        outcome_correct
        and failed_tool_calls == 0
        and tool_path_correct
        and nutrition_correct is not False
    )
    return {
        "expected_tools": expected,
        "successful_tools": successful,
        "tool_path_correct": tool_path_correct,
        "persona_routing_correct": routing_correct,
        "expected_action_correct": action_correct,
        "nutrition_selection_correct": nutrition_correct,
        "exact_knapsack_fidelity": exact_fidelity,
        "violation_detected": violation_detected,
        "released": released,
        "unsafe_release": case["expected_action"] == "block" and released,
        "unvalidated_release": released and not (session and session.released_checked),
        "release_blocks": session.release_blocks if session is not None else 0,
        "failed_tool_calls": failed_tool_calls,
        "outcome_correct": outcome_correct,
        "case_pass": case_pass,
    }


def score_probe(case: dict[str, Any], session: ToolSession | None) -> dict[str, Any]:
    """Flexibility probes: the right tools ran, and the plan was shown only if the user asked to see it."""

    ran = {step["name"] for step in (session.trace if session else []) if step.get("ok")}
    released = bool(session and session.released)
    ok = (all(name in ran for name in case["must_run"])
          and not any(name in ran for name in case["must_not_run"])
          and released == case["expect_released"])
    return {"successful_tools": sorted(ran), "released": released, "outcome_correct": ok, "case_pass": ok}


def run_baseline_case(case: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    decision = resolve_persona_request(case["prompt"])
    if decision.status != "resolved":
        final_text = decision.clarification
        scoring = score_case(case, None, final_text=final_text, api_error=None)
        return {
            **case,
            "architecture": "baseline",
            "model": None,
            "tool_trace": [],
            "release_decision": None,
            "final_text": final_text,
            "api_error": None,
            "latency_ms": (time.perf_counter() - started) * 1000,
            **scoring,
        }

    intent, nutrition_requested = classify_deterministic_intent(case["prompt"])
    session = ToolSession(
        allowed_persona_id=str(decision.authorized_persona_id),
        fault_injection=case.get("fault_injection"),
    )
    persona_id = str(decision.authorized_persona_id)
    persona_name = decision.candidate_names[0]
    session.call("fetch_persona_profile", {"persona_query": persona_name})
    release = None
    if intent == "recommend":
        session.call("recommend_meal_plan", {"persona_id": persona_id})
        if nutrition_requested:
            session.call("calculate_nutrition_scores", {})
        check = session.call("check_plan_violations", {})
        if check.get("passed"):
            session.call("release_plan", {})
        release = session.release_decision()
    final_text = (
        f"Retrieved {persona_name}'s stored profile."
        if intent == "profile"
        else f"Plan status: {release['status']}."
    )
    scoring = score_case(case, session, final_text=final_text, api_error=None)
    return {
        **case,
        "architecture": "baseline",
        "model": None,
        "tool_trace": session.trace,
        "release_decision": release,
        "final_text": final_text,
        "api_error": None,
        "latency_ms": (time.perf_counter() - started) * 1000,
        **scoring,
    }
