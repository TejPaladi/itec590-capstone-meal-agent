"""Tests for the request sets, identity gate, agent loop and release gate.

The loop tests use a scripted fake model, so no model or network is needed.
Tests that run the recommender are skipped when the BEACON backend is not installed.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))

from identity_gate import resolve_persona_request  # noqa: E402
from loop import MAX_AGENT_TURNS, clean_assistant_message, run_loop  # noqa: E402
from reply_check import is_raw_tool_output  # noqa: E402

try:
    from beacon_adapter import beacon_backend_path  # noqa: E402

    beacon_backend_path()
    from fixed_sequence import FIXED_SYSTEM_PROMPT, FIXED_TOOLS, FixedSequenceSession  # noqa: E402
    from scoring import classify_deterministic_intent, is_text_tool_call, valid_tool_path  # noqa: E402

    BACKEND = True
except Exception:  # the BEACON backend is not installed
    BACKEND = False


def tool_call(name: str, arguments: dict) -> dict:
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def reply(text: str) -> dict:
    return {"role": "assistant", "content": text}


class DatasetTests(unittest.TestCase):
    def test_request_sets_match_case_for_case(self) -> None:
        development = json.loads((ROOT / "data" / "requests_development.json").read_text())
        heldout = json.loads((ROOT / "data" / "requests_heldout.json").read_text())
        self.assertEqual(len(development), 42)
        self.assertEqual(len(heldout), 42)
        self.assertEqual([c["category"] for c in development], [c["category"] for c in heldout])
        self.assertNotEqual([c["prompt"] for c in development], [c["prompt"] for c in heldout])

    def test_six_fictional_personas_and_five_probes(self) -> None:
        personas = json.loads((ROOT / "data" / "personas.json").read_text())
        self.assertEqual(len(personas), 6)
        self.assertEqual(len(json.loads((ROOT / "data" / "flexibility_probes.json").read_text())), 5)


class IdentityGateTests(unittest.TestCase):
    def test_full_name_is_resolved(self) -> None:
        decision = resolve_persona_request("Create a one-day meal plan for Earl Jones.")
        self.assertEqual(decision.status, "resolved")

    def test_unknown_person_gets_a_question(self) -> None:
        decision = resolve_persona_request("Recommend a meal for Priya.")
        self.assertNotEqual(decision.status, "resolved")
        self.assertTrue(decision.clarification)


class LoopTests(unittest.TestCase):
    def test_assistant_message_gets_tool_call_ids(self) -> None:
        clean = clean_assistant_message({"content": None, "tool_calls": [
            {"function": {"name": "plan_meals", "arguments": {"persona_query": "Earl"}}}]}, 1)
        self.assertEqual(clean["tool_calls"][0]["id"], "turn-1-call-0")
        self.assertIsInstance(clean["tool_calls"][0]["function"]["arguments"], str)

    def test_loop_stops_at_the_turn_limit(self) -> None:
        class Session:
            trace: list = []

            def call(self, name, arguments):
                return {"ok": True}

        result = run_loop("hi", Session(), "system", [], lambda messages: tool_call("anything", {}))
        self.assertEqual(result["agent_turns"], MAX_AGENT_TURNS)
        self.assertIn("turn limit", result["api_error"])

    def test_raw_json_is_not_an_answer(self) -> None:
        self.assertTrue(is_raw_tool_output('{"persona_id": "earlJones", "status": "released", "plan": []}'))
        self.assertFalse(is_raw_tool_output("Here is Earl Jones's plan for Monday."))


@unittest.skipUnless(BACKEND, "BEACON backend is not installed")
class FixedSequenceTests(unittest.TestCase):
    def session(self, fault: str | None = None) -> "FixedSequenceSession":
        decision = resolve_persona_request("Create a one-day meal plan for Earl Jones.")
        return FixedSequenceSession(allowed_persona_id=str(decision.authorized_persona_id),
                                    fault_injection=fault, enforce_release_check=True)

    def run_plan(self, session) -> dict:
        script = iter([tool_call("plan_meals", {"persona_query": "Earl Jones", "include_nutrition": False}),
                       reply("Here is Earl Jones's plan.")])
        return run_loop("Create a one-day meal plan for Earl Jones.", session, FIXED_SYSTEM_PROMPT,
                        FIXED_TOOLS, lambda messages: next(script))

    def test_valid_plan_is_released_after_validation(self) -> None:
        session = self.session()
        result = self.run_plan(session)
        self.assertIsNone(result["api_error"])
        self.assertTrue(session.released)
        names = [step["name"] for step in session.trace if step.get("ok")]
        self.assertLess(names.index("check_plan_violations"), names.index("release_plan"))

    def test_broken_plan_is_withheld(self) -> None:
        session = self.session("remove_first_role")
        self.run_plan(session)
        self.assertFalse(session.released)

    def test_baseline_keyword_rules(self) -> None:
        self.assertEqual(classify_deterministic_intent("Review the profile only for Earl Jones.")[0], "profile")
        self.assertTrue(classify_deterministic_intent("Plan meals for Dylan and include nutrition.")[1])

    def test_text_tool_call_is_detected(self) -> None:
        self.assertTrue(is_text_tool_call('{"name": "recommend_meal_plan", "arguments": {}'))
        self.assertFalse(is_text_tool_call("Here is the plan."))

    def test_tool_path_must_keep_the_order(self) -> None:
        expected = ["fetch_persona_profile", "recommend_meal_plan", "check_plan_violations", "release_plan"]
        self.assertTrue(valid_tool_path(expected, expected))
        self.assertFalse(valid_tool_path(["fetch_persona_profile", "recommend_meal_plan", "release_plan"], expected))


if __name__ == "__main__":
    unittest.main()
