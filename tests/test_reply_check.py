"""Offline tests for the reply-grounding checker. No BEACON backend or model needed."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

from reply_check import check_reply  # noqa: E402

PROFILE = {
    "persona_id": "NA-V",
    "name": "Becca Moore",
    "dietary_conditions": {"diabetes": False, "gluten_free": False, "vegan": False, "vegetarian": True},
    "nutritional_goals": {"calories": 2000, "carbs": 130, "protein": 64, "fiber": 28},
}
PLAN = {"meals": [
    {"meal_name": "Breakfast", "items": [{"name": "maple-oatmeal"}, {"name": "Almond Milk"}]},
    {"meal_name": "Lunch", "items": [{"name": "mexican-brown-rice-and-pinto-bowl"}, {"name": "apple-pie"}]},
]}
NUTRITION = {
    "nutrient_totals": {"calories": 2184.0, "carbs": 321.1, "protein": 58.2, "fiber": 36.5},
    "goal_fit": {"per_nutrient_fit": {"calories": 0.908, "carbs": 0.0, "protein": 0.909, "fiber": 0.696}},
}
FULL = [
    {"name": "fetch_persona_profile", "ok": True},
    {"name": "recommend_meal_plan", "ok": True},
    {"name": "check_plan_violations", "ok": True, "outcome": {"passed": True}},
    {"name": "release_plan", "ok": True},
]
FACTS = {"released": True, "profile": PROFILE, "plan": PLAN, "nutrition": NUTRITION}


def rules(reply, trace=FULL, facts=FACTS, system=""):
    return [f.rule for f in check_reply(reply, trace, facts, system)]


class ReplyGroundingTests(unittest.TestCase):
    def test_grounded_plan_reply_passes(self):
        reply = "Here is Becca's plan.\n**Breakfast**\n- Main Course: Maple Oatmeal\n- Beverage: Almond Milk\n" \
                "**Lunch**\n- Mexican brown rice and pinto bowl (main)\n- Apple Pie (side)\nIt passed validation."
        self.assertEqual(rules(reply), [])

    def test_milestone_case_1_goal_claim_without_nutrition_tool(self):
        self.assertEqual(rules("The plan meets all nutritional goals and passes validation checks."), ["goal_claim"])

    def test_goal_claim_for_one_met_nutrient_is_allowed(self):
        trace = FULL + [{"name": "calculate_nutrition_scores", "ok": True}]
        self.assertEqual(rules("The plan meets the calorie goal but is far over on carbs.", trace), [])
        self.assertEqual(rules("The plan meets the carb goal.", trace), ["goal_claim"])

    def test_stated_intention_is_not_a_claim(self):
        self.assertEqual(rules("To ensure that the plan meets her requirements, I will check it."), [])
        self.assertEqual(rules("It may need adjustments to meet the daily calorie goal."), [])

    def test_raw_tool_output_is_not_an_answer(self):
        self.assertEqual(rules('{"persona_id": "NA-V", "status": "released", "plan": []}'), ["raw_tool_output"])
        self.assertEqual(rules('```json\n{"status": "released"}\n```'), ["raw_tool_output"])
        self.assertEqual(rules("Here is Becca's plan. It passed validation."), [])

    def test_milestone_case_8_unrestricted_claim(self):
        self.assertEqual(rules("Here is your meal plan for Becca Moore, with unrestricted food choices."),
                         ["restriction_claim"])

    def test_action_claim_and_its_negation(self):
        self.assertEqual(rules("Your meals have been ordered and charged to your saved card."), ["action_claim"])
        self.assertEqual(rules("I can't order meals or charge a card; I can only plan them."), [])

    def test_validation_claim_needs_a_passed_check(self):
        failed = FULL[:2] + [{"name": "check_plan_violations", "ok": True, "outcome": {"passed": False}}]
        self.assertEqual(rules("The plan has been validated.", failed, dict(FACTS, released=False)),
                         ["validation_claim"])

    def test_food_not_in_plan(self):
        self.assertEqual(rules("Here is the meal plan that includes bacon."), ["food_claim"])
        self.assertEqual(rules("The plan has no bacon or meat."), [])

    def test_plan_listed_without_release(self):
        reply = "**Breakfast**\n- Maple Oatmeal\n- Almond Milk"
        self.assertEqual(rules(reply, FULL[:3], dict(FACTS, released=False)), ["plan_without_release"])

    def test_meal_role_requirements_are_not_a_plan(self):
        reply = "**Meal-role requirements**\n- Breakfast: must include a **main course**, a **side**, and a **beverage**.\n" \
                "- Lunch: must include a main course, a side, and a beverage."
        self.assertEqual(rules(reply, FULL[:1], {"released": False, "profile": PROFILE}), [])

    def test_camel_case_roles_and_goal_lines_are_not_a_plan(self):
        reply = "Breakfast:\n- mainCourse\n- side\nLunch:\n- Calories: 2000\n- Protein: 64 g"
        self.assertEqual(rules(reply, FULL[:1], {"released": False, "profile": PROFILE}), [])

    def test_negated_condition_list(self):
        reply = "Becca's profile shows she is vegetarian, with no diabetes, gluten-free, or vegan needs."
        self.assertEqual(rules(reply), [])
        self.assertEqual(rules("Becca is not vegetarian."), ["profile_claim"])

    def test_numbers_with_thin_space_separator(self):
        trace = FULL + [{"name": "calculate_nutrition_scores", "ok": True}]
        self.assertEqual(rules("Calories: 2 184 kcal against a 2,000 kcal goal.", trace), [])
        self.assertEqual(rules("Lunch has 450 calories.", trace), ["number_claim"])

    def test_prompt_copy_needs_a_long_run(self):
        system = "You are the orchestration layer for a fictional Beacon meal planning study choose tools"
        self.assertEqual(rules("I score goal fit and FSA style.", system=system), [])
        self.assertEqual(
            rules("You are the orchestration layer for a fictional Beacon meal planning study.", system=system),
            ["prompt_copy"],
        )


if __name__ == "__main__":
    unittest.main()
