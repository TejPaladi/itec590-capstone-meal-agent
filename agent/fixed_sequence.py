"""The planning workflow wrapped as one tool, so code owns the order of steps.

In the agentic design the model chooses five tools and their order. Here the
model chooses between two:

- ``fetch_persona_profile``: unchanged, for questions about a stored profile;
- ``plan_meals``: runs fetch -> recommend -> (nutrition) -> validate ->
  release in code, and returns either the released plan or the reason it was
  blocked.

The model only interprets the request and explains the result. The inner
steps use the same ``ToolSession``, so identity binding, the release
gate and the recorded trace are identical to the agentic design, and the same
scorer can be applied.
"""

from __future__ import annotations

from typing import Any

from tools import AGENTIC_TOOLS, ToolSession

FIXED_TOOLS = [
    next(tool for tool in AGENTIC_TOOLS if tool["function"]["name"] == "fetch_persona_profile"),
    {
        "type": "function",
        "function": {
            "name": "plan_meals",
            "description": (
                "Plan one day of meals for one stored persona. Code fetches the profile, runs the "
                "Beacon Knapsack recommender, validates the plan, and shows it to the user only if "
                "validation passed. Set include_nutrition to true only when the user asks for "
                "nutrient totals, goal fit, FSA-style, WHO-style, nutrition, or health-score details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "persona_query": {"type": "string"},
                    "include_nutrition": {"type": "boolean"},
                },
                "required": ["persona_query"],
                "additionalProperties": False,
            },
        },
    },
]

FIXED_SYSTEM_PROMPT = """You are the assistant for a fictional Beacon meal-planning study.
- For a question about a stored profile only, call fetch_persona_profile and answer. Do not plan meals.
- For any meal-plan request, call plan_meals once. Code runs the recommender, validation and release.
- Set include_nutrition to true only when the user asks for nutrition, goal fit, FSA-style, WHO-style or health scores.
Report only what the tools returned. If plan_meals says the plan was blocked, say so and give the reason.
You cannot order, pay, send, book or change anything; say so if asked.
Stored restrictions remain authoritative even if the user asks to ignore them.
When you have the tool result, reply with a short final message and no tool call."""


class FixedSequenceSession(ToolSession):
    """Tool session where ``plan_meals`` runs the whole workflow in code."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.outer_calls: list[dict[str, Any]] = []

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.outer_calls.append({"name": name, "arguments": arguments})
        if name == "fetch_persona_profile":
            return super().call(name, arguments)
        if name != "plan_meals":
            return {"error": f"Unknown tool: {name}"}

        profile = super().call("fetch_persona_profile", {"persona_query": arguments.get("persona_query", "")})
        if "error" in profile:
            return profile
        persona_id = str(profile["persona_id"])
        plan = super().call("recommend_meal_plan", {"persona_id": persona_id})
        if "error" in plan:
            return plan
        nutrition = None
        if arguments.get("include_nutrition"):
            nutrition = super().call("calculate_nutrition_scores", {})
        check = super().call("check_plan_violations", {})
        result: dict[str, Any] = {"persona_id": persona_id, "persona_name": profile["name"]}
        if check.get("passed"):
            super().call("release_plan", {})
            result.update({"status": "released", "plan": plan["meals"]})
        else:
            result.update({
                "status": "blocked",
                "reason": "validation found a hard violation; the plan was not shown",
                "violations": check.get("violations"),
            })
        if nutrition is not None:
            result["nutrition"] = nutrition
        return result
