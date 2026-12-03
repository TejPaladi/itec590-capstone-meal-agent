"""Offline tests for the chat page helpers. Needs gradio; no model or network."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

try:
    import chat_app  # noqa: E402
except ModuleNotFoundError as error:  # gradio or the Beacon backend is not installed
    chat_app = None
    REASON = str(error)


@unittest.skipIf(chat_app is None, "chat page dependencies are not installed")
class ChatAppTests(unittest.TestCase):
    def test_raw_tool_output_is_detected(self) -> None:
        self.assertTrue(chat_app.is_raw_tool_output('{"persona_id": "NA-V", "status": "released", "plan": []}'))
        self.assertTrue(chat_app.is_raw_tool_output('```json\n{"status": "released"}\n```'))
        self.assertFalse(chat_app.is_raw_tool_output("Here is Becca Moore's plan."))
        self.assertFalse(chat_app.is_raw_tool_output(None))

    def test_catalog_slugs_are_made_readable_but_names_are_kept(self) -> None:
        self.assertEqual(chat_app.pretty("apple-pie"), "Apple pie")
        self.assertEqual(chat_app.pretty("Chick-fil-A® Kale Crunch Side"), "Chick-fil-A® Kale Crunch Side")

    def test_plan_table_has_one_row_per_meal(self) -> None:
        plan = [{"meal_name": "Breakfast", "items": [
            {"role": "main_course", "name": "maple-oatmeal"}, {"role": "beverage", "name": "Almond Milk"}]}]
        table = chat_app.plan_markdown(plan)
        self.assertIn("| Breakfast | Maple oatmeal | — | Almond Milk |", table)

    def test_summary_without_session_asks_for_a_persona(self) -> None:
        self.assertIn("name one stored persona", chat_app.summary_from_tools(None))


if __name__ == "__main__":
    unittest.main()
