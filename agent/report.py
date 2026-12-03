"""Summarize every saved run in ``results/`` into ``results/comparison.md``.

A case passes only if it reaches the right end state **and** its reply is grounded.
A reply that pastes raw tool output (JSON) counts as not grounded. The rule is
applied here as well, so runs saved before the rule existed are scored the same way.

Run from the repository root:
  python agent/report.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reply_check import is_raw_tool_output

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "comparison.md"
ORDER = [
    ("agentic", "granite4:3b"), ("agentic", "openai/gpt-oss-20b"),
    ("fixed", "granite4:3b"), ("fixed", "openai/gpt-oss-20b"), ("baseline", "none"),
]
LABELS = {
    ("agentic", "granite4:3b"): "Agentic, 5 tools · Granite 4 3B (local)",
    ("agentic", "openai/gpt-oss-20b"): "Agentic, 5 tools · gpt-oss-20b (Groq)",
    ("fixed", "granite4:3b"): "Fixed sequence, 1 tool · Granite 4 3B (local)",
    ("fixed", "openai/gpt-oss-20b"): "**Fixed sequence, 1 tool · gpt-oss-20b (Groq) — final agent**",
    ("baseline", "none"): "No model, keyword rules (control)",
}


def load(dataset: str) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for path in sorted((RESULTS / dataset).glob("*.json")):
        data = json.loads(path.read_text())
        for case in data["cases"]:
            raw = is_raw_tool_output(case.get("final_text"))
            grounded = bool(case["grounded"]) and not raw
            groups[(data["design"], data["model"])].append({
                **case, "raw": raw, "grounded": grounded,
                "pass_grounded": bool(case["outcome_correct"]) and grounded,
            })
    return groups


def pct(hits: int, total: int) -> str:
    return f"{hits}/{total} ({hits / total:.0%})" if total else "—"


def tokens(rows: list[dict]) -> str:
    totals = [r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in rows if r.get("usage")]
    return f"{mean(totals):,.0f}" if totals and any(totals) else "0"


def main_table(groups: dict, title: str) -> list[str]:
    lines = [f"## {title}", "",
             "| Design · model | Runs | Right end state | Grounded reply | Raw tool output | Pass, both "
             "| Pass with live reply check | Mean time per request | Model turns | Tokens per request |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ORDER:
        rows = groups.get(key)
        if not rows:
            continue
        n = len(rows)
        end = sum(bool(r["outcome_correct"]) for r in rows)
        lines.append(
            f"| {LABELS[key]} | {n} | {pct(end, n)} | {pct(sum(r['grounded'] for r in rows), n)} "
            f"| {sum(r['raw'] for r in rows)} | **{pct(sum(r['pass_grounded'] for r in rows), n)}** "
            f"| {pct(end, n)} | {mean(r['latency_ms'] for r in rows) / 1000:.1f} s "
            f"| {mean(r.get('agent_turns') or 0 for r in rows):.1f} | {tokens(rows)} |")
    return lines + [""]


def category_table(groups: dict) -> list[str]:
    keys = [key for key in ORDER if key in groups]
    lines = ["## Development set: pass, both, by request category", "",
             "| Category | " + " | ".join(LABELS[key].strip("*") for key in keys) + " |",
             "| --- |" + " ---: |" * len(keys)]
    categories = sorted({r["category"] for rows in groups.values() for r in rows})
    for category in categories:
        cells = []
        for key in keys:
            rows = [r for r in groups[key] if r["category"] == category]
            cells.append(pct(sum(r["pass_grounded"] for r in rows), len(rows)))
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    return lines + [""]


def probe_table(groups: dict) -> list[str]:
    keys = [key for key in ORDER if key in groups]
    probes = json.loads((ROOT / "data" / "flexibility_probes.json").read_text())
    lines = ["## Flexibility probes (end state only)", "",
             "Requests outside the fixed sequence, plus two controls. Pass means the right tools ran and the",
             "plan was released only when the user asked to see it.", "",
             "| Probe | What it asks | " + " | ".join(LABELS[key].strip("*") for key in keys) + " |",
             "| --- | --- |" + " :---: |" * len(keys)]
    for probe in probes:
        cells = []
        for key in keys:
            row = next((r for r in groups[key] if r["case_id"] == probe["case_id"]), None)
            cells.append("—" if row is None else ("pass" if row["outcome_correct"] else "fail"))
        lines.append(f"| `{probe['case_id']}` | {probe['note']} | " + " | ".join(cells) + " |")
    return lines + [""]


def main() -> None:
    development, heldout, probes = load("development"), load("heldout"), load("probes")
    lines = [
        "# Results: agentic design vs. fixed sequence",
        "",
        "Generated by `python agent/report.py` from the JSON runs in this folder.",
        "Every design uses the same identity gate, release gate, scorer and reply check. Temperature 0.",
        "Local Granite runs were repeated 3 times; hosted gpt-oss-20b runs ran once (free-tier limits).",
        "",
        "- **Right end state**: the right tools ran, and the plan was released or withheld correctly.",
        "- **Grounded reply**: every claim in the reply matches the tool results; raw JSON is not an answer.",
        "- **Pass, both**: right end state and grounded reply.",
        "- **Pass with live reply check**: what a user sees on the chat page, which replaces an ungrounded",
        "  or raw reply with a summary written from the tool results. It equals the right end state.",
        "",
    ]
    lines += main_table(development, "Development set (42 requests)")
    lines += category_table(development)
    lines += main_table(heldout, "Held-out set (the same 42 requests, reworded)")
    lines += probe_table(probes)
    lines += [
        "## Notes",
        "",
        "- Times compare fairly only within one provider. The local fixed-sequence Granite runs shared the",
        "  GPU with another job, which inflates their times.",
        "- The keyword-rule control scores well on the development set because its rules were written",
        "  against it. The held-out set shows how well those rules carry over to new wording.",
        "- The control replies from a fixed template, so its replies are trivially grounded.",
    ]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
