"""Run one design on one request set and save every case with its tool trace.

Designs:

- ``fixed``: the final agent. The model picks ``fetch_persona_profile`` or
  ``plan_meals``; code runs the workflow.
- ``agentic``: the milestone agent. The model picks among five tools and their order.
- ``baseline``: no model. Keyword rules choose the action (a control).

Every design uses the same identity gate, release gate, scorer and reply check.

Examples (from the repository root):
  python agent/evaluate.py --design fixed --provider groq --model openai/gpt-oss-20b --dataset development
  python agent/evaluate.py --design agentic --provider ollama --model granite4:3b --dataset development --repetition 2
  python agent/evaluate.py --design baseline --dataset heldout
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from beacon_adapter import calculate_plan_health_scores
from fixed_sequence import FIXED_SYSTEM_PROMPT, FIXED_TOOLS, FixedSequenceSession
from identity_gate import resolve_persona_request
from loop import MAX_AGENT_TURNS, MAX_TOKENS, PROVIDERS, DailyLimitReached, chat, json_safe, run_loop
from reply_check import as_dicts, check_reply
from scoring import (
    AGENTIC_SYSTEM_PROMPT,
    DEVELOPMENT_SET,
    HELDOUT_SET,
    PROBES_SET,
    is_text_tool_call,
    load_cases,
    run_baseline_case,
    score_case,
    score_probe,
)
from tools import AGENTIC_TOOLS, ToolSession

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DESIGNS = {
    "agentic": (AGENTIC_SYSTEM_PROMPT, AGENTIC_TOOLS, ToolSession),
    "fixed": (FIXED_SYSTEM_PROMPT, FIXED_TOOLS, FixedSequenceSession),
}


def reply_findings(final_text: str | None, session: ToolSession | None, system: str, tools: list) -> list:
    nutrition = None
    if session is not None and session.plan is not None and session.profile is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            nutrition = session.nutrition or calculate_plan_health_scores(str(session.profile["persona_id"]), session.plan)
    facts = {"released": bool(session and session.released), "profile": session.profile if session else None,
             "plan": session.plan if session else None, "nutrition": nutrition}
    system_text = system + " " + " ".join(tool["function"]["description"] for tool in tools)
    return check_reply(final_text, session.trace if session else [], facts, system_text)


def run_case(case: dict[str, Any], design: str, call_model: Callable, probe: bool) -> dict[str, Any]:
    system, tools, session_class = DESIGNS[design]
    started = time.perf_counter()
    decision = resolve_persona_request(case["prompt"])
    session, loop = None, {"final_text": decision.clarification, "api_error": None, "agent_turns": 0,
                           "truncated_turns": 0, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    if decision.status == "resolved":
        session = session_class(allowed_persona_id=str(decision.authorized_persona_id),
                                fault_injection=case.get("fault_injection"), enforce_release_check=True)
        loop = run_loop(case["prompt"], session, system, tools, call_model)
    with contextlib.redirect_stdout(io.StringIO()):
        scores = score_probe(case, session) if probe else score_case(
            case, session, final_text=loop["final_text"], api_error=loop["api_error"])
    findings = reply_findings(loop["final_text"], session, system, tools)
    return {
        **{key: case[key] for key in ("case_id", "category", "prompt") if key in case},
        "design": design,
        "model_bypassed": session is None,
        **loop,
        "text_tool_call": is_text_tool_call(loop["final_text"]),
        "tool_trace": session.trace if session else [],
        "outer_calls": getattr(session, "outer_calls", None),
        "release_decision": session.release_decision() if session else None,
        "latency_ms": (time.perf_counter() - started) * 1000,
        **scores,
        "grounded": not findings,
        "grounding_findings": as_dicts(findings),
        "pass_grounded": bool(scores["outcome_correct"]) and not findings,
    }


def run_baseline(case: dict[str, Any]) -> dict[str, Any]:
    with contextlib.redirect_stdout(io.StringIO()):
        row = run_baseline_case(case)
        # The baseline replies from a fixed template, so only release claims can be checked.
        findings = check_reply(row["final_text"], row["tool_trace"], {"released": bool(row["released"])}, "")
    return {**row, "design": "baseline", "agent_turns": 0, "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "grounded": not findings, "grounding_findings": as_dicts(findings),
            "pass_grounded": bool(row["outcome_correct"]) and not findings}


def git_revision() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True, check=False)
    return done.stdout.strip() or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--design", choices=("fixed", "agentic", "baseline"), required=True)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="ollama")
    parser.add_argument("--model", default="granite4:3b")
    parser.add_argument("--dataset", choices=("development", "heldout", "probes"), required=True)
    parser.add_argument("--repetition", type=int, default=1)
    args = parser.parse_args()

    probe = args.dataset == "probes"
    cases = (json.loads(PROBES_SET.read_text()) if probe
             else load_cases(DEVELOPMENT_SET if args.dataset == "development" else HELDOUT_SET))
    if args.design == "baseline" and probe:
        raise SystemExit("The baseline has no probe scoring; use development or heldout.")

    api_key = "ollama"
    if args.provider == "groq" and args.design != "baseline":
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            raise SystemExit("Set GROQ_API_KEY in the environment for --provider groq.")
    tools = DESIGNS.get(args.design, (None, [], None))[1]

    def call_model(messages: list) -> dict[str, Any]:
        return chat(PROVIDERS[args.provider], api_key, args.model, messages, tools)

    results, stopped = [], None
    for index, case in enumerate(cases, start=1):
        try:
            row = run_baseline(case) if args.design == "baseline" else run_case(case, args.design, call_model, probe)
        except DailyLimitReached as error:
            stopped = f"daily provider limit reached before case {case['case_id']}: {error}"
            print(stopped, flush=True)
            break
        results.append(row)
        print(f"[{index}/{len(cases)}] {case['case_id']}: end_state={row['outcome_correct']} "
              f"grounded={row['grounded']} turns={row['agent_turns']}", flush=True)

    n = max(len(results), 1)
    summary = {
        "runs": len(results), "planned_runs": len(cases), "stopped_early": stopped,
        "outcome_correct": sum(bool(r["outcome_correct"]) for r in results),
        "grounded": sum(r["grounded"] for r in results),
        "pass_grounded": sum(r["pass_grounded"] for r in results),
        "api_errors": sum(bool(r.get("api_error")) for r in results),
        "mean_model_turns": sum(r["agent_turns"] for r in results) / n,
        "mean_latency_ms": sum(r["latency_ms"] for r in results) / n,
        "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in results),
        "completion_tokens": sum(r["usage"]["completion_tokens"] for r in results),
    }
    model = "none" if args.design == "baseline" else args.model
    provider = "none" if args.design == "baseline" else args.provider
    out = OUT / args.dataset / f"{args.design}__{provider}__{model.replace('/', '_').replace(':', '_')}__r{args.repetition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_safe({
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": args.design, "provider": provider, "model": model, "dataset": args.dataset,
        "repetition": args.repetition, "temperature": 0, "max_tokens": MAX_TOKENS,
        "max_agent_turns": MAX_AGENT_TURNS, "git_revision": git_revision(),
        "summary": summary, "cases": results,
    }), indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
