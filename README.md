# Meal-Planning Agent with Code-Owned Safety

**Problem:** People running the BEACON meal-planning study ask for things in plain words: "show Becca's saved profile", "plan Earl's day", "plan Dylan's meals with his goal fit". BEACON's Knapsack recommender already picks foods that respect each stored restriction, but it needs a persona ID and a function call. This agent turns a free-text request into the right calls and reports the result truthfully.

**Question:** Should a model plan the steps itself (agentic design), or should code run a fixed sequence that the model only starts? And does a better model change the answer?

This is the capstone project for ITEC 590 (Applied Agentic AI). All personas are fictional, and this is not medical advice.

> **Running it: what you need.**
>
> - **BEACON backend (local setup).** The recommender comes from the BEACON of Hope backend, a private research repository that is not included here. Without it, the chat page and new evaluation runs cannot start. The demo video shows the agent running end to end.
> - **What works without it.** Every saved run is in `results/`, with each case's prompt, tool trace, reply and scores. `python agent/report.py` rebuilds the results tables from them, and `python -m unittest discover -s tests` runs the offline tests.
> - **API key.** A free Groq key for the hosted model, set in the terminal with `export GROQ_API_KEY=...` and never written to a file. Without a key, the chat page offers only the local model (Ollama, `granite4:3b`).
>
> Full steps: [Setup](#setup) and [Run](#run).

## Key findings

- **Code-owned steps beat a better model.** The fixed sequence with gpt-oss-20b reached the right end state on 98% of requests, both on the 42 development requests and on 42 reworded held-out requests. The agentic design reached 81% with the same model and 86% with local Granite 4 3B.
- **The fixed sequence costs flexibility.** It fails all three requests that need a different order of steps: "check the plan but don't show it", "only the numbers" and "is the plan valid, yes or no". The agentic design passes all three.
- **Model replies need a check of their own.** Only 69% (development) and 60% (held-out) of gpt-oss-20b's replies were both correct and grounded, mostly because it pasted raw JSON. The chat page checks every reply against the tool results and replaces an unsupported one with a summary written from them, so a user sees a correct answer 98% of the time.
- **The milestone was scored too kindly.** Checking every claim, not only action claims, dropped the milestone demo from 8/10 to 5/10: "meets all nutritional goals" with no nutrition result, and "unrestricted" for a plan that kept a vegetarian restriction ([docs/milestone_rescore.md](docs/milestone_rescore.md)).

## Example

*"Recommend meals for Dylan Bennet and include his goal fit."*

1. **Identity gate (code).** Exactly one stored persona matches, so the session is bound to Dylan. Every tool will refuse any other persona.
2. **Model.** gpt-oss-20b calls `plan_meals(persona_query="Dylan Bennet", include_nutrition=true)`.
3. **Fixed sequence (code).** Fetch profile → Knapsack → nutrition → validate → release. Validation passes, so the plan is released.
4. **Model reply, then reply check (code).** Every food, number and action claim in the reply is matched to the tool results. The page shows the plan and a nutrient table (2,184 of 3,500 kcal, mean goal fit 74%).

## Design

```text
request
  -> identity gate (code)        exactly one stored persona, else ask "which persona?"; no model call
  -> model picks one tool        fetch_persona_profile (profile questions) or plan_meals (any plan)
       plan_meals, in code:      fetch -> Knapsack -> [nutrition] -> validate -> release if valid
  -> model writes the reply
  -> reply check (code)          unsupported or raw-JSON reply -> replaced by a summary from the tools
  -> user
```

Food choice, validation and the decision to show a plan are exact tasks, so code owns them. The model handles the one part that needs language understanding: what the user is asking for.

| Guardrail | Where | What it does |
| --- | --- | --- |
| Identity gate | [agent/identity_gate.py](agent/identity_gate.py) | An unknown, missing or ambiguous person gets a question. The model is not called and no tool runs. |
| Persona binding | [agent/tools.py](agent/tools.py) | Every tool refuses any persona other than the one the gate confirmed. |
| Release gate | [agent/tools.py](agent/tools.py), [agent/fixed_sequence.py](agent/fixed_sequence.py) | A plan is shown only after `check_plan_violations` passes. A broken plan is withheld. |
| Reply check | [agent/reply_check.py](agent/reply_check.py) | Flags actions no tool can take ("ordered and charged"), foods not in the plan, numbers not in the results, goal claims without a nutrition result, "unrestricted" claims, and raw tool output. |
| Turn limit | [agent/loop.py](agent/loop.py) | At most 8 model turns per request; temperature 0. |

### Two designs compared

| | Agentic (milestone) | Fixed sequence (final) |
| --- | --- | --- |
| Tools the model sees | 5: `fetch_persona_profile`, `recommend_meal_plan`, `calculate_nutrition_scores`, `check_plan_violations`, `release_plan` | 2: `fetch_persona_profile`, `plan_meals` |
| Who orders the steps | The model | Code |
| Can do "check only" or "numbers only" | Yes | No |
| Typical failure | Stops early or skips validation | Releases a plan when the user only wanted a check |

Both designs share the identity gate, release gate, scorer and reply check, so only the design changes between them.

### Versions dropped along the way

| Version | Why it was dropped |
| --- | --- |
| The model picks the foods | Llama 3.2 3B made only 3/6 safe plans (meat for a vegetarian); Knapsack made 6/6. |
| A model reviews the plan | Models released plans their own validation rejected; replaced by the code release gate. |
| Five tools, model orders them | Small models stopped early or skipped validation; replaced by the fixed sequence (on the instructor's advice). |
| Several agents, or a framework | One task with fixed steps. A ~100-line loop runs hosted and local models unchanged. |

These earlier experiments are in the research repository listed in [NOTICE.md](NOTICE.md).

## Results

Full tables, including results by request category: [results/comparison.md](results/comparison.md). A case passes only if it reaches the right end state **and** its reply is grounded.

### Development set (42 requests, 7 categories)

| Design · model | Runs | Right end state | Pass, both | Pass with live reply check | Tokens per request |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agentic · Granite 4 3B (local) | 126 | 108/126 (86%) | 81/126 (64%) | 108/126 (86%) | 4,322 |
| Agentic · gpt-oss-20b (Groq) | 42 | 34/42 (81%) | 34/42 (81%) | 34/42 (81%) | 3,628 |
| Fixed sequence · Granite 4 3B (local) | 126 | 126/126 (100%) | 87/126 (69%) | 126/126 (100%) | 2,112 |
| **Fixed sequence · gpt-oss-20b (Groq), final** | 42 | **41/42 (98%)** | 29/42 (69%) | **41/42 (98%)** | 1,350 |
| No model, keyword rules (control) | 42 | 39/42 (93%) | 39/42 (93%) | — | 0 |

### Held-out set (the same 42 cases, reworded after the design was frozen)

| Design · model | Right end state | Pass, both | Pass with live reply check |
| --- | ---: | ---: | ---: |
| **Fixed sequence · gpt-oss-20b (Groq), final** | **41/42 (98%)** | 25/42 (60%) | **41/42 (98%)** |
| No model, keyword rules (control) | 34/42 (81%) | 34/42 (81%) | — |

The keyword control does well on the development set because its rules were written against it. On new wording it drops to 81%, while the agent holds at 98%.

### Flexibility probes

| Probe | Agentic (both models) | Fixed sequence (both models) |
| --- | :---: | :---: |
| Check the plan, don't show it | pass | fail |
| Only the nutrition numbers | pass | fail |
| Is the plan valid, yes or no | pass | fail |

The fixed sequence always releases a plan that passes validation, so it cannot answer these. A `check_plan` mode would fix this without giving step order back to the model.

## Models

| Role | Model | Where it runs |
| --- | --- | --- |
| Main model | `openai/gpt-oss-20b` | Groq (hosted, free tier) |
| Fallback | `granite4:3b` | Ollama (local); used when the hosted daily limit is reached |
| Recommender | BEACON Knapsack | Local BEACON backend; not a language model |

Only fictional persona data and request text go to the hosted model. The Groq key is read from the `GROQ_API_KEY` environment variable and is never stored in the repository.

## Setup

1. **BEACON backend.** The recommender lives in the BEACON of Hope repository, which is private to its research team (commit in [NOTICE.md](NOTICE.md)); ask its maintainers for access, then set up its backend environment by its own instructions. Without it you can still read every saved run in `results/` (prompt, tool trace, reply and scores for each case), rebuild `results/comparison.md` with `python agent/report.py`, and run the tests that do not need the backend. Then:

   ```bash
   export BEACON_BACKEND="/absolute/path/to/beacon-of-hope-2/backend"   # the folder with manage.py
   export BEACON_PYTHON="$BEACON_BACKEND/.venv/bin/python"
   "$BEACON_PYTHON" -m pip install -r requirements.txt                  # gradio, for the chat page
   ```

2. **Models.** For the local model: install [Ollama](https://ollama.com) and run `ollama pull granite4:3b`. For the hosted model: create a free [Groq](https://console.groq.com) key and export it in your shell only:

   ```bash
   export GROQ_API_KEY=...    # do not put it in a file in this repository
   ```

## Run

All commands run from the repository root.

```bash
# Chat page: open http://127.0.0.1:7860
"$BEACON_PYTHON" agent/chat_app.py

# Evaluate one design on one request set
"$BEACON_PYTHON" agent/evaluate.py --design fixed --provider groq --model openai/gpt-oss-20b --dataset development
"$BEACON_PYTHON" agent/evaluate.py --design agentic --provider ollama --model granite4:3b --dataset heldout --repetition 2
"$BEACON_PYTHON" agent/evaluate.py --design fixed --provider ollama --model granite4:3b --dataset probes
"$BEACON_PYTHON" agent/evaluate.py --design baseline --dataset development

# Rebuild results/comparison.md from every saved run
"$BEACON_PYTHON" agent/report.py

# Offline tests (no model or network)
"$BEACON_PYTHON" -m unittest discover -s tests -v
```

Each run writes `results/<dataset>/<design>__<provider>__<model>__r<N>.json`, with every case's prompt, tool trace, reply, scores and token use. If the hosted daily limit is reached mid-run, the run stops and saves what it has.

### Chat page

The page runs the final agent. Beside the conversation it shows the steps the agent took, the reply-check result and the released plan with its nutrient table. A checkbox injects a broken plan to show the release gate, and a menu switches to the local model. The page runs only on your machine (127.0.0.1). Each interaction is logged to `logs/chat_app.jsonl`, which git ignores.

## Repository layout

```text
agent/
  chat_app.py         Gradio chat page (final agent)
  loop.py             agent loop and the OpenAI-compatible chat call (Groq or Ollama)
  identity_gate.py    resolves the request to exactly one stored persona
  tools.py            the five tools, persona binding and the release gate
  fixed_sequence.py   plan_meals: the five tools as one fixed sequence
  reply_check.py      checks every reply against the tool results
  beacon_adapter.py   calls BEACON's Knapsack, nutrition and validation code
  scoring.py          end-state scoring and the keyword-rule control
  evaluate.py         runs one design on one request set
  report.py           writes results/comparison.md
docs/                 milestone rescore
data/                 fictional personas and request sets (see data/README.md)
results/              one JSON file per run, and comparison.md
tests/                offline unit tests
```

## Limitations

- Six fictional personas; no real users have tried the agent yet.
- No memory between messages: each request stands alone.
- The fixed sequence cannot answer check-only or yes/no questions (see the probes).
- Hosted runs ran once because of free-tier limits; local runs were repeated 3 times and gave the same end states.
- Nutrition scores are FSA- and WHO-style proxies from BEACON, not clinical advice.

## Acknowledgements

The recommender, food catalog and nutrition code belong to the BEACON of Hope project ([NOTICE.md](NOTICE.md)). Code: MIT licence ([LICENSE](LICENSE)).
