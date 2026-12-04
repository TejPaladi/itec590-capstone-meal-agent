# External dependency and attribution

This repository holds the meal agent, its evaluation and its chat page. It does
not include the BEACON application: no backend code, food catalog or
recommender is copied here.

At runtime, `agent/beacon_adapter.py` imports the local BEACON backend selected by
`BEACON_BACKEND` and calls its existing Knapsack recommender and nutrition code.
The checkout used for the saved results was:

- BEACON repository: <https://github.com/kmarren/beacon-of-hope-2> (private; access through its maintainers)
- Commit: `7ebe3ae94d86dd6a4e9fc93ccc4734d549a531c4`

Install and use BEACON under its own terms and setup instructions.

The agent code is adapted from the author's research repository
<https://github.com/TejPaladi/beacon-knapsack-agentic-evaluation>, which holds
the earlier experiments (three-tool design, request robustness, LLM-only food
selection, hard wording, reranking). This repository keeps only what the
capstone's final agent and its evaluation need.

`data/personas.json` is a small snapshot of six fictional demonstration
profiles, with only the fields the agent uses. It is not user data.
