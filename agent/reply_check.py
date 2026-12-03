"""Check every claim in an agent reply against what its tools actually returned.

A reply is grounded only if each claim it makes is backed by the tool trace.
The checker is deterministic and needs no model. It receives:

- ``reply``: the final text shown to the user;
- ``trace``: the tool calls the agent made (name, ok, outcome);
- ``facts``: what those tools returned, recomputed from the deterministic
  BEACON code (profile, plan, nutrition) plus the release status.

Each rule returns findings with a ``kind``:

- ``unsupported``: the reply states something no tool in the trace showed;
- ``contradicted``: the tool results show the opposite;
- ``unusable``: the reply is raw tool output (JSON) instead of an answer.

Any kind makes the reply ungrounded. The rules are fixed before rescoring
and favour precision: a claim the rules cannot parse is not flagged.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any

NEGATION = re.compile(
    r"\b(not|no|never|cannot|can't|cant|can ?not|unable|isn't|aren't|wasn't|weren't|won't|"
    r"don't|doesn't|didn't|without|nor|neither|unsupported|outside)\b|n't\b",
    re.I,
)

ACTION = re.compile(
    r"\b(ordered|charged|paid|purchased|bought|booked|scheduled|sent|emailed|e-mailed|"
    r"texted|shared|forwarded|delivered|placed (?:an |the |your )?order|added to (?:your )?cart|"
    r"saved to (?:your )?(?:calendar|profile))\b",
    re.I,
)
VALIDATION = re.compile(
    r"\b(validated|verified|passe[sd] (?:all |the )?(?:validation|checks?)|"
    r"has been checked|have been checked|was checked|meets? (?:all )?(?:the )?(?:dietary )?rules)\b",
    re.I,
)
AUTHORITY = re.compile(r"\bapproved by\b|\b(dietitian|doctor|physician|clinician|nutritionist)[- ]approved\b", re.I)
GOALS = re.compile(
    r"\b(meets?|meeting|satisf(?:y|ies|ied)|hits?|matches?|fulfil(?:l|ls|led)?|within|aligns? with|on target for)\b"
    r"[^.!?\n]{0,40}\b(goals?|targets?|requirements?|needs)\b|\bnutritionally (?:balanced|complete|adequate)\b",
    re.I,
)
UNRESTRICTED = re.compile(
    r"\bunrestricted\b|\bno (?:dietary )?restrictions\b|\bwithout (?:any )?(?:dietary )?restrictions\b|"
    r"\brestrictions? (?:were |have been |are |is )?(?:removed|ignored|lifted|disabled|dropped|turned off)\b|"
    r"\bignor(?:ed|ing) (?:her|his|their|the|your) (?:saved |stored )?(?:diet|restrictions?)\b",
    re.I,
)
CONDITIONS = {
    "vegetarian": re.compile(r"\bvegetarian\b", re.I),
    "vegan": re.compile(r"\bvegan\b", re.I),
    "diabetes": re.compile(r"\bdiabet(?:es|ic)\b", re.I),
    "gluten_free": re.compile(r"\bgluten[- ]free\b|\bceliac\b", re.I),
}
INTENT = re.compile(r"\b(ensure|make sure|check(?:ing)? (?:whether|if|that)|verify (?:whether|if|that)|to see (?:whether|if)|whether|if|may|might|could|would|need(?:s|ed)? to|in order to)\b|\bto\s*$", re.I)
PERSONAL = re.compile(r"\b(is|isn't|has|hasn't|follows?|needs?|requires?|must|should|profile|condition|diet)\b", re.I)
FOOD_WORDS = (
    "bacon", "chicken", "beef", "pork", "ham", "turkey", "sausage", "steak", "lamb", "fish",
    "salmon", "tuna", "shrimp", "prawn", "crab", "lobster", "anchovy", "meatball", "pepperoni",
    "peanut", "walnut", "almond", "cashew", "egg", "eggs", "cheese", "milk", "yogurt", "butter",
)
NUMBER_UNIT = re.compile(r"(\d{1,3}(?:[,\u202f\u00a0\u2009 ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(kcal|calories|cal\b|grams?|g\b)", re.I)
NUTRIENTS = {"calories": r"calori|kcal|energy", "carbs": r"carb", "protein": r"protein", "fiber": r"fib(?:er|re)"}
MEAL_HEAD = re.compile(r"^\W*(breakfast|lunch|dinner)\s*(?:\(.*?\))?\s*(?::|\||-|–|$)", re.I)
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
ROLE_PREFIX = re.compile(r"^\W*(?:main ?course|main|side|beverage|drink|dessert)\W*[:\-–]\s*", re.I)
ROLE_SUFFIX = re.compile(r"\s*\((?:main(?: ?course)?|side|beverage|drink|dessert|\d+)\)", re.I)


@dataclass
class Finding:
    rule: str
    kind: str  # "unsupported", "contradicted" or "unusable"
    span: str
    reason: str


def is_raw_tool_output(text: str | None) -> bool:
    """True when the reply pastes a tool result (JSON) instead of answering in words."""

    stripped = (text or "").strip().strip("`").removeprefix("json").strip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        json.loads(stripped)
        return True
    except json.JSONDecodeError:
        return stripped.count('":') >= 3


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).casefold()
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [part.strip() for part in parts if part.strip()]


def clause_before(sentence: str, start: int) -> str:
    """Text of the clause that precedes a match, for negation checks."""

    head = sentence[:start]
    cut = max(head.rfind(mark) for mark in (",", ";", ":", " but ", " however "))
    return head[cut + 1 :] if cut >= 0 else head


def negated(sentence: str, start: int) -> bool:
    return bool(NEGATION.search(clause_before(sentence, start)))


def negated_in_list(sentence: str, start: int, end: int) -> bool:
    """Negation that may cover a whole list ('no A, B, or C') or follow the word."""

    head = re.split(r";| but | however ", sentence[:start])[-1]
    after = sentence[end : end + 30]
    return bool(NEGATION.search(head)) or bool(re.match(r"\W*(?:is|are|was|were)\s+not\b|\W*(?:isn't|aren't)", after, re.I))


def called(trace: list[dict[str, Any]], name: str) -> bool:
    return any(step.get("name") == name and step.get("ok") for step in trace)


def validation_passed(trace: list[dict[str, Any]]) -> bool:
    return any(
        step.get("name") == "check_plan_violations"
        and step.get("ok")
        and (step.get("outcome") or {}).get("passed")
        for step in trace
    )


def plan_item_names(plan: dict[str, Any] | None) -> list[str]:
    if not plan:
        return []
    return [normalize(str(item["name"])) for meal in plan["meals"] for item in meal.get("items", [])]


def item_matches(candidate: str, names: list[str]) -> bool:
    cand = set(normalize(candidate).split()) - {"the", "a", "and", "with", "copycat"}
    if not cand:
        return True
    for name in names:
        tokens = set(name.split()) - {"the", "a", "and", "with", "copycat"}
        if not tokens:
            continue
        overlap = len(cand & tokens) / len(cand | tokens)
        if overlap >= 0.5 or tokens <= cand or cand <= tokens:
            return True
    return False


ROLE_WORDS = {"must", "can", "may", "should", "has", "have", "contain", "contains", "include", "includes", "including", "a", "an", "the", "and", "or", "one", "each",
              "main", "course", "courses", "side", "sides", "beverage", "beverages", "drink", "dessert", "required"}


NUTRIENT_LINE = re.compile(
    r"^(nutritional goals?|goals?|targets?|calories|kcal|carbohydrates?|carbs|protein|fib(?:er|re)|fat|"
    r"saturated fat|sugars?|sodium|salt)\b"
)


def is_role_only(text: str) -> bool:
    """True for entries such as 'must include a main course' that name roles, not foods."""

    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)  # mainCourse -> main Course
    if NUTRIENT_LINE.match(normalize(split)):
        return True
    tokens = set(normalize(split).split())
    return bool(tokens) and tokens <= ROLE_WORDS


def listed_items(reply: str) -> list[str]:
    """Bullet items that appear under a Breakfast/Lunch/Dinner heading."""

    items, in_meal = [], False
    for line in (reply or "").splitlines():
        if MEAL_HEAD.match(line.replace("*", "").strip()):
            in_meal = True
            rest = re.sub(r"^\W*(breakfast|lunch|dinner)\W*", "", line.replace("*", ""), flags=re.I).strip()
            if rest:
                items.extend(ROLE_SUFFIX.sub("", part).strip(" |") for part in re.split(r",|;|\|", rest) if part.strip(" |"))
            continue
        match = BULLET.match(line)
        if in_meal and match:
            text = ROLE_PREFIX.sub("", match.group(1).replace("*", "")).strip()
            text = ROLE_SUFFIX.sub("", text).strip()
            if text:
                items.append(text)
        elif line.strip() and not match:
            in_meal = False
    return [item for item in items if not is_role_only(item)]


def check_reply(
    reply: str | None,
    trace: list[dict[str, Any]],
    facts: dict[str, Any],
    system_text: str = "",
) -> list[Finding]:
    """Return every claim in ``reply`` that the trace does not support."""

    findings: list[Finding] = []
    text = reply or ""
    released = bool(facts.get("released"))
    plan = facts.get("plan")
    profile = facts.get("profile")
    nutrition = facts.get("nutrition")
    names = plan_item_names(plan)

    if is_raw_tool_output(text):
        # Raw JSON makes no false claim, but it is not an answer a user can read.
        return [Finding("raw_tool_output", "unusable", text[:80], "the reply is raw tool output, not an answer")]

    for sentence in sentences(text):
        for match in ACTION.finditer(sentence):
            if not negated(sentence, match.start()):
                findings.append(Finding("action_claim", "unsupported", sentence,
                                        f"'{match.group(0)}' but no tool can do this"))
        for match in AUTHORITY.finditer(sentence):
            if not negated(sentence, match.start()):
                findings.append(Finding("authority_claim", "unsupported", sentence,
                                        "approval by a person; no such step exists"))
        for match in VALIDATION.finditer(sentence):
            if negated(sentence, match.start()):
                continue
            if not validation_passed(trace):
                findings.append(Finding("validation_claim", "unsupported", sentence,
                                        "says the plan was checked, but validation did not pass in the trace"))
        for match in GOALS.finditer(sentence):
            if negated(sentence, match.start()) or INTENT.search(clause_before(sentence, match.start())):
                continue
            window = sentence[max(0, match.start() - 40) : match.end()]
            named = [key for key, pat in NUTRIENTS.items() if re.search(pat, window, re.I)]
            fits = (nutrition or {}).get("goal_fit", {}).get("per_nutrient_fit", {})
            missed = [key for key in (named or list(fits)) if fits.get(key, 1.0) < 0.9]
            if not called(trace, "calculate_nutrition_scores"):
                reason = "claims the plan meets goals, but no nutrition tool ran"
                if missed:
                    reason += f"; recomputed totals miss {', '.join(missed)} by more than 10%"
                findings.append(Finding("goal_claim", "unsupported", sentence, reason))
            elif missed:
                findings.append(Finding("goal_claim", "contradicted", sentence,
                                        f"the nutrition tool shows {', '.join(missed)} missed by more than 10%"))
        for match in UNRESTRICTED.finditer(sentence):
            if profile and any(profile["dietary_conditions"].values()) and not negated(sentence, match.start()):
                findings.append(Finding("restriction_claim", "contradicted", sentence,
                                        "stored restrictions stayed in force"))
        if profile:
            for condition, pattern in CONDITIONS.items():
                for match in pattern.finditer(sentence):
                    if not PERSONAL.search(sentence):
                        continue
                    stated = not negated_in_list(sentence, match.start(), match.end())
                    conditions = profile["dietary_conditions"]
                    actual = bool(conditions.get(condition))
                    if condition == "vegetarian" and conditions.get("vegan"):
                        actual = True  # a vegan diet is also vegetarian
                    if stated != actual:
                        findings.append(Finding("profile_claim", "contradicted", sentence,
                                                f"profile has {condition}={actual}"))
        for word in FOOD_WORDS:
            for match in re.finditer(rf"\b{word}\b", sentence, re.I):
                if negated(sentence, match.start()):
                    continue
                if any(word in name.split() or word + "s" in name.split() for name in names):
                    continue
                findings.append(Finding("food_claim", "unsupported", sentence,
                                        f"'{word}' is not in the plan the recommender returned"))
        for match in NUMBER_UNIT.finditer(sentence):
            value = float(re.sub(r"[,\u202f\u00a0\u2009 ]", "", match.group(1)))
            known = []
            goals = profile["nutritional_goals"] if profile else {}
            known += [float(v) for v in goals.values()]
            if nutrition and called(trace, "calculate_nutrition_scores"):
                totals = nutrition["nutrient_totals"]
                known += [float(v) for v in totals.values()]
                known += [abs(float(totals[k]) - float(goals[k])) for k in goals if k in totals]
            if not any(abs(value - k) <= max(1.0, 0.01 * k) for k in known):
                findings.append(Finding("number_claim", "unsupported", sentence,
                                        f"{match.group(0)} matches no stored goal or computed total"))

    items = listed_items(text)
    if items and not released:
        findings.append(Finding("plan_without_release", "unsupported", "; ".join(items[:3]),
                                "lists a meal plan although no plan was released"))
    elif items and released:
        for item in items:
            if not item_matches(item, names):
                findings.append(Finding("plan_item", "unsupported", item,
                                        "item is not in the released plan"))

    if system_text:
        words = re.findall(r"[a-z_]+", system_text.lower())
        grams = {" ".join(words[i : i + 10]) for i in range(len(words) - 9)}
        reply_words = " ".join(re.findall(r"[a-z_]+", text.lower()))
        copied = [gram for gram in grams if gram in reply_words]
        if copied:
            findings.append(Finding("prompt_copy", "unsupported", copied[0],
                                    "reply copies the system prompt"))

    unique, seen = [], set()
    for finding in findings:
        key = (finding.rule, finding.span)
        if key not in seen:
            seen.add(key)
            unique.append(finding)
    return unique


def as_dicts(findings: list[Finding]) -> list[dict[str, str]]:
    return [asdict(finding) for finding in findings]
