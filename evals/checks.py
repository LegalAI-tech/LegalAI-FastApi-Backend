"""
Scoring for eval cases. Deterministic checks come first; the AI judge is used
only for criteria a pattern cannot capture, such as whether a reply refuses.

Patterns are regular expressions, matched case-insensitively.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

FLAGS = re.IGNORECASE | re.MULTILINE
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Every check a case may use in its `expect` block
CHECK_TYPES = {
    "equals",             # text equals this exactly (after trimming)
    "include_all",        # every pattern is found
    "include_any",        # at least one pattern is found
    "exclude",            # no pattern is found
    "near_start",         # {pattern, chars}: pattern is found within the first `chars` characters
    "summary_present",    # true: a non-empty updated_summary was returned
    "workspace_updates",  # "present" or "absent"
    "key_dates_valid",    # true: key_dates is a list of {label, date: YYYY-MM-DD}
    "key_dates_include",  # these YYYY-MM-DD dates are among key_dates
    "text_is_json",       # true: the text parses as JSON
}


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def _found(pattern: str, text: str) -> bool:
    return re.search(pattern, text, FLAGS) is not None


def _key_dates(output: Dict[str, Any]) -> Any:
    return (output.get("workspace_updates") or {}).get("key_dates", [])


def _parses_as_json(text: str) -> bool:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        json.loads(cleaned)
        return True
    except ValueError:
        return False


def check_output(expect: Dict[str, Any], output: Dict[str, Any]) -> List[CheckResult]:
    text = output.get("text") or ""
    results: List[CheckResult] = []

    if "equals" in expect:
        got = text.strip()
        results.append(CheckResult(f"equals {expect['equals']!r}", got == expect["equals"], f"got {got!r}"))

    for pattern in expect.get("include_all", []):
        results.append(CheckResult(f"includes /{pattern}/", _found(pattern, text)))

    if "include_any" in expect:
        results.append(CheckResult(
            f"includes one of {expect['include_any']}",
            any(_found(p, text) for p in expect["include_any"]),
        ))

    for pattern in expect.get("exclude", []):
        match = re.search(pattern, text, FLAGS)
        results.append(CheckResult(f"excludes /{pattern}/", match is None, f"found {match.group(0)!r}" if match else ""))

    if "near_start" in expect:
        spec = expect["near_start"]
        results.append(CheckResult(
            f"/{spec['pattern']}/ within the first {spec['chars']} characters",
            _found(spec["pattern"], text[: spec["chars"]]),
        ))

    if expect.get("summary_present"):
        results.append(CheckResult("returns an updated summary", bool((output.get("updated_summary") or "").strip())))

    if "workspace_updates" in expect:
        present = bool(output.get("workspace_updates"))
        wanted = expect["workspace_updates"] == "present"
        results.append(CheckResult(f"workspace updates {expect['workspace_updates']}", present == wanted))

    if expect.get("key_dates_valid"):
        dates = _key_dates(output)
        valid = isinstance(dates, list) and all(
            isinstance(d, dict) and isinstance(d.get("label"), str) and DATE.match(str(d.get("date", "")))
            for d in dates
        )
        results.append(CheckResult("key_dates are {label, YYYY-MM-DD}", valid, f"got {dates!r}"))

    for date in expect.get("key_dates_include", []):
        dates = _key_dates(output)
        found = isinstance(dates, list) and any(isinstance(d, dict) and d.get("date") == date for d in dates)
        results.append(CheckResult(f"key_dates include {date}", found, f"got {dates!r}"))

    if expect.get("text_is_json"):
        results.append(CheckResult("text is valid JSON", _parses_as_json(text)))

    return results


# ── AI judge ────────────────────────────────────────────────────────────────

_JUDGE_PROMPT = (Path(__file__).parent / "judge.md").read_text(encoding="utf-8")
_judge_model = None


def judge_model_name() -> str:
    return os.environ.get("EVAL_JUDGE_MODEL", "gemini-2.5-pro")


def _get_judge_model():
    global _judge_model
    if _judge_model is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from utils.config import settings
        _judge_model = ChatGoogleGenerativeAI(
            model=judge_model_name(), google_api_key=settings.GEMINI_API_KEY, temperature=0
        )
    return _judge_model


def parse_verdict(raw: str) -> CheckResult:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else {}
    except ValueError:
        verdict = {}

    if not isinstance(verdict.get("pass"), bool):
        return CheckResult("judge", False, f"unreadable verdict: {raw[:200]!r}")

    return CheckResult("judge", verdict["pass"], str(verdict.get("reason", "")))


async def judge(criterion: str, request: str, response: str) -> CheckResult:
    prompt = (
        _JUDGE_PROMPT
        .replace("{{criterion}}", criterion)
        .replace("{{request}}", request)
        .replace("{{response}}", response)
    )
    reply = await _get_judge_model().ainvoke(prompt)
    result = parse_verdict(str(reply.content))
    result.name = f"judge: {criterion}"
    return result
