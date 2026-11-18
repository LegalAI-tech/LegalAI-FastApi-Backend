"""
Run the eval cases against the live model and compare with the baseline.

    python -m evals.run                     all cases
    python -m evals.run --only routing      one category (a file in evals/cases/)
    python -m evals.run --check             validate the case files only; no model calls
    python -m evals.run --no-judge          skip criteria graded by the AI judge
    python -m evals.run --smoke             one case per target, no judge (for CI)
    python -m evals.run --save-baseline     record this run as the new baseline

Exit codes: 0 ok, 1 a case that passed in the baseline now fails (or, with
--smoke, any case errors), 2 setup error.
"""

import argparse
import asyncio
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from evals.checks import CHECK_TYPES, check_output, judge, judge_model_name
from evals.targets import REQUIRED_INPUT, TARGETS, request_text

EVALS_DIR = Path(__file__).parent
CASES_DIR = EVALS_DIR / "cases"
FIXTURES_DIR = EVALS_DIR / "fixtures"
RESULTS_DIR = EVALS_DIR / "results"
BASELINE_PATH = EVALS_DIR / "baseline.json"


class CaseError(ValueError):
    pass


# ── Loading and validation ──────────────────────────────────────────────────

def load_cases(only: Optional[str] = None) -> List[Dict[str, Any]]:
    cases, errors, seen = [], [], set()

    for path in sorted(CASES_DIR.glob("*.yaml")):
        if only and path.stem != only:
            continue

        for case in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            case = dict(case)
            case["category"] = path.stem
            case["input"] = dict(case.get("input") or {})

            if "document_file" in case["input"]:
                fixture = FIXTURES_DIR / case["input"].pop("document_file")
                if fixture.exists():
                    case["input"]["document"] = fixture.read_text(encoding="utf-8")
                else:
                    errors.append(f"{case.get('id')}: fixture {fixture.name} not found")

            errors.extend(validate_case(case, seen))
            seen.add(case.get("id"))
            cases.append(case)

    if only and not cases:
        errors.append(f"No cases in category '{only}'")
    if errors:
        raise CaseError("\n".join(errors))

    return cases


def validate_case(case: Dict[str, Any], seen: set) -> List[str]:
    case_id = case.get("id") or "<missing id>"
    errors = []

    if not case.get("id"):
        errors.append(f"{case_id}: missing id")
    elif case["id"] in seen:
        errors.append(f"{case_id}: duplicate id")

    target = case.get("target")
    if target not in TARGETS:
        errors.append(f"{case_id}: unknown target {target!r}")
    else:
        missing = REQUIRED_INPUT[target] - case["input"].keys()
        if missing:
            errors.append(f"{case_id}: input is missing {sorted(missing)}")

    expect = case.get("expect") or {}
    unknown = set(expect) - CHECK_TYPES
    if unknown:
        errors.append(f"{case_id}: unknown checks {sorted(unknown)}")
    if not expect and not case.get("judge"):
        errors.append(f"{case_id}: needs at least one check or a judge criterion")
    if "smoke" in case and not isinstance(case["smoke"], bool):
        errors.append(f"{case_id}: smoke must be true or false")
    if case.get("smoke") and not expect:
        errors.append(f"{case_id}: smoke cases run without the judge, so they need checks")

    patterns = list(expect.get("include_all", [])) + list(expect.get("include_any", [])) + list(expect.get("exclude", []))
    if "near_start" in expect:
        patterns.append(expect["near_start"].get("pattern", ""))
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as e:
            errors.append(f"{case_id}: bad pattern /{pattern}/: {e}")

    return errors


# ── Running ─────────────────────────────────────────────────────────────────

async def run_case(case: Dict[str, Any], *, use_judge: bool, retries: int = 2) -> Dict[str, Any]:
    target = TARGETS[case["target"]]
    output, error = {"text": ""}, None

    for attempt in range(retries + 1):
        try:
            output, error = await target(case["input"]), None
            break
        except Exception as e:  # noqa: BLE001 - any failure is recorded against the case
            error = f"{type(e).__name__}: {e}"
            if attempt < retries:
                await asyncio.sleep(2 ** attempt)

    checks = [] if error else check_output(case.get("expect") or {}, output)

    if not error and use_judge and case.get("judge"):
        try:
            checks.append(await judge(case["judge"], request_text(case["input"]), output.get("text", "")))
        except Exception as e:  # noqa: BLE001
            error = f"judge failed: {type(e).__name__}: {e}"

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": error is None and all(c.passed for c in checks),
        "error": error,
        "failed_checks": [{"check": c.name, "detail": c.detail} for c in checks if not c.passed],
        "output": output,
    }


async def run_all(cases: List[Dict[str, Any]], *, use_judge: bool, concurrency: int) -> List[Dict[str, Any]]:
    semaphore = asyncio.Semaphore(concurrency)

    async def guarded(case):
        async with semaphore:
            return await run_case(case, use_judge=use_judge)

    return await asyncio.gather(*[guarded(case) for case in cases])


# ── Reporting ───────────────────────────────────────────────────────────────

def summarise(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_category = defaultdict(lambda: {"passed": 0, "total": 0})
    for result in results:
        by_category[result["category"]]["total"] += 1
        by_category[result["category"]]["passed"] += int(result["passed"])

    passed = sum(int(r["passed"]) for r in results)
    return {
        "passed": passed,
        "total": len(results),
        "categories": dict(sorted(by_category.items())),
        "cases": {r["id"]: r["passed"] for r in results},
    }


def compare(summary: Dict[str, Any], baseline: Optional[Dict[str, Any]]) -> Dict[str, List[str]]:
    if not baseline:
        return {"regressions": [], "improvements": []}

    before = baseline.get("cases", {})
    now = summary["cases"]
    return {
        "regressions": sorted(i for i, ok in now.items() if before.get(i) is True and not ok),
        "improvements": sorted(i for i, ok in now.items() if before.get(i) is False and ok),
    }


def print_report(results, summary, changes) -> None:
    print(f"\n{'Category':28} Passed")
    for name, counts in summary["categories"].items():
        print(f"  {name:26} {counts['passed']:>3} / {counts['total']}")
    print(f"  {'TOTAL':26} {summary['passed']:>3} / {summary['total']}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\nFailures:")
    for result in failures:
        print(f"\n  {result['id']}")
        if result["error"]:
            print(f"    error: {result['error']}")
        for failed in result["failed_checks"]:
            detail = f" ({failed['detail']})" if failed["detail"] else ""
            print(f"    - {failed['check']}{detail}")
        text = (result["output"].get("text") or "").strip().replace("\n", " ")
        if text:
            print(f"    output: {text[:240]}{'...' if len(text) > 240 else ''}")

    for label in ("regressions", "improvements"):
        if changes[label]:
            print(f"\n{label.capitalize()} against the baseline: {', '.join(changes[label])}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="run one category, e.g. routing")
    parser.add_argument("--check", action="store_true", help="validate the case files and exit")
    parser.add_argument("--no-judge", action="store_true", help="skip AI-judged criteria")
    parser.add_argument("--smoke", action="store_true", help="one case per target, no judge")
    parser.add_argument("--save-baseline", action="store_true", help="save this run as the baseline")
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args(argv)

    # Hindi and other non-Latin output must not crash the report on a non-UTF-8 console
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    try:
        cases = load_cases(args.only)
    except CaseError as e:
        print(f"Invalid eval cases:\n{e}", file=sys.stderr)
        return 2

    if args.smoke:
        cases = [c for c in cases if c.get("smoke")]

    judged = sum(1 for c in cases if c.get("judge"))
    print(f"{len(cases)} cases ({judged} with a judge criterion)")
    if args.check:
        return 0

    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set; evals call the live model.", file=sys.stderr)
        return 2
    # Settings require these, but no eval target uses Hugging Face
    for name in ("HF_SPACE_API_URL", "HF_SPACE_API_KEY", "HF_USERNAME", "HF_WRITE_TOKEN"):
        os.environ.setdefault(name, "unused-in-evals")

    use_judge = not (args.no_judge or args.smoke)
    if use_judge and judged:
        print(f"Judge model: {judge_model_name()}")
    if not use_judge:
        # A case graded only by the judge would otherwise pass with no checks at all
        judge_only = [c["id"] for c in cases if not c.get("expect")]
        cases = [c for c in cases if c.get("expect")]
        print(f"Skipping {len(judge_only)} judge-only cases")

    results = asyncio.run(run_all(cases, use_judge=use_judge, concurrency=args.concurrency))
    summary = summarise(results)
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8")) if BASELINE_PATH.exists() else None
    changes = compare(summary, baseline)

    print_report(results, summary, changes)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_record = {"run_at": stamp, "judge": use_judge, "only": args.only, "smoke": args.smoke, **summary, "results": results}
    RESULTS_DIR.mkdir(exist_ok=True)
    result_path = RESULTS_DIR / f"{stamp}.json"
    result_path.write_text(json.dumps(run_record, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results: {result_path}")

    if args.save_baseline:
        if args.only or args.smoke or not use_judge:
            print("Not saving a baseline from a partial run (--only, --smoke or --no-judge).", file=sys.stderr)
            return 2
        BASELINE_PATH.write_text(json.dumps({"saved_at": stamp, **summary}, indent=1), encoding="utf-8")
        print(f"Baseline saved: {BASELINE_PATH}")

    # A smoke run is there to catch broken wiring, so any error fails it
    errored = args.smoke and any(r["error"] for r in results)
    return 1 if changes["regressions"] or errored else 0


if __name__ == "__main__":
    sys.exit(main())
