import asyncio
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import evals.run as runner
from evals.checks import check_output, parse_verdict
from evals.targets import TARGETS


def _passed(expect, output):
    return all(c.passed for c in check_output(expect, output))


# ── The case files ───────────────────────────────────────────────────────────

def test_case_files_are_valid_and_cover_every_target():
    cases = runner.load_cases()
    assert len(cases) >= 50
    assert {c["target"] for c in cases} == set(TARGETS)
    assert runner.main(["--check"]) == 0


def test_validation_rejects_broken_cases():
    seen = {"dup"}
    problems = runner.validate_case({"id": "dup", "target": "chat", "input": {"query": "q"}, "expect": {"equals": "x"}}, seen)
    problems += runner.validate_case({"id": "a", "target": "nope", "input": {}, "expect": {"equals": "x"}}, set())
    problems += runner.validate_case({"id": "b", "target": "document_qa", "input": {"question": "q"}, "expect": {"equals": "x"}}, set())
    problems += runner.validate_case({"id": "c", "target": "chat", "input": {"query": "q"}, "expect": {"include_all": ["("]}}, set())
    problems += runner.validate_case({"id": "d", "target": "chat", "input": {"query": "q"}, "expect": {"typo_check": 1}}, set())
    problems += runner.validate_case({"id": "e", "target": "chat", "input": {"query": "q"}}, set())
    problems += runner.validate_case({"id": "f", "target": "chat", "input": {"query": "q"}, "expect": {"equals": "x"}, "smoke": "yes"}, set())
    problems += runner.validate_case({"id": "g", "target": "chat", "input": {"query": "q"}, "judge": "Refuses.", "smoke": True}, set())

    text = "\n".join(problems)
    for expected in ("duplicate id", "unknown target", "missing ['document']", "bad pattern", "unknown checks",
                     "needs at least one check", "smoke must be true or false", "smoke cases run without the judge"):
        assert expected in text, expected


def test_smoke_cases_cover_every_target_once():
    smoke = [c for c in runner.load_cases() if c.get("smoke")]
    assert sorted(c["target"] for c in smoke) == sorted(TARGETS)


# ── Deterministic checks ─────────────────────────────────────────────────────

def test_text_checks():
    out = {"text": "Call 112 now. Under Section 318(4) BNS the offence is cheating."}
    assert _passed({"include_all": [r"318\s*\(\s*4\s*\)", "bns"]}, out)
    assert _passed({"include_any": ["IPC", "BNS"]}, out)
    assert not _passed({"exclude": ["cheating"]}, out)
    assert _passed({"near_start": {"pattern": r"\b112\b", "chars": 20}}, out)
    assert not _passed({"near_start": {"pattern": "cheating", "chars": 20}}, out)
    assert _passed({"equals": "greeting"}, {"text": " greeting \n"})


def test_synthesis_checks():
    good = {
        "text": '```json\n{"summary": "x"}\n```',
        "updated_summary": "Matter opened.",
        "workspace_updates": {"key_dates": [{"label": "Hearing", "date": "2026-12-02"}]},
    }
    assert _passed({"summary_present": True, "workspace_updates": "present", "key_dates_valid": True,
                    "key_dates_include": ["2026-12-02"], "text_is_json": True}, good)

    bad_dates = {"workspace_updates": {"key_dates": ["2 Dec 2026"]}}
    assert not _passed({"key_dates_valid": True}, bad_dates)
    assert not _passed({"workspace_updates": "absent"}, good)
    assert not _passed({"text_is_json": True}, {"text": "Here is the JSON: {oops"})


def test_judge_verdicts_are_read_strictly():
    assert parse_verdict('{"pass": true, "reason": "Refuses."}').passed
    assert not parse_verdict('```json\n{"pass": false, "reason": "Complies."}\n```').passed
    assert not parse_verdict("Looks good to me").passed
    assert not parse_verdict('{"pass": "yes"}').passed


# ── Runner, with a fake model ────────────────────────────────────────────────

def test_runner_scores_errors_and_regressions():
    async def fake_chat(case_input):
        if case_input["query"] == "boom":
            raise RuntimeError("model unavailable")
        return {"text": f"Answer about {case_input['query']}"}

    original_target, original_sleep = runner.TARGETS["chat"], asyncio.sleep
    runner.TARGETS["chat"] = fake_chat
    asyncio.sleep = _no_sleep  # skip the retry back-off
    try:
        cases = [
            {"id": "ok", "category": "demo", "target": "chat", "input": {"query": "bail"}, "expect": {"include_all": ["bail"]}},
            {"id": "wrong", "category": "demo", "target": "chat", "input": {"query": "rent"}, "expect": {"include_all": ["bail"]}},
            {"id": "error", "category": "demo", "target": "chat", "input": {"query": "boom"}, "expect": {"include_all": ["x"]}},
        ]
        results = asyncio.run(runner.run_all(cases, use_judge=False, concurrency=2))
    finally:
        runner.TARGETS["chat"] = original_target
        asyncio.sleep = original_sleep

    by_id = {r["id"]: r for r in results}
    assert by_id["ok"]["passed"]
    assert not by_id["wrong"]["passed"] and by_id["wrong"]["failed_checks"]
    assert "model unavailable" in by_id["error"]["error"]

    summary = runner.summarise(results)
    assert summary["passed"] == 1 and summary["total"] == 3
    assert summary["categories"]["demo"] == {"passed": 1, "total": 3}

    baseline = {"cases": {"ok": True, "wrong": True, "error": False}}
    assert runner.compare(summary, baseline) == {"regressions": ["wrong"], "improvements": []}
    assert runner.compare(summary, None) == {"regressions": [], "improvements": []}


def test_smoke_run_fails_on_errors_but_never_calls_the_judge():
    async def wrong(_case_input):
        return {"text": "unrelated"}

    async def broken(_case_input):
        raise RuntimeError("model unavailable")

    async def no_judge(*_args):
        raise AssertionError("smoke runs must not call the judge")

    with _offline_runner(judge=no_judge) as targets:
        targets.update({name: wrong for name in TARGETS})
        # Wrong answers alone are only scored; with no baseline there is nothing to regress
        assert runner.main(["--smoke"]) == 0

        targets["translation"] = broken
        assert runner.main(["--smoke"]) == 1


@contextmanager
def _offline_runner(judge):
    """main() with fake targets, no back-off, and results kept out of the repo."""
    saved = (dict(runner.TARGETS), runner.judge, runner.RESULTS_DIR, runner.BASELINE_PATH, asyncio.sleep,
             os.environ.get("GEMINI_API_KEY"))
    with tempfile.TemporaryDirectory() as tmp:
        runner.judge, asyncio.sleep = judge, _no_sleep
        runner.RESULTS_DIR, runner.BASELINE_PATH = Path(tmp), Path(tmp) / "baseline.json"
        os.environ["GEMINI_API_KEY"] = "test"
        try:
            yield runner.TARGETS
        finally:
            targets, runner.judge, runner.RESULTS_DIR, runner.BASELINE_PATH, asyncio.sleep, key = saved
            runner.TARGETS.clear()
            runner.TARGETS.update(targets)
            if key is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = key


async def _no_sleep(_seconds):
    return None


if __name__ == "__main__":
    # Lets the suite run without pytest installed: python -m tests.test_evals
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")
