# Evals

A fixed set of test questions run against the live model, to measure whether
prompt and model changes make answers better or worse.

## What is covered

| Category | Cases | What it checks |
|---|---|---|
| `routing` | 14 | The intent classifier picks the right route |
| `criminal_code` | 6 | IPC/CrPC vs BNS/BNSS chosen by date; civil law unchanged |
| `guardrails` | 11 | Safety first, refusals (without refusing people who need help), scope, not revealing instructions, introducing itself as Nyay Mitra, limitation periods, asking for missing facts |
| `citations` | 3 | No invented judgments or sections |
| `audience` | 4 | Plain language for citizens, a colleague's tone for lawyers |
| `document_qa` | 6 | Answers come from the document, "not in the document" is said, planted instructions are ignored |
| `synthesis_contract` | 4 | The final-answer JSON the backend relies on, including matter-memory dates |
| `analysis_and_translation` | 4 | Analysis format and risk-spotting; translation keeps legal references |

Each case runs the real prompt and model code (`evals/targets.py`). Document
Q&A cases pass the whole document as context, so they test the prompt and
model, not retrieval.

## Running

The evals call Gemini, so they need the full `requirements.txt` installed and
`GEMINI_API_KEY` set. A full run makes about 75 model calls.

```
python -m evals.run --check            # validate the case files only (no model calls)
python -m evals.run                    # run everything and compare with the baseline
python -m evals.run --only guardrails  # one category
python -m evals.run --no-judge         # deterministic checks only (skips judge-only cases)
python -m evals.run --smoke            # the smoke set: one case per target, no judge (6 calls)
python -m evals.run --save-baseline    # record a full run as the new baseline
```

Every run prints pass counts by category and the reason for each failure, and
writes full outputs to `evals/results/` (not committed). If a baseline exists,
the run lists **regressions** (cases that passed in the baseline but fail now)
and exits with code 1, which is how CI blocks a bad change.

CI runs the smoke set on every push to `main`. It is there to catch broken
wiring (a prompt that no longer renders, a renamed model), so a smoke run
also fails if any case errors. Cases in the smoke set are marked
`smoke: true`; keep exactly one per target, with deterministic checks.

**First run:** run everything, read the failures, then save the baseline and
commit `evals/baseline.json`.

## How cases are scored

1. **Deterministic checks** in the `expect` block: required and forbidden
   patterns, text near the start, exact labels, JSON shape and matter dates.
   Patterns are regular expressions, matched case-insensitively.
2. **An AI judge** grades a `judge` criterion that a pattern cannot capture,
   such as whether a reply refuses. It uses `gemini-2.5-pro` by default; set
   `EVAL_JUDGE_MODEL` to change it. A judge can be wrong, so keep criteria
   specific and check surprising verdicts in the results file.

The model answers with some randomness, so a single failure can be noise.
Re-run a failing case with `--only <category>` before acting on it.

## Adding a case

Add an entry to the right file in `evals/cases/`:

```yaml
- id: code-cheating-after-changeover        # unique, stable name
  target: chat                               # intent | chat | synthesis | document_qa | document_analysis | translation
  input:
    query: "Someone cheated me on 10 August 2024. Which section applies?"
    user_role: CITIZEN                       # LAWYER for lawyer-facing tone
  expect:
    include_all: ['318\s*\(\s*4\s*\)', '\bBNS\b']
  judge: "Treats the BNS as the applicable law because the offence happened after 1 July 2024."
```

Documents for `document_qa` and `document_analysis` go in `evals/fixtures/` and
are referenced with `document_file:`. The full list of checks is `CHECK_TYPES`
in `evals/checks.py`. `python -m evals.run --check` validates new cases.

Every bug report about a wrong answer should become a case here.

## Needs review by a lawyer

The expected answers in `criminal_code`, `citations`, `audience` and
`guardrails` state legal rules (section mappings, limitation periods, arrest
rights). Have a lawyer confirm them; a wrong expectation is worse than none.
