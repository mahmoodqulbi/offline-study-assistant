# Benchmark results (9 November 2026)

Three small local models were run on the same notes (`sample_notes/rest_api.txt`)
and the same test cases (`benchmark/cases.json`). Temperature 0, seed 42, one run
per model. Raw output: `benchmark/results/`.

**Tasks**
- **Q&A:** 10 questions. 7 are answerable from the notes, 3 are traps whose fact
  is not in the notes (the model should say "Not found in notes").
- **Grading:** 10 student answers with a known correct grade.
- **Generation:** revision questions written from note sections.

## v1: plain pipeline

| Model | QA acc | Grade acc | Gen valid | 1st-try valid | Avg tries | Sec/call |
|---|---|---|---|---|---|---|
| llama3.2:3b | 80% | 90% | 100% | 100% | 1.00 | 7.5 |
| qwen2.5:3b | 80%* | 90% | 100% | 100% | 1.00 | 7.9 |
| gemma2:2b | 90% | 90% | 100% | 100% | 1.00 | 8.0 |

\* Originally scored 70% because the checker only accepted "unauthorized" for 401.
The checker was fixed to also accept "authentication".

## v2: evidence quote + number guard

| Model | QA acc | Grade acc | 1st-try valid | Avg tries | Sec/call |
|---|---|---|---|---|---|
| llama3.2:3b | 80% | 100% | 100% | 1.00 | 9.8 |
| qwen2.5:3b | 40% | 100% | 78% | 1.44 | 14.3 |
| gemma2:2b | 70% | 100% | 94% | 1.06 | 16.1 |

## Findings

- **Structured output is reliable.** With `format=schema`, every model produced
  valid JSON on the first try in v1.
- **The evidence rule hurt weaker models.** Requiring a word-for-word quote made
  qwen retry often and fail twice. llama3.2:3b was unaffected.
- **All models failed the "forbidden" trap** in both versions: they answered 401
  (Unauthorized) instead of admitting 403 is not in the notes. Small models pick
  a related fact. The quote check cannot catch this, but showing the evidence
  sentence lets the reader see it.
- **Grading errors differ in kind.** llama and qwen were too strict with
  paraphrases; gemma accepted "1000" for "100", which is worse. A simple rule
  (every number in the reference must appear in the answer) fixed that class.
- **Decision:** llama3.2:3b is the default model.

## Caveats

- 10 cases per task and one run per model, so a one-case difference is noise.
  Use `python -m benchmark.run --seeds 1 2 3` for more stable numbers.
- The v2 grading changes were designed after seeing these same cases, so v2
  grading scores are optimistic.
- Timings depend on the machine.
- These results were produced by the original scripts. The refactored
  `benchmark/run.py` uses the same cases and prompts, but section-based
  chunking, so a re-run can differ slightly.
