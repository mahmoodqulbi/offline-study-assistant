"""Compare local models on the same notes and test cases.

Usage (from the project folder):
    python -m benchmark.run                      # all models, grounded mode
    python -m benchmark.run llama3.2:3b --plain  # v1-style answers without evidence
    python -m benchmark.run --seeds 1 2 3        # repeat with several seeds

Tasks:
    A. Notes Q&A   - answerable questions plus "trap" questions whose fact is not in the notes
    B. Grading     - student answers with a known correct grade
    C. Generation  - revision questions written from each note section
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from study_assistant import config, qa, quiz
from study_assistant.llm import chat_validated, schema_text, unload, warm_up
from study_assistant.notes import build_chunks, load_notes, search, tokenize
from study_assistant.schemas import Grade, GroundedAnswer, QuizQuestion

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))


class PlainAnswer(BaseModel):
    """v1 answer format: no evidence quote."""

    answer: str = Field(min_length=3)
    found_in_notes: bool
    source: str


PLAIN_PROMPT = (
    "You are a study assistant. Answer ONLY using the notes provided. If the answer "
    "is not in the notes, set found_in_notes to false, answer with 'Not found in notes.' "
    "and source to 'none'. Otherwise set found_in_notes to true and source to the file "
    "name. Reply ONLY with valid JSON matching the schema."
)


class Tracker:
    def __init__(self):
        self.calls = self.first_try = self.attempts = 0
        self.seconds = 0.0

    def add(self, call):
        self.calls += 1
        self.attempts += call.attempts
        self.seconds += call.seconds
        self.first_try += int(call.ok and call.attempts == 1)

    def summary(self):
        n = self.calls or 1
        return {
            "calls": self.calls,
            "first_try_valid": self.first_try / n,
            "avg_attempts": self.attempts / n,
            "avg_seconds": self.seconds / n,
        }


def run_qa(model, chunks, tracker, seed, plain):
    details = []
    for case in CASES["qa_cases"]:
        relevant = search(case["question"], chunks)
        if not relevant:
            found, answer = False, "Not found in notes."
        else:
            if plain:
                ctx = "\n\n".join(f"[Source: {c.source}]\n{c.text}" for c in relevant)
                messages = [
                    {"role": "system", "content": PLAIN_PROMPT},
                    {"role": "user", "content": f"NOTES:\n{ctx}\n\nQUESTION: {case['question']}\n\nJSON schema:\n{schema_text(PlainAnswer)}"},
                ]
                call = chat_validated(PlainAnswer, messages, model=model, seed=seed)
            else:
                call = chat_validated(
                    GroundedAnswer, qa.build_messages(case["question"], relevant), model=model,
                    seed=seed, context={"notes": " ".join(c.text for c in relevant)},
                )
            tracker.add(call)
            found = call.result.found_in_notes if call.ok else None
            answer = call.result.answer if call.ok else None

        if found is None:
            passed = False
        elif case["answerable"]:
            passed = found and any(k in answer.lower() for k in case["expect_any"])
        else:
            passed = not found
        details.append({**case, "found_in_notes": found, "answer": answer, "passed": passed})
    return details


def run_grading(model, tracker, seed, number_guard):
    details = []
    for case in CASES["grade_cases"]:
        if number_guard and not quiz.numbers_match(case["reference"], case["student"]):
            got, decided_by = False, "rule"
        else:
            msgs = quiz.grading_messages(case["question"], case["reference"], case["student"])
            call = chat_validated(Grade, msgs, model=model, seed=seed)
            tracker.add(call)
            got, decided_by = (call.result.correct if call.ok else None), "model"
        details.append({**case, "got": got, "decided_by": decided_by, "passed": got == case["expected"]})
    return details


def run_generation(model, chunks, tracker, seed):
    details = []
    for chunk in [c for c in chunks if len(c.text) >= config.MIN_QUIZ_CHUNK_CHARS]:
        call = quiz.generate_question(chunk.text, model=model, seed=seed)
        tracker.add(call)
        q: QuizQuestion | None = call.result
        grounded = bool(q and set(tokenize(q.answer)) & set(tokenize(chunk.text)))
        details.append({
            "section": f"{chunk.source}#{chunk.chunk_id}", "valid": call.ok, "grounded": grounded,
            "question": q.question if q else None, "answer": q.answer if q else None,
        })
    return details


def rate(details, key="passed"):
    return sum(bool(d[key]) for d in details) / len(details) if details else 0.0


def benchmark_model(model, chunks, seeds, plain, number_guard):
    print(f"\n=== {model} ===")
    warm_up(model)
    tracker = Tracker()
    runs = []
    for seed in seeds:
        print(f"  seed {seed}: Q&A...", end="", flush=True)
        qa_d = run_qa(model, chunks, tracker, seed, plain)
        print(" grading...", end="", flush=True)
        gr_d = run_grading(model, tracker, seed, number_guard)
        print(" generation...", flush=True)
        gen_d = run_generation(model, chunks, tracker, seed)
        runs.append({"seed": seed, "qa": qa_d, "grading": gr_d, "generation": gen_d})
    unload(model)

    return {
        "model": model,
        "qa_acc": sum(rate(r["qa"]) for r in runs) / len(runs),
        "grade_acc": sum(rate(r["grading"]) for r in runs) / len(runs),
        "gen_valid": sum(rate(r["generation"], "valid") for r in runs) / len(runs),
        "gen_grounded": sum(rate(r["generation"], "grounded") for r in runs) / len(runs),
        **tracker.summary(),
        "runs": runs,
    }


def print_summary(results):
    header = f"{'Model':<14}{'QA':>7}{'Grade':>8}{'Gen ok':>8}{'Grounded':>10}{'1st-try':>9}{'Tries':>7}{'s/call':>8}"
    print("\n" + header + "\n" + "-" * len(header))
    for r in results:
        print(
            f"{r['model']:<14}{r['qa_acc']:>7.0%}{r['grade_acc']:>8.0%}{r['gen_valid']:>8.0%}"
            f"{r['gen_grounded']:>10.0%}{r['first_try_valid']:>9.0%}{r['avg_attempts']:>7.2f}{r['avg_seconds']:>8.1f}"
        )
    print("\nFailed cases:")
    for r in results:
        for run in r["runs"]:
            for d in run["qa"]:
                if not d["passed"]:
                    kind = "answerable" if d["answerable"] else "TRAP"
                    print(f"  [{r['model']} s{run['seed']}] QA ({kind}): {d['question']} -> {d['answer']}")
            for d in run["grading"]:
                if not d["passed"]:
                    print(f"  [{r['model']} s{run['seed']}] Grade: ref='{d['reference']}' student='{d['student']}' got={d['got']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", default=config.BENCHMARK_MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[config.SEED])
    p.add_argument("--plain", action="store_true", help="v1 answers without the evidence quote")
    p.add_argument("--no-number-guard", action="store_true", help="let the model grade every answer")
    args = p.parse_args(argv)

    chunks = build_chunks(load_notes(config.PROJECT_ROOT / CASES["notes"]))
    print(f"{len(chunks)} note sections | models: {', '.join(args.models)} | seeds: {args.seeds}")

    results = [benchmark_model(m, chunks, args.seeds, args.plain, not args.no_number_guard) for m in args.models]
    print_summary(results)

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    mode = "plain" if args.plain else "grounded"
    out = out_dir / f"{datetime.now():%Y-%m-%d_%H%M}_{mode}.json"
    out.write_text(json.dumps({"settings": vars(args), "results": results}, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
