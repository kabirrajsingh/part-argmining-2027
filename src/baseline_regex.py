"""Baseline A: Canonical rule-based parser + exact grounded semantics solver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval import evaluate_predictions, validate_submission
from solver import parse_canonical_prompt, solve_grounded


def run_regex_baseline(input_path: Path, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open() as fin, out_path.open("w") as fout:
        for line in fin:
            r = json.loads(line)
            g_bin = parse_canonical_prompt(r["binary_prompt"])
            sol_bin = solve_grounded(g_bin)
            g_ml = parse_canonical_prompt(r["multi_label_prompt"])
            sol_ml = solve_grounded(g_ml)
            rec = {
                "id": r["id"],
                "binary": sol_bin.binary_answer or "no",
                "multi_label": sorted(sol_ml.believable),
            }
            fout.write(json.dumps(rec) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    run_regex_baseline(args.input, args.output)
    ok, errs = validate_submission(args.input, args.output)
    assert ok, f"Validation failed: {errs[:5]}"
    if args.eval:
        res = evaluate_predictions(args.input, args.output)
        print(f"{args.input.name}: {json.dumps(res)}")


if __name__ == "__main__":
    main()
