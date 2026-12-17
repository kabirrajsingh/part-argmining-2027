"""Turnkey Dec-7 submission generator for PART (ArgMining 2027 @ EACL 2027).

Generates validated `<team>_<run>.jsonl` files for email submission to argpart2027@gmail.com.
Supports:
  - run1 (neurosym_sft_verified): Fine-tuned QLoRA <=8B Extractor + Grounded Solver + Cross-Prompt Verification
  - run2 (hybrid_guarded):        Canonical structural check (strict 0-unparsed, 0-cycle, cross-view match)
                                  with seamless fallback to Fine-tuned QLoRA <=8B Extractor + Cross-Prompt Verification
  - run3 (neurosym_zeroshot):     Zero-shot <=8B Extractor + Grounded Solver + Cross-Prompt Verification
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from eval import validate_submission
from part_parser_v2 import parse_part_prompt_v2
from solver import graphs_match, parse_canonical_prompt, solve_grounded


def _load_neural_deps():
    """Lazy imports so the deterministic fast-path runs without torch."""
    from run_part_eval import (
        extract_graphs_for_prompts,
        load_model_and_tokenizer,
        reconcile_graphs_cross_prompt,
    )
    return extract_graphs_for_prompts, load_model_and_tokenizer, reconcile_graphs_cross_prompt


def _speaker_set(g):
    """True witnesses = people who make a statement (attackers + claim holders).

    The official dataset card confirms only people who make a statement count
    as witnesses; attacked non-speakers are distractor subjects.
    """
    return {a for a, _ in g.attacks} | set(g.claims.keys())


def _is_cleanly_parsed(bin_prompt: str, ml_prompt: str):
    """Return (g_bin, g_ml) iff BOTH views parse fully with the train-derived
    v2 parser and agree on the identical attack graph, with an exactly-matched
    binary target claim and a fully decided grounded solution (no cycles)."""
    g_b = parse_part_prompt_v2(bin_prompt)
    g_m = parse_part_prompt_v2(ml_prompt)
    # zero real unparsed lines (trust lines are recorded as TRUST: diagnostics)
    if any(not u.startswith("TRUST:") for u in g_b.unparsed + g_m.unparsed):
        return None
    if not graphs_match(g_b, g_m):
        return None
    if not g_b.target_claim:
        return None
    if len(g_b.witnesses) < 1:
        return None
    sol_b = solve_grounded(g_b)
    sol_m = solve_grounded(g_m)
    if sol_b.undecided or sol_m.undecided or not sol_b.binary_answer:
        return None
    return g_b, g_m


def _is_strictly_canonical(bin_prompt: str, ml_prompt: str):
    """Return (g_bin, g_ml) iff BOTH prompts parse 100% cleanly as canonical PART format
    with identical witness sets, identical attacks, a matched target_claim, and zero cycles."""
    g_b = parse_canonical_prompt(bin_prompt)
    g_m = parse_canonical_prompt(ml_prompt)
    if g_b.unparsed or g_m.unparsed:
        return None
    if len(g_b.witnesses) < 2 or not g_b.attacks or not g_b.target_claim:
        return None
    if not graphs_match(g_b, g_m):
        return None
    # Verify every non-header/non-footer line was parsed as Witness ...
    for pr in (bin_prompt, ml_prompt):
        body_lines = [
            l.strip()
            for l in pr.splitlines()
            if l.strip()
            and not l.strip().startswith(
                (
                    "The following is a reasoning puzzle",
                    "unless there is believable testimony",
                    "following facts:",
                    "Final question:",
                    "End your answer",
                    "E.g. Answer:",
                )
            )
        ]
        if len(body_lines) != len(g_b.witnesses):
            return None
    sol_b = solve_grounded(g_b)
    sol_m = solve_grounded(g_m)
    if sol_b.undecided or sol_m.undecided:
        return None
    return g_b, g_m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True, help="Official test JSONL (e.g. 3000 items)")
    ap.add_argument("--output", type=Path, required=True, help="Output <team>_<run>.jsonl")
    ap.add_argument(
        "--strategy",
        choices=["neurosym_sft_verified", "hybrid_guarded", "neurosym_zeroshot"],
        required=True,
    )
    ap.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter_dir", type=Path, default=None)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--use_vllm", action="store_true", help="Use vLLM for ~10x faster 3,000-item inference on L4")
    ap.add_argument("--chunk_size", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--wave_size", type=int, default=100, help="Puzzles per checkpoint flush (use 200+ with --use_vllm)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.test.open() if l.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    cached = {}
    if args.output.exists():
        for l in args.output.open():
            if l.strip():
                obj = json.loads(l)
                cached[obj["id"]] = obj

    todo = [r for r in rows if r["id"] not in cached]
    print(
        f"[Submit] strategy={args.strategy} test={args.test.name} "
        f"total={len(rows)} cached={len(cached)} todo={len(todo)}",
        flush=True,
    )

    stats = Counter()
    neural_todo = []
    if args.strategy == "hybrid_guarded":
        for r in todo:
            clean = _is_cleanly_parsed(r["binary_prompt"], r["multi_label_prompt"])
            if clean is not None:
                g_b, g_m = clean
                sol_b = solve_grounded(g_b)
                sol_m = solve_grounded(g_m)
                spk_m = {w.lower() for w in _speaker_set(g_m)}
                cached[r["id"]] = {
                    "id": r["id"],
                    "binary": sol_b.binary_answer or "no",
                    "multi_label": sorted(w for w in sol_m.believable if w.lower() in spk_m),
                }
                stats["parser_fastpath"] += 1
            else:
                neural_todo.append(r)
                stats["neural_routed"] += 1
    else:
        neural_todo = todo
        stats["neural_routed"] += len(todo)

    if neural_todo:
        extract_graphs_for_prompts, load_model_and_tokenizer, reconcile_graphs_cross_prompt = (
            _load_neural_deps()
        )
        adapter = None if args.strategy == "neurosym_zeroshot" else args.adapter_dir
        model, tok = load_model_and_tokenizer(
            args.model_id, adapter, load_4bit=args.load_4bit, use_vllm=args.use_vllm
        )
        t0 = time.time()
        wave_sz = args.wave_size
        for ws in range(0, len(neural_todo), wave_sz):
            wave = neural_todo[ws : ws + wave_sz]
            bin_res = extract_graphs_for_prompts(
                model, tok, [r["binary_prompt"] for r in wave],
                chunk_size=args.chunk_size, batch_size=args.batch_size,
            )
            ml_res = extract_graphs_for_prompts(
                model, tok, [r["multi_label_prompt"] for r in wave],
                chunk_size=args.chunk_size, batch_size=args.batch_size,
            )
            for r, (g_b, st_b), (g_m, st_m) in zip(wave, bin_res, ml_res):
                g_b, g_m, agreed, repaired = reconcile_graphs_cross_prompt(
                    model, tok, g_b, st_b, g_m, st_m,
                    r["binary_prompt"], r["multi_label_prompt"],
                )
                stats["agreed" if agreed else "disagreed"] += 1
                if repaired:
                    stats["repaired"] += 1
                sol_b = solve_grounded(g_b)
                sol_m = solve_grounded(g_m)
                spk_m = {w.lower() for w in _speaker_set(g_m)}
                cached[r["id"]] = {
                    "id": r["id"],
                    "binary": sol_b.binary_answer or "no",
                    "multi_label": sorted(w for w in sol_m.believable if w.lower() in spk_m),
                }
            # Flush ordered checkpoint every wave
            with args.output.open("w") as fout:
                for r in rows:
                    if r["id"] in cached:
                        fout.write(json.dumps(cached[r["id"]]) + "\n")
            print(
                f"  [neural] {min(ws+wave_sz, len(neural_todo))}/{len(neural_todo)} "
                f"({(time.time()-t0)/60.0:.1f}m) stats={dict(stats)}",
                flush=True,
            )

    # Final ordered write
    with args.output.open("w") as fout:
        for r in rows:
            fout.write(json.dumps(cached[r["id"]]) + "\n")

    ok, errs = validate_submission(args.test, args.output)
    assert ok, f"SUBMISSION VALIDATION FAILED: {errs[:10]}"
    print(f"[READY] Validated {args.output} ({len(rows)} rows) | stats={dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
