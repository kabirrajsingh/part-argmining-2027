"""Fast single-load evaluation suite for PART.

Loads each model checkpoint ONCE and runs all requested splits cleanly:
  - In `neurosym_both` mode, extracts `binary_prompt` and `multi_label_prompt` ONCE per item
    and saves BOTH single-prompt predictions AND cross-prompt verified predictions (zero duplicate LLM calls!).
  - Supports incremental append-and-flush caching per split for 100% resumability.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import torch

from eval import binary_macro_f1, multilabel_metrics, validate_submission
from run_part_eval import (
    extract_graphs_for_prompts,
    generate_batch,
    load_model_and_tokenizer,
    parse_e2e_binary,
    parse_e2e_multilabel,
    reconcile_graphs_cross_prompt,
)
from solver import solve_grounded
from train_qlora import SYSTEM_MSG_E2E


def _score_and_save(rows: List[dict], pred_path: Path, extra_stats: dict) -> dict:
    gold_map = {r["id"]: r for r in rows}
    pred_map = {r["id"]: r for r in (json.loads(l) for l in pred_path.open() if l.strip())}
    ids = [r["id"] for r in rows if r["id"] in pred_map]
    res = {}
    res.update(binary_macro_f1([gold_map[i]["binary"] for i in ids], [pred_map[i]["binary"] for i in ids]))
    res.update(multilabel_metrics([gold_map[i]["multi_label"] for i in ids], [pred_map[i]["multi_label"] for i in ids]))
    res["stats"] = extra_stats
    pred_path.with_suffix(".metrics.json").write_text(json.dumps(res, indent=2))
    print(f"RESULT {pred_path.name}: bin_F1={res['binary_macro_f1']:.4f} acc={res['binary_acc']:.4f} | ml_exact={res['multilabel_exact']:.4f} ml_F1={res['multilabel_f1']:.4f} | {extra_stats}", flush=True)
    return res


def run_neurosym_both(
    model,
    tok,
    input_path: Path,
    out_single: Path,
    out_xver: Path,
    chunk_size: int = 16,
    batch_size: int = 32,
    max_items: int = 0,
    do_eval: bool = True,
) -> None:
    rows = [json.loads(l) for l in input_path.open() if l.strip()]
    if max_items > 0:
        rows = rows[:max_items]

    out_single.parent.mkdir(parents=True, exist_ok=True)
    out_xver.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if out_xver.exists() and out_single.exists():
        s_ids = {json.loads(l)["id"] for l in out_single.open() if l.strip()}
        x_ids = {json.loads(l)["id"] for l in out_xver.open() if l.strip()}
        done_ids = s_ids & x_ids

    todo = [r for r in rows if r["id"] not in done_ids]
    print(f"[NeuroSymBoth] {input_path.name}: total={len(rows)} cached={len(done_ids)} todo={len(todo)}", flush=True)

    stats = Counter()
    t0 = time.time()
    wave_sz = 40
    with out_single.open("a") as fs, out_xver.open("a") as fx:
        for ws in range(0, len(todo), wave_sz):
            wave = todo[ws : ws + wave_sz]
            bin_res = extract_graphs_for_prompts(
                model, tok, [r["binary_prompt"] for r in wave],
                chunk_size=chunk_size, batch_size=batch_size,
            )
            ml_res = extract_graphs_for_prompts(
                model, tok, [r["multi_label_prompt"] for r in wave],
                chunk_size=chunk_size, batch_size=batch_size,
            )
            for r, (g_b, st_b), (g_m, st_m) in zip(wave, bin_res, ml_res):
                # 1. Single-prompt prediction (binary_prompt graph only)
                sol_s = solve_grounded(g_b)
                if sol_s.undecided:
                    stats["single_cycles"] += 1
                fs.write(json.dumps({
                    "id": r["id"],
                    "binary": sol_s.binary_answer or "no",
                    "multi_label": sorted(sol_s.believable),
                }) + "\n")

                # 2. Cross-prompt verified prediction (binary_prompt <-> multi_label_prompt)
                g_bv, g_mv, agreed, repaired = reconcile_graphs_cross_prompt(
                    model, tok, g_b, st_b, g_m, st_m,
                    r["binary_prompt"], r["multi_label_prompt"],
                )
                stats["agreed" if agreed else "disagreed"] += 1
                if repaired:
                    stats["repaired"] += 1
                sol_bv = solve_grounded(g_bv)
                sol_mv = solve_grounded(g_mv)
                if sol_bv.undecided or sol_mv.undecided:
                    stats["xver_cycles"] += 1
                fx.write(json.dumps({
                    "id": r["id"],
                    "binary": sol_bv.binary_answer or "no",
                    "multi_label": sorted(sol_mv.believable),
                }) + "\n")
            fs.flush()
            fx.flush()
            torch.cuda.empty_cache()
            print(f"  [wave] {len(done_ids)+ws+len(wave)}/{len(rows)} ({(time.time()-t0)/60.0:.1f}m) stats={dict(stats)}", flush=True)

    if do_eval:
        _score_and_save(rows, out_single, {"mode": "single_prompt", "single_cycles": stats["single_cycles"]})
        _score_and_save(rows, out_xver, dict(stats))
    elif max_items == 0:
        ok, errs = validate_submission(input_path, out_xver)
        assert ok, f"Invalid submission: {errs[:5]}"


def run_e2e_split(
    model,
    tok,
    input_path: Path,
    out_path: Path,
    batch_size: int = 12,
    max_items: int = 100,
) -> None:
    rows = [json.loads(l) for l in input_path.open() if l.strip()]
    if max_items > 0:
        rows = rows[:max_items]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = {json.loads(l)["id"] for l in out_path.open() if l.strip()} if out_path.exists() else set()
    todo = [r for r in rows if r["id"] not in done_ids]
    print(f"[E2E] {input_path.name}: total={len(rows)} cached={len(done_ids)} todo={len(todo)}", flush=True)
    t0 = time.time()
    wave_sz = 36
    with out_path.open("a") as fout:
        for ws in range(0, len(todo), wave_sz):
            wave = todo[ws : ws + wave_sz]
            bin_outs = generate_batch(
                model, tok, [r["binary_prompt"] for r in wave],
                system_msg=SYSTEM_MSG_E2E, max_new_tokens=64, batch_size=batch_size,
            )
            ml_outs = generate_batch(
                model, tok, [r["multi_label_prompt"] for r in wave],
                system_msg=SYSTEM_MSG_E2E, max_new_tokens=384, batch_size=batch_size,
            )
            for r, bo, mo in zip(wave, bin_outs, ml_outs):
                fout.write(json.dumps({
                    "id": r["id"],
                    "binary": parse_e2e_binary(bo),
                    "multi_label": parse_e2e_multilabel(mo),
                }) + "\n")
            fout.flush()
            torch.cuda.empty_cache()
            print(f"  [wave] {len(done_ids)+ws+len(wave)}/{len(rows)} ({(time.time()-t0)/60.0:.1f}m)", flush=True)
    _score_and_save(rows, out_path, {"mode": "e2e"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["sft_neurosym", "zeroshot_all", "sft_e2e"], required=True)
    ap.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter_dir", type=Path, default=None)
    ap.add_argument("--data_dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--results_dir", type=Path, default=Path("results"))
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    model, tok = load_model_and_tokenizer(args.model_id, args.adapter_dir, load_4bit=False)

    if args.suite == "sft_neurosym":
        for sp, limit in (("val_id", 200), ("val_ood_med", 200), ("val_ood_hard", 200)):
            run_neurosym_both(
                model, tok,
                args.data_dir / f"{sp}.jsonl",
                args.results_dir / f"preds_neurosym_sft_{sp}.jsonl",
                args.results_dir / f"preds_neurosym_sft_xver_{sp}.jsonl",
                chunk_size=16, batch_size=args.batch_size, max_items=limit, do_eval=True,
            )
        # Dry-run on sample_test.jsonl (all 20 items)
        run_neurosym_both(
            model, tok,
            Path("data/sample_test.jsonl"),
            Path("submissions/kabirrajsingh_1_single_sample.jsonl"),
            Path("submissions/kabirrajsingh_1_sample.jsonl"),
            chunk_size=16, batch_size=args.batch_size, max_items=0, do_eval=False,
        )

    elif args.suite == "zeroshot_all":
        for sp in ("val_id", "val_ood_med", "val_ood_hard"):
            run_e2e_split(
                model, tok,
                args.data_dir / f"{sp}.jsonl",
                args.results_dir / f"preds_e2e_zs_fair_{sp}.jsonl",
                batch_size=8, max_items=100,
            )
        for sp in ("val_id", "val_ood_med", "val_ood_hard"):
            run_neurosym_both(
                model, tok,
                args.data_dir / f"{sp}.jsonl",
                args.results_dir / f"preds_neurosym_zs_{sp}.jsonl",
                args.results_dir / f"preds_neurosym_zs_xver_{sp}.jsonl",
                chunk_size=16, batch_size=args.batch_size, max_items=100, do_eval=True,
            )
        run_neurosym_both(
            model, tok,
            Path("data/sample_test.jsonl"),
            Path("submissions/kabirrajsingh_3_single_sample.jsonl"),
            Path("submissions/kabirrajsingh_3_sample.jsonl"),
            chunk_size=16, batch_size=args.batch_size, max_items=0, do_eval=False,
        )

    elif args.suite == "sft_e2e":
        for sp in ("val_id", "val_ood_med", "val_ood_hard"):
            run_e2e_split(
                model, tok,
                args.data_dir / f"{sp}.jsonl",
                args.results_dir / f"preds_e2e_sft_{sp}.jsonl",
                batch_size=8, max_items=100,
            )


if __name__ == "__main__":
    main()
