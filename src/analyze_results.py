"""Comprehensive benchmark & error analysis script for PART (ArgMining 2027 @ EACL 2027).

Generates:
  - results/benchmark_summary.json  (machine-readable metrics across all systems & splits)
  - results/table_main.tex          (ACL 4-page paper LaTeX table)
  - Printed diagnostics:
      * Full-split and matched-n=100 comparisons
      * Node-count & shape/depth stratification
      * Cross-prompt verification agreement & repair statistics
      * Exact qualitative audit of remaining errors for our flagship system
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from eval import binary_macro_f1, multilabel_metrics
from solver import parse_canonical_prompt

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "splits"
RESULTS_DIR = ROOT / "results"

SPLITS = ["val_id", "val_ood_med", "val_ood_hard"]

SYSTEMS = [
    ("regex", "Regex + Grounded Solver", "preds_regex_{split}.jsonl"),
    ("e2e_zs", "Zero-Shot E2E (Qwen2.5-7B)", "preds_e2e_zs_fair_{split}.jsonl"),
    ("e2e_sft", "QLoRA E2E (Qwen2.5-7B)", "preds_e2e_sft_{split}.jsonl"),
    ("ns_zs_single", "Zero-Shot Neuro-Sym (Single)", "preds_neurosym_zs_{split}.jsonl"),
    ("ns_zs_xver", "Zero-Shot Neuro-Sym (+Cross-Verify)", "preds_neurosym_zs_xver_{split}.jsonl"),
    ("ns_sft_single", "QLoRA Neuro-Sym (Single)", "preds_neurosym_sft_{split}.jsonl"),
    ("ns_sft_xver", "QLoRA Neuro-Sym (+Cross-Verify)", "preds_neurosym_sft_xver_{split}.jsonl"),
]


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def score_subset(gold_rows: List[dict], pred_map: Dict[str, dict], ids: List[str]) -> Dict[str, float]:
    gmap = {r["id"]: r for r in gold_rows}
    res: Dict[str, float] = {}
    res.update(
        binary_macro_f1(
            [gmap[i]["binary"] for i in ids],
            [pred_map[i]["binary"] for i in ids],
        )
    )
    res.update(
        multilabel_metrics(
            [gmap[i]["multi_label"] for i in ids],
            [pred_map[i]["multi_label"] for i in ids],
        )
    )
    return res


def compute_id_depth_and_nodes(row: dict) -> Tuple[int, int]:
    g = parse_canonical_prompt(row["binary_prompt"])
    adj: Dict[str, List[str]] = defaultdict(list)
    for a, t in g.attacks:
        adj[a].append(t)
    memo: Dict[str, int] = {}

    def depth(u: str) -> int:
        if u in memo:
            return memo[u]
        memo[u] = 0
        best = 0
        for v in adj.get(u, []):
            best = max(best, 1 + depth(v))
        memo[u] = best
        return best

    max_d = max((depth(w) for w in g.witnesses), default=0)
    return len(g.witnesses), max_d


def build_latex_table(summary: dict) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{l|cc|cc|cc}",
        r"\toprule",
        r" & \multicolumn{2}{c|}{\textbf{ID Val (Test-1 style)}} & \multicolumn{2}{c|}{\textbf{OOD-Med (Test-2 style)}} & \multicolumn{2}{c}{\textbf{OOD-Hard (Test-3 style)}} \\",
        r"\textbf{System ($\le$8B open-weight)} & \textbf{Bin F1} & \textbf{ML EM / F1} & \textbf{Bin F1} & \textbf{ML EM / F1} & \textbf{Bin F1} & \textbf{ML EM / F1} \\",
        r"\midrule",
    ]
    for key, label, _ in SYSTEMS:
        if key not in summary["systems"]:
            continue
        row_cells = [label]
        for sp in SPLITS:
            d = summary["systems"][key].get(sp)
            if not d:
                row_cells.extend(["--", "--"])
            else:
                bf1 = d["binary_macro_f1"] * 100
                em = d["multilabel_exact"] * 100
                mf1 = d["multilabel_f1"] * 100
                if key == "ns_sft_xver":
                    row_cells.append(f"\\textbf{{{bf1:.1f}}}")
                    row_cells.append(f"\\textbf{{{em:.1f}}} / {mf1:.1f}")
                else:
                    row_cells.append(f"{bf1:.1f}")
                    row_cells.append(f"{em:.1f} / {mf1:.1f}")
        lines.append(" & ".join(row_cells) + r" \\")
        if key in ("e2e_sft", "ns_zs_xver"):
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Benchmark results on PART validation splits using only open-weight $\le$8B models (\texttt{Qwen2.5-7B-Instruct}). Bin F1 = Binary Macro-F1; ML EM / F1 = Multi-Label Strict Exact-Match / Mean F1 (\%).}",
            r"\label{tab:part-main}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    gold_by_split = {sp: load_jsonl(SPLITS_DIR / f"{sp}.jsonl") for sp in SPLITS}
    summary: Dict[str, dict] = {"systems": {}, "matched_n100": {}, "stratified": {}, "error_audit": {}}

    print("=" * 96)
    print("PART BENCHMARK SUMMARY (FULL AVAILABLE PREDICTIONS PER SYSTEM)")
    print("=" * 96)
    header = f"{'System':<36} | {'ID (BinF1 / EM / MLF1)':<22} | {'OOD-Med':<22} | {'OOD-Hard':<22}"
    print(header)
    print("-" * len(header))

    for key, label, pattern in SYSTEMS:
        sys_res = {}
        sys_n100 = {}
        cells = []
        for sp in SPLITS:
            p = RESULTS_DIR / pattern.format(split=sp)
            if not p.exists():
                cells.append("pending")
                continue
            preds = {r["id"]: r for r in load_jsonl(p)}
            gold = gold_by_split[sp]
            ids_all = [r["id"] for r in gold if r["id"] in preds]
            if not ids_all:
                cells.append("empty")
                continue
            sc = score_subset(gold, preds, ids_all)
            mfile = p.with_suffix(".metrics.json")
            if mfile.exists():
                sc["stats"] = json.loads(mfile.read_text()).get("stats", {})
            sys_res[sp] = sc
            ids_100 = [r["id"] for r in gold[:100] if r["id"] in preds]
            if len(ids_100) == 100:
                sys_n100[sp] = score_subset(gold, preds, ids_100)
            cells.append(
                f"{sc['binary_macro_f1']*100:5.1f} / {sc['multilabel_exact']*100:5.1f} / {sc['multilabel_f1']*100:5.1f} (n={len(ids_all)})"
            )
        summary["systems"][key] = sys_res
        summary["matched_n100"][key] = sys_n100
        print(f"{label:<36} | {cells[0]:<22} | {cells[1]:<22} | {cells[2]:<22}")

    # Stratification by node count & graph shape on OOD-Med and OOD-Hard
    print("\n" + "=" * 96)
    print("STRATIFIED MULTI-LABEL EXACT-MATCH BY GRAPH SIZE & SHAPE (OOD-MED & OOD-HARD)")
    print("=" * 96)
    for sp in ("val_ood_med", "val_ood_hard"):
        gold = gold_by_split[sp]
        gmap = {r["id"]: r for r in gold}
        buckets_size = defaultdict(list)
        buckets_shape = defaultdict(list)
        for r in gold:
            meta = r.get("meta", {})
            n = meta.get("n_nodes", 0)
            if n <= 35:
                buckets_size["<=35 nodes"].append(r["id"])
            elif n <= 65:
                buckets_size["36-65 nodes"].append(r["id"])
            else:
                buckets_size["66-110 nodes"].append(r["id"])
            buckets_shape[meta.get("shape", "unknown")].append(r["id"])

        summary["stratified"][sp] = {}
        for key, label, pattern in SYSTEMS:
            p = RESULTS_DIR / pattern.format(split=sp)
            if not p.exists():
                continue
            preds = {r["id"]: r for r in load_jsonl(p)}
            size_scores = {}
            for bname, bids in buckets_size.items():
                avail = [i for i in bids if i in preds]
                if avail:
                    size_scores[bname] = round(score_subset(gold, preds, avail)["multilabel_exact"] * 100, 1)
            shape_scores = {}
            for sname, sids in buckets_shape.items():
                avail = [i for i in sids if i in preds]
                if avail:
                    shape_scores[sname] = round(score_subset(gold, preds, avail)["multilabel_exact"] * 100, 1)
            summary["stratified"][sp][key] = {"by_size": size_scores, "by_shape": shape_scores}

        print(f"\n[{sp}] Multi-Label Exact Match (%) by Size & Shape:")
        for key, label, _ in SYSTEMS:
            if key not in summary["stratified"][sp]:
                continue
            d = summary["stratified"][sp][key]
            print(f"  {label:<36} | size={d['by_size']} | shape={d['by_shape']}")

    # Qualitative error audit on flagship QLoRA Neuro-Sym (+Cross-Verify)
    print("\n" + "=" * 96)
    print("ERROR AUDIT: FLAGSHIP QLORA NEURO-SYMBOLIC (+CROSS-VERIFY)")
    print("=" * 96)
    for sp in SPLITS:
        p = RESULTS_DIR / f"preds_neurosym_sft_xver_{sp}.jsonl"
        if not p.exists():
            continue
        gold = {r["id"]: r for r in gold_by_split[sp]}
        preds = load_jsonl(p)
        errs = []
        for pr in preds:
            g = gold[pr["id"]]
            gt_ml = {x.lower() for x in g["multi_label"]}
            pr_ml = {x.lower() for x in pr["multi_label"]}
            if g["binary"].lower() != pr["binary"].lower() or gt_ml != pr_ml:
                errs.append(
                    {
                        "id": pr["id"],
                        "meta": g.get("meta"),
                        "bin_gold": g["binary"],
                        "bin_pred": pr["binary"],
                        "missing_witnesses": sorted(gt_ml - pr_ml),
                        "extra_witnesses": sorted(pr_ml - gt_ml),
                    }
                )
        summary["error_audit"][sp] = errs
        print(f"  {sp}: {len(errs)}/{len(preds)} errors")
        for e in errs:
            print(f"    -> {e}")

    # Save summary JSON & LaTeX table
    (RESULTS_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    (RESULTS_DIR / "table_main.tex").write_text(build_latex_table(summary))
    print(f"\nWrote {RESULTS_DIR / 'benchmark_summary.json'} and {RESULTS_DIR / 'table_main.tex'}")


if __name__ == "__main__":
    main()
