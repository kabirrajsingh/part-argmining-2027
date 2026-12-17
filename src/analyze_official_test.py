"""Comprehensive official-test evaluation & error analysis for PART 2027 system paper.

Evaluates Runs 1, 2, 3 against official labeled test sets (data/test_labeled.jsonl),
verifies exact leaderboard match, profiles Train vs Test 1/2/3 shift dimensions,
and performs fine-grained stratified & failure-mode analysis on Run 1 and Run 3.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Set, Tuple

from eval import binary_macro_f1, multilabel_metrics
from part_parser_v2 import parse_part_prompt_v2
from solver import ArgumentGraph, solve_grounded

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SUBS = ROOT / "submissions"
OUT_JSON = ROOT / "results" / "official_test_analysis.json"


def _graph_depth_and_topology(g: ArgumentGraph) -> Tuple[int, str, int]:
    """Compute max directed path length (hops), topology label, and # components."""
    nodes = set(g.witnesses)
    if not nodes:
        return 0, "empty", 0
    adj: Dict[str, List[str]] = defaultdict(list)
    undir: Dict[str, Set[str]] = defaultdict(set)
    outdeg: Counter = Counter()
    indeg: Counter = Counter()
    for a, t in g.attacks:
        if a in nodes and t in nodes:
            adj[a].append(t)
            undir[a].add(t)
            undir[t].add(a)
            outdeg[a] += 1
            indeg[t] += 1

    # Connected components
    seen = set()
    n_comp = 0
    for u in nodes:
        if u not in seen:
            n_comp += 1
            stack = [u]
            seen.add(u)
            while stack:
                cur = stack.pop()
                for nxt in undir[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)

    # Longest directed path (DAG memoized)
    memo: Dict[str, int] = {}

    def dfs(u: str, visiting: Set[str]) -> int:
        if u in memo:
            return memo[u]
        visiting.add(u)
        best = 0
        for v in adj[u]:
            if v not in visiting:
                best = max(best, 1 + dfs(v, visiting))
        visiting.remove(u)
        memo[u] = best
        return best

    max_depth = max((dfs(u, set()) for u in nodes), default=0)
    max_indeg = max(indeg.values(), default=0)
    max_outdeg = max(outdeg.values(), default=0)
    if max_outdeg <= 1 and max_indeg <= 1:
        topo = "chain"
    elif max_outdeg <= 1:
        topo = "tree"
    else:
        topo = "dag"
    return max_depth, topo, n_comp


def _train_predicates(train_rows: List[dict]) -> Set[str]:
    preds = set()
    hdr_re = re.compile(r"unless there is believable testimony\s+that they are (.+?)\.", re.S | re.I)
    for r in train_rows:
        m = hdr_re.search(" ".join(r["binary_prompt"].splitlines()[:3]))
        if m:
            for p in m.group(1).split(","):
                p = p.strip().lower().rstrip(".")
                if p:
                    preds.add(p)
    return preds


def _extract_features(row: dict, train_preds: Set[str]) -> Dict:
    bp = row["binary_prompt"]
    mp = row["multi_label_prompt"]
    g = parse_part_prompt_v2(bp)
    depth, topo, n_comp = _graph_depth_and_topology(g)

    lines = [l.strip() for l in bp.splitlines() if l.strip()]
    hdr = " ".join(lines[:3])
    pm = re.search(r"unless there is believable testimony\s+that they are (.+?)\.", hdr, re.S | re.I)
    hdr_preds = [p.strip().lower().rstrip(".") for p in pm.group(1).split(",") if p.strip()] if pm else []

    n_canon = sum(1 for l in lines if re.match(r"^Witness\s+.+?\s+says that\s+", l))
    n_invert = sum(1 for l in lines if re.match(r'^".+",\s*says witness\s+', l))
    n_trust = sum(1 for l in lines if re.match(r"^Witness\s+.+?\s+says they trust\s+", l, re.I))
    has_non_ascii_name = any(any(ord(ch) > 127 for ch in w) for w in g.witnesses)
    has_unseen_pred = any(p not in train_preds for p in hdr_preds)
    has_multi_pred = len(hdr_preds) > 1
    # Check random/nonsense predicate (single token with low vowel/word structure or not in known lexicon)
    has_random_pred = any(
        re.fullmatch(r"[a-z]{4,8}", p) and p not in train_preds and " " not in p
        for p in hdr_preds
    )
    has_can_it = "can it be believed that" in bp.lower()
    # Non-speaking attacked targets (distractor subjects)
    speakers = {a for a, _ in g.attacks} | set(g.claims.keys())
    non_speakers = g.witnesses - speakers
    # Count non-target factual claims (general knowledge / irrelevant statements)
    n_claims = sum(len(v) for v in g.claims.values())

    return {
        "n_nodes": len(speakers),
        "n_all_graph_nodes": len(g.witnesses),
        "n_non_speakers": len(non_speakers),
        "n_edges": len(g.attacks),
        "n_claims": n_claims,
        "max_depth": depth,
        "topology": topo,
        "n_components": n_comp,
        "n_canon_lines": n_canon,
        "n_invert_lines": n_invert,
        "n_trust_lines": n_trust,
        "has_invert": n_invert > 0,
        "has_trust": n_trust > 0,
        "has_multi_pred": has_multi_pred,
        "has_unseen_pred": has_unseen_pred,
        "has_random_pred": has_random_pred,
        "has_non_ascii_name": has_non_ascii_name,
        "has_can_it": has_can_it,
        "hdr_preds": hdr_preds,
        "prompt_chars": len(bp),
        "n_believable": len(row["multi_label"]),
        "binary_gold": row["binary"],
    }


def _classify_ml_error(gt_list: List[str], pr_list: List[str], g: ArgumentGraph, feat: Dict) -> Dict:
    """Categorize a multi-label error into interpretable failure modes."""
    gt = {x.strip().lower() for x in gt_list if x.strip()}
    pr = {x.strip().lower() for x in pr_list if x.strip()}
    fn = gt - pr  # missed believable witnesses
    fp = pr - gt  # false positive witnesses

    # 1. Check spelling / diacritic drift: fp element NOT in graph witnesses, close to a fn element
    all_w_lower = {w.lower() for w in g.witnesses}
    oov_fp = [w for w in fp if w not in all_w_lower]
    spelling_pairs = []
    for w in oov_fp:
        best_sim, best_ref = 0.0, None
        for ref in all_w_lower:
            sim = SequenceMatcher(None, w, ref).ratio()
            if sim > best_sim:
                best_sim, best_ref = sim, ref
        if best_sim >= 0.72:
            spelling_pairs.append((w, best_ref, round(best_sim, 2)))

    # 2. Check parity cascade: symmetric difference size >= 4 AND balanced FP/FN on same attack chain
    sym_n = len(fn) + len(fp)
    # Check how many sym-diff nodes are connected by attack edges
    sym_nodes = fn | fp
    w_map = {w.lower(): w for w in g.witnesses}
    adj_sym = 0
    for a, t in g.attacks:
        if a.lower() in sym_nodes and t.lower() in sym_nodes:
            adj_sym += 1

    tags = []
    if spelling_pairs:
        tags.append("name_spelling_drift")
    if oov_fp and not spelling_pairs:
        tags.append("hallucinated_non_witness")
    if adj_sym >= 2 or (sym_n >= 4 and len(fn) >= 2 and len(fp) >= 2):
        tags.append("edge_error_parity_cascade")
    elif sym_n == 1 or sym_n == 2:
        if len(fp) > 0 and len(fn) == 0:
            tags.append("spurious_believable_fp")
        elif len(fn) > 0 and len(fp) == 0:
            tags.append("missed_believable_fn")
        else:
            tags.append("local_edge_flip_1to2")
    elif not tags:
        tags.append("mixed_extraction_error")

    return {
        "n_fn": len(fn),
        "n_fp": len(fp),
        "sym_diff": sym_n,
        "adj_sym_edges": adj_sym,
        "oov_fp": oov_fp[:5],
        "spelling_pairs": spelling_pairs[:5],
        "tags": tags,
        "primary_tag": tags[0],
        "fn_sample": sorted(fn)[:5],
        "fp_sample": sorted(fp)[:5],
    }


def main() -> None:
    train_rows = [json.loads(l) for l in (DATA / "train.jsonl").open() if l.strip()]
    train_preds = _train_predicates(train_rows)
    print(f"Loaded train.jsonl: {len(train_rows)} rows, {len(train_preds)} unique header predicates")

    test_rows = [json.loads(l) for l in (DATA / "test_labeled.jsonl").open() if l.strip()]
    print(f"Loaded test_labeled.jsonl: {len(test_rows)} rows")

    by_set = {
        "set1": [r for r in test_rows if r["id"].startswith("part-test1-")],
        "set2": [r for r in test_rows if r["id"].startswith("part-test2-")],
        "set3": [r for r in test_rows if r["id"].startswith("part-test3-")],
        "all": test_rows,
    }
    print("Split counts:", {k: len(v) for k, v in by_set.items()})

    # Load submissions
    runs = {}
    for rn in (1, 2, 3):
        p = SUBS / f"kabirrajsingh_{rn}.jsonl"
        runs[rn] = {obj["id"]: obj for obj in (json.loads(l) for l in p.open() if l.strip())}

    # 1. Verify official scores
    print("\n=== 1. OFFICIAL LEADERBOARD VERIFICATION ===")
    scores = {}
    for rn in (1, 2, 3):
        scores[f"run{rn}"] = {}
        print(f"\nRun {rn}:")
        for sname in ("set1", "set2", "set3", "all"):
            sub = by_set[sname]
            bm = binary_macro_f1([r["binary"] for r in sub], [runs[rn][r["id"]]["binary"] for r in sub])
            mm = multilabel_metrics([r["multi_label"] for r in sub], [runs[rn][r["id"]]["multi_label"] for r in sub])
            merged = {**bm, **mm}
            scores[f"run{rn}"][sname] = merged
            print(
                f"  {sname:4s} | Bin F1={bm['binary_macro_f1']:.4f} Acc={bm['binary_acc']:.4f} "
                f"| ML Strict={mm['multilabel_exact']:.4f} MeanF1={mm['multilabel_f1']:.4f}"
            )

    # 2. Dataset profiling: Train + Test 1/2/3
    print("\n=== 2. DATASET PROFILING (TRAIN & TEST 1/2/3) ===")
    profile = {}
    all_feats: Dict[str, Dict] = {}
    for sname, rows_list in [("train", train_rows), ("set1", by_set["set1"]), ("set2", by_set["set2"]), ("set3", by_set["set3"])]:
        feats = [_extract_features(r, train_preds) for r in rows_list]
        if sname != "train":
            for r, f in zip(rows_list, feats):
                all_feats[r["id"]] = f
        nodes = [f["n_nodes"] for f in feats]
        depths = [f["max_depth"] for f in feats]
        edges = [f["n_edges"] for f in feats]
        prof = {
            "n": len(rows_list),
            "nodes_min": min(nodes),
            "nodes_med": statistics.median(nodes),
            "nodes_max": max(nodes),
            "nodes_mean": round(statistics.mean(nodes), 1),
            "edges_med": statistics.median(edges),
            "depth_min": min(depths),
            "depth_med": statistics.median(depths),
            "depth_max": max(depths),
            "binary_yes_pct": round(100 * sum(1 for f in feats if f["binary_gold"] == "yes") / len(feats), 1),
            "topologies": dict(Counter(f["topology"] for f in feats)),
            "pct_invert": round(100 * sum(f["has_invert"] for f in feats) / len(feats), 1),
            "pct_trust": round(100 * sum(f["has_trust"] for f in feats) / len(feats), 1),
            "pct_multi_pred": round(100 * sum(f["has_multi_pred"] for f in feats) / len(feats), 1),
            "pct_unseen_pred": round(100 * sum(f["has_unseen_pred"] for f in feats) / len(feats), 1),
            "pct_random_pred": round(100 * sum(f["has_random_pred"] for f in feats) / len(feats), 1),
            "pct_non_ascii": round(100 * sum(f["has_non_ascii_name"] for f in feats) / len(feats), 1),
            "pct_can_it": round(100 * sum(f["has_can_it"] for f in feats) / len(feats), 1),
            "pct_non_speakers": round(100 * sum(f["n_non_speakers"] > 0 for f in feats) / len(feats), 1),
            "unique_hdr_preds": len(set(p for f in feats for p in f["hdr_preds"])),
        }
        profile[sname] = prof
        print(f"  {sname:5s}: {json.dumps(prof)}")

    # 3. Stratified analysis of Run 1 and Run 3 on Set 2 and Set 3
    print("\n=== 3. STRATIFIED ANALYSIS (RUN 1 & RUN 3 ON SET 3) ===")
    strat = {}
    for rn in (1, 3):
        strat[f"run{rn}"] = {}
        print(f"\n--- Run {rn} on Set 3 ---")
        s3 = by_set["set3"]

        # By node count buckets
        buckets = [
            ("<=100", lambda f: f["n_nodes"] <= 100),
            ("101-200", lambda f: 101 <= f["n_nodes"] <= 200),
            ("201-250", lambda f: 201 <= f["n_nodes"] <= 250),
            ("251-300", lambda f: 251 <= f["n_nodes"] <= 300),
            ("301+", lambda f: f["n_nodes"] >= 301),
        ]
        b_res = {}
        for bname, fn in buckets:
            sub = [r for r in s3 if fn(all_feats[r["id"]])]
            if not sub:
                continue
            bm = binary_macro_f1([r["binary"] for r in sub], [runs[rn][r["id"]]["binary"] for r in sub])
            mm = multilabel_metrics([r["multi_label"] for r in sub], [runs[rn][r["id"]]["multi_label"] for r in sub])
            b_res[bname] = {"n": len(sub), "bin_f1": round(bm["binary_macro_f1"], 4), "ml_em": round(mm["multilabel_exact"], 4), "ml_f1": round(mm["multilabel_f1"], 4)}
            print(f"  Nodes {bname:8s} (n={len(sub):3d}) | Bin F1={bm['binary_macro_f1']:.3f} | ML EM={mm['multilabel_exact']:.3f} | ML F1={mm['multilabel_f1']:.3f}")
        strat[f"run{rn}"]["set3_by_nodes"] = b_res

        # By max depth buckets
        d_buckets = [
            ("<=20", lambda f: f["max_depth"] <= 20),
            ("21-50", lambda f: 21 <= f["max_depth"] <= 50),
            ("51-100", lambda f: 51 <= f["max_depth"] <= 100),
            ("101+", lambda f: f["max_depth"] >= 101),
        ]
        d_res = {}
        for bname, fn in d_buckets:
            sub = [r for r in s3 if fn(all_feats[r["id"]])]
            if not sub:
                continue
            bm = binary_macro_f1([r["binary"] for r in sub], [runs[rn][r["id"]]["binary"] for r in sub])
            mm = multilabel_metrics([r["multi_label"] for r in sub], [runs[rn][r["id"]]["multi_label"] for r in sub])
            d_res[bname] = {"n": len(sub), "bin_f1": round(bm["binary_macro_f1"], 4), "ml_em": round(mm["multilabel_exact"], 4), "ml_f1": round(mm["multilabel_f1"], 4)}
            print(f"  Depth {bname:8s} (n={len(sub):3d}) | Bin F1={bm['binary_macro_f1']:.3f} | ML EM={mm['multilabel_exact']:.3f} | ML F1={mm['multilabel_f1']:.3f}")
        strat[f"run{rn}"]["set3_by_depth"] = d_res

        # By Set 3 shift dimension (present vs absent)
        dims = [
            ("has_trust", "Trust distractors"),
            ("has_invert", "Inverted quotes"),
            ("has_multi_pred", "Multi-predicate header"),
            ("has_unseen_pred", "Unseen predicate"),
            ("has_random_pred", "Random-string predicate"),
            ("has_non_ascii_name", "Non-ASCII names"),
        ]
        dim_res = {}
        for key, label in dims:
            dim_res[key] = {}
            for val in (False, True):
                sub = [r for r in s3 if all_feats[r["id"]][key] == val]
                if not sub:
                    continue
                bm = binary_macro_f1([r["binary"] for r in sub], [runs[rn][r["id"]]["binary"] for r in sub])
                mm = multilabel_metrics([r["multi_label"] for r in sub], [runs[rn][r["id"]]["multi_label"] for r in sub])
                dim_res[key][str(val)] = {
                    "n": len(sub),
                    "bin_f1": round(bm["binary_macro_f1"], 4),
                    "bin_acc": round(bm["binary_acc"], 4),
                    "ml_em": round(mm["multilabel_exact"], 4),
                    "ml_f1": round(mm["multilabel_f1"], 4),
                }
                tag = "YES" if val else "NO "
                print(f"  {label:24s} [{tag}] (n={len(sub):3d}) | Bin F1={bm['binary_macro_f1']:.3f} | ML EM={mm['multilabel_exact']:.3f} | ML F1={mm['multilabel_f1']:.3f}")
        strat[f"run{rn}"]["set3_by_shift"] = dim_res

        # Also check Set 2 by node count
        s2 = by_set["set2"]
        s2_b = {}
        for bname, fn in [
            ("<=50", lambda f: f["n_nodes"] <= 50),
            ("51-150", lambda f: 51 <= f["n_nodes"] <= 150),
            ("151-250", lambda f: 151 <= f["n_nodes"] <= 250),
            ("251+", lambda f: f["n_nodes"] >= 251),
        ]:
            sub = [r for r in s2 if fn(all_feats[r["id"]])]
            if not sub:
                continue
            bm = binary_macro_f1([r["binary"] for r in sub], [runs[rn][r["id"]]["binary"] for r in sub])
            mm = multilabel_metrics([r["multi_label"] for r in sub], [runs[rn][r["id"]]["multi_label"] for r in sub])
            s2_b[bname] = {"n": len(sub), "bin_f1": round(bm["binary_macro_f1"], 4), "ml_em": round(mm["multilabel_exact"], 4), "ml_f1": round(mm["multilabel_f1"], 4)}
        strat[f"run{rn}"]["set2_by_nodes"] = s2_b

    # 4. Detailed Error Taxonomy for Run 1 on Set 2 & Set 3
    print("\n=== 4. RUN 1 DETAILED ERROR TAXONOMY ===")
    err_summary = {}
    for sname in ("set2", "set3"):
        sub = by_set[sname]
        ml_errs = []
        bin_errs = []
        tag_counts = Counter()
        primary_counts = Counter()
        trust_cross = Counter()
        for r in sub:
            pr = runs[1][r["id"]]
            f = all_feats[r["id"]]
            gt_ml = {x.strip().lower() for x in r["multi_label"]}
            pr_ml = {x.strip().lower() for x in pr["multi_label"]}
            if pr["binary"].lower() != r["binary"].lower():
                bin_errs.append((r["id"], r["binary"], pr["binary"], f["has_trust"], f["has_invert"], f["has_random_pred"], f["has_non_ascii_name"], f["n_nodes"]))
            if gt_ml != pr_ml:
                g = parse_part_prompt_v2(r["multi_label_prompt"])
                info = _classify_ml_error(r["multi_label"], pr["multi_label"], g, f)
                for tg in info["tags"]:
                    tag_counts[tg] += 1
                primary_counts[info["primary_tag"]] += 1
                combo = (
                    ("trust" if f["has_trust"] else "")
                    + ("+inv" if f["has_invert"] else "")
                    + ("+rand" if f["has_random_pred"] else "")
                    + ("+nonascii" if f["has_non_ascii_name"] else "")
                ).lstrip("+") or "clean_other"
                trust_cross[combo] += 1
                ml_errs.append({"id": r["id"], "feat_flags": combo, "n_nodes": f["n_nodes"], "hdr_preds": f["hdr_preds"], **info})

        err_summary[sname] = {
            "n_bin_err": len(bin_errs),
            "n_ml_err": len(ml_errs),
            "primary_tag_counts": dict(primary_counts),
            "all_tag_counts": dict(tag_counts),
            "shift_combo_counts": dict(trust_cross),
            "sample_errors": ml_errs[:15],
        }
        print(f"\nRun 1 {sname}: {len(bin_errs)} Binary errors, {len(ml_errs)} Multi-label errors")
        print("  Primary error tags:", dict(primary_counts))
        print("  All error tags:    ", dict(tag_counts))
        print("  Shift combos:      ", dict(trust_cross))
        print("  Sample ML errors:")
        for e in ml_errs[:8]:
            print(f"    {e['id']} ({e['feat_flags']}, n={e['n_nodes']}, preds={e['hdr_preds']}): {e['primary_tag']} fn={e['n_fn']} fp={e['n_fp']} spell={e['spelling_pairs']} oov={e['oov_fp']} fn_ex={e['fn_sample'][:2]} fp_ex={e['fp_sample'][:2]}")

    # Check Run 1 Set 3 mutual exclusivity of shift dimensions (how Set 3 is partitioned!)
    print("\n=== 5. SET 3 PARTITION STRUCTURE (SHIFT COMBINATIONS) ===")
    s3_combos = Counter()
    s3_combo_r1_ml = defaultdict(list)
    s3_combo_r1_bin = defaultdict(list)
    s3_combo_r3_ml = defaultdict(list)
    for r in by_set["set3"]:
        f = all_feats[r["id"]]
        flags = []
        if f["has_trust"]: flags.append("trust")
        if f["has_invert"]: flags.append("invert")
        if f["has_multi_pred"]: flags.append("multi_pred")
        if f["has_random_pred"]: flags.append("random_pred")
        elif f["has_unseen_pred"]: flags.append("unseen_pred")
        if f["has_non_ascii_name"]: flags.append("non_ascii")
        key = "+".join(flags) if flags else "none_detected"
        s3_combos[key] += 1
        gt_ml = {x.strip().lower() for x in r["multi_label"]}
        s3_combo_r1_ml[key].append(int({x.strip().lower() for x in runs[1][r["id"]]["multi_label"]} == gt_ml))
        s3_combo_r1_bin[key].append(int(runs[1][r["id"]]["binary"].lower() == r["binary"].lower()))
        s3_combo_r3_ml[key].append(int({x.strip().lower() for x in runs[3][r["id"]]["multi_label"]} == gt_ml))

    s3_partitions = {}
    for k, cnt in s3_combos.most_common():
        r1m = sum(s3_combo_r1_ml[k]) / cnt
        r1b = sum(s3_combo_r1_bin[k]) / cnt
        r3m = sum(s3_combo_r3_ml[k]) / cnt
        s3_partitions[k] = {"n": cnt, "r1_ml_em": round(r1m, 4), "r1_bin_acc": round(r1b, 4), "r3_ml_em": round(r3m, 4)}
        print(f"  {k:40s} n={cnt:4d} | R1 BinAcc={r1b:.3f} R1 MLEM={r1m:.3f} | R3 MLEM={r3m:.3f}")

    # Save full JSON
    OUT_JSON.write_text(
        json.dumps(
            {
                "scores": scores,
                "profile": profile,
                "stratified": strat,
                "run1_errors": err_summary,
                "set3_partitions": s3_partitions,
            },
            indent=2,
        )
    )
    print(f"\nSaved full analysis to {OUT_JSON}")


if __name__ == "__main__":
    main()
