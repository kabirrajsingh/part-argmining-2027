"""Final comparison + packaging for the 3 PART2027 runs (Dec 2026)."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
test = [json.loads(l) for l in (ROOT / "data" / "test.jsonl").open()]
by_id = {r["id"]: r for r in test}

runs = {}
for n in (1, 2, 3):
    p = ROOT / "submissions" / f"kabirrajsingh_{n}.jsonl"
    if p.exists():
        rows = [json.loads(l) for l in p.open() if l.strip()]
        runs[n] = {r["id"]: r for r in rows}
        ids = [r["id"] for r in rows]
        assert ids == [r["id"] for r in test], f"run {n}: id order/count mismatch ({len(rows)} rows)"
        assert all(r["binary"] in ("yes", "no") for r in rows), f"run {n}: bad binary values"
        assert all(isinstance(r["multi_label"], list) for r in rows), f"run {n}: bad ml"

print(f"loaded runs: {sorted(runs)}")
sets = {"T1": test[:1000], "T2": test[1000:2000], "T3": test[2000:3000]}
for name, sl in sets.items():
    ids = [r["id"] for r in sl]
    parts = []
    for n in sorted(runs):
        b = Counter(runs[n][i]["binary"] for i in ids)
        ml_med = sorted(len(runs[n][i]["multi_label"]) for i in ids)[500]
        parts.append(f"r{n}: yes={b.get('yes',0)} ml_med={ml_med}")
    print(f"{name} | {' | '.join(parts)}")

# pairwise agreement per set
if len(runs) >= 2:
    keys = sorted(runs)
    for a in keys:
        for b in keys:
            if a >= b:
                continue
            print(f"--- agreement run{a} vs run{b} ---")
            for name, sl in sets.items():
                ids = [r["id"] for r in sl]
                ba = sum(1 for i in ids if runs[a][i]["binary"] == runs[b][i]["binary"])
                ma = sum(
                    1 for i in ids
                    if sorted(map(str.lower, runs[a][i]["multi_label"]))
                    == sorted(map(str.lower, runs[b][i]["multi_label"]))
                )
                print(f"  {name}: binary {ba}/1000 | ml {ma}/1000")

# T3 trust-line puzzles: how do the runs differ there?
trust_re = None
if len(runs) >= 2:
    import re
    trust_re = re.compile(r"Witness .+? says they trust .+", re.I)
    trust_ids = [r["id"] for r in test[2000:3000] if trust_re.search(r["binary_prompt"])]
    a, b = keys[0], keys[1]
    both_same = sum(
        1 for i in trust_ids
        if sorted(map(str.lower, runs[a][i]["multi_label"]))
        == sorted(map(str.lower, runs[b][i]["multi_label"]))
    )
    print(f"T3 trust-puzzles ({len(trust_ids)}): run{a} vs run{b} ml agreement {both_same}/{len(trust_ids)}")
