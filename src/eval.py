"""Official PART evaluation metrics & JSONL submission validator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def binary_macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, float]:
    assert len(y_true) == len(y_pred) and len(y_true) > 0
    yt = [x.strip().lower() for x in y_true]
    yp = [x.strip().lower() for x in y_pred]
    acc = sum(a == b for a, b in zip(yt, yp)) / len(yt)
    f1s = []
    for cls in ("yes", "no"):
        tp = sum(a == cls and b == cls for a, b in zip(yt, yp))
        fp = sum(a != cls and b == cls for a, b in zip(yt, yp))
        fn = sum(a == cls and b != cls for a, b in zip(yt, yp))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
    return {
        "binary_macro_f1": sum(f1s) / 2.0,
        "binary_acc": acc,
        "binary_f1_yes": f1s[0],
        "binary_f1_no": f1s[1],
        "n_binary": len(yt),
    }


def multilabel_metrics(
    y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]
) -> Dict[str, float]:
    assert len(y_true) == len(y_pred) and len(y_true) > 0
    exact = 0
    f1_sum = 0.0
    for gt_list, pr_list in zip(y_true, y_pred):
        gt = {x.strip().lower() for x in gt_list if x and x.strip()}
        pr = {x.strip().lower() for x in pr_list if x and x.strip()}
        if gt == pr:
            exact += 1
        if not gt and not pr:
            f1_sum += 1.0
        elif not gt or not pr:
            f1_sum += 0.0
        else:
            inter = len(gt & pr)
            prec = inter / len(pr)
            rec = inter / len(gt)
            f1_sum += (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    n = len(y_true)
    return {
        "multilabel_exact": exact / n,
        "multilabel_f1": f1_sum / n,
        "n_multilabel": n,
    }


def evaluate_predictions(
    gold_path: Path | str, pred_path: Path | str
) -> Dict[str, float]:
    gold_path, pred_path = Path(gold_path), Path(pred_path)
    gold = {r["id"]: r for r in (json.loads(l) for l in gold_path.open())}
    preds = {r["id"]: r for r in (json.loads(l) for l in pred_path.open())}

    missing = set(gold) - set(preds)
    extra = set(preds) - set(gold)
    if missing or extra:
        raise ValueError(f"ID mismatch: missing={len(missing)}, extra={len(extra)}")

    ids = list(gold.keys())
    out: Dict[str, float] = {}
    if all("binary" in preds[i] for i in ids) and all("binary" in gold[i] for i in ids):
        out.update(
            binary_macro_f1(
                [gold[i]["binary"] for i in ids],
                [preds[i]["binary"] for i in ids],
            )
        )
    if all("multi_label" in preds[i] for i in ids) and all("multi_label" in gold[i] for i in ids):
        out.update(
            multilabel_metrics(
                [gold[i]["multi_label"] for i in ids],
                [preds[i]["multi_label"] for i in ids],
            )
        )
    return out


def validate_submission(test_path: Path | str, pred_path: Path | str) -> Tuple[bool, List[str]]:
    test_path, pred_path = Path(test_path), Path(pred_path)
    errors: List[str] = []
    expected_ids = [json.loads(l)["id"] for l in test_path.open() if l.strip()]
    expected_set = set(expected_ids)

    seen_ids: Set[str] = set()
    has_bin = 0
    has_ml = 0
    for idx, line in enumerate(pred_path.open(), 1):
        line = line.strip()
        if not line:
            errors.append(f"Line {idx}: empty line")
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"Line {idx}: invalid JSON ({e})")
            continue
        rid = obj.get("id")
        if not isinstance(rid, str):
            errors.append(f"Line {idx}: missing/non-string id")
            continue
        if rid in seen_ids:
            errors.append(f"Line {idx}: duplicate id {rid}")
        seen_ids.add(rid)
        if rid not in expected_set:
            errors.append(f"Line {idx}: unknown id {rid}")
        if "binary" in obj:
            has_bin += 1
            if obj["binary"] not in ("yes", "no"):
                errors.append(f"Line {idx} ({rid}): invalid binary={obj['binary']!r}")
        if "multi_label" in obj:
            has_ml += 1
            ml = obj["multi_label"]
            if not isinstance(ml, list) or not all(isinstance(x, str) for x in ml):
                errors.append(f"Line {idx} ({rid}): multi_label must be list[str]")

    missing = expected_set - seen_ids
    if missing:
        errors.append(f"Missing {len(missing)} test IDs (e.g. {sorted(missing)[:5]})")
    if has_bin and has_bin != len(expected_ids):
        errors.append(f"Partial binary predictions: {has_bin}/{len(expected_ids)}")
    if has_ml and has_ml != len(expected_ids):
        errors.append(f"Partial multi_label predictions: {has_ml}/{len(expected_ids)}")
    if not has_bin and not has_ml:
        errors.append("No binary or multi_label predictions found")

    return (len(errors) == 0), errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, help="Gold JSONL (for evaluation)")
    ap.add_argument("--test", type=Path, help="Test JSONL (for validation)")
    ap.add_argument("--pred", type=Path, required=True, help="Prediction JSONL")
    args = ap.parse_args()

    if args.test:
        ok, errs = validate_submission(args.test, args.pred)
        if ok:
            print(f"[VALID] {args.pred} matches {args.test} cleanly.")
        else:
            print(f"[INVALID] {len(errs)} errors:")
            for e in errs[:20]:
                print(" -", e)
            sys.exit(1)

    if args.gold:
        res = evaluate_predictions(args.gold, args.pred)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
