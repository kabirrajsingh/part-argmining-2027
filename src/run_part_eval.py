"""Batched GPU inference & evaluation runner for PART (E2E & Neuro-Symbolic + Cross-Prompt Verification).

100% open-weight <=8B models only; append-and-flush JSONL caching for full resumability.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval import evaluate_predictions, validate_submission
from solver import ArgumentGraph, graphs_match, solve_grounded
from text_utils import (
    build_extractor_prompt,
    chunk_sentences,
    graph_from_triples,
    parse_extractor_output,
    split_prompt_sentences,
)
from train_qlora import SYSTEM_MSG_E2E, SYSTEM_MSG_EXTRACTOR


class VLLMBackend:
    """Drop-in vLLM inference backend for fast Dec-7 full-test (3,000-item) generation."""

    def __init__(self, model_path: str, gpu_memory_utilization: float = 0.88):
        from vllm import LLM

        self.llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=4096,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
        )

    def generate_texts(self, rendered_prompts: List[str], max_new_tokens: int) -> List[str]:
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        outs = self.llm.generate(rendered_prompts, params, use_tqdm=False)
        return [o.outputs[0].text.strip() if o.outputs else "" for o in outs]


def load_model_and_tokenizer(
    model_id: str,
    adapter_dir: Optional[Path],
    load_4bit: bool = False,
    use_vllm: bool = False,
    merged_cache_dir: Optional[Path] = None,
):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if use_vllm:
        vllm_model_path = model_id
        if adapter_dir and adapter_dir.exists():
            out_dir = merged_cache_dir or (adapter_dir.parent / "merged_bf16")
            if not (out_dir / "config.json").exists():
                print(f"[vLLM] Merging LoRA adapter {adapter_dir} -> {out_dir} ...", flush=True)
                base = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
                )
                merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
                out_dir.mkdir(parents=True, exist_ok=True)
                merged.save_pretrained(str(out_dir))
                tok.save_pretrained(str(out_dir))
                del merged, base
            vllm_model_path = str(out_dir)
        return VLLMBackend(vllm_model_path), tok

    if load_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        if adapter_dir and adapter_dir.exists():
            model = PeftModel.from_pretrained(model, str(adapter_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        if adapter_dir and adapter_dir.exists():
            model = PeftModel.from_pretrained(model, str(adapter_dir))
            model = model.merge_and_unload()

    model.eval()
    return model, tok


@torch.inference_mode()
def generate_batch(
    model,
    tok,
    user_prompts: List[str],
    system_msg: str,
    max_new_tokens: int = 384,
    batch_size: int = 16,
) -> List[str]:
    rendered = [
        tok.apply_chat_template(
            [{"role": "system", "content": system_msg}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in user_prompts
    ]
    if isinstance(model, VLLMBackend):
        return model.generate_texts(rendered, max_new_tokens=max_new_tokens)

    # Sort by length for efficient batched decoding without wasted padding
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
    outputs = [""] * len(rendered)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        sub = [rendered[i] for i in idxs]
        enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=4096)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for bi, orig_i in enumerate(idxs):
            out_ids = gen[bi][in_len:]
            outputs[orig_i] = tok.decode(out_ids, skip_special_tokens=True).strip()
    return outputs


def parse_e2e_binary(text: str) -> str:
    m = re.findall(r"answer\s*:\s*(yes|no)\b", text, re.I)
    if m:
        return m[-1].lower()
    m2 = re.findall(r"\b(yes|no)\b", text, re.I)
    return m2[-1].lower() if m2 else "no"


def parse_e2e_multilabel(text: str) -> List[str]:
    # Look for list after Answer: [...]
    m = re.search(r"answer\s*:\s*(\[[^\]]*\])", text, re.I | re.S)
    if not m:
        m = re.search(r"(\[[^\]]*\])", text, re.S)
    if m:
        raw = m.group(1)
        try:
            val = ast.literal_eval(raw)
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
        except Exception:
            inner = raw.strip("[]")
            return [x.strip().strip("\"' ") for x in inner.split(",") if x.strip().strip("\"' ")]
    # Fallback comma list after Answer:
    m2 = re.search(r"answer\s*:\s*(.+)$", text, re.I | re.M)
    if m2:
        return [x.strip().strip("\"' .") for x in m2.group(1).split(",") if x.strip().strip("\"' .")]
    return []


def extract_graphs_for_prompts(
    model,
    tok,
    prompts: List[str],
    chunk_size: int = 16,
    batch_size: int = 24,
) -> List[Tuple[ArgumentGraph, List[Tuple[str, Tuple[str, Optional[str], Optional[str]]]]]]:
    """Run batched chunked extraction across many prompts in one fast pass."""
    all_chunks: List[str] = []
    chunk_meta: List[Tuple[int, List[str]]] = []  # (prompt_idx, sentences)

    for pi, pr in enumerate(prompts):
        sents = split_prompt_sentences(pr)
        for ch in chunk_sentences(sents, chunk_size=chunk_size):
            all_chunks.append(build_extractor_prompt(ch))
            chunk_meta.append((pi, ch))

    raw_outs = generate_batch(
        model,
        tok,
        all_chunks,
        system_msg=SYSTEM_MSG_EXTRACTOR,
        max_new_tokens=360,
        batch_size=batch_size,
    )

    per_prompt_triples: List[List[Tuple[str, Optional[str], Optional[str]]]] = [[] for _ in prompts]
    per_prompt_sent_triples: List[List[Tuple[str, Tuple[str, Optional[str], Optional[str]]]]] = [
        [] for _ in prompts
    ]

    for (pi, sents), out_txt in zip(chunk_meta, raw_outs):
        parsed = parse_extractor_output(out_txt, expected_n=len(sents))
        for idx_1, s in enumerate(sents, 1):
            tr = parsed.get(idx_1, ("N", None, None))
            per_prompt_triples[pi].append(tr)
            per_prompt_sent_triples[pi].append((s, tr))

    results = []
    for pi, pr in enumerate(prompts):
        g = graph_from_triples(per_prompt_triples[pi], fallback_prompt=pr)
        results.append((g, per_prompt_sent_triples[pi]))
    return results


def reconcile_graphs_cross_prompt(
    model,
    tok,
    g_bin: ArgumentGraph,
    st_bin: List[Tuple[str, Tuple[str, Optional[str], Optional[str]]]],
    g_ml: ArgumentGraph,
    st_ml: List[Tuple[str, Tuple[str, Optional[str], Optional[str]]]],
    bin_prompt: str,
    ml_prompt: str,
) -> Tuple[ArgumentGraph, ArgumentGraph, bool, bool]:
    """Cross-prompt consistency verification between binary_prompt & multi_label_prompt.

    Since both prompts encode the exact same attack graph in different orders:
    - If graphs agree and have no cycles -> verified!
    - If they disagree or contain a cycle -> re-extract only the disagreeing sentences
      individually (1 sentence per call = zero interference) and take the majority/verified edge!
    """
    sol_b = solve_grounded(g_bin)
    sol_m = solve_grounded(g_ml)
    if graphs_match(g_bin, g_ml) and not sol_b.undecided and not sol_m.undecided:
        return g_bin, g_ml, True, False

    # Find sentences whose extracted edge appears in only one view OR participates in a cycle
    e_bin = {(a.lower(), t.lower()) for a, t in g_bin.attacks}
    e_ml = {(a.lower(), t.lower()) for a, t in g_ml.attacks}
    sym_diff = e_bin ^ e_ml
    cycle_nodes = {w.lower() for w in (sol_b.undecided | sol_m.undecided)}

    # Also detect isolated (degree-0) witnesses appearing in only ONE view
    # (e.g. a metadata line like "Observer log: ..." misclassified as a witness claim in one view)
    w_bin_l = {w.lower() for w in g_bin.witnesses}
    w_ml_l = {w.lower() for w in g_ml.witnesses}
    w_sym_diff = w_bin_l ^ w_ml_l

    suspect_sents: List[str] = []
    seen_s = set()
    for s, (k, a1, a2) in st_bin + st_ml:
        bad = False
        if k == "A" and a1 and a2:
            if (a1.lower(), a2.lower()) in sym_diff or a1.lower() in cycle_nodes or a2.lower() in cycle_nodes:
                bad = True
        elif k == "C" and a1 and a1.lower() in w_sym_diff:
            bad = True
        elif k == "N":
            # Also check if a non-header sentence was accidentally dropped in one view
            if len(s) > 25 and not s.lower().startswith(("the following", "read the", "evidential", "courtroom", "legal evidence", "final ", "end your", "e.g.", "background", "procedural", "observer", "metadata", "the transcript", "question:", "determine ", "based on ", "identify ", "which ")):
                bad = True
        if bad and s not in seen_s:
            seen_s.add(s)
            suspect_sents.append(s)

    if not suspect_sents:
        # Merge consensus edges (intersection + keep claims)
        return g_bin, g_ml, False, False

    # Focused single-sentence re-extraction on suspect sentences only (ultra-clean!)
    single_prompts = [build_extractor_prompt([s]) for s in suspect_sents[:20]]
    re_outs = generate_batch(
        model, tok, single_prompts, system_msg=SYSTEM_MSG_EXTRACTOR, max_new_tokens=80, batch_size=16
    )
    verified_map: Dict[str, Tuple[str, Optional[str], Optional[str]]] = {}
    for s, out_txt in zip(suspect_sents[:20], re_outs):
        p = parse_extractor_output(out_txt, expected_n=1)
        if 1 in p:
            verified_map[s] = p[1]

    def _rebuild(st_list, fallback_p):
        fixed = [verified_map.get(s, tr) for s, tr in st_list]
        return graph_from_triples(fixed, fallback_prompt=fallback_p)

    g_bin_new = _rebuild(st_bin, bin_prompt)
    g_ml_new = _rebuild(st_ml, ml_prompt)
    # Share target_claim & ensure consistent attack graph across both views
    if not g_bin_new.target_claim and g_bin.target_claim:
        g_bin_new.target_claim = g_bin.target_claim
    # If still slightly different, use intersection of high-confidence edges + union of verified edges
    if not graphs_match(g_bin_new, g_ml_new):
        # Prefer the graph with 0 undecided nodes and closer witness count
        sb2 = solve_grounded(g_bin_new)
        sm2 = solve_grounded(g_ml_new)
        if not sb2.undecided and sm2.undecided:
            g_ml_new = g_bin_new
        elif not sm2.undecided and sb2.undecided:
            g_bin_new.witnesses = g_ml_new.witnesses
            g_bin_new.attacks = g_ml_new.attacks
            g_bin_new.claims = g_ml_new.claims

    return g_bin_new, g_ml_new, False, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter_dir", type=Path, default=None)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--mode", choices=["e2e", "neurosym"], required=True)
    ap.add_argument("--cross_verify", action="store_true", help="Enable binary<->multilabel cross-prompt verification")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--chunk_size", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--max_items", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.input.open() if l.strip()]
    if args.max_items > 0:
        rows = rows[: args.max_items]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if args.output.exists():
        for l in args.output.open():
            if l.strip():
                try:
                    done_ids.add(json.loads(l)["id"])
                except Exception:
                    pass
    todo = [r for r in rows if r["id"] not in done_ids]
    print(f"[EvalRunner] mode={args.mode} input={args.input.name} total={len(rows)} cached={len(done_ids)} todo={len(todo)}", flush=True)

    t0 = time.time()
    stats = Counter()
    if todo:
        model, tok = load_model_and_tokenizer(args.model_id, args.adapter_dir, load_4bit=args.load_4bit)
        # Process in resumable waves of 40 puzzles so checkpoints flush frequently
        wave_sz = 40
        with args.output.open("a") as fout:
            for ws in range(0, len(todo), wave_sz):
                wave = todo[ws : ws + wave_sz]
                if args.mode == "e2e":
                    bin_outs = generate_batch(
                        model, tok, [r["binary_prompt"] for r in wave],
                        system_msg=SYSTEM_MSG_E2E, max_new_tokens=64, batch_size=args.batch_size,
                    )
                    ml_outs = generate_batch(
                        model, tok, [r["multi_label_prompt"] for r in wave],
                        system_msg=SYSTEM_MSG_E2E, max_new_tokens=384, batch_size=args.batch_size,
                    )
                    for r, bo, mo in zip(wave, bin_outs, ml_outs):
                        rec = {
                            "id": r["id"],
                            "binary": parse_e2e_binary(bo),
                            "multi_label": parse_e2e_multilabel(mo),
                        }
                        fout.write(json.dumps(rec) + "\n")
                else:
                    bin_res = extract_graphs_for_prompts(
                        model, tok, [r["binary_prompt"] for r in wave],
                        chunk_size=args.chunk_size, batch_size=args.batch_size,
                    )
                    if args.cross_verify:
                        ml_res = extract_graphs_for_prompts(
                            model, tok, [r["multi_label_prompt"] for r in wave],
                            chunk_size=args.chunk_size, batch_size=args.batch_size,
                        )
                    else:
                        ml_res = bin_res

                    for r, (g_b, st_b), (g_m, st_m) in zip(wave, bin_res, ml_res):
                        if args.cross_verify:
                            g_b, g_m, agreed, repaired = reconcile_graphs_cross_prompt(
                                model, tok, g_b, st_b, g_m, st_m,
                                r["binary_prompt"], r["multi_label_prompt"],
                            )
                            stats["agreed" if agreed else "disagreed"] += 1
                            if repaired:
                                stats["repaired"] += 1
                        sol_b = solve_grounded(g_b)
                        sol_m = solve_grounded(g_m)
                        if sol_b.undecided or sol_m.undecided:
                            stats["had_cycle"] += 1
                        rec = {
                            "id": r["id"],
                            "binary": sol_b.binary_answer or "no",
                            "multi_label": sorted(sol_m.believable),
                        }
                        fout.write(json.dumps(rec) + "\n")
                fout.flush()
                torch.cuda.empty_cache()
                done_now = len(done_ids) + ws + len(wave)
                print(
                    f"  [wave] {done_now}/{len(rows)} ({(time.time()-t0)/60.0:.1f}m) stats={dict(stats)}",
                    flush=True,
                )

    if args.max_items == 0:
        ok, errs = validate_submission(args.input, args.output)
        assert ok, f"Validation failed: {errs[:5]}"
    if args.eval:
        # Evaluate only on rows present
        gold_map = {r["id"]: r for r in rows}
        pred_map = {r["id"]: r for r in (json.loads(l) for l in args.output.open() if l.strip())}
        ids = [r["id"] for r in rows if r["id"] in pred_map]
        from eval import binary_macro_f1, multilabel_metrics
        res = {}
        res.update(binary_macro_f1([gold_map[i]["binary"] for i in ids], [pred_map[i]["binary"] for i in ids]))
        res.update(multilabel_metrics([gold_map[i]["multi_label"] for i in ids], [pred_map[i]["multi_label"] for i in ids]))
        res["stats"] = dict(stats)
        print(f"RESULT {args.output.name}: {json.dumps(res, indent=2)}", flush=True)
        (args.output.with_suffix(".metrics.json")).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
