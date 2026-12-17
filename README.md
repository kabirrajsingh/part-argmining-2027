# PART 2027 — Neuro-Symbolic QLoRA (<=8B) Argumentative Reasoning

System repository for **Kabir Raj Singh** at the **Parameterized Argumentative Reasoning Task (PART 2027)**, 14th Workshop on Argument Mining ([ArgMining 2027 @ EACL 2027](https://argpart.github.io/)).

- **System Paper:** [paper/main.pdf](paper/main.pdf)
- **QLoRA Adapter Weights (Apache-2.0):** [`kabirrajsingh/part2027-qwen25-7b-extractor-qlora`](https://huggingface.co/kabirrajsingh/part2027-qwen25-7b-extractor-qlora)
- **Task Dataset:** [`michiel/argpart`](https://huggingface.co/datasets/michiel/argpart)

---

## Overview

End-to-end 7B models fail long PART chains because computing witness believability across 200+ attack hops requires exact parity tracking, while rule-based regex parsers break when surface templates, predicates, or word orders shift.

Our system decouples sentence-level semantic parsing from graph inference while staying under the **<=8B open-weight** and **zero closed commercial API** constraints:

1. **Sentence Chunker (`src/text_utils.py`):** Splits puzzles up to 469 lines into chunks of `C = 16` sentences while preserving honorifics (`Dr.`, `Prof.`) and quoted strings.
2. **QLoRA Triple Extractor (`src/train_qlora.py`, `src/run_part_eval.py`):** `Qwen/Qwen2.5-7B-Instruct` fine-tuned with 4-bit NF4 QLoRA (`r=32`, `alpha=64`) translates each numbered sentence `[i]` into a flat line:
   - `[i] A|<attacker>|<target>` (credibility attack, preserving accuser -> accused direction)
   - `[i] C|<witness>|<claim>` (witness factual claim)
   - `[i] Q|<claim>` or `[i] Q|MULTI` (query)
   - `[i] N` (rule header, distractor, or metadata)
3. **Label-Free Cross-Prompt Verification:** Extracts graphs separately from the paired `binary_prompt` and `multi_label_prompt`, collects up to 20 sentences touching symmetric graph differences or cycles, and re-extracts each suspect sentence individually.
4. **Two-Pass Builder & Grounded Solver (`src/solver.py`):** Registers only testifying speakers as witnesses and computes Dung's grounded extension `(IN, OUT, UND)` deterministically in worst-case `O(|V|(|V| + |E|))` time (<1 ms/puzzle up to 357 witnesses).

---

## Official PART 2027 Results (Compliant Runs)

Set 3 is the official ranking split (`n=1,000`; 45 compliant runs across 22 compliant teams).

| Run | Strategy | Task 1 Rank | Set 1 Bin F1 | Set 2 Bin F1 | Set 3 Bin F1 (Acc) | Task 2 Rank | Set 1 ML EM | Set 2 ML EM | Set 3 ML EM / F1 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 1** | QLoRA Neuro-Sym + Verify (`neurosym_sft_verified`) | **8** (6th team) | **1.000** | **0.991** | **0.901** (92.8%) | **4** | **1.000** | **0.988** | **0.829** / **0.945** |
| **Run 3** | Zero-Shot Neuro-Sym (`neurosym_zeroshot`) | 29 | 0.920 | 0.816 | 0.671 (74.4%) | 31 | 0.848 | 0.540 | 0.183 / 0.746 |

Across all 3,000 test items, Run 1 achieves **0.966** Task 1 macro-F1 and **0.939** Task 2 strict exact match, including **82.5% strict exact match** on randomized nonce symbols (Set 3 Block 4, vs. 0.0% for zero-shot Run 3). On pre-release OOD validation (`val_ood_hard`, `n=200`), cross-prompt verification lifts strict exact match from 97.5% to 99.5% (`QLoRA Neuro-Sym`).

*(Run 2 was a non-compliant hybrid run with post-release parser edits; it was disclosed to organizers, flagged non-compliant, and excluded from our system evaluation.)*

---

## Repository Layout

```text
.
├── LICENSE                        # Apache-2.0 License
├── requirements.txt               # Python dependencies
├── paper/                         # 4-page ACL system paper sources & figures
│   ├── main.tex
│   ├── main.pdf
│   ├── custom.bib
│   ├── make_figures.py
│   ├── fig_pipeline.pdf
│   └── fig_set3_analysis.pdf
├── results/                       # Aggregated benchmark summaries (metrics JSON + table)
│   ├── benchmark_summary.json
│   ├── official_test_analysis.json
│   ├── table_main.tex
│   └── *.metrics.json
└── src/
    ├── text_utils.py              # Abbreviation-safe chunking & flat triple parsing
    ├── solver.py                  # Two-pass graph builder & Dung grounded solver
    ├── build_splits_and_ood.py    # Pre-release train/val splits + OOD synthetic generator
    ├── train_qlora.py             # 4-bit NF4 QLoRA fine-tuning (extractor & E2E baseline)
    ├── run_part_eval.py           # vLLM / HF batched inference, cross-verify & validation eval
    ├── eval.py                    # Submission validator & official Task 1 / Task 2 metrics
    ├── predict_submission.py      # Resumable end-to-end submission generator (Run 1 / Run 3)
    ├── analyze_official_test.py   # Stratified Set 1-3 & error-mode analysis
    ├── analyze_results.py         # Pre-release validation table aggregator
    ├── baseline_regex.py          # Canonical regex baseline (pre-release comparison)
    └── upload_hf_adapter.py       # Script to upload final_adapter to Hugging Face Hub
```

---

## Reproduction

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Download Dataset (`michiel/argpart`)

Download `train.jsonl`, `sample_test.jsonl`, and official test files from [`michiel/argpart`](https://huggingface.co/datasets/michiel/argpart) into `data/`:

```bash
hf download michiel/argpart --repo-type dataset --local-dir .
```

To run `src/analyze_official_test.py` on all 3,000 labeled test items, concatenate the three labeled 1,000-item test sets into `data/test_labeled.jsonl`.

### 3. Build Local Validation Splits & Synthetic SFT Chunks

Generates `data/splits/` (`train_split.jsonl`, `val_id.jsonl`, `val_ood_med.jsonl`, `val_ood_hard.jsonl`, and `train_extractor_sft.jsonl`):

```bash
python3 src/build_splits_and_ood.py
```

### 4. Obtain Extractor Weights (Download or Retrain)

**Option A — Download released Apache-2.0 adapter (~319 MiB):**

```bash
hf download kabirrajsingh/part2027-qwen25-7b-extractor-qlora \
  --local-dir runs/extractor_qwen25_7b_qlora/final_adapter
```

**Option B — Retrain QLoRA extractor from scratch (~65 min on 1x NVIDIA L4 24GB):**

```bash
python3 src/train_qlora.py \
  --model_id Qwen/Qwen2.5-7B-Instruct \
  --train_jsonl data/splits/train_extractor_sft.jsonl \
  --output_dir runs/extractor_qwen25_7b_qlora \
  --mode extractor \
  --epochs 2 --batch_size 2 --grad_accum 8 --lr 1.5e-4 \
  --lora_r 32 --lora_alpha 64 --save_steps 80 --seed 42
```

### 5. Run Inference (Run 1 and Run 3)

Run 1 (QLoRA Neuro-Symbolic + Cross-Prompt Verification):

```bash
python3 src/predict_submission.py \
  --test data/test_labeled.jsonl \
  --output submissions/kabirrajsingh_1.jsonl \
  --strategy neurosym_sft_verified \
  --model_id Qwen/Qwen2.5-7B-Instruct \
  --adapter_dir runs/extractor_qwen25_7b_qlora/final_adapter \
  --use_vllm --batch_size 24 --wave_size 250
```

Run 3 (Zero-Shot Neuro-Symbolic Baseline):

```bash
python3 src/predict_submission.py \
  --test data/test_labeled.jsonl \
  --output submissions/kabirrajsingh_3.jsonl \
  --strategy neurosym_zeroshot \
  --model_id Qwen/Qwen2.5-7B-Instruct \
  --use_vllm --batch_size 24 --wave_size 250
```

### 6. Error Analysis, Figures & Paper Build

```bash
python3 src/analyze_official_test.py
python3 paper/make_figures.py
cd paper && tectonic main.tex
```

---

## Citation

```bibtex
@inproceedings{singh-2027-part,
  title     = {Kabir Raj Singh at {PART} 2027: Decoupling Neural Semantic Extraction from Exact Grounded Argumentation Solving},
  author    = {Singh, Kabir Raj},
  booktitle = {Proceedings of the 14th Workshop on Argument Mining (ArgMining 2027)},
  year      = {2027},
  address   = {Athens, Greece},
  publisher = {Association for Computational Linguistics}
}
```

## License

All original code, synthetic data generation scripts, and QLoRA adapter weights are released under the **Apache License 2.0** ([LICENSE](LICENSE)). The base model `Qwen/Qwen2.5-7B-Instruct` is licensed under Apache-2.0.
