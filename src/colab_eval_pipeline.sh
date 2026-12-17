#!/usr/bin/env bash
set -euo pipefail

cd /content/part
mkdir -p runs results submissions
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MODEL="Qwen/Qwen2.5-7B-Instruct"
ADAPTER="runs/extractor_qwen25_7b_qlora/final_adapter"

echo "============================================================"
echo "[PHASE A] Full Eval: Fine-Tuned Neuro-Symbolic 7B (Single + Cross-Verified) + Run 1 Sample"
echo "============================================================"
python3 -u src/eval_suite_fast.py \
  --suite sft_neurosym \
  --model_id "$MODEL" --adapter_dir "$ADAPTER" \
  --batch_size 20

echo "============================================================"
echo "[PHASE B] Dry-Run Run 2 (Guarded Hybrid) on sample_test.jsonl"
echo "============================================================"
python3 -u src/predict_submission.py \
  --test data/sample_test.jsonl \
  --output submissions/kabirrajsingh_2_sample.jsonl \
  --strategy hybrid_guarded \
  --model_id "$MODEL" --adapter_dir "$ADAPTER" --batch_size 20

echo "============================================================"
echo "[PHASE C] Zero-Shot Baselines (Fair E2E + Zero-Shot Neuro-Symbolic) + Run 3 Sample"
echo "============================================================"
python3 -u src/eval_suite_fast.py \
  --suite zeroshot_all \
  --model_id "$MODEL" \
  --batch_size 20

echo "============================================================"
echo "[PHASE D] Train & Eval Baseline B2: QLoRA End-to-End 7B (60 steps)"
echo "============================================================"
python3 -u src/train_qlora.py \
  --model_id "$MODEL" \
  --train_jsonl data/splits/train_e2e_sft.jsonl \
  --output_dir runs/e2e_qwen25_7b_qlora \
  --mode e2e \
  --max_steps 60 --batch_size 2 --grad_accum 8 --lr 1.5e-4 \
  --lora_r 32 --lora_alpha 64 --save_steps 30 --seed 42

python3 -u src/eval_suite_fast.py \
  --suite sft_e2e \
  --model_id "$MODEL" --adapter_dir runs/e2e_qwen25_7b_qlora/final_adapter \
  --batch_size 8

echo "============================================================"
echo "EVAL PIPELINE COMPLETE!"
echo "============================================================"
touch /content/part/EVAL_PIPELINE_DONE
