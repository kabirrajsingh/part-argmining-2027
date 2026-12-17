#!/usr/bin/env bash
set -euo pipefail

cd /content/part
mkdir -p runs results submissions
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MODEL="Qwen/Qwen2.5-7B-Instruct"

echo "============================================================"
echo "[STAGE 1] Train QLoRA Semantic Argument-Graph Extractor"
echo "============================================================"
python3 -u src/train_qlora.py \
  --model_id "$MODEL" \
  --train_jsonl data/splits/train_extractor_sft.jsonl \
  --output_dir runs/extractor_qwen25_7b_qlora \
  --mode extractor \
  --epochs 2 --batch_size 2 --grad_accum 8 --lr 1.5e-4 \
  --lora_r 32 --lora_alpha 64 --save_steps 80 --seed 42

echo "============================================================"
echo "[STAGE 2] Eval: Neuro-Symbolic QLoRA (Single & Cross-Verified)"
echo "============================================================"
ADAPTER="runs/extractor_qwen25_7b_qlora/final_adapter"

for sp in val_id val_ood_med val_ood_hard; do
  python3 -u src/run_part_eval.py \
    --model_id "$MODEL" --adapter_dir "$ADAPTER" --mode neurosym \
    --input "data/splits/${sp}.jsonl" \
    --output "results/preds_neurosym_sft_${sp}.jsonl" \
    --chunk_size 16 --batch_size 24 --eval
done

for sp in val_id val_ood_med val_ood_hard; do
  python3 -u src/run_part_eval.py \
    --model_id "$MODEL" --adapter_dir "$ADAPTER" --mode neurosym --cross_verify \
    --input "data/splits/${sp}.jsonl" \
    --output "results/preds_neurosym_sft_xver_${sp}.jsonl" \
    --chunk_size 16 --batch_size 24 --eval
done

echo "============================================================"
echo "[STAGE 2B] Dry-Run Submissions on sample_test.jsonl (3 Runs)"
echo "============================================================"
python3 -u src/predict_submission.py \
  --test data/sample_test.jsonl \
  --output submissions/kabirrajsingh_1_sample.jsonl \
  --strategy neurosym_sft_verified \
  --model_id "$MODEL" --adapter_dir "$ADAPTER" --batch_size 24

python3 -u src/predict_submission.py \
  --test data/sample_test.jsonl \
  --output submissions/kabirrajsingh_2_sample.jsonl \
  --strategy hybrid_guarded \
  --model_id "$MODEL" --adapter_dir "$ADAPTER" --batch_size 24

python3 -u src/predict_submission.py \
  --test data/sample_test.jsonl \
  --output submissions/kabirrajsingh_3_sample.jsonl \
  --strategy neurosym_zeroshot \
  --model_id "$MODEL" --batch_size 24

echo "============================================================"
echo "[STAGE 3] Zero-Shot Baselines (Fair Concise E2E & Zero-Shot Neuro-Sym)"
echo "============================================================"
for sp in val_id val_ood_med val_ood_hard; do
  python3 -u src/run_part_eval.py \
    --model_id "$MODEL" --mode e2e \
    --input "data/splits/${sp}.jsonl" \
    --output "results/preds_e2e_zs_fair_${sp}.jsonl" \
    --batch_size 12 --max_items 120 --eval
done

for sp in val_id val_ood_med val_ood_hard; do
  python3 -u src/run_part_eval.py \
    --model_id "$MODEL" --mode neurosym \
    --input "data/splits/${sp}.jsonl" \
    --output "results/preds_neurosym_zs_${sp}.jsonl" \
    --chunk_size 16 --batch_size 24 --max_items 120 --eval
done

echo "============================================================"
echo "[STAGE 4] Train & Eval Baseline B2: QLoRA End-to-End 7B"
echo "============================================================"
python3 -u src/train_qlora.py \
  --model_id "$MODEL" \
  --train_jsonl data/splits/train_e2e_sft.jsonl \
  --output_dir runs/e2e_qwen25_7b_qlora \
  --mode e2e \
  --max_steps 150 --batch_size 2 --grad_accum 8 --lr 1.5e-4 \
  --lora_r 32 --lora_alpha 64 --save_steps 75 --seed 42

E2E_ADAPTER="runs/e2e_qwen25_7b_qlora/final_adapter"
for sp in val_id val_ood_med val_ood_hard; do
  python3 -u src/run_part_eval.py \
    --model_id "$MODEL" --adapter_dir "$E2E_ADAPTER" --mode e2e \
    --input "data/splits/${sp}.jsonl" \
    --output "results/preds_e2e_sft_${sp}.jsonl" \
    --batch_size 12 --max_items 120 --eval
done

echo "============================================================"
echo "ALL STAGES COMPLETE!"
echo "============================================================"
touch /content/part/PIPELINE_DONE
