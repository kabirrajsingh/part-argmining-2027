"""Resumable QLoRA SFT trainer for PART (<=8B open-weight models, zero closed APIs)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training


SYSTEM_MSG_EXTRACTOR = (
    "You are a precise formal-argumentation semantic parser. "
    "Extract exact witness names, directed attack relations, factual claims, and target questions."
)
SYSTEM_MSG_E2E = (
    "You are a logical reasoning assistant solving witness-testimony argumentation puzzles. "
    "Do NOT explain your steps. Output ONLY the final answer line: "
    "'Answer: yes' or 'Answer: no' for binary questions, or "
    "'Answer: [\"Name1\", \"Name2\"]' for multi-label questions."
)


class ChatSFTDataset(Dataset):
    def __init__(
        self,
        jsonl_path: Path,
        tokenizer,
        system_msg: str,
        max_len: int = 1536,
        max_samples: int = 0,
    ) -> None:
        rows = [json.loads(l) for l in jsonl_path.open() if l.strip()]
        if max_samples > 0:
            rows = rows[:max_samples]
        self.samples: List[Dict[str, List[int]]] = []
        skipped = 0
        for r in rows:
            prompt_msgs = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": r["user"]},
            ]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": r["assistant"]}]
            prompt_ids = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                full_msgs, tokenize=True, add_generation_prompt=False
            )
            if hasattr(prompt_ids, "input_ids"):
                prompt_ids = prompt_ids.input_ids
            elif isinstance(prompt_ids, dict):
                prompt_ids = prompt_ids["input_ids"]
            if hasattr(full_ids, "input_ids"):
                full_ids = full_ids.input_ids
            elif isinstance(full_ids, dict):
                full_ids = full_ids["input_ids"]
            if prompt_ids and isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]
            if full_ids and isinstance(full_ids[0], list):
                full_ids = full_ids[0]
            prompt_ids = list(prompt_ids)
            full_ids = list(full_ids)
            if len(full_ids) > max_len:
                skipped += 1
                continue
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            self.samples.append({"input_ids": full_ids, "labels": labels})
        print(f"[Dataset] loaded {len(self.samples)} samples (skipped {skipped} > {max_len} toks)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Dict[str, List[int]]:
        return self.samples[i]


def make_collate(pad_id: int):
    def _collate(batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        labels = []
        attn = []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
            attn.append([1] * len(x["input_ids"]) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }

    return _collate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train_jsonl", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["extractor", "e2e"], default="extractor")
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--save_steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    sys_msg = SYSTEM_MSG_EXTRACTOR if args.mode == "extractor" else SYSTEM_MSG_E2E
    ds = ChatSFTDataset(args.train_jsonl, tokenizer, sys_msg, args.max_len, args.max_samples)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate(tokenizer.pad_token_id),
        drop_last=False,
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    latest_dir = args.output_dir / "latest_adapter"
    state_file = args.output_dir / "train_state.json"
    start_step = 0
    if latest_dir.exists() and (latest_dir / "adapter_config.json").exists():
        print(f"[Resume] Loading existing adapter from {latest_dir}")
        model = PeftModel.from_pretrained(model, str(latest_dir), is_trainable=True)
        if state_file.exists():
            start_step = int(json.loads(state_file.read_text()).get("step", 0))
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(10, int(0.06 * total_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    for _ in range(start_step):
        scheduler.step()

    print(
        f"[Train] mode={args.mode} model={args.model_id} total_steps={total_steps} "
        f"start_step={start_step} eff_bs={args.batch_size * args.grad_accum}"
    )

    model.train()
    opt_step = start_step
    t0 = time.time()
    running_loss = 0.0
    micro = 0
    optimizer.zero_grad()

    log_fp = (args.output_dir / "train_log.jsonl").open("a")
    for epoch in range(1, args.epochs + 10):
        for batch in dl:
            if opt_step >= total_steps:
                break
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.detach().cpu())
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1
                avg_loss = running_loss / args.grad_accum
                running_loss = 0.0
                if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_steps:
                    elapsed = (time.time() - t0) / 60.0
                    vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    rec = {
                        "step": opt_step,
                        "total_steps": total_steps,
                        "loss": round(avg_loss, 4),
                        "lr": scheduler.get_last_lr()[0],
                        "vram_gb": round(vram, 2),
                        "elapsed_min": round(elapsed, 2),
                    }
                    print(
                        f"step {opt_step:4d}/{total_steps} | loss={avg_loss:.4f} | "
                        f"lr={rec['lr']:.2e} | vram={vram:.2f}GB | {elapsed:.1f}m",
                        flush=True,
                    )
                    log_fp.write(json.dumps(rec) + "\n")
                    log_fp.flush()
                if opt_step % args.save_steps == 0:
                    model.save_pretrained(str(latest_dir))
                    tokenizer.save_pretrained(str(latest_dir))
                    state_file.write_text(json.dumps({"step": opt_step, "total_steps": total_steps}))
                    print(f"  [ckpt] saved {latest_dir} at step {opt_step}", flush=True)
        if opt_step >= total_steps:
            break

    final_dir = args.output_dir / "final_adapter"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    model.save_pretrained(str(latest_dir))
    state_file.write_text(json.dumps({"step": opt_step, "total_steps": total_steps, "done": True}))
    log_fp.close()
    print(f"DONE {opt_step} steps in {(time.time()-t0)/60.0:.2f}m -> {final_dir}", flush=True)


if __name__ == "__main__":
    main()
