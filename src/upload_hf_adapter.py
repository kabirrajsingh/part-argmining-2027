"""Upload the Apache-2.0 QLoRA adapter directory to the Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ADAPTER_ALLOWLIST = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "README.md",
    "LICENSE",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Upload PART 2027 QLoRA adapter to Hugging Face Hub.")
    ap.add_argument(
        "--repo-id",
        type=str,
        default="kabirrajsingh/part2027-qwen25-7b-extractor-qlora",
        help="Target Hugging Face model repo id",
    )
    ap.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("runs/extractor_qwen25_7b_qlora/final_adapter"),
        help="Local directory containing final_adapter artifacts",
    )
    ap.add_argument("--private", action="store_true", help="Create repo as private instead of public")
    ap.add_argument("--dry-run", action="store_true", help="Validate files and print sizes without uploading")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    adapter_dir = args.adapter_dir
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    missing = [name for name in ADAPTER_ALLOWLIST if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required adapter files in {adapter_dir}: {missing}")

    total_bytes = 0
    print(f"Adapter directory: {adapter_dir.resolve()}")
    for name in ADAPTER_ALLOWLIST:
        size = (adapter_dir / name).stat().st_size
        total_bytes += size
        print(f"  - {name} ({size / (1024 * 1024):.2f} MiB)")
    print(f"Total allowlisted size: {total_bytes / (1024 * 1024):.2f} MiB across {len(ADAPTER_ALLOWLIST)} files")

    if args.dry_run:
        print(f"[DRY RUN] Would upload to https://huggingface.co/{args.repo_id} (private={args.private})")
        return

    api = HfApi()
    user_info = api.whoami()
    print(f"Authenticated on Hugging Face as: {user_info['name']}")

    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=args.private)
    commit_info = api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=args.repo_id,
        repo_type="model",
        allow_patterns=ADAPTER_ALLOWLIST,
        commit_message="Upload PART 2027 Qwen2.5-7B-Instruct triple-extractor QLoRA adapter (Apache-2.0)",
    )
    print(f"Upload complete: {commit_info.commit_url}")
    print(f"Model URL: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
