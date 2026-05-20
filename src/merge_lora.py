"""Merge a trained LoRA adapter back into the base model for deployment (vLLM / Ollama / HF).

Usage:
    python src/merge_lora.py \
        --base_model Qwen/Qwen2.5-3B-Instruct \
        --lora_dir output/qwen25-3b-cs-lora \
        --output_dir output/qwen25-3b-cs-merged
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="合并 LoRA 权重到基座模型")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--lora_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("output/qwen25-3b-cs-merged"))
    return parser.parse_args()


def main() -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    print(f"[INFO] 加载基座模型: {args.base_model}")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        device_map="auto",
    )
    print(f"[INFO] 加载并合并 LoRA 权重: {args.lora_dir}")
    model = PeftModel.from_pretrained(base, str(args.lora_dir))
    merged = model.merge_and_unload()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.output_dir), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"[OK] 合并完成！已输出至: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
