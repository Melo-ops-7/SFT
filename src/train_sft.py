"""QLoRA / LoRA SFT training script (V2: single-turn + multi-turn + strict token assertions).

Upgrades over V1:
- Natively supports BOTH V2 `messages` schema (single-turn & multi-turn) and V1 `instruction/input/output`.
- Per-turn completion-only loss masking with hard boundary assertion (`ids[:end] == prefix + target`),
  adopted from V3 so every assistant turn (+ EOS) is accurately supervised with zero shift bugs.
- Defaults tuned for V2 fused dataset (~1,295 train / 119 val):
  `Qwen/Qwen2.5-3B-Instruct`, QLoRA 4-bit NF4, `epochs=3`, `lr=5e-5`, `eff_batch=8`.
- Keeps T4 hardware `fp16` fix (`compute_capability >= 8`), `use_reentrant=False`,
  `enable_input_require_grads()`, `load_best_model_at_end=True`, and `training_meta.json`.
- Supports `--dry_run` and `--check_tokenizer <local_model_dir>` (verifies ALL rows' chat-template
  token boundaries on CPU before spending a single GPU minute!).

Examples:
    # 1) CPU schema + token-boundary check (with local tokenizer)
    python src/train_sft.py --dry_run --check_tokenizer "C:/.../Qwen2.5-1.5B-Instruct/snapshots/master"

    # 2) V2 QLoRA training on single T4 / RTX 5070 / L4 / A100
    python src/train_sft.py --mode qlora --base_model Qwen/Qwen2.5-3B-Instruct
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

from prompt_utils import DEFAULT_SYSTEM_PROMPT, build_messages

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN = ROOT / "data" / "v2" / "splits" / "train.jsonl"
DEFAULT_VAL = ROOT / "data" / "v2" / "splits" / "val.jsonl"
DEFAULT_OUT = ROOT / "output" / "qwen25-3b-cs-v2-lora"


def normalize_row_to_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Convert either V2 `messages` row or V1 `instruction/input/output` row to standard messages."""
    if "messages" in row and isinstance(row["messages"], list):
        msgs = list(row["messages"])
        if not msgs or msgs[0].get("role") != "system":
            msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
        elif not str(msgs[0].get("content", "")).strip():
            msgs[0] = {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
        return msgs
    return build_messages(
        user_input=row["input"],
        system_prompt=row.get("instruction"),
        assistant_output=row["output"],
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["_messages"] = normalize_row_to_messages(obj)
            rows.append(obj)
    return rows


def resolve_model_path(base_model: str, model_source: str) -> str:
    """Optionally download model from ModelScope (faster inside mainland China)."""
    if Path(base_model).exists():
        return base_model
    if model_source == "modelscope":
        from modelscope import snapshot_download

        print(f"[INFO] 正在通过 ModelScope 下载基座模型: {base_model}")
        return snapshot_download(base_model)
    return base_model


def encode_multi_turn_completion_only(
    row: dict[str, Any],
    tokenizer: Any,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Encode single- or multi-turn conversation and supervise ONLY assistant turns (+ EOS).

    Enforces exact prefix-boundary assertion (`ids[:end] == prefix + target`) adopted
    from `ecommerce_ft_project` V3 to guarantee zero tokenization-boundary drift.
    """
    messages: list[dict[str, str]] = row["_messages"]
    if messages[-1]["role"] != "assistant":
        raise ValueError(f"末轮角色不是 assistant: {row.get('subcategory', '')}")

    def template_to_ids(msgs: list[dict[str, str]], add_gen: bool = False) -> list[int]:
        text = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=add_gen,
        )
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    ids: list[int] = template_to_ids(messages, add_gen=False)
    if len(ids) > max_seq_length:
        raise ValueError(f"序列长度 {len(ids)} 超过 max_seq_length={max_seq_length}: {row.get('subcategory', '')}")

    labels = [-100] * len(ids)
    eos_id = tokenizer.eos_token_id
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix = template_to_ids(messages[:i], add_gen=True)
        target = tokenizer.encode(msg["content"], add_special_tokens=False) + [eos_id]
        end = len(prefix) + len(target)
        if ids[:end] != prefix + target:
            raise ValueError(
                f"聊天模板与第 {i} 轮回复边界不匹配: cat={row.get('category')} sub={row.get('subcategory')}"
            )
        labels[len(prefix) : end] = target

    if all(x == -100 for x in labels):
        raise ValueError(f"无有效 assistant 监督 token: {row.get('subcategory', '')}")

    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": labels,
    }


def make_data_collator(pad_token_id: int):
    import torch

    def collate(features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="电商智能客服 V2 QLoRA/LoRA SFT 微调脚本")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--model_source", type=str, choices=["huggingface", "modelscope"], default="huggingface")
    parser.add_argument("--train_file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--val_file", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mode", type=str, choices=["qlora", "lora"], default="qlora")
    parser.add_argument("--max_seq_length", type=int, default=1024)
    parser.add_argument("--num_epochs", type=float, default=4.0)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--eval_steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="仅在 CPU 上验证数据格式与编码断言")
    parser.add_argument("--check_tokenizer", type=str, default=None, help="dry_run 时可选传本地 tokenizer 路径校验边界断言")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file)
    tr_multi = sum(1 for r in train_rows if sum(1 for m in r["_messages"] if m["role"] == "user") >= 2)
    va_multi = sum(1 for r in val_rows if sum(1 for m in r["_messages"] if m["role"] == "user") >= 2)
    print(f"[INFO] 读取训练样本 {len(train_rows)} 条（多轮 {tr_multi}），验证样本 {len(val_rows)} 条（多轮 {va_multi}）")

    if args.dry_run:
        for name, rows in [("train", train_rows), ("val", val_rows)]:
            for idx, r in enumerate(rows, 1):
                msgs = r["_messages"]
                assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "assistant", f"{name}:{idx} 角色序列异常"
                assert all(str(m.get("content", "")).strip() for m in msgs), f"{name}:{idx} 存在空消息"

        if args.check_tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.check_tokenizer, trust_remote_code=False)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tr_tok = [encode_multi_turn_completion_only(r, tok, args.max_seq_length) for r in train_rows]
            va_tok = [encode_multi_turn_completion_only(r, tok, args.max_seq_length) for r in val_rows]
            tr_lens = [len(x["input_ids"]) for x in tr_tok]
            sup_lens = [sum(1 for t in x["labels"] if t != -100) for x in tr_tok]
            print(
                f"[OK] 全量逐轮边界硬断言通过！train={len(tr_tok)}, val={len(va_tok)} | "
                f"总长 min={min(tr_lens)} avg={sum(tr_lens)/len(tr_lens):.1f} max={max(tr_lens)} | "
                f"监督 token avg={sum(sup_lens)/len(sup_lens):.1f}"
            )
        else:
            sample = next((r for r in train_rows if len(r["_messages"]) >= 5), train_rows[0])
            print("\n=== DRY-RUN 样本预览 ===")
            for m in sample["_messages"]:
                preview = m["content"].replace("\n", "\\n")
                print(f"  [{m['role']}] ({len(m['content'])} chars): {preview[:140]}...")

        steps_per_epoch = max(1, len(train_rows) // (args.batch_size * args.grad_accum))
        print(
            f"\n[OK] DRY-RUN 通过！batch_size={args.batch_size}, grad_accum={args.grad_accum}, "
            f"epochs={args.num_epochs} → 约 {steps_per_epoch} steps/epoch，共约 {int(steps_per_epoch * args.num_epochs)} 步。"
        )
        return 0

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        print("[ERROR] 未检测到可用 CUDA GPU。请上传至云端 GPU（Colab / Kaggle / AutoDL）运行。", file=sys.stderr)
        return 2

    set_seed(args.seed)
    # T4 (Compute Capability 7.5) lacks native bf16 Tensor Cores; enforce >= 8.0
    use_bf16 = (torch.cuda.get_device_capability(0)[0] >= 8) and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[INFO] GPU: {gpu_name} ({gpu_mem_gb:.1f} GB) | 精度: {'bf16' if use_bf16 else 'fp16'} | 模式: {args.mode}")

    model_path = resolve_model_path(args.base_model, args.model_source)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_tok = [encode_multi_turn_completion_only(r, tokenizer, args.max_seq_length) for r in train_rows]
    val_tok = [encode_multi_turn_completion_only(r, tokenizer, args.max_seq_length) for r in val_rows]

    train_lens = [len(x["input_ids"]) for x in train_tok]
    sup_lens = [sum(1 for t in x["labels"] if t != -100) for x in train_tok]
    print(
        f"[INFO] Token 统计 | train 总长 min={min(train_lens)} avg={sum(train_lens)/len(train_lens):.1f} max={max(train_lens)} | "
        f"assistant 监督 token avg={sum(sup_lens)/len(sup_lens):.1f}"
    )

    train_ds = Dataset.from_list(train_tok)
    val_ds = Dataset.from_list(val_tok)

    load_kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": compute_dtype}
    if args.mode == "qlora":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    model.config.use_cache = False

    if args.mode == "qlora":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"

    training_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": args.num_epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "paged_adamw_8bit" if args.mode == "qlora" else "adamw_torch",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "prediction_loss_only": True,
        "logging_steps": 10,
        eval_key: "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.eval_steps,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "seed": args.seed,
        "max_grad_norm": 1.0,
        "remove_unused_columns": False,
    }
    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_data_collator(tokenizer.pad_token_id),
    )

    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0
    eval_metrics = trainer.evaluate()

    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    meta = {
        "dataset_version": "v2" if "v2" in str(args.train_file) else "v1",
        "base_model": args.base_model,
        "mode": args.mode,
        "train_samples": len(train_rows),
        "train_multi_turn": tr_multi,
        "val_samples": len(val_rows),
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "elapsed_seconds": round(elapsed, 1),
        "train_metrics": train_result.metrics,
        "best_eval_metrics": eval_metrics,
        "gpu": gpu_name,
        "precision": "bf16" if use_bf16 else "fp16",
    }
    (args.output_dir / "training_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n[OK] 训练完成！耗时 {elapsed/60:.1f} 分钟")
    print(f"  - 最优验证集 loss: {eval_metrics.get('eval_loss', 'N/A')}")
    print(f"  - LoRA 权重已保存至: {args.output_dir}")
    print(f"  - 下一步评测: python src/test_ecommerce_model.py --model both --base_model {args.base_model} --lora_dir {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
