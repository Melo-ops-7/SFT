"""Interactive inference demo (V2: single-turn & multi-turn + reset + API mode).

Features:
- Two-part `业务上下文 + 用户问题` mode (default, matches SRS backend flow)
- `--simple`: direct single-line chat input (ideal for testing multi-turn follow-up!)
- `--multi_turn`: keeps up to 9 complete turns of history; type `reset` / `/reset` to clear
- Pure greedy decoding (overrides Qwen sampling defaults to avoid warnings & number garbling)
- Supports `--system_mode default|v2|v1|strict|minimal` and `--backend local|api`

Examples:
    # Multi-turn interactive testing with V2 LoRA
    python src/inference_demo.py --base_model <model_path> --lora_dir output/qwen25-3b-cs-v2-lora --multi_turn --simple

    # Re-test legacy V1 LoRA with matching V1 prompt
    python src/inference_demo.py --base_model <1.5B_path> --lora_dir output/qwen25-cs-lora --system_mode v1
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from prompt_utils import build_user_content, get_system_prompt, postprocess_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="电商智能客服 V2 交互式推理演示")
    parser.add_argument("--backend", choices=["local", "api"], default="local")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--model_source", choices=["huggingface", "modelscope"], default="huggingface")
    parser.add_argument("--lora_dir", type=Path, default=None, help="不传则调用基座模型")
    parser.add_argument("--api_model", type=str, default="qwen-plus")
    parser.add_argument("--api_base_url", type=str, default=None)
    parser.add_argument("--system_mode", choices=["default", "v2", "v1", "strict", "minimal"], default="default")
    parser.add_argument("--multi_turn", action="store_true", help="开启多轮对话记忆（最多保留最近9轮，输入 reset 清空）")
    parser.add_argument("--simple", action="store_true", help="简化模式：直接输入用户消息，不分开提示业务上下文")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    return parser.parse_args()


def load_local_backend(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_path = args.base_model
    if not Path(model_path).exists() and args.model_source == "modelscope":
        from modelscope import snapshot_download

        print(f"[INFO] 正在通过 ModelScope 下载模型: {model_path}")
        model_path = snapshot_download(model_path)

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        use_bf16 = (torch.cuda.get_device_capability(0)[0] >= 8) and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        load_kwargs = {"device_map": "auto", "torch_dtype": dtype}
        if args.load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
    else:
        print("[WARN] 未检测到 NVIDIA GPU，将使用 CPU float32 推理。")
        load_kwargs = {"torch_dtype": torch.float32}

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if not has_cuda:
        model = model.to("cpu")
    if args.lora_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.lora_dir))
    model.eval()

    def generate(messages: list[dict[str, str]]) -> str:
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    return generate


def load_api_backend(args: argparse.Namespace):
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = args.api_base_url or os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise SystemExit('[ERROR] 请先设置环境变量 OPENAI_API_KEY，例如：\n  $env:OPENAI_API_KEY="sk-..."')
    client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(messages: list[dict[str, str]]) -> str:
        resp = client.chat.completions.create(
            model=args.api_model,
            messages=messages,
            max_tokens=args.max_new_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""

    return generate


def main() -> int:
    args = parse_args()
    generate = load_api_backend(args) if args.backend == "api" else load_local_backend(args)
    system_prompt = get_system_prompt(args.system_mode)

    def fresh_history() -> list[dict[str, str]]:
        return [{"role": "system", "content": system_prompt}]

    messages = fresh_history()
    mode_desc = f"{'多轮' if args.multi_turn else '单轮'} / {'直聊' if args.simple else '业务上下文+问题'} / system={args.system_mode}"
    print(f"\n=== 电商智能客服交互式提问（{mode_desc}）===")
    print("提示：输入 exit/quit/q 退出" + ("；输入 reset 或 /reset 清空历史开始新场景。" if args.multi_turn else "。"))

    while True:
        if args.simple:
            user_content = input("\n用户：").strip()
            if not user_content:
                continue
            low = user_content.lower()
            if low in ("q", "exit", "quit"):
                return 0
            if args.multi_turn and low in ("reset", "/reset"):
                messages = fresh_history()
                print("对话历史已清空，可以开始新场景。")
                continue
        else:
            print("\n请输入「业务上下文」（多行输入，留空回车或输入 END 结束；无上下文直接回车）：")
            ctx_lines: list[str] = []
            while True:
                line = input()
                stripped = line.strip()
                low = stripped.lower()
                if low in ("q", "exit", "quit") and not ctx_lines:
                    return 0
                if args.multi_turn and low in ("reset", "/reset") and not ctx_lines:
                    messages = fresh_history()
                    print("对话历史已清空，可以开始新场景。")
                    ctx_lines = None  # type: ignore[assignment]
                    break
                if stripped == "" or stripped == "END":
                    break
                ctx_lines.append(line)
            if ctx_lines is None:
                continue
            context = "\n".join(ctx_lines).strip() or "未提供。"
            question = input("请输入「用户问题」：").strip()
            if question.lower() in ("q", "exit", "quit"):
                return 0
            if not question:
                continue
            user_content = build_user_content(context, question)

        if not args.multi_turn:
            messages = fresh_history()

        messages.append({"role": "user", "content": user_content})
        print("\n思考中...")
        raw = generate(messages)
        reply = postprocess_response(raw) or "方便再补充一下具体情况吗？"
        print(f"\n助手：{reply}")
        if args.multi_turn:
            messages.append({"role": "assistant", "content": reply})
            if len(messages) > 19:  # Keep system + last 9 complete turns
                del messages[1:-18]


if __name__ == "__main__":
    raise SystemExit(main())
