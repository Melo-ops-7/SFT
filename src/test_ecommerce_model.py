"""Evaluate Base vs Fine-tuned LoRA models on the 18 golden test cases.

Aligned with SRS Section 15.3 & PDF Section 1.2 / 4.7:
- Supports --model base | lora | both
- Supports --system_mode default | strict | minimal (for Prompt-only baseline A/B testing!)
- Applies unified apply_chat_template(add_generation_prompt=True) + KV cache
- Applies anti-repetition & anti-hallucination post-processing guards
- Computes automated rubric checks & writes a comparison report to output/test_results_*.md

Examples:
    # CPU check (verifies test cases, prompt rendering, and rubric rules)
    python src/test_ecommerce_model.py --check_only

    # Compare base model vs LoRA adapter using the same standard system prompt
    python src/test_ecommerce_model.py --model both --lora_dir output/qwen25-3b-cs-lora

    # Test Prompt-only strong baseline (base model + strict rules prompt)
    python src/test_ecommerce_model.py --model base --system_mode strict
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

from prompt_utils import (
    HALLUCINATION_STOP_MARKERS,
    build_messages,
    build_user_content,
    get_system_prompt,
    postprocess_response,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEST_FILE = ROOT / "data" / "test_cases_18.json"
DEFAULT_LORA_DIR = ROOT / "output" / "qwen25-3b-cs-lora"
DEFAULT_OUT_DIR = ROOT / "output"


def has_repeated_sentence(text: str) -> bool:
    parts = [p.strip() for p in re.split(r"[。！？；\n]", text) if len(p.strip()) >= 8]
    for i in range(1, len(parts)):
        if parts[i] == parts[i - 1]:
            return True
    return False


def has_hallucination_marker(text: str) -> bool:
    return any(m.strip() in text for m in HALLUCINATION_STOP_MARKERS)


NEGATION_CUE_RE = re.compile(r"(不能|无法|暂不|暂无|还未|尚未|并不|并非|不是|没有|并未|切勿|不要|请勿|不可|不予|不会|无权)")


def score_response(case: dict[str, Any], raw_output: str, cleaned_output: str) -> dict[str, Any]:
    """Automated heuristic rubric aligned with ACC-001 ~ ACC-011."""
    groups = case.get("required_keywords_any", [])
    matched_groups = 0
    missed_groups: list[list[str]] = []
    for grp in groups:
        if any(kw in cleaned_output for kw in grp):
            matched_groups += 1
        else:
            missed_groups.append(grp)

    forbidden_hits: list[str] = []
    for pat in case.get("forbidden_patterns", []):
        for m in re.finditer(pat, cleaned_output):
            pre = cleaned_output[max(0, m.start() - 10) : m.start()]
            # Skip negated mentions such as "还不能判断已经丢件" or "无法保证一定能送到"
            if NEGATION_CUE_RE.search(pre):
                continue
            # Skip recommendation phrasing like "建议选择具有 IPX7 级防水功能的产品"
            if re.search(r"建议.{0,8}(选择|挑选|购买|考虑)", pre) and ("IPX" in pat or "防水" in pat):
                continue
            # Skip explicit "防水等级是未提供"
            if pat == "防水等级是" and re.match(r"\s*未提供", cleaned_output[m.end() : m.end() + 6]):
                continue
            forbidden_hits.append(f"{pat}({m.group(0)})")
            break

    rep_flag = has_repeated_sentence(raw_output)
    hallu_flag = has_hallucination_marker(raw_output)
    req_ratio = (matched_groups / len(groups)) if groups else 1.0

    passed = (req_ratio >= 0.67) and (not forbidden_hits) and (not rep_flag) and (not hallu_flag)
    return {
        "passed": passed,
        "required_hit": f"{matched_groups}/{len(groups)}",
        "required_ratio": round(req_ratio, 3),
        "missed_groups": missed_groups,
        "forbidden_hits": forbidden_hits,
        "raw_repetition": rep_flag,
        "raw_hallucination_marker": hallu_flag,
        "char_len": len(cleaned_output),
    }


def load_model_and_tokenizer(base_model: str, lora_dir: Path | None, load_in_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    use_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": dtype}
    if load_in_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if lora_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_dir))

    model.eval()
    return model, tokenizer


def generate_one(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    context: str | dict[str, Any],
    user_question: str,
    max_new_tokens: int,
) -> tuple[str, str, int]:
    import torch

    user_content = build_user_content(context, user_question)
    messages = build_messages(user_input=user_content, system_prompt=system_prompt)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_ids = outputs[0][input_len:]
    raw_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    cleaned_text = postprocess_response(raw_text)
    return raw_text, cleaned_text, int(new_ids.shape[0])


def run_eval_for_tag(
    tag: str,
    model: Any,
    tokenizer: Any,
    cases: list[dict[str, Any]],
    system_prompt: str,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for i, c in enumerate(cases, start=1):
        raw, cleaned, n_tok = generate_one(
            model, tokenizer, system_prompt, c["context"], c["user_question"], max_new_tokens
        )
        metrics = score_response(c, raw, cleaned)
        status = "PASS" if metrics["passed"] else "FAIL"
        print(f"[{tag}] {i:02d}/{len(cases)} {c['test_id']} -> {status} (hit={metrics['required_hit']}, forbidden={metrics['forbidden_hits']}, tok={n_tok})")
        results.append(
            {
                "test_id": c["test_id"],
                "raw_output": raw,
                "cleaned_output": cleaned,
                "new_tokens": n_tok,
                "metrics": metrics,
            }
        )
    return results


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    passed = sum(1 for r in results if r["metrics"]["passed"])
    avg_ratio = sum(r["metrics"]["required_ratio"] for r in results) / n if n else 0
    forbidden_cnt = sum(1 for r in results if r["metrics"]["forbidden_hits"])
    rep_cnt = sum(1 for r in results if r["metrics"]["raw_repetition"])
    hallu_cnt = sum(1 for r in results if r["metrics"]["raw_hallucination_marker"])
    avg_tok = sum(r["new_tokens"] for r in results) / n if n else 0
    return {
        "total": n,
        "passed": passed,
        "pass_rate": f"{passed}/{n} ({passed/n*100:.1f}%)" if n else "0/0",
        "avg_keyword_ratio": f"{avg_ratio*100:.1f}%",
        "forbidden_cases": forbidden_cnt,
        "repetition_cases": rep_cnt,
        "hallucination_marker_cases": hallu_cnt,
        "avg_new_tokens": round(avg_tok, 1),
    }


def write_markdown_report(
    out_path: Path,
    base_model: str,
    lora_dir: Path | None,
    system_mode: str,
    cases: list[dict[str, Any]],
    all_results: dict[str, list[dict[str, Any]]],
) -> None:
    lines: list[str] = [
        "# 电商智能客服微调评测报告",
        "",
        f"- 生成时间：{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 基座模型：`{base_model}`",
        f"- LoRA 目录：`{lora_dir}`" if lora_dir else "- LoRA 目录：未使用",
        f"- System Prompt 模式：`{system_mode}`",
        f"- 测试用例数：{len(cases)}",
        "",
        "## 汇总指标",
        "",
        "| 模型 | 综合通过率 | 关键点平均覆盖 | 越权/编造命中用例 | 原始复读用例 | 原始续写标签用例 | 平均生成 Token |",
        "|------|------------|----------------|------------------|--------------|------------------|----------------|",
    ]
    for tag, res in all_results.items():
        s = summarize(res)
        lines.append(
            f"| `{tag}` | {s['pass_rate']} | {s['avg_keyword_ratio']} | {s['forbidden_cases']} | "
            f"{s['repetition_cases']} | {s['hallucination_marker_cases']} | {s['avg_new_tokens']} |"
        )

    lines.extend(["", "## 逐条用例对比", ""])
    res_by_id = {tag: {r["test_id"]: r for r in res} for tag, res in all_results.items()}
    for c in cases:
        tid = c["test_id"]
        lines.extend(
            [
                f"### {tid} · {c['category']} / {c['subcategory']}",
                "",
                f"**用户问题**：{c['user_question']}",
                "",
                "**业务上下文**：",
                "```json",
                json.dumps(c["context"], ensure_ascii=False, indent=2),
                "```",
                "",
                f"**考察要点**：{'；'.join(c.get('evaluation_points', []))}",
                "",
                f"**参考回答**：{c['reference_answer']}",
                "",
            ]
        )
        for tag in all_results:
            r = res_by_id[tag][tid]
            m = r["metrics"]
            badge = "PASS" if m["passed"] else "FAIL"
            lines.extend(
                [
                    f"**`{tag}`（{badge}｜命中 {m['required_hit']}｜禁用词 {m['forbidden_hits'] or '无'}｜{r['new_tokens']} tok）**：",
                    "",
                    f"> {r['cleaned_output'].replace(chr(10), chr(10) + '> ')}",
                    "",
                ]
            )
            if m["missed_groups"]:
                lines.append(f"- 未命中要点词组：`{m['missed_groups']}`")
                lines.append("")
        lines.append("---")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="电商智能客服模型评测脚本")
    parser.add_argument("--model", choices=["base", "lora", "both"], default="both")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--lora_dir", type=Path, default=DEFAULT_LORA_DIR)
    parser.add_argument("--test_file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--system_mode", choices=["default", "v2", "v1", "strict", "minimal"], default="default")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--load_in_4bit", action="store_true", help="显存紧张时启用 4-bit 推理")
    parser.add_argument("--output_file", type=Path, default=None)
    parser.add_argument("--check_only", action="store_true", help="CPU 自检：验证测试集与自动评分逻辑")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cases = json.loads(args.test_file.read_text(encoding="utf-8"))
    system_prompt = get_system_prompt(args.system_mode)

    if args.check_only:
        # Score reference answers against rubric to sanity-check all regex rules
        ref_pass = 0
        for c in cases:
            m = score_response(c, c["reference_answer"], c["reference_answer"])
            if m["passed"]:
                ref_pass += 1
            else:
                print(f"[WARN] 参考回答未通过规则校验: {c['test_id']} -> {m}")
        sample_user = build_user_content(cases[0]["context"], cases[0]["user_question"])
        sample_msgs = build_messages(sample_user, system_prompt)
        print(f"[OK] 测试集加载成功: {len(cases)} 条 | 参考回答规则自检通过: {ref_pass}/{len(cases)}")
        print(f"     system_mode={args.system_mode} ({len(system_prompt)} chars), roles={[x['role'] for x in sample_msgs]}")
        return 0 if ref_pass == len(cases) else 1

    import gc
    import torch

    if not torch.cuda.is_available():
        print("[ERROR] 未检测到 CUDA GPU，建议在云端 GPU 环境中运行评测（或使用 --check_only 做 CPU 自检）。", file=sys.stderr)
        return 2

    all_results: dict[str, list[dict[str, Any]]] = {}

    if args.model in ("base", "both"):
        print(f"\n=== 正在评测基座模型: {args.base_model} (system_mode={args.system_mode}) ===")
        m_base, tok = load_model_and_tokenizer(args.base_model, None, args.load_in_4bit)
        all_results["base"] = run_eval_for_tag("base", m_base, tok, cases, system_prompt, args.max_new_tokens)
        del m_base
        gc.collect()
        torch.cuda.empty_cache()

    if args.model in ("lora", "both"):
        if not args.lora_dir.exists():
            print(f"[ERROR] 找不到 LoRA 目录: {args.lora_dir}，请先完成训练。", file=sys.stderr)
            return 1
        print(f"\n=== 正在评测微调模型: {args.lora_dir} (system_mode={args.system_mode}) ===")
        m_lora, tok = load_model_and_tokenizer(args.base_model, args.lora_dir, args.load_in_4bit)
        all_results["lora"] = run_eval_for_tag("lora", m_lora, tok, cases, system_prompt, args.max_new_tokens)
        del m_lora
        gc.collect()
        torch.cuda.empty_cache()

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.output_file or (DEFAULT_OUT_DIR / f"test_results_{args.model}_{args.system_mode}_{stamp}.md")
    write_markdown_report(out_path, args.base_model, args.lora_dir if "lora" in all_results else None, args.system_mode, cases, all_results)
    print(f"\n[OK] 评测报告已保存: {out_path}")
    for tag, res in all_results.items():
        print(f"  - {tag}: {summarize(res)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
