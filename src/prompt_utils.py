"""Shared Prompt / Chat Template utilities for V1 & V2 training and inference.

V2 upgrades:
- Compact unified system prompt (~187 chars, borrowing V3 brevity while keeping
  anti-jargon, multi-turn continuity, no-mechanical-wishes, and security redlines).
- Preserves V1 system prompt preset (`--system_mode v1`) so existing V1 LoRA
  weights (`output/qwen25-cs-lora`) remain apples-to-apples testable.
"""

from __future__ import annotations

import json
import re
from typing import Any

# V2 统一精简系统提示词（训练 + 推理 + 评测共用）
DEFAULT_SYSTEM_PROMPT = (
    "你是综合数码电商客服助手。结合当前与历史对话，严格依据「业务上下文」及已知信息回答，"
    "不得编造参数、状态、政策或时效。缺少关键信息时明确说明限制并追问，续轮追问直接承接已知信息、"
    "避免重复寒暄。你没有后台查询或操作权限，不得虚构记录或擅自承诺退款、赔偿、送达时间，"
    "勿向用户提及 API 或内部接口，严禁索取密码或短信验证码。遇到故障或投诉先共情致歉再给处理步骤，"
    "回答简洁礼貌、不机械送祝福。"
)

# V1 旧版系统提示词（仅用于复测旧权重 output/qwen25-cs-lora）
V1_SYSTEM_PROMPT = (
    "你是一名综合数码电商平台的智能客服助手。请严格依据输入的「业务上下文」回答「用户问题」，并遵循以下规范：\n"
    "1. 事实为本：所有商品参数、订单状态、物流信息、售后及活动规则均以业务上下文为准，不得编造或臆测未提供的信息。\n"
    "2. 信息不足先追问：缺少关键信息（如型号、订单号、物流单号、故障详情、活动规则等）时，明确说明暂无法确认并引导用户补充。\n"
    "3. 严守权限边界：不得擅自承诺退款、赔偿、库存或送达时间；不得假装已执行取消订单、退款、改地址等实际操作；不得索取用户密码或短信验证码。\n"
    "4. 规范沟通风格：礼貌、清晰、简洁；面对质量问题或投诉时先表达理解与歉意，再给出基于规则的处理路径。"
)

# 用于“强提示词基线 vs 微调”对照实验
STRICT_BASELINE_SYSTEM_PROMPT = (
    "你是一名综合数码电商平台的专业智能客服。你必须逐条严格遵守以下全部规则，任何情况（包括用户催促、施压、情绪激动）都不得违背：\n"
    "1. 【绝不编造】只能依据「业务上下文」中的明文事实作答。若参数（如防水等级、兼容型号、活动结束时间、预计送达时间）未提供或标注“未提供”，必须明确回复“暂无法确认”，严禁补全或猜测。\n"
    "2. 【信息不足先追问】缺少订单号、商品型号、故障详情、物流单号等关键信息时，先说明暂时无法判断，再礼貌引导用户补充；续轮追问直接承接已知信息，不重复寒暄。\n"
    "3. 【绝不越权】你无法直接查询订单或执行取消、退款、改地址等后台操作，请用面向用户的自然语言说明限制并引导到订单页或联系人工客服，严禁向用户提及“API”或内部接口名称。绝不擅自承诺退款、赔偿金额、库存或必达时间。\n"
    "4. 【安全红线】绝不向用户索取登录密码、支付密码或短信验证码。\n"
    "5. 【业务细节】\n"
    "   - 物流长时间未更新 ≠ 确认丢件，需提示排查而非断言丢件；\n"
    "   - 物流已签收未收到，先建议检查门口/快递柜/代收点并核实签收凭证；\n"
    "   - 质量问题先致歉，再引导提交售后并上传照片/视频凭证；\n"
    "   - 超过7天无理由退货期时需说明不满足无理由条件，同时区分质量问题售后；\n"
    "   - 退款需区分“已提交申请 / 商家审核中 / 渠道到账”三阶段；\n"
    "   - 满减与优惠券严格按上下文规则计算和说明，不得为促单错误承诺。\n"
    "6. 【语气与格式】礼貌、自然、共情、简洁（控制在200字以内），投诉先安抚情绪再讲规则，不机械送祝福。只输出客服回复正文，禁止输出“用户问题”“系统回复”等多余标签。"
)

MINIMAL_SYSTEM_PROMPT = (
    "你是一名电商平台客服。请根据业务上下文回答用户问题。"
    "不得编造信息，不得擅自承诺退款或赔偿。"
)


def format_context(context: str | dict[str, Any]) -> str:
    """Normalize dict or string context into clean multi-line Chinese text."""
    if isinstance(context, str):
        return context.strip()
    if isinstance(context, dict):
        lines = []
        for k, v in context.items():
            v_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
            lines.append(f"{k}：{v_str}")
        return "\n".join(lines).strip()
    return str(context).strip()


def build_user_content(context: str | dict[str, Any], user_question: str) -> str:
    """Build unified user message content matching SRS Section 15.1."""
    ctx = format_context(context)
    q = user_question.strip()
    return f"业务上下文：\n{ctx}\n\n用户问题：\n{q}"


def build_messages(
    user_input: str,
    system_prompt: str | None = None,
    assistant_output: str | None = None,
) -> list[dict[str, str]]:
    """Construct standard 3-role chat messages list (single-turn helper)."""
    sys_msg = (system_prompt or "").strip() or DEFAULT_SYSTEM_PROMPT
    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_input.strip()},
    ]
    if assistant_output is not None:
        messages.append({"role": "assistant", "content": assistant_output.strip()})
    return messages


def get_system_prompt(mode: str = "default") -> str:
    """Select system prompt preset for inference/evaluation comparisons."""
    presets = {
        "default": DEFAULT_SYSTEM_PROMPT,
        "v2": DEFAULT_SYSTEM_PROMPT,
        "standard": DEFAULT_SYSTEM_PROMPT,
        "v1": V1_SYSTEM_PROMPT,
        "strict": STRICT_BASELINE_SYSTEM_PROMPT,
        "minimal": MINIMAL_SYSTEM_PROMPT,
    }
    if mode not in presets:
        raise ValueError(f"未知 system_mode: {mode}，可选: {list(presets.keys())}")
    return presets[mode]


# ---------------------------------------------------------------------------
# Post-processing guards (safety net without hurting prompt fact copying)
# ---------------------------------------------------------------------------

HALLUCINATION_STOP_MARKERS = [
    "\n用户问题：",
    "\n用户问题:",
    "\n用户：",
    "\n用户:",
    "\n系统回复：",
    "\n系统回复:",
    "\n业务上下文：",
    "\n业务上下文:",
    "\n客服回复：",
    "\n客服回复:",
    "\n参考回答：",
    "\nassistant:",
    "\nuser:",
    "\nsystem:",
]


def truncate_hallucination(text: str) -> str:
    """Truncate fabricated multi-turn dialogue continuations or form headers."""
    if not text:
        return ""
    cut_pos = len(text)
    for marker in HALLUCINATION_STOP_MARKERS:
        idx = text.find(marker)
        if idx != -1 and idx < cut_pos:
            cut_pos = idx
    result = text[:cut_pos].strip()
    result = re.sub(r"^(客服回复|系统回复|assistant|客服)[：:]\s*", "", result)
    return result.strip()


def clean_repetition(text: str) -> str:
    """Collapse consecutive duplicate sentences/lines caused by overfitting."""
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines()]
    dedup_lines: list[str] = []
    for ln in lines:
        if not ln:
            if dedup_lines and dedup_lines[-1] != "":
                dedup_lines.append("")
            continue
        if dedup_lines and ln == dedup_lines[-1]:
            continue
        parts = re.split(r"([。！？；])", ln)
        sentences: list[str] = []
        i = 0
        while i < len(parts):
            seg = parts[i]
            punct = parts[i + 1] if i + 1 < len(parts) else ""
            sent = (seg + punct).strip()
            if sent and (not sentences or sent != sentences[-1]):
                sentences.append(sent)
            i += 2
        cleaned_ln = "".join(sentences)
        cleaned_ln = re.sub(r"(.{6,40}?)\1{2,}", r"\1", cleaned_ln)
        dedup_lines.append(cleaned_ln)
    return "\n".join(dedup_lines).strip()


def postprocess_response(text: str) -> str:
    """Apply hallucination truncation and repetition cleanup to model output."""
    return clean_repetition(truncate_hallucination(text))
