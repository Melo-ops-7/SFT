"""Fuse V1 (603 ultra-diverse single-turn samples) + curated V3 (multi-turn,
absolute-time arithmetic, service-assistance) into a unified V2 SFT dataset.

Key hygiene rules:
1. Strips cliché boilerplate prefixes/suffixes ("亲，您好！" / "祝您生活愉快！") from
   imported V3 replies so the model learns concise, natural customer service tone.
2. Removes ALL leakage rows containing reserved test tokens (K87/T20/20261001001/龙岗区配送站)
   and warns/drops high-similarity overlaps with `data/test_cases_18.json`.
3. Deduplicates exact user conversations AND last-turn assistant replies.
4. Caps overly repetitive numeric templates (normalized digits) inside V3 single-turn
   so arithmetic templates don't drown out diverse scenarios.
5. Uses normalized-user-group splitting (digits/whitespace/punct stripped) so variants
   of the same template never leak across train / val / test_holdout!
6. Preserves V1 files (`data/ecommerce_sft_603.jsonl`, `data/splits/*`) untouched.

Usage:
    python src/build_v2_dataset.py --ref_dir "<path-to-ecommerce_ft_project>"
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prompt_utils import DEFAULT_SYSTEM_PROMPT, HALLUCINATION_STOP_MARKERS

ROOT = Path(__file__).resolve().parent.parent
V1_MERGED = ROOT / "data" / "ecommerce_sft_603.jsonl"
TEST_18_PATH = ROOT / "data" / "test_cases_18.json"
V2_DIR = ROOT / "data" / "v2"
DEFAULT_REF_DIR = ROOT.parent / "ecommerce_ft_project"

FORBIDDEN_TEST_TOKENS = ["K87", "T20", "20261001001", "龙岗区配送站"]
JARGON_RE = re.compile(
    r"\bAPI\b|\bapi\b|订单查询接口|快递公司接口|售后查询接口|订单查询与操作接口|调取接口|权限和接口|开票系统权限"
)


def strip_boilerplate(text: str) -> str:
    """Remove repetitive e-commerce filler prefixes/endings from V3 samples."""
    s = text.strip()
    s = re.sub(r"^(亲，您好！|亲，你好！|亲，|你好，亲！)\s*", "", s)
    s = re.sub(
        r"\s*(祝您生活愉快！|祝您购物愉快！|祝您使用愉快！|祝您早日收到！|祝您一切顺利！|感谢您的理解与支持！)$",
        "",
        s,
    )
    # Remove redundant greeting in follow-up turns if leftover
    return s.strip()


def normalize_for_group(text: str) -> str:
    """Normalize digits, whitespace, and punctuation for group-based leak-free splitting."""
    s = text.lower()
    s = re.sub(r"\d+", "#", s)
    s = re.sub(r"[\s，。！？、；：“”‘’（）()\[\]{}.,!?;:\"'`~—\-·/\\：:]", "", s)
    return s


def normalize_single_turn_user(text: str) -> str:
    """Convert V3 single-turn `<ctx>\\n用户问题：<q>` into unified `业务上下文：...\\n\\n用户问题：...`."""
    t = text.strip()
    if "业务上下文：" in t and "用户问题：" in t:
        return t
    marker = "用户问题："
    idx = t.find(marker)
    if idx != -1:
        ctx = t[:idx].strip()
        q = t[idx + len(marker) :].strip()
        if ctx:
            return f"业务上下文：\n{ctx}\n\n用户问题：\n{q}"
        return f"业务上下文：\n未提供。\n\n用户问题：\n{q}"
    return t


def char_ngrams(text: str, n: int = 3) -> set[str]:
    cleaned = re.sub(r"[\s，。！？、；：“”‘’（）()\[\]{}.,!?;:\"'`~—\-·/\\]", "", text.lower())
    if len(cleaned) < n:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + n] for i in range(len(cleaned) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_user_question(user_text: str) -> str:
    marker = "用户问题："
    idx = user_text.rfind(marker)
    return user_text[idx + len(marker) :].strip() if idx != -1 else user_text.strip()


def clean_messages(
    raw_msgs: list[dict[str, str]],
    is_v3: bool,
    is_multi: bool,
) -> list[dict[str, str]]:
    """Rebuild messages with unified V2 system prompt and clean assistant replies."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    user_seen = 0
    for m in raw_msgs:
        role = m["role"]
        content = m["content"].strip()
        if role == "system":
            continue
        if role == "user":
            if is_v3 and not is_multi:
                content = normalize_single_turn_user(content)
            user_seen += 1
            msgs.append({"role": "user", "content": content})
        elif role == "assistant":
            if is_v3:
                content = strip_boilerplate(content)
                # Ensure follow-up turns in multi-turn dialogs don't repeat greeting
                if user_seen >= 2:
                    content = re.sub(r"^(您好[，,！!]\s*|你好[，,！!]\s*)", "", content).strip()
            msgs.append({"role": "assistant", "content": content})
    return msgs


def load_v1_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in V1_MERGED.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        msgs = clean_messages(
            [
                {"role": "user", "content": r["input"]},
                {"role": "assistant", "content": r["output"]},
            ],
            is_v3=False,
            is_multi=False,
        )
        rows.append(
            {
                "category": r["category"],
                "subcategory": r["subcategory"],
                "difficulty": r["difficulty"],
                "source": "v1_diverse_single",
                "num_turns": 1,
                "messages": msgs,
            }
        )
    return rows


def load_curated_v3_rows(
    ref_dir: Path,
    test_cases: list[dict[str, Any]],
    max_per_norm_template_single: int = 8,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    stats = Counter()
    raw_items: list[dict[str, Any]] = []
    for fname in ("data/ecommerce_customer_service_sft_1500_v3.json", "data/ecommerce_validation_150_v3.json"):
        fp = ref_dir / fname
        if fp.exists():
            raw_items.extend(json.loads(fp.read_text(encoding="utf-8-sig")))
    rng.shuffle(raw_items)

    test_q_grams = [(tc["test_id"], char_ngrams(tc["user_question"], 3)) for tc in test_cases]
    seen_user_keys: set[str] = set()
    seen_last_replies: set[str] = set()
    single_tpl_counts: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []

    for item in raw_items:
        raw_msgs = item.get("messages", [])
        if not raw_msgs or raw_msgs[-1].get("role") != "assistant":
            stats["dropped_bad_schema"] += 1
            continue
        non_sys_text = " ".join(m["content"] for m in raw_msgs if m["role"] != "system")
        if any(tok in non_sys_text for tok in FORBIDDEN_TEST_TOKENS):
            stats["dropped_test_token"] += 1
            continue
        if any(JARGON_RE.search(m["content"]) for m in raw_msgs if m["role"] == "assistant"):
            stats["dropped_jargon"] += 1
            continue
        if any(mk.strip() in m["content"] for m in raw_msgs if m["role"] == "assistant" for mk in HALLUCINATION_STOP_MARKERS):
            stats["dropped_marker"] += 1
            continue

        n_turns = sum(1 for m in raw_msgs if m["role"] == "user")
        is_multi = n_turns >= 2
        msgs = clean_messages(raw_msgs, is_v3=True, is_multi=is_multi)

        # Ensure no assistant reply became empty after stripping
        if any(not m["content"].strip() for m in msgs if m["role"] == "assistant"):
            stats["dropped_empty_reply"] += 1
            continue

        # Anti-leakage check against 18 golden test questions (check first user msg & full question)
        user_msgs = [extract_user_question(m["content"]) for m in msgs if m["role"] == "user"]
        u_grams = char_ngrams(" ".join(user_msgs), 3)
        if any(jaccard(u_grams, tg) >= 0.45 for _, tg in test_q_grams):
            stats["dropped_test_similarity"] += 1
            continue

        # Exact conversation & exact final-reply dedup
        user_key = re.sub(r"\s+", "", "||".join(m["content"] for m in msgs if m["role"] == "user"))
        last_reply = msgs[-1]["content"].strip()
        if user_key in seen_user_keys or last_reply in seen_last_replies:
            stats["dropped_duplicate"] += 1
            continue

        # Cap repetitive numeric template clones in single-turn V3 so diverse data stays dominant
        if not is_multi:
            tpl_key = f"{item['category']}::{item['subcategory']}::{normalize_for_group(user_msgs[0])}"
            if single_tpl_counts[tpl_key] >= max_per_norm_template_single:
                stats["dropped_template_cap"] += 1
                continue
            single_tpl_counts[tpl_key] += 1

        seen_user_keys.add(user_key)
        seen_last_replies.add(last_reply)

        cat = item["category"]
        if cat == "service":
            stats["kept_service"] += 1
        stats["kept_multi" if is_multi else "kept_single"] += 1
        kept.append(
            {
                "category": cat,
                "subcategory": item["subcategory"],
                "difficulty": item.get("difficulty", "medium"),
                "source": "v3_curated_multi" if is_multi else "v3_curated_single",
                "num_turns": n_turns,
                "messages": msgs,
            }
        )
    return kept, dict(stats)


def group_stratified_split(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.08,
    holdout_ratio: float = 0.08,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by normalized user-text groups inside each (category, is_multi) stratum.

    Prevents template variants (same sentence with different dates/prices) from
    leaking across train / val / test_holdout (idea adopted from V3 validation split).
    """
    rng = random.Random(seed)
    strata: dict[tuple[str, bool], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        user_concat = "||".join(m["content"] for m in r["messages"] if m["role"] == "user")
        gkey = normalize_for_group(user_concat)
        strata[(r["category"], r["num_turns"] >= 2)][gkey].append(r)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    holdout: list[dict[str, Any]] = []

    for skey in sorted(strata.keys()):
        groups = list(strata[skey].values())
        rng.shuffle(groups)
        total = sum(len(g) for g in groups)
        target_val = max(1, round(total * val_ratio)) if total >= 12 else 0
        target_hold = max(1, round(total * holdout_ratio)) if total >= 12 else 0

        cur_val = cur_hold = 0
        for g in groups:
            if cur_val < target_val and cur_val + len(g) <= target_val + 2:
                val.extend(g)
                cur_val += len(g)
            elif cur_hold < target_hold and cur_hold + len(g) <= target_hold + 2:
                holdout.extend(g)
                cur_hold += len(g)
            else:
                train.extend(g)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(holdout)
    return train, val, holdout


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="构建融合 V2（单轮 + 多轮 + 绝对时间推算）SFT 数据集")
    parser.add_argument("--ref_dir", type=Path, default=DEFAULT_REF_DIR)
    parser.add_argument("--max_per_template", type=int, default=8, help="V3 单轮同归一化模板保留上限")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    test_cases = json.loads(TEST_18_PATH.read_text(encoding="utf-8"))
    v1_rows = load_v1_rows()
    v3_rows, v3_stats = load_curated_v3_rows(
        args.ref_dir, test_cases, max_per_norm_template_single=args.max_per_template, seed=args.seed
    )

    # Final cross-source dedup (V1 always wins)
    seen_last = {r["messages"][-1]["content"] for r in v1_rows}
    dedup_v3 = []
    cross_dups = 0
    for r in v3_rows:
        lr = r["messages"][-1]["content"]
        if lr in seen_last:
            cross_dups += 1
            continue
        seen_last.add(lr)
        dedup_v3.append(r)

    all_rows = v1_rows + dedup_v3
    train, val, holdout = group_stratified_split(all_rows, val_ratio=0.08, holdout_ratio=0.08, seed=args.seed)

    # Cross-split exact-normalized group check
    def group_set(rows: list[dict[str, Any]]) -> set[str]:
        return {
            normalize_for_group("||".join(m["content"] for m in r["messages"] if m["role"] == "user"))
            for r in rows
        }

    g_tr, g_va, g_ho = group_set(train), group_set(val), group_set(holdout)
    overlap_tr_va = len(g_tr & g_va)
    overlap_tr_ho = len(g_tr & g_ho)
    overlap_va_ho = len(g_va & g_ho)

    # Compute final quality stats
    last_replies = [r["messages"][-1]["content"] for r in all_rows]
    asst_lens = [len(m["content"]) for r in all_rows for m in r["messages"] if m["role"] == "assistant"]
    open_top = Counter(x[:10] for x in last_replies).most_common(10)
    time_re = re.compile(r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}")
    abs_time_rows = sum(
        1 for r in all_rows if time_re.search(" ".join(m["content"] for m in r["messages"] if m["role"] == "user"))
    )

    write_jsonl(V2_DIR / "ecommerce_sft_v2.jsonl", all_rows)
    write_jsonl(V2_DIR / "splits" / "train.jsonl", train)
    write_jsonl(V2_DIR / "splits" / "val.jsonl", val)
    write_jsonl(V2_DIR / "splits" / "test_holdout.jsonl", holdout)

    report = {
        "total_samples": len(all_rows),
        "single_turn": sum(1 for r in all_rows if r["num_turns"] == 1),
        "multi_turn": sum(1 for r in all_rows if r["num_turns"] >= 2),
        "unique_last_replies": len(set(last_replies)),
        "abs_time_arithmetic_samples": abs_time_rows,
        "source_counts": dict(Counter(r["source"] for r in all_rows)),
        "category_counts": dict(Counter(r["category"] for r in all_rows)),
        "difficulty_counts": dict(Counter(r["difficulty"] for r in all_rows)),
        "assistant_char_len": {
            "min": min(asst_lens),
            "avg": round(sum(asst_lens) / len(asst_lens), 1),
            "max": max(asst_lens),
        },
        "top_10_last_reply_openings": open_top,
        "v3_curation_stats": v3_stats,
        "cross_source_duplicates_dropped": cross_dups,
        "splits": {
            "train": len(train),
            "val": len(val),
            "test_holdout": len(holdout),
            "train_multi_turn": sum(1 for r in train if r["num_turns"] >= 2),
            "val_multi_turn": sum(1 for r in val if r["num_turns"] >= 2),
            "holdout_multi_turn": sum(1 for r in holdout if r["num_turns"] >= 2),
            "normalized_group_overlap_tr_va": overlap_tr_va,
            "normalized_group_overlap_tr_ho": overlap_tr_ho,
            "normalized_group_overlap_va_ho": overlap_va_ho,
        },
    }
    (V2_DIR / "v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] V2 融合数据集构建完成: 总计 {len(all_rows)} 条（单轮 {report['single_turn']} / 多轮 {report['multi_turn']}）")
    print(f"  - 来源分布: {report['source_counts']}")
    print(f"  - 类别分布: {report['category_counts']}")
    print(f"  - 难度分布: {report['difficulty_counts']}")
    print(f"  - 末轮唯一性: {report['unique_last_replies']}/{len(all_rows)}")
    print(f"  - 含绝对时间推算样本: {abs_time_rows} 条")
    print(f"  - 切分结果: train={len(train)} (多轮 {report['splits']['train_multi_turn']}), val={len(val)} (多轮 {report['splits']['val_multi_turn']}), holdout={len(holdout)} (多轮 {report['splits']['holdout_multi_turn']})")
    print(f"  - 归一化组跨切分泄漏: tr∩va={overlap_tr_va}, tr∩ho={overlap_tr_ho}, va∩ho={overlap_va_ho}")
    print(f"  - V3 过滤统计: {v3_stats}")
    print(f"  - 最高频 10 字开场: {open_top[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
