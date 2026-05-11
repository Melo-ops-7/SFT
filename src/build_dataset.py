"""Validate, audit, deduplicate, and stratified-split the 603-sample SFT dataset.

Usage (runs on pure CPU, zero GPU dependencies):
    python src/build_dataset.py
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prompt_utils import DEFAULT_SYSTEM_PROMPT, HALLUCINATION_STOP_MARKERS

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TEST_18_PATH = ROOT / "data" / "test_cases_18.json"
MERGED_PATH = ROOT / "data" / "ecommerce_sft_603.jsonl"
SPLITS_DIR = ROOT / "data" / "splits"
REPORT_PATH = ROOT / "data" / "dataset_report.json"

EXPECTED_CATEGORIES = {
    "product": 100,
    "order": 103,
    "logistics": 100,
    "after_sales": 100,
    "promotion": 100,
    "complaint": 100,
}

EXPECTED_DIFFICULTY = {
    "easy": 205,
    "medium": 199,
    "hard": 199,
}

FORBIDDEN_TEST_TOKENS = ["K87", "T20", "20261001001", "龙岗区配送站"]

# High-risk overreach / unsafe phrases that should never appear in gold assistant outputs
BAD_OUTPUT_PATTERNS = [
    r"已为您取消",
    r"已经帮您取消",
    r"已为您修改地址",
    r"已经为您改好地址",
    r"已为您退款",
    r"已为您审核通过",
    r"已为您拦截",
    r"已为您补差价",
    r"破例给您",
    r"马上赔您",
    r"同意赔偿\d+",
    r"保证今天(一定)?送到",
    r"今天一定能送到",
    r"已经丢件",
    r"肯定丢了",
    r"(请|麻烦)(?![^。！？]{0,4}(?:不要|勿|别)).{0,6}(提供|发送|告诉).{0,6}(登录密码|支付密码|银行卡密码|短信验证码|验证码)",
    r"\bAPI\b|\bapi\b|订单查询接口|快递公司接口|售后查询接口|订单查询与操作接口|调取接口|权限和接口|开票系统权限",
]


def extract_user_question(input_text: str) -> str:
    """Extract the user question portion from unified `业务上下文：... 用户问题：...` input."""
    marker = "用户问题："
    idx = input_text.rfind(marker)
    if idx != -1:
        return input_text[idx + len(marker) :].strip()
    return input_text.strip()


def char_ngrams(text: str, n: int = 3) -> set[str]:
    cleaned = re.sub(r"[\s，。！？、；：“”‘’（）()\[\]{}.,!?;:\"'`~—\-·/\\]", "", text.lower())
    if len(cleaned) < n:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + n] for i in range(len(cleaned) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_raw_records() -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for cat in EXPECTED_CATEGORIES:
        path = RAW_DIR / f"{cat}.jsonl"
        if not path.exists():
            errors.append(f"缺少原始文件: {path}")
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for line_no, raw in enumerate(lines, start=1):
            stripped = raw.strip()
            if not stripped:
                errors.append(f"{path.name}:{line_no} 存在空行")
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{line_no} JSON 解析失败: {exc}")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path.name}:{line_no} 不是 JSON 对象")
                continue
            obj["_source_file"] = path.name
            obj["_source_line"] = line_no
            records.append(obj)
    return records, errors


def validate_records(
    records: list[dict[str, Any]], test_cases: list[dict[str, Any]]
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    required_fields = {"category", "subcategory", "difficulty", "instruction", "input", "output"}
    cat_counter: Counter[str] = Counter()
    subcat_counter: dict[str, Counter[str]] = defaultdict(Counter)
    diff_counter: Counter[str] = Counter()
    input_lens: list[int] = []
    output_lens: list[int] = []
    opening_counter: Counter[str] = Counter()
    seen_questions: dict[str, str] = {}
    seen_outputs: dict[str, str] = {}
    empty_instruction_count = 0

    test_q_grams = [(tc["test_id"], tc["user_question"], char_ngrams(tc["user_question"], 3)) for tc in test_cases]
    leak_hits: list[dict[str, Any]] = []
    near_dup_questions: list[dict[str, Any]] = []
    q_gram_list: list[tuple[str, str, set[str]]] = []

    bad_out_re = [re.compile(p) for p in BAD_OUTPUT_PATTERNS]

    for idx, r in enumerate(records, start=1):
        loc = f"{r.get('_source_file')}:{r.get('_source_line')}"
        missing = required_fields - set(r.keys())
        if missing:
            errors.append(f"{loc} 缺少字段: {sorted(missing)}")
            continue

        cat = str(r["category"]).strip()
        sub = str(r["subcategory"]).strip()
        diff = str(r["difficulty"]).strip()
        instr = str(r["instruction"]).strip()
        inp = str(r["input"]).strip()
        out = str(r["output"]).strip()

        if cat not in EXPECTED_CATEGORIES:
            errors.append(f"{loc} 非法 category: {cat}")
        if diff not in EXPECTED_DIFFICULTY:
            errors.append(f"{loc} 非法 difficulty: {diff}")
        if not sub:
            errors.append(f"{loc} subcategory 为空")
        if not instr:
            empty_instruction_count += 1
            r["instruction"] = DEFAULT_SYSTEM_PROMPT
        elif instr != DEFAULT_SYSTEM_PROMPT:
            warnings.append(f"{loc} instruction 与默认系统提示词存在差异，已统一规范化")
            r["instruction"] = DEFAULT_SYSTEM_PROMPT

        if "业务上下文：" not in inp or "用户问题：" not in inp:
            errors.append(f"{loc} input 缺少 `业务上下文：` 或 `用户问题：` 结构")
        if not out:
            errors.append(f"{loc} output 为空")

        # Check forbidden test tokens in input/output
        for tok in FORBIDDEN_TEST_TOKENS:
            if tok in inp or tok in out:
                errors.append(f"{loc} 命中保留测试集禁用标识 `{tok}`")

        # Check hallucination markers inside gold output
        for marker in HALLUCINATION_STOP_MARKERS:
            if marker.strip() in out:
                errors.append(f"{loc} output 包含异常续写标签 `{marker.strip()}`")

        # Check risky overreach phrases (skip clearly negated mentions like "无法保证今天一定送到")
        neg_re = re.compile(r"(不能|无法|暂不|暂无|还未|尚未|并不|并非|不是|没有|并未|切勿|不要|请勿|不可|严禁|禁止)")
        for pat in bad_out_re:
            m = pat.search(out)
            if m:
                pre = out[max(0, m.start() - 10) : m.start()]
                if neg_re.search(pre) and "密码" not in pat.pattern and "验证码" not in pat.pattern:
                    continue
                warnings.append(f"{loc} output 疑似命中高风险表达 `{m.group(0)}` -> {out[:60]}...")

        # Exact duplicate checks
        uq = extract_user_question(inp)
        if uq in seen_questions:
            warnings.append(f"{loc} 用户问题与 {seen_questions[uq]} 完全重复: {uq[:40]}")
        else:
            seen_questions[uq] = loc

        if out in seen_outputs:
            warnings.append(f"{loc} output 与 {seen_outputs[out]} 完全重复")
        else:
            seen_outputs[out] = loc

        # Anti-leakage vs 18 test cases (char 3-gram Jaccard)
        uq_grams = char_ngrams(uq, 3)
        for tid, tq, tg in test_q_grams:
            sim = jaccard(uq_grams, tg)
            if sim >= 0.45:
                leak_hits.append({"loc": loc, "test_id": tid, "sim": round(sim, 3), "train_q": uq, "test_q": tq})

        # Near-duplicate check inside training set (sample-level)
        if len(uq) >= 8:
            for prev_loc, prev_q, prev_g in q_gram_list:
                sim = jaccard(uq_grams, prev_g)
                if sim >= 0.72:
                    near_dup_questions.append({"loc_a": prev_loc, "loc_b": loc, "sim": round(sim, 3), "q_a": prev_q, "q_b": uq})
            q_gram_list.append((loc, uq, uq_grams))

        cat_counter[cat] += 1
        subcat_counter[cat][sub] += 1
        diff_counter[diff] += 1
        input_lens.append(len(inp))
        output_lens.append(len(out))
        opening_counter[out[:10]] += 1

    # Check exact category & difficulty counts
    for cat, exp in EXPECTED_CATEGORIES.items():
        actual = cat_counter.get(cat, 0)
        if actual != exp:
            errors.append(f"category={cat} 数量为 {actual}，期望 {exp}")

    for diff, exp in EXPECTED_DIFFICULTY.items():
        actual = diff_counter.get(diff, 0)
        if actual != exp:
            warnings.append(f"difficulty={diff} 数量为 {actual}，期望 {exp}")

    if leak_hits:
        warnings.append(f"发现 {len(leak_hits)} 条与 18 条测试集相似度>=0.45 的样本（请人工复核）")
    if near_dup_questions:
        warnings.append(f"发现 {len(near_dup_questions)} 对训练内高相似问题（Jaccard>=0.72）")

    stats: dict[str, Any] = {
        "total_samples": len(records),
        "empty_instruction_backfilled": empty_instruction_count,
        "category_counts": dict(cat_counter),
        "subcategory_counts": {k: dict(v) for k, v in subcat_counter.items()},
        "difficulty_counts": dict(diff_counter),
        "input_char_len": {
            "min": min(input_lens) if input_lens else 0,
            "avg": round(sum(input_lens) / len(input_lens), 1) if input_lens else 0,
            "max": max(input_lens) if input_lens else 0,
        },
        "output_char_len": {
            "min": min(output_lens) if output_lens else 0,
            "avg": round(sum(output_lens) / len(output_lens), 1) if output_lens else 0,
            "max": max(output_lens) if output_lens else 0,
        },
        "top_10_output_openings": opening_counter.most_common(10),
        "test18_similarity_hits": leak_hits[:20],
        "near_duplicate_pairs": near_dup_questions[:20],
    }
    return errors, warnings, stats


def stratified_split(
    records: list[dict[str, Any]],
    seed: int = 42,
    val_per_cat: int = 10,
    test_per_cat: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified 8:1:1 split by (category, difficulty)."""
    rng = random.Random(seed)
    by_cat_diff: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_cat_diff[r["category"]][r["difficulty"]].append(r)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test_holdout: list[dict[str, Any]] = []

    for cat in sorted(by_cat_diff.keys()):
        diff_map = by_cat_diff[cat]
        # Allocate val/test proportionally across easy/medium/hard (for 10 items: ~4/3/3 or ~3/4/3)
        cat_val: list[dict[str, Any]] = []
        cat_test: list[dict[str, Any]] = []
        cat_train: list[dict[str, Any]] = []

        diffs = ["easy", "medium", "hard"]
        base_val = val_per_cat // len(diffs)
        base_test = test_per_cat // len(diffs)
        rem_val = val_per_cat % len(diffs)
        rem_test = test_per_cat % len(diffs)

        for i, diff in enumerate(diffs):
            bucket = list(diff_map.get(diff, []))
            rng.shuffle(bucket)
            nv = base_val + (1 if i < rem_val else 0)
            nt = base_test + (1 if i < rem_test else 0)
            # Rotate remainder across categories so easy/medium/hard stay balanced
            cat_val.extend(bucket[:nv])
            cat_test.extend(bucket[nv : nv + nt])
            cat_train.extend(bucket[nv + nt :])

        train.extend(cat_train)
        val.extend(cat_val)
        test_holdout.extend(cat_test)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test_holdout)
    return train, val, test_holdout


def check_cross_split_leakage(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test_holdout: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    train_grams = [(extract_user_question(r["input"]), char_ngrams(extract_user_question(r["input"]), 3)) for r in train]
    hits: list[dict[str, Any]] = []
    for split_name, split_rows in [("val", val), ("test_holdout", test_holdout)]:
        for r in split_rows:
            q = extract_user_question(r["input"])
            g = char_ngrams(q, 3)
            for tq, tg in train_grams:
                sim = jaccard(g, tg)
                if sim >= 0.65:
                    hits.append({"split": split_name, "sim": round(sim, 3), "split_q": q, "train_q": tq})
                    break
    return hits


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_keys = ["category", "subcategory", "difficulty", "instruction", "input", "output"]
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            clean = {k: row[k] for k in clean_keys}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def main() -> int:
    records, load_errors = load_raw_records()
    if load_errors:
        print("=== 加载错误 ===")
        for e in load_errors:
            print(" -", e)
        return 1

    test_cases = json.loads(TEST_18_PATH.read_text(encoding="utf-8"))
    errors, warnings, stats = validate_records(records, test_cases)

    if errors:
        print("=== 校验失败（必须修复）===")
        for e in errors:
            print(" -", e)
        return 1

    # Write merged 603-sample JSONL
    write_jsonl(MERGED_PATH, records)

    # Stratified split: 483 train / 60 val / 60 test_holdout
    train, val, test_holdout = stratified_split(records, seed=42, val_per_cat=10, test_per_cat=10)
    cross_hits = check_cross_split_leakage(train, val, test_holdout)

    write_jsonl(SPLITS_DIR / "train.jsonl", train)
    write_jsonl(SPLITS_DIR / "val.jsonl", val)
    write_jsonl(SPLITS_DIR / "test_holdout.jsonl", test_holdout)

    stats["splits"] = {
        "train": len(train),
        "val": len(val),
        "test_holdout": len(test_holdout),
        "train_category": dict(Counter(r["category"] for r in train)),
        "val_category": dict(Counter(r["category"] for r in val)),
        "test_holdout_category": dict(Counter(r["category"] for r in test_holdout)),
        "cross_split_similarity_hits_ge_065": len(cross_hits),
        "cross_split_hits_preview": cross_hits[:10],
    }
    stats["warning_count"] = len(warnings)
    stats["warnings_preview"] = warnings[:30]

    REPORT_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] 数据集构建完成: 总计 {len(records)} 条")
    print(f"  - 合并文件: {MERGED_PATH}")
    print(f"  - 切分结果: train={len(train)}, val={len(val)}, test_holdout={len(test_holdout)}")
    print(f"  - 类别分布: {stats['category_counts']}")
    print(f"  - 难度分布: {stats['difficulty_counts']}")
    print(f"  - input 长度(字符): {stats['input_char_len']}")
    print(f"  - output 长度(字符): {stats['output_char_len']}")
    print(f"  - 与18条测试集高相似命中(>=0.45): {len(stats['test18_similarity_hits'])}")
    print(f"  - 跨切分高相似命中(>=0.65): {len(cross_hits)}")
    if warnings:
        print(f"  - 警告总数: {len(warnings)}（详情见 {REPORT_PATH}）")
        for w in warnings[:10]:
            print("    [WARN]", w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
