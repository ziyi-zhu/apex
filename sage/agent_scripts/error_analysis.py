#!/usr/bin/env python3
"""
Analyze error patterns in evaluation results from a SAGE iteration.

Works for both FiNER (XBRL tag classification) and Formula (financial calculation) tasks.

Usage:
    python error_analysis.py                # Full error analysis
    python error_analysis.py --top 10       # Show top N error cases in detail
    python error_analysis.py --scale        # Formula: show scale/unit error breakdown
    python error_analysis.py --confusion    # FiNER: show top confused tag pairs
"""
import argparse
import json
import re
from pathlib import Path
from collections import Counter

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_DIR = SCRIPT_DIR.parent / "dataset"


def load_results(path):
    results = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def detect_task(results):
    if not results:
        return "unknown"
    sample = results[0]
    q = sample.get("question", "")
    t = sample.get("target", "")
    if "Output US GAAP tags" in q or "US GAAP" in q:
        return "finer"
    try:
        float(t)
        return "formula"
    except (ValueError, TypeError):
        pass
    return "generic"


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

def analyze_basic(results, task):
    total = len(results)
    correct = sum(1 for r in results if r["is_correct"])
    incorrect = total - correct
    print(f"# Error Analysis Report  (task: {task})\n")
    print(f"## Overview\n")
    print(f"- **Total samples:** {total}")
    print(f"- **Correct:** {correct} ({correct / total * 100:.1f}%)")
    print(f"- **Incorrect:** {incorrect} ({incorrect / total * 100:.1f}%)")
    print()


def show_extraction_failures(errors):
    no_answer = [e for e in errors if e["predicted"] == "No final answer found"]
    if no_answer:
        print(f"### Failed to extract answer: {len(no_answer)} cases")
        for e in no_answer[:5]:
            print(f"  - Sample {e['index']}: expected `{e['target']}`")
        print()
    return [e for e in errors if e["predicted"] != "No final answer found"]


# ---------------------------------------------------------------------------
# FiNER-specific
# ---------------------------------------------------------------------------

def extract_finer_questions(question_text):
    match = re.search(r'Answer the following \d+ independent questions.*?\n(.*)', question_text, re.DOTALL)
    if match:
        parts = re.split(r'\n(?=\d+\.)', match.group(1).strip())
        return [p.strip() for p in parts if p.strip()]
    return [question_text[-800:].strip()]


def compute_per_tag_accuracy(all_results):
    """Compute accuracy for each expected tag across all sub-questions."""
    tag_correct = Counter()
    tag_total = Counter()
    for r in all_results:
        pred_tags = [t.strip() for t in r["predicted"].split(",")]
        tgt_tags = [t.strip() for t in r["target"].split(",")]
        for i in range(min(len(pred_tags), len(tgt_tags))):
            tag_total[tgt_tags[i]] += 1
            if pred_tags[i] == tgt_tags[i]:
                tag_correct[tgt_tags[i]] += 1
    return tag_correct, tag_total


def analyze_finer_errors(all_results, errors, top_n, show_confusion, show_per_tag):
    print(f"## FiNER Error Analysis ({len(errors)} incorrect samples)\n")

    position_errors = Counter()
    tag_confusion = Counter()
    num_tags_wrong = Counter()

    for e in errors:
        pred_tags = [t.strip() for t in e["predicted"].split(",")]
        tgt_tags = [t.strip() for t in e["target"].split(",")]
        n = max(len(pred_tags), len(tgt_tags))
        wrong_in_sample = 0
        for i in range(n):
            p = pred_tags[i] if i < len(pred_tags) else "(missing)"
            t = tgt_tags[i] if i < len(tgt_tags) else "(missing)"
            if p != t:
                position_errors[i + 1] += 1
                tag_confusion[(t, p)] += 1
                wrong_in_sample += 1
        num_tags_wrong[wrong_in_sample] += 1

    print(f"### Wrong sub-questions per sample\n")
    for n_wrong in sorted(num_tags_wrong):
        count = num_tags_wrong[n_wrong]
        print(f"  - {n_wrong} wrong: {count} samples ({count / len(errors) * 100:.1f}%)")
    print()

    print(f"### Errors by sub-question position\n")
    for pos in sorted(position_errors):
        cnt = position_errors[pos]
        print(f"  - Position {pos}: {cnt} errors ({cnt / len(errors) * 100:.1f}% of error cases)")
    print()

    if show_confusion and tag_confusion:
        print(f"### Top confused tag pairs (expected → predicted)\n")
        for (expected, predicted), count in tag_confusion.most_common(25):
            print(f"  - `{expected}` → `{predicted}`: {count}×")
        print()

    if show_per_tag:
        tag_correct, tag_total = compute_per_tag_accuracy(all_results)
        tags_with_errors = [
            (tag, tag_correct.get(tag, 0), tag_total[tag])
            for tag in tag_total
            if tag_correct.get(tag, 0) < tag_total[tag]
        ]
        tags_with_errors.sort(key=lambda x: (x[1] / x[2] if x[2] else 1, -x[2]))
        print(f"### Per-tag accuracy (tags with errors, sorted by accuracy ascending)\n")
        for tag, correct, total in tags_with_errors:
            acc = correct / total * 100 if total else 0
            print(f"  - `{tag}`: {correct}/{total} ({acc:.0f}%) — {total - correct} errors")
        print()

    print(f"### Sample error cases (first {top_n})\n")
    for i, e in enumerate(errors[:top_n]):
        sub_qs = extract_finer_questions(e["question"])
        pred_tags = [t.strip() for t in e["predicted"].split(",")]
        tgt_tags = [t.strip() for t in e["target"].split(",")]
        print(f"**Error {i + 1}** (Sample {e['index']})")
        for j, sq in enumerate(sub_qs):
            p = pred_tags[j] if j < len(pred_tags) else "(missing)"
            t = tgt_tags[j] if j < len(tgt_tags) else "(missing)"
            mark = "✓" if p == t else "✗"
            print(f"  [{j+1}] {mark} {sq[:200]}{'...' if len(sq) > 200 else ''}")
            if p != t:
                print(f"       expected:  `{t}`")
                print(f"       predicted: `{p}`")
        print()


# ---------------------------------------------------------------------------
# Formula-specific
# ---------------------------------------------------------------------------

def classify_formula_error(predicted, target):
    """Classify a formula error into a category."""
    try:
        p = float(predicted)
        t = float(target)
    except (ValueError, TypeError):
        return "parse_failure"

    if t == 0:
        return "zero_target"

    ratio = p / t
    if abs(ratio - 100) < 2:
        return "pct_vs_decimal"        # e.g. 20.0 when answer is 0.20
    if abs(ratio - 0.01) < 0.002:
        return "decimal_vs_pct"        # e.g. 0.002 when answer is 0.20
    if abs(ratio - 1000) < 20:
        return "unit_scaling_1000x"    # thousands vs units
    if abs(ratio - 0.001) < 0.00002:
        return "unit_scaling_div1000"
    if abs(ratio - 1000000) < 20000:
        return "unit_scaling_1m"
    if abs(p - t) < 0.01 * abs(t):
        return "rounding"              # within 1% — rounding/precision issue
    if abs(p - t) < 0.05 * abs(t):
        return "near_miss"             # within 5%
    if abs(ratio - 1) < 0.20:
        return "moderate_miss"         # within 20%
    return "large_error"


_METRIC_KEYWORDS = {
    "WACC": ["wacc", "weighted average cost of capital"],
    "EAR": ["ear", "effective annual rate", "effective interest rate", "effective rate"],
    "APR": ["apr", "annual percentage rate"],
    "ROI": ["roi", "return on investment"],
    "ROE": ["roe", "return on equity"],
    "ROA": ["roa", "return on assets"],
    "CAPM/Expected Return": ["capm", "expected return", "required return", "cost of equity"],
    "NPV": ["npv", "net present value"],
    "Sharpe Ratio": ["sharpe ratio"],
    "Jensen's Alpha": ["jensen", "alpha"],
    "Beta": ["beta"],
    "Gross Profit Margin": ["gross profit margin", "gross margin"],
    "Net Profit Margin": ["net profit margin", "net margin"],
    "Operating Margin": ["operating margin", "operating profit margin"],
    "Current Ratio": ["current ratio"],
    "Dividend Yield": ["dividend yield"],
    "Dividend Payout": ["dividend payout", "payout ratio"],
    "Inflation Rate": ["inflation rate"],
    "Interest Coverage": ["interest coverage"],
    "P/E Ratio": ["p/e ratio", "price-to-earnings", "price to earnings"],
    "P/B Ratio": ["p/b ratio", "price-to-book", "price to book"],
    "EPS": ["earnings per share", "eps"],
    "Black-Scholes": ["black-scholes", "black scholes", "option price", "call option", "put option"],
    "Put-Call Parity": ["put-call parity", "put call parity"],
    "Annuity/NPV Payments": ["annuity", "periodic payment", "present value of"],
    "PPP": ["purchasing power parity", "ppp"],
    "Bond/Debt": ["bond price", "coupon", "yield to maturity", "ytm"],
}


def detect_financial_metric(question):
    """Identify the financial metric in a question."""
    q_lower = question.lower()
    for metric, keywords in _METRIC_KEYWORDS.items():
        for kw in keywords:
            if kw in q_lower:
                return metric
    return "Other"


def analyze_formula_errors(errors, top_n, show_scale):
    print(f"## Formula Error Analysis ({len(errors)} incorrect samples)\n")

    categories = Counter()
    for e in errors:
        cat = classify_formula_error(e["predicted"], e["target"])
        categories[cat] = categories.get(cat, 0) + 1

    cat_labels = {
        "pct_vs_decimal": "Percentage expressed as integer (×100 off)",
        "decimal_vs_pct": "Decimal when percentage expected (÷100 off)",
        "unit_scaling_1000x": "Unit scaling error (×1000 off, e.g. thousands vs units)",
        "unit_scaling_div1000": "Unit scaling error (÷1000 off)",
        "unit_scaling_1m": "Unit scaling error (×1M off)",
        "rounding": "Near-correct (within 1%, rounding/precision)",
        "near_miss": "Near miss (within 5%)",
        "moderate_miss": "Moderate miss (within 20%)",
        "large_error": "Large error (formula or conceptual mistake)",
        "zero_target": "Target is zero (special case)",
        "parse_failure": "Could not parse predicted or target as number",
    }

    print(f"### Error categories\n")
    for cat, count in categories.most_common():
        label = cat_labels.get(cat, cat)
        print(f"  - **{label}**: {count} ({count / len(errors) * 100:.1f}%)")
    print()

    # Per-metric error breakdown
    metric_errors = Counter()
    metric_categories = {}
    for e in errors:
        metric = detect_financial_metric(e["question"])
        cat = classify_formula_error(e["predicted"], e["target"])
        metric_errors[metric] += 1
        metric_categories.setdefault(metric, Counter())[cat] += 1

    print(f"### Errors by financial metric\n")
    for metric, count in metric_errors.most_common():
        top_cats = metric_categories[metric].most_common(3)
        cats_str = ", ".join(f"{cat_labels.get(c, c).split('(')[0].strip()} ({n})" for c, n in top_cats)
        print(f"  - **{metric}**: {count} errors — {cats_str}")
    print()

    if show_scale:
        scale_errors = [e for e in errors
                        if classify_formula_error(e["predicted"], e["target"])
                        in ("pct_vs_decimal", "decimal_vs_pct",
                            "unit_scaling_1000x", "unit_scaling_div1000", "unit_scaling_1m")]
        if scale_errors:
            print(f"### Scale/unit error examples\n")
            for e in scale_errors[:10]:
                metric = detect_financial_metric(e["question"])
                cat = classify_formula_error(e["predicted"], e["target"])
                print(f"  - Sample {e['index']} ({metric}, {cat}): "
                      f"expected `{e['target']}`, got `{e['predicted']}`")
                q = e["question"][:200]
                print(f"    Question: {q}{'...' if len(e['question']) > 200 else ''}")
            print()

    print(f"### Sample error cases (first {top_n})\n")
    for i, e in enumerate(errors[:top_n]):
        cat = classify_formula_error(e["predicted"], e["target"])
        label = cat_labels.get(cat, cat)
        metric = detect_financial_metric(e["question"])
        print(f"**Error {i + 1}** (Sample {e['index']}) — {metric} — {label}")
        q = e["question"][:300]
        print(f"- Question: {q}{'...' if len(e['question']) > 300 else ''}")
        print(f"- Expected:  `{e['target']}`")
        print(f"- Predicted: `{e['predicted']}`")
        print()


# ---------------------------------------------------------------------------
# Generic fallback
# ---------------------------------------------------------------------------

def analyze_generic_errors(errors, top_n):
    print(f"## Error Cases ({len(errors)} total)\n")
    for i, e in enumerate(errors[:top_n]):
        print(f"**Error {i + 1}** (Sample {e['index']})")
        print(f"- Question: {e['question'][:300]}{'...' if len(e['question']) > 300 else ''}")
        print(f"- Expected:  `{e['target']}`")
        print(f"- Predicted: `{e['predicted']}`")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze error patterns in evaluation results"
    )
    parser.add_argument("--top", type=int, default=20,
                        help="Number of detailed error cases to show (default: 20)")
    parser.add_argument("--scale", action="store_true",
                        help="Formula: show examples of scale/unit errors")
    parser.add_argument("--confusion", action="store_true",
                        help="FiNER: show top confused tag pairs")
    parser.add_argument("--per-tag", action="store_true",
                        help="FiNER: show per-tag accuracy breakdown")
    args = parser.parse_args()

    results_file = DATASET_DIR / "results.jsonl"
    if not results_file.exists():
        print(f"Error: {results_file} not found")
        return

    results = load_results(results_file)
    task = detect_task(results)
    analyze_basic(results, task)

    errors = [r for r in results if not r["is_correct"]]
    errors = show_extraction_failures(errors)

    if task == "finer":
        analyze_finer_errors(results, errors, args.top,
                             show_confusion=args.confusion,
                             show_per_tag=args.per_tag)
    elif task == "formula":
        analyze_formula_errors(errors, args.top, show_scale=args.scale)
    else:
        analyze_generic_errors(errors, args.top)


if __name__ == "__main__":
    main()
