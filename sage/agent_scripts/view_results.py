#!/usr/bin/env python3
"""
View and filter evaluation results from a SAGE iteration.

Usage:
    python view_results.py                       # Show summary + first 10 errors
    python view_results.py --incorrect           # Show all incorrect results
    python view_results.py --correct             # Show all correct results
    python view_results.py --index 42            # Show specific sample by index
    python view_results.py --n 20                # Limit number of results shown
    python view_results.py --incorrect --n 5     # Show first 5 errors
    python view_results.py --show-response       # Include full model response
"""
import argparse
import json
import re
from pathlib import Path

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
    """Detect task type from the data."""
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


def extract_finer_questions(question_text):
    """
    FiNER questions start with a huge XBRL tag list. Extract just the actual
    numbered sub-questions from the end of the question text.
    """
    # Find the section after "Answer the following N independent questions"
    match = re.search(r'Answer the following \d+ independent questions.*?\n(.*)', question_text, re.DOTALL)
    if match:
        remainder = match.group(1).strip()
        # Split into numbered questions
        parts = re.split(r'\n(?=\d+\.)', remainder)
        return [p.strip() for p in parts if p.strip()]
    # Fallback: grab the last 1000 chars which contain the actual questions
    return [question_text[-1000:].strip()]


def format_finer_comparison(predicted, target):
    """Show per-position tag comparison for FiNER comma-separated answers."""
    pred_tags = [t.strip() for t in predicted.split(",")]
    tgt_tags = [t.strip() for t in target.split(",")]
    n = max(len(pred_tags), len(tgt_tags))
    lines = []
    for i in range(n):
        p = pred_tags[i] if i < len(pred_tags) else "(missing)"
        t = tgt_tags[i] if i < len(tgt_tags) else "(missing)"
        mark = "✓" if p == t else "✗"
        lines.append(f"  [{i+1}] {mark}  predicted: {p}")
        if p != t:
            lines.append(f"        expected: {t}")
    return "\n".join(lines)


def detect_formula_metric(question):
    """Identify the financial metric in a formula question."""
    q_lower = question.lower()
    keywords = {
        "WACC": ["wacc", "weighted average cost of capital"],
        "EAR": ["ear", "effective annual rate", "effective interest rate"],
        "APR": ["apr", "annual percentage rate"],
        "ROI": ["roi", "return on investment"],
        "ROE": ["roe", "return on equity"],
        "ROA": ["roa", "return on assets"],
        "CAPM": ["capm", "expected return", "required return", "cost of equity"],
        "NPV": ["npv", "net present value"],
        "Sharpe Ratio": ["sharpe ratio"],
        "Beta": ["beta"],
        "Gross Profit Margin": ["gross profit margin", "gross margin"],
        "Net Profit Margin": ["net profit margin", "net margin"],
        "Operating Margin": ["operating margin"],
        "Current Ratio": ["current ratio"],
        "Black-Scholes": ["black-scholes", "black scholes", "option price"],
    }
    for metric, kws in keywords.items():
        for kw in kws:
            if kw in q_lower:
                return metric
    return None


def print_result(r, task, show_response=False):
    status = "CORRECT" if r["is_correct"] else "INCORRECT"
    print(f"### Sample {r['index']} — {status}")

    if task == "finer":
        sub_qs = extract_finer_questions(r["question"])
        print(f"**Sub-questions:**")
        for sq in sub_qs:
            print(f"  {sq[:300]}{'...' if len(sq) > 300 else ''}")
        print(f"**Answer comparison (per position):**")
        print(format_finer_comparison(r["predicted"], r["target"]))
    else:
        metric = detect_formula_metric(r["question"]) if task == "formula" else None
        if metric:
            print(f"**Metric:** {metric}")
        print(f"**Question:** {r['question'][:400]}{'...' if len(r['question']) > 400 else ''}")
        if r.get("context"):
            ctx = r["context"]
            print(f"**Context:** {ctx[:400]}{'...' if len(ctx) > 400 else ''}")
        print(f"**Expected:**  {r['target']}")
        print(f"**Predicted:** {r['predicted']}")

        if task == "formula":
            try:
                pred_f = float(r["predicted"])
                tgt_f = float(r["target"])
                if tgt_f != 0:
                    ratio = pred_f / tgt_f
                    if abs(ratio - 100) < 5:
                        print(f"  ⚠ Likely % vs decimal error (predicted is ~100× target)")
                    elif abs(ratio - 0.01) < 0.005:
                        print(f"  ⚠ Likely decimal vs % error (predicted is ~0.01× target)")
                    elif abs(ratio - 1000) < 50:
                        print(f"  ⚠ Likely unit scaling error (predicted is ~1000× target)")
                    elif abs(ratio - 1) < 0.01 and abs(pred_f - tgt_f) > 0.001:
                        print(f"  ⚠ Likely rounding/precision error (within 1%)")
            except (ValueError, TypeError):
                pass

    if show_response and r.get("response"):
        resp = r["response"]
        print(f"**Full Response:**\n{resp[:2000]}{'...' if len(resp) > 2000 else ''}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="View and filter evaluation results from a SAGE iteration"
    )
    parser.add_argument("--incorrect", action="store_true", help="Show only incorrect results")
    parser.add_argument("--correct", action="store_true", help="Show only correct results")
    parser.add_argument("--index", type=int, help="Show specific sample by index")
    parser.add_argument("--n", type=int, help="Maximum number of results to show")
    parser.add_argument("--show-response", action="store_true", help="Include full model response")
    args = parser.parse_args()

    results_file = DATASET_DIR / "results.jsonl"
    if not results_file.exists():
        print(f"Error: {results_file} not found")
        return

    results = load_results(results_file)
    task = detect_task(results)

    summary_file = DATASET_DIR / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        print(f"# Evaluation Summary  (task: {task})\n")
        print(f"- **Total:** {summary['total']}")
        print(f"- **Correct:** {summary['correct']} ({summary['accuracy']:.1%})")
        print(f"- **Incorrect:** {summary['incorrect']} ({1 - summary['accuracy']:.1%})")
        print()

    if args.index is not None:
        results = [r for r in results if r["index"] == args.index]
    elif args.incorrect:
        results = [r for r in results if not r["is_correct"]]
    elif args.correct:
        results = [r for r in results if r["is_correct"]]

    if args.n:
        results = results[:args.n]

    if not results:
        print("No matching results found.")
        return

    print(f"Showing {len(results)} result(s):\n")
    for r in results:
        print_result(r, task, show_response=args.show_response)


if __name__ == "__main__":
    main()
