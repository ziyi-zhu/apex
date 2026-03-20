#!/usr/bin/env python3
"""
Analyze error patterns in evaluation results from an APEX iteration.

Usage:
    python error_analysis.py                # Full error analysis
    python error_analysis.py --top 10       # Show top 10 error cases
    python error_analysis.py --group-by question_length   # Group errors by question length
    python error_analysis.py --compare-lengths            # Compare predicted vs target lengths
"""
import argparse
import json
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


def analyze_basic(results):
    total = len(results)
    correct = sum(1 for r in results if r["is_correct"])
    incorrect = total - correct

    print(f"# Error Analysis Report\n")
    print(f"## Overview\n")
    print(f"- **Total samples:** {total}")
    print(f"- **Correct:** {correct} ({correct / total * 100:.1f}%)")
    print(f"- **Incorrect:** {incorrect} ({incorrect / total * 100:.1f}%)")
    print()


def analyze_errors(errors, top_n):
    if not errors:
        print("No errors to analyze.")
        return

    print(f"## Error Cases ({len(errors)} total)\n")

    no_answer = [e for e in errors if e["predicted"] == "No final answer found"]
    if no_answer:
        print(f"### Failed to extract answer: {len(no_answer)} cases")
        for e in no_answer[:3]:
            print(f"  - Sample {e['index']}: expected `{e['target']}`")
        print()

    real_errors = [e for e in errors if e["predicted"] != "No final answer found"]
    if real_errors:
        print(f"### Wrong answers: {len(real_errors)} cases\n")
        for i, e in enumerate(real_errors[:top_n]):
            print(f"**Error {i + 1}** (Sample {e['index']})")
            q = e["question"][:300]
            if len(e["question"]) > 300:
                q += "..."
            print(f"- Question: {q}")
            print(f"- Expected: `{e['target']}`")
            print(f"- Got: `{e['predicted']}`")
            print()


def compare_lengths(errors):
    print(f"## Predicted vs Target Length Comparison\n")
    pred_lengths = [len(str(e["predicted"])) for e in errors]
    tgt_lengths = [len(str(e["target"])) for e in errors]

    if pred_lengths and tgt_lengths:
        avg_pred = sum(pred_lengths) / len(pred_lengths)
        avg_tgt = sum(tgt_lengths) / len(tgt_lengths)
        print(f"- Avg predicted length: {avg_pred:.1f} chars")
        print(f"- Avg target length: {avg_tgt:.1f} chars")

        longer = sum(1 for p, t in zip(pred_lengths, tgt_lengths) if p > t)
        shorter = sum(1 for p, t in zip(pred_lengths, tgt_lengths) if p < t)
        same = sum(1 for p, t in zip(pred_lengths, tgt_lengths) if p == t)
        print(f"- Predicted longer: {longer}, shorter: {shorter}, same length: {same}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze error patterns in evaluation results"
    )
    parser.add_argument("--top", type=int, default=20, help="Number of top error cases to show")
    parser.add_argument(
        "--compare-lengths", action="store_true",
        help="Compare predicted vs target answer lengths"
    )
    args = parser.parse_args()

    results_file = DATASET_DIR / "results.jsonl"
    if not results_file.exists():
        print(f"Error: {results_file} not found")
        return

    results = load_results(results_file)
    analyze_basic(results)

    errors = [r for r in results if not r["is_correct"]]
    analyze_errors(errors, args.top)

    if args.compare_lengths and errors:
        compare_lengths(errors)


if __name__ == "__main__":
    main()
