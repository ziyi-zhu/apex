#!/usr/bin/env python3
"""
View and filter evaluation results from an APEX iteration.

Usage:
    python view_results.py                       # Show summary + first 10 errors
    python view_results.py --incorrect           # Show all incorrect results
    python view_results.py --correct             # Show all correct results
    python view_results.py --index 42            # Show specific sample by index
    python view_results.py --n 20               # Limit number of results shown
    python view_results.py --incorrect --n 5    # Show first 5 errors
    python view_results.py --show-response      # Include full model response
"""
import argparse
import json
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


def print_result(r, show_response=False):
    status = "CORRECT" if r["is_correct"] else "INCORRECT"
    print(f"### Sample {r['index']} — {status}")
    print(f"**Question:** {r['question'][:500]}")
    if r.get("context"):
        ctx = r["context"]
        if len(ctx) > 500:
            ctx = ctx[:500] + "..."
        print(f"**Context:** {ctx}")
    print(f"**Expected:** {r['target']}")
    print(f"**Predicted:** {r['predicted']}")
    if show_response and r.get("response"):
        resp = r["response"]
        if len(resp) > 2000:
            resp = resp[:2000] + "..."
        print(f"**Full Response:**\n{resp}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="View and filter evaluation results from an APEX iteration"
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

    summary_file = DATASET_DIR / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        print(f"# Evaluation Summary\n")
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
        print_result(r, show_response=args.show_response)


if __name__ == "__main__":
    main()
