#!/usr/bin/env python3
"""
Entry point for SAGE on finance benchmark tasks (FiNER, Formula).

Usage:
    # Offline optimization (iterative prompt improvement on train, final eval on test)
    python -m eval.finance.run_sage \
        --task_name formula \
        --mode offline \
        --num_iterations 5 \
        --num_prompts 3 \
        --save_path ./results

    # Eval-only (evaluate a specific prompt on test set)
    python -m eval.finance.run_sage \
        --task_name formula \
        --mode eval_only \
        --initial_prompt_path ./results/sage_run_.../best_prompt.txt \
        --save_path ./results

    # Resume offline run (same --task_name as the run folder; --num_iterations = target total)
    python -m eval.finance.run_sage \
        --task_name finer \
        --mode offline \
        --resume_from ./results/sage_run_YYYYMMDD_HHMMSS_finer_offline \
        --num_iterations 10
"""
import os
import json
import argparse
from pathlib import Path

from .data_processor import DataProcessor
from sage import SAGE


def parse_args():
    parser = argparse.ArgumentParser(description="SAGE System — Finance Benchmark")

    # Task
    parser.add_argument("--task_name", type=str, required=True,
                        help="Task name: 'finer' or 'formula'")
    parser.add_argument("--mode", type=str, default="offline",
                        choices=["offline", "eval_only"],
                        help="Run mode")
    parser.add_argument("--initial_prompt_path", type=str, default=None,
                        help="Path to an initial prompt file (optional)")

    # Task model (for evaluating prompts on the benchmark)
    parser.add_argument("--api_provider", type=str, default="openrouter",
                        choices=["openrouter", "sambanova", "together", "openai", "commonstack"],
                        help="API provider for the task model")
    parser.add_argument("--task_model", type=str,
                        default="deepseek/deepseek-chat-v3.1",
                        help="Model for benchmark evaluation")
    parser.add_argument("--max_tokens", type=int, default=4096,
                        help="Max tokens for task model responses")

    # Agent model (Claude for the optimization pipeline)
    parser.add_argument("--agent_model", type=str, default="sonnet",
                        help="Claude model for the agent pipeline")
    parser.add_argument("--agent_max_turns", type=int, default=200,
                        help="Max turns for the agent pipeline")
    parser.add_argument("--agent_max_budget_usd", type=float, default=50.0,
                        help="Max budget in USD per iteration for the agent pipeline")
    parser.add_argument("--agent_effort", type=str, default="high",
                        choices=["low", "medium", "high"],
                        help="Agent effort level")

    # SAGE configuration
    parser.add_argument("--num_iterations", type=int, default=10,
                        help="Number of optimization iterations")
    parser.add_argument("--num_prompts", type=int, default=3,
                        help="Number of new prompts to generate per iteration")
    parser.add_argument("--test_workers", type=int, default=20,
                        help="Parallel workers for evaluation")

    # Data subset (for quick testing)
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Limit training samples (for quick testing)")
    parser.add_argument("--max_test_samples", type=int, default=None,
                        help="Limit test samples (for quick testing)")

    # Resume
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to a previous SAGE run directory to continue from")

    # Output
    parser.add_argument("--save_path", type=str, default=None,
                        help="Directory for new runs (parent of sage_run_*). "
                        "Optional when --resume_from is set (defaults to parent of that path).")

    args = parser.parse_args()
    if args.save_path is None:
        if args.resume_from:
            args.save_path = str(Path(args.resume_from).resolve().parent)
        else:
            parser.error("the following arguments are required: --save_path")
    return args


def load_data(data_path: str):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    data = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    print(f"Loaded {len(data)} samples from {data_path}")
    return data


def preprocess_data(task_name, task_config, mode):
    processor = DataProcessor(task_name=task_name)

    if mode == "eval_only":
        train_samples = None
        if "test_data" in task_config:
            test_samples = load_data(task_config["test_data"])
            test_samples = processor.process_task_data(test_samples)
        else:
            raise ValueError("eval_only mode requires test data in config")
        print(f"Eval-only mode: testing on {len(test_samples)} examples")
    else:
        train_samples = load_data(task_config["train_data"])
        train_samples = processor.process_task_data(train_samples)
        if "test_data" in task_config:
            test_samples = load_data(task_config["test_data"])
            test_samples = processor.process_task_data(test_samples)
        else:
            test_samples = None
        print(f"Offline mode: training on {len(train_samples)} examples"
              + (f", testing on {len(test_samples)}" if test_samples else ""))

    return train_samples, test_samples, processor


def load_initial_prompt(path):
    if path and os.path.exists(path):
        with open(path, "r") as f:
            return f.read().strip()
    return None


def main():
    args = parse_args()

    if args.resume_from:
        resume_path = os.path.abspath(args.resume_from)
        if not os.path.isdir(resume_path):
            raise FileNotFoundError(f"--resume_from is not a directory: {resume_path}")
        prev_cfg = os.path.join(resume_path, "run_config.json")
        if os.path.isfile(prev_cfg):
            with open(prev_cfg, "r", encoding="utf-8") as f:
                prev = json.load(f)
            prev_task = prev.get("task_name")
            if prev_task and prev_task != args.task_name:
                raise ValueError(
                    f"--task_name {args.task_name!r} does not match resumed run "
                    f"({prev_task!r} in {prev_cfg}). Use --task_name {prev_task!r}."
                )

    print(f"\n{'=' * 60}")
    print("SAGE SYSTEM — Finance Benchmark")
    print(f"{'=' * 60}")
    print(f"Task: {args.task_name}")
    print(f"Mode: {args.mode.upper().replace('_', ' ')}")
    print(f"Task Model: {args.task_model}")
    print(f"Agent Model: {args.agent_model}")
    print(f"{'=' * 60}\n")

    # Load data
    with open("./eval/finance/data/sample_config.json", "r") as f:
        all_config = json.load(f)

    train_samples, test_samples, data_processor = preprocess_data(
        args.task_name, all_config[args.task_name], args.mode,
    )

    if args.max_train_samples and train_samples:
        train_samples = train_samples[:args.max_train_samples]
        print(f"Truncated train to {len(train_samples)} samples")
    if args.max_test_samples and test_samples:
        test_samples = test_samples[:args.max_test_samples]
        print(f"Truncated test to {len(test_samples)} samples")

    initial_prompt = load_initial_prompt(args.initial_prompt_path)
    if initial_prompt:
        print(f"Loaded initial prompt from {args.initial_prompt_path}\n")
    else:
        print("Using default task prompt as initial prompt\n")

    sage_system = SAGE(
        api_provider=args.api_provider,
        task_model=args.task_model,
        max_tokens=args.max_tokens,
        agent_model=args.agent_model,
        agent_max_turns=args.agent_max_turns,
        agent_max_budget_usd=args.agent_max_budget_usd,
        agent_effort=args.agent_effort,
        initial_prompt=initial_prompt,
    )

    config = {
        "task_name": args.task_name,
        "mode": args.mode,
        "num_iterations": args.num_iterations,
        "num_prompts": args.num_prompts,
        "test_workers": args.test_workers,
        "save_dir": args.save_path,
    }
    if args.resume_from:
        config["resume_from"] = args.resume_from

    sage_system.run(
        mode=args.mode,
        train_samples=train_samples,
        test_samples=test_samples,
        data_processor=data_processor,
        config=config,
    )


if __name__ == "__main__":
    main()
