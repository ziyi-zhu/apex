#!/usr/bin/env python3
"""
Entry point for APEX on the Mind2Web web navigation benchmark (~50 candidates).

Usage:
    # Offline optimization
    python -m eval.mind2web2.run_apex \
        --task_name mind2web2_small \
        --mode offline \
        --num_iterations 5 \
        --num_prompts 3 \
        --save_path ./results

    # Eval-only (evaluate a specific prompt on test set)
    python -m eval.mind2web2.run_apex \
        --task_name mind2web2 \
        --mode eval_only \
        --initial_prompt_path ./results/apex_run_.../best_prompt.txt \
        --save_path ./results
"""
import os
import json
import argparse

from .data_processor import DataProcessor, load_data
from apex import APEX


def parse_args():
    parser = argparse.ArgumentParser(description="APEX System — Mind2Web (~50 candidates)")

    # Task
    parser.add_argument("--task_name", type=str, required=True,
                        help="Task name: 'mind2web2' or 'mind2web2_small'")
    parser.add_argument("--mode", type=str, default="offline",
                        choices=["offline", "eval_only"],
                        help="Run mode")
    parser.add_argument("--initial_prompt_path", type=str, default=None,
                        help="Path to an initial prompt file (optional)")

    # Task model
    parser.add_argument("--api_provider", type=str, default="openrouter",
                        choices=["openrouter", "sambanova", "together", "openai", "commonstack"],
                        help="API provider for the task model")
    parser.add_argument("--task_model", type=str,
                        default="deepseek/deepseek-chat-v3.1",
                        help="Model for benchmark evaluation")
    parser.add_argument("--max_tokens", type=int, default=512,
                        help="Max tokens for task model responses")

    # Agent model
    parser.add_argument("--agent_model", type=str, default="sonnet",
                        help="Claude model for the agent pipeline")
    parser.add_argument("--agent_max_turns", type=int, default=200,
                        help="Max turns for the agent pipeline")
    parser.add_argument("--agent_max_budget_usd", type=float, default=50.0,
                        help="Max budget in USD per iteration for the agent pipeline")
    parser.add_argument("--agent_effort", type=str, default="high",
                        choices=["low", "medium", "high"],
                        help="Agent effort level")

    # APEX configuration
    parser.add_argument("--num_iterations", type=int, default=10,
                        help="Number of optimization iterations")
    parser.add_argument("--num_prompts", type=int, default=3,
                        help="Number of new prompts to generate per iteration")
    parser.add_argument("--test_workers", type=int, default=20,
                        help="Parallel workers for evaluation")

    # Data subset
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Limit training samples (for quick testing)")
    parser.add_argument("--max_test_samples", type=int, default=None,
                        help="Limit test samples (for quick testing)")

    # Resume
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to a previous APEX run directory to continue from")

    # Output
    parser.add_argument("--save_path", type=str, required=True,
                        help="Directory to save results")

    return parser.parse_args()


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

    print(f"\n{'=' * 60}")
    print("APEX SYSTEM — Mind2Web (~50 candidates)")
    print(f"{'=' * 60}")
    print(f"Task: {args.task_name}")
    print(f"Mode: {args.mode.upper().replace('_', ' ')}")
    print(f"Task Model: {args.task_model}")
    print(f"Agent Model: {args.agent_model}")
    print(f"{'=' * 60}\n")

    with open("./eval/mind2web2/data/sample_config.json", "r") as f:
        all_config = json.load(f)

    if args.task_name not in all_config:
        raise ValueError(f"Unknown task '{args.task_name}'. "
                         f"Available: {list(all_config.keys())}")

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

    apex_system = APEX(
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

    apex_system.run(
        mode=args.mode,
        train_samples=train_samples,
        test_samples=test_samples,
        data_processor=data_processor,
        config=config,
    )


if __name__ == "__main__":
    main()
