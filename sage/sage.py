"""
SAGE — multi-agent iterative prompt optimization for benchmark tasks.

Architecture per iteration:
    1. Evaluate current prompt on train set
    2. Orchestrator coordinates subagents:
       ├── analyzer       — explores evaluation results, surfaces error-pattern hypotheses
       ├── investigator (×K) — validates each hypothesis with evidence
       └── generator (×M)    — produces improved prompt candidates
    3. Evaluate all M+1 candidates (M new + current), select best
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, ResultMessage, query

from .prompts import (
    ANALYZER_PROMPT,
    DEFAULT_TASK_PROMPTS,
    GENERATOR_PROMPT,
    INVESTIGATOR_PROMPT,
    ORCHESTRATOR_SYSTEM_PROMPT,
    TASK_ANALYSIS_GUIDANCE,
    TASK_DESCRIPTIONS,
    TASK_EVAL_TEMPLATE,
)

from llm import timed_llm_call
from utils import extract_answer, initialize_clients, count_tokens

AGENT_SCRIPTS_DIR = Path(__file__).resolve().parent / "agent_scripts"

NUM_HYPOTHESES_TO_INVESTIGATE = 5
NUM_MAX_HYPOTHESES = 8
DEFAULT_AGENT_MODEL = "sonnet"
DEFAULT_AGENT_MAX_TURNS = 200
DEFAULT_AGENT_MAX_BUDGET_USD = 50.0
DEFAULT_AGENT_EFFORT: Literal["low", "medium", "high"] = "high"


class SAGE:
    """
    Multi-agent iterative prompt optimization system.

    For each iteration:
        1. Evaluate current prompt on training data
        2. Run agent pipeline (analyzer -> investigator -> generator) to propose M new prompts
        3. Evaluate M+1 candidates on training data, select best
    After all iterations, evaluate the best prompt on the test set.
    """

    def __init__(
        self,
        api_provider: str,
        task_model: str,
        max_tokens: int = 4096,
        agent_model: str = DEFAULT_AGENT_MODEL,
        agent_max_turns: int = DEFAULT_AGENT_MAX_TURNS,
        agent_max_budget_usd: float = DEFAULT_AGENT_MAX_BUDGET_USD,
        agent_effort: Literal["low", "medium", "high"] = DEFAULT_AGENT_EFFORT,
        initial_prompt: Optional[str] = None,
    ):
        self.task_client, _, _ = initialize_clients(api_provider)
        self.api_provider = api_provider
        self.task_model = task_model
        self.max_tokens = max_tokens

        self.agent_model = agent_model
        self.agent_max_turns = agent_max_turns
        self.agent_max_budget_usd = agent_max_budget_usd
        self.agent_effort = agent_effort

        self.initial_prompt = initial_prompt
        self.current_prompt = initial_prompt
        self.best_prompt = initial_prompt
        self.best_accuracy = 0.0

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        mode: str,
        train_samples: Optional[List[Dict[str, Any]]] = None,
        test_samples: Optional[List[Dict[str, Any]]] = None,
        data_processor=None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if mode not in ("offline", "eval_only"):
            raise ValueError(f"SAGE supports 'offline' and 'eval_only' modes, got '{mode}'")

        config = config or {}
        task_name = config.get("task_name", "default")
        save_dir = config.get("save_dir", "./results")
        num_iterations = config.get("num_iterations", 5)
        num_prompts = config.get("num_prompts", 3)
        test_workers = config.get("test_workers", 20)
        resume_from = config.get("resume_from")

        # Resolve initial prompt
        if self.current_prompt is None:
            self.current_prompt = DEFAULT_TASK_PROMPTS.get(task_name, "")
        self.best_prompt = self.current_prompt

        # Setup run directory — reuse previous dir when resuming
        if resume_from:
            save_path = resume_from
            self._load_resume_state(save_path)
            print(f"\nResuming from {save_path}")
            print(f"  Loaded best accuracy: {self.best_accuracy:.3f}")
            print(f"  Loaded prompt tokens: {count_tokens(self.current_prompt)}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_folder = f"sage_run_{timestamp}_{task_name}_{mode}"
            save_path = os.path.join(save_dir, run_folder)

        os.makedirs(save_path, exist_ok=True)
        log_dir = os.path.join(save_path, "detailed_llm_logs")
        os.makedirs(log_dir, exist_ok=True)

        # Save run configuration
        run_config = {
            "task_name": task_name,
            "mode": mode,
            "task_model": self.task_model,
            "agent_model": self.agent_model,
            "api_provider": self.api_provider,
            "num_iterations": num_iterations,
            "num_prompts": num_prompts,
            "config": config,
        }
        if resume_from:
            run_config["resumed_from"] = resume_from
        with open(os.path.join(save_path, "run_config.json"), "w") as f:
            json.dump(run_config, f, indent=2)

        print(f"\n{'=' * 60}")
        print(f"SAGE SYSTEM — {mode.upper().replace('_', ' ')} MODE")
        print(f"{'=' * 60}")
        print(f"Task: {task_name}")
        print(f"Task model: {self.task_model}")
        print(f"Agent model: {self.agent_model}")
        if mode == "offline":
            print(f"Train samples: {len(train_samples)}")
            print(f"Iterations: {num_iterations}")
            print(f"Prompts per iteration: {num_prompts}")
            if resume_from:
                print(f"Resuming from: {resume_from}")
            if test_samples:
                print(f"Test samples: {len(test_samples)}")
        else:
            print(f"Test samples: {len(test_samples)}")
        print(f"{'=' * 60}\n")

        results = {}

        if mode == "offline":
            if train_samples is None:
                raise ValueError("Offline mode requires train_samples")

            results = self._offline_run(
                train_samples=train_samples,
                test_samples=test_samples,
                data_processor=data_processor,
                config=config,
                save_path=save_path,
                log_dir=log_dir,
            )

        elif mode == "eval_only":
            if test_samples is None:
                raise ValueError("eval_only mode requires test_samples")

            print(f"\n{'=' * 60}")
            print("RUNNING TEST")
            print(f"{'=' * 60}\n")

            test_results = self._evaluate_prompt(
                prompt=self.current_prompt,
                samples=test_samples,
                data_processor=data_processor,
                log_dir=log_dir,
                max_workers=test_workers,
                prefix="test",
            )
            results["test_results"] = test_results
            print(f"Test Accuracy: {test_results['accuracy']:.3f}\n")

        # Save consolidated results
        with open(os.path.join(save_path, "final_results.json"), "w") as f:
            json.dump(results, f, indent=2, default=str)

        # Print summary
        print(f"\n{'=' * 60}")
        print("RUN COMPLETE")
        print(f"{'=' * 60}")
        if mode == "offline":
            print(f"Best Train Accuracy: {self.best_accuracy:.3f}")
            if "initial_test_results" in results:
                print(f"Initial Test Accuracy: {results['initial_test_results']['accuracy']:.3f}")
            if "final_test_results" in results:
                print(f"Final Test Accuracy: {results['final_test_results']['accuracy']:.3f}")
        else:
            print(f"Test Accuracy: {results['test_results']['accuracy']:.3f}")
        print(f"Results saved to: {save_path}")
        print(f"{'=' * 60}\n")

        return results

    # ------------------------------------------------------------------
    # Resume from previous run
    # ------------------------------------------------------------------

    def _read_winning_prompt_from_iteration_dir(self, iter_dir: str, best_candidate_index: int) -> str:
        cand_dir = os.path.join(iter_dir, "candidate_prompts")
        if best_candidate_index == 0:
            path = os.path.join(cand_dir, "candidate_0_current.txt")
        else:
            path = os.path.join(cand_dir, f"candidate_{best_candidate_index}.txt")
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()

    def _reconstruct_iterations_from_disk(self, save_path: str) -> List[Dict[str, Any]]:
        """Rebuild iteration list from iterations/iteration_*/iteration_results.json (no train_results.json)."""
        iterations_dir = os.path.join(save_path, "iterations")
        if not os.path.isdir(iterations_dir):
            raise FileNotFoundError(f"Cannot resume: {iterations_dir} not found")

        results: List[Dict[str, Any]] = []
        n = 1
        while True:
            iter_dir = os.path.join(iterations_dir, f"iteration_{n}")
            ir_path = os.path.join(iter_dir, "iteration_results.json")
            if not os.path.exists(ir_path):
                break
            with open(ir_path, "r", encoding="utf-8") as f:
                results.append(json.load(f))
            n += 1

        if not results:
            raise FileNotFoundError(
                f"Cannot resume: no train_results.json and no completed iterations under {iterations_dir}"
            )
        return results

    def _load_resume_state(self, save_path: str) -> int:
        """Load state from a previous run directory. Returns the number of completed iterations."""
        train_results_path = os.path.join(save_path, "train_results.json")

        if os.path.exists(train_results_path):
            with open(train_results_path, "r", encoding="utf-8") as f:
                train_results = json.load(f)
            self.best_accuracy = train_results.get("best_accuracy", 0.0)
            self._resumed_iterations = train_results.get("iterations", [])
        else:
            self._resumed_iterations = self._reconstruct_iterations_from_disk(save_path)
            self.best_accuracy = 0.0
            if self._resumed_iterations:
                self.best_accuracy = float(
                    self._resumed_iterations[-1].get("best_overall_accuracy", 0.0)
                )

        best_prompt_path = os.path.join(save_path, "best_prompt.txt")
        if os.path.exists(best_prompt_path):
            with open(best_prompt_path, "r", encoding="utf-8") as f:
                self.best_prompt = f.read().strip()
                self.current_prompt = self.best_prompt
        elif self._resumed_iterations:
            last = self._resumed_iterations[-1]
            iter_num = last["iteration"]
            best_idx = last["best_candidate_index"]
            iter_dir = os.path.join(save_path, "iterations", f"iteration_{iter_num}")
            win = self._read_winning_prompt_from_iteration_dir(iter_dir, best_idx)
            self.best_prompt = win
            self.current_prompt = win

        return len(self._resumed_iterations)

    def _save_offline_checkpoint(self, save_path: str, iteration_results: List[Dict[str, Any]]) -> None:
        """Persist train_results.json and best_prompt.txt so runs can resume after each iteration."""
        best_prompt_path = os.path.join(save_path, "best_prompt.txt")
        with open(best_prompt_path, "w", encoding="utf-8") as f:
            f.write(self.best_prompt)

        train_results_path = os.path.join(save_path, "train_results.json")
        with open(train_results_path, "w", encoding="utf-8") as f:
            json.dump(
                {"best_accuracy": self.best_accuracy, "iterations": iteration_results},
                f,
                indent=2,
            )

    # ------------------------------------------------------------------
    # Offline iterative improvement
    # ------------------------------------------------------------------

    def _offline_run(
        self,
        train_samples: List[Dict[str, Any]],
        test_samples: Optional[List[Dict[str, Any]]],
        data_processor,
        config: Dict[str, Any],
        save_path: str,
        log_dir: str,
    ) -> Dict[str, Any]:
        num_iterations = config.get("num_iterations", 5)
        num_prompts = config.get("num_prompts", 3)
        test_workers = config.get("test_workers", 20)
        task_name = config.get("task_name", "default")
        resume_from = config.get("resume_from")
        results = {}

        # Determine start iteration when resuming
        start_iteration = 1
        iteration_results = []

        if resume_from and hasattr(self, "_resumed_iterations"):
            start_iteration = len(self._resumed_iterations) + 1
            iteration_results = list(self._resumed_iterations)
            print(f"\nResuming: {len(self._resumed_iterations)} iterations already done, "
                  f"starting from iteration {start_iteration}")

        # --- Initial test (skip when resuming — already done) ---
        if not resume_from and test_samples:
            print(f"\n{'=' * 60}")
            print("INITIAL TEST (before optimization)")
            print(f"{'=' * 60}\n")
            initial_test = self._evaluate_prompt(
                self.current_prompt, test_samples, data_processor,
                log_dir, test_workers, prefix="initial",
            )
            results["initial_test_results"] = initial_test
            print(f"Initial Test Accuracy: {initial_test['accuracy']:.3f}\n")
        elif resume_from:
            initial_results_path = os.path.join(save_path, "final_results.json")
            if os.path.exists(initial_results_path):
                with open(initial_results_path, "r") as f:
                    prev_results = json.load(f)
                if "initial_test_results" in prev_results:
                    results["initial_test_results"] = {
                        k: v for k, v in prev_results["initial_test_results"].items()
                        if k != "detailed_results"
                    }

        # --- Iterations ---
        iterations_dir = os.path.join(save_path, "iterations")
        os.makedirs(iterations_dir, exist_ok=True)

        for iteration in range(start_iteration, num_iterations + 1):
            print(f"\n{'=' * 60}")
            print(f"ITERATION {iteration}/{num_iterations}")
            print(f"{'=' * 60}")

            iter_dir = os.path.join(iterations_dir, f"iteration_{iteration}")
            os.makedirs(iter_dir, exist_ok=True)

            # Step 1: Evaluate current prompt on train
            print(f"\n--- Evaluating current prompt on train set ---")
            train_eval = self._evaluate_prompt(
                self.current_prompt, train_samples, data_processor,
                log_dir, test_workers, prefix=f"iter{iteration}_train",
            )
            print(f"Current prompt train accuracy: {train_eval['accuracy']:.3f}")

            # Write dataset for agents
            dataset_dir = os.path.join(iter_dir, "dataset")
            self._write_agent_dataset(
                train_eval, self.current_prompt, dataset_dir,
            )

            # Save current prompt
            prompt_file = os.path.join(iter_dir, "current_prompt.txt")
            with open(prompt_file, "w") as f:
                f.write(self.current_prompt)

            # Step 2: Run agent pipeline
            print(f"\n--- Running agent pipeline (generating {num_prompts} candidates) ---")
            new_prompts = asyncio.run(
                self._run_agent_pipeline(
                    current_prompt=self.current_prompt,
                    train_eval=train_eval,
                    iteration=iteration,
                    iter_dir=iter_dir,
                    config=config,
                )
            )
            print(f"Agent pipeline produced {len(new_prompts)} new prompt candidates")

            # Save candidates
            candidates_dir = os.path.join(iter_dir, "candidate_prompts")
            os.makedirs(candidates_dir, exist_ok=True)
            with open(os.path.join(candidates_dir, "candidate_0_current.txt"), "w") as f:
                f.write(self.current_prompt)
            for i, p in enumerate(new_prompts):
                with open(os.path.join(candidates_dir, f"candidate_{i + 1}.txt"), "w") as f:
                    f.write(p)

            # Step 3: Evaluate all candidates on train
            candidates = [self.current_prompt] + new_prompts
            print(f"\n--- Evaluating {len(candidates)} candidates on train set ---")
            candidate_results = []
            for ci, candidate in enumerate(candidates):
                label = "current" if ci == 0 else f"new_{ci}"
                print(f"  Evaluating candidate {ci} ({label})...")
                c_eval = self._evaluate_prompt(
                    candidate, train_samples, data_processor,
                    log_dir, test_workers,
                    prefix=f"iter{iteration}_cand{ci}",
                )
                candidate_results.append({
                    "candidate_index": ci,
                    "label": label,
                    "accuracy": c_eval["accuracy"],
                    "correct": c_eval["correct"],
                    "total": c_eval["total"],
                })
                print(f"    Accuracy: {c_eval['accuracy']:.3f}")

            # Step 4: Select best
            best_idx = max(range(len(candidate_results)), key=lambda i: candidate_results[i]["accuracy"])
            best_acc = candidate_results[best_idx]["accuracy"]
            self.current_prompt = candidates[best_idx]

            if best_acc > self.best_accuracy:
                self.best_accuracy = best_acc
                self.best_prompt = self.current_prompt

            iter_result = {
                "iteration": iteration,
                "train_accuracy_before": train_eval["accuracy"],
                "candidate_results": candidate_results,
                "best_candidate_index": best_idx,
                "best_candidate_accuracy": best_acc,
                "best_overall_accuracy": self.best_accuracy,
                "prompt_tokens": count_tokens(self.current_prompt),
            }
            iteration_results.append(iter_result)

            # Save iteration results
            with open(os.path.join(iter_dir, "iteration_results.json"), "w") as f:
                json.dump(iter_result, f, indent=2)

            print(f"\nIteration {iteration} result:")
            print(f"  Best candidate: {best_idx} ({candidate_results[best_idx]['label']})")
            print(f"  Best accuracy this iteration: {best_acc:.3f}")
            print(f"  Best accuracy overall: {self.best_accuracy:.3f}")

            self._save_offline_checkpoint(save_path, iteration_results)

        results["iteration_results"] = iteration_results

        # --- Final test ---
        if test_samples:
            print(f"\n{'=' * 60}")
            print("FINAL TEST (with best prompt)")
            print(f"{'=' * 60}\n")
            final_test = self._evaluate_prompt(
                self.best_prompt, test_samples, data_processor,
                log_dir, test_workers, prefix="final",
            )
            results["final_test_results"] = final_test
            print(f"Final Test Accuracy: {final_test['accuracy']:.3f}\n")

        return results

    # ------------------------------------------------------------------
    # Prompt evaluation
    # ------------------------------------------------------------------

    def _evaluate_single_sample(self, args_tuple, data_processor):
        i, sample, prompt, max_tokens, log_dir = args_tuple
        try:
            full_prompt = TASK_EVAL_TEMPLATE.format(
                system_prompt=prompt,
                question=sample["question"],
                context=sample.get("context", ""),
            )
            response, call_info = timed_llm_call(
                self.task_client,
                self.api_provider,
                self.task_model,
                full_prompt,
                role="sage_eval",
                call_id=f"sage_eval_{i}",
                max_tokens=max_tokens,
                log_dir=log_dir,
            )
            predicted = extract_answer(response)
            is_correct = data_processor.answer_is_correct(predicted, sample["target"])
            return {
                "index": i,
                "question": sample["question"],
                "context": sample.get("context", ""),
                "target": sample["target"],
                "predicted": predicted,
                "is_correct": is_correct,
                "response": response,
                "success": True,
            }, None
        except Exception as e:
            return None, f"Error evaluating sample {i}: {type(e).__name__}: {e}"

    def _evaluate_prompt(
        self,
        prompt: str,
        samples: List[Dict[str, Any]],
        data_processor,
        log_dir: str,
        max_workers: int = 20,
        prefix: str = "eval",
    ) -> Dict[str, Any]:
        print(f"  Evaluating {len(samples)} samples ({max_workers} workers)...")

        args_list = [
            (i, sample, prompt, self.max_tokens, log_dir)
            for i, sample in enumerate(samples)
        ]

        all_results: List[Dict] = []
        answers = []
        targets = []

        def wrapper(args):
            return self._evaluate_single_sample(args, data_processor)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(wrapper, args): args for args in args_list}
            for done_count, future in enumerate(as_completed(futures), 1):
                result, error = future.result()
                if error:
                    print(f"  {error}")
                    continue
                if result and result["success"]:
                    all_results.append(result)
                    answers.append(result["predicted"])
                    targets.append(result["target"])
                if done_count % 50 == 0:
                    correct_so_far = sum(1 for r in all_results if r["is_correct"])
                    total_so_far = len(all_results)
                    acc = correct_so_far / total_so_far if total_so_far else 0
                    print(f"  Progress: {done_count}/{len(args_list)}, accuracy so far: {acc:.3f}")

        correct = sum(1 for r in all_results if r["is_correct"])
        total = len(all_results)
        if answers and targets:
            accuracy = data_processor.evaluate_accuracy(answers, targets)
        else:
            accuracy = 0.0

        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "detailed_results": all_results,
        }

    # ------------------------------------------------------------------
    # Agent dataset writing
    # ------------------------------------------------------------------

    def _write_agent_dataset(
        self,
        eval_results: Dict[str, Any],
        prompt: str,
        dataset_dir: str,
    ) -> None:
        os.makedirs(dataset_dir, exist_ok=True)

        detailed = eval_results.get("detailed_results", [])
        detailed_sorted = sorted(detailed, key=lambda r: r["index"])

        with open(os.path.join(dataset_dir, "results.jsonl"), "w") as f:
            for r in detailed_sorted:
                row = {
                    "index": r["index"],
                    "question": r["question"],
                    "context": r["context"],
                    "target": r["target"],
                    "predicted": r["predicted"],
                    "is_correct": r["is_correct"],
                    "response": r["response"],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        errors = [r for r in detailed_sorted if not r["is_correct"]]
        with open(os.path.join(dataset_dir, "errors.jsonl"), "w") as f:
            for r in errors:
                row = {
                    "index": r["index"],
                    "question": r["question"],
                    "context": r["context"],
                    "target": r["target"],
                    "predicted": r["predicted"],
                    "is_correct": False,
                    "response": r["response"],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "total": eval_results["total"],
            "correct": eval_results["correct"],
            "incorrect": eval_results["total"] - eval_results["correct"],
            "accuracy": eval_results["accuracy"],
        }
        with open(os.path.join(dataset_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        with open(os.path.join(dataset_dir, "current_prompt.txt"), "w") as f:
            f.write(prompt)

    # ------------------------------------------------------------------
    # Agent pipeline
    # ------------------------------------------------------------------

    def _get_scripts_help(self, scripts_dir: Path) -> str:
        parts: list[str] = []
        for script in sorted(scripts_dir.glob("*.py")):
            try:
                result = subprocess.run(
                    [sys.executable, str(script), "--help"],
                    capture_output=True, text=True, timeout=10,
                )
                help_text = (result.stdout or result.stderr).strip()
                parts.append(f"### {script.name}\n```\n{help_text}\n```")
            except Exception:
                parts.append(f"### {script.name}\n(help unavailable)")
        return "\n\n".join(parts)

    def _build_agent_definitions(
        self,
        dataset_dir: Path,
        scripts_dir: Path,
        scripts_help: str,
        prompt_file: Path,
        task_description: str,
        task_analysis_guidance: str,
    ) -> dict[str, AgentDefinition]:
        shared_fmt = dict(
            task_description=task_description,
            task_analysis_guidance=task_analysis_guidance,
            dataset_dir=str(dataset_dir),
            scripts_dir=str(scripts_dir),
            scripts_help=scripts_help,
            prompt_file=str(prompt_file),
        )
        return {
            "analyzer": AgentDefinition(
                description=(
                    "Explores evaluation results and proposes error-pattern hypotheses. "
                    "Use ONCE at the start of the pipeline (Step 1)."
                ),
                prompt=ANALYZER_PROMPT.format(
                    num_max_hypotheses=NUM_MAX_HYPOTHESES,
                    **shared_fmt,
                ),
                tools=["Bash", "Read", "Grep", "Glob", "Write"],
            ),
            "investigator": AgentDefinition(
                description=(
                    "Deep-dives into a specific error pattern with quantitative and "
                    "qualitative analysis. Invoke once per hypothesis in Step 3, "
                    "all instances in parallel."
                ),
                prompt=INVESTIGATOR_PROMPT.format(**shared_fmt),
                tools=["Bash", "Read", "Grep", "Glob", "Write"],
            ),
            "generator": AgentDefinition(
                description=(
                    "Generates a complete updated system prompt for a specific "
                    "improvement direction. Invoke once per selected direction in "
                    "Step 5, all instances in parallel."
                ),
                prompt=GENERATOR_PROMPT.format(
                    task_description=task_description,
                    prompt_file=str(prompt_file),
                ),
                tools=["Read", "Write", "Grep", "Glob"],
            ),
        }

    async def _run_agent_pipeline(
        self,
        current_prompt: str,
        train_eval: Dict[str, Any],
        iteration: int,
        iter_dir: str,
        config: Dict[str, Any],
    ) -> List[str]:
        num_prompts = config.get("num_prompts", 3)
        task_name = config.get("task_name", "default")
        task_description = TASK_DESCRIPTIONS.get(task_name, task_name)
        task_analysis_guidance = TASK_ANALYSIS_GUIDANCE.get(task_name, "")
        iter_path = Path(iter_dir)

        # Prepare directories
        dataset_dir = (iter_path / "dataset").resolve()
        scripts_dir = (iter_path / "scripts").resolve()
        agent_outputs_dir = (iter_path / "agent_outputs").resolve()
        for subdir in ["analyzer", "investigators", "generators"]:
            (agent_outputs_dir / subdir).mkdir(parents=True, exist_ok=True)

        # Copy helper scripts
        if AGENT_SCRIPTS_DIR.is_dir():
            shutil.copytree(AGENT_SCRIPTS_DIR, scripts_dir, dirs_exist_ok=True)

        scripts_help = self._get_scripts_help(scripts_dir)

        # Write current prompt for agents
        prompt_file = (iter_path / "current_prompt.txt").resolve()
        prompt_file.write_text(current_prompt)

        # Build agents
        agents = self._build_agent_definitions(
            dataset_dir=dataset_dir,
            scripts_dir=scripts_dir,
            scripts_help=scripts_help,
            prompt_file=prompt_file,
            task_description=task_description,
            task_analysis_guidance=task_analysis_guidance,
        )

        system_prompt = ORCHESTRATOR_SYSTEM_PROMPT.format(
            num_prompts=num_prompts,
            num_hypotheses_to_investigate=NUM_HYPOTHESES_TO_INVESTIGATE,
            num_max_hypotheses=NUM_MAX_HYPOTHESES,
            task_description=task_description,
            dataset_dir=str(dataset_dir),
            scripts_dir=str(scripts_dir),
            prompt_file=str(prompt_file),
            agent_outputs_dir=str(agent_outputs_dir),
            current_accuracy=train_eval["accuracy"],
            num_correct=train_eval["correct"],
            num_total=train_eval["total"],
        )

        user_prompt = (
            f"The current system prompt is at `{prompt_file}`. "
            f"There are {train_eval['total']} evaluation samples in the dataset "
            f"({train_eval['correct']} correct, "
            f"{train_eval['total'] - train_eval['correct']} incorrect, "
            f"accuracy {train_eval['accuracy']:.1%}). "
            f"Analyze the errors and propose exactly {num_prompts} prompt improvements "
            f"by following your pipeline. Begin with Step 1: invoke the analyzer."
        )

        # Save prompts for debugging
        prompts_save_dir = iter_path / "saved_prompts"
        prompts_save_dir.mkdir(exist_ok=True)
        (prompts_save_dir / "orchestrator.md").write_text(system_prompt)
        (prompts_save_dir / "user.md").write_text(user_prompt)
        for name, defn in agents.items():
            (prompts_save_dir / f"{name}.md").write_text(defn.prompt)

        options = ClaudeAgentOptions(
            system_prompt=system_prompt,
            model=self.agent_model,
            max_turns=self.agent_max_turns,
            max_budget_usd=self.agent_max_budget_usd,
            effort=self.agent_effort,
            permission_mode="bypassPermissions",
            allowed_tools=["Agent", "Read", "Grep", "Glob"],
            agents=agents,
            cwd=str(iter_path),
        )

        async def prompt_stream():
            yield {"type": "user", "message": {"role": "user", "content": user_prompt}}

        log_file = iter_path / "agent_logs.jsonl"
        result_message: ResultMessage | None = None

        with open(log_file, "w") as log_fh:
            async for message in query(prompt=prompt_stream(), options=options):
                _log_message(message, log_fh)
                _print_message(message)
                if isinstance(message, ResultMessage) and result_message is None:
                    result_message = message

        if result_message is None or result_message.is_error:
            print(f"Agent pipeline failed: {result_message}")
            return []

        # Save agent metadata
        metadata = {
            "iteration": iteration,
            "total_cost_usd": result_message.total_cost_usd,
            "duration_ms": result_message.duration_ms,
            "num_turns": result_message.num_turns,
        }
        (iter_path / "agent_metadata.json").write_text(
            json.dumps(metadata, indent=2, default=str)
        )

        # Parse generator outputs
        return self._parse_generator_outputs(agent_outputs_dir / "generators")

    # ------------------------------------------------------------------
    # Output parsing
    # ------------------------------------------------------------------

    def _parse_generator_outputs(self, generators_dir: Path) -> List[str]:
        if not generators_dir.exists():
            print(f"Generators directory not found: {generators_dir}")
            return []

        prompts: List[str] = []
        for path in sorted(p for p in generators_dir.iterdir() if p.is_dir()):
            prompt_file = path / "prompt.txt"
            if not prompt_file.exists():
                prompt_file = path / "prompt.md"
            if prompt_file.exists():
                text = prompt_file.read_text().strip()
                if text:
                    prompts.append(text)
                    name_file = path / "name.txt"
                    name = name_file.read_text().strip() if name_file.exists() else path.name
                    print(f"  Parsed prompt from generator {path.name}: {name}")
                else:
                    print(f"  Empty prompt in {path.name}, skipping")
            else:
                print(f"  No prompt file in {path.name}, skipping")
        return prompts


# ---------------------------------------------------------------------------
# Agent message logging helpers
# ---------------------------------------------------------------------------


def _log_message(message, log_fh) -> None:
    try:
        data = {"type": type(message).__name__, "timestamp": datetime.now().isoformat()}
        if hasattr(message, "content"):
            data["content"] = str(message.content)[:2000]
        if hasattr(message, "agent_name"):
            data["agent_name"] = message.agent_name
        log_fh.write(json.dumps(data, default=str) + "\n")
        log_fh.flush()
    except Exception:
        pass


def _print_message(message) -> None:
    try:
        agent = getattr(message, "agent_name", None)
        prefix = f"[{agent}] " if agent else "[orchestrator] "
        msg_type = type(message).__name__

        if msg_type == "ResultMessage":
            cost = getattr(message, "total_cost_usd", "?")
            turns = getattr(message, "num_turns", "?")
            print(f"{prefix}Pipeline complete (cost=${cost}, turns={turns})")
        elif hasattr(message, "content"):
            content = str(message.content)
            if len(content) > 200:
                content = content[:200] + "..."
            print(f"{prefix}{msg_type}: {content}")
    except Exception:
        pass
