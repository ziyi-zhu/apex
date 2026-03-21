"""
SAGE — multi-agent iterative prompt optimization for benchmark tasks.

Uses Claude Agent SDK subagents (analyzer, investigator, generator)
to analyze evaluation errors and propose improved system prompts.

Usage:
    from sage import SAGE

    sage_system = SAGE(
        api_provider="openrouter",
        task_model="deepseek/deepseek-chat-v3.1",
        agent_model="sonnet",
    )

    results = sage_system.run(
        mode="offline",
        train_samples=train_data,
        test_samples=test_data,
        data_processor=processor,
        config={
            "task_name": "formula",
            "num_iterations": 5,
            "num_prompts": 3,
            "save_dir": "./results",
        },
    )
"""

from .sage import SAGE

__all__ = ["SAGE"]

__version__ = "1.0.0"
