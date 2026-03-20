"""
APEX (Agentic Prompt EXploration) System

Multi-agent iterative prompt optimization for benchmark tasks.
Uses Claude Agent SDK subagents (analyzer, investigator, generator)
to analyze evaluation errors and propose improved system prompts.

Usage:
    from apex import APEX

    apex_system = APEX(
        api_provider="openrouter",
        task_model="deepseek/deepseek-chat-v3.1",
        agent_model="sonnet",
    )

    results = apex_system.run(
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

from .apex import APEX

__all__ = ["APEX"]

__version__ = "1.0.0"
