"""
SAGE prompt templates for the multi-agent prompt engineering pipeline.
"""

from .orchestrator import ORCHESTRATOR_SYSTEM_PROMPT
from .analyzer import ANALYZER_PROMPT
from .investigator import INVESTIGATOR_PROMPT
from .generator import GENERATOR_PROMPT
from .task import (
    TASK_EVAL_TEMPLATE,
    DEFAULT_TASK_PROMPTS,
    TASK_DESCRIPTIONS,
    TASK_ANALYSIS_GUIDANCE,
)

__all__ = [
    'ORCHESTRATOR_SYSTEM_PROMPT',
    'ANALYZER_PROMPT',
    'INVESTIGATOR_PROMPT',
    'GENERATOR_PROMPT',
    'TASK_EVAL_TEMPLATE',
    'DEFAULT_TASK_PROMPTS',
    'TASK_DESCRIPTIONS',
    'TASK_ANALYSIS_GUIDANCE',
]
