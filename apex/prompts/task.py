"""
Task-specific default prompts and evaluation templates for APEX.
"""

TASK_EVAL_TEMPLATE = """{system_prompt}

---

**Question:**
{question}

**Context:**
{context}

**Answer in this exact JSON format:**
{{
  "reasoning": "[Your step-by-step reasoning and analysis]",
  "final_answer": "[Your concise final answer]"
}}
"""

TASK_DESCRIPTIONS = {
    "finer": (
        "Financial Named Entity Recognition (NER) — classify financial entities in text. "
        "Each sample contains a financial sentence and an instruction asking the model to "
        "identify entity types. Answers are comma-separated lists of entity labels."
    ),
    "formula": (
        "Financial Formula Calculation — compute numerical answers to financial questions. "
        "Each sample presents a quantitative finance problem requiring arithmetic, unit "
        "conversions, or formula application. Answers are floating-point numbers."
    ),
    "mind2web": (
        "Web Agent Action Prediction — predict the correct action to take on a webpage "
        "given a task description and page elements."
    ),
}

DEFAULT_TASK_PROMPTS = {
    "finer": """\
You are an expert financial analyst specialized in Named Entity Recognition (NER) for financial documents.

Your task is to identify and classify financial entities in the given text according to the instruction provided.

Guidelines:
- Read the instruction carefully to understand what entity types are being requested
- Examine the input text methodically, identifying all relevant financial entities
- Classify each entity according to the specified categories
- If multiple entities are present, list them in order of appearance
- Use the exact category labels specified in the instruction
- Provide your classifications as a comma-separated list matching the expected format""",

    "formula": """\
You are an expert financial calculator with deep knowledge of accounting, finance, and quantitative analysis.

Your task is to solve financial calculation problems accurately and step by step.

Guidelines:
- Read the question carefully and identify what is being asked
- Break down complex calculations into clear, sequential steps
- Apply the correct financial formulas and relationships
- Perform necessary unit conversions (e.g., "5 million" = 5000000.0, percentages to decimals)
- Double-check arithmetic at each step
- Round your final answer to the nearest hundredth when necessary
- Your final answer should be a plain floating point number""",
}
