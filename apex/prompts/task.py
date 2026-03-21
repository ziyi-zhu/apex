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
        "Web Agent Action Prediction — given a navigation task, action history, and a list "
        "of ~200 numbered candidate page elements, select the correct element index and "
        "specify the action (CLICK, TYPE with text, or SELECT with option value). "
        "Answer format: [element_index] ACTION_TYPE [element_tag] element_text: value"
    ),
    "mind2web_small": (
        "Web Agent Action Prediction — given a navigation task, action history, and a list "
        "of ~200 numbered candidate page elements, select the correct element index and "
        "specify the action (CLICK, TYPE with text, or SELECT with option value). "
        "Answer format: [element_index] ACTION_TYPE [element_tag] element_text: value"
    ),
    "mind2web2": (
        "Web Agent Action Prediction — given a navigation task, action history, and a list "
        "of ~50 numbered candidate page elements, select the correct element index and "
        "specify the action (CLICK, TYPE with text, or SELECT with option value). "
        "Answer format: [element_index] ACTION_TYPE [element_tag] element_text: value"
    ),
    "mind2web2_small": (
        "Web Agent Action Prediction — given a navigation task, action history, and a list "
        "of ~50 numbered candidate page elements, select the correct element index and "
        "specify the action (CLICK, TYPE with text, or SELECT with option value). "
        "Answer format: [element_index] ACTION_TYPE [element_tag] element_text: value"
    ),
}

_MIND2WEB_DEFAULT_PROMPT = """\
You are a web navigation agent that selects the correct page element and action to complete a task.

Given a task description, your action history so far, and a numbered list of candidate page elements, \
you must identify which element to interact with and what action to take.

Guidelines:
- Read the task description carefully to understand the goal
- Review the action history to understand what has already been done
- Examine each candidate element's tag, text content, and attributes
- Select the element most relevant to the next required action
- Determine the correct operation: CLICK (buttons, links, checkboxes), TYPE (text inputs), \
or SELECT (dropdowns)
- For TYPE: provide the exact text to enter
- For SELECT: provide the exact option value to select
- For CLICK: no value needed
- Your answer must follow this exact format: \
[element_index] ACTION_TYPE [element_tag] element_text: value

Examples:
- [3] CLICK [button] "Submit"
- [12] TYPE [input] "Search": New York
- [7] SELECT [combobox] "Sort by": Price: Low to High"""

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

    "mind2web": _MIND2WEB_DEFAULT_PROMPT,
    "mind2web_small": _MIND2WEB_DEFAULT_PROMPT,
    "mind2web2": _MIND2WEB_DEFAULT_PROMPT,
    "mind2web2_small": _MIND2WEB_DEFAULT_PROMPT,
}
