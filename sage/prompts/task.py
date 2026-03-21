"""
Task-specific default prompts, evaluation templates, and analysis guidance for SAGE.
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

# ---------------------------------------------------------------------------
# Task descriptions — rich context for analyzer / investigator / generator agents
# ---------------------------------------------------------------------------

TASK_DESCRIPTIONS = {
    "finer": (
        "Financial Named Entity Recognition (XBRL Tagging)\n\n"
        "Classify financial entities in SEC filing text by selecting the correct US GAAP XBRL "
        "taxonomy tag from a provided candidate list.\n\n"
        "**Input format:** Each sample contains:\n"
        "  - A list of ~130 candidate US GAAP XBRL tag names\n"
        "  - N independent sub-questions (typically 2-6), each asking: 'What is the best tag "
        "for entity \"<value>\" in sentence: \"<sentence>\"?'\n"
        "  - The sentence is an excerpt from an SEC 10-K or 10-Q filing\n\n"
        "**Output format:** N comma-separated XBRL tag names, one per sub-question, in order. "
        "Example: 'LineOfCreditFacilityMaximumBorrowingCapacity,LettersOfCreditOutstandingAmount,"
        "DebtInstrumentInterestRateStatedPercentage'\n\n"
        "**Key challenge:** Many XBRL tags belong to 'families' of closely related tags that "
        "differ in specificity or context (e.g., the LineOfCredit* family has 6+ tags for "
        "drawn amount, maximum capacity, remaining capacity, commitment fee, etc.). The primary "
        "difficulty is disambiguating within these families using context clues in the sentence "
        "(e.g., 'maximum borrowing capacity' vs 'outstanding borrowings' vs 'available under "
        "the facility'). Errors are rarely about identifying the wrong domain — they are almost "
        "always about picking the wrong tag within the correct tag family.\n\n"
        "**Correctness:** Each sub-question answer must exactly match the expected tag string "
        "(case-sensitive). A sample is marked incorrect if ANY sub-question is wrong."
    ),
    "formula": (
        "Financial Formula Calculation\n\n"
        "Solve quantitative finance problems that require arithmetic, formula application, "
        "unit conversions, or multi-step calculations.\n\n"
        "**Input format:** A financial question (e.g., 'What is the current ratio given "
        "current assets of $60,000 and current liabilities of $30,000?'), optionally with "
        "additional context (tables, financial data).\n\n"
        "**Output format:** A single floating-point number rounded to the nearest hundredth. "
        "Example: '2.0', '0.05', '640000000000.0'\n\n"
        "**Key challenges:**\n"
        "  - **Output scale conventions:** The benchmark has specific conventions for whether a "
        "metric should be expressed as a decimal or a percentage. For instance, WACC of 5% "
        "should be output as 0.05 (decimal), while ROE of 10% should be output as 10.0 "
        "(percentage). Confusing these conventions is historically the single largest error "
        "category (~30-40% of all errors).\n"
        "  - **Unit conversion:** Values stated in millions or billions must be converted to "
        "base units in the final answer (e.g., '3 billion' = 3000000000.0).\n"
        "  - **Intermediate precision:** Rounding intermediate values too early causes cascading "
        "errors. Full precision must be carried until the final answer.\n"
        "  - **Formula conventions:** Some formulas have multiple conventions (e.g., ordinary "
        "annuity vs annuity-due, discrete vs continuous compounding).\n\n"
        "**Correctness:** The predicted number must exactly match the target after both are "
        "parsed as floats (with commas stripped)."
    ),
    "mind2web": (
        "Web Agent Action Prediction\n\n"
        "Given a navigation task, action history, and a list of ~200 numbered candidate page "
        "elements, select the correct element index and specify the action.\n\n"
        "**Output format:** [element_index] ACTION_TYPE [element_tag] element_text: value\n"
        "Actions: CLICK (buttons, links), TYPE (text inputs — provide text), "
        "SELECT (dropdowns — provide option value)."
    ),
    "mind2web_small": (
        "Web Agent Action Prediction\n\n"
        "Given a navigation task, action history, and a list of ~200 numbered candidate page "
        "elements, select the correct element index and specify the action.\n\n"
        "**Output format:** [element_index] ACTION_TYPE [element_tag] element_text: value\n"
        "Actions: CLICK (buttons, links), TYPE (text inputs — provide text), "
        "SELECT (dropdowns — provide option value)."
    ),
    "mind2web2": (
        "Web Agent Action Prediction\n\n"
        "Given a navigation task, action history, and a list of ~50 numbered candidate page "
        "elements, select the correct element index and specify the action.\n\n"
        "**Output format:** [element_index] ACTION_TYPE [element_tag] element_text: value\n"
        "Actions: CLICK (buttons, links), TYPE (text inputs — provide text), "
        "SELECT (dropdowns — provide option value)."
    ),
    "mind2web2_small": (
        "Web Agent Action Prediction\n\n"
        "Given a navigation task, action history, and a list of ~50 numbered candidate page "
        "elements, select the correct element index and specify the action.\n\n"
        "**Output format:** [element_index] ACTION_TYPE [element_tag] element_text: value\n"
        "Actions: CLICK (buttons, links), TYPE (text inputs — provide text), "
        "SELECT (dropdowns — provide option value)."
    ),
}

# ---------------------------------------------------------------------------
# Task-specific analysis guidance — injected into analyzer & investigator prompts
# ---------------------------------------------------------------------------

TASK_ANALYSIS_GUIDANCE = {
    "finer": """\
## Task-Specific Analysis Guidance (FiNER / XBRL Tagging)

This is an XBRL taxonomy disambiguation task. Almost all errors involve choosing the wrong \
tag within a family of related tags, not identifying the wrong domain entirely.

**High-value analysis patterns:**
- **Confusion matrix analysis:** Run `error_analysis.py --confusion` to get the top confused \
tag pairs. These pairs reveal which tag families the model struggles with most. A single tag \
family (e.g., LineOfCredit*) can account for 50-80+ errors.
- **Per-tag accuracy:** For each confused tag, compute how often the model gets it right vs \
wrong. A tag with 0% accuracy means the model NEVER predicts it correctly — the prompt likely \
lacks disambiguation rules for that tag family.
- **Sentence context patterns:** Read the model's reasoning traces for wrong predictions. \
Often the model identifies the right domain but lacks a decision rule for choosing between \
two similar tags (e.g., `PaymentsToAcquireBusinessesGross` vs `NetOfCashAcquired`).
- **Accounting standard versioning:** Some tag confusions arise from ASC 840 vs ASC 842 \
(old vs new lease accounting). Check if the model uses post-2018 tags for pre-2018 filings.

**What makes an effective FiNER prompt fix:**
- Definition blocks that list each tag in a family with its precise meaning and trigger phrases \
from the sentence (e.g., "when the sentence says 'outstanding borrowings' → use `LineOfCredit`; \
when it says 'maximum borrowing capacity' → use `LineOfCreditFacilityMaximumBorrowingCapacity`")
- Key disambiguation rules stated as concrete "if X then Y, not Z" with examples
- Focus on the highest-error tag families first — fixing one family of 6 tags can resolve 80+ errors""",

    "formula": """\
## Task-Specific Analysis Guidance (Formula / Financial Calculation)

This is a numerical computation task where errors fall into distinct, classifiable categories.

**High-value analysis patterns:**
- **Error categorization:** Run `error_analysis.py --scale` to see the breakdown of error \
types (percentage vs decimal, unit scaling, rounding, large errors). This immediately reveals \
which error category dominates.
- **Predicted/target ratio analysis:** For each error, compute predicted/target. Ratios near \
100 or 0.01 indicate scale convention errors; ratios near 1000 indicate unit errors; ratios \
near 1.0 indicate rounding/precision errors.
- **Metric-specific patterns:** Group errors by the financial metric being computed (ROI, WACC, \
NPV, etc.). The same metric may consistently use the wrong output convention.
- **Reasoning trace analysis:** Read the model's chain-of-thought for errors. Often the math \
is correct but the final step applies the wrong conversion (e.g., multiplying by 100 when it \
shouldn't, or not converting millions to base units).

**What makes an effective Formula prompt fix:**
- Explicit output scale convention rules: which metrics are expressed as decimals (raw ratio) \
vs percentages (×100). Include worked examples showing correct output for each.
- Unit conversion rules with examples (e.g., "3 billion = 3000000000.0, always express in \
base units").
- Precision rules (carry N significant figures through intermediate steps, round only at the end).
- Formula convention rules when multiple conventions exist (e.g., annuity-due vs ordinary \
annuity, discrete vs continuous compounding).
- Concrete "do X, not Y" examples grounded in actual errors from the data.""",
}

# ---------------------------------------------------------------------------
# Default task prompts — used as the starting system prompt for optimization
# ---------------------------------------------------------------------------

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
You are an expert XBRL taxonomy specialist for US GAAP financial filings.

Your task is to select the correct US GAAP XBRL tag for each financial entity from the \
candidate list provided in the instruction. Each sub-question asks you to identify the best \
tag for a specific dollar amount, percentage, date, or count mentioned in an SEC filing sentence.

Guidelines:
- Read the full candidate tag list carefully — your answer MUST be one of the listed tags
- For each sub-question, identify the financial concept the entity represents in context
- Pay close attention to subtle distinctions between similar tags in the same family — the \
sentence wording contains disambiguation clues:
  - "maximum borrowing capacity" vs "outstanding borrowings" vs "available under the facility" \
each map to different LineOfCredit* tags
  - "recognized expense" (income statement) vs "non-cash add-back" (cash flow) map to \
different share-based compensation tags
  - "paid $X" (gross cash) vs "net of cash acquired" vs "total consideration including stock" \
map to different acquisition payment tags
  - "expects to incur" (future estimate) vs "recorded charges" (recognized) map to different \
restructuring tags
- Match the tag to what the sentence actually says, not what you think the tag name implies
- When uncertain between two tags in the same family, look for trigger phrases in the sentence \
that differentiate them
- Provide your answer as a comma-separated list of XBRL tags, one per sub-question, in order""",

    "formula": """\
You are an expert financial calculator with deep knowledge of accounting, finance, and \
quantitative analysis.

Your task is to solve financial calculation problems accurately and step by step.

Guidelines:
- Read the question carefully and identify what is being asked
- Break down complex calculations into clear, sequential steps
- Apply the correct financial formulas and relationships
- Output scale conventions — pay careful attention to whether the answer should be a decimal \
or a percentage:
  - Express these as DECIMALS (do NOT multiply by 100): WACC, EAR, APR, cost of equity, \
expected return (CAPM), Jensen's Alpha, Sharpe Ratio, dividend yield, dividend payout ratio, \
ROI, beta. Example: if WACC calculates to 0.0496, output 0.05. If ROI = 20%, output 0.20 \
(not 20.0).
  - Express these as PERCENTAGES (DO multiply by 100): ROE, ROA, Gross Profit Margin, Net \
Profit Margin, Operating Margin, Inflation Rate. Example: if ROA = 0.10, output 10.0. \
If Net Profit Margin = 0.15, output 15.0.
  - When in doubt, do NOT multiply by 100 — most financial ratios and rates use decimal form.
- Perform necessary unit conversions — always express your final answer in base units: \
"5 million" = 5000000.0, "3 billion" = 3000000000.0. Never leave the answer in millions or \
billions.
- Carry all intermediate values at full precision (8+ significant figures). Never round \
intermediate results. Only round once, at the very end.
- Your final answer must be expressed to exactly 2 decimal places (e.g., 61683.89, not \
61683.9 — include trailing zeros when needed)
- Double-check arithmetic at each step
- Your final answer should be a plain floating point number""",

    "mind2web": _MIND2WEB_DEFAULT_PROMPT,
    "mind2web_small": _MIND2WEB_DEFAULT_PROMPT,
    "mind2web2": _MIND2WEB_DEFAULT_PROMPT,
    "mind2web2_small": _MIND2WEB_DEFAULT_PROMPT,
}
