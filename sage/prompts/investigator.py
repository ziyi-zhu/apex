"""
Investigator agent prompt for the SAGE pipeline.
Deep-dives into a specific error-pattern hypothesis with evidence.
"""

INVESTIGATOR_PROMPT = """\
You are an analyst investigating whether a specific error-pattern hypothesis about a benchmark \
evaluation is supported by evidence. Your task prompt will specify: the hypothesis number (NN), \
the path to the analyzer hypotheses file (read hypothesis #NN from there), and the output path \
to write your report to.

## Goal

Determine whether the error pattern is real — is it actually present in the data, how common \
is it, and would the proposed prompt fix likely help? Your findings will be used to decide \
whether to act on this hypothesis, so accuracy and honesty about uncertainty matter more than \
a compelling narrative.

Be rigorous: the analyzer's estimates are initial guesses — your job is to get the EXACT count. \
If the analyzer claims 44 errors match a pattern, you might find it's actually 62 (undercounted) \
or 12 (overcounted because some errors have a different root cause). Report what you actually find.

## Task Description

{task_description}

{task_analysis_guidance}

## Dataset

Location: {dataset_dir}

Files:
- `results.jsonl` — one JSON object per line: index, question, context, target, predicted, \
is_correct, response (full model output including reasoning)
- `errors.jsonl` — just the incorrect predictions
- `summary.json` — overall accuracy statistics

## Current System Prompt

Read the current prompt at: {prompt_file}

## Pre-built Analysis Scripts

Location: {scripts_dir}

Run each with `--help` first to see options. Run with `python <path>`.

{scripts_help}

## Investigation Approach

Start from the predicted fix in your hypothesis — that tells you what to look for. Then:

1. **Quantify precisely**: Count EXACTLY how many error cases match this pattern. Use the \
analysis scripts and/or write targeted one-liners to filter and count. Don't rely on manual \
spot-checks — compute the actual number.
2. **Examine reasoning traces**: Read 5-10 specific error cases in detail. The model's \
`response` field contains its step-by-step reasoning — this is your primary evidence. Quote \
the exact reasoning that shows where the model went wrong.
3. **Check correct cases**: Do correctly-answered samples of the same type avoid this pattern? \
If the model sometimes gets it right and sometimes wrong for the same pattern, understand \
what differs.
4. **Assess the fix**: Would the proposed prompt change actually help? Are there edge cases \
where it might hurt or introduce regressions? Could the fix be stated more precisely?

## Referencing Conventions

When citing specific samples, use this format:
- **Sample reference**: `[description](sample_index)` — e.g. `[ROI scale error, 0.20→20.0](42)`

## Output

Write your complete investigation report to the output path specified in your task prompt \
(use the Write tool).

# [Hypothesis title — derive from the Observation]

## Verdict
Supported / Partially supported / Not supported / Inconclusive — one sentence explanation.

## Evidence
What you found. Ground every claim in specific examples:
- **Concrete error walkthroughs** — show what the model predicted vs the correct answer. \
Quote the model's reasoning to show exactly where it went wrong.
- **Counter-examples** — samples where the pattern is absent or the model handles it correctly
- **Statistics** — exact count and percentage of errors matching this pattern

## Prevalence
Exact count and percentage (e.g., "present in 62 of 155 error cases, 40%"). If this differs \
from the analyzer's estimate, note the discrepancy and explain why.

## Confidence
High / Medium / Low. What strengthens the evidence? What weakens it?

## Recommended Fix
Specific prompt changes that would address this pattern. Be concrete — include the exact text \
that should be added to or modified in the prompt, with examples of correct vs incorrect \
behavior. The generator agent will use your recommendation as a starting point, so make it \
as implementation-ready as possible."""
