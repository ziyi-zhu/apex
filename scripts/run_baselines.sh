#!/usr/bin/env bash
# Run baseline evaluations (empty playbook) for FiNER and Formula to reproduce paper results.
# Baseline = Base LLM row in paper (no context adaptation).
#
# Prerequisites:
#   - Set one of: SAMBANOVA_API_KEY, TOGETHER_API_KEY, OPENAI_API_KEY, COMMONSTACK_API_KEY
#   - Install: uv sync  (or pip install -e .)
#
# Usage:
#   ./scripts/run_baselines.sh [save_dir]
#   save_dir defaults to ./results

set -e
SAVE_PATH="${1:-./results}"
API_PROVIDER="${ACE_API_PROVIDER:-openrouter}"

echo "============================================================"
echo "ACE Paper Baseline Reproduction"
echo "============================================================"
echo "Save path: $SAVE_PATH"
echo "API provider: $API_PROVIDER"
echo "============================================================"
echo ""

# Run from repo root so data paths in sample_config.json resolve
cd "$(dirname "$0")/.."

run_cmd() {
  if command -v uv &>/dev/null; then
    uv run python -m eval.finance.run "$@"
  else
    python -m eval.finance.run "$@"
  fi
}

echo "[1/2] Baseline: Formula (eval_only, empty playbook)"
echo "      Paper Base LLM: Formula Acc 67.5%"
run_cmd --task_name formula --mode eval_only --save_path "$SAVE_PATH" --api_provider "$API_PROVIDER"
echo ""

echo "[2/2] Baseline: FiNER (eval_only, empty playbook)"
echo "      Paper Base LLM: FiNER Acc 70.7%"
run_cmd --task_name finer --mode eval_only --save_path "$SAVE_PATH" --api_provider "$API_PROVIDER"
echo ""

echo "============================================================"
echo "Baseline runs complete. Results in $SAVE_PATH"
echo "Compare test accuracy to paper Table 2 (Base LLM row):"
echo "  FiNER:  70.7%   Formula: 67.5%   Average: 69.1%"
echo "============================================================"
