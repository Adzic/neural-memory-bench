#!/usr/bin/env bash
set -euo pipefail

# Bootstrap neural-memory-bench + nested_learning (bench-base) on a fresh Colab L4 runtime.
NL_REPO_URL="${NL_REPO_URL:-https://github.com/Adzic/nested_learning.git}"
NL_BRANCH="${NL_BRANCH:-bench-base}"
NL_DIR="${NL_DIR:-../nested_learning}"
OUT_DIR="${OUT_DIR:-/content/drive/MyDrive/nmb_runs/exp_a}"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$NL_DIR" ]; then
  git clone --branch "$NL_BRANCH" "$NL_REPO_URL" "$NL_DIR"
else
  git -C "$NL_DIR" fetch --all
  git -C "$NL_DIR" checkout "$NL_BRANCH"
  git -C "$NL_DIR" pull --ff-only origin "$NL_BRANCH" || true
fi

uv sync

uv run python -c "import nested_learning, nmb, torch; print('nested_learning:', nested_learning.__file__); print('nmb:', nmb.__file__); print('cuda:', torch.cuda.is_available())"

echo ""
echo "Setup complete. Run the 2-step Colab L4 pilot:"
echo "  1. uv run python scripts/phase2_preflight.py --device cuda"
echo "  2. uv run python scripts/run_experiment_a.py --mode pilot --device cuda --bf16 --output-dir ${OUT_DIR}"
