#!/bin/bash
# Headless run of the whole notebook (Sections 0-8, search included). Long: run it inside tmux or screen.
#   bash run_all.sh                                   # qwen3:14b, seeds 0 1 2, modes gfo + llm (~4 h on an M1 Max)
#   EMS_MODEL=mock EMS_GENS=2 EMS_SEEDS="0" EMS_TAG=smoke bash run_all.sh   # quick offline test, no LLM
#   EMS_PYTHON=/path/to/python bash run_all.sh        # choose the Python explicitly
# Python: $EMS_PYTHON, else ./.venv, else python3 on the PATH.
# Progress: outputs/runs/*/log.txt and outputs/progress.png. The executed notebook is saved as
# outputs/llm_ems_executed_<model>.ipynb at the end.
set -eo pipefail
cd "$(dirname "$0")"
if [ -n "$EMS_PYTHON" ]; then PY="$EMS_PYTHON"
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY="$(command -v python3)"
fi
"$PY" -c "import nbconvert, ipykernel, numpy, scipy, pandas, matplotlib" 2>/dev/null || {
  echo "missing packages for $PY -> $PY -m pip install -r requirements.txt"; exit 1; }
export EMS_RUN_SEARCH=1
export EMS_MODEL="${EMS_MODEL:-qwen3:14b}"
export EMS_SEEDS="${EMS_SEEDS:-0 1 2}"
export EMS_MODES="${EMS_MODES:-gfo llm}"
export PATH="$(dirname "$PY"):$PATH"          # the kernel 'python3' then resolves to this Python
mkdir -p outputs
echo "$(date '+%F %T') start: python=$PY ($("$PY" --version 2>&1)) model=$EMS_MODEL seeds=$EMS_SEEDS modes=$EMS_MODES"
"$PY" -m jupyter nbconvert --to notebook --execute llm_ems.ipynb --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 --output-dir outputs \
    --output "llm_ems_executed_${EMS_MODEL//[:\/]/-}.ipynb"
echo "$(date '+%F %T') ALL DONE -> outputs/results_summary.md"
