#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
workspace=/mnt/c/02_Personal/AI
if [[ "$here" == "$workspace/models/LL-Net" ]]; then
    python="$workspace/.venv/bin/python"
elif [[ -x "$here/.venv/bin/python" ]]; then
    python="$here/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    python="$VIRTUAL_ENV/bin/python"
else
    echo "LL-Net requires a Linux/WSL virtual environment. See README.md." >&2
    exit 1
fi
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
exec "$python" -EsBu "$here/train.py" "$@"
