#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -d ../../work/libs/torch ]; then
  export PYTHONPATH="$(cd ../../work/libs && pwd)"
  export DYLD_FALLBACK_LIBRARY_PATH="$PYTHONPATH/torch/lib"
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ "$#" = 0 ]; then
  set -- -m uvicorn server:app --host 127.0.0.1 --port 18741
fi
exec python3.12 "$@"
