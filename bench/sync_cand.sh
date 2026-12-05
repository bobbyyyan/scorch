#!/usr/bin/env bash
# Push the local candidate worktree to redwood and compile its scorch_ops.
#
# PYTHONPATH, never `pip install`: the shared conda env must keep pointing at its own
# tree so a concurrent session is unaffected. Scorch compiles scorch_ops on first
# import into its cache, keyed on the tree's native sources, so the candidate's build
# never replaces another tree's.
#
# Exclude-based rather than include-based: an include list silently omitted tools/,
# which one test imports, and the whole suite then failed at COLLECTION on the
# candidate while passing on the base -- a missing-file artifact that looked like a
# real regression. Exclude only what must not travel.
set -euo pipefail
LOCAL="${1:-/Users/bobby/scorch-beat-mkl}"
REMOTE="${2:-/scratch/bobbyy/spmm-beat-mkl/cand}"

ssh redwood "mkdir -p $REMOTE"
rsync -az --delete --copy-unsafe-links \
  --exclude='.git/' --exclude='build/' --exclude='__pycache__/' \
  --exclude='*.so' --exclude='*.o' --exclude='data/' --exclude='weights/' \
  --exclude='*.csv' --exclude='.pytest_cache/' \
  "$LOCAL/" "redwood:$REMOTE/"

ssh redwood "export PATH=/scratch/bobbyy/miniconda3/envs/scorch/bin:\$PATH
cd $REMOTE
PYTHONPATH=src python -c 'import scorch_ops; print(scorch_ops.__file__)' 2>&1 | tail -3"
