# Source before running scripts from the repository root: `source env.sh`
export ARROW_DEFAULT_MEMORY_POOL=system
export NUMPY_MADVISE_HUGEPAGE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_THREADS=4
export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"
export PY=${PY:-python}
