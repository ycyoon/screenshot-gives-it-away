import os

# Ask Arrow and NumPy not to request transparent huge pages. On hosts with fragmented memory such requests can stall
# for minutes in kernel compaction. This must run before pyarrow/numpy are imported, so it is also set in env.sh.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
