import os

# This host is memory-fragmented: allocators that request transparent huge pages stall in kernel
# compaction for minutes. Disable THP requests from Arrow's allocator and NumPy (must run before
# pyarrow/numpy are imported, so also set in env.sh).
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
