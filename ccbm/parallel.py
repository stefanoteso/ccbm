"""Worker-process thread pinning for every ProcessPoolExecutor here.

Each worker must stay single-threaded: N workers each grabbing a core-wide
BLAS/OpenMP pool thrashes the machine. The scripts' top-of-file env-var
pinning is not enough on its own -- it uses setdefault, so a machine already
exporting OMP_NUM_THREADS=6 keeps 6.
"""

from __future__ import annotations

import os

import threadpoolctl

_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Module scope on purpose: threadpool_limits un-pins on garbage collection,
# so a local would undo itself as soon as the initializer returned.
_LIMITS = None


def init_single_threaded_worker() -> None:
    """ProcessPoolExecutor `initializer`: pin this worker to one thread.

    Both halves are needed: threadpoolctl covers runtimes already loaded
    (under fork, everything the parent imported), the env vars cover any
    loaded later. Set unconditionally here, not setdefault -- a worker must
    be single-threaded whatever the environment wants.
    """
    global _LIMITS
    for var in _THREAD_VARS:
        os.environ[var] = "1"
    _LIMITS = threadpoolctl.threadpool_limits(limits=1)
