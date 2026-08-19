"""Worker-process thread pinning, shared by every ProcessPoolExecutor here.

Each pool runs `workers` processes that are themselves only single-job
parallel, so each one must stay single-threaded internally: `workers`
processes each grabbing a core-wide BLAS/OpenMP pool is catastrophic
oversubscription (64 workers x 6 OpenMP threads on a 64-core machine will
thrash it to a standstill).

Every entry-point script already pins the BLAS env vars at the top of the
file, before numpy is imported. That is necessary but NOT sufficient, and
this module exists because of the gap: those blocks use
`os.environ.setdefault`, which deliberately respects a value the caller's
environment already exports. On a machine that exports OMP_NUM_THREADS=6 the
setdefault is a no-op, and scipy's bundled OpenBLAS -- the OpenMP-threaded
build, which ignores OPENBLAS_NUM_THREADS and obeys only OMP_NUM_THREADS --
gets 6 threads in every worker. It reaches these scripts through sklearn
(ccbm.model), so it is present whether or not anything fits a model.

threadpoolctl sets the limit at runtime, after the libraries are loaded, so
it holds regardless of what the environment said and of which BLAS/OpenMP
runtime happens to be loaded.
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

# Kept alive at module scope on purpose: threadpool_limits restores the
# previous (unpinned) limits when garbage collected, so a local would undo
# itself the moment the initializer returned.
_LIMITS = None


def init_single_threaded_worker() -> None:
    """ProcessPoolExecutor `initializer`: pin this worker to one thread.

    Both halves are needed, because each covers what the other misses:

      * threadpoolctl pins the runtimes that are ALREADY LOADED when this
        runs -- which, under fork, is everything the parent imported. It
        cannot touch a library loaded later.
      * the env vars pin runtimes loaded AFTER this point (a lazy or
        in-worker import), since a BLAS/OpenMP library reads them once when
        it loads. They are set unconditionally here, unlike the scripts'
        top-of-file `os.environ.setdefault`, precisely because setdefault is
        what lets a machine exporting OMP_NUM_THREADS=6 keep 6. Overriding
        is right inside a worker: this process must be single-threaded for
        the pool to be sound, whatever the user's environment wants.
    """
    global _LIMITS
    for var in _THREAD_VARS:
        os.environ[var] = "1"
    _LIMITS = threadpoolctl.threadpool_limits(limits=1)
