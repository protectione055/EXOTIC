"""Only infrastructure failures may cause a retry. Never hide invalid science inputs."""

import warnings

import numpy as np


class CudaUnavailable(RuntimeError):
    pass


def _cuda():
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            raise CudaUnavailable("No visible GPU")
        cp.cuda.Device().compute_capability
        return cp
    except (ImportError, OSError, RuntimeError) as e:
        raise CudaUnavailable("CUDA initialization unavailable") from e


def dispatch(backend, operation):
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("backend must be auto, cpu or cuda")
    if backend != "cpu":
        try:
            cp = _cuda()
            try:
                return operation(cp), "cuda"
            except (
                cp.cuda.runtime.CUDARuntimeError,
                cp.cuda.memory.OutOfMemoryError,
                cp.cuda.compiler.CompileException,
                ImportError,
                OSError,
            ) as exc:
                raise CudaUnavailable(type(exc).__name__) from exc
        except CudaUnavailable as err:
            if backend == "cuda":
                raise
            warnings.warn(f"{err}; using CPU", RuntimeWarning, stacklevel=2)
    return operation(np), "cpu"


def host(x):
    return x if isinstance(x, np.ndarray) else x.get()
