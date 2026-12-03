from types import ModuleType

# Set by set_backend below: numpy or cupy, pyscf or gpu4pyscf, and whether the GPU is used.
xp: ModuleType
pyscf: ModuleType
USING_GPU: bool


def get_array_backend(use_gpu=False):
    if use_gpu:
        try:
            import cupy as cp
            return cp
        except ImportError:
            raise RuntimeError("CuPy is not installed.")
    else:
        import numpy as np
        return np

def set_array_backend(use_gpu):
    global xp
    xp = get_array_backend(use_gpu)


def get_pyscf_backend(use_gpu=False):
    if use_gpu:
        try:
            import gpu4pyscf as pyscf_backend
            return pyscf_backend
        except ImportError:
            raise RuntimeError("CuPy is not installed.")
    else:
        import pyscf as pyscf_backend
        return pyscf_backend


def set_backend(use_gpu=False):
    global xp
    xp = get_array_backend(use_gpu=use_gpu)

    global pyscf
    pyscf = get_pyscf_backend(use_gpu=use_gpu)

    global USING_GPU
    USING_GPU = use_gpu


# Default to NumPy and  CPU PySCF
set_backend(use_gpu=False)
