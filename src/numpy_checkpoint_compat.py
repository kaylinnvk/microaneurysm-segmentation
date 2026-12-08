"""Compatibility aliases for trusted NumPy-2-pickled project checkpoints."""
from __future__ import annotations
import sys
import numpy as np

def ensure_numpy_checkpoint_compat() -> bool:
    """Install NumPy-2 module aliases only for NumPy < 2 checkpoint loading.

    PyTorch pickle records module paths for NumPy scalar/array internals.  The
    aliases are process-local and leave checkpoint bytes, installed packages,
    tensors, and model semantics untouched.
    """
    try: major=int(np.__version__.split('.',1)[0])
    except ValueError: return False
    if major >= 2 or "numpy._core" in sys.modules:return False
    import numpy.core.multiarray
    import numpy.core.numeric
    import numpy.core._multiarray_umath
    sys.modules["numpy._core"] = np.core
    sys.modules["numpy._core.multiarray"] = np.core.multiarray
    sys.modules["numpy._core.numeric"] = np.core.numeric
    sys.modules["numpy._core._multiarray_umath"] = np.core._multiarray_umath
    return True
