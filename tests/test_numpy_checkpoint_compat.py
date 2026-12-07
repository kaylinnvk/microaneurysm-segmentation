import sys
import numpy as np
from src.numpy_checkpoint_compat import ensure_numpy_checkpoint_compat

def test_compatibility_helper_is_idempotent():
    # On NumPy 1 this installs aliases; on NumPy 2 it is intentionally a no-op.
    first=ensure_numpy_checkpoint_compat()
    assert not ensure_numpy_checkpoint_compat()
    if int(np.__version__.split('.',1)[0]) < 2:
        assert first and sys.modules['numpy._core'] is np.core

def test_numpy_2_keeps_native_module_behavior(monkeypatch):
    monkeypatch.setattr(np,'__version__','2.0.0')
    assert not ensure_numpy_checkpoint_compat()
