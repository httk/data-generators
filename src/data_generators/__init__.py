"""Generators of the httk symmetry datasets.

The native extensions of cctbx crash the interpreter (segmentation fault) when
``cctbx.sgtbx`` is loaded after numpy, so the package loads it before any of
its modules can import numpy.  A process that has already imported numpy gets
an ``ImportError`` here instead of the crash.
"""

import importlib.util
import sys

if importlib.util.find_spec("cctbx") is not None:
    if "numpy" in sys.modules and "cctbx.sgtbx" not in sys.modules:
        raise ImportError(
            "numpy was imported before cctbx; import data_generators (or cctbx.sgtbx) before numpy, "
            "since cctbx's native extensions crash when they are loaded after numpy"
        )
    import cctbx.sgtbx  # noqa: F401
