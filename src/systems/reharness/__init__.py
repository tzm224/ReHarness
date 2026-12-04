"""ReHarness for CL-Bench."""

import os
import sys

# Hermit can be installed on the import path or supplied as a source checkout.
hermit_root = os.environ.get("REHARNESS_HERMIT_ROOT")
if hermit_root and hermit_root not in sys.path:
    sys.path.insert(0, hermit_root)

from .system import ReHarnessSystem  # noqa: E402

__all__ = ["ReHarnessSystem"]
