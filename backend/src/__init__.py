"""Teaching Methodology Effectiveness ML Package.
Includes runtime patch for Windows OpenMP compatibility.
"""

import sys
import types

# Windows environment OpenMP compatibility patch
if "sklearn.utils._openmp_helpers" not in sys.modules:
    mock_openmp = types.ModuleType("sklearn.utils._openmp_helpers")
    mock_openmp._openmp_parallelism_enabled = lambda: False
    mock_openmp._openmp_effective_n_threads = lambda n_threads=None: 1
    sys.modules["sklearn.utils._openmp_helpers"] = mock_openmp
