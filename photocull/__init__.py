"""PhotoCull: a local, privacy-first photo culling toolkit.

The package is split into three independent feature modules that share the
data types in ``photocull.types`` and the model interfaces in
``photocull.models.base``:

* ``photocull.duplicates`` - duplicate / near-duplicate grouping and best-shot pick
* ``photocull.faces``      - face detection, embedding, and per-person clustering

All inference runs on the local machine; no photo ever leaves the device.
"""

import sys

__version__ = "0.1.0"

# The code uses Python 3.12 features (the "type" statement, itertools.batched).
# Fail early with a clear message instead of a confusing SyntaxError later.
if sys.version_info < (3, 12):
    raise RuntimeError(
        f"PhotoCull needs Python 3.12; this is Python {sys.version.split()[0]}. "
        "Create the environment with: conda env create -f environment.yml"
    )
