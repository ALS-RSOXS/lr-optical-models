"""Material construction presets as dumpable section dicts.

Each preset unpacks into :meth:`optical_model.ConstructionPolicy.for_edge`::

    from optical_model import ConstructionPolicy
    from optical_model.materials import ALQ3, CU, CU2O

    policy = ConstructionPolicy.for_edge(**ALQ3)
"""

from __future__ import annotations

from .alq3 import ALQ3
from .cu import CU
from .cu2o import CU2O

__all__ = ["ALQ3", "CU", "CU2O"]
