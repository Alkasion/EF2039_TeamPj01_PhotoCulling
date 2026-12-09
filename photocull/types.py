"""Shared result types exchanged between the feature modules, the CLI, and the UI.

Every pipeline returns plain dataclasses defined here so that the modules stay
independent of each other: a module only needs to agree on these shapes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

# Pixel box as (left, top, right, bottom) in the coordinates of the loaded image.
# The "type" statement (PEP 695, new in Python 3.12) declares a type alias.
type BoundingBox = tuple[int, int, int, int]


@dataclass
class DuplicateGroup:
    """A set of photos that show (almost) the same shot."""

    group_id: int
    kind: Literal["exact", "near"]  # "exact": perceptual-hash match, "near": embedding match
    members: list[Path]
    best: Path  # the recommended photo to keep
    quality_scores: dict[Path, float] = field(default_factory=dict)  # higher is better

    @property
    def redundant(self) -> list[Path]:
        """Members other than the best shot, i.e. the cleanup candidates."""
        return [path for path in self.members if path != self.best]


@dataclass
class FaceDetection:
    """One detected face and its identity embedding."""

    path: Path
    box: BoundingBox
    confidence: float
    embedding: np.ndarray  # L2-normalised identity vector, shape (D,)


@dataclass
class PersonCluster:
    """All faces that were judged to belong to the same person."""

    person_id: int  # 0, 1, 2, ... ; -1 is reserved for unclustered faces
    faces: list[FaceDetection]

    @property
    def photos(self) -> list[Path]:
        """Unique photo paths in which this person appears, in first-seen order."""
        return list(dict.fromkeys(face.path for face in self.faces))


