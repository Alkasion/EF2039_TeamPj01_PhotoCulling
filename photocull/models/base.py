"""Interfaces (structural protocols) for the AI models used by PhotoCull.

Pipelines depend on these protocols instead of concrete models. This keeps the
heavy model libraries optional at import time and lets the unit tests inject
small fake models, so the logic can be tested without downloading weights.
"""

from typing import Protocol, runtime_checkable

import numpy as np
from PIL import Image

from photocull.types import BoundingBox


@runtime_checkable
class ImageTextEmbedder(Protocol):
    """A joint image/text embedding model such as CLIP."""

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return L2-normalised image embeddings with shape (N, D)."""
        ...

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised text embeddings with shape (N, D)."""
        ...


@runtime_checkable
class FaceBackend(Protocol):
    """A face detector combined with an identity embedder."""

    def detect_and_embed(
        self, image: Image.Image
    ) -> list[tuple[BoundingBox, float, np.ndarray]]:
        """Return one (box, confidence, L2-normalised embedding) per detected face."""
        ...
