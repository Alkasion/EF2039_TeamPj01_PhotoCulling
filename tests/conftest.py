"""Shared pytest fixtures: tiny synthetic photos, so tests need no real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter


def make_pattern_image(seed: int, size: int = 256) -> Image.Image:
    """Create a deterministic, visually distinct image from a random seed.

    A low-resolution random grid is upscaled so the image has large smooth
    regions (like a real photo) instead of pure noise.
    """
    random_generator = np.random.default_rng(seed)
    coarse_grid = random_generator.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    return Image.fromarray(coarse_grid, mode="RGB").resize((size, size), Image.BICUBIC)


@pytest.fixture
def photo_folder(tmp_path: Path) -> Path:
    """A folder with two burst-like groups and one unique photo.

    scene_a_1 / scene_a_2 / scene_a_blurry  -> same scene (one copy, one blurred copy)
    scene_b_1 / scene_b_2                   -> same scene (resized copy)
    unique                                  -> unrelated photo
    """
    scene_a = make_pattern_image(seed=1)
    scene_b = make_pattern_image(seed=2)
    unique = make_pattern_image(seed=3)

    scene_a.save(tmp_path / "scene_a_1.png")
    scene_a.save(tmp_path / "scene_a_2.png")
    scene_a.filter(ImageFilter.GaussianBlur(radius=3)).save(tmp_path / "scene_a_blurry.png")
    scene_b.save(tmp_path / "scene_b_1.png")
    scene_b.resize((200, 200)).save(tmp_path / "scene_b_2.png")
    unique.save(tmp_path / "unique.png")
    return tmp_path
