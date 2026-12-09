"""Tests for the quality score and the best-shot choice."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from photocull.duplicates.quality import compute_quality_score, pick_best
from tests.conftest import make_pattern_image


def make_detailed_image(size: int = 512) -> Image.Image:
    """Create a picture with fine detail, so that blurring it clearly matters."""
    random_generator = np.random.default_rng(7)
    fine_grid = random_generator.integers(60, 200, size=(size // 4, size // 4, 3), dtype=np.uint8)
    return Image.fromarray(fine_grid, mode="RGB").resize((size, size), Image.BICUBIC)


def test_score_is_between_zero_and_one():
    """The score stays in the documented range, even for extreme images."""
    images = [
        make_pattern_image(seed=1),
        make_detailed_image(),
        Image.new("RGB", (64, 64), "black"),
        Image.new("RGB", (64, 64), "white"),
    ]

    for image in images:
        assert 0.0 <= compute_quality_score(image) <= 1.0


def test_blurred_copy_scores_lower():
    """Blur removes edges, so the blurred copy must score lower."""
    sharp_image = make_detailed_image()
    blurred_image = sharp_image.filter(ImageFilter.GaussianBlur(radius=3))

    assert compute_quality_score(blurred_image) < compute_quality_score(sharp_image)


def test_dark_and_overexposed_copies_score_lower():
    """Very dark and very bright copies are penalised by the exposure measure."""
    normal_image = make_detailed_image()
    dark_image = ImageEnhance.Brightness(normal_image).enhance(0.1)
    bright_image = ImageEnhance.Brightness(normal_image).enhance(4.0)

    assert compute_quality_score(dark_image) < compute_quality_score(normal_image)
    assert compute_quality_score(bright_image) < compute_quality_score(normal_image)


def test_downscaled_copy_does_not_beat_the_original():
    """A smaller copy of the same photo must not look better than the original."""
    original = make_detailed_image()
    small_copy = original.resize((256, 256))

    assert compute_quality_score(small_copy) < compute_quality_score(original)


def test_pick_best_prefers_the_highest_score():
    """The member with the highest score is the best shot."""
    first, second = Path("a.jpg"), Path("b.jpg")

    best = pick_best([first, second], {first: 0.4, second: 0.7}, {first: 100, second: 100})

    assert best == second


def test_pick_best_breaks_ties_by_resolution_then_name():
    """Equal scores: the larger photo wins; equal size too: the first name wins."""
    first, second, third = Path("a.jpg"), Path("b.jpg"), Path("c.jpg")
    equal_scores = {first: 0.5, second: 0.5, third: 0.5}

    larger_wins = pick_best([first, second, third], equal_scores,
                            {first: 100, second: 400, third: 100})
    name_wins = pick_best([third, second, first], equal_scores,
                          {first: 100, second: 100, third: 100})

    assert larger_wins == second
    assert name_wins == first
