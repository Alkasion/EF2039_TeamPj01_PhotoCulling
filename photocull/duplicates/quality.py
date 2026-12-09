"""Score the technical quality of a photo so the best shot of a group can be kept.

When several photos show the same shot, the app recommends keeping one. This
module gives every photo a score in [0, 1] built from three simple measures:

* sharpness  - variance of the Laplacian (an edge detector): blurry photos have
               weak edges, so the variance is low
* exposure   - photos that are very dark, very bright, or have many pure
               black / pure white (clipped) pixels lose points
* resolution - more pixels is better, up to a typical phone-camera size

The constants below are reasonable defaults, not values tuned on a dataset.
"""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from photocull.io_utils import original_size

# Sharpness is measured on a copy whose longer side has this many pixels, so
# that a small copy and a large original of the same photo are compared fairly.
ANALYSIS_SIDE = 512

# Laplacian variance at which the sharpness score reaches its maximum of 1.
SHARPNESS_SATURATION = 1000.0

# Pixels at or below / at or above these gray levels count as clipped.
CLIP_DARK_LEVEL = 5
CLIP_BRIGHT_LEVEL = 250

# A little clipping is normal (deep shadows, small highlights) and is not penalised.
TOLERATED_CLIPPED_FRACTION = 0.05

# Pixel count at which the resolution score reaches its maximum of 1 (12 megapixels).
FULL_RESOLUTION_PIXELS = 12_000_000

# How much each measure contributes to the final score (the weights sum to 1).
SHARPNESS_WEIGHT = 0.6
EXPOSURE_WEIGHT = 0.25
RESOLUTION_WEIGHT = 0.15


def sharpness_score(gray_image: np.ndarray) -> float:
    """Return a sharpness score in [0, 1] from the variance of the Laplacian."""
    # Bring the longer side to ANALYSIS_SIDE. Without this step a downscaled
    # copy would look "sharper" than its original, because shrinking packs the
    # same edges into fewer pixels.
    height, width = gray_image.shape
    scale = ANALYSIS_SIDE / max(height, width)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized_image = cv2.resize(
        gray_image.astype(np.float32), new_size, interpolation=interpolation
    )

    # The Laplacian responds to edges; its variance is high when edges are crisp.
    laplacian_variance = float(cv2.Laplacian(resized_image, cv2.CV_32F).var())

    # The variance spans several orders of magnitude, so use a log scale:
    # about 10 -> 0.35, 100 -> 0.67, 1000 or more -> 1.0.
    return min(1.0, math.log1p(laplacian_variance) / math.log1p(SHARPNESS_SATURATION))


def exposure_score(gray_image: np.ndarray) -> float:
    """Return an exposure score in [0, 1]; low for dark, bright or clipped photos."""
    # Mean brightness in [0, 1]. Anything in the middle half (0.25 .. 0.75)
    # gets the full score; it then falls linearly to 0 at pure black or white.
    mean_brightness = float(gray_image.mean()) / 255.0
    distance_from_edge = 0.5 - abs(mean_brightness - 0.5)
    brightness_score = min(1.0, distance_from_edge / 0.25)

    # Fraction of pixels that lost their detail to pure black or pure white.
    clipped_pixels = (gray_image <= CLIP_DARK_LEVEL) | (gray_image >= CLIP_BRIGHT_LEVEL)
    clipped_fraction = float(clipped_pixels.mean())
    clipping_penalty = max(0.0, clipped_fraction - TOLERATED_CLIPPED_FRACTION)

    return max(0.0, brightness_score - clipping_penalty)


def resolution_score(width: int, height: int) -> float:
    """Return a resolution score in [0, 1] that grows with the pixel count."""
    return min(1.0, (width * height) / FULL_RESOLUTION_PIXELS)


def compute_quality_score(image: Image.Image) -> float:
    """Return the overall quality of an RGB photo in [0, 1] (higher is better)."""
    # All measures work on brightness only, so convert to grayscale once.
    gray_image = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)

    # Weighted sum of the three measures.
    return (
        SHARPNESS_WEIGHT * sharpness_score(gray_image)
        + EXPOSURE_WEIGHT * exposure_score(gray_image)
        + RESOLUTION_WEIGHT * resolution_score(*original_size(image))
    )


def pick_best(
    members: list[Path],
    quality_scores: dict[Path, float],
    pixel_counts: dict[Path, int],
) -> Path:
    """Return the member with the highest quality score.

    Ties break on the larger resolution, then on the file name (and finally on
    the full path), so the same input always gives the same answer.
    """

    def ranking_key(path: Path) -> tuple:
        # Negative values because sorting is ascending and we want the largest first.
        return (-quality_scores[path], -pixel_counts[path], path.name, str(path))

    return min(members, key=ranking_key)
