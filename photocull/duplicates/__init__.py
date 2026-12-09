"""Duplicate and near-duplicate photo grouping.

This package answers one question for the user: "which of my photos show the
same shot, and which one should I keep?". It works in two stages:

1. ``hashing``  - a perceptual hash (pHash) finds copies and resized copies.
2. an image embedding model (CLIP) finds burst shots that look almost the same.

``grouping`` merges the pairwise matches into groups, ``quality`` scores every
photo so the best shot can be recommended, and ``pipeline`` ties it together.
"""

from photocull.duplicates.pipeline import find_duplicate_groups

__all__ = ["find_duplicate_groups"]
