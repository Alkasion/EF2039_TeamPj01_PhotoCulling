"""Tests for stage 1 of duplicate detection: perceptual hashing.

They check that copies and resized copies of a photo get matching hashes
while unrelated photos do not.
"""

from photocull.duplicates.hashing import compute_phash, find_hash_matches, hamming_distance
from tests.conftest import make_pattern_image


def test_identical_images_have_distance_zero():
    """Two copies of the same picture produce exactly the same hash."""
    first_hash = compute_phash(make_pattern_image(seed=1))
    second_hash = compute_phash(make_pattern_image(seed=1))

    assert hamming_distance(first_hash, second_hash) == 0


def test_resized_copy_is_within_threshold():
    """A smaller copy of a picture still matches the original."""
    original = make_pattern_image(seed=2)
    resized_copy = original.resize((200, 200))

    assert hamming_distance(compute_phash(original), compute_phash(resized_copy)) <= 4


def test_unrelated_images_are_far_apart():
    """Different pictures differ in many more bits than the threshold allows."""
    first_hash = compute_phash(make_pattern_image(seed=1))
    second_hash = compute_phash(make_pattern_image(seed=3))

    assert hamming_distance(first_hash, second_hash) > 4


def test_find_hash_matches_returns_only_the_matching_pairs():
    """Only the identical and the resized pair are reported, each pair once."""
    scene = make_pattern_image(seed=1)
    other_scene = make_pattern_image(seed=2)
    hashes = [
        compute_phash(scene),                           # 0
        compute_phash(other_scene),                     # 1
        compute_phash(scene),                           # 2: copy of 0
        compute_phash(other_scene.resize((200, 200))),  # 3: resized copy of 1
        compute_phash(make_pattern_image(seed=3)),      # 4: unrelated
    ]

    assert find_hash_matches(hashes, hash_threshold=4) == [(0, 2), (1, 3)]


def test_find_hash_matches_with_no_photos():
    """An empty input gives no matches instead of an error."""
    assert find_hash_matches([], hash_threshold=4) == []
