"""Stage 1 of duplicate detection: perceptual hashing (pHash).

A perceptual hash summarises what an image *looks like* in 64 bits. Unlike a
file checksum, it barely changes when the photo is resized, re-compressed or
slightly blurred, so two copies of the same photo get (almost) the same hash.
The number of differing bits between two hashes is the Hamming distance: a
small distance means the two photos are copies of each other.

This stage needs no AI model, so it is fast and always available.
"""

import imagehash
from PIL import Image


def compute_phash(image: Image.Image) -> imagehash.ImageHash:
    """Return the 64-bit perceptual hash of an image."""
    return imagehash.phash(image)


def hamming_distance(first_hash: imagehash.ImageHash, second_hash: imagehash.ImageHash) -> int:
    """Return how many of the 64 bits differ between two hashes (0 = identical)."""
    # imagehash defines "-" between two hashes as the number of differing bits.
    return int(first_hash - second_hash)


def find_hash_matches(
    hashes: list[imagehash.ImageHash], hash_threshold: int
) -> list[tuple[int, int]]:
    """Return every pair of positions (i, j), i < j, whose hashes are close enough.

    Two photos match when their Hamming distance is <= ``hash_threshold``.
    """
    matches = []

    # Compare every photo with every later photo, so each pair is checked once.
    for first_index in range(len(hashes)):
        for second_index in range(first_index + 1, len(hashes)):
            distance = hamming_distance(hashes[first_index], hashes[second_index])
            if distance <= hash_threshold:
                matches.append((first_index, second_index))

    return matches
