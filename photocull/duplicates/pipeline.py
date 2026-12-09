"""Public entry point of duplicate detection: ``find_duplicate_groups``.

The pipeline answers "which photos show the same shot, and which one is best?":

1. Load every photo once and compute its perceptual hash, its quality score
   and (optionally) its embedding from an image model such as CLIP.
2. Stage 1: photos whose hashes are close are exact duplicates.
3. Stage 2: photos whose embeddings are very similar are near duplicates
   (for example burst shots taken a moment apart).
4. Merge all matches into groups and recommend the best photo of each group.

Stage 2 is optional. Without the AI model the pipeline still works using
hashes only, so the app stays usable on any machine.
"""

from itertools import batched
from pathlib import Path

import numpy as np

from photocull.duplicates.grouping import build_groups
from photocull.duplicates.hashing import compute_phash, find_hash_matches
from photocull.duplicates.quality import compute_quality_score, pick_best
from photocull.io_utils import load_image, original_size
from photocull.models.base import ImageTextEmbedder
from photocull.models.clip_embedder import get_shared_clip_embedder
from photocull.types import DuplicateGroup

# Long side (pixels) of the reduced copy every photo is analysed on.
ANALYSIS_SIZE = 1024

# Number of photos that are loaded and embedded together. Working in batches
# keeps memory use small because only one batch of photos is open at a time.
BATCH_SIZE = 16


def create_default_embedder() -> ImageTextEmbedder | None:
    """Build the CLIP embedder, or return None when it cannot be used.

    ImportError: the libraries are not installed. OSError: the weights could
    not be downloaded (for example no internet on the first run).
    """
    try:
        return get_shared_clip_embedder()
    except (ImportError, OSError) as error:
        print(f"[dedup] warning: CLIP is not available ({error}); "
              "continuing with perceptual hashes only")
        return None


def find_embedding_matches(
    embeddings: np.ndarray, similarity_threshold: float
) -> list[tuple[int, int]]:
    """Return every pair of positions (i, j), i < j, with cosine similarity >= threshold.

    ``embeddings`` must be L2-normalised with shape (N, D); for unit vectors the
    dot product is exactly the cosine similarity.
    """
    # Entry [i, j] of this N x N matrix is the similarity of photo i and photo j.
    similarity_matrix = embeddings @ embeddings.T

    # Keep only the part above the diagonal: each pair once, no self-matches.
    is_match = np.triu(similarity_matrix >= similarity_threshold, k=1)
    return [(int(first), int(second)) for first, second in np.argwhere(is_match)]


def find_duplicate_groups(
    photo_paths,
    embedder=None,
    hash_threshold=4,
    similarity_threshold=0.93,
    use_embeddings=True,
) -> list[DuplicateGroup]:
    """Group duplicate photos and recommend the best shot of every group.

    Parameters
    ----------
    photo_paths : photo files to compare (strings or ``Path`` objects).
    embedder : an ``ImageTextEmbedder``; ``ClipEmbedder`` is created when None.
    hash_threshold : maximum Hamming distance for an exact-duplicate match.
    similarity_threshold : minimum cosine similarity for a near-duplicate match.
    use_embeddings : set to False to skip the AI model and use hashes only.

    Returns the groups with two or more photos. The result is deterministic:
    members are sorted by path, groups by their first member, ids start at 0.
    Photos that cannot be opened are skipped with a warning.
    """
    # Sort the paths first: every later step then works in a fixed order.
    sorted_paths = sorted(Path(path) for path in photo_paths)

    # Decide whether stage 2 can run, and fall back to hash-only if it cannot.
    if use_embeddings and embedder is None:
        embedder = create_default_embedder()
    if not use_embeddings:
        embedder = None

    # Per-photo results, filled only for the photos that could be opened.
    readable_paths: list[Path] = []
    hashes = []
    quality_scores: dict[Path, float] = {}
    pixel_counts: dict[Path, int] = {}
    embedding_batches: list[np.ndarray] = []

    # Load the photos batch by batch and compute everything we need from each.
    # itertools.batched (Python 3.12) yields tuples of at most BATCH_SIZE paths.
    for batch_paths in batched(sorted_paths, BATCH_SIZE):
        batch_images = []

        for path in batch_paths:
            # A broken or unsupported file must never stop the whole run.
            try:
                # A 1024 px copy is plenty for pHash, sharpness (512 px) and CLIP (224 px).
                image = load_image(path, max_size=ANALYSIS_SIZE)
            except Exception as error:
                print(f"[dedup] warning: skipping unreadable file {path} ({error})")
                continue

            readable_paths.append(path)
            hashes.append(compute_phash(image))
            quality_scores[path] = compute_quality_score(image)
            full_width, full_height = original_size(image)  # size of the photo file
            pixel_counts[path] = full_width * full_height
            batch_images.append(image)

        # Embed the batch while its images are still in memory.
        if embedder is not None and batch_images:
            embedding_batches.append(embedder.embed_images(batch_images))

    # Stage 1: exact duplicates from the perceptual hashes.
    hash_matches = find_hash_matches(hashes, hash_threshold)

    # Stage 2: near duplicates from the embeddings (skipped in hash-only mode).
    embedding_matches = []
    if embedding_batches:
        embeddings = np.concatenate(embedding_batches)
        embedding_matches = find_embedding_matches(embeddings, similarity_threshold)

    # Merge all pairwise matches into groups and pick the best shot of each.
    # readable_paths is sorted, so members and groups come out sorted by path.
    duplicate_groups = []
    for member_indices, kind in build_groups(len(readable_paths), hash_matches, embedding_matches):
        members = [readable_paths[index] for index in member_indices]
        duplicate_groups.append(
            DuplicateGroup(
                group_id=len(duplicate_groups),
                kind=kind,
                members=members,
                best=pick_best(members, quality_scores, pixel_counts),
                quality_scores={path: quality_scores[path] for path in members},
            )
        )

    return duplicate_groups
