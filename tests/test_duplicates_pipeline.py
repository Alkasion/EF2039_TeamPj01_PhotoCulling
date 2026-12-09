"""End-to-end tests for ``find_duplicate_groups``.

The real CLIP model is too heavy for unit tests (and needs downloaded
weights), so these tests inject ``FakeEmbedder``: a tiny stand-in that turns
a heavily downscaled grayscale copy of the image into a unit vector. Pictures
that look alike still get similar vectors, which is all the pipeline needs.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from photocull.duplicates import pipeline
from photocull.duplicates.pipeline import find_duplicate_groups
from photocull.io_utils import scan_images
from tests.conftest import make_pattern_image


class FakeEmbedder:
    """A minimal ``ImageTextEmbedder`` that needs no model weights."""

    def __init__(self) -> None:
        # Count the calls so a test can check that the embedder was not used.
        self.call_count = 0

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return one L2-normalised 64-dimensional vector per image."""
        self.call_count += 1
        vectors = []
        for image in images:
            tiny_image = image.convert("L").resize((8, 8), Image.BILINEAR)
            vector = np.asarray(tiny_image, dtype=np.float32).ravel()
            vector = vector - vector.mean()
            vectors.append(vector / np.linalg.norm(vector))
        return np.stack(vectors)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Not needed by the duplicate pipeline; present to satisfy the protocol."""
        return np.zeros((len(texts), 64), dtype=np.float32)


def save_reframed_copy(folder: Path) -> None:
    """Add ``scene_a_reframed.png``: scene A with a slightly different framing.

    Cropping 10 pixels changes the perceptual hash by more than the default
    threshold, but the picture still looks the same to the embedder. This is
    the "burst shot" case that only stage 2 can catch.
    """
    scene_a = make_pattern_image(seed=1)
    scene_a.crop((10, 10, 256, 256)).save(folder / "scene_a_reframed.png")


def names(paths: list[Path]) -> list[str]:
    """Return just the file names, which makes the assertions easy to read."""
    return [path.name for path in paths]


def test_hash_only_finds_the_two_groups(photo_folder):
    """Copies, the blurred copy and the resized copy are grouped by hash alone."""
    groups = find_duplicate_groups(scan_images(photo_folder), use_embeddings=False)

    assert [names(group.members) for group in groups] == [
        ["scene_a_1.png", "scene_a_2.png", "scene_a_blurry.png"],
        ["scene_b_1.png", "scene_b_2.png"],
    ]
    assert [group.kind for group in groups] == ["exact", "exact"]
    assert [group.group_id for group in groups] == [0, 1]


def test_unique_photo_is_in_no_group(photo_folder):
    """A photo without duplicates must never be offered for cleanup."""
    groups = find_duplicate_groups(scan_images(photo_folder), embedder=FakeEmbedder())

    all_members = [name for group in groups for name in names(group.members)]
    assert "unique.png" not in all_members


def test_blurred_copy_is_not_the_best(photo_folder):
    """The sharp shot is kept and the blurred one becomes a cleanup candidate."""
    groups = find_duplicate_groups(scan_images(photo_folder), use_embeddings=False)
    scene_a_group = groups[0]

    assert scene_a_group.best.name != "scene_a_blurry.png"
    assert "scene_a_blurry.png" in names(scene_a_group.redundant)
    assert set(scene_a_group.quality_scores) == set(scene_a_group.members)


def test_ties_are_broken_deterministically(photo_folder):
    """Identical copies tie on score and size, so the first file name wins;
    the full-size original beats its resized copy."""
    groups = find_duplicate_groups(scan_images(photo_folder), use_embeddings=False)

    assert groups[0].best.name == "scene_a_1.png"
    assert groups[1].best.name == "scene_b_1.png"


def test_embedder_adds_a_near_duplicate(photo_folder):
    """The reframed shot joins scene A through an embedding match -> "near"."""
    save_reframed_copy(photo_folder)

    groups = find_duplicate_groups(scan_images(photo_folder), embedder=FakeEmbedder())

    assert names(groups[0].members) == [
        "scene_a_1.png", "scene_a_2.png", "scene_a_blurry.png", "scene_a_reframed.png",
    ]
    assert groups[0].kind == "near"
    # Scene B is still connected by hashes alone, so it stays "exact".
    assert names(groups[1].members) == ["scene_b_1.png", "scene_b_2.png"]
    assert groups[1].kind == "exact"


def test_reframed_copy_is_missed_without_embeddings(photo_folder):
    """In hash-only mode the reframed shot is not grouped (and no model is used)."""
    save_reframed_copy(photo_folder)
    unused_embedder = FakeEmbedder()

    groups = find_duplicate_groups(
        scan_images(photo_folder), embedder=unused_embedder, use_embeddings=False
    )

    assert "scene_a_reframed.png" not in names(groups[0].members)
    assert unused_embedder.call_count == 0


def test_falls_back_to_hashes_when_clip_is_missing(photo_folder, monkeypatch, capsys):
    """If the CLIP libraries are not installed, warn once and use hashes only."""

    def raise_import_error():
        raise ImportError("No module named 'torch'")

    # Simulate a machine without torch, whatever is really installed here.
    monkeypatch.setattr(pipeline, "get_shared_clip_embedder", raise_import_error)

    groups = find_duplicate_groups(scan_images(photo_folder))

    assert len(groups) == 2
    assert all(group.kind == "exact" for group in groups)
    warning_lines = [line for line in capsys.readouterr().out.splitlines() if "warning" in line]
    assert len(warning_lines) == 1
    assert "hashes only" in warning_lines[0]


def test_unreadable_file_is_skipped(photo_folder, capsys):
    """A broken file produces a warning but the other photos are still grouped."""
    broken_path = photo_folder / "broken.jpg"
    broken_path.write_bytes(b"this is not an image")

    groups = find_duplicate_groups(scan_images(photo_folder), embedder=FakeEmbedder())

    assert len(groups) == 2
    assert all(broken_path not in group.members for group in groups)
    assert "broken.jpg" in capsys.readouterr().out


def test_result_does_not_depend_on_input_order(photo_folder):
    """Shuffled input paths (given as strings) produce exactly the same groups."""
    photo_paths = scan_images(photo_folder)
    reversed_strings = [str(path) for path in reversed(photo_paths)]

    assert find_duplicate_groups(reversed_strings, use_embeddings=False) == \
        find_duplicate_groups(photo_paths, use_embeddings=False)


def test_empty_input_returns_no_groups():
    """No photos means no groups, with or without an embedder."""
    assert find_duplicate_groups([], use_embeddings=False) == []
    assert find_duplicate_groups([], embedder=FakeEmbedder()) == []


def test_weight_download_failure_falls_back_to_hashes(photo_folder, monkeypatch, capsys):
    """No internet on the first run must not crash: dedup continues with hashes only."""
    from photocull.duplicates import pipeline

    def failing_embedder():
        raise OSError("could not download CLIP weights")

    monkeypatch.setattr(pipeline, "get_shared_clip_embedder", failing_embedder)
    groups = pipeline.find_duplicate_groups(scan_images(photo_folder))
    assert groups and all(group.kind == "exact" for group in groups)
    assert "could not download" in capsys.readouterr().out


def test_full_size_original_wins_after_reduced_loading(tmp_path):
    """Both copies are analysed at 1024 px, but the larger photo file is still kept."""
    scene = make_pattern_image(seed=4, size=2400)
    scene.save(tmp_path / "large.png")
    scene.resize((1200, 1200)).save(tmp_path / "smaller.png")

    groups = find_duplicate_groups(scan_images(tmp_path), use_embeddings=False)

    assert len(groups) == 1
    assert groups[0].best.name == "large.png"
