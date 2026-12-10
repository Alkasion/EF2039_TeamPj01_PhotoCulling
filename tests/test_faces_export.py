"""Tests for exporting person albums and face thumbnails.

The clusters are built by hand, so no face model is involved: the export code
only needs photo paths and face boxes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photocull.faces.export import export_person_albums, save_face_thumbnails
from photocull.types import FaceDetection, PersonCluster


def make_face(photo_path: Path, box=(20, 20, 60, 70)) -> FaceDetection:
    """Create a detection for ``photo_path`` with a placeholder embedding."""
    return FaceDetection(photo_path, box, 0.99, np.zeros(512, dtype=np.float32))


def save_photo(path: Path, color: tuple[int, int, int]) -> Path:
    """Save a small single-colour photo and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 80), color=color).save(path)
    return path


@pytest.fixture
def clusters(tmp_path: Path) -> list[PersonCluster]:
    """Two people and one unclustered face; ``shared.png`` shows both people."""
    source_dir = tmp_path / "photos"
    alice_photo = save_photo(source_dir / "alice.png", (200, 0, 0))
    bob_photo = save_photo(source_dir / "bob.png", (0, 200, 0))
    shared_photo = save_photo(source_dir / "shared.png", (0, 0, 200))
    stranger_photo = save_photo(source_dir / "stranger.png", (90, 90, 90))
    return [
        PersonCluster(0, [make_face(alice_photo), make_face(shared_photo)]),
        PersonCluster(1, [make_face(bob_photo), make_face(shared_photo, box=(60, 10, 95, 50))]),
        PersonCluster(-1, [make_face(stranger_photo)]),
    ]


def test_export_copies_photos_into_person_folders(clusters, tmp_path):
    output_dir = tmp_path / "albums"

    album_dirs = export_person_albums(clusters, output_dir)

    assert album_dirs == {
        0: output_dir / "person_00",
        1: output_dir / "person_01",
        -1: output_dir / "unclustered",
    }
    assert sorted(p.name for p in album_dirs[0].iterdir()) == ["alice.png", "shared.png"]
    assert sorted(p.name for p in album_dirs[1].iterdir()) == ["bob.png", "shared.png"]
    assert sorted(p.name for p in album_dirs[-1].iterdir()) == ["stranger.png"]


def test_export_leaves_originals_in_place(clusters, tmp_path):
    originals = {photo: photo.read_bytes() for cluster in clusters for photo in cluster.photos}

    export_person_albums(clusters, tmp_path / "albums")

    for photo, original_bytes in originals.items():
        assert photo.read_bytes() == original_bytes


def test_export_does_not_overwrite_on_name_collision(tmp_path):
    # Two different photos with the same file name, from different folders.
    first_photo = save_photo(tmp_path / "trip_a" / "IMG_0001.png", (255, 0, 0))
    second_photo = save_photo(tmp_path / "trip_b" / "IMG_0001.png", (0, 0, 255))
    clusters = [PersonCluster(0, [make_face(first_photo), make_face(second_photo)])]

    album_dir = export_person_albums(clusters, tmp_path / "albums")[0]

    assert sorted(p.name for p in album_dir.iterdir()) == ["IMG_0001.png", "IMG_0001_1.png"]
    assert (album_dir / "IMG_0001.png").read_bytes() == first_photo.read_bytes()
    assert (album_dir / "IMG_0001_1.png").read_bytes() == second_photo.read_bytes()


def test_export_keeps_a_file_that_is_already_in_the_album(tmp_path):
    photo = save_photo(tmp_path / "photos" / "IMG_0001.png", (255, 0, 0))
    album_dir = tmp_path / "albums" / "person_00"
    album_dir.mkdir(parents=True)
    (album_dir / "IMG_0001.png").write_text("the user's own file")

    export_person_albums([PersonCluster(0, [make_face(photo)])], tmp_path / "albums")

    assert (album_dir / "IMG_0001.png").read_text() == "the user's own file"
    assert (album_dir / "IMG_0001_1.png").read_bytes() == photo.read_bytes()


def test_exporting_twice_does_not_duplicate_photos(clusters, tmp_path):
    output_dir = tmp_path / "albums"

    export_person_albums(clusters, output_dir)
    export_person_albums(clusters, output_dir)

    assert sorted(p.name for p in (output_dir / "person_00").iterdir()) == [
        "alice.png",
        "shared.png",
    ]


def test_thumbnails_have_the_requested_size(clusters, tmp_path):
    output_dir = tmp_path / "thumbnails"

    thumbnail_paths = save_face_thumbnails(clusters, output_dir, size=64)

    assert {person_id: len(paths) for person_id, paths in thumbnail_paths.items()} == {
        0: 2,
        1: 2,
        -1: 1,
    }
    assert thumbnail_paths[0][0] == output_dir / "person_00" / "face_000.png"
    assert thumbnail_paths[-1][0] == output_dir / "unclustered" / "face_000.png"
    for paths in thumbnail_paths.values():
        for thumbnail_path in paths:
            with Image.open(thumbnail_path) as thumbnail:
                assert thumbnail.size == (64, 64)


def test_thumbnail_shows_the_face_region(tmp_path):
    # A white photo with a red "face" square: the thumbnail centre must be red.
    photo = Image.new("RGB", (200, 200), color=(255, 255, 255))
    photo.paste((255, 0, 0), (50, 50, 150, 150))
    photo_path = tmp_path / "photo.png"
    photo.save(photo_path)
    clusters = [PersonCluster(0, [make_face(photo_path, box=(50, 50, 150, 150))])]

    thumbnail_path = save_face_thumbnails(clusters, tmp_path / "thumbnails")[0][0]

    with Image.open(thumbnail_path) as thumbnail:
        assert thumbnail.size == (160, 160)
        assert thumbnail.getpixel((80, 80)) == (255, 0, 0)


def test_thumbnail_is_skipped_when_the_photo_is_gone(tmp_path):
    missing_photo = tmp_path / "deleted.png"
    clusters = [PersonCluster(0, [make_face(missing_photo)])]

    thumbnail_paths = save_face_thumbnails(clusters, tmp_path / "thumbnails")

    assert thumbnail_paths == {0: []}
