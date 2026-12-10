"""Tests for the face clustering pipeline, using a fake face backend.

The real model (InsightFace) needs torch and downloaded weights, so these
tests replace it with ``FakeFaceBackend``. Each test photo is a plain image
whose top-left pixel stores a photo number; the fake backend reads that number
to know which synthetic faces to "detect". Every identity is a fixed random
unit vector plus a little noise, so faces of one person are close together and
different people are far apart, just like real identity embeddings.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from photocull.faces.pipeline import cluster_faces
from photocull.types import BoundingBox

EMBEDDING_SIZE = 512

# Boxes used for the first and the second face inside one photo.
LEFT_BOX: BoundingBox = (10, 10, 50, 50)
RIGHT_BOX: BoundingBox = (60, 10, 100, 50)


class FakeFaceBackend:
    """A stand-in for FacenetBackend that returns planned, synthetic faces."""

    def __init__(self) -> None:
        self.random_generator = np.random.default_rng(seed=0)
        self.identity_vectors: dict[str, np.ndarray] = {}
        self.faces_by_photo_number: dict[int, list[tuple[BoundingBox, float, np.ndarray]]] = {}

    def make_embedding(self, identity: str) -> np.ndarray:
        """Return the identity's base vector plus small noise, L2-normalised."""
        if identity not in self.identity_vectors:
            self.identity_vectors[identity] = self.random_generator.normal(size=EMBEDDING_SIZE)
        base_vector = self.identity_vectors[identity]
        base_vector = base_vector / np.linalg.norm(base_vector)
        noisy_vector = base_vector + self.random_generator.normal(scale=0.005, size=EMBEDDING_SIZE)
        return (noisy_vector / np.linalg.norm(noisy_vector)).astype(np.float32)

    def add_photo(
        self, folder: Path, name: str, people: list[str], confidence: float = 0.99
    ) -> Path:
        """Save a photo and plan one face per name in ``people`` for it."""
        photo_number = len(self.faces_by_photo_number)
        boxes = [LEFT_BOX, RIGHT_BOX]
        self.faces_by_photo_number[photo_number] = [
            (boxes[face_index], confidence, self.make_embedding(identity))
            for face_index, identity in enumerate(people)
        ]

        # The red value of every pixel stores the photo number.
        photo_path = folder / name
        Image.new("RGB", (120, 80), color=(photo_number, 0, 0)).save(photo_path)
        return photo_path

    def detect_and_embed(self, image: Image.Image):
        """Look up the planned faces from the photo number in the top-left pixel."""
        photo_number = image.getpixel((0, 0))[0]
        return self.faces_by_photo_number[photo_number]


@pytest.fixture
def backend() -> FakeFaceBackend:
    """A fresh fake backend for every test."""
    return FakeFaceBackend()


def test_three_identities_give_three_clusters(backend, tmp_path):
    # Alice is in 3 photos, Bob in 2, Carol in 2.
    alice_photos = [backend.add_photo(tmp_path, f"alice_{i}.png", ["alice"]) for i in range(3)]
    bob_photos = [backend.add_photo(tmp_path, f"bob_{i}.png", ["bob"]) for i in range(2)]
    carol_photos = [backend.add_photo(tmp_path, f"carol_{i}.png", ["carol"]) for i in range(2)]

    clusters = cluster_faces(alice_photos + bob_photos + carol_photos, backend=backend)

    assert [cluster.person_id for cluster in clusters] == [0, 1, 2]
    assert clusters[0].photos == alice_photos  # largest cluster first
    assert clusters[1].photos == bob_photos  # same size as Carol, earlier path
    assert clusters[2].photos == carol_photos


def test_photo_with_two_people_is_in_both_clusters(backend, tmp_path):
    alice_photo = backend.add_photo(tmp_path, "alice.png", ["alice"])
    bob_photo = backend.add_photo(tmp_path, "bob.png", ["bob"])
    shared_photo = backend.add_photo(tmp_path, "both.png", ["alice", "bob"])

    clusters = cluster_faces([alice_photo, bob_photo, shared_photo], backend=backend)

    assert len(clusters) == 2
    assert clusters[0].photos == [alice_photo, shared_photo]
    assert clusters[1].photos == [bob_photo, shared_photo]


def test_face_seen_once_goes_to_unclustered_cluster_placed_last(backend, tmp_path):
    alice_photos = [backend.add_photo(tmp_path, f"alice_{i}.png", ["alice"]) for i in range(2)]
    stranger_photo = backend.add_photo(tmp_path, "a_stranger.png", ["stranger"])

    clusters = cluster_faces(alice_photos + [stranger_photo], backend=backend)

    assert [cluster.person_id for cluster in clusters] == [0, -1]
    assert clusters[-1].photos == [stranger_photo]


def test_no_unclustered_cluster_when_every_face_matches(backend, tmp_path):
    alice_photos = [backend.add_photo(tmp_path, f"alice_{i}.png", ["alice"]) for i in range(2)]

    clusters = cluster_faces(alice_photos, backend=backend)

    assert [cluster.person_id for cluster in clusters] == [0]


def test_low_confidence_detections_are_dropped(backend, tmp_path):
    alice_photos = [backend.add_photo(tmp_path, f"alice_{i}.png", ["alice"]) for i in range(2)]
    # Bob is only ever detected with low confidence, so he must disappear.
    bob_photos = [
        backend.add_photo(tmp_path, f"bob_{i}.png", ["bob"], confidence=0.5) for i in range(2)
    ]

    clusters = cluster_faces(alice_photos + bob_photos, backend=backend, min_confidence=0.9)

    assert len(clusters) == 1
    assert clusters[0].photos == alice_photos
    assert all(face.confidence >= 0.9 for face in clusters[0].faces)


def test_no_faces_returns_empty_list(backend, tmp_path):
    empty_photo = backend.add_photo(tmp_path, "landscape.png", [])

    assert cluster_faces([empty_photo], backend=backend) == []
    assert cluster_faces([], backend=backend) == []


def test_unreadable_and_missing_files_are_skipped(backend, tmp_path):
    alice_photos = [backend.add_photo(tmp_path, f"alice_{i}.png", ["alice"]) for i in range(2)]
    broken_photo = tmp_path / "broken.jpg"
    broken_photo.write_bytes(b"this is not an image")
    missing_photo = tmp_path / "missing.jpg"

    clusters = cluster_faces([broken_photo, *alice_photos, missing_photo], backend=backend)

    assert len(clusters) == 1
    assert clusters[0].photos == alice_photos


def test_order_and_numbering_do_not_depend_on_input_order(backend, tmp_path):
    photos = [
        backend.add_photo(tmp_path, "c.png", ["bob", "alice"]),
        backend.add_photo(tmp_path, "a.png", ["alice", "bob"]),
        backend.add_photo(tmp_path, "b.png", ["carol"]),
        backend.add_photo(tmp_path, "d.png", ["carol"]),
        backend.add_photo(tmp_path, "e.png", ["alice"]),
    ]

    def summarise(clusters):
        """Reduce clusters to (person_id, [(photo name, box), ...]) for comparison."""
        return [
            (cluster.person_id, [(face.path.name, face.box) for face in cluster.faces])
            for cluster in clusters
        ]

    forward = summarise(cluster_faces(photos, backend=backend))
    backward = summarise(cluster_faces(photos[::-1], backend=backend))

    assert forward == backward
    assert forward == [
        # Alice has 3 faces, so she is person 0; faces sorted by path, then box.
        (0, [("a.png", LEFT_BOX), ("c.png", RIGHT_BOX), ("e.png", LEFT_BOX)]),
        # Bob and Carol both have 2 faces; Bob's first photo (a.png) sorts first.
        (1, [("a.png", RIGHT_BOX), ("c.png", LEFT_BOX)]),
        (2, [("b.png", LEFT_BOX), ("d.png", LEFT_BOX)]),
    ]


def test_missing_face_libraries_raise_clear_import_error(tmp_path, monkeypatch):
    # A None entry in sys.modules makes "import <name>" fail, which simulates a
    # machine without the face model libraries (and is harmless where they exist).
    monkeypatch.setitem(sys.modules, "insightface", None)
    monkeypatch.setitem(sys.modules, "insightface.app", None)
    photo_path = tmp_path / "photo.png"
    Image.new("RGB", (32, 32)).save(photo_path)

    with pytest.raises(ImportError, match="ArcFace"):
        cluster_faces([photo_path])
