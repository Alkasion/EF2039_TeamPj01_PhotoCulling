"""Tests for the complete linkage step on its own, with hand-made 2-D "embeddings".

Two-dimensional unit vectors are easy to picture: the cosine distance between
two of them depends only on the angle between them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from photocull.faces.clustering import build_person_clusters, cluster_embeddings
from photocull.types import FaceDetection


def unit_vector(angle_degrees: float) -> np.ndarray:
    """Return the 2-D unit vector that points in the given direction."""
    angle = np.radians(angle_degrees)
    return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)


def test_close_vectors_share_a_label_and_a_lonely_vector_is_noise():
    # Two faces near 0 degrees, two near 90 degrees, one alone at 200 degrees.
    embeddings = np.stack([unit_vector(a) for a in (0, 5, 90, 95, 200)])

    labels = cluster_embeddings(embeddings, eps=0.1, min_samples=2)

    assert labels[0] == labels[1] != -1
    assert labels[2] == labels[3] != -1
    assert labels[0] != labels[2]
    assert labels[4] == -1


def test_eps_is_the_maximum_cosine_distance():
    # 60 degrees apart means cosine distance 1 - cos(60) = 0.5.
    embeddings = np.stack([unit_vector(0), unit_vector(60)])

    assert list(cluster_embeddings(embeddings, eps=0.55, min_samples=2)) == [0, 0]
    assert list(cluster_embeddings(embeddings, eps=0.45, min_samples=2)) == [-1, -1]


def test_empty_input_gives_no_labels():
    labels = cluster_embeddings(np.empty((0, 512), dtype=np.float32), eps=0.5, min_samples=2)

    assert len(labels) == 0


def test_build_person_clusters_sorts_by_size_and_puts_noise_last():
    # Six faces, already sorted by path. complete linkage labels: 0 is small, 1 is large.
    detections = [
        FaceDetection(Path(f"photo_{i}.jpg"), (0, 0, 10, 10), 0.99, unit_vector(0))
        for i in range(6)
    ]
    labels = np.array([-1, 0, 1, 1, 1, 0])

    clusters = build_person_clusters(detections, labels)

    assert [cluster.person_id for cluster in clusters] == [0, 1, -1]
    assert [len(cluster.faces) for cluster in clusters] == [3, 2, 1]
    assert clusters[0].photos == [Path("photo_2.jpg"), Path("photo_3.jpg"), Path("photo_4.jpg")]
    assert clusters[2].photos == [Path("photo_0.jpg")]


def test_chain_does_not_merge_distant_endpoints():
    embeddings = np.stack([unit_vector(a) for a in (0, 3, 30, 33, 60, 63)])
    labels = cluster_embeddings(embeddings, eps=0.18, min_samples=2)
    assert labels[0] != labels[-1]
    for label in set(labels) - {-1}:
        vectors = embeddings[labels == label]
        assert np.max(1 - vectors @ vectors.T) <= 0.180001


def test_invalid_vectors_are_unclustered():
    embeddings = np.array([[1., 0.], [1., 0.], [0., 0.], [np.nan, 1.]])
    assert list(cluster_embeddings(embeddings, 0.35, 2)) == [0, 0, -1, -1]
