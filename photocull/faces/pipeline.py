"""Public entry point of the face module: photos in, person clusters out.

What it does
------------
``cluster_faces`` loads each photo, asks the face backend for the faces in it
(box, confidence, identity embedding), drops uncertain detections, and groups
the remaining faces by person with complete linkage.

Why the backend is a parameter
------------------------------
The pipeline only needs "something that detects and embeds faces" (the
``FaceBackend`` protocol). The real model (InsightFace) is created only
when no backend is given, so the unit tests can pass a small fake backend and
run without torch or downloaded weights.

Privacy rule: face embeddings are biometric data. They live only in the
returned objects in memory and are never written to disk; everything runs
locally.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from photocull.faces.clustering import build_person_clusters, cluster_embeddings, refine_unclustered, separate_same_photo
from photocull.io_utils import load_image
from photocull.models.base import FaceBackend
from photocull.types import FaceDetection, PersonCluster


def cluster_faces(
    photo_paths: list[str | Path],
    backend: FaceBackend | None = None,
    eps: float = 0.35,
    min_samples: int = 2,
    min_confidence: float = 0.65,
) -> list[PersonCluster]:
    """Group the faces found in ``photo_paths`` by person.

    Parameters
    ----------
    photo_paths:    photos to analyse.
    backend:        face detector + embedder; ``ArcFaceBackend`` is built when None.
    eps:            maximum cosine distance between two faces of the same person.
    min_samples:    faces needed (including the face itself) to form a person.
    min_confidence: detections below this face probability are ignored.

    Returns the people sorted by number of faces (largest first) with
    ``person_id`` 0, 1, 2, ... Faces that match nobody are returned last in one
    cluster with ``person_id`` -1. No faces at all gives an empty list.
    """
    # Nothing to do, so do not load the (heavy) face model at all.
    if not photo_paths:
        return []

    # Create the real model only when the caller did not supply a backend.
    # Importing here keeps InsightFace optional for everything else in the package.
    if backend is None:
        from photocull.models.arcface_backend import ArcFaceBackend

        backend = ArcFaceBackend()

    # Detect and embed the faces of every photo.
    detections: list[FaceDetection] = []
    for photo_path in photo_paths:
        path = Path(photo_path)

        # A missing or corrupt file must not stop the whole run: skip it.
        try:
            image = load_image(path)
        except (OSError, ValueError):
            continue

        # Keep only the detections the model is confident about.
        for box, confidence, embedding in backend.detect_and_embed(image):
            if confidence >= min_confidence:
                detections.append(FaceDetection(path, box, float(confidence), embedding))

    # No usable face anywhere: there is nothing to cluster.
    if not detections:
        return []

    # Fix the face order (photo path, then box position) before clustering, so
    # the result does not depend on the order in which the photos were given.
    detections.sort(key=lambda detection: (detection.path, detection.box))

    # Cluster all embeddings at once: one row per face.
    embedding_matrix = np.stack([detection.embedding for detection in detections])
    labels = cluster_embeddings(embedding_matrix, eps=eps, min_samples=min_samples)

    paths = [d.path for d in detections]
    labels = separate_same_photo(embedding_matrix, labels, paths)
    labels = refine_unclustered(embedding_matrix, labels, paths, eps=eps)
    return build_person_clusters(detections, labels)
