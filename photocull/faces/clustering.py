"""Conservative complete-linkage grouping using cosine distance."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

from photocull.types import FaceDetection, PersonCluster

NOISE_LABEL = -1


def cluster_embeddings(embeddings: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Complete linkage limits the maximum pairwise cosine distance in a group."""
    if not 0 < eps <= 2 or min_samples < 1:
        raise ValueError("eps must be in (0, 2] and min_samples >= 1")
    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.full(len(embeddings), NOISE_LABEL, dtype=int)
    if not len(embeddings):
        return labels
    norms = np.linalg.norm(embeddings, axis=1)
    valid = np.flatnonzero(np.isfinite(embeddings).all(axis=1) & np.isfinite(norms) & (norms > 0))
    if not len(valid):
        return labels
    vectors = embeddings[valid] / norms[valid, None]
    if len(valid) == 1:
        raw = np.zeros(1, dtype=int)
    else:
        distances = np.clip(pdist(vectors, metric="cosine"), 0, 2)
        raw = fcluster(linkage(distances, method="complete"), t=eps, criterion="distance")
    next_label = 0
    for group in dict.fromkeys(raw):
        members = valid[raw == group]
        if len(members) >= min_samples:
            labels[members] = next_label
            next_label += 1
    return labels


def refine_unclustered(embeddings, labels, paths, eps=0.35, margin=0.08):
    """Attach uncertain faces to frozen seed groups only with strong evidence.

    Require agreement with two distinct photos, a clear runner-up margin,
    and no other face from the same photo in the target album.
    """
    vectors = np.asarray(embeddings, dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(vectors).all(axis=1) & np.isfinite(norms) & (norms > 0)
    vectors = np.divide(vectors, norms[:, None], out=np.zeros_like(vectors), where=valid[:, None])
    result = labels.copy()
    groups = {int(k): np.flatnonzero((labels == k) & valid) for k in sorted(set(labels)) if k >= 0}
    proposals = []
    for i in np.flatnonzero((labels == NOISE_LABEL) & valid):
        scores = []
        for k, members in groups.items():
            if len({paths[j] for j in members}) < 2 or any(paths[j] == paths[i] for j in members):
                continue
            d = np.clip(1 - vectors[members] @ vectors[i], 0, 2)
            center = vectors[members].mean(axis=0)
            norm = np.linalg.norm(center)
            if norm <= 0:
                continue
            score = float(1 - vectors[i] @ center / norm)
            # Two supporting photos, not two detections of the same photo.
            support = {paths[j] for j, distance in zip(members, d) if distance <= eps + 0.08}
            scores.append((score, k, len(support) >= 2 and float(d.max()) <= eps + 0.18))
        scores.sort()
        if not scores:
            continue
        score, k, supported = scores[0]
        if supported and score <= eps + 0.06 and (len(scores) == 1 or scores[1][0] - score >= margin):
            proposals.append((score, i, k))
    for _, i, k in sorted(proposals):
        if any(paths[j] == paths[i] for j in np.flatnonzero(result == k)):
            continue
        result[i] = k
    return result


def separate_same_photo(embeddings, labels, paths):
    """If a seed group contains distinct detections from one photo, reject it.

    Conservative guard: mirrors/collages can also trigger review.
    """
    result = labels.copy()
    for k in set(labels) - {NOISE_LABEL}:
        members = np.flatnonzero(labels == k)
        if len({paths[j] for j in members}) != len(members):
            result[members] = NOISE_LABEL
    return result


def build_person_clusters(
    detections: list[FaceDetection], labels: np.ndarray
) -> list[PersonCluster]:
    """Turn per-face labels into person clusters, largest first, noise last.

    ``detections`` must already be in their final order (photo path, then box),
    because the faces keep that order inside each cluster.
    """
    # Collect the faces of every label; noise faces are kept apart.
    faces_by_label: dict[int, list[FaceDetection]] = {}
    unclustered_faces: list[FaceDetection] = []
    for detection, label in zip(detections, labels):
        if label == NOISE_LABEL:
            unclustered_faces.append(detection)
        else:
            faces_by_label.setdefault(int(label), []).append(detection)

    # Largest person first. Equal sizes are ordered by their first face (photo
    # path, then box) so the numbering is the same on every run.
    ordered_groups = sorted(
        faces_by_label.values(),
        key=lambda faces: (-len(faces), faces[0].path, faces[0].box),
    )

    # Renumber the people 0, 1, 2, ... in that order.
    clusters = [
        PersonCluster(person_id=person_id, faces=faces)
        for person_id, faces in enumerate(ordered_groups)
    ]

    # Faces that match nobody share one cluster with the reserved id -1, at the end.
    if unclustered_faces:
        clusters.append(PersonCluster(person_id=NOISE_LABEL, faces=unclustered_faces))
    return clusters
