"""Convert pipeline results into a JSON-friendly report."""

import json
from pathlib import Path

from photocull.types import DuplicateGroup, PersonCluster


def duplicates_to_dict(groups: list[DuplicateGroup]) -> list[dict]:
    """Serialise duplicate groups (paths become strings)."""
    return [
        {
            "group_id": group.group_id,
            "kind": group.kind,
            "best": str(group.best),
            "members": [str(path) for path in group.members],
            "quality_scores": {
                str(path): round(score, 4) for path, score in group.quality_scores.items()
            },
        }
        for group in groups
    ]


def people_to_dict(clusters: list[PersonCluster]) -> list[dict]:
    """Serialise person clusters. Embeddings are biometric data and are not exported."""
    return [
        {
            "person_id": cluster.person_id,
            "face_count": len(cluster.faces),
            "photos": [str(path) for path in cluster.photos],
        }
        for cluster in clusters
    ]



def write_report(report: dict, output_path: str | Path) -> Path:
    """Write the combined report dictionary to a UTF-8 JSON file."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return destination
