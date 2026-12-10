"""Face feature module: find the people in a photo library and group photos by person.

What it does
------------
1. ``pipeline.cluster_faces``  detects every face, embeds it, and clusters the faces.
2. ``clustering``              groups the face embeddings with Complete linkage (cosine distance).
3. ``export``                  copies photos into per-person albums and saves face thumbnails.

Why it is built this way
------------------------
The user wants "all photos of person X" without tagging anyone by hand, and we
do not know in advance how many people appear. Complete linkage fits that: it needs no
cluster count and it leaves one-off faces (strangers) unclustered.

Privacy rule
------------
Face embeddings are biometric data. They stay in memory only and are never
written to disk; every step runs on the local machine.
"""

from photocull.faces.export import export_person_albums, save_face_thumbnails
from photocull.faces.pipeline import cluster_faces

__all__ = ["cluster_faces", "export_person_albums", "save_face_thumbnails"]
